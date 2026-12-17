"""Plan same-target table reuse from deployment artifacts, without executing project code."""

import hashlib
import re
from importlib.metadata import version
from pathlib import Path

import msgpack
import yaml
from jinja2 import TemplateError

from databricks_dbt_factory.state_sql import literal_query, supports_query

_NAME = re.compile(r"[A-Za-z_][A-Za-z_0-9]*")
_DESCRIPTIVE = {"tags", "meta", "database", "schema", "alias"}
_TABLE_DEFAULTS: dict = {
    "enabled": True,
    "group": None,
    "static_analysis": None,
    "materialized": "table",
    "incremental_strategy": None,
    "batch_size": None,
    "lookback": 1,
    "begin": None,
    "persist_docs": {},
    "post-hook": [],
    "pre-hook": [],
    "quoting": {},
    "column_types": {},
    "full_refresh": None,
    "unique_key": None,
    "on_schema_change": "ignore",
    "on_configuration_change": "apply",
    "grants": {},
    "packages": [],
    "docs": {"show": True, "node_color": None},
    "contract": {"enforced": False, "alias_types": True},
    "event_time": None,
    "concurrent_batches": None,
    "access": "protected",
    "freshness": None,
    "on_error": None,
    "latest_version_pointer": {"enabled": None, "alias": None},
}
_UNSUPPORTED = (AttributeError, KeyError, TypeError, ValueError, RecursionError, TemplateError)


def bind_profile(output: dict, adapter: str) -> dict:
    """Only the notebook's own identity on a statically known SQL warehouse is observable."""
    if adapter != "databricks" or output["type"] != adapter:
        raise ValueError("Not a Databricks profile")
    if set(output) - {"type", "host", "token", "http_path", "catalog", "schema", "threads"}:
        raise ValueError("Additional connection settings")
    if not isinstance(output.get("threads", 1), int):
        raise ValueError("Dynamic thread count")
    if output["token"] not in ("{{ env_var('DBT_ACCESS_TOKEN') }}", '{{ env_var("DBT_ACCESS_TOKEN") }}'):
        raise ValueError("Unbound identity")
    host = output["host"]
    if host in {"{{ env_var('DBT_HOST') }}", '{{ env_var("DBT_HOST") }}'}:
        host = None
    elif not re.fullmatch(r"[A-Za-z0-9.-]+", host):
        raise ValueError("Unbound workspace")
    warehouse = re.fullmatch(r"/sql/1.0/warehouses/([0-9a-fA-F]+)", output["http_path"])
    if not warehouse:
        raise ValueError("Unbound warehouse")
    return {"host": host, "warehouse": warehouse[1], "catalog": output["catalog"], "schema": output["schema"]}


def _deployment(root: Path, manifest: dict, target: str | None) -> dict:
    files = {
        name: (root / name).read_bytes() for name in ("dbt_project.yml", "profiles.yml", "target/partial_parse.msgpack")
    }
    project = yaml.safe_load(files["dbt_project.yml"])
    if project["name"] != manifest["metadata"]["project_name"] or "query-comment" in project:
        raise ValueError("Unverified project")
    if set(project.get("flags", {})) - {"warn_error"} or project.get("dispatch"):
        raise ValueError("Custom invocation or dispatch")
    profile = yaml.safe_load(files["profiles.yml"])[project["profile"]]
    adapter = manifest["metadata"]["adapter_type"]
    output = profile["outputs"][target or profile["target"]]
    binding = bind_profile(output, adapter)
    versions = {package: version(package) for package in ("dbt-core", "dbt-adapters", f"dbt-{adapter}")}
    if versions["dbt-core"] != manifest["metadata"]["dbt_version"] or not versions["dbt-core"].startswith("1.12."):
        raise ValueError("Unverified dbt version")
    parsed = msgpack.unpackb(files["target/partial_parse.msgpack"], raw=False)
    for section in ("nodes", "sources", "macros"):
        if parsed[section].keys() != manifest[section].keys():
            raise ValueError("Mismatched parse artifacts")
        for key, resource in parsed[section].items():
            other = manifest[section][key]
            if any(
                resource.get(field) != other.get(field)
                for field in (
                    "unique_id",
                    "raw_code",
                    "macro_sql",
                    "config",
                    "depends_on",
                    "relation_name",
                    "fqn",
                    "version",
                )
            ):
                raise ValueError("Mismatched resource definitions")
    return {
        **binding,
        "versions": versions,
        "files": {name: hashlib.sha256(data).hexdigest() for name, data in files.items()},
    }


def _relation(node: dict) -> str:
    leaf = node["identifier"] if node["resource_type"] == "source" else node["alias"]
    parts = (node["database"], node["schema"], leaf)
    if not all(_NAME.fullmatch(part) for part in parts) or parts[0].lower() in {"hive_metastore", "system"}:
        raise ValueError("Unsupported physical relation")
    return ".".join(parts).lower()


def _bindings(node: dict, manifest: dict) -> tuple[dict, list[str]]:
    dependencies: dict[tuple, list[str]] = {}
    inputs = set()
    for unique_id in node["depends_on"]["nodes"]:
        keys: list[tuple]
        if unique_id in manifest["sources"]:
            parent = manifest["sources"][unique_id]
            keys = [("source", parent["source_name"], parent["name"])]
        else:
            parent = manifest["nodes"][unique_id]
            if parent["config"]["materialized"] not in ("table", "incremental") or parent.get("version") is not None:
                raise ValueError("Unsupported parent")
            keys = [("ref", parent["name"]), ("ref", parent["package_name"], parent["name"])]
        for key in keys:
            dependencies.setdefault(key, []).append(parent["relation_name"])
        inputs.add(_relation(parent))
    return dependencies, sorted(inputs)


def _candidate(node: dict, manifest: dict, deployment: dict) -> dict | None:
    config = node["config"]
    if node["resource_type"] != "model" or config["materialized"] != "table" or node["language"] != "sql":
        return None
    if node.get("version") is not None or node["depends_on"]["macros"] or node.get("constraints"):
        return None
    if node["database"] != deployment["catalog"] or node["schema"] != deployment["schema"]:
        return None
    if config.get("file_format", "delta") != "delta" or set(node["unrendered_config"]) - _DESCRIPTIVE - {
        "materialized",
        "file_format",
    }:
        return None
    if {
        key: value for key, value in config.items() if key not in _DESCRIPTIVE and key != "file_format"
    } != _TABLE_DEFAULTS:
        return None
    own = _relation(node)
    dependencies, inputs = _bindings(node, manifest)
    if not inputs or own in inputs or len(inputs) >= 32:
        return None
    sql = literal_query(node["raw_code"], dependencies)
    if not supports_query(sql, manifest["metadata"]["adapter_type"], inputs):
        return None
    return {
        **deployment,
        "node": node["unique_id"],
        "relation": node["relation_name"],
        "own": own,
        "inputs": inputs,
        "rendered": hashlib.sha256(sql.encode()).hexdigest(),
    }


def _overrides(manifest: dict) -> set[str]:
    builtins = set()
    custom: dict[str, set[str]] = {}
    for macro in manifest["macros"].values():
        package = macro["package_name"]
        name = macro["name"].split("__")[-1]
        if package in {"dbt", "dbt_databricks", "dbt_spark", "dbt_duckdb"}:
            builtins.add(name)
        elif name.startswith("materialization_"):
            raise ValueError("Custom materialization")
        else:
            custom.setdefault(package, set()).add(name)
    return {package for package, names in custom.items() if names & builtins}


def _eligible(manifest: dict, deployment: dict, conflicts: set[str]) -> dict[str, dict]:
    sources = {_relation(source) for source in manifest["sources"].values()}
    eligible = {}
    for unique_id, node in manifest["nodes"].items():
        if node["package_name"] in conflicts:
            continue
        try:
            plan = _candidate(node, manifest, deployment)
        except _UNSUPPORTED:
            continue
        if plan and plan["own"] not in sources:
            eligible[unique_id] = plan
    _prune_rewritten_inputs(manifest, eligible)
    return eligible


def _prune_rewritten_inputs(manifest: dict, eligible: dict) -> None:
    """A mandatory table replacement changes the input commit of every table below it."""
    mandatory = []
    for key, node in manifest["nodes"].items():
        if key not in eligible and node["config"].get("materialized") == "table":
            mandatory.append(key)
    while mandatory:
        for child in manifest["child_map"][mandatory.pop()]:
            if child in eligible:
                del eligible[child]
                mandatory.append(child)


def plans(root: Path, manifest: dict, target: str | None) -> dict[str, dict]:
    """Return per-model plans; missing evidence leaves the ordinary job untouched."""
    try:
        if any(node["resource_type"] == "operation" for node in manifest["nodes"].values()):
            return {}
        conflicts = _overrides(manifest)
        if manifest["metadata"]["project_name"] in conflicts:
            return {}
        return _eligible(manifest, _deployment(root, manifest, target), conflicts)
    except (*_UNSUPPORTED, OSError, ImportError, yaml.YAMLError, msgpack.exceptions.UnpackException):
        return {}
