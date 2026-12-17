# Databricks notebook source

import json
import os
import shlex
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlparse

from databricks.sdk import WorkspaceClient

dbutils.widgets.text("dbt_commands", "")
dbutils.widgets.text("project_directory", "")
dbutils.widgets.text("profiles_directory", "")

dbt_commands = dbutils.widgets.get("dbt_commands")
project_directory = dbutils.widgets.get("project_directory")
profiles_directory = dbutils.widgets.get("profiles_directory")
if not dbt_commands:
    raise ValueError("dbt_commands parameter is required")


@contextmanager
def _environment(workspace):
    """Use the notebook's identity and isolate parallel tasks' logs and build artifacts."""
    parsed = urlparse(workspace.config.host)
    local_dir = tempfile.mkdtemp(prefix="dbt_local_")
    try:
        os.environ["DBT_ACCESS_TOKEN"] = (
            workspace.config.authenticate()["Authorization"].removeprefix("Bearer ").strip()
        )
        os.environ["DBT_HOST"] = parsed.netloc or parsed.path.strip("/")
        os.environ["DBT_TARGET_PATH"] = local_dir
        os.environ["DBT_LOG_PATH"] = local_dir
        if project_directory:
            context = dbutils.notebook.entry_point.getDbutils().notebook().getContext()
            notebook_dir = Path("/Workspace" + context.notebookPath().get()).parent
            os.chdir(notebook_dir / project_directory)
        yield parsed
    finally:
        for name in ("DBT_ACCESS_TOKEN", "DBT_HOST", "DBT_TARGET_PATH", "DBT_LOG_PATH"):
            os.environ.pop(name, None)
        shutil.rmtree(local_dir, ignore_errors=True)


def _load_runner():
    """Load the deployed parse once. On failure dbt parses the project itself."""
    from dbt.cli.main import dbtRunner

    path = Path("target/partial_parse.msgpack")
    if path.exists():
        try:
            from dbt.contracts.graph.manifest import Manifest
            from dbt.parser.manifest import extended_mashumuro_decoder

            binary = path.read_bytes()
            manifest = Manifest.from_msgpack(binary, decoder=extended_mashumuro_decoder)
            manifest.build_flat_graph()
            print(f"[dbt-factory] injecting pre-built manifest from {path} (skipping dbt parse)")
            return dbtRunner(manifest=manifest), binary
        except Exception as error:
            print(f"[dbt-factory] manifest injection unavailable, falling back to dbt parse: {error}")
    return dbtRunner(manifest=None), None


def _commands():
    for command in json.loads(dbt_commands):
        if not command.strip():
            continue
        args = shlex.split(command.strip().removeprefix("dbt "))
        if profiles_directory:
            args.extend(["--profiles-dir", profiles_directory])
        yield args


def _run_commands(runner):
    result = None
    for args in _commands():
        print(f"Running: dbt {' '.join(args)}")
        print("-" * 60)
        result = runner.invoke(args)
        if not result.success:
            detail = result.exception or result.result or "(no further details)"
            raise RuntimeError(f"dbt command failed: dbt {' '.join(args)}\n{detail}")
        print(f"Completed successfully: dbt {' '.join(args)}")
    return result
