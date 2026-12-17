"""Check automatic admission and notebook selection against real Databricks manifests."""

import json
import shlex
from pathlib import Path

import agate
import pytest
import yaml
from dbt.adapters.contracts.connection import AdapterResponse
from dbt.adapters.databricks.connections import DatabricksConnectionManager
from dbt.adapters.databricks.impl import DatabricksAdapter
from dbt.cli.main import dbtRunner

from tests.integration.state_project import (
    History,
    ORDERS,
    PROFILE,
    SOURCE,
    SOURCES,
    TABLE,
    candidates,
    execute,
    generate,
    plan,
)
from tests.integration.test_selector_against_dbt import (
    _assert_each_task_selects_its_own_node,
    _command_selectors,
    _execute_notebook_parameters,
    _parse,
    _runner_result_ids,
    _selected_unique_ids,
    _write_project,
    assert_preview_selects_model,
)


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv("DBT_HOST", "example.databricks.com")
    monkeypatch.setenv("DBT_ACCESS_TOKEN", "offline-only")
    monkeypatch.setenv("DBT_SEND_ANONYMOUS_USAGE_STATS", "false")


def project(root: Path, models=None, *, schema=SOURCES):
    _write_project(root, models or {"orders.sql": ORDERS}, schema_yml=schema)
    (root / "profiles.yml").write_text(PROFILE, encoding="utf-8")
    return _parse(root)


@pytest.mark.parametrize("bundled", [False, True])
def test_real_selectors_and_test_gates_survive_automatic_reuse(tmp_path, bundled, bundle_validator):
    schema = SOURCES + "models:\n  - name: orders\n    columns:\n      - name: id\n        data_tests: [not_null]\n"
    models = {
        "orders.sql": ORDERS,
        "report.sql": TABLE + "select sum(amount) as total from {{ ref('orders') }}",
        "daily.sql": TABLE + "select current_timestamp() as processed_at from {{ ref('report') }}",
    }
    manifest = project(tmp_path, models, schema=schema)
    options = ("--bundle-tests",) if bundled else ()
    ordinary = generate(tmp_path, *options, "--notebook-path", "./custom.py")
    tasks = generate(tmp_path, *options)
    assert candidates(tasks) == {"orders_model", "report_model"}
    assert tasks.keys() == ordinary.keys()
    assert plan(tasks["orders_model"])["inputs"] == ["demo.raw.orders_v2"]
    assert plan(tasks["report_model"])["inputs"] == ["demo.reporting.orders"]
    (gate,) = (key for key in tasks if key.endswith("_test"))
    assert {"task_key": gate} in tasks["report_model"]["depends_on"]
    assert tasks[gate]["notebook_task"]["notebook_path"] == tasks["daily_model"]["notebook_task"]["notebook_path"]
    assert tasks[gate]["notebook_task"]["notebook_path"] != tasks["orders_model"]["notebook_task"]["notebook_path"]
    assert not list(bundle_validator.iter_errors(yaml.safe_load((tmp_path / "job.yml").read_bytes())))
    for key, task in tasks.items():
        assert task["depends_on"] == ordinary[key]["depends_on"]
        params = task["notebook_task"]["base_parameters"]
        assert params["dbt_commands"] == ordinary[key]["notebook_task"]["base_parameters"]["dbt_commands"]
        if key not in candidates(tasks):
            assert params == ordinary[key]["notebook_task"]["base_parameters"]
            continue
        assert params["dbt_factory_state"] == "${workspace.root_path}/dbt_factory_state/reports"
        (command,) = json.loads(params["dbt_commands"])
        selectors = _command_selectors(shlex.split(command))
        assert _selected_unique_ids(tmp_path, selectors, "model") == (plan(task)["node"],)
    _assert_each_task_selects_its_own_node(tmp_path, manifest, bundled)


def test_ordinary_job_ignores_unrelated_state_widgets(tmp_path, monkeypatch):
    project(tmp_path)
    namespace = _execute_notebook_parameters(
        monkeypatch,
        tmp_path,
        {
            "dbt_commands": json.dumps(["dbt ls --quiet --select orders --output json --output-keys unique_id"]),
            "state_relation": "region1",
            "state_upstream": "region2",
        },
    )
    assert _runner_result_ids(namespace) == ("model.probe.orders",)


def test_only_declared_deterministic_physical_reads_are_candidates(tmp_path):
    models = {
        "orders.sql": ORDERS,
        "grouped.sql": TABLE
        + "with sales as (select * from "
        + SOURCE
        + ") select id, sum(amount) as total from sales group by id",
        "clock.sql": TABLE + "select current_timestamp() as processed_at from " + SOURCE,
        "indirect.sql": TABLE + "select * from {{ ref('clock') }}",
        "audit.sql": "{{ config(materialized='table', post_hook='select 1') }}select * from " + SOURCE,
        "hidden.sql": ORDERS + " union all select * from demo.raw.untracked",
        "variable.sql": TABLE + "select '{{ env_var('REGION', 'us') }}' as region from " + SOURCE,
        "view.sql": "select * from {{ ref('orders') }}",
        "through_view.sql": TABLE + "select * from {{ ref('view') }}",
        "batch.sql": "{{ config(materialized='incremental') }}select * from " + SOURCE,
    }
    project(tmp_path, models)
    assert candidates(generate(tmp_path)) == {"orders_model", "grouped_model"}


def test_missing_or_incompatible_artifacts_ship_only_the_native_runner(tmp_path):
    original_manifest = project(tmp_path)
    assert candidates(generate(tmp_path)) == {"orders_model"}
    assert not candidates(generate(tmp_path, "--extra-dbt-command-options=--full-refresh"))
    assert not candidates(generate(tmp_path, "--enable-dbt-deps"))
    assert not candidates(generate(tmp_path, "--notebook-path", "custom.py"))
    project(tmp_path, {"orders.sql": TABLE + "select current_timestamp() from " + SOURCE})
    assert not candidates(generate(tmp_path))
    (tmp_path / "target/manifest.json").write_text(json.dumps(original_manifest), encoding="utf-8")
    assert not candidates(generate(tmp_path))
    (tmp_path / "target/partial_parse.msgpack").unlink()
    assert not candidates(generate(tmp_path))


@pytest.mark.parametrize(
    "extra", ["query-comment: custom", "on-run-end: ['select 1']", "models:\n  probe:\n    +sql_header: 'select 1;'"]
)
def test_effects_keep_the_unmodified_runner(tmp_path, extra):
    project(tmp_path)
    path = tmp_path / "dbt_project.yml"
    path.write_text(path.read_text(encoding="utf-8") + extra + "\n", encoding="utf-8")
    _parse(tmp_path)
    tasks = generate(tmp_path)
    assert not candidates(tasks)
    (notebook,) = tmp_path.glob("run_dbt_command_*.py")
    assert "DESCRIBE HISTORY" not in notebook.read_text(encoding="utf-8")


def test_profile_and_source_aliases_must_be_unambiguous(tmp_path):
    project(tmp_path)
    for change in (
        {"http_path": "/sql/1.0/warehouses/{{ env_var('WAREHOUSE') }}"},
        {"token": "unbound"},
        {"schema": "another_schema"},
        {"catalog": "other"},
        {"session_properties": {"timezone": "UTC"}},
    ):
        profile = yaml.safe_load(PROFILE)
        profile["probe"]["outputs"]["dev"].update(change)
        (tmp_path / "profiles.yml").write_text(yaml.safe_dump(profile), encoding="utf-8")
        assert not candidates(generate(tmp_path)), change
    extra_source = (
        "  - name: mirror\n    schema: reporting\n    tables:\n      - name: other\n        identifier: ORDERS\n"
    )
    project(tmp_path, schema=SOURCES + extra_source)
    assert not candidates(generate(tmp_path))


def test_preview_uses_real_databricks_adapter_without_an_indirect_test_or_data_rows(tmp_path, monkeypatch):
    """Compile instead of writing at the warehouse, but let the adapter issue its real preview SQL."""
    schema = SOURCES + "models:\n  - name: orders\n    columns:\n      - name: id\n        data_tests: [not_null]\n"
    project(tmp_path, schema=schema)
    task = generate(tmp_path)["orders_model"]
    history = History()
    history.commit("demo.raw.orders_v2")
    invocations = []
    statements = []

    class LocalRunner(dbtRunner):
        def invoke(self, args, **kwargs):
            invocations.append(args)
            if args[0] != "run":
                return super().invoke(args, **kwargs)
            compiled = super().invoke(
                ["compile", *args[1:], "--indirect-selection", "empty", "--no-populate-cache", "--no-introspect"],
                **kwargs,
            )
            assert compiled.success, compiled.exception
            (entry,) = compiled.result.results
            entry.adapter_response["query_id"] = history.commit("demo.reporting.orders")
            return compiled

    def respond(_adapter, sql, *_args, **_kwargs):
        statements.append(sql)
        return AdapterResponse(_message="OK"), agate.Table([], ["id"], [agate.Number()])

    def no_connection(*_args, **_kwargs):
        pytest.fail("Unexpected warehouse connection")

    monkeypatch.setattr(DatabricksAdapter, "execute", respond)
    monkeypatch.setattr(DatabricksConnectionManager, "open", classmethod(no_connection))
    monkeypatch.setattr("dbt.cli.main.dbtRunner", LocalRunner)
    for _ in range(2):
        assert execute(tmp_path, task, history.workspace)["result"].success
    assert [args[0] for args in invocations] == ["run", "show"]
    assert_preview_selects_model(tmp_path, invocations[1], "model.probe.orders")
    assert len(statements) == 1
    assert " ".join(statements[0].split()) == "select * from `demo`.`raw`.`orders_v2` limit 0"
    assert len(history.requests) == 3
    for request in history.requests:
        assert request["warehouse_id"] == "0123456789abcdef"
        assert request["on_wait_timeout"].value == "CANCEL" and request["wait_timeout"] == "5s"
        assert request["row_limit"] <= 65
        assert "DESCRIBE HISTORY `demo`.`raw`.`orders_v2` LIMIT 1" in request["statement"]
    (receipt,) = (tmp_path / "dbt_factory_state/reports").glob("*.json")
    assert "offline-only" not in receipt.read_text(encoding="utf-8") + (tmp_path / "job.yml").read_text(
        encoding="utf-8"
    )
