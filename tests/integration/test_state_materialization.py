"""Compare real notebook materializations in independent local dbt projects."""

import json
import threading
from collections import Counter
from pathlib import Path

import duckdb
import pytest
from dbt.cli.main import dbtRunner

from databricks_dbt_factory.state_sql import supports_query
from tests.integration.state_project import History, SOURCES, execute, generate
from tests.integration.state_shadow import run_shadow
from tests.integration.test_selector_against_dbt import _parse, _write_project, assert_preview_selects_model

_MODEL = "{{ config(materialized='table') }}\nselect * from {{ source('raw', 'orders') }}\n"
_BUILT = ["model.probe.report"]


class _Project:
    def __init__(self, root: Path, reuse: bool, model: str = _MODEL, *, models=None, schema=SOURCES, bundled=False):
        root.mkdir()
        self.root = root
        self.database = root / "demo.duckdb"
        self.compiled = ""
        self.history = History()
        self.calls: list[str] = []
        self.previews: list[list[str]] = []
        self.bundled = bundled
        self.reuse = reuse
        _write_project(root, models or {"report.sql": model}, schema_yml=schema)
        (root / "profiles.yml").write_text(
            "probe:\n  target: dev\n  outputs:\n    dev:\n      type: duckdb\n"
            f"      path: {json.dumps(str(self.database))}\n      threads: 1\n",
            encoding="utf-8",
        )
        self.sql("""
            create schema raw;
            create table raw.orders_v2 as select 1 as id;
        """)
        self.advance("orders_v2")
        self.deploy()

    def deploy(self):
        """Simulate only the workspace profile binding, not SQL eligibility, receipts or execution."""
        self.manifest = _parse(self.root)
        with pytest.MonkeyPatch.context() as patch:
            if self.reuse:
                binding = {"catalog": "demo", "schema": "main", "host": None, "warehouse": "0123456789abcdef"}
                patch.setattr("databricks_dbt_factory.reuse.bind_profile", lambda *_args: binding)
            self.tasks = generate(self.root, *(["--bundle-tests"] if self.bundled else []))

    def sql(self, statement: str, *params: str):
        with duckdb.connect(str(self.database)) as connection:
            return connection.execute(statement, params or None).fetchall()

    def advance(self, table: str):
        schema = "raw" if table == "orders_v2" else "main"
        self.history.commit(f"demo.{schema}.{table}")

    def run(self, task="report_model", *, after=None, with_writer=True, **widgets) -> list[str]:
        """Supply a statement ID for real DuckDB writes, including when another writer follows."""
        project = self
        built = []

        class _LocalRunner(dbtRunner):
            def invoke(self, args, **kwargs):
                project.calls.append(args[0])
                if args[0] == "show":
                    project.previews.append(args)
                result = super().invoke(args, **kwargs)
                if args[0] == "run" and result.success:
                    for entry in result.result.results:
                        if entry.status != "success":
                            continue
                        built.append(entry.node.unique_id)
                        project.compiled = entry.node.compiled_code
                        writer = project.history.commit(f"demo.main.{entry.node.alias}")
                        if with_writer:
                            entry.adapter_response["query_id"] = writer
                if after:
                    after(args[0])
                return result

        with pytest.MonkeyPatch.context() as execution:
            execution.setattr("dbt.cli.main.dbtRunner", _LocalRunner)
            execute(self.root, self.tasks[task], self.history.workspace, **widgets)
        return built

    def snapshot(self):
        return self.sql("describe main.report"), Counter(self.sql("select * from main.report"))


@pytest.fixture
def native_project(tmp_path, monkeypatch):
    monkeypatch.setenv("DBT_SEND_ANONYMOUS_USAGE_STATS", "false")
    return _Project(tmp_path / "native", reuse=False)


@pytest.fixture
def twins(tmp_path, native_project):
    return native_project, _Project(tmp_path / "candidate", reuse=True)


def test_reuse_preserves_schema_duplicates_and_target_recovery(twins):
    native, candidate = twins

    def compare(expected):
        assert native.run() == _BUILT
        assert candidate.run() == expected
        assert candidate.snapshot() == native.snapshot()

    compare(_BUILT)
    compare([])
    for change in (
        "insert into raw.orders_v2 values (1), (2)",
        "alter table raw.orders_v2 add column price int default 42",
    ):
        for project in twins:
            project.sql(change)
            project.advance("orders_v2")
        compare(_BUILT)
    compare([])
    for project in twins:
        project.sql("drop table main.report")
        project.history.heads.pop("demo.main.report")
    compare(_BUILT)
    assert candidate.snapshot()[1] == Counter({(1, 42): 2, (2, 42): 1})


def test_failed_materialization_does_not_satisfy_a_retry(twins):
    native, candidate = twins
    for project in twins:
        assert project.run() == _BUILT
        project.sql("drop table raw.orders_v2")
        project.advance("orders_v2")
        for _ in range(2):
            with pytest.raises(RuntimeError, match="dbt command failed: dbt run"):
                project.run()
        project.sql("create table raw.orders_v2 as select 3 as id")
        assert project.run() == _BUILT
    assert candidate.snapshot() == native.snapshot()
    assert candidate.run() == []


def test_changes_with_frozen_catalog_timestamps_restore_duplicate_rows(twins):
    native, candidate = twins
    for project in twins:
        assert project.run() == _BUILT
        project.sql("insert into raw.orders_v2 values (1)")
        project.advance("orders_v2")
    assert candidate.run() == native.run() == _BUILT
    assert candidate.snapshot() == native.snapshot()
    assert candidate.snapshot()[1] == Counter({(1,): 2})
    assert candidate.run() == []
    candidate.sql("delete from main.report")
    candidate.advance("report")
    assert candidate.run() == _BUILT
    assert candidate.snapshot() == native.snapshot()


def test_time_dependent_model_is_always_rewritten(tmp_path):
    model = "{{ config(materialized='table') }}select id, current_timestamp as processed_at from {{ source('raw','orders') }}"
    project = _Project(tmp_path / "clock", reuse=True, model=model)
    assert project.run() == _BUILT
    before = project.sql("select processed_at from main.report")
    assert project.run() == _BUILT
    assert project.sql("select processed_at from main.report") > before
    assert not project.history.requests


def test_second_writer_between_dbt_and_receipt_cannot_be_credited(twins):
    native, candidate = twins

    def erase(command):
        assert command == "run"
        candidate.sql("delete from main.report")
        candidate.advance("report")

    assert candidate.run(after=erase) == _BUILT
    assert not candidate.snapshot()[1]
    assert native.run() == candidate.run() == _BUILT
    assert candidate.snapshot() == native.snapshot()
    assert candidate.run() == []
    assert candidate.calls == ["run", "run", "show"]


def test_change_during_validation_falls_back_to_full_query(twins):
    _, candidate = twins
    assert candidate.run() == _BUILT

    def change(command):
        if command == "show":
            candidate.sql("update raw.orders_v2 set id = 82")
            candidate.advance("orders_v2")

    assert candidate.run(after=change) == _BUILT
    assert candidate.calls == ["run", "show", "run"]
    assert candidate.snapshot()[1] == Counter({(82,): 1})


def test_failed_preview_cannot_hide_a_native_build_failure(twins):
    _, project = twins
    assert project.run() == _BUILT
    project.sql("drop table raw.orders_v2")
    with pytest.raises(RuntimeError, match="dbt command failed: dbt run"):
        project.run()
    assert project.calls == ["run", "show", "run"]


def test_metadata_worker_unavailable_still_builds_once(twins, monkeypatch):
    _, project = twins
    assert project.run() == _BUILT
    start = threading.Thread.start

    def unavailable(_thread):
        monkeypatch.setattr(threading.Thread, "start", start)
        raise RuntimeError("cannot start worker")

    monkeypatch.setattr(threading.Thread, "start", unavailable)
    assert project.run() == _BUILT
    assert project.calls == ["run", "run"]
    assert len(project.history.requests) == 1


def test_receipts_require_an_attributed_build_and_matching_principal(twins):
    _, candidate = twins
    assert candidate.run(with_writer=False) == _BUILT
    assert candidate.run() == _BUILT
    assert candidate.run() == []
    candidate.history.subject = "other"
    assert candidate.run() == _BUILT
    assert candidate.run() == []
    candidate.history.commit("demo.raw.orders_v2", recreate=True)
    assert candidate.run() == _BUILT
    assert candidate.run() == []
    (receipt,) = (candidate.root / "dbt_factory_state/reports").glob("*.json")
    receipt.write_text("{bad json", encoding="utf-8")
    assert candidate.run() == _BUILT


@pytest.mark.parametrize(
    "fault", ["denied", "timeout", "missing", "duplicate", "truncated", "external", "unknown_writer"]
)
def test_uncertain_history_never_authorizes_reuse_or_a_receipt(twins, monkeypatch, fault):
    _, project = twins
    assert project.run() == _BUILT
    (receipt,) = (project.root / "dbt_factory_state/reports").glob("*.json")
    original = receipt.read_bytes()
    observe = project.history.execute_statement

    def unavailable(**request):
        if fault == "denied":
            raise PermissionError()
        if fault == "timeout":
            raise TimeoutError()
        response = observe(**request)
        rows = response.result.data_array
        if fault == "missing":
            rows.pop()
        if fault == "duplicate":
            rows[1] = rows[0]
        if fault == "truncated":
            response.manifest.truncated = True
        if fault == "external":
            rows[1][3] = "EXTERNAL:DELTA"
        if fault == "unknown_writer":
            rows[0][2] = None
        return response

    monkeypatch.setattr(project.history, "execute_statement", unavailable)
    assert project.run() == _BUILT
    assert project.calls == ["run", "run"]
    assert receipt.read_bytes() == original


def test_unwritable_state_does_not_fail_successful_build(twins):
    _, project = twins
    (project.root / "dbt_factory_state").write_text("not a directory", encoding="utf-8")
    assert project.run() == project.run() == _BUILT
    assert project.snapshot()[1] == Counter({(1,): 1})


def test_full_refresh_and_runtime_overrides_cannot_reuse(twins, monkeypatch):
    _, project = twins
    assert project.run() == _BUILT
    project.sql("delete from main.report")
    with monkeypatch.context() as patch:
        patch.setenv("DBT_FULL_REFRESH", "true")
        assert project.run() == _BUILT
    assert project.snapshot()[1] == Counter({(1,): 1})
    params = project.tasks["report_model"]["notebook_task"]["base_parameters"]
    (command,) = json.loads(params["dbt_commands"])
    assert project.run(dbt_commands=json.dumps([command + " --full-refresh"])) == _BUILT
    assert project.run(dbt_factory_plan="region1") == _BUILT
    incomplete = {**json.loads(params["dbt_factory_plan"]), "versions": {}}
    assert project.run(dbt_factory_plan=json.dumps(incomplete)) == _BUILT
    assert len(project.history.requests) == 1


def test_model_edit_invalidates_the_receipt_and_preserves_audit_effects(tmp_path):
    project = _Project(tmp_path / "changes", reuse=True)
    assert project.run() == _BUILT
    assert not project.run()
    path = project.root / "models/report.sql"
    path.write_text(_MODEL.replace("select *", "select id + 10 as id"), encoding="utf-8")
    project.deploy()
    assert project.run() == _BUILT
    assert project.snapshot()[1] == Counter({(11,): 1})
    project.sql("create table main.audit (recorded int)")
    path.write_text(
        _MODEL.replace("'table'", "'table', post_hook='insert into main.audit values (1)'"), encoding="utf-8"
    )
    project.deploy()
    requests = len(project.history.requests)
    assert project.run() == project.run() == _BUILT
    assert project.sql("select count(*) from main.audit") == [(2,)]
    assert len(project.history.requests) == requests


@pytest.mark.parametrize("bundled", [False, True])
def test_validated_parent_still_runs_tests_and_repairs_gate(tmp_path, bundled):
    schema = SOURCES + "models:\n  - name: parent\n    columns:\n      - name: id\n        data_tests: [not_null]\n"
    models = {"parent.sql": _MODEL, "report.sql": "{{ config(materialized='table') }}select * from {{ ref('parent') }}"}
    project = _Project(tmp_path / "gates", reuse=True, models=models, schema=schema, bundled=bundled)
    (gate,) = (key for key in project.tasks if key.endswith("_test"))
    for action in ("parent_model", gate, "report_model"):
        project.run(action)
    assert not project.run("parent_model")
    project.run(gate)
    assert not project.run()
    assert project.calls == ["run", "test", "run", "show", "test", "show"]
    for preview, expected in zip(project.previews, ("model.probe.parent", "model.probe.report"), strict=True):
        assert_preview_selects_model(project.root, preview, expected)
    project.sql("update raw.orders_v2 set id = null")
    project.advance("orders_v2")
    assert project.run("parent_model") == ["model.probe.parent"]
    with pytest.raises(RuntimeError, match="dbt command failed: dbt test"):
        project.run(gate)
    project.sql("update raw.orders_v2 set id = 3")
    project.advance("orders_v2")
    project.run("parent_model")
    project.run(gate)
    assert project.run() == _BUILT
    assert project.snapshot()[1] == Counter({(3,): 1})


def test_shadow_compares_native_output_even_when_observations_stay_constant(native_project):
    native = native_project
    metrics = {}
    assert run_shadow(native.run, lambda: pytest.fail("unexpected target read"), metrics, proposed=False) == _BUILT
    assert not metrics["proposed"] and metrics["comparison"] == "not_proposed"
    for change, expected in (
        ("select 1", "match"),
        ("insert into raw.orders_v2 values (1)", "rows_differ"),
        ("alter table raw.orders_v2 alter column id type bigint", "schema_differs"),
        ("delete from main.report", "rows_differ"),
    ):
        native.sql(change)
        assert run_shadow(native.run, native.snapshot, metrics, proposed=True) == _BUILT
        assert metrics["comparison"] == expected
    native.sql("drop table raw.orders_v2")
    with pytest.raises(RuntimeError, match="dbt command failed: dbt run"):
        run_shadow(native.run, native.snapshot, metrics, proposed=True)
    assert metrics["proposed"] and metrics["comparison"] == "native_failed"


@pytest.mark.parametrize("failed_read", [1, 2])
def test_shadow_does_not_count_incomplete_checks_or_retry_dbt(native_project, failed_read):
    native = native_project
    calls = []
    metrics = {}
    assert native.run() == _BUILT

    def snapshot():
        calls.append("snapshot")
        if calls.count("snapshot") == failed_read:
            raise RuntimeError("private details")
        return native.snapshot()

    def build():
        calls.append("dbt")
        return native.run()

    assert run_shadow(build, snapshot, metrics, proposed=True) == _BUILT
    assert calls.count("dbt") == 1
    assert metrics["comparison"] == "unverified"
    assert "private details" not in json.dumps(metrics)


@pytest.mark.parametrize(
    ("query", "eligible"),
    [
        (
            "with orders as (select * from {source}), totals as ("
            "select id, sum(coalesce(cast(id as decimal(18,2)), 0)) as amount from orders "
            "where id >= 0 and id is not null group by id having count(distinct id) > 0) "
            "select orders.id, case when amount > 50 then 'large' else 'small' end as tier "
            "from orders left join totals as paid on orders.id = paid.id",
            True,
        ),
        ('select * from {source} union all select * from "demo.raw.orders_v2"', False),
        (
            "with hidden as (select * from {source}) select * from hidden union all select * from demo.main.hidden",
            False,
        ),
        ("with entries as (select * from {source} limit 1) select * from entries", False),
        ("with entries as (select random() as score from {source}) select * from entries", False),
        ("select user as owner from {source}", False),
        ("select current_schema as origin from {source}", False),
        ("with entries as (select id as user from {source}) select entries.user from entries", True),
    ],
)
def test_shadow_sql_boundary_on_materialized_models(tmp_path, monkeypatch, query, eligible):
    monkeypatch.setenv("DBT_SEND_ANONYMOUS_USAGE_STATS", "false")
    model = "{{ config(materialized='table') }}\n" + query.format(source="{{ source('raw', 'orders') }}")
    native = _Project(tmp_path / "native", reuse=False, model=model)
    native.sql('create table main."demo.raw.orders_v2" as select 2 as id; create table main.hidden as select 3 as id')
    assert native.run() == _BUILT
    source = native.manifest["sources"]["source.probe.raw.orders"]
    inputs = [".".join((source["database"], source["schema"], source["identifier"]))]
    dialect = native.manifest["metadata"]["adapter_type"]
    assert supports_query(native.compiled, dialect, inputs) is eligible
