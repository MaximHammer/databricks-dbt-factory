"""Compare real notebook materializations in independent local dbt projects."""

import json
from collections import Counter
from pathlib import Path

import duckdb
import pytest
from dbt.cli.main import dbtRunner

from tests.integration.state_shadow import run_shadow
from tests.integration.state_sql import supports_query
from tests.integration.test_selector_against_dbt import (
    _UPSTREAM_SOURCES_YML,
    _execute_notebook_parameters,
    _parse,
    _upstream_tasks,
    _write_project,
)

_MODEL = "{{ config(materialized='table') }}\nselect * from {{ source('raw', 'orders') }}\n"
_BUILT = ["model.probe.report"]


class _Project:
    def __init__(self, root: Path, reuse: bool, model: str = _MODEL):
        root.mkdir()
        self.root = root
        self.database = root / "demo.duckdb"
        self.compiled = ""
        _write_project(root, {"report.sql": model}, schema_yml=_UPSTREAM_SOURCES_YML)
        (root / "profiles.yml").write_text(
            "probe:\n  target: dev\n  outputs:\n    dev:\n      type: duckdb\n"
            f"      path: {json.dumps(str(self.database))}\n      threads: 1\n",
            encoding="utf-8",
        )
        self.sql("""
            create schema raw;
            create table raw.orders_v2 as select 1 as id;
            create table raw.clock (table_name varchar, last_altered timestamp);
            insert into raw.clock values ('orders_v2', '2025-01-01'), ('report', '2025-01-01');
            create view raw.observations as
                select table_catalog, table_schema, table_name, 'MANAGED' as table_type, last_altered
                from information_schema.tables join raw.clock using (table_name);
            create macro unix_micros(moment) as epoch_us(moment);
        """)
        self.manifest = _parse(root)
        task = _upstream_tasks(root, root / "state" if reuse else None)["report_model"]
        self.parameters = task["notebook_task"]["base_parameters"]

    def sql(self, statement: str, *params: str):
        with duckdb.connect(str(self.database)) as connection:
            return connection.execute(statement, params or None).fetchall()

    def advance(self, table: str):
        self.sql("update raw.clock set last_altered = last_altered + interval 1 second where table_name = ?", table)

    def run(self) -> list[str]:
        """Only substitute the UC metadata relation; dbt executes the generated commands and writes real artifacts."""
        project = self
        built = []

        class _LocalRunner(dbtRunner):
            def invoke(self, args, **kwargs):
                if args[0] == "show":
                    args = list(args)
                    index = args.index("--inline") + 1
                    args[index] = args[index].replace("system.information_schema.tables", "raw.observations")
                result = super().invoke(args, **kwargs)
                if args[0] == "run" and result.success:
                    models = [entry.node.unique_id for entry in result.result.results if entry.status == "success"]
                    if models:
                        built.extend(models)
                        project.compiled = result.result.results[0].node.compiled_code
                        project.advance("report")
                return result

        with pytest.MonkeyPatch.context() as execution:
            execution.setattr("dbt.cli.main.dbtRunner", _LocalRunner)
            _execute_notebook_parameters(execution, self.root, self.parameters)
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


def test_shadow_flags_the_timestamp_only_skip_on_a_source_write_without_a_clock_tick(twins):
    native, candidate = twins
    for project in twins:
        assert project.run() == _BUILT
        project.sql("insert into raw.orders_v2 values (1)")
    metrics = {}
    assert run_shadow(native.run, native.snapshot, metrics, proposed=not candidate.run()) == _BUILT
    assert metrics["proposed"] and metrics["comparison"] == "rows_differ"
    assert candidate.snapshot()[1] == Counter({(1,): 1})
    assert native.snapshot()[1] == Counter({(1,): 2})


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
