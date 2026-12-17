"""Generate and run the factory's actual notebook artifacts in disposable projects."""

import json
import os
import re
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
import yaml

from databricks_dbt_factory.main import main
from tests.integration.test_selector_against_dbt import _StubWorkspaceClient, _notebook_dbutils

TABLE = "{{ config(materialized='table') }}\n"
SOURCE = "{{ source('raw', 'orders') }}"
ORDERS = TABLE + "select * from " + SOURCE
SOURCES = """\
version: 2
sources:
  - name: raw
    tables:
      - name: orders
        identifier: orders_v2
"""
PROFILE = """\
probe:
  target: dev
  outputs:
    dev:
      type: databricks
      host: "{{ env_var('DBT_HOST') }}"
      token: "{{ env_var('DBT_ACCESS_TOKEN') }}"
      http_path: /sql/1.0/warehouses/0123456789abcdef
      catalog: demo
      schema: reporting
      threads: 1
"""


def generate(root: Path, *extra: str) -> dict:
    """Run the real CLI and return tasks keyed by their generated names."""
    template = root / "template.yml"
    template.write_text("resources:\n  jobs:\n    reports:\n      name: Reports\n", encoding="utf-8")
    output = root / "job.yml"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            sys,
            "argv",
            [
                "databricks_dbt_factory",
                "--dbt-manifest-path",
                str(root / "target" / "manifest.json"),
                "--input-job-spec-path",
                str(template),
                "--target-job-spec-path",
                str(output),
                "--target",
                "dev",
                "--profiles-directory",
                ".",
                *extra,
            ],
        )
        main()
    job = yaml.safe_load(output.read_bytes())["resources"]["jobs"]["reports"]
    return {task["task_key"]: task for task in job["tasks"]}


def execute(root: Path, task: dict, workspace, **overrides) -> dict:
    notebook = task["notebook_task"]
    parameters = {**notebook["base_parameters"], **overrides}
    if "dbt_factory_state" in parameters:
        parameters["dbt_factory_state"] = parameters["dbt_factory_state"].replace("${workspace.root_path}", str(root))
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(root)
        patch.setattr("databricks.sdk.WorkspaceClient", lambda **_kwargs: workspace)
        patch.setattr("databricks.sdk.core.Config", SimpleNamespace)
        for name in ("DBT_HOST", "DBT_ACCESS_TOKEN", "DBT_TARGET_PATH", "DBT_LOG_PATH"):
            if name in os.environ:
                patch.setenv(name, os.environ[name])
                if name in {"DBT_TARGET_PATH", "DBT_LOG_PATH"}:
                    patch.delenv(name)
        return runpy.run_path(
            str(root / notebook["notebook_path"]), init_globals={"dbutils": _notebook_dbutils(parameters)}
        )


def candidates(tasks: dict) -> set[str]:
    return {
        key
        for key, task in tasks.items()
        if "dbt_factory_plan" in task.get("notebook_task", {}).get("base_parameters", {})
    }


def plan(task: dict) -> dict:
    return json.loads(task["notebook_task"]["base_parameters"]["dbt_factory_plan"])


class History:
    """Stand in for the SQL warehouse. Catalog timestamps deliberately never advance."""

    def __init__(self):
        self.subject = "analyst"
        self.heads: dict[str, tuple[int, str]] = {}
        self.requests: list[dict] = []
        self.workspace = _StubWorkspaceClient()
        self.workspace.get_workspace_id = lambda: 1234
        self.workspace.statement_execution = self

    def commit(self, name: str, *, recreate=False) -> str:
        writer = str(uuid4())
        previous = self.heads.get(name, (-1, ""))[0]
        self.heads[name] = (0 if recreate else previous + 1, writer)
        return writer

    def execute_statement(self, **request):
        self.requests.append(request)
        rows = []
        for name in re.findall(
            r"SELECT '([a-z0-9_.]+)' AS model, version, queryHistoryStatementId", request["statement"]
        ):
            if name in self.heads:
                version, writer = self.heads[name]
                rows.append([name, str(version), writer, "commit", "0"])
                rows.append([name, "-1", self.subject, "MANAGED:DELTA", "101"])
        columns = [SimpleNamespace(name=name) for name in ("model", "version", "writer", "kind", "altered")]
        return SimpleNamespace(
            status=SimpleNamespace(state=SimpleNamespace(value="SUCCEEDED")),
            manifest=SimpleNamespace(
                truncated=False, total_chunk_count=1, total_row_count=len(rows), schema=SimpleNamespace(columns=columns)
            ),
            result=SimpleNamespace(data_array=rows, next_chunk_index=None),
        )
