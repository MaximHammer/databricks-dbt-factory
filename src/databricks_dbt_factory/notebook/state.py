import hashlib
import re
import threading
import time
from concurrent.futures import Future
from importlib.metadata import version
from typing import NamedTuple
from uuid import UUID, uuid4


class Observation(NamedTuple):
    path: Path
    pending: dict
    target: list | None
    reusable: bool


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _writer(value):
    if not isinstance(value, str) or value != str(UUID(value)) or not UUID(value).int:
        raise ValueError("Unknown statement ID")
    return value


def _read_receipt(path, identity):
    try:
        data = json.loads(path.read_bytes())
        payload = data["receipt"]
        if data["checksum"] == _digest(payload) and payload["identity"] == identity:
            _writer(payload["writer"])
            return payload
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def _publish(path, payload):
    path.parent.mkdir(exist_ok=True, parents=True)
    temporary = path.with_suffix(f".{uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps({"receipt": payload, "checksum": _digest(payload)}), encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _history_query(names):
    if not names or len(names) > 32 or len(names) != len(set(names)):
        raise ValueError("Unsupported observation set")
    statements, relations = [], []
    for name in names:
        parts = name.split(".")
        if len(parts) != 3 or not all(re.fullmatch(r"[a-z_][a-z_0-9]*", part) for part in parts):
            raise ValueError("Unsupported relation")
        table = ".".join(f"`{part}`" for part in parts)
        relations.append(repr(tuple(parts)))
        statements.append(
            f"SELECT '{name}' AS model, version, queryHistoryStatementId AS writer, 'commit' AS kind, 0 AS altered "
            f"FROM (DESCRIBE HISTORY {table} LIMIT 1)"
        )
    statements.append(f"""SELECT concat_ws('.', table_catalog, table_schema, table_name) AS model,
            CAST(-1 AS BIGINT) AS version, current_user() AS writer,
            concat(table_type, ':', data_source_format) AS kind, unix_micros(last_altered) AS altered
       FROM system.information_schema.tables
       LEFT ANTI JOIN system.information_schema.row_filters USING(table_catalog, table_schema, table_name)
       LEFT ANTI JOIN system.information_schema.column_masks USING(table_catalog, table_schema, table_name)
      WHERE (table_catalog, table_schema, table_name) IN ({",".join(relations)})""")
    return "\nUNION ALL\n".join(statements)


def _heads(names, response):
    manifest = response.manifest
    rows = response.result.data_array
    if (
        response.status.state.value != "SUCCEEDED"
        or manifest.truncated
        or manifest.total_chunk_count != 1
        or response.result.next_chunk_index is not None
        or manifest.total_row_count != len(rows)
        or len(rows) != 2 * len(names)
        or [column.name for column in manifest.schema.columns] != ["model", "version", "writer", "kind", "altered"]
    ):
        raise ValueError("Incomplete observation")
    commits, guards = {}, {}
    for name, number, writer, kind, altered in rows:
        if name not in names:
            raise ValueError("Unknown relation")
        if kind == "commit" and name not in commits and re.fullmatch(r"0|[1-9][0-9]*", str(number)):
            commits[name] = [int(number), _writer(writer)]
        elif kind == "MANAGED:DELTA" and name not in guards and str(number) == "-1":
            if not isinstance(writer, str) or not writer.strip() or not re.fullmatch(r"[1-9][0-9]*", str(altered)):
                raise ValueError("Unknown principal or catalog metadata")
            guards[name] = (writer, int(altered))
        else:
            raise ValueError("Duplicate or unsupported metadata")
    principals = {guard[0] for guard in guards.values()}
    if len(principals) != 1 or set(names) != commits.keys() or set(names) != guards.keys():
        raise ValueError("Inconsistent observation")
    return _digest(principals.pop()), {name: [*head, guards[name][1]] for name, head in commits.items()}


def _probe(workspace, plan, folder, expired):
    from databricks.sdk.service.sql import ExecuteStatementRequestOnWaitTimeout

    if not folder.is_absolute() or folder.parent.name != "dbt_factory_state":
        raise ValueError("Missing deployment directory")
    if plan["host"] not in (None, os.environ["DBT_HOST"]) or not os.environ["DBT_HOST"]:
        raise ValueError("Different workspace")
    if any(version(package) != expected for package, expected in plan["versions"].items()):
        raise ValueError("Different dbt environment")
    for name in ("dbt_project.yml", "profiles.yml"):
        if hashlib.sha256(Path(name).read_bytes()).hexdigest() != plan["files"][name]:
            raise ValueError("Changed project or profile")
    if expired():
        raise TimeoutError()
    org = int(workspace.get_workspace_id())
    if org <= 0:
        raise ValueError("Unknown workspace")
    identity = _digest([org, os.environ["DBT_HOST"], plan])
    path = folder / (_digest([plan["node"], plan["own"]]) + ".json")
    prior = _read_receipt(path, identity)
    names = plan["inputs"] + ([plan["own"]] if prior else [])
    statement = _history_query(names)
    if expired():
        raise TimeoutError()
    response = workspace.statement_execution.execute_statement(
        warehouse_id=plan["warehouse"],
        statement=statement,
        wait_timeout="5s",
        on_wait_timeout=ExecuteStatementRequestOnWaitTimeout.CANCEL,
        row_limit=2 * len(names) + 1,
        byte_limit=262144,
    )
    subject, heads = _heads(names, response)
    target = heads.pop(plan["own"], None)
    pending = {"identity": identity, "subject": subject, "inputs": heads}
    reusable = target is not None and prior == {**pending, "writer": target[1]}
    return Observation(path, pending, target, reusable)


def _start_probe(workspace, plan, folder, timeout):
    """Overlap read-only metadata access with dbt imports. Late workers cannot run dbt or publish."""
    stop = threading.Event()
    deadline = time.monotonic() + timeout
    future = Future()

    def expired():
        return stop.is_set() or time.monotonic() >= deadline

    def read():
        try:
            future.set_result(_probe(workspace, plan, folder, expired))
        except Exception as error:
            future.set_exception(error)

    def finish(grace):
        try:
            checked = future.result(timeout=max(0, min(grace, deadline - time.monotonic())))
            return None if expired() else checked
        except Exception as error:
            print(f"[dbt-factory] metadata unavailable ({type(error).__name__}); building")
            return None
        finally:
            stop.set()

    try:
        threading.Thread(target=read, daemon=True).start()
    except (OSError, RuntimeError) as error:
        future.set_exception(error)
    return finish


def _checked_entry(plan, answer, *, preview=False):
    if not answer.success:
        raise ValueError("Unsuccessful command")
    (entry,) = answer.result.results
    node = entry.node
    if str(entry.status) != "success" or node.unique_id != plan["node"] or node.relation_name != plan["relation"]:
        raise ValueError("Unexpected model result")
    sql = node.compiled_code.strip()
    if preview:
        if not sql.endswith("limit 0") or len(entry.agate_table) != 0:
            raise ValueError("Unexpected preview")
        sql = sql.removesuffix("limit 0").strip()
    if hashlib.sha256(sql.encode()).hexdigest() != plan["rendered"]:
        raise ValueError("Unexpected compiled query")
    return entry


def _validated_result(workspace, plan, folder, runner, checked):
    """Bind the exact selector without replacing its table, then recheck the complete observation."""
    try:
        (args,) = _commands()
        if args[:2] != ["run", "--select"]:
            return None
        answer = runner.invoke(
            [
                "show",
                *args[1:],
                "--indirect-selection",
                "empty",
                "--limit",
                "0",
                "--output",
                "json",
                "--no-populate-cache",
            ]
        )
        _checked_entry(plan, answer, preview=True)
        if _start_probe(workspace, plan, folder, 6)(6) == checked:
            print(f"[dbt-factory] reusing {plan['node']}: inputs and output writer unchanged")
            return answer
    except Exception as error:
        print(f"[dbt-factory] validation unavailable ({type(error).__name__}); building")
    return None


def _execute(workspace, plan, folder):
    finish = _start_probe(workspace, plan, folder, 9) if plan else None
    runner, artifact = _load_runner()
    checked = finish(0.35) if finish else None
    if (
        not checked
        or not artifact
        or hashlib.sha256(artifact).hexdigest() != plan["files"].get("target/partial_parse.msgpack")
    ):
        return _run_commands(runner)
    if checked.reusable:
        answer = _validated_result(workspace, plan, folder, runner, checked)
        if answer is not None:
            return answer
        fresh_runner, _ = _load_runner()
        return _run_commands(fresh_runner)
    answer = _run_commands(runner)
    try:
        entry = _checked_entry(plan, answer)
        writer = _writer(entry.adapter_response["query_id"])
        _publish(checked.path, {**checked.pending, "writer": writer})
    except Exception as error:
        print(f"[dbt-factory] build not recorded ({type(error).__name__})")
    return answer


def _settings():
    allowed = {"DBT_HOST", "DBT_ACCESS_TOKEN", "DBT_SEND_ANONYMOUS_USAGE_STATS", "DBT_USE_COLORS"}
    if any(name.startswith("DBT_") and name not in allowed for name in os.environ):
        return None, None
    try:
        dbutils.widgets.text("dbt_factory_plan", "")
        dbutils.widgets.text("dbt_factory_state", "")
        plan = json.loads(dbutils.widgets.get("dbt_factory_plan"))
        if not isinstance(plan, dict):
            return None, None
        checks = {key: value for key, value in plan.items() if key != "invocation"}
        if plan.get("invocation") != _digest([dbt_commands, project_directory, profiles_directory, checks]):
            return None, None
        return plan, Path(dbutils.widgets.get("dbt_factory_state"))
    except (TypeError, ValueError, RecursionError):
        return None, None


def _workspace():
    try:
        from databricks.sdk.core import Config

        return WorkspaceClient(config=Config(http_timeout_seconds=6, retry_timeout_seconds=1))
    except (ImportError, TypeError, ValueError):
        return WorkspaceClient()


_plan, _folder = _settings()
_client = _workspace()
with _environment(_client) as _parsed:
    result = _execute(_client, _plan, _folder)
