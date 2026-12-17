"""Recognize a bounded set of literal dbt templates and physical SQL reads."""

import sqlglot
from jinja2 import Environment, nodes
from sqlglot import exp
from sqlglot.optimizer.scope import traverse_scope

_ENVIRONMENT = Environment()
_SESSION_VALUES = {"user", "current_schema", "current_catalog", "session_user", "current_user"}
_SUPPORTED = {
    exp.Add,
    exp.Alias,
    exp.And,
    exp.CTE,
    exp.Case,
    exp.Cast,
    exp.Coalesce,
    exp.Column,
    exp.Count,
    exp.DataType,
    exp.DataTypeParam,
    exp.Distinct,
    exp.EQ,
    exp.From,
    exp.GT,
    exp.GTE,
    exp.Group,
    exp.Having,
    exp.Identifier,
    exp.If,
    exp.Is,
    exp.Join,
    exp.LT,
    exp.LTE,
    exp.Literal,
    exp.Mul,
    exp.NEQ,
    exp.Not,
    exp.Null,
    exp.Or,
    exp.Paren,
    exp.Select,
    exp.Star,
    exp.Sub,
    exp.Sum,
    exp.Table,
    exp.TableAlias,
    exp.Union,
    exp.Where,
    exp.With,
}


def _literal_call(call: nodes.Call, dependencies: dict) -> str:
    if not isinstance(call.node, nodes.Name) or call.dyn_args or call.dyn_kwargs:
        raise ValueError("Dynamic template call")
    name = call.node.name
    if (
        name == "config"
        and not call.args
        and all(
            option.key in {"materialized", "file_format", "alias"} and isinstance(option.value, nodes.Const)
            for option in call.kwargs
        )
    ):
        return ""
    if name not in ("ref", "source") or call.kwargs:
        raise ValueError("Non-literal dependency")
    values = []
    for argument in call.args:
        if not isinstance(argument, nodes.Const) or not isinstance(argument.value, str):
            raise ValueError("Non-literal dependency")
        values.append(argument.value)
    (relation,) = dependencies[(name, *values)]
    return relation


def literal_query(template: str, dependencies: dict) -> str:
    """Predict the compiled SQL without executing user code. The runner must confirm it verbatim."""
    parts = []
    for block in _ENVIRONMENT.parse(template).body:
        if not isinstance(block, nodes.Output):
            raise ValueError("Dynamic template block")
        for element in block.nodes:
            if isinstance(element, nodes.TemplateData):
                parts.append(element.data)
            elif isinstance(element, nodes.Call):
                parts.append(_literal_call(element, dependencies))
            else:
                raise ValueError("Unsupported template expression")
    return "".join(parts).strip()


def _supported(expression: exp.Expr) -> bool:
    if type(expression) not in _SUPPORTED:
        return False
    if isinstance(expression, exp.Identifier) and expression.name.lower().startswith("_metadata"):
        return False
    if isinstance(expression, exp.Column) and not expression.table:
        return (
            not expression.this.args.get("quoted")
            and not expression.name.lower().startswith("current_")
            and expression.name.lower() not in _SESSION_VALUES
        )
    if isinstance(expression, exp.With):
        return not expression.args.get("recursive")
    if isinstance(expression, exp.DataType):
        return expression.this in {exp.DataType.Type.INT, exp.DataType.Type.BIGINT, exp.DataType.Type.DECIMAL}
    return True


def _known_reads(tree: exp.Expression, inputs: list[str]) -> bool:
    """Resolve CTEs in their own scope; keep quoted identifiers distinct from multipart names."""
    physical = set()
    unseen = {id(table) for table in tree.find_all(exp.Table)}
    for scope in traverse_scope(tree):
        for table in scope.tables:
            unseen.discard(id(table))
            parts = tuple(part.name.lower() for part in table.parts)
            if len(parts) == 1 and table.name in scope.cte_sources:
                continue
            if len(parts) != 3:
                return False
            physical.add(parts)
    return not unseen and physical == {tuple(name.lower().split(".")) for name in inputs}


def supports_query(sql: str, dialect: str, inputs: list[str]) -> bool:
    """Check one rendered SELECT against the model's complete declared physical input set."""
    if not inputs or not sql or any(token in sql for token in ("{", "}", ";", "/*+", "$")):
        return False
    try:
        (tree,) = sqlglot.parse(sql, read=dialect)
        if not isinstance(tree, (exp.Select, exp.Union)) or not all(_supported(expr) for expr in tree.walk()):
            return False
        return _known_reads(tree, inputs)
    except (sqlglot.errors.SqlglotError, ValueError, RecursionError):
        return False
