"""A bounded arithmetic tool. Never execute user-provided Python code."""

import ast
import math
import operator


OPERATORS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
             ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod}


def calculate(expression: str) -> int | float:
    """Evaluate basic arithmetic by walking an allowlisted syntax tree."""
    if not expression.strip() or len(expression) > 200:
        raise ValueError("expression must contain 1–200 characters")
    tree = ast.parse(expression, mode="eval")
    if sum(1 for _ in ast.walk(tree)) > 64:
        raise ValueError("expression is too complex")

    def bounded(value: int | float) -> int | float:
        if abs(value) > 10**12 or not math.isfinite(value):
            raise ValueError("number exceeds calculator bounds")
        return value

    def visit(node: ast.AST) -> int | float:
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return bounded(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
            return bounded(OPERATORS[type(node.op)](visit(node.left), visit(node.right)))
        if isinstance(node, ast.UnaryOp) and type(node.op) in (ast.UAdd, ast.USub):
            value = visit(node.operand)
            return bounded(-value if isinstance(node.op, ast.USub) else value)
        raise ValueError("only basic arithmetic is allowed")

    return visit(tree.body)
