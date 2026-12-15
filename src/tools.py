"""Tool registry backed by SQLite database, safe AST math, and external REST API."""

from __future__ import annotations

import ast
import json
import operator
import sqlite3
import urllib.request
from pathlib import Path
from typing import Any, Callable


DB_PATH = Path(__file__).resolve().parent.parent / "agent_memory.db"

_ALLOWED_OPS: dict[type, Callable[..., float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
}


def init_db(db_path: Path = DB_PATH) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS tasks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                priority TEXT NOT NULL DEFAULT 'Medium',
                status TEXT NOT NULL DEFAULT 'pending'
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS agent_memory (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
            """
        )
        cur = conn.execute("SELECT COUNT(*) FROM tasks")
        if cur.fetchone()[0] == 0:
            conn.executemany(
                "INSERT INTO tasks (title, priority, status) VALUES (?, ?, ?)",
                [
                    ("Complete Module 04 RAG Repo", "High", "done"),
                    ("Build Module 05 Tool-Calling Agent", "High", "in_progress"),
                    ("Deploy Module 06 Capstone App", "High", "pending"),
                ],
            )
        conn.commit()
    finally:
        conn.close()


def _eval_ast(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_OPS:
        return _ALLOWED_OPS[type(node.op)](_eval_ast(node.left), _eval_ast(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_OPS:
        return _ALLOWED_OPS[type(node.op)](_eval_ast(node.operand))
    raise ValueError("Unsupported mathematical expression.")


def calculate(expression: str) -> dict[str, Any]:
    """Safely evaluate a numeric arithmetic expression using Python AST."""
    tree = ast.parse(expression.strip(), mode="eval")
    result = _eval_ast(tree.body)
    return {"expression": expression, "result": round(result, 6)}


def query_tasks(status: str = "all", db_path: Path = DB_PATH) -> dict[str, Any]:
    """Read tasks from the local SQLite database, optionally filtered by status."""
    init_db(db_path)
    conn = sqlite3.connect(db_path)
    try:
        conn.row_factory = sqlite3.Row
        if status == "all":
            rows = conn.execute("SELECT id, title, priority, status FROM tasks ORDER BY id").fetchall()
        else:
            rows = conn.execute(
                "SELECT id, title, priority, status FROM tasks WHERE status = ? ORDER BY id",
                (status,),
            ).fetchall()
    finally:
        conn.close()
    return {"count": len(rows), "tasks": [dict(r) for r in rows]}


def create_task(title: str, priority: str = "Medium", db_path: Path = DB_PATH) -> dict[str, Any]:
    """Insert a new task into the local SQLite database."""
    if not title.strip():
        raise ValueError("Task title cannot be empty.")
    clean_priority = priority if priority in {"Low", "Medium", "High"} else "Medium"
    init_db(db_path)
    conn = sqlite3.connect(db_path)
    try:
        cur = conn.execute(
            "INSERT INTO tasks (title, priority, status) VALUES (?, ?, 'pending')",
            (title.strip(), clean_priority),
        )
        conn.commit()
        task_id = cur.lastrowid
    finally:
        conn.close()
    return {"created": True, "id": task_id, "title": title.strip(), "priority": clean_priority}


def fetch_github_repo_info(repo: str = "octocat/Hello-World") -> dict[str, Any]:
    """Fetch public GitHub repository metadata via REST API with offline fallback."""
    if "/" not in repo or any(ch in repo for ch in " ;&|$"):
        raise ValueError("Repository must be in 'owner/name' format.")
    url = f"https://api.github.com/repos/{repo.strip()}"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Codomax-GenAI-Agent"})
        with urllib.request.urlopen(req, timeout=4) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return {
            "repo": data.get("full_name", repo),
            "stars": data.get("stargazers_count", 0),
            "language": data.get("language", "Unknown"),
            "source": "live-github-api",
        }
    except Exception:
        return {
            "repo": repo,
            "stars": 2500,
            "language": "Python",
            "source": "offline-api-fallback",
        }


TOOL_REGISTRY: dict[str, Callable[..., dict[str, Any]]] = {
    "calculate": calculate,
    "query_tasks": query_tasks,
    "create_task": create_task,
    "fetch_github_repo_info": fetch_github_repo_info,
}
