"""AI Agent implementing Understand -> Decide -> Use Tool -> Process Result -> Respond."""

from __future__ import annotations

import json
import os
import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tools import DB_PATH, TOOL_REGISTRY, init_db

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


BLOCKED_TERMS = ("drop table", "rm -rf", "__import__", "os.system")


@dataclass
class AgentState:
    short_term_history: list[dict[str, str]] = field(default_factory=list)
    tool_observations: list[dict[str, Any]] = field(default_factory=list)
    steps_taken: int = 0
    max_steps: int = 5
    db_path: Path = DB_PATH

    def save_memory(self, key: str, value: str) -> None:
        init_db(self.db_path)
        conn = sqlite3.connect(self.db_path)
        try:
            conn.execute(
                "INSERT INTO agent_memory (key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, value),
            )
            conn.commit()
        finally:
            conn.close()

    def load_memory(self, key: str) -> str | None:
        init_db(self.db_path)
        conn = sqlite3.connect(self.db_path)
        try:
            row = conn.execute("SELECT value FROM agent_memory WHERE key = ?", (key,)).fetchone()
        finally:
            conn.close()
        return row[0] if row else None


class WorkflowAgent:
    """Multi-step tool-calling AI Agent with state management and safety guardrails."""

    def __init__(self, state: AgentState | None = None):
        self.state = state or AgentState()

    @staticmethod
    def _safety_check(user_goal: str) -> None:
        lower = user_goal.lower()
        for term in BLOCKED_TERMS:
            if term in lower:
                raise ValueError(f"Agent safety guardrail blocked potentially unsafe request ({term}).")

    def _execute_tool(self, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        if tool_name not in TOOL_REGISTRY:
            raise ValueError(f"Tool '{tool_name}' is not in the approved allowlist.")
        fn = TOOL_REGISTRY[tool_name]
        if tool_name in {"query_tasks", "create_task"}:
            args = {**args, "db_path": self.state.db_path}
        return fn(**args)

    def _offline_plan_actions(self, goal: str) -> list[tuple[str, dict[str, Any]]]:
        """Deterministic multi-step planner when no external LLM API key is configured."""
        lower = goal.lower()
        plan: list[tuple[str, dict[str, Any]]] = []

        if "add task" in lower or "create task" in lower:
            match = re.search(r"(?:add|create)\s+task[:\s]+(.+?)(?:\s+and\s+|\s*$)", goal, re.IGNORECASE)
            title = match.group(1).strip(" .\"'") if match else "Review AI Agent Output"
            priority = "High" if "high" in lower else "Medium"
            plan.append(("create_task", {"title": title, "priority": priority}))

        if any(k in lower for k in ("list", "show", "query", "todo", "pending")) and ("task" in lower or "todo" in lower):
            status = "pending" if "pending" in lower and "all" not in lower else "all"
            plan.append(("query_tasks", {"status": status}))

        math_match = re.search(r"(\d+(?:\.\d+)?\s*[\+\-\*\/]\s*\d+(?:\.\d+)?(?:\s*[\+\-\*\/]\s*\d+(?:\.\d+)?)*)", goal)
        if math_match or "calculate" in lower or "cost" in lower:
            expr = math_match.group(1) if math_match else "25 * 4 + 12"
            plan.append(("calculate", {"expression": expr}))

        repo_match = re.search(r"([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)", goal)
        if "github" in lower or "repo" in lower or repo_match:
            plan.append(("fetch_github_repo_info", {"repo": repo_match.group(1) if repo_match else "langchain-ai/langchain"}))

        return plan

    def _llm_decide_next_step(self, goal: str, trace: list[dict[str, Any]]) -> dict[str, Any] | None:
        """Ask Gemini or OpenAI for next JSON tool decision when an API key is configured."""
        gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
        openai_key = os.getenv("OPENAI_API_KEY", "").strip()
        if not (gemini_key or openai_key):
            return None

        system = (
            "You are a multi-step AI Agent. Available tools:\n"
            "- query_tasks(status='all'|'pending'|'done')\n"
            "- create_task(title, priority='Low'|'Medium'|'High')\n"
            "- calculate(expression)\n"
            "- fetch_github_repo_info(repo='owner/name')\n\n"
            "Return valid JSON only: either "
            '{"action": "tool", "tool_name": "...", "args": {...}, "thought": "..."} '
            'or {"action": "final", "answer": "...", "thought": "..."}.'
        )
        user_msg = f"Goal: {goal}\nObservations so far: {json.dumps(trace)}"

        if gemini_key:
            from google import genai
            from google.genai import types
            client = genai.Client(api_key=gemini_key)
            resp = client.models.generate_content(
                model=os.getenv("LLM_MODEL", "gemini-2.5-flash"),
                contents=user_msg,
                config=types.GenerateContentConfig(
                    system_instruction=system,
                    temperature=0.1,
                    response_mime_type="application/json",
                ),
            )
            return json.loads(resp.text)

        from openai import OpenAI
        client = OpenAI(api_key=openai_key)
        resp = client.chat.completions.create(
            model=os.getenv("LLM_MODEL", "gpt-4o-mini"),
            temperature=0.1,
            response_format={"type": "json_object"},
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user_msg}],
        )
        return json.loads(resp.choices[0].message.content or "{}")

    def run(self, user_goal: str) -> dict[str, Any]:
        """Execute full agent lifecycle with step budget enforcement."""
        self._safety_check(user_goal)
        self.state.steps_taken = 0
        self.state.short_term_history.append({"role": "user", "content": user_goal})

        trace: list[dict[str, Any]] = [
            {"stage": "Understand Task", "detail": f"Parsed goal: {user_goal}"}
        ]

        # Live LLM planning loop if API key exists
        if os.getenv("GEMINI_API_KEY", "").strip() or os.getenv("OPENAI_API_KEY", "").strip():
            mode = "live-llm-agent"
            final_answer = ""
            while self.state.steps_taken < self.state.max_steps:
                self.state.steps_taken += 1
                decision = self._llm_decide_next_step(user_goal, trace)
                if not decision or decision.get("action") == "final":
                    trace.append({"stage": "Decide Action", "detail": decision.get("thought", "Goal satisfied") if decision else "Done"})
                    final_answer = (decision or {}).get("answer", "Completed workflow.")
                    break
                tool_name = decision["tool_name"]
                args = decision.get("args", {})
                trace.append({"stage": "Decide Action", "detail": f"Select tool `{tool_name}` with {args}"})
                result = self._execute_tool(tool_name, args)
                self.state.tool_observations.append({"tool": tool_name, "result": result})
                trace.append({"stage": "Use Tool", "tool": tool_name, "args": args})
                trace.append({"stage": "Process Result", "result": result})
            if not final_answer:
                final_answer = f"Stopped at safety step budget ({self.state.max_steps} steps). Observations: {json.dumps(self.state.tool_observations[-2:])}"
        else:
            mode = "offline-react-agent"
            planned = self._offline_plan_actions(user_goal)
            for tool_name, args in planned:
                if self.state.steps_taken >= self.state.max_steps:
                    trace.append({"stage": "Safety Guard", "detail": "Reached max_steps limit."})
                    break
                self.state.steps_taken += 1
                trace.append({"stage": "Decide Action", "detail": f"Choose `{tool_name}` with args={args}"})
                result = self._execute_tool(tool_name, args)
                self.state.tool_observations.append({"tool": tool_name, "result": result})
                trace.append({"stage": "Use Tool", "tool": tool_name, "args": args})
                trace.append({"stage": "Process Result", "result": result})

            if not planned:
                final_answer = "No external tool was required. Ask me to query/create tasks, calculate math, or inspect a GitHub repo."
            else:
                summary_parts = [f"{obs['tool']} -> {json.dumps(obs['result'])}" for obs in self.state.tool_observations[-len(planned):]]
                final_answer = "Workflow completed across tools:\n- " + "\n- ".join(summary_parts)

        trace.append({"stage": "Respond", "detail": final_answer})
        self.state.short_term_history.append({"role": "assistant", "content": final_answer})
        self.state.save_memory("last_goal", user_goal)

        return {
            "mode": mode,
            "steps_used": self.state.steps_taken,
            "answer": final_answer,
            "trace": trace,
        }
