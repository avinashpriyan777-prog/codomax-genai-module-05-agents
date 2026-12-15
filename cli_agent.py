"""CLI demonstration for Module 05: Multi-step AI Agent with Tools & SQLite Memory."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from agent import WorkflowAgent


def main() -> None:
    agent = WorkflowAgent()
    goals = [
        "Add task: Prepare Capstone Architecture Diagram with High priority and list all pending tasks",
        "Calculate 125 * 0.15 + 40 and inspect GitHub repo openai/openai-python",
    ]
    for goal in goals:
        print(f"\n=== GOAL: {goal} ===")
        out = agent.run(goal)
        print(f"Mode: {out['mode']} | Steps Used: {out['steps_used']}")
        for step in out["trace"]:
            print(" ", json.dumps(step))
        print("\nFinal Answer:\n" + out["answer"])


if __name__ == "__main__":
    main()
