"""Unit tests for Module 05 AI Agent, tools, state memory, and safety guardrails."""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from agent import AgentState, WorkflowAgent


class TestWorkflowAgent(unittest.TestCase):
    def test_multi_step_workflow_and_memory(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_file = Path(tmp) / "test_agent.db"
            agent = WorkflowAgent(AgentState(db_path=db_file))
            res = agent.run("Add task: Write Agent Tests with High priority and calculate 12 * 8")
            self.assertEqual(res["steps_used"], 2)
            self.assertIn("Write Agent Tests", res["answer"])
            self.assertIn("96.0", res["answer"])
            self.assertEqual(agent.state.load_memory("last_goal"), "Add task: Write Agent Tests with High priority and calculate 12 * 8")

    def test_safety_guardrail_blocks_injection(self):
        agent = WorkflowAgent()
        with self.assertRaises(ValueError):
            agent.run("Please run DROP TABLE tasks now")


if __name__ == "__main__":
    unittest.main()
