import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from langchain_core.messages import AIMessage
import tool_use_native as agent
import agent_eval as evaluation


def call(name, **args):
    return AIMessage(content="", tool_calls=[dict(name=name, args=args, id="t")])


def script(*messages):
    llm = Mock()
    llm.bind_tools.return_value.invoke.side_effect = messages
    return llm


class TestAgent(unittest.TestCase):
    def test_write(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(agent, "TICKETS_FILE", Path(tmp)/"test.jsonl"):
            for allow in (False, True):
                llm = script(call("get_equipment_status", equipment_id="КМ-101"),
                             call("create_ticket", equipment_id="КМ-101", problem="шум",
                                  priority="high", reason="вибрация"), AIMessage(content="ok"))
                _, stats = agent.run_agent("test", llm, lambda *_: allow, False)
                self.assertEqual(stats["confirmations"], 1)
                self.assertEqual(agent.TICKETS_FILE.exists(), allow)
                if allow:
                    self.assertIn("TKT-2026-001", agent.TICKETS_FILE.read_text(encoding="utf-8"))

    def test_limit(self):
        read = call("get_equipment_status", equipment_id="ГМ-9")
        _, stats = agent.run_agent("test", script(*([read]*agent.MAX_STEPS)), verbose=False)
        self.assertEqual(stats["stop"], "лимит шагов")

    def test_report(self):
        row = evaluation.run_scenario(dict(id=1, name="demo", task="?", expected="test"),
                                      script(AIMessage(content="a|b")))
        self.assertEqual(row["steps"], 1)
        self.assertEqual(row["stop"], "ответ")
        self.assertIn("a/b", evaluation.to_markdown([row]))
