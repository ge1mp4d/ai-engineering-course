import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from mcp_client_demo import ClientSession, stdio_client, StdioServerParameters, call_mcp_tool


class TestServer(unittest.IsolatedAsyncioTestCase):
    async def test_stdio(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(__file__).parent
            data = Path(tmp) / "data"
            data.mkdir()
            shutil.copy(src / "data/equipment_registry.json", data)
            server = shutil.copy(src / "mcp_server_basic.py", tmp)
            params = StdioServerParameters(command=sys.executable, args=[server])
            async with stdio_client(params) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    tools = await session.list_tools()
                    self.assertEqual({t.name for t in tools.tools},
                                     {"create_incident", "get_equipment_status"})
                    async def status(code):
                        return await call_mcp_tool(session, "get_equipment_status",
                                                   dict(equipment_id=code))
                    self.assertEqual((await status("CONV-09"))["last_service_date"], "2026-02-10")
                    self.assertFalse((await status("missing"))["ok"])
                    flag = data / "simulate_outage.flag"
                    flag.touch()
                    self.assertFalse((await status("PUMP-07"))["ok"])
                    flag.unlink()
                    for role, priority, ok in [("viewer", "high", False), ("admin", "?", False),
                                                ("engineer", "high", True), ("admin", "low", True)]:
                        result = await call_mcp_tool(session, "create_incident",
                            dict(equipment_id="PUMP-07", description="test", role=role, priority=priority))
                        self.assertEqual(result["ok"], ok)
            records = json.loads((data / "incidents.json").read_text(encoding="utf-8"))
            self.assertEqual(len({r["id"] for r in records}), 2)
            log = (data / "audit_log.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual([json.loads(r)["ok"] for r in log],
                             [True, False, False, False, False, True, True])
