"""Unit tests for mcp_tools.py (grafted MCP layer).

No model calls, no Docker. The MCP server is faked at the class boundary
so no task container is needed. Run:
    python3 -m unittest discover -s tests -v
"""

import asyncio
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import mcp_tools


class FakeSession:
  """Minimal stand-in for taskbridge.Session."""

  def __init__(self, mcp_servers):
    self.mcp_servers = mcp_servers
    self.logs = []

  async def log(self, text):
    self.logs.append(text)


class FakeServer:
  """Stand-in for mcp_tools.MCPServer with a fixed tool list."""

  def __init__(self, session, spec):
    self.name = spec["name"]
    self.tools = spec.get("tools", [])
    self.calls = []

  async def start(self):
    return None

  async def call(self, name, arguments):
    self.calls.append((name, arguments))
    return f"called {name}"


class BrokenServer(FakeServer):
  async def start(self):
    raise ValueError("boom")


class TestUniqueName(unittest.TestCase):
  def test_no_collision(self):
    self.assertEqual(mcp_tools.unique_name("email__search", {}), "email__search")

  def test_collision_gets_suffix(self):
    self.assertEqual(
        mcp_tools.unique_name("email__search", {"email__search"}),
        "email__search_2",
    )


class TestToolDefs(unittest.TestCase):
  def test_mcp_tools(self):
    by_name = {t["function"]["name"]: t for t in mcp_tools.MCP_TOOLS}
    self.assertIn("mcp_find", by_name)
    self.assertIn("mcp_call", by_name)
    self.assertEqual(
        by_name["mcp_find"]["function"]["parameters"]["required"], ["query"]
    )
    self.assertEqual(
        by_name["mcp_call"]["function"]["parameters"]["required"],
        ["tool", "arguments"],
    )


class TestFindMcp(unittest.TestCase):
  def setUp(self):
    self.registry = {
        "email__search": (
            None,
            {"name": "search", "description": "Search the inbox"},
        ),
        "email__send": (
            None,
            {"name": "send", "description": "Send an email message"},
        ),
        "docs__get": (
            None,
            {"name": "get", "description": "Read a document by id"},
        ),
    }

  def test_exact_name_ranks_first(self):
    out = mcp_tools.find_mcp(self.registry, "email__search")
    self.assertTrue(out.startswith("email__search:"))

  def test_keyword_match(self):
    out = mcp_tools.find_mcp(self.registry, "inbox")
    self.assertIn("email__search", out)

  def test_no_match(self):
    out = mcp_tools.find_mcp(self.registry, "spreadsheet")
    self.assertIn("no tool matches", out)


class TestConnectMcp(unittest.IsolatedAsyncioTestCase):
  async def test_no_servers(self):
    session = FakeSession([])
    tools, prompt, registry = await mcp_tools.connect_mcp(session)
    self.assertEqual(tools, [])
    self.assertEqual(prompt, "")
    self.assertEqual(registry, {})

  async def test_broken_server_is_skipped(self):
    session = FakeSession([{"name": "email", "url": "http://x"}])
    real = mcp_tools.MCPServer
    mcp_tools.MCPServer = BrokenServer
    try:
      tools, prompt, registry = await mcp_tools.connect_mcp(session)
    finally:
      mcp_tools.MCPServer = real
    self.assertEqual(tools, [])
    self.assertEqual(registry, {})
    self.assertTrue(any("unavailable" in log for log in session.logs))

  async def test_small_toolset_exposed_directly(self):
    session = FakeSession([{
        "name": "email",
        "url": "http://x",
        "tools": [
            {"name": "search", "description": "Search the inbox",
             "inputSchema": {"type": "object", "properties": {}}},
        ],
    }])
    real = mcp_tools.MCPServer
    mcp_tools.MCPServer = FakeServer
    try:
      tools, prompt, registry = await mcp_tools.connect_mcp(session)
    finally:
      mcp_tools.MCPServer = real
    self.assertEqual(len(tools), 1)
    self.assertEqual(tools[0]["function"]["name"], "email__search")
    self.assertIn("email__search", registry)
    self.assertIn("own tools", prompt)

  async def test_large_toolset_uses_catalog(self):
    many = [
        {"name": f"tool{i}", "description": "x" * 200,
         "inputSchema": {"type": "object", "properties": {}}}
        for i in range(300)
    ]
    session = FakeSession([{"name": "big", "url": "http://x", "tools": many}])
    real = mcp_tools.MCPServer
    mcp_tools.MCPServer = FakeServer
    try:
      tools, prompt, registry = await mcp_tools.connect_mcp(session)
    finally:
      mcp_tools.MCPServer = real
    names = {t["function"]["name"] for t in tools}
    self.assertEqual(names, {"mcp_find", "mcp_call"})
    self.assertIn("big:", prompt)


class TestCallMcp(unittest.IsolatedAsyncioTestCase):
  async def test_dispatch(self):
    server = FakeServer(None, {"name": "email", "tools": []})
    registry = {"email__search": (server, {"name": "search"})}
    out = await mcp_tools.call_mcp(registry, "email__search", {"q": "x"})
    self.assertEqual(out, "called search")
    self.assertEqual(server.calls, [("search", {"q": "x"})])

  async def test_unknown_tool(self):
    out = await mcp_tools.call_mcp({}, "nope", {})
    self.assertIn("no tool named", out)


if __name__ == "__main__":
  unittest.main()
