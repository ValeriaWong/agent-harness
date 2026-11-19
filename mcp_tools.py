# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""MCP layer grafted from the `custom-openai` sample harness.

Source: `ple/sample_submissions/custom-openai/serve.py` (Apache-2.0, Google).
Only the MCP client pieces are taken: the per-server client, the
`mcp_find`/`mcp_call` tools, the direct-vs-catalog tool exposure, and the
tool-name search. The streaming agent loop, the Responses-API handling and
the error-remedy machinery of `custom-openai` are NOT used here; this module
plugs into the `plan-verify` non-streaming tool loop in `serve.py`.

A task's world applications (email, documents, spreadsheets, CAD) are served
over local MCP servers listed in `session.mcp_servers`. This module connects
to each server, lists its tools, and exposes them to the model either
directly (small tool sets) or behind `mcp_find`/`mcp_call` (large sets).
"""

import json
import re

import taskbridge

TOOL_RESULT_CHARS = 30_000
DIRECT_MCP_CHARS = 40_000
MAX_TOOLS = 128

MCP_DIRECT = """

The task also offers its own tools (the functions named <server>__<tool>)."""

MCP_CATALOG = """

The task also offers its own tools, listed below by server. Call mcp_find to see a tool's parameters, then mcp_call \
to run it.
{catalog}"""


def tool(name, description, required, **properties):
  """Builds an OpenAI function-tool definition dictionary.

  Args:
    name: Tool function name.
    description: Human-readable tool description.
    required: List of required parameter names.
    **properties: Parameter JSON Schema definitions keyed by parameter name.

  Returns:
    An OpenAI function-tool specification dictionary.
  """
  return {
      "type": "function",
      "function": {
          "name": name,
          "description": description,
          "parameters": {
              "type": "object",
              "properties": properties,
              "required": required,
          },
      },
  }


MCP_TOOLS = [
    tool(
        "mcp_find",
        "Show the description and parameters of the task's own tools that match"
        " a query.",
        ["query"],
        query={
            "type": "string",
            "description": "A tool name, or words describing what you need.",
        },
    ),
    tool(
        "mcp_call",
        "Run one of the task's own tools.",
        ["tool", "arguments"],
        tool={"type": "string", "description": "The tool's name as listed."},
        arguments={"type": "object"},
    ),
]


class MCPServer(taskbridge.MCPClient):
  """Client wrapper for a single task MCP server and its discovered tools."""

  def __init__(self, session, spec):
    super().__init__(session, spec["url"], client="custom-harness")
    self.name = spec["name"]
    self.tools = []

  async def start(self):
    """Initializes the MCP session and fetches the server's tool list."""
    await self.initialize()
    self.tools = await self.list_tools()

  async def call(self, name, arguments):
    """Calls tool `name` on the MCP server and formats the result as text.

    Args:
      name: Unprefixed MCP tool name on this server.
      arguments: Tool input arguments dictionary.

    Returns:
      Formatted text output (prefixed with `error: ` if `isError` is set).
    """
    result = await self.call_tool(name, arguments)
    parts = []
    content = (
        result.get("content") if isinstance(result.get("content"), list) else []
    )
    for item in content:
      kind = item.get("type") if isinstance(item, dict) else None
      if kind == "text":
        parts.append(str(item.get("text", "")))
      elif kind == "resource":
        parts.append(json.dumps(item.get("resource"))[:TOOL_RESULT_CHARS])
      elif kind == "resource_link":  # its uri, name and mimeType
        parts.append(json.dumps(item)[:TOOL_RESULT_CHARS])
      else:
        parts.append(f"[{kind or 'unknown'} content not shown]")
    if not parts and result.get("structuredContent") is not None:
      parts.append(json.dumps(result["structuredContent"]))
    text = "\n".join(parts) or "(no content)"
    return f"error: {text}" if result.get("isError") else text


def unique_name(name, taken):
  """Truncates `name` to 64 chars and appends `_2`, `_3`, ... if in `taken`.

  Args:
    name: Desired function name.
    taken: Collection or mapping of already-used function names.

  Returns:
    A unique function name of at most 64 characters.
  """
  candidate, n = name[:64], 1
  while candidate in taken:
    n += 1
    candidate = f"{name[:63 - len(str(n))]}_{n}"
  return candidate


async def connect_mcp(session, base_tool_count=0):
  """Connects to the task's MCP servers and registers their tools.

  Exposes a small set of MCP tools directly as OpenAI functions; for larger
  tool sets, lists their names in the system prompt and exposes `mcp_find`
  and `mcp_call`.

  Args:
    session: Active `taskbridge.Session` connected to the task container.
    base_tool_count: Number of non-MCP tools already exposed (used to stay
      under the model's tool-count limit).

  Returns:
    A tuple `(tools, prompt_section, registry)` where `tools` is a list of
    OpenAI function-tool definitions to append, `prompt_section` is the
    system-prompt text describing the MCP tools ("" when there are none),
    and `registry` maps exposed tool names to `(server, tool_spec)` pairs.
  """
  registry = {}
  for spec in session.mcp_servers:
    server = MCPServer(session, spec)
    try:
      await server.start()
    except (taskbridge.TaskError, RuntimeError, ValueError) as exc:
      await session.log(f"MCP server {server.name} unavailable: {exc}")
      continue
    for t in server.tools:
      name = re.sub(r"[^A-Za-z0-9_-]", "_", f"{server.name}__{t['name']}")
      registry[unique_name(name, registry)] = (server, t)
    await session.log(
        f"MCP server {server.name}: {len(server.tools)} tools"
    )
  if not registry:
    return [], "", registry
  functions = [
      {
          "type": "function",
          "function": {
              "name": name,
              "description": (t.get("description") or t["name"])[:1024],
              "parameters": (
                  {
                      k: v
                      for k, v in (t.get("inputSchema") or {}).items()
                      if k != "$schema"
                  }
                  or {"type": "object", "properties": {}}
              ),
          },
      }
      for name, (_, t) in registry.items()
  ]
  if (
      len(json.dumps(functions)) <= DIRECT_MCP_CHARS
      and base_tool_count + len(functions) <= MAX_TOOLS
  ):
    return functions, MCP_DIRECT, registry
  servers = {}
  for name, (server, _) in registry.items():
    servers.setdefault(server.name, []).append(name)
  catalog = "\n".join(
      f"{s}: {', '.join(names)}" for s, names in servers.items()
  )
  return MCP_TOOLS, MCP_CATALOG.format(catalog=catalog), registry


def find_mcp(registry, query):
  """Finds MCP tools matching `query` and formats their schemas.

  Returns as many matching tool schemas as fit within `TOOL_RESULT_CHARS`
  (always at least one, without truncating any individual schema).

  Args:
    registry: Map of exposed tool names to `(server, tool_spec)` pairs.
    query: Tool name or search keywords.

  Returns:
    Formatted descriptions and JSON parameter schemas of matching tools.
  """
  words = [w for w in re.split(r"[^a-z0-9]+", query.lower()) if w]

  def score(item):
    name, (_, t) = item
    text = f"{name} {t.get('description') or ''}".lower()
    return (
        (query == name) * 100
        + sum(w in name.lower() for w in words) * 3
        + sum(w in text for w in words)
    )

  best = [
      item
      for item in sorted(registry.items(), key=score, reverse=True)[:8]
      if score(item) > 0
  ]
  if not best:
    return (
        f"no tool matches {query!r}; the names are listed in the system"
        " prompt"
    )
  found = [
      f"{name}: {(t.get('description') or '')[:400]}\nparameters:"
      f" {json.dumps(t.get('inputSchema') or {})}"
      for name, (_, t) in best
  ]
  while len(found) > 1 and len("\n\n".join(found)) > TOOL_RESULT_CHARS:
    found.pop()
  return "\n\n".join(found)


async def call_mcp(registry, name, arguments):
  """Runs one MCP tool by its exposed name.

  Args:
    registry: Map of exposed tool names to `(server, tool_spec)` pairs.
    name: Exposed tool name (as listed, e.g. `email__search`).
    arguments: Tool input arguments dictionary.

  Returns:
    The tool's formatted text output, or an `error: ...` string.
  """
  if name not in registry:
    return f"error: no tool named {name!r}; use mcp_find"
  server, t = registry[name]
  return await server.call(t["name"], arguments)
