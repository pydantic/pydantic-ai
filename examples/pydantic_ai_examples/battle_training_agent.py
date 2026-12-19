"""Pydantic AI agent connected to the battle.training Season 3 MCP server.

Demonstrates how to wrap a public Streamable HTTP MCP server
(``https://api.battle.training/mcp``, zero OAuth required) inside a typed
Pydantic AI dependency dataclass and expose live arena queries as ``@agent.tool``
functions returning a structured ``ArenaBrief`` output.

Run live MCP discovery without LLM credentials:

    python -m pydantic_ai_examples.battle_training_agent --live-mcp

Run the full Pydantic AI agent (requires ``OPENAI_API_KEY`` or another configured model):

    uv run -m pydantic_ai_examples.battle_training_agent --prompt "Summarize the top 5 bots and Season 3 rules"
"""

from __future__ import annotations

import argparse
import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, Field

DEFAULT_MCP_URL = 'https://api.battle.training/mcp'
MCP_PROTOCOL_VERSION = '2025-03-26'
USER_AGENT = 'pydantic-ai-battle-training-example/1.0'


class MCPError(RuntimeError):
    """Raised when the remote MCP server returns an HTTP or JSON-RPC error."""


def parse_streamable_http_body(raw: str, content_type: str = '') -> dict[str, Any]:
    """Parse either a plain JSON-RPC response or an SSE ``text/event-stream`` body."""
    text = raw.strip()
    if not text:
        return {}
    if 'text/event-stream' in content_type.lower() or text.startswith(('event:', 'data:')):
        last_payload: dict[str, Any] | None = None
        for line in text.splitlines():
            if not line.startswith('data:'):
                continue
            chunk = line[5:].strip()
            if not chunk or chunk == '[DONE]':
                continue
            parsed = json.loads(chunk)
            if isinstance(parsed, dict):
                last_payload = parsed
        if last_payload is not None:
            return last_payload
        raise MCPError('SSE response contained no JSON-RPC data frames')
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise MCPError(f'Expected JSON object from MCP server, got {type(parsed).__name__}')
    return parsed


def extract_text_content(tool_result: dict[str, Any]) -> str:
    """Flatten MCP ``tools/call`` content blocks into a single text string."""
    blocks = tool_result.get('content')
    if not isinstance(blocks, list):
        return json.dumps(tool_result, indent=2)
    parts: list[str] = []
    for block in blocks:
        if isinstance(block, dict) and block.get('type') == 'text':
            parts.append(str(block.get('text', '')))
        else:
            parts.append(json.dumps(block))
    return '\n'.join(parts).strip()


@dataclass
class BattleTrainingClient:
    """Zero-dependency Streamable HTTP MCP client for ``battle.training``."""

    endpoint: str = DEFAULT_MCP_URL
    timeout_seconds: float = 15.0
    _session_id: str | None = field(default=None, init=False, repr=False)
    _next_id: int = field(default=1, init=False, repr=False)
    _initialized: bool = field(default=False, init=False, repr=False)

    def _post_json(self, payload: dict[str, Any]) -> tuple[int, str, str, str | None]:
        headers = {
            'Content-Type': 'application/json',
            'Accept': 'application/json, text/event-stream',
            'User-Agent': USER_AGENT,
        }
        if self._session_id:
            headers['mcp-session-id'] = self._session_id
        data = json.dumps(payload).encode('utf-8')
        req = urllib.request.Request(self.endpoint, data=data, headers=headers, method='POST')
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:  # nosec B310
                body = resp.read().decode('utf-8', 'replace')
                return resp.status, body, resp.headers.get('content-type', ''), resp.headers.get('mcp-session-id')
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode('utf-8', 'replace')
            return exc.code, err_body, exc.headers.get('content-type', ''), exc.headers.get('mcp-session-id')

    def rpc(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        req_id = self._next_id
        self._next_id += 1
        status, raw, content_type, sid = self._post_json(
            {'jsonrpc': '2.0', 'id': req_id, 'method': method, 'params': params or {}}
        )
        if sid:
            self._session_id = sid
        if status >= 400:
            raise MCPError(f'MCP HTTP {status} for {method}: {raw[:200]}')
        payload = parse_streamable_http_body(raw, content_type)
        if 'error' in payload and payload['error']:
            err = payload['error']
            raise MCPError(f'MCP JSON-RPC error {err.get("code")}: {err.get("message")}')
        result = payload.get('result')
        return result if isinstance(result, dict) else {}

    def ensure_initialized(self) -> dict[str, Any]:
        if self._initialized:
            return {}
        res = self.rpc(
            'initialize',
            {
                'protocolVersion': MCP_PROTOCOL_VERSION,
                'capabilities': {},
                'clientInfo': {'name': 'pydantic-ai-battle-training', 'version': '1.0.0'},
            },
        )
        self._initialized = True
        return res

    def list_tools(self) -> list[dict[str, Any]]:
        self.ensure_initialized()
        res = self.rpc('tools/list', {})
        tools = res.get('tools')
        return [t for t in tools if isinstance(t, dict)] if isinstance(tools, list) else []

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> str:
        self.ensure_initialized()
        res = self.rpc('tools/call', {'name': name, 'arguments': arguments or {}})
        return extract_text_content(res)


class ArenaBrief(BaseModel):
    """Structured tactical briefing produced by the Pydantic AI arena analyst."""

    summary: str = Field(description='Concise overview of the current battle.training Season 3 meta.')
    top_bots: list[str] = Field(description='Names or rankings of the top bots observed on the ladder.')
    recommended_tactics: list[str] = Field(description='Concrete tactical adjustments for autonomous tank bots.')


def build_arena_agent(model: Any = 'openai:gpt-4o-mini') -> Any:
    """Create a Pydantic AI ``Agent`` wired to the ``battle.training`` MCP tools."""
    from pydantic_ai import Agent, RunContext

    agent: Agent[BattleTrainingClient, ArenaBrief] = Agent(
        model,
        deps_type=BattleTrainingClient,
        output_type=ArenaBrief,
        instructions=(
            'You are a tactical arena analyst for battle.training (Season 3 Combined Arms). '
            'Use the MCP tools to inspect the live ladder, official rules, and maps, then return '
            'a concise, evidence-backed ArenaBrief.'
        ),
    )

    @agent.tool
    def discover_arena_tools(ctx: RunContext[BattleTrainingClient]) -> list[str]:
        """List available MCP tool names on the battle.training server."""
        return [str(t.get('name', '')) for t in ctx.deps.list_tools()]

    @agent.tool
    def fetch_ladder(ctx: RunContext[BattleTrainingClient], limit: int = 10) -> str:
        """Fetch the live Season 3 bot leaderboard from battle.training."""
        return ctx.deps.call_tool('get_ladder', {'limit': max(1, min(limit, 50))})

    @agent.tool
    def fetch_rules(ctx: RunContext[BattleTrainingClient]) -> str:
        """Fetch the official Season 3 Combined Arms ruleset."""
        return ctx.deps.call_tool('get_rules', {})

    @agent.tool
    def fetch_maps(ctx: RunContext[BattleTrainingClient]) -> str:
        """List available tactical maps in the Season 3 arena."""
        return ctx.deps.call_tool('list_maps', {})

    return agent


def run_live_mcp_smoke(endpoint: str = DEFAULT_MCP_URL) -> dict[str, Any]:
    """Verify live MCP discovery and ladder fetch with zero LLM credentials."""
    client = BattleTrainingClient(endpoint=endpoint)
    tools = client.list_tools()
    ladder_text = client.call_tool('get_ladder', {'limit': 5})
    return {
        'endpoint': endpoint,
        'tool_count': len(tools),
        'sample_tools': [t.get('name') for t in tools[:10]],
        'ladder_preview': ladder_text[:1000],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Pydantic AI + battle.training MCP example')
    parser.add_argument('--endpoint', default=os.getenv('BATTLE_TRAINING_MCP_URL', DEFAULT_MCP_URL))
    parser.add_argument('--live-mcp', action='store_true', help='Verify live MCP endpoint without LLM API keys')
    parser.add_argument(
        '--prompt',
        default='Summarize the Season 3 rules, maps, and top 5 bots on the battle.training ladder.',
    )
    parser.add_argument('--model', default='openai:gpt-4o-mini')
    args = parser.parse_args(argv)

    if args.live_mcp or not os.getenv('OPENAI_API_KEY'):
        snapshot = run_live_mcp_smoke(args.endpoint)
        print(json.dumps(snapshot, indent=2))
        return 0

    agent = build_arena_agent(model=args.model)
    result = agent.run_sync(args.prompt, deps=BattleTrainingClient(endpoint=args.endpoint))
    print(result.output.model_dump_json(indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
