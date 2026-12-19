"""Unit tests for the battle.training Streamable HTTP MCP example."""

from __future__ import annotations

import json
import unittest
from typing import Any

from pydantic_ai_examples.battle_training_agent import (
    ArenaBrief,
    BattleTrainingClient,
    MCPError,
    extract_text_content,
    parse_streamable_http_body,
)


class FakeBattleTrainingClient(BattleTrainingClient):
    """In-memory mock transport for deterministic unit testing."""

    def __init__(self, responses: list[tuple[int, str, str, str | None]]) -> None:
        super().__init__(endpoint='https://api.battle.training/mcp')
        self._responses = list(responses)
        self.requests: list[tuple[dict[str, Any], str | None]] = []

    def _post_json(self, payload: dict[str, Any]) -> tuple[int, str, str, str | None]:
        self.requests.append((payload, self._session_id))
        return self._responses.pop(0)


class BattleTrainingExampleTests(unittest.TestCase):
    def test_parse_plain_json_and_sse(self) -> None:
        plain = parse_streamable_http_body('{"jsonrpc":"2.0","id":1,"result":{"ok":true}}', 'application/json')
        self.assertEqual(plain['result'], {'ok': True})

        sse = (
            'event: message\n'
            'data: {"jsonrpc":"2.0","id":1,"result":{"step":1}}\n\n'
            'event: message\n'
            'data: {"jsonrpc":"2.0","id":1,"result":{"tools":[{"name":"get_ladder"}]}}\n\n'
        )
        parsed = parse_streamable_http_body(sse, 'text/event-stream')
        self.assertEqual(parsed['result'], {'tools': [{'name': 'get_ladder'}]})

        with self.assertRaises(MCPError):
            parse_streamable_http_body('event: ping\n\n', 'text/event-stream')

    def test_extract_text_content(self) -> None:
        out = extract_text_content({'content': [{'type': 'text', 'text': 'A'}, {'type': 'text', 'text': 'B'}]})
        self.assertEqual(out, 'A\nB')

    def test_session_lifecycle_list_and_call(self) -> None:
        client = FakeBattleTrainingClient(
            [
                (200, json.dumps({'jsonrpc': '2.0', 'id': 1, 'result': {'protocolVersion': '2025-03-26'}}), 'application/json', 'sess-99'),
                (
                    200,
                    'event: message\ndata: {"jsonrpc":"2.0","id":2,"result":{"tools":[{"name":"get_ladder"}]}}\n\n',
                    'text/event-stream',
                    None,
                ),
                (
                    200,
                    json.dumps({'jsonrpc': '2.0', 'id': 3, 'result': {'content': [{'type': 'text', 'text': '#1 extra-vanguard'}]}}),
                    'application/json',
                    None,
                ),
            ]
        )
        tools = client.list_tools()
        ladder = client.call_tool('get_ladder', {'limit': 5})

        self.assertEqual([t['name'] for t in tools], ['get_ladder'])
        self.assertEqual(ladder, '#1 extra-vanguard')
        self.assertEqual([r[0]['method'] for r in client.requests], ['initialize', 'tools/list', 'tools/call'])
        self.assertIsNone(client.requests[0][1])
        self.assertEqual(client.requests[1][1], 'sess-99')
        self.assertEqual(client.requests[2][1], 'sess-99')

    def test_http_and_jsonrpc_errors(self) -> None:
        client_http = FakeBattleTrainingClient([(502, 'bad gateway', 'text/plain', None)])
        with self.assertRaises(MCPError):
            client_http.list_tools()

        client_rpc = FakeBattleTrainingClient(
            [(200, json.dumps({'jsonrpc': '2.0', 'id': 1, 'error': {'code': -32601, 'message': 'not found'}}), 'application/json', None)]
        )
        with self.assertRaises(MCPError):
            client_rpc.list_tools()

    def test_arena_brief_schema(self) -> None:
        brief = ArenaBrief(
            summary='Season 3 favors coordinated focus fire.',
            top_bots=['hiii', 'extra-vanguard'],
            recommended_tactics=['Focus damaged medium tanks first'],
        )
        self.assertEqual(len(brief.top_bots), 2)


if __name__ == '__main__':
    unittest.main()
