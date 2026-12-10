"""The compatibility shims deprecated during 0.x are gone in 1.0 (#12997).

Not VCR tests: they check removed imports, attributes and constructor signatures, so no model request is made.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable

import pytest

from pydantic_ai.models.test import TestModel
from pydantic_ai_harness.advisor import Advisor
from pydantic_ai_harness.media import S3MediaStore
from pydantic_ai_harness.spend_limits import InMemorySpendStore, RedisSpendStore
from pydantic_ai_harness.system_reminders import GeneratedReminder


@pytest.mark.parametrize(
    'module',
    [
        *(
            f'pydantic_ai_harness.experimental.{name}'
            for name in (
                'authoring',
                'compaction',
                'context',
                'docs',
                'dynamic_workflow',
                'media',
                'overflow',
                'planning',
                'step_persistence',
                'subagents',
            )
        ),
        *(
            f'pydantic_ai_harness.{name}'
            for name in (
                'cache_stability',
                'context',
                'current_time',
                'docker_sandbox',
                'docs',
                'filesystem',
                'overflowing_tool_output',
                'runtime_authoring',
                'spend',
                'subagents',
            )
        ),
        'pydantic_ai_harness.step_persistence.naming',
    ],
)
def test_moved_module_paths_are_gone(module: str) -> None:
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module(module)


@pytest.mark.parametrize(
    ('module', 'name'),
    [
        ('pydantic_ai_harness', 'CurrentTime'),
        ('pydantic_ai_harness', 'DockerSandbox'),
        ('pydantic_ai_harness', 'InputGuard'),
        ('pydantic_ai_harness.bubblewrap_sandbox', 'BubblewrapSandbox'),
        ('pydantic_ai_harness.compaction', 'ContextUsageEvent'),
        ('pydantic_ai_harness.compaction', 'LimitWarner'),
        ('pydantic_ai_harness.compaction', 'SlidingWindow'),
        ('pydantic_ai_harness.guardrails', 'GuardResult'),
        ('pydantic_ai_harness.guardrails', 'InputGuardFunc'),
        ('pydantic_ai_harness.guardrails', 'OutputGuard'),
        ('pydantic_ai_harness.guardrails', 'OutputGuardFunc'),
        ('pydantic_ai_harness.media', 'DiskMediaStore'),
        ('pydantic_ai_harness.memory', 'FileStore'),
        ('pydantic_ai_harness.memory', 'InMemoryStore'),
        ('pydantic_ai_harness.peers', 'PeerNetwork'),
        ('pydantic_ai_harness.planning', 'EventCallback'),
        ('pydantic_ai_harness.planning', 'PlanEvent'),
        ('pydantic_ai_harness.planning', 'PlanEventEmitter'),
        ('pydantic_ai_harness.planning', 'PlanEventType'),
        ('pydantic_ai_harness.spend_limits', 'SpendStore'),
        ('pydantic_ai_harness.step_persistence', 'SnapshotSaved'),
        ('pydantic_ai_harness.step_persistence.conversations', 'ConversationConflict'),
        ('pydantic_ai_harness.step_persistence.conversations', 'SqliteConversationStore'),
        ('pydantic_ai_harness.tool_output_limits', 'LocalFileStore'),
        ('pydantic_ai_harness.tool_output_limits', 'WorkspaceStore'),
    ],
)
def test_renamed_aliases_are_gone(module: str, name: str) -> None:
    assert not hasattr(importlib.import_module(module), name)


@pytest.mark.parametrize('name', ['AcpFileSystemToolset', 'AcpSession', 'AcpSessionConfig', 'AcpTerminalToolset'])
def test_renamed_acp_aliases_are_gone(name: str) -> None:
    pytest.importorskip('acp')
    assert not hasattr(importlib.import_module('pydantic_ai_harness.experimental.acp'), name)


@pytest.mark.parametrize(
    ('module', 'name', 'kwargs'),
    [
        ('advisor', 'Advisor', {'model': 'test', 'mode': 'native'}),
        ('coder', 'Coder', {'workspace': '.'}),
        ('file_system', 'FileSystem', {'cwd': '.'}),
        ('file_system', 'FileSystem', {'protected_patterns': ['*.py']}),
        ('file_system', 'FileSystemToolset', {'cwd': '.'}),
        ('file_system', 'FileSystemToolset', {'protected_patterns': ['*.py']}),
        ('shell', 'Shell', {'cwd': '.'}),
        ('shell', 'ShellToolset', {'cwd': '.'}),
        ('macroscope', 'Macroscope', {'cwd': '.'}),
        ('macroscope', 'MacroscopeToolset', {'cwd': '.'}),
        ('repo_context', 'RepoContext', {'workspace_dir': '.'}),
        ('repo_context', 'RepoContextToolset', {'workspace_dir': '.'}),
        ('repo_context', 'RepoContext', {'traversal_tool_names': frozenset({'read_file'})}),
        ('sub_agents', 'SubAgents', {'inherit_tools': True}),
        ('sub_agents', 'SubAgentToolset', {'inherit_tools': True}),
        ('spend_limits', 'SpendLimits', {'on_spend': print}),
        ('stackone', 'StackOne', {'account_id': '1', 'api_key': 'key'}),
        ('compaction', 'ReportContextUsage', {'on_usage': print}),
        ('system_reminders', 'SystemReminders', {'on_fire': print}),
        ('system_reminders', 'SystemReminders', {'cache_ttl': '5m'}),
        ('system_reminders', 'LLMReminder', {'model': TestModel(), 'cache_ttl': '5m'}),
        ('planning', 'Planning', {'cache_ttl': '5m'}),
        ('exa', 'ExaSearch', {'num_results': 3}),
        ('exa', 'ExaSearchToolset', {'num_results': 3}),
        ('youdotcom', 'YouSearch', {'num_results': 3}),
        ('youdotcom', 'YouSearchToolset', {'num_results': 3}),
        ('keenable', 'KeenableSearch', {'num_results': 3}),
        ('keenable', 'KeenableSearchToolset', {'num_results': 3}),
        ('code_mode', 'CodeMode', {'monty_sandbox_url': 'http://x'}),
        ('code_mode', 'CodeModeToolset', {'monty_sandbox_url': 'http://x'}),
        ('modal_sandbox', 'ModalSandbox', {'sandbox_id': 'sb-1'}),
        ('modal_sandbox', 'ModalSandbox', {'session': None}),
        ('modal_sandbox', 'ModalSandbox', {'default_command_timeout': 5.0}),
        ('modal_sandbox', 'ModalSandbox', {'max_command_timeout': 60}),
        ('modal_sandbox', 'ModalSandbox', {'max_output_bytes': 1}),
        ('modal_sandbox', 'ModalSandbox', {'max_output_lines': 1}),
        ('modal_sandbox', 'ModalSandbox', {'max_read_bytes': 1}),
        ('modal_sandbox', 'ModalSandbox', {'instructions': ''}),
        ('modal_sandbox', 'ModalSandbox', {'workdir': '/root'}),
        ('boxd_sandbox', 'BoxdSandbox', {'auto_suspend_timeout': 30}),
        ('daytona_sandbox', 'DaytonaSandbox', {'auto_stop_interval': 30}),
        ('warn_on_cache_busts', 'WarnOnCacheBusts', {'collapse_ratio': 0.5}),
        ('warn_on_cache_busts', 'WarnOnCacheBusts', {'min_prefix_tokens': 1}),
        ('warn_on_cache_busts', 'WarnOnCacheBusts', {'cache_ttl_seconds': 60}),
    ],
)
def test_a_removed_keyword_argument_is_rejected(module: str, name: str, kwargs: dict[str, object]) -> None:
    capability: Callable[..., object] = getattr(
        pytest.importorskip(f'pydantic_ai_harness.{module}', exc_type=ImportError), name
    )
    removed = list(kwargs)[-1]
    with pytest.raises(TypeError, match=f"unexpected keyword argument '{removed}'"):
        capability(**kwargs)


def test_removed_members_are_gone() -> None:
    reminder = GeneratedReminder('refocus', 'some-model')
    assert not hasattr(reminder, 'note')
    assert not hasattr(reminder, 'data')
    assert 'generated_reminder' not in str(reminder)
    assert not hasattr(Advisor('test'), 'mode')
    for store in (InMemorySpendStore, RedisSpendStore):
        assert not hasattr(store, 'get')
        assert not hasattr(store, 'add')


def test_s3_media_store_rejects_a_legacy_httpx_client() -> None:
    httpx = pytest.importorskip('httpx')
    with pytest.raises(TypeError, match=r'takes an `httpx2\.AsyncClient`'):
        S3MediaStore(
            bucket='b',
            endpoint='https://s3.example.com',
            region='us-east-1',
            access_key_id='k',
            secret_access_key='s',
            client=httpx.AsyncClient(),
        )
