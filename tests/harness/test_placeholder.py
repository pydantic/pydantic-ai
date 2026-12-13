import importlib
import inspect
import pkgutil
import warnings
from pathlib import Path

import pytest

import pydantic_ai.models
import pydantic_ai_harness
from pydantic_ai import Agent
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.exceptions import UserError
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness import (
    LLM_API_KEY_ENV_PATTERNS,
    Coder,
    FileSystem,
    Researcher,
    Shell,
    artifact_scanning,
    compaction,
    file_system,
    guardrails,
    permissions,
    require_verification,
    shell,
)

from ..capability_cases import caused_by_missing_dependency


def test_import():
    assert pydantic_ai_harness.__doc__ is not None
    assert isinstance(pydantic_ai_harness.__all__, list)


@pytest.mark.parametrize(
    'optional_dependency_error',
    [
        None,
        ImportError("Install 'pydantic-ai-harness[example]'"),
        UserError("Install 'pydantic-ai-slim[example]'"),
    ],
)
def test_all_exports_are_importable(
    monkeypatch: pytest.MonkeyPatch, optional_dependency_error: ImportError | UserError | None
):
    if optional_dependency_error is not None:
        monkeypatch.setattr(pydantic_ai_harness, '__all__', ['optional_export'])

        def raise_optional_dependency_error(name: str) -> None:
            raise optional_dependency_error

        monkeypatch.setattr(pydantic_ai_harness, '__getattr__', raise_optional_dependency_error)

    for name in pydantic_ai_harness.__all__:
        try:
            export = getattr(pydantic_ai_harness, name)
        except (ImportError, UserError) as exc:
            assert 'pydantic-ai-harness[' in str(exc) or 'pydantic-ai-slim[' in str(exc)
            continue
        assert export is not None


def test_root_exports_every_capability():
    """Every capability a public subpackage defines and exports is exported from the root too."""
    missing: list[str] = []
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for info in pkgutil.iter_modules(pydantic_ai_harness.__path__):
            if info.name.startswith('_') or not info.ispkg:
                continue
            prefix = f'pydantic_ai_harness.{info.name}'
            try:
                module = importlib.import_module(prefix)
            except Exception as exc:  # pragma: lax no cover
                if not caused_by_missing_dependency(exc):
                    raise
                continue
            for name in getattr(module, '__all__', ()):
                obj = getattr(module, name)
                # A deprecated module re-exports a class defined elsewhere, so only the subpackage's own count.
                if (
                    inspect.isclass(obj)
                    and issubclass(obj, AbstractCapability)
                    and obj.__module__.startswith(f'{prefix}.')
                    and name not in pydantic_ai_harness.__all__
                ):
                    missing.append(f'{prefix}.{name}')  # pragma: no cover
    assert not missing, f'Export these from `pydantic_ai_harness`: {missing}'


def test_lazy_import_filesystem():

    assert inspect.isclass(FileSystem)
    assert hasattr(FileSystem, 'get_toolset')


def test_lazy_import_shell():

    assert inspect.isclass(Shell)
    assert hasattr(Shell, 'get_toolset')


def test_lazy_import_presets():

    assert inspect.isclass(Coder)
    assert inspect.isclass(Researcher)


def test_lazy_import_llm_api_key_env_patterns():

    assert isinstance(LLM_API_KEY_ENV_PATTERNS, tuple)
    assert 'OPENAI_*' in LLM_API_KEY_ENV_PATTERNS


def test_root_exports_guardrail_types_and_constants():
    for name, module in [
        ('FILE_SYSTEM_TOOL_NAMES', file_system),
        ('DEFAULT_ARTIFACT_PATTERNS', artifact_scanning),
        ('DEFAULT_ASK_COMMANDS', permissions),
        ('DEFAULT_CONTEXT_WINDOW', compaction),
        ('DEFAULT_EDIT_COMMANDS', require_verification),
        ('DEFAULT_VERIFICATION_COMMANDS', require_verification),
        ('RIPGREP_TOOL_NAMES', file_system),
        ('RUN_SCOPED_TOOL_NAMES', shell),
        ('SHELL_TOOL_NAMES', shell),
        ('StreamGuardrailPart', guardrails),
        ('ToolBlocked', guardrails),
        ('ToolCallInfo', guardrails),
        ('ToolResultInfo', guardrails),
        ('ToolGuardrailFunc', guardrails),
        ('ToolResultGuardrailFunc', guardrails),
    ]:
        assert name in pydantic_ai_harness.__all__
        assert getattr(pydantic_ai_harness, name) is getattr(module, name)


@pytest.mark.parametrize(
    'root_name,module_name,name',
    [
        ('CDP_BROWSER_DEFAULT_ALLOWED_METHODS', 'cdp_browser', 'DEFAULT_ALLOWED_CDP_METHODS'),
        ('DEFAULT_ALLOWLIST_REACH', 'cdp_browser', 'DEFAULT_ALLOWLIST_REACH'),
        ('DEFAULT_RESOLVED_KINDS', 'cdp_browser', 'DEFAULT_RESOLVED_KINDS'),
        ('DEFAULT_ALLOWLIST_REACH', 'playwright', 'DEFAULT_ALLOWLIST_REACH'),
        ('DEFAULT_RESOLVED_KINDS', 'playwright', 'DEFAULT_RESOLVED_KINDS'),
        ('FILE_SYSTEM_DEFAULT_TOOL_NAMES', 'file_system', 'DEFAULT_TOOL_NAMES'),
        ('PLAYWRIGHT_DEFAULT_ACTION_TIMEOUT_MS', 'playwright', 'DEFAULT_ACTION_TIMEOUT_MS'),
        ('PLAYWRIGHT_DEFAULT_MAX_CONTENT_TOKENS', 'playwright', 'DEFAULT_MAX_CONTENT_TOKENS'),
        ('PLAYWRIGHT_DEFAULT_NAVIGATION_TIMEOUT_MS', 'playwright', 'DEFAULT_NAVIGATION_TIMEOUT_MS'),
    ],
)
def test_root_exports_subpackage_defaults(root_name: str, module_name: str, name: str):
    module = importlib.import_module(f'pydantic_ai_harness.{module_name}')
    assert root_name in pydantic_ai_harness.__all__
    assert getattr(pydantic_ai_harness, root_name) is getattr(module, name)


def test_lazy_import_unknown():
    with pytest.raises(AttributeError, match='has no attribute'):
        pydantic_ai_harness.__getattr__('Nonexistent')


def test_test_model_fixture(test_model: TestModel):
    assert isinstance(test_model, TestModel)


def test_test_agent_fixture(test_agent: Agent[None, str]):
    assert test_agent.name == 'test-agent'


def test_tmp_dir_fixture(tmp_dir: Path):
    assert tmp_dir.is_dir()


async def test_allow_model_requests(allow_model_requests: None):

    assert pydantic_ai.models.ALLOW_MODEL_REQUESTS is True
