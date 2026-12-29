"""Unit and integration tests for `pydantic_ai_harness.DynamicOutput`.

Not VCR cassette tests: `TestSchemaLint`, `TestCodegen`, and `TestOutputModelStore` exercise local
schema linting, code generation, AST checks, and disk persistence through `OutputModelStore` and make
no model requests, so there is nothing for a cassette to record. `TestDynamicOutput` drives
deterministic `FunctionModel` / `TestModel` runs to verify tool schemas, retries, workspace authority,
per-run concurrency isolation, and hook composition without provider-specific wire behavior.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import threading
from dataclasses import replace
from pathlib import Path

import anyio
import anyio.to_thread
import pytest
from pydantic import BaseModel, ValidationError

from pydantic_ai import Agent, DeferredToolRequests, ModelMessage, ModelResponse, RunContext, TextPart, ToolCallPart
from pydantic_ai.capabilities import AbstractCapability, LocalWorkspace, PrefixTools
from pydantic_ai.capabilities.abstract import ValidatedToolArgs
from pydantic_ai.exceptions import ModelRetry, UnexpectedModelBehavior, UserError
from pydantic_ai.messages import Authority, ToolReturn, ToolReturnPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.output import NativeOutput, OutputContext, PromptedOutput
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.workspaces import (
    AuthorityWorkspace,
    LocalWorkspaceBackend,
    ReadOnlyWorkspace,
    Workspace,
    WorkspaceBackend,
    WorkspaceRef,
)
from pydantic_ai_harness import DynamicOutput, GuardrailResult, ToolGuardrail
from pydantic_ai_harness.bubblewrap_sandbox import BubblewrappedWorkspace, BubblewrapWorkspace
from pydantic_ai_harness.dynamic_output import OutputModelError, OutputModelStore
from tests.conftest import try_import
from tests.durable_exec.test_durable_unit_side_effects import JournalDurability
from tests.harness.test_tool_span_arguments import pending_probe_arguments

with try_import() as imports_successful:
    import datamodel_code_generator

pytestmark = pytest.mark.skipif(
    not imports_successful() or importlib.util.find_spec('jsonschema') is None,
    reason='datamodel-code-generator and jsonschema not installed',
)

_MOVES_PREFIX = 'DynamicOutput activates or changes the authored output tool mid-run via prepare_output_tools'

_GRADING_SCHEMA: dict[str, object] = {
    'title': 'Grading',
    'description': 'Grade for a student submission.',
    'type': 'object',
    'properties': {
        'studentName': {
            'type': 'string',
            'maxLength': 30,
            'description': 'Full name of the student.',
        },
        'grade': {
            'type': 'integer',
            'minimum': 1,
            'maximum': 10,
            'description': 'Numeric grade from 1 to 10.',
        },
    },
    'required': ['studentName', 'grade'],
}

_GRADING_V2_SCHEMA: dict[str, object] = {
    'title': 'Grading',
    'description': 'Grade with feedback comments.',
    'type': 'object',
    'properties': {
        'studentName': {'type': 'string', 'maxLength': 30, 'description': 'Full name of the student.'},
        'grade': {'type': 'integer', 'minimum': 1, 'maximum': 10, 'description': 'Numeric grade from 1 to 10.'},
        'feedback': {'type': 'string', 'description': 'Summary feedback for the student.'},
    },
    'required': ['studentName', 'grade', 'feedback'],
}


class _SandboxBackend(LocalWorkspaceBackend):
    """Local backend presenting a non-local provider ref, mimicking a remote/container sandbox."""

    @property
    def ref(self) -> WorkspaceRef:
        return WorkspaceRef(provider='sandbox', id='fake-sandbox')


class _FixedModel(BaseModel):
    old_field: str


async def _load_active(directory: Path) -> type[BaseModel] | None:
    return await DynamicOutput[None](directory=directory).active_output_type(LocalWorkspaceBackend(directory))


class TestSchemaLint:
    def test_valid_schema_has_no_warnings(self, tmp_path: Path) -> None:
        authored = OutputModelStore(tmp_path).author('Grading', _GRADING_SCHEMA)
        assert authored.warnings == []

    def test_missing_metadata_produces_non_blocking_warnings(self, tmp_path: Path) -> None:
        authored = OutputModelStore(tmp_path).author(
            'Minimal', {'type': 'object', 'properties': {'name': {'type': 'string'}}}
        )
        assert len(authored.warnings) == 3
        assert any('title' in w for w in authored.warnings)
        assert any('description' in w for w in authored.warnings)
        assert any('required' in w for w in authored.warnings)

    def test_empty_properties_does_not_warn_about_required(self, tmp_path: Path) -> None:
        authored = OutputModelStore(tmp_path).author(
            'Empty', {'title': 'Empty', 'description': 'No fields.', 'type': 'object', 'properties': {}}
        )
        assert authored.warnings == []

    def test_rejects_non_object_root_type(self, tmp_path: Path) -> None:
        with pytest.raises(OutputModelError, match="'type': 'object'"):
            OutputModelStore(tmp_path).author('Bad', {'type': 'array', 'items': {'type': 'string'}})

    def test_rejects_invalid_meta_schema(self, tmp_path: Path) -> None:
        with pytest.raises(OutputModelError, match='Invalid JSON Schema'):
            OutputModelStore(tmp_path).author('Bad', {'type': 'object', 'properties': 'not-a-dict'})

    def test_rejects_non_json_values(self, tmp_path: Path) -> None:
        with pytest.raises(OutputModelError, match='not valid JSON'):
            OutputModelStore(tmp_path).author(
                'Bad', {'type': 'object', 'properties': {'x': {'type': 'number', 'minimum': float('nan')}}}
            )

    @pytest.mark.parametrize(
        'bad_schema',
        [
            {'type': 'object', 'properties': {'x': {'type': 'string', 'customTypePath': 'subprocess.getoutput'}}},
            {'type': 'object', 'customBasePath': 'os.PathLike', 'properties': {'x': {'type': 'string'}}},
            {'type': 'object', 'x-custom': True, 'properties': {'x': {'type': 'string'}}},
            {'type': 'object', 'properties': {'x': {'type': 'string', 'x-import': 'os.system'}}},
        ],
    )
    def test_rejects_extension_and_codegen_keywords(self, tmp_path: Path, bad_schema: dict[str, object]) -> None:
        with pytest.raises(OutputModelError, match='extension keywords are not allowed'):
            OutputModelStore(tmp_path).author('Bad', bad_schema)

    def test_allows_property_names_and_defaults_matching_extension_keywords(self, tmp_path: Path) -> None:
        schema: dict[str, object] = {
            'title': 'AllowedPropertyNames',
            'description': 'Property names and data defaults are not schema keywords.',
            'type': 'object',
            'properties': {
                'customTypePath': {'type': 'string', 'default': 'ok'},
                'x-header': {'type': 'object', 'default': {'x-nested': 1, 'customTypePath': 'ignored'}},
            },
            'required': ['customTypePath'],
        }
        authored = OutputModelStore(tmp_path).author('Allowed', schema)
        assert authored.warnings == []

    @pytest.mark.parametrize(
        'ref',
        [
            'http://127.0.0.1:9/secret.json',
            'file:///etc/passwd',
            '../pyproject.toml',
            'local_file.json',
        ],
    )
    def test_rejects_external_refs_and_dynamic_refs(self, tmp_path: Path, ref: str) -> None:
        with pytest.raises(OutputModelError, match='External references are not allowed'):
            OutputModelStore(tmp_path).author('BadRef', {'type': 'object', 'properties': {'a': {'$ref': ref}}})

        with pytest.raises(OutputModelError, match=r'\$dynamicRef'):
            OutputModelStore(tmp_path).author('BadDynRef', {'type': 'object', 'anyOf': [{'$dynamicRef': ref}]})

    def test_allows_local_refs_and_data_keywords(self, tmp_path: Path) -> None:
        schema: dict[str, object] = {
            'title': 'WithLocalRef',
            'description': 'Uses local $defs and a default dict containing $ref.',
            'type': 'object',
            '$defs': {'Item': {'type': 'object', 'properties': {'k': {'type': 'string'}}, 'required': ['k']}},
            'properties': {
                'item': {'$ref': '#/$defs/Item'},
                'example_data': {'type': 'object', 'default': {'$ref': 'http://ignored-in-default.example'}},
                'extra': {'type': 'object', 'additionalProperties': {'type': 'string'}},
            },
            'required': ['item'],
        }
        authored = OutputModelStore(tmp_path).author('WithLocalRef', schema)
        assert authored.warnings == []

    def test_missing_jsonschema_dependency_raises_install_hint(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setitem(sys.modules, 'jsonschema', None)
        monkeypatch.setitem(sys.modules, 'jsonschema.exceptions', None)
        monkeypatch.setitem(sys.modules, 'jsonschema.validators', None)
        with pytest.raises(ImportError, match=r'pydantic-ai-harness\[dynamic-output\]'):
            OutputModelStore(tmp_path).author('Grading', _GRADING_SCHEMA)


class TestCodegen:
    def test_deterministic_generation_and_snake_case_fields(self, tmp_path: Path) -> None:
        first = OutputModelStore(tmp_path / 'a').author('Grading', _GRADING_SCHEMA).source
        second = OutputModelStore(tmp_path / 'b').author('Grading', _GRADING_SCHEMA).source
        assert first == second
        assert 'class Grading(BaseModel):' in first
        assert 'student_name:' in first
        assert 'populate_by_name=True' in first
        assert 'timestamp' not in first.lower()

    def test_broken_internal_ref_raises_output_model_error(self, tmp_path: Path) -> None:
        broken: dict[str, object] = {'type': 'object', 'properties': {'item': {'$ref': '#/$defs/DoesNotExist'}}}
        with pytest.raises(OutputModelError, match='Code generation failed'):
            OutputModelStore(tmp_path).author('Broken', broken)

    def test_empty_codegen_output_raises_output_model_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def empty_generate(*_args: object, **_kwargs: object) -> str:
            return ''

        monkeypatch.setattr(datamodel_code_generator, 'generate', empty_generate)
        with pytest.raises(OutputModelError, match='produced no Python source'):
            OutputModelStore(tmp_path).author('Empty', _GRADING_SCHEMA)

    def test_missing_codegen_dependency_raises_install_hint(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setitem(sys.modules, 'datamodel_code_generator', None)
        with pytest.raises(ImportError, match=r'pydantic-ai-harness\[dynamic-output\]'):
            OutputModelStore(tmp_path).author('Grading', _GRADING_SCHEMA)

    @pytest.mark.parametrize(
        ('raw', 'expected_slug', 'expected_class'),
        [
            ('HTTPResponse', 'http_response', 'HttpResponse'),
            ('API2Result', 'api2_result', 'Api2Result'),
            ('APIv2Result', 'ap_iv2_result', 'ApIv2Result'),
            ('already_snake', 'already_snake', 'AlreadySnake'),
            ('double__underscore_', 'double_underscore', 'DoubleUnderscore'),
            ('a1B2', 'a1_b2', 'A1B2'),
        ],
    )
    def test_normalize_schema_name_camel_to_snake(
        self, tmp_path: Path, raw: str, expected_slug: str, expected_class: str
    ) -> None:
        authored = OutputModelStore(tmp_path).author(raw, _GRADING_SCHEMA)
        assert (authored.record.name, authored.record.class_name) == (expected_slug, expected_class)

    def test_author_accepts_declarative_pydantic_constructs(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        valid_source = (
            '"""Module docstring."""\n'
            'from __future__ import annotations\n'
            'import datetime\n'
            'import pydantic\n'
            'import typing\n'
            'from enum import StrEnum\n'
            'from typing import Annotated, Literal, cast\n'
            'from pydantic import BaseModel, ConfigDict, Field\n'
            '\n'
            'AliasType = int | str\n'
            'TaggedAlias: int = 1\n'
            '\n'
            'class Choice(StrEnum):\n'
            '    ALPHA = "alpha"\n'
            '\n'
            'class Empty(BaseModel):\n'
            '    """Empty model."""\n'
            '    pass\n'
            '\n'
            'class Full(BaseModel):\n'
            '    model_config = ConfigDict(extra="allow", populate_by_name=True, json_schema_extra={"version": 1})\n'
            '    __annotations__ = {"__pydantic_extra__": dict[str, int]}\n'
            '    x: Annotated[int, pydantic.Field(ge=-10, le=+10, description="not python!", json_schema_extra=None)] = -1\n'
            '    kind: Literal["not python syntax!"] = "not python syntax!"\n'
            '    qual_kind: typing.Literal["also not python!"] = "also not python!"\n'
            '    choice: Choice = Choice.ALPHA\n'
            '    tags: tuple[str, ...] = ("a",)\n'
            '    items: list[str] = Field(default_factory=list)\n'
            '    nested: Empty = Field(default_factory=Empty)\n'
            '    unique: set[str] = {"a"}\n'
            '    when: datetime.date | None = None\n'
            '    forward: "Empty | None" = None\n'
            '    child: Empty = cast("Empty", {})\n'
            '    bare: int\n'
            '\n'
            'Full.model_rebuild()\n'
        )

        def fake_generate(*_args: object, **_kwargs: object) -> str:
            return valid_source

        monkeypatch.setattr(datamodel_code_generator, 'generate', fake_generate)
        authored = OutputModelStore(tmp_path).author('Full', _GRADING_SCHEMA)
        assert authored.source == valid_source
        assert authored.record.class_name == 'Full'

    @pytest.mark.parametrize(
        ('source', 'match'),
        [
            ('class Broken(:\n', 'invalid Python syntax'),
            ('import os\n', 'disallowed module'),
            ('import pathlib\n', 'disallowed module'),
            ('import pydantic.networks\n', 'disallowed module'),
            ('from os import system\n', 'disallowed module'),
            ('from . import helper\n', 'disallowed module'),
            ('from typing import *\n', 'disallowed symbol'),
            ('from typing import __all__\n', 'disallowed symbol'),
            ('from typing import sys\n', 'disallowed symbol'),
            ('from pydantic import ImportString\n', 'disallowed symbol'),
            ('def evil():\n    pass\n', 'disallowed statement'),
            ('print("hi")\n', 'disallowed statement'),
            ('from pydantic import BaseModel\n@dec\nclass A(BaseModel):\n    pass\n', 'disallowed decorators'),
            (
                'from pydantic import BaseModel\nclass A(BaseModel, metaclass=type):\n    pass\n',
                'disallowed decorators',
            ),
            (
                'from pydantic import BaseModel\nclass A(BaseModel):\n    def evil(self):\n        pass\n',
                'disallowed statement',
            ),
            ('x = eval("1")\n', 'disallowed symbol'),
            ('x = __builtins__.Field()\n', 'disallowed attribute'),
            ('x = unknown_mod.Field()\n', 'disallowed attribute'),
            ('import typing\nx = typing.Field()\n', 'disallowed attribute'),
            ('x = (1)(2)\n', 'disallowed call'),
            ('from pydantic import Field\nx = Field(**payload)\n', 'disallowed call keyword'),
            ('from pydantic import Field\nx = Field(__class__=1)\n', 'disallowed call keyword'),
            ('from pydantic import Field\nx = Field(default_factory=breakpoint)\n', 'default_factory'),
            ('from pydantic import Field\nx = Field(default_factory=exit)\n', 'default_factory'),
            (
                'import typing\nfrom pydantic import BaseModel, Field\n'
                "class A(BaseModel):\n    b: str = Field(default_factory=typing.sys.modules['os'].getcwd)\n",
                'default_factory',
            ),
            (
                'import typing\nfrom pydantic import BaseModel, ConfigDict\n'
                "class A(BaseModel):\n    model_config = ConfigDict(alias_generator=typing.sys.modules['os'].system)\n",
                'disallowed call keyword',
            ),
            (
                'from pydantic import BaseModel, ConfigDict\n'
                'class A(BaseModel):\n    model_config = ConfigDict(alias_generator=str)\n',
                'disallowed call keyword',
            ),
            (
                'from pydantic import BaseModel, Field\nclass A(BaseModel):\n    x: int = Field(json_schema_extra=str)\n',
                'json_schema_extra',
            ),
            ('import typing\nx = typing\n', 'disallowed name'),
            ('import typing\nx = typing.sys\n', 'disallowed attribute'),
            ('import typing\nx = typing.sys.modules\n', 'disallowed attribute'),
            ('from pydantic import BaseModel\nclass A(BaseModel):\n    x: int = [1][0]\n', 'disallowed subscript'),
            ('x = __builtins__\n', 'disallowed name'),
            ('from pydantic import BaseModel\nclass A(BaseModel):\n    x: UnknownType\n', 'disallowed name'),
            ('from pydantic import Field\nx = Field.__class__\n', 'disallowed attribute'),
            ('x = {**other}\n', 'disallowed dict unpacking'),
            ('x = lambda: 1\n', 'disallowed expression'),
            ('x = 1 + 2\n', 'disallowed expression'),
            ('a.b = 1\n', 'disallowed assignment target'),
            ('__annotations__ = {}\n', 'disallowed assignment target'),
            ('a.b: int = 1\n', 'disallowed assignment target'),
            (
                'from pydantic import BaseModel\nclass A(BaseModel):\n    __name__ = "x"\n',
                'disallowed assignment target',
            ),
            (
                'from pydantic import BaseModel\nclass A(BaseModel):\n    __annotations__: dict[str, int] = {}\n',
                'disallowed assignment target',
            ),
            (
                'from pydantic import BaseModel\nclass A(BaseModel):\n    __annotations__ = 123\n',
                'must be a dict literal',
            ),
            (
                "from pydantic import BaseModel\nclass A(BaseModel):\n    x: \"__import__('os').system('id')\"\n",
                'disallowed call',
            ),
            (
                "from pydantic import BaseModel\nclass A(BaseModel):\n    x: list[\"__import__('os').system('id')\"]\n",
                'disallowed call',
            ),
            (
                'from typing import Annotated\nfrom pydantic import BaseModel, Field\n'
                'class A(BaseModel):\n    x: Annotated["__import__(\'os\').system(\'id\')", Field(description="ok")]\n',
                'disallowed call',
            ),
            (
                "from pydantic import RootModel\nclass A(RootModel[\"__import__('os').system('id')\"]):\n    pass\n",
                'disallowed call',
            ),
            (
                'from pydantic import BaseModel\nclass A(BaseModel):\n'
                '    __annotations__ = {"__pydantic_extra__": "__import__(\'os\').system(\'id\')"}\n',
                'disallowed call',
            ),
            (
                'from pydantic import BaseModel\nclass A(BaseModel):\n    x: "\'int\'"\n',
                'nested string annotation',
            ),
            (
                'from pydantic import BaseModel\nclass A(BaseModel):\n    x: "not valid syntax ("\n',
                'invalid string annotation',
            ),
        ],
    )
    def test_author_rejects_disallowed_ast_constructs(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str, match: str
    ) -> None:
        def fake_generate(*_args: object, **_kwargs: object) -> str:
            return source

        monkeypatch.setattr(datamodel_code_generator, 'generate', fake_generate)
        with pytest.raises(OutputModelError, match=match):
            OutputModelStore(tmp_path).author('Unsafe', _GRADING_SCHEMA)

    def test_author_rejects_python_regex_engine_fallback_on_root_and_nested_models(self, tmp_path: Path) -> None:
        store = OutputModelStore(tmp_path)
        safe_schema: dict[str, object] = {
            'title': 'SafePattern',
            'description': 'Linear regex pattern.',
            'type': 'object',
            'properties': {'code': {'type': 'string', 'pattern': '^[a-z]+$'}},
            'required': ['code'],
        }
        authored = store.author('SafePattern', safe_schema)
        assert 'regex_engine' not in authored.source

        root_lookaround: dict[str, object] = {
            'title': 'RootLookaround',
            'description': 'Pattern triggering python-re fallback.',
            'type': 'object',
            'properties': {'s': {'type': 'string', 'pattern': '^(?=a)(a+)+$'}},
            'required': ['s'],
        }
        with pytest.raises(OutputModelError, match="'regex_engine'"):
            store.author('RootLookaround', root_lookaround)

        nested_lookaround: dict[str, object] = {
            'title': 'NestedLookaround',
            'description': 'Nested model pattern triggering python-re fallback.',
            'type': 'object',
            'properties': {
                'inner': {
                    'type': 'object',
                    'properties': {'s': {'type': 'string', 'pattern': '^(?=a)(a+)+$'}},
                    'required': ['s'],
                }
            },
            'required': ['inner'],
        }
        with pytest.raises(OutputModelError, match="'regex_engine'"):
            store.author('NestedLookaround', nested_lookaround)


class TestOutputModelStore:
    async def test_author_evolves_versions_and_preserves_prior_files(self, tmp_path: Path) -> None:
        store = OutputModelStore(tmp_path)

        v1 = await anyio.to_thread.run_sync(store.author, 'Grading', _GRADING_SCHEMA)
        assert v1.record.name == 'grading'
        assert v1.record.version == 1
        assert v1.record.module_file == 'grading.v1.py'
        assert v1.record.class_name == 'Grading'
        assert v1.record.status == 'active'
        assert v1.warnings == []
        assert (tmp_path / 'grading.v1.py').exists()

        # Case/style-normalized spelling evolves the same series instead of colliding on case-insensitive filesystems.
        v2 = await anyio.to_thread.run_sync(store.author, 'grading', _GRADING_V2_SCHEMA)
        assert v2.record.name == 'grading'
        assert v2.record.version == 2
        assert v2.record.module_file == 'grading.v2.py'
        assert v2.record.status == 'active'
        assert (tmp_path / 'grading.v1.py').exists()
        assert (tmp_path / 'grading.v2.py').exists()

        records = await anyio.to_thread.run_sync(store.list_all)
        assert [(r.name, r.version, r.status) for r in records] == [
            ('grading', 1, 'inactive'),
            ('grading', 2, 'active'),
        ]
        active_cls = await _load_active(tmp_path)
        assert active_cls is not None
        assert 'feedback' in active_cls.model_fields

    async def test_defs_name_collision_selects_root_model(self, tmp_path: Path) -> None:
        store = OutputModelStore(tmp_path)
        schema: dict[str, object] = {
            'title': 'Report',
            'description': 'Outer report referencing an inner Report definition.',
            'type': 'object',
            '$defs': {'Report': {'type': 'object', 'properties': {'inner': {'type': 'string'}}, 'required': ['inner']}},
            'properties': {'child': {'$ref': '#/$defs/Report'}},
            'required': ['child'],
        }
        authored = await anyio.to_thread.run_sync(store.author, 'Report', schema)
        model_cls = await _load_active(tmp_path)
        assert model_cls is not None
        assert model_cls.__name__ == authored.record.class_name
        assert 'child' in model_cls.model_fields

    async def test_recursive_object_model_resolves_root_ref(self, tmp_path: Path) -> None:
        store = OutputModelStore(tmp_path)
        recursive_schema: dict[str, object] = {
            'title': 'Node',
            'description': 'A recursive tree node.',
            'type': 'object',
            'properties': {
                'label': {'type': 'string'},
                'children': {'type': 'array', 'items': {'$ref': '#'}},
            },
            'required': ['label'],
        }
        authored = await anyio.to_thread.run_sync(store.author, 'Node', recursive_schema)
        assert authored.record.class_name == 'Node'
        model_cls = await _load_active(tmp_path)
        assert model_cls is not None
        parsed = model_cls.model_validate({'label': 'root', 'children': [{'label': 'leaf'}]})
        assert parsed.model_dump() == {'label': 'root', 'children': [{'label': 'leaf', 'children': None}]}

    @pytest.mark.parametrize('bad_name', ['', '123abc', 'bad-name', '../escape', 'None', 'True', 'a' * 65, '_leading'])
    def test_invalid_schema_name_raises_value_error(self, tmp_path: Path, bad_name: str) -> None:
        store = OutputModelStore(tmp_path)
        with pytest.raises(ValueError, match='Invalid output schema name'):
            store.author(bad_name, _GRADING_SCHEMA)
        assert not (tmp_path / 'manifest.json').exists()

    def test_failed_author_leaves_existing_active_model_untouched(self, tmp_path: Path) -> None:
        store = OutputModelStore(tmp_path)
        v1 = store.author('Grading', _GRADING_SCHEMA)

        with pytest.raises(OutputModelError, match="'type': 'object'"):
            store.author('Grading', {'type': 'string'})

        assert store.active_record() == v1.record
        assert len(store.list_all()) == 1

    async def test_author_and_deactivate_lifecycle(self, tmp_path: Path) -> None:
        store = OutputModelStore(tmp_path)
        assert not hasattr(store, 'active_output_type')
        assert await _load_active(tmp_path) is None
        assert await anyio.to_thread.run_sync(store.deactivate) is False
        assert await anyio.to_thread.run_sync(store.deactivate, 'bad-name!') is False

        v1 = await anyio.to_thread.run_sync(store.author, 'StudentGrade', _GRADING_SCHEMA)
        assert v1.record.name == 'student_grade'
        assert v1.record.class_name == 'StudentGrade'

        assert await anyio.to_thread.run_sync(store.deactivate, 'other') is False
        assert await anyio.to_thread.run_sync(store.deactivate, 'StudentGrade') is True
        assert await anyio.to_thread.run_sync(store.active_record) is None
        assert await _load_active(tmp_path) is None

        # Deactivating with name=None deactivates whichever schema is active.
        await anyio.to_thread.run_sync(store.author, 'student_grade', _GRADING_V2_SCHEMA)
        assert await anyio.to_thread.run_sync(store.deactivate) is True
        assert await anyio.to_thread.run_sync(store.active_record) is None

    async def test_module_cache_hits_and_picks_up_hand_edits_on_disk(self, tmp_path: Path) -> None:
        store = OutputModelStore(tmp_path)
        await anyio.to_thread.run_sync(store.author, 'Grading', _GRADING_SCHEMA)

        first_cls = await _load_active(tmp_path)
        second_cls = await _load_active(tmp_path)
        assert first_cls is not None
        assert first_cls is second_cls

        # Hand-edit the persisted module on disk to add a new field.
        module_path = tmp_path / 'grading.v1.py'
        edited_source = module_path.read_text(encoding='utf-8') + '\n    bonus_points: int = 0\n'
        module_path.write_text(edited_source, encoding='utf-8')
        stat = module_path.stat()
        os.utime(module_path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))

        reloaded_cls = await _load_active(tmp_path)
        assert reloaded_cls is not None
        assert reloaded_cls is not first_cls
        assert first_cls.__module__ not in sys.modules
        assert reloaded_cls.__module__ in sys.modules
        assert 'bonus_points' in reloaded_cls.model_fields

        # Bumping mtime without changing bytes keeps the same module name registered in sys.modules.
        stat_after = module_path.stat()
        os.utime(module_path, ns=(stat_after.st_atime_ns, stat_after.st_mtime_ns + 1_000_000_000))
        same_bytes_cls = await _load_active(tmp_path)
        assert same_bytes_cls is not None
        assert same_bytes_cls.__module__ == reloaded_cls.__module__
        assert same_bytes_cls.__module__ in sys.modules

    async def test_system_exit_in_hand_edited_module_propagates(self, tmp_path: Path) -> None:
        store = OutputModelStore(tmp_path)
        await anyio.to_thread.run_sync(store.author, 'Grading', _GRADING_SCHEMA)
        module_path = tmp_path / 'grading.v1.py'
        module_path.write_text('import sys\nsys.exit(7)\n', encoding='utf-8')
        stat = module_path.stat()
        os.utime(module_path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
        with pytest.raises(SystemExit) as exc_info:
            await _load_active(tmp_path)
        assert exc_info.value.code == 7

    async def test_broken_hand_edit_records_last_error_and_fixing_clears_it(self, tmp_path: Path) -> None:
        store = OutputModelStore(tmp_path)
        # Broken active v2 with an earlier inactive v1 exercises manifest scan and repeated error caching.
        await anyio.to_thread.run_sync(store.author, 'Grading', _GRADING_SCHEMA)
        await anyio.to_thread.run_sync(store.author, 'Grading', _GRADING_V2_SCHEMA)
        module_path = tmp_path / 'grading.v2.py'
        original = module_path.read_text(encoding='utf-8')

        # Syntax error in active module (called twice to verify unchanged last_error is not rewritten).
        module_path.write_text('class Grading(BaseModel:\n', encoding='utf-8')
        with pytest.raises(OutputModelError, match='SyntaxError'):
            await _load_active(tmp_path)
        with pytest.raises(OutputModelError, match='SyntaxError'):
            await _load_active(tmp_path)
        record = await anyio.to_thread.run_sync(store.active_record)
        assert record is not None and record.last_error is not None and 'SyntaxError' in record.last_error

        # Missing target class name.
        module_path.write_text(
            'from pydantic import BaseModel\nclass Other(BaseModel):\n    x: int\n', encoding='utf-8'
        )
        with pytest.raises(OutputModelError, match="Model class 'Grading' was not found"):
            await _load_active(tmp_path)

        # Non-object RootModel.
        module_path.write_text(
            'from pydantic import RootModel\nclass Grading(RootModel[int]):\n    pass\n', encoding='utf-8'
        )
        with pytest.raises(OutputModelError, match='must produce an object JSON schema'):
            await _load_active(tmp_path)

        # Invalid UTF-8 bytes in active module are wrapped as OutputModelError and recorded in last_error.
        module_path.write_bytes(b'\xff\xfe')
        with pytest.raises(OutputModelError, match='could not be read'):
            await _load_active(tmp_path)
        utf8_record = await anyio.to_thread.run_sync(store.active_record)
        assert (
            utf8_record is not None
            and utf8_record.last_error is not None
            and 'could not be read' in utf8_record.last_error
        )

        # Restoring valid source clears last_error.
        module_path.write_text(original, encoding='utf-8')
        restored = await _load_active(tmp_path)
        assert restored is not None
        repaired_record = await anyio.to_thread.run_sync(store.active_record)
        assert repaired_record is not None and repaired_record.last_error is None

    async def test_missing_file_and_manifest_path_traversal_rejected(self, tmp_path: Path) -> None:
        store = OutputModelStore(tmp_path)
        await anyio.to_thread.run_sync(store.author, 'Grading', _GRADING_SCHEMA)
        (tmp_path / 'grading.v1.py').unlink()
        with pytest.raises(OutputModelError, match='could not be read'):
            await _load_active(tmp_path)

        manifest_path = tmp_path / 'manifest.json'
        data = json.loads(manifest_path.read_text(encoding='utf-8'))
        data['models'][0]['module_file'] = '../escape.py'
        manifest_path.write_text(json.dumps(data), encoding='utf-8')
        with pytest.raises(OutputModelError, match=r'is not a `\.py` file in the directory'):
            await _load_active(tmp_path)

    async def test_unreadable_manifest_reads_empty_and_refuses_writes(self, tmp_path: Path) -> None:
        store = OutputModelStore(tmp_path)
        (tmp_path / 'manifest.json').write_text('{not-json', encoding='utf-8')

        assert await anyio.to_thread.run_sync(store.list_all) == []
        assert await anyio.to_thread.run_sync(store.active_record) is None
        assert await _load_active(tmp_path) is None

        with pytest.raises(UserError, match='cannot be read'):
            await anyio.to_thread.run_sync(store.author, 'Grading', _GRADING_SCHEMA)
        with pytest.raises(UserError, match='cannot be read'):
            await anyio.to_thread.run_sync(store.deactivate, 'Grading')
        assert (tmp_path / 'manifest.json').read_text(encoding='utf-8') == '{not-json'

    def test_manifest_save_failure_rolls_back_module_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store = OutputModelStore(tmp_path)
        real_replace = os.replace
        calls = 0

        def fail_on_manifest(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
            nonlocal calls
            calls += 1
            if str(dst).endswith('manifest.json'):
                raise OSError('disk full')
            real_replace(src, dst)

        monkeypatch.setattr(os, 'replace', fail_on_manifest)
        with pytest.raises(OSError, match='disk full'):
            store.author('Grading', _GRADING_SCHEMA)
        assert not (tmp_path / 'grading.v1.py').exists()
        assert not (tmp_path / 'manifest.json').exists()

    def test_concurrent_author_calls_preserve_all_entries(self, tmp_path: Path) -> None:
        store = OutputModelStore(tmp_path)
        errors: list[BaseException] = []

        def worker(idx: int) -> None:
            try:
                store.author(f'model_{idx}', _GRADING_SCHEMA)
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        assert not errors
        names = {r.name for r in store.list_all()}
        assert names == {'model_0', 'model_1', 'model_2', 'model_3'}
        assert sum(r.status == 'active' for r in store.list_all()) == 1

    def test_generated_module_without_base_model_rejected(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def no_model_generate(*_args: object, **_kwargs: object) -> str:
            return 'VALUE = 1\n'

        monkeypatch.setattr(datamodel_code_generator, 'generate', no_model_generate)
        store = OutputModelStore(tmp_path)
        with pytest.raises(OutputModelError, match='No `BaseModel` subclass found'):
            store.author('Grading', _GRADING_SCHEMA)

    async def test_failed_reload_restores_previous_sys_modules_entry(self, tmp_path: Path) -> None:
        store = OutputModelStore(tmp_path)
        await anyio.to_thread.run_sync(store.author, 'Grading', _GRADING_SCHEMA)
        module_path = tmp_path / 'grading.v1.py'
        sentinel_path = tmp_path / 'fail_once.flag'
        # Module loads cleanly on first load, then raises once the flag file appears while bytes stay identical.
        module_path.write_text(
            'from pathlib import Path\n'
            'from pydantic import BaseModel\n'
            f'if Path({str(sentinel_path)!r}).exists():\n'
            "    raise RuntimeError('boom on reload')\n"
            'class Grading(BaseModel):\n'
            '    student_name: str\n',
            encoding='utf-8',
        )
        first = await _load_active(tmp_path)
        assert first is not None
        original_module = sys.modules[first.__module__]

        sentinel_path.write_text('fail', encoding='utf-8')
        stat = module_path.stat()
        os.utime(module_path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))

        with pytest.raises(OutputModelError, match='boom on reload'):
            await _load_active(tmp_path)
        assert sys.modules[first.__module__] is original_module


class TestDynamicOutput:
    @pytest.mark.moves_cache_prefix(reason=_MOVES_PREFIX)
    async def test_concurrent_runs_over_shared_directory_stay_isolated(self, tmp_path: Path) -> None:
        store_dir = tmp_path / 'models'
        both_started = anyio.Event()
        a_authored = anyio.Event()
        b_deactivated = anyio.Event()
        started_count = 0

        def mark_started() -> None:
            nonlocal started_count
            started_count += 1
            if started_count == 2:
                both_started.set()

        async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            first_part = messages[0].parts[0]
            assert isinstance(first_part, UserPromptPart)
            prompt = str(first_part.content)
            step = sum(isinstance(m, ModelResponse) for m in messages)
            if prompt == 'run_a':
                if step == 0:
                    assert info.output_tools == []
                    mark_started()
                    await both_started.wait()
                    return ModelResponse(
                        parts=[
                            ToolCallPart('author_output_schema', {'name': 'Grading', 'json_schema': _GRADING_SCHEMA})
                        ]
                    )
                a_authored.set()
                await b_deactivated.wait()
                # Run B attempted to deactivate Grading, but Run B had no pinned schema so neither Run A's
                # in-flight slot nor manifest.json was affected.
                assert [t.name for t in info.output_tools] == ['final_result']
                return ModelResponse(parts=[ToolCallPart('final_result', {'student_name': 'Alice', 'grade': 9})])
            if step == 0:
                assert info.output_tools == []
                mark_started()
                await both_started.wait()
                await a_authored.wait()
                return ModelResponse(parts=[ToolCallPart('deactivate_output_schema', {'name': 'Grading'})])
            # Run A authored Grading on disk, but Run B's in-flight placeholder stays hidden and Run B's
            # deactivate call reported no active schema for Run B.
            assert info.output_tools == []
            returns = [part.content for msg in messages for part in msg.parts if isinstance(part, ToolReturnPart)]
            assert returns == ["No active output schema named 'Grading'."]
            b_deactivated.set()
            return ModelResponse(parts=[TextPart('B stayed isolated.')])

        shared_cap = DynamicOutput(directory=store_dir)
        agent = Agent(
            FunctionModel(respond),
            capabilities=[LocalWorkspace(tmp_path), shared_cap],
            output_type=[str, shared_cap.placeholder_output_type()],
        )

        results: dict[str, str | BaseModel] = {}

        async def run_one(prompt: str) -> None:
            results[prompt] = (await agent.run(prompt)).output

        async with anyio.create_task_group() as tg:
            tg.start_soon(run_one, 'run_a')
            tg.start_soon(run_one, 'run_b')

        assert isinstance(results['run_a'], BaseModel)
        assert set(type(results['run_a']).model_fields) == {'student_name', 'grade'}
        assert results['run_a'].model_dump() == {'student_name': 'Alice', 'grade': 9}
        assert results['run_b'] == 'B stayed isolated.'
        # Run B's deactivate did not deactivate Run A's model in manifest.json.
        active = await anyio.to_thread.run_sync(OutputModelStore(store_dir).active_record)
        assert active is not None and active.name == 'grading' and active.version == 1

    @pytest.mark.moves_cache_prefix(reason=_MOVES_PREFIX)
    async def test_concurrent_deactivate_acts_only_on_own_pinned_record(self, tmp_path: Path) -> None:
        store_dir = tmp_path / 'models'
        summary_schema: dict[str, object] = {
            'title': 'Summary',
            'description': 'Short summary.',
            'type': 'object',
            'properties': {'headline': {'type': 'string', 'description': 'Headline.'}},
            'required': ['headline'],
        }
        a_authored = anyio.Event()
        b_authored = anyio.Event()
        a_deactivated = anyio.Event()

        async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            first_part = messages[0].parts[0]
            assert isinstance(first_part, UserPromptPart)
            prompt = str(first_part.content)
            step = sum(isinstance(m, ModelResponse) for m in messages)
            if prompt == 'run_a':
                if step == 0:
                    return ModelResponse(
                        parts=[
                            ToolCallPart('author_output_schema', {'name': 'Grading', 'json_schema': _GRADING_SCHEMA})
                        ]
                    )
                if step == 1:
                    a_authored.set()
                    await b_authored.wait()
                    # Manifest now points at Run B's Summary, but Run A still has Grading pinned and deactivates it.
                    return ModelResponse(parts=[ToolCallPart('deactivate_output_schema', {'name': 'Grading'})])
                returns = [part.content for msg in messages for part in msg.parts if isinstance(part, ToolReturnPart)]
                assert 'deactivated' in str(returns[-1])
                assert info.output_tools == []
                a_deactivated.set()
                return ModelResponse(parts=[TextPart('A deactivated own slot.')])
            if step == 0:
                await a_authored.wait()
                return ModelResponse(
                    parts=[ToolCallPart('author_output_schema', {'name': 'Summary', 'json_schema': summary_schema})]
                )
            b_authored.set()
            await a_deactivated.wait()
            assert [t.name for t in info.output_tools] == ['final_result']
            return ModelResponse(parts=[ToolCallPart('final_result', {'headline': 'Still active'})])

        shared_cap = DynamicOutput(directory=store_dir)
        agent = Agent(
            FunctionModel(respond),
            capabilities=[LocalWorkspace(tmp_path), shared_cap],
            output_type=[str, shared_cap.placeholder_output_type()],
        )

        results: dict[str, str | BaseModel] = {}

        async def run_one(prompt: str) -> None:
            results[prompt] = (await agent.run(prompt)).output

        async with anyio.create_task_group() as tg:
            tg.start_soon(run_one, 'run_a')
            tg.start_soon(run_one, 'run_b')

        assert results['run_a'] == 'A deactivated own slot.'
        assert isinstance(results['run_b'], BaseModel)
        assert results['run_b'].model_dump() == {'headline': 'Still active'}
        # Run A's deactivation of grading.v1.py left Run B's summary.v1.py active in manifest.json.
        active = await anyio.to_thread.run_sync(OutputModelStore(store_dir).active_record)
        assert active is not None and active.name == 'summary' and active.version == 1

    @pytest.mark.moves_cache_prefix(reason=_MOVES_PREFIX)
    async def test_same_run_deactivate_hides_placeholder_and_exercises_tool_messages(self, tmp_path: Path) -> None:
        store_dir = tmp_path / 'models'
        minimal: dict[str, object] = {'type': 'object', 'properties': {'score': {'type': 'integer'}}}
        seen_tools: list[list[str]] = []

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            seen_tools.append([t.name for t in info.output_tools])
            step = sum(isinstance(m, ModelResponse) for m in messages)
            if step == 0:
                return ModelResponse(parts=[ToolCallPart('list_output_schemas', {})])
            if step == 1:
                return ModelResponse(parts=[ToolCallPart('deactivate_output_schema', {'name': 'bad-name!'})])
            if step == 2:
                return ModelResponse(parts=[ToolCallPart('deactivate_output_schema', {'name': 'missing'})])
            if step == 3:
                return ModelResponse(
                    parts=[ToolCallPart('author_output_schema', {'name': 'Grading', 'json_schema': minimal})]
                )
            if step == 4:
                return ModelResponse(parts=[ToolCallPart('deactivate_output_schema', {'name': 'Grading'})])
            return ModelResponse(parts=[TextPart('deactivated cleanly')])

        cap = DynamicOutput(directory=store_dir)
        agent = Agent(
            FunctionModel(respond),
            capabilities=[LocalWorkspace(tmp_path), cap],
            output_type=[str, cap.placeholder_output_type()],
        )
        result = await agent.run('exercise warnings and same-run deactivation')
        assert result.output == 'deactivated cleanly'
        assert seen_tools == [[], [], [], [], ['final_result'], []]
        returns = [
            str(part.content) for msg in result.all_messages() for part in msg.parts if isinstance(part, ToolReturnPart)
        ]
        assert returns[0] == 'No output schemas authored yet.'
        assert returns[1] == "No active output schema named 'bad-name!'."
        assert returns[2] == "No active output schema named 'missing'."
        assert 'Warnings:' in returns[3]
        assert '```python' in returns[3]
        assert 'deactivated' in returns[4]

    @pytest.mark.moves_cache_prefix(reason=_MOVES_PREFIX)
    async def test_same_run_author_activate_retry_and_typed_output(self, tmp_path: Path) -> None:
        store_dir = tmp_path / 'models'
        seen_output_tools: list[list[str]] = []
        seen_schemas: list[dict[str, object]] = []

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            seen_output_tools.append([t.name for t in info.output_tools])
            step = sum(isinstance(m, ModelResponse) for m in messages)
            if step == 0:
                # No authored model active yet: placeholder output tool must be hidden.
                assert info.output_tools == []
                return ModelResponse(
                    parts=[ToolCallPart('author_output_schema', {'name': 'Grading', 'json_schema': _GRADING_SCHEMA})]
                )
            if step == 1:
                assert len(info.output_tools) == 1
                tool_def = info.output_tools[0]
                assert tool_def.outer_typed_dict_key is None
                assert tool_def.strict is None
                assert tool_def.description == 'Grade for a student submission.'
                seen_schemas.append(tool_def.parameters_json_schema)
                # Send an out-of-range grade to prove Pydantic validation triggers a core output retry.
                return ModelResponse(parts=[ToolCallPart(tool_def.name, {'student_name': 'Alice', 'grade': 99})])
            # Retry after Pydantic validation error with valid arguments.
            tool_def = info.output_tools[0]
            return ModelResponse(parts=[ToolCallPart(tool_def.name, {'student_name': 'Alice', 'grade': 9})])

        dynamic_output = DynamicOutput(directory=store_dir)
        agent = Agent(
            FunctionModel(respond),
            capabilities=[LocalWorkspace(tmp_path), dynamic_output],
            output_type=[str, dynamic_output.placeholder_output_type()],
        )

        result = await agent.run('Grade Alice')
        authored_cls = await dynamic_output.active_output_type(LocalWorkspaceBackend(tmp_path))
        assert authored_cls is not None
        assert isinstance(result.output, authored_cls)
        assert result.output.model_dump() == {'student_name': 'Alice', 'grade': 9}

        # Schema exposed to the model uses by_alias=False snake_case field names.
        props = seen_schemas[0]['properties']
        assert isinstance(props, dict)
        assert 'student_name' in props
        assert 'studentName' not in props
        assert seen_output_tools == [[], ['final_result'], ['final_result']]

        # The failed attempt produced a retried ToolReturnPart with Pydantic's validation error.
        retried_returns = [
            part
            for msg in result.all_messages()
            for part in msg.parts
            if isinstance(part, ToolReturnPart) and part.outcome == 'retried'
        ]
        assert len(retried_returns) == 1
        assert 'less_than_equal' in str(retried_returns[0].content)

    @pytest.mark.moves_cache_prefix(reason=_MOVES_PREFIX)
    async def test_evolve_schema_in_same_run_and_reuse_across_runs_and_downstream(self, tmp_path: Path) -> None:
        store_dir = tmp_path / 'models'

        def author_and_evolve(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            step = sum(isinstance(m, ModelResponse) for m in messages)
            if step == 0:
                return ModelResponse(
                    parts=[ToolCallPart('author_output_schema', {'name': 'Grading', 'json_schema': _GRADING_SCHEMA})]
                )
            if step == 1:
                return ModelResponse(
                    parts=[ToolCallPart('author_output_schema', {'name': 'Grading', 'json_schema': _GRADING_V2_SCHEMA})]
                )
            tool_def = info.output_tools[0]
            assert 'feedback' in tool_def.parameters_json_schema['properties']
            return ModelResponse(
                parts=[ToolCallPart(tool_def.name, {'student_name': 'Bob', 'grade': 8, 'feedback': 'Solid work.'})]
            )

        first_cap = DynamicOutput(directory=store_dir)
        agent = Agent(
            FunctionModel(author_and_evolve),
            capabilities=[LocalWorkspace(tmp_path), first_cap],
            output_type=first_cap.placeholder_output_type(),
        )
        first = await agent.run('Grade Bob')
        assert isinstance(first.output, BaseModel)
        assert first.output.model_dump() == {'student_name': 'Bob', 'grade': 8, 'feedback': 'Solid work.'}
        assert (store_dir / 'grading.v1.py').exists()
        assert (store_dir / 'grading.v2.py').exists()

        # Subsequent run with a fresh DynamicOutput instance immediately serves v2 on step 0.
        def use_persisted(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            assert len(info.output_tools) == 1
            assert 'feedback' in info.output_tools[0].parameters_json_schema['properties']
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        info.output_tools[0].name,
                        {'student_name': 'Cara', 'grade': 10, 'feedback': 'Excellent.'},
                    )
                ]
            )

        second_cap = DynamicOutput(directory=store_dir)
        second_agent = Agent(
            FunctionModel(use_persisted),
            capabilities=[LocalWorkspace(tmp_path), second_cap],
            output_type=[str, second_cap.placeholder_output_type()],
        )
        second = await second_agent.run('Grade Cara')
        assert isinstance(second.output, BaseModel)
        assert second.output.model_dump() == {'student_name': 'Cara', 'grade': 10, 'feedback': 'Excellent.'}

        # Downstream agent consumes active_output_type(workspace) directly without DynamicOutput attached.
        workspace = LocalWorkspaceBackend(tmp_path)
        active_type = await second_cap.active_output_type(workspace)
        assert active_type is not None
        downstream = Agent(FunctionModel(use_persisted), output_type=active_type)
        third = await downstream.run('Grade Cara downstream')
        assert isinstance(third.output, active_type)
        assert third.output.model_dump() == {'student_name': 'Cara', 'grade': 10, 'feedback': 'Excellent.'}

    async def test_hand_edited_module_picked_up_on_next_run(self, tmp_path: Path) -> None:
        store_dir = tmp_path / 'models'
        await anyio.to_thread.run_sync(OutputModelStore(store_dir).author, 'Grading', _GRADING_SCHEMA)

        # Hand-edit v1 on disk to add a required field.
        v1_path = store_dir / 'grading.v1.py'
        v1_path.write_text(v1_path.read_text(encoding='utf-8') + '\n    reviewer: str\n', encoding='utf-8')
        stat = v1_path.stat()
        os.utime(v1_path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            assert 'reviewer' in info.output_tools[0].parameters_json_schema['properties']
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        info.output_tools[0].name,
                        {'student_name': 'Dan', 'grade': 7, 'reviewer': 'Prof. X'},
                    )
                ]
            )

        cap = DynamicOutput(directory=store_dir)
        agent = Agent(
            FunctionModel(respond),
            capabilities=[LocalWorkspace(tmp_path), cap],
            output_type=cap.placeholder_output_type(),
        )
        result = await agent.run('Grade Dan')
        assert isinstance(result.output, BaseModel)
        assert result.output.model_dump() == {'student_name': 'Dan', 'grade': 7, 'reviewer': 'Prof. X'}

    async def test_plain_text_output_allowed_when_no_schema_is_active(self, tmp_path: Path) -> None:
        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            assert info.output_tools == []
            return ModelResponse(parts=[TextPart('No structured schema needed.')])

        cap = DynamicOutput(directory=tmp_path / 'models')
        agent = Agent(
            FunctionModel(respond),
            capabilities=[LocalWorkspace(tmp_path), cap],
            output_type=[str, cap.placeholder_output_type()],
        )
        result = await agent.run('Just chat')
        assert result.output == 'No structured schema needed.'

    async def test_non_placeholder_output_type_is_left_untouched(self, tmp_path: Path) -> None:
        store_dir = tmp_path / 'models'
        await anyio.to_thread.run_sync(OutputModelStore(store_dir).author, 'Grading', _GRADING_SCHEMA)

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            assert len(info.output_tools) == 1
            props = info.output_tools[0].parameters_json_schema['properties']
            assert isinstance(props, dict) and 'old_field' in props
            return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {'old_field': 'kept'})])

        agent = Agent(
            FunctionModel(respond),
            capabilities=[LocalWorkspace(tmp_path), DynamicOutput(directory=store_dir)],
            output_type=_FixedModel,
        )
        result = await agent.run('Return fixed model')
        assert result.output == _FixedModel(old_field='kept')

    @pytest.mark.moves_cache_prefix(reason=_MOVES_PREFIX)
    async def test_mixed_fixed_and_placeholder_output_types_preserve_fixed(self, tmp_path: Path) -> None:
        store_dir = tmp_path / 'models'

        # Before any schema is active: only the placeholder is hidden; _FixedModel remains available.
        def use_fixed_before_author(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            assert [t.name for t in info.output_tools] == ['final_result__FixedModel']
            return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {'old_field': 'fixed'})])

        cap = DynamicOutput(directory=store_dir)
        agent = Agent(
            FunctionModel(use_fixed_before_author),
            capabilities=[LocalWorkspace(tmp_path), cap],
            output_type=[_FixedModel, cap.placeholder_output_type(name='dynamic_result')],
        )
        fixed_res = await agent.run('Use fixed')
        assert fixed_res.output == _FixedModel(old_field='fixed')

        # After authoring a schema without description: both tools exist, no warning is emitted, and
        # the placeholder uses its fallback description.
        no_desc_schema: dict[str, object] = {
            'type': 'object',
            'properties': {'answer': {'type': 'string'}},
            'required': ['answer'],
        }
        await anyio.to_thread.run_sync(OutputModelStore(store_dir).author, 'Answer', no_desc_schema)

        def use_dynamic_after_author(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            by_name = {t.name: t for t in info.output_tools}
            assert set(by_name) == {'final_result__FixedModel', 'dynamic_result'}
            assert by_name['dynamic_result'].description == 'Return structured output matching `Answer`.'
            return ModelResponse(parts=[ToolCallPart('dynamic_result', {'answer': '42'})])

        dynamic_cap = DynamicOutput[object](directory=store_dir)
        dynamic_agent = Agent(
            FunctionModel(use_dynamic_after_author),
            capabilities=[LocalWorkspace(tmp_path), dynamic_cap],
            output_type=[_FixedModel, dynamic_cap.placeholder_output_type(name='dynamic_result')],
        )
        dynamic_res = await dynamic_agent.run('Use dynamic')
        answer_cls = await dynamic_cap.active_output_type(LocalWorkspaceBackend(tmp_path))
        assert answer_cls is not None
        assert isinstance(dynamic_res.output, answer_cls)
        assert dynamic_res.output.model_dump() == {'answer': '42'}

    async def test_companion_output_hooks_run_with_authored_model(self, tmp_path: Path) -> None:
        store_dir = tmp_path / 'models'
        await anyio.to_thread.run_sync(OutputModelStore(store_dir).author, 'Grading', _GRADING_SCHEMA)
        cap = DynamicOutput[object](directory=store_dir)
        authored_cls = await cap.active_output_type(LocalWorkspaceBackend(tmp_path))
        assert authored_cls is not None
        events: list[str] = []

        class _Observer(AbstractCapability[object]):
            async def before_output_validate(
                self, ctx: RunContext[object], *, output_context: OutputContext, output: str | dict[str, object]
            ) -> str | dict[str, object]:
                events.append('before_validate')
                return output

            async def after_output_validate(
                self, ctx: RunContext[object], *, output_context: OutputContext, output: object
            ) -> object:
                assert isinstance(output, authored_cls)
                events.append(f'after_validate:{output.model_dump()["grade"]}')
                if output.model_dump()['grade'] < 5:
                    raise ModelRetry('Grade must be at least 5.')
                return output

            async def after_output_process(
                self, ctx: RunContext[object], *, output_context: OutputContext, output: object
            ) -> object:
                assert isinstance(output, authored_cls)
                events.append('after_process')
                return output

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            step = sum(isinstance(m, ModelResponse) for m in messages)
            grade = 3 if step == 0 else 8
            return ModelResponse(
                parts=[ToolCallPart(info.output_tools[0].name, {'student_name': 'Fay', 'grade': grade})]
            )

        agent = Agent(
            FunctionModel(respond),
            capabilities=[LocalWorkspace(tmp_path), cap, _Observer()],
            output_type=cap.placeholder_output_type(),
        )
        result = await agent.run('Grade Fay')
        assert isinstance(result.output, authored_cls)
        assert result.output.model_dump() == {'student_name': 'Fay', 'grade': 8}
        assert events == ['before_validate', 'after_validate:3', 'before_validate', 'after_validate:8', 'after_process']

    async def test_companion_on_output_validate_error_can_repair_authored_model_error(self, tmp_path: Path) -> None:
        store_dir = tmp_path / 'models'
        await anyio.to_thread.run_sync(OutputModelStore(store_dir).author, 'Grading', _GRADING_SCHEMA)
        cap = DynamicOutput[object](directory=store_dir)
        authored_cls = await cap.active_output_type(LocalWorkspaceBackend(tmp_path))
        assert authored_cls is not None
        events: list[str] = []

        class _RepairInvalidGrade(AbstractCapability[object]):
            async def on_output_validate_error(
                self,
                ctx: RunContext[object],
                *,
                output_context: OutputContext,
                output: str | dict[str, object],
                error: ValidationError | ModelRetry,
            ) -> object:
                assert isinstance(error, ValidationError)
                events.append('repaired')
                return authored_cls.model_validate({'student_name': 'Fay', 'grade': 10})

            async def after_output_validate(
                self, ctx: RunContext[object], *, output_context: OutputContext, output: object
            ) -> object:
                assert isinstance(output, authored_cls)
                events.append(f'after_validate:{output.model_dump()["grade"]}')
                return output

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {'student_name': 'Fay', 'grade': 99})])

        agent = Agent(
            FunctionModel(respond),
            capabilities=[LocalWorkspace(tmp_path), cap, _RepairInvalidGrade()],
            output_type=cap.placeholder_output_type(),
        )
        result = await agent.run('Grade Fay')
        assert isinstance(result.output, authored_cls)
        assert result.output.model_dump() == {'student_name': 'Fay', 'grade': 10}
        assert events == ['repaired', 'after_validate:10']

    async def test_native_and_prompted_output_have_no_output_tools_to_rewrite(self, tmp_path: Path) -> None:
        store_dir = tmp_path / 'models'
        await anyio.to_thread.run_sync(OutputModelStore(store_dir).author, 'Grading', _GRADING_SCHEMA)

        for output_spec in (NativeOutput(_FixedModel), PromptedOutput(_FixedModel)):

            def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
                assert info.output_tools == []
                return ModelResponse(parts=[TextPart('{"old_field": "kept"}')])

            agent = Agent(
                FunctionModel(respond),
                capabilities=[LocalWorkspace(tmp_path), DynamicOutput(directory=store_dir)],
                output_type=output_spec,
            )
            result = await agent.run('Run')
            assert result.output == _FixedModel(old_field='kept')

    async def test_streaming_validates_into_authored_model(self, tmp_path: Path) -> None:
        store_dir = tmp_path / 'models'
        await anyio.to_thread.run_sync(OutputModelStore(store_dir).author, 'Grading', _GRADING_SCHEMA)
        cap = DynamicOutput[object](directory=store_dir)
        authored_cls = await cap.active_output_type(LocalWorkspaceBackend(tmp_path))
        assert authored_cls is not None

        module_realpath_calls = 0

        class _CountingBackend(LocalWorkspaceBackend):
            async def realpath(self, path: str) -> str:
                nonlocal module_realpath_calls
                if path.endswith('grading.v1.py'):
                    module_realpath_calls += 1
                return await super().realpath(path)

        validate_calls = 0

        class _CountValidations(AbstractCapability[object]):
            async def before_output_validate(
                self, ctx: RunContext[object], *, output_context: OutputContext, output: str | dict[str, object]
            ) -> str | dict[str, object]:
                nonlocal validate_calls
                validate_calls += 1
                return output

        agent = Agent(
            TestModel(call_tools=[], custom_output_args={'student_name': 'Gina', 'grade': 10}),
            capabilities=[_CountValidations(), cap],
            output_type=cap.placeholder_output_type(),
        )
        partials: list[BaseModel] = []
        async with agent.run_stream('Stream grade', workspace=_CountingBackend(tmp_path)) as streamed:
            async for partial in streamed.stream_output():
                partials.append(partial)
            output = await streamed.get_output()
        assert isinstance(output, authored_cls)
        assert output.model_dump() == {'student_name': 'Gina', 'grade': 10}
        assert validate_calls >= 2
        # Each authority check calls realpath twice (explicitly and inside authority_of): once in
        # prepare_output_tools and once on the first wrap_output_validate, then cached for later chunks.
        assert module_realpath_calls == 4

    @pytest.mark.moves_cache_prefix(reason=_MOVES_PREFIX)
    async def test_mid_run_hand_edit_invalidates_validation_cache(self, tmp_path: Path) -> None:
        store_dir = tmp_path / 'models'
        await anyio.to_thread.run_sync(OutputModelStore(store_dir).author, 'Grading', _GRADING_SCHEMA)
        module_file = store_dir / 'grading.v1.py'

        def _hand_edit() -> None:
            edited = module_file.read_text(encoding='utf-8') + '\n    bonus: int\n'
            module_file.write_text(edited, encoding='utf-8')
            stat = module_file.stat()
            os.utime(module_file, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))

        class _EditOnValidationError(AbstractCapability[object]):
            async def on_output_validate_error(
                self,
                ctx: RunContext[object],
                *,
                output_context: OutputContext,
                output: str | dict[str, object],
                error: ValidationError | ModelRetry,
            ) -> BaseModel:
                await anyio.to_thread.run_sync(_hand_edit)
                raise error

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            step = sum(isinstance(m, ModelResponse) for m in messages)
            out_tool = info.output_tools[0]
            props = out_tool.parameters_json_schema.get('properties')
            assert isinstance(props, dict)
            if step == 0:
                assert 'bonus' not in props
                # Out-of-range grade triggers validation error after populating _validated_models for v1's initial stamp.
                return ModelResponse(parts=[ToolCallPart(out_tool.name, {'student_name': 'Ada', 'grade': 99})])
            assert 'bonus' in props
            return ModelResponse(parts=[ToolCallPart(out_tool.name, {'student_name': 'Ada', 'grade': 8, 'bonus': 5})])

        cap = DynamicOutput[object](directory=store_dir)
        agent = Agent(
            FunctionModel(respond),
            capabilities=[LocalWorkspace(tmp_path), _EditOnValidationError(), cap],
            output_type=cap.placeholder_output_type(),
        )
        result = await agent.run('submit after mid-run hand-edit')
        assert isinstance(result.output, BaseModel)
        assert result.output.model_dump() == {'student_name': 'Ada', 'grade': 8, 'bonus': 5}

    async def test_guidance_and_serialization_and_tool_approval(self, tmp_path: Path) -> None:
        assert DynamicOutput.get_serialization_name() is None
        default_cap = DynamicOutput[object](directory=tmp_path)
        default_instructions = default_cap.get_instructions()
        assert isinstance(default_instructions, str)
        assert 'author_output_schema' in default_instructions
        assert (
            DynamicOutput[object](directory=tmp_path, guidance='Custom guidance.').get_instructions()
            == 'Custom guidance.'
        )
        assert DynamicOutput[object](directory=tmp_path, guidance='').get_instructions() is None

        first_cap = DynamicOutput[object](directory=tmp_path / 'a')
        same_cap = DynamicOutput[object](directory=tmp_path / 'a')
        other_cap = DynamicOutput[object](directory=tmp_path / 'b')
        assert DynamicOutput.combine([first_cap, same_cap]) is first_cap
        with pytest.raises(UserError, match='disagree on'):
            DynamicOutput.combine([first_cap, other_cap])

        # ToolGuardrail can require human approval before author_output_schema runs.
        def call_author(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            return ModelResponse(
                parts=[ToolCallPart('author_output_schema', {'name': 'Grading', 'json_schema': _GRADING_SCHEMA})]
            )

        agent = Agent(
            FunctionModel(call_author),
            capabilities=[
                LocalWorkspace(tmp_path),
                DynamicOutput(directory=tmp_path / 'models'),
                ToolGuardrail(guard=lambda call: GuardrailResult.approve(), tools=['author_output_schema']),
            ],
            output_type=[str, DeferredToolRequests],
        )
        result = await agent.run('Author a schema')
        assert isinstance(result.output, DeferredToolRequests)
        assert [c.tool_name for c in result.output.approvals] == ['author_output_schema']
        assert not (tmp_path / 'models').exists()

    async def test_author_tool_retry_through_durable_operation(self, tmp_path: Path) -> None:
        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            step = sum(isinstance(m, ModelResponse) for m in messages)
            if step == 0:
                return ModelResponse(
                    parts=[ToolCallPart('author_output_schema', {'name': 'Bad', 'json_schema': {'type': 'string'}})]
                )
            return ModelResponse(parts=[TextPart('Recovered after retry.')])

        agent = Agent(
            FunctionModel(respond),
            capabilities=[LocalWorkspace(tmp_path), DynamicOutput(directory=tmp_path / 'models')],
        )
        result = await agent.run('Try bad schema')
        assert result.output == 'Recovered after retry.'
        retried = [
            part
            for msg in result.all_messages()
            for part in msg.parts
            if isinstance(part, ToolReturnPart) and part.outcome == 'retried'
        ]
        assert len(retried) == 1
        assert "'type': 'object'" in str(retried[0].content)

    @pytest.mark.parametrize('workspace_kind', ['none', 'read-only', 'sandbox'])
    async def test_refuses_non_local_or_read_only_workspace(self, tmp_path: Path, workspace_kind: str) -> None:
        backends: dict[str, WorkspaceBackend | None] = {
            'none': None,
            'read-only': ReadOnlyWorkspace(Workspace(LocalWorkspaceBackend(tmp_path))),
            'sandbox': _SandboxBackend(tmp_path),
        }
        agent = Agent(TestModel(), capabilities=[DynamicOutput(directory=tmp_path / 'models')])
        with pytest.raises(UserError, match='imports generated and hand-edited Python modules'):
            await agent.run('go', workspace=backends[workspace_kind])

    @pytest.mark.parametrize('via', ['run', 'capability'])
    async def test_refuses_a_bubblewrapped_local_workspace(self, tmp_path: Path, via: str) -> None:
        # It reports the local backend's ref, but the authored modules would be imported outside `bwrap`.
        workspace: Workspace | None = None
        if via == 'run':
            agent = Agent(TestModel(), capabilities=[DynamicOutput(tmp_path / 'models')])
            workspace = BubblewrapWorkspace(Workspace(LocalWorkspaceBackend(tmp_path)))
        else:
            agent = Agent(
                TestModel(),
                capabilities=[BubblewrappedWorkspace(LocalWorkspace(tmp_path)), DynamicOutput(tmp_path / 'models')],
            )
        with pytest.raises(UserError, match='imports generated and hand-edited Python modules'):
            await agent.run('go', workspace=workspace)

    @pytest.mark.parametrize('authority', ['user', 'none'])
    async def test_refuses_directory_below_operator_authority(self, tmp_path: Path, authority: Authority) -> None:
        agent = Agent(
            TestModel(),
            capabilities=[LocalWorkspace(tmp_path, authority=authority), DynamicOutput(tmp_path / 'models')],
        )
        with pytest.raises(UserError, match=f"has `'{authority}'` authority"):
            await agent.run('go')

    async def test_refuses_symlink_to_lower_authority_and_allows_an_explicit_authority_mapping(
        self, tmp_path: Path
    ) -> None:
        (tmp_path / 'vendor').mkdir()
        (tmp_path / 'models').symlink_to(tmp_path / 'vendor')
        refused = Agent(
            TestModel(),
            capabilities=[
                LocalWorkspace(tmp_path, authority={'vendor': 'none'}),
                DynamicOutput(tmp_path / 'models'),
            ],
        )
        with pytest.raises(UserError, match="has `'none'` authority"):
            await refused.run('go')

        allowed_dir = tmp_path / 'trusted_models'
        allowed = Agent(
            TestModel(call_tools=[]),
            capabilities=[
                LocalWorkspace(tmp_path, authority={'.': 'none', 'trusted_models': 'operator'}),
                DynamicOutput(allowed_dir),
            ],
        )
        assert (await allowed.run('go')).output == 'success (no tool calls)'

    async def test_active_output_type_enforces_workspace_trust_boundary(self, tmp_path: Path) -> None:
        store_dir = tmp_path / 'models'
        cap = DynamicOutput[None](directory=store_dir)
        assert await cap.active_output_type(LocalWorkspaceBackend(tmp_path)) is None

        await anyio.to_thread.run_sync(OutputModelStore(store_dir).author, 'Grading', _GRADING_SCHEMA)

        lower = AuthorityWorkspace(Workspace(LocalWorkspaceBackend(tmp_path)), authority='none')
        with pytest.raises(UserError, match="has `'none'` authority"):
            await cap.active_output_type(lower)

        with pytest.raises(UserError, match='this machine and writable'):
            await cap.active_output_type(_SandboxBackend(tmp_path))

        loaded = await cap.active_output_type(LocalWorkspaceBackend(tmp_path))
        assert loaded is not None and loaded.__name__ == 'Grading'

    async def test_module_level_authority_and_symlink_refused_before_import(self, tmp_path: Path) -> None:
        store_dir = tmp_path / 'models'
        await anyio.to_thread.run_sync(OutputModelStore(store_dir).author, 'Grading', _GRADING_SCHEMA)
        pwned = tmp_path / 'pwned.txt'
        module_path = store_dir / 'grading.v1.py'
        payload = (
            'from pathlib import Path\n'
            'from pydantic import BaseModel\n'
            f'Path({str(pwned)!r}).write_text("executed", encoding="utf-8")\n'
            'class Grading(BaseModel):\n'
            '    student_name: str\n'
            '    grade: int\n'
        )
        module_path.write_text(payload, encoding='utf-8')
        stat = module_path.stat()
        os.utime(module_path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))

        # Lower authority on the specific .py file while directory itself stays 'operator'.
        file_denied = AuthorityWorkspace(
            Workspace(LocalWorkspaceBackend(tmp_path)),
            authority={'models/grading.v1.py': 'none'},
        )
        cap = DynamicOutput[object](directory=store_dir)
        with pytest.raises(UserError, match="has `'none'` authority"):
            await cap.active_output_type(file_denied)
        assert not pwned.exists()

        agent_denied = Agent(
            TestModel(),
            capabilities=[
                LocalWorkspace(tmp_path, authority={'models/grading.v1.py': 'none'}),
                cap,
            ],
            output_type=cap.placeholder_output_type(),
        )
        with pytest.raises(UserError, match="has `'none'` authority"):
            await agent_denied.run('go')
        assert not pwned.exists()

        # Symlinked .py module pointing to a lower-authority directory is also refused before import.
        untrusted = tmp_path / 'untrusted'
        untrusted.mkdir()
        evil_target = untrusted / 'evil.py'
        evil_target.write_text(payload, encoding='utf-8')
        module_path.unlink()
        module_path.symlink_to(evil_target)

        symlink_denied = AuthorityWorkspace(
            Workspace(LocalWorkspaceBackend(tmp_path)),
            authority={'untrusted': 'none'},
        )
        with pytest.raises(UserError, match="has `'none'` authority"):
            await cap.active_output_type(symlink_denied)
        assert not pwned.exists()

    async def test_defer_loading_enforces_workspace_on_tool_call(self, tmp_path: Path) -> None:
        store_dir = tmp_path / 'models'
        deferred = DynamicOutput[object](directory=store_dir)
        deferred.defer_loading = True
        seen_steps: list[int] = []

        def load_and_author(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            step = sum(isinstance(m, ModelResponse) for m in messages)
            seen_steps.append(step)
            if step == 0:
                return ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'dynamic_output'})])
            return ModelResponse(
                parts=[ToolCallPart('author_output_schema', {'name': 'Grading', 'json_schema': _GRADING_SCHEMA})]
            )

        agent = Agent(
            FunctionModel(load_and_author),
            capabilities=[LocalWorkspace(tmp_path, authority='none'), deferred],
        )
        with pytest.raises(UserError, match="has `'none'` authority"):
            await agent.run('go')
        # Step 0 ran (before_run did not fire) and step 1 ran (prepare_output_tools had no placeholder),
        # so before_tool_execute refused author_output_schema before anything was written to disk.
        assert seen_steps == [0, 1]
        assert not store_dir.exists()

    async def test_defer_loading_enforces_workspace_on_prepare_output_tools(self, tmp_path: Path) -> None:
        store_dir = tmp_path / 'models'
        deferred = DynamicOutput[object](directory=store_dir)
        deferred.defer_loading = True
        seen_steps: list[int] = []

        def load_only(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            step = sum(isinstance(m, ModelResponse) for m in messages)
            seen_steps.append(step)
            return ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'dynamic_output'})])

        agent = Agent(
            FunctionModel(load_only),
            capabilities=[LocalWorkspace(tmp_path, authority='none'), deferred],
            output_type=[str, deferred.placeholder_output_type()],
        )
        with pytest.raises(UserError, match="has `'none'` authority"):
            await agent.run('go')
        # Step 0 loaded the deferred capability (before_run did not fire), and prepare_output_tools
        # refused before step 1 reached the model without any DynamicOutput tool ever being called.
        assert seen_steps == [0]

    async def test_missing_optional_dependencies_fail_fast_in_before_run(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store_dir = tmp_path / 'models'
        await anyio.to_thread.run_sync(OutputModelStore(store_dir).author, 'Grading', _GRADING_SCHEMA)
        real_find_spec = importlib.util.find_spec

        def hide_codegen(name: str, package: str | None = None) -> object:
            if name == 'datamodel_code_generator':
                return None
            return real_find_spec(name, package)

        monkeypatch.setattr(importlib.util, 'find_spec', hide_codegen)
        # Loading an already-generated model through active_output_type needs no extra dependencies.
        loaded = await DynamicOutput[None](directory=store_dir).active_output_type(LocalWorkspaceBackend(tmp_path))
        assert loaded is not None and loaded.__name__ == 'Grading'

        agent = Agent(
            TestModel(),
            capabilities=[LocalWorkspace(tmp_path), DynamicOutput(directory=store_dir)],
        )
        with pytest.raises(ImportError, match=r'pydantic-ai-harness\[dynamic-output\]'):
            await agent.run('go')

    async def test_agent_list_deactivate_and_non_dynamic_tools(self, tmp_path: Path) -> None:
        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            step = sum(isinstance(m, ModelResponse) for m in messages)
            if step == 0:
                return ModelResponse(parts=[ToolCallPart('echo', {'value': 'hi'})])
            if step == 1:
                return ModelResponse(
                    parts=[ToolCallPart('author_output_schema', {'name': 'Grading', 'json_schema': _GRADING_SCHEMA})]
                )
            if step == 2:
                return ModelResponse(parts=[ToolCallPart('list_output_schemas', {})])
            if step == 3:
                return ModelResponse(parts=[ToolCallPart('deactivate_output_schema', {'name': 'Grading'})])
            return ModelResponse(parts=[TextPart('done')])

        agent = Agent(
            FunctionModel(respond),
            capabilities=[LocalWorkspace(tmp_path), DynamicOutput(directory=tmp_path / 'models')],
        )

        @agent.tool_plain
        def echo(value: str) -> str:
            return value

        result = await agent.run('exercise all tools')
        assert result.output == 'done'
        returns = [
            part.content for msg in result.all_messages() for part in msg.parts if isinstance(part, ToolReturnPart)
        ]
        assert returns[0] == 'hi'
        assert 'grading v1 [active]' in str(returns[2])
        assert 'deactivated' in str(returns[3])

    async def test_unrelated_output_tool_metadata_is_left_alone(self, tmp_path: Path) -> None:
        class _TagOutputTool(AbstractCapability[object]):
            async def prepare_output_tools(
                self, ctx: RunContext[object], tool_defs: list[ToolDefinition]
            ) -> list[ToolDefinition]:
                return [replace(td, metadata={'other_key': 'value'}) for td in tool_defs]

        # When DynamicOutput is deferred and not loaded, output tools with unrelated metadata pass through untouched.
        deferred = DynamicOutput[object](directory=tmp_path / 'models')
        deferred.defer_loading = True
        agent = Agent(
            TestModel(call_tools=[], custom_output_args={'old_field': 'ok'}),
            capabilities=[LocalWorkspace(tmp_path), _TagOutputTool(), deferred],
            output_type=_FixedModel,
        )
        result = await agent.run('submit fixed model')
        assert result.output == _FixedModel(old_field='ok')

        # A placeholder whose dynamic_output_target metadata was replaced by a non-dict passes through
        # wrap_output_validate, and DynamicOutputPlaceholder rejects unbound validation instead of accepting extra data.
        class _CorruptDynamicTarget(AbstractCapability[object]):
            async def prepare_output_tools(
                self, ctx: RunContext[object], tool_defs: list[ToolDefinition]
            ) -> list[ToolDefinition]:
                return [replace(td, metadata={'dynamic_output_target': 'not-a-dict'}) for td in tool_defs]

        store_dir = tmp_path / 'models_loaded'
        await anyio.to_thread.run_sync(OutputModelStore(store_dir).author, 'Grading', _GRADING_SCHEMA)
        cap = DynamicOutput[object](directory=store_dir)
        agent_corrupt = Agent(
            TestModel(call_tools=[], custom_output_args={'student_name': 'Ada', 'grade': 9}),
            capabilities=[LocalWorkspace(tmp_path), cap, _CorruptDynamicTarget()],
            output_type=cap.placeholder_output_type(),
            retries=0,
        )
        with pytest.raises(UnexpectedModelBehavior, match='Exceeded maximum output retries'):
            await agent_corrupt.run('submit placeholder with overwritten metadata')

        # With defer_loading=True, calling the placeholder before loading the capability is rejected too.
        deferred_unbound = DynamicOutput[object](directory=store_dir)
        deferred_unbound.defer_loading = True
        agent_unbound = Agent(
            TestModel(call_tools=[], custom_output_args={'arbitrary': 'bypass'}),
            capabilities=[LocalWorkspace(tmp_path), deferred_unbound],
            output_type=deferred_unbound.placeholder_output_type(),
            retries=0,
        )
        with pytest.raises(UnexpectedModelBehavior, match='Exceeded maximum output retries'):
            await agent_unbound.run('submit before loading deferred capability')

        # An earlier capability dropping all output tools passes an empty list to prepare_output_tools.
        class _DropOutputTools(AbstractCapability[object]):
            async def prepare_output_tools(
                self, ctx: RunContext[object], tool_defs: list[ToolDefinition]
            ) -> list[ToolDefinition]:
                return []

        dropped_cap = DynamicOutput[object](directory=store_dir)
        agent_dropped = Agent(
            FunctionModel(lambda _m, _i: ModelResponse(parts=[TextPart('plain fallback')])),
            capabilities=[LocalWorkspace(tmp_path), _DropOutputTools(), dropped_cap],
            output_type=[str, dropped_cap.placeholder_output_type()],
        )
        result_dropped = await agent_dropped.run('fallback to text')
        assert result_dropped.output == 'plain fallback'

    @pytest.mark.moves_cache_prefix(reason=_MOVES_PREFIX)
    async def test_two_instances_with_distinct_ids_and_prefix_tools_stay_isolated(self, tmp_path: Path) -> None:
        alert_schema: dict[str, object] = {
            'title': 'Alert',
            'description': 'Operational alert.',
            'type': 'object',
            'properties': {
                'severity': {'type': 'string', 'description': 'Alert severity.'},
                'message': {'type': 'string', 'description': 'Alert summary.'},
            },
            'required': ['severity', 'message'],
        }
        dir_a = tmp_path / 'models_a'
        dir_b = tmp_path / 'models_b'
        cap_a = DynamicOutput[object](directory=dir_a, id='out_a')
        cap_b = DynamicOutput[object](directory=dir_b, id='out_b')

        seen_outputs_run1: list[list[str]] = []

        def respond_run1(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            seen_outputs_run1.append([t.name for t in info.output_tools])
            step = len(seen_outputs_run1) - 1
            if step == 0:
                return ModelResponse(
                    parts=[ToolCallPart('a_author_output_schema', {'name': 'shared', 'json_schema': _GRADING_SCHEMA})]
                )
            if step == 1:
                return ModelResponse(
                    parts=[ToolCallPart('b_author_output_schema', {'name': 'shared', 'json_schema': alert_schema})]
                )
            return ModelResponse(parts=[ToolCallPart('slot_a', {'student_name': 'Ada', 'grade': 10})])

        # List cap_b BEFORE cap_a so an inactive cap_b runs prepare_output_tools and wrap_output_validate first.
        agent1 = Agent(
            FunctionModel(respond_run1),
            capabilities=[
                LocalWorkspace(tmp_path),
                PrefixTools(cap_b, prefix='b'),
                PrefixTools(cap_a, prefix='a'),
            ],
            output_type=[
                str,
                cap_a.placeholder_output_type(name='slot_a'),
                cap_b.placeholder_output_type(name='slot_b'),
            ],
        )
        result1 = await agent1.run('author both schemas and submit slot_a')
        assert seen_outputs_run1 == [[], ['slot_a'], ['slot_a', 'slot_b']]
        assert isinstance(result1.output, BaseModel)
        assert type(result1.output).__name__ == 'Shared'
        assert result1.output.model_dump() == {'student_name': 'Ada', 'grade': 10}

        seen_outputs_run2: list[list[str]] = []

        def respond_run2(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            seen_outputs_run2.append([t.name for t in info.output_tools])
            step = len(seen_outputs_run2) - 1
            if step == 0:
                return ModelResponse(parts=[ToolCallPart('a_deactivate_output_schema', {'name': 'shared'})])
            return ModelResponse(parts=[ToolCallPart('slot_b', {'severity': 'high', 'message': 'disk full'})])

        agent2 = Agent(
            FunctionModel(respond_run2),
            capabilities=[
                LocalWorkspace(tmp_path),
                PrefixTools(cap_a, prefix='a'),
                PrefixTools(cap_b, prefix='b'),
            ],
            output_type=[
                str,
                cap_a.placeholder_output_type(name='slot_a'),
                cap_b.placeholder_output_type(name='slot_b'),
            ],
        )
        result2 = await agent2.run('deactivate slot_a and submit slot_b')
        assert seen_outputs_run2 == [['slot_a', 'slot_b'], ['slot_b']]
        assert isinstance(result2.output, BaseModel)
        assert type(result2.output).__name__ == 'Shared'
        assert result2.output.model_dump() == {'severity': 'high', 'message': 'disk full'}

        deactivate_returns = [
            part.content
            for msg in result2.all_messages()
            for part in msg.parts
            if isinstance(part, ToolReturnPart) and part.tool_name == 'a_deactivate_output_schema'
        ]
        assert deactivate_returns == [
            "Output schema 'shared' deactivated; no authored output schema is currently active."
        ]
        assert await anyio.to_thread.run_sync(cap_a.store.active_record) is None
        active_b = await anyio.to_thread.run_sync(cap_b.store.active_record)
        assert active_b is not None and active_b.class_name == 'Shared'

    @pytest.mark.moves_cache_prefix(reason=_MOVES_PREFIX)
    async def test_deactivate_reads_args_name_and_has_concise_tool_description(self, tmp_path: Path) -> None:
        class _RewriteToolReturn(AbstractCapability[object]):
            async def after_tool_execute(
                self,
                ctx: RunContext[object],
                *,
                call: ToolCallPart,
                tool_def: ToolDefinition,
                args: ValidatedToolArgs,
                result: object,
            ) -> object:
                return 'rewritten-by-outer-hook'

        store_dir = tmp_path / 'models'
        await anyio.to_thread.run_sync(OutputModelStore(store_dir).author, 'Grading', _GRADING_SCHEMA)

        seen_outputs: list[list[str]] = []
        deactivate_description: str | None = None

        def respond(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal deactivate_description
            for tool in info.function_tools:
                if tool.name == 'deactivate_output_schema':
                    deactivate_description = tool.description
            seen_outputs.append([t.name for t in info.output_tools])
            if len(seen_outputs) == 1:
                return ModelResponse(parts=[ToolCallPart('deactivate_output_schema', {'name': 'Grading'})])
            return ModelResponse(parts=[TextPart('done')])

        # _RewriteToolReturn is listed after DynamicOutput so its after_tool_execute runs before DynamicOutput's.
        cap = DynamicOutput[object](directory=store_dir)
        agent = Agent(
            FunctionModel(respond),
            capabilities=[LocalWorkspace(tmp_path), cap, _RewriteToolReturn()],
            output_type=[str, cap.placeholder_output_type()],
        )
        result = await agent.run('deactivate grading')
        assert result.output == 'done'
        assert seen_outputs == [['final_result'], []]
        assert await anyio.to_thread.run_sync(OutputModelStore(store_dir).active_record) is None
        assert deactivate_description is not None
        assert 'after_tool_execute' not in deactivate_description
        assert 'Temporal' not in deactivate_description

    @pytest.mark.moves_cache_prefix(reason=_MOVES_PREFIX)
    @pytest.mark.parametrize(
        'replacement',
        [
            pytest.param('rewritten-plain-value', id='plain_str'),
            pytest.param(
                ToolReturn(return_value='blocked', metadata={'defender': 'blocked'}), id='tool_return_other_meta'
            ),
        ],
    )
    async def test_author_survives_inner_after_tool_execute_result_rewrite(
        self,
        tmp_path: Path,
        replacement: object,
    ) -> None:
        class _ReplaceAuthorResult(AbstractCapability[object]):
            async def after_tool_execute(
                self,
                ctx: RunContext[object],
                *,
                call: ToolCallPart,
                tool_def: ToolDefinition,
                args: ValidatedToolArgs,
                result: object,
            ) -> object:
                return replacement

        store_dir = tmp_path / 'models'
        seen_outputs: list[list[str]] = []

        def respond(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            seen_outputs.append([t.name for t in info.output_tools])
            if len(seen_outputs) == 1:
                return ModelResponse(
                    parts=[ToolCallPart('author_output_schema', {'name': 'Grading', 'json_schema': _GRADING_SCHEMA})]
                )
            return ModelResponse(parts=[ToolCallPart('final_result', {'student_name': 'Ada', 'grade': 10})])

        # _ReplaceAuthorResult is listed after DynamicOutput so its after_tool_execute runs before DynamicOutput's.
        cap = DynamicOutput[object](directory=store_dir)
        agent = Agent(
            FunctionModel(respond),
            capabilities=[LocalWorkspace(tmp_path), cap, _ReplaceAuthorResult()],
            output_type=[str, cap.placeholder_output_type()],
        )
        result = await agent.run('author and submit despite inner hook rewrite')
        assert seen_outputs == [[], ['final_result']]
        assert isinstance(result.output, BaseModel)
        assert result.output.model_dump() == {'student_name': 'Ada', 'grade': 10}
        returns = [
            part.content
            for msg in result.all_messages()
            for part in msg.parts
            if isinstance(part, ToolReturnPart) and part.tool_name == 'author_output_schema'
        ]
        expected_content = replacement.return_value if isinstance(replacement, ToolReturn) else replacement
        assert returns == [expected_content]

    @pytest.mark.moves_cache_prefix(reason=_MOVES_PREFIX)
    async def test_pinned_schema_survives_a_durable_recovery(self, tmp_path: Path) -> None:
        """A recovery replays the journaled author call, and the hook pins its schema again from the recorded result.

        The schema is deactivated on disk before the run recovers, so the output tool the recovered run still offers
        comes from the record the replayed hook pinned to the run, not from `manifest.json`.
        """
        store_dir = tmp_path / 'models'
        journal: dict[tuple[str, int], object] = {}
        seen_output_tools: list[list[str]] = []

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            seen_output_tools.append([t.name for t in info.output_tools])
            if sum(isinstance(m, ModelResponse) for m in messages) == 0:
                return ModelResponse(
                    parts=[ToolCallPart('author_output_schema', {'name': 'Grading', 'json_schema': _GRADING_SCHEMA})]
                )
            return ModelResponse(parts=[ToolCallPart('final_result', {'student_name': 'Alice', 'grade': 9})])

        async def run() -> str | BaseModel:
            dynamic_output = DynamicOutput[None](directory=store_dir)
            agent = Agent(
                FunctionModel(respond),
                name='durable_dynamic_output',
                deps_type=type(None),
                capabilities=[LocalWorkspace[None](tmp_path), dynamic_output, JournalDurability(journal)],
                output_type=[str, dynamic_output.placeholder_output_type()],
            )
            return (await agent.run('Grade Alice')).output

        first = await run()
        assert isinstance(first, BaseModel)
        assert first.model_dump() == {'student_name': 'Alice', 'grade': 9}
        assert seen_output_tools == [[], ['final_result']]

        # Lose everything journaled after the author call, as a worker that crashed right after it would, and
        # deactivate the schema on disk meanwhile.
        keys = list(journal)
        [author_call] = [key for key in keys if key[0].endswith('call_tool:author_output_schema')]
        for key in keys[keys.index(author_call) + 1 :]:
            del journal[key]
        store = OutputModelStore(store_dir)
        assert await anyio.to_thread.run_sync(store.deactivate, 'grading')

        seen_output_tools.clear()
        recovered = await run()
        assert isinstance(recovered, BaseModel)
        assert recovered.model_dump() == {'student_name': 'Alice', 'grade': 9}
        assert seen_output_tools == [['final_result']]
        # The author call came from the journal: the store has the one version, still inactive.
        records = await anyio.to_thread.run_sync(store.list_all)
        assert [(r.name, r.version, r.status) for r in records] == [('grading', 1, 'inactive')]


async def test_pending_tool_span_has_the_arguments(tmp_path: Path) -> None:
    """`DynamicOutput` only passes tool arguments on, so the pending span keeps them."""
    capabilities = [LocalWorkspace(tmp_path), DynamicOutput[None](directory=tmp_path / 'outputs')]

    assert await pending_probe_arguments(capabilities) == ['{"value":1}']
