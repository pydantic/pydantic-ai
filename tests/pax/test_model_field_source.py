"""Tests for `ModelFieldSource` in `pydantic_ai_pax.plugins.menus`."""

from __future__ import annotations

import io
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import Enum, StrEnum
from pathlib import Path
from typing import Annotated, Literal, TypeVar

import pytest
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    SecretBytes,
    SecretStr,
    SerializerFunctionWrapHandler,
    model_serializer,
)
from rich.console import Console

from pydantic_ai_pax.builtin_plugins.web.menu_forms import menu_info
from pydantic_ai_pax.plugins import ModelFieldSource, PluginHost
from pydantic_ai_pax.plugins.menus import FieldRow, FieldSource, ModelFieldSource as MenusModelFieldSource, SettingsMenu
from pydantic_ai_pax.ui.menus.field_menu import FieldMenu


class _Nested(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True, strict=True)

    value: int


def _strip_lower(value: str) -> str:
    cleaned = value.strip().lower()
    if not cleaned:
        raise ValueError('Must not be blank.')
    return cleaned


class _SampleSettings(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True, strict=True)

    name: str = 'default-name'
    optional_text: str | None = None
    defaulted_optional: str | None = 'fallback'
    annotated_text: Annotated[str, AfterValidator(_strip_lower)] | None = None
    enabled: bool = True
    count: int = Field(default=10, gt=0)
    ratio: float = 0.5
    tags: list[str] = Field(default_factory=list)
    nested: dict[str, _Nested] = Field(default_factory=dict)
    mode: Literal['auto', 'manual'] = 'auto'
    nullable_literal: Literal['fast', None] = None
    mixed: Literal[False, 'if-token-present'] = 'if-token-present'
    mixed_nullable: Literal['a', False, None] = None


class _SparseSettings(BaseModel):
    """Dumps only explicitly set fields, like `CompactionSettings` and `CoderSettings`."""

    model_config = ConfigDict(extra='forbid', frozen=True, strict=True)

    flag: bool = False
    limit: int = 100

    @model_serializer(mode='wrap')
    def _only_chosen(self, handler: SerializerFunctionWrapHandler) -> dict[str, JsonValue]:
        dumped: dict[str, JsonValue] = handler(self)
        return {key: value for key, value in dumped.items() if key in self.model_fields_set}


class _StrCode(StrEnum):
    ONE = '1'
    TRUE = 'true'


class _TextEnum(Enum):
    ONE = '1'


@dataclass(frozen=True)
class _Point:
    x: int


class _StringBackedSettings(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True)

    folder: Path = Path('default')
    code: _StrCode = _StrCode.ONE
    label: _TextEnum = _TextEnum.ONE
    when: datetime | None = None
    point: _Point | None = None


_ModelT = TypeVar('_ModelT', bound=BaseModel)


class _SecretAndExcludedSettings(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True, strict=True)

    name: str = 'default'
    token: SecretStr = SecretStr('default-token')
    raw_secret: SecretBytes = SecretBytes(b'default-bytes')
    internal: str = Field(default='default-internal', exclude=True)


class _MemoryHost:
    def __init__(self, initial: _SecretAndExcludedSettings) -> None:
        self.value = initial
        self.default_settings: dict[str, JsonValue] = {}

    def settings(self, model: type[_ModelT], /) -> _ModelT:
        assert isinstance(self.value, model)
        return self.value

    def save_settings(self, settings: BaseModel, /) -> None:
        assert isinstance(settings, _SecretAndExcludedSettings)
        self.value = settings


class _AliasedStrict(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True, strict=True)
    api_url: str = Field(default='https://default.example', alias='apiUrl')


class _AliasedDefault(BaseModel):
    api_url: str = Field(default='https://default.example', alias='apiUrl')


def _host(settings: dict[str, JsonValue] | None = None) -> tuple[PluginHost[None], list[dict[str, JsonValue]]]:
    saved: list[dict[str, JsonValue]] = []
    host = PluginHost[None](
        name='sample',
        console=Console(file=io.StringIO()),
        settings=dict(settings or {}),
        save_settings=saved.append,
    )
    return host, saved


def test_reexport_and_protocol_conformance() -> None:
    host, _ = _host()
    row = FieldRow(key='enabled', label='Enabled', description='Toggle.', default='true', choices=('true', 'false'))
    source = ModelFieldSource(host, _SampleSettings, title='Sample', rows=(row,))
    field_source: FieldSource = source
    assert field_source.title == 'Sample'
    assert list(field_source.rows()) == [row]
    menu = SettingsMenu(source=field_source)
    assert FieldMenu(menu.source).items()[0].value == 'enabled'
    assert ModelFieldSource is MenusModelFieldSource


def test_dynamic_rows_callable() -> None:
    host, _ = _host()
    calls = 0

    def make_rows() -> list[FieldRow]:
        nonlocal calls
        calls += 1
        return [FieldRow(key='name', label='Name', description='Display name.', default='default-name')]

    source = ModelFieldSource(host, _SampleSettings, title='Dynamic', rows=make_rows)
    assert len(source.rows()) == 1
    assert len(source.rows()) == 1
    assert calls == 2


def test_current_formats_all_field_types() -> None:
    host, _ = _host(
        {
            'name': 'alice',
            'defaulted_optional': None,
            'enabled': False,
            'count': 42,
            'ratio': 0.25,
            'tags': ['a', 'b'],
            'nested': {'k': {'value': 7}},
        }
    )
    source = ModelFieldSource(host, _SampleSettings, title='Sample')

    def row(key: str, default: str = '(not set)') -> FieldRow:
        return FieldRow(key=key, description='desc', default=default)

    assert source.current(row('name', 'default-name')) == 'alice'
    assert source.current(row('optional_text', '(not set up)')) == '(not set up)'
    assert source.current(row('defaulted_optional', 'fallback')) == '(not set)'
    assert source.current(row('enabled', 'true')) == 'false'
    assert source.current(row('count', '10')) == '42'
    assert source.current(row('ratio', '0.5')) == '0.25'
    assert source.current(row('tags', '[]')) == '["a", "b"]'
    assert source.current(row('nested', '{}')) == '{"k": {"value": 7}}'
    secret_set = FieldRow(key='name', description='Secret', default='(not set)', secret=True)
    secret_unset = FieldRow(key='optional_text', description='Secret', default='(not set)', secret=True)
    assert source.current(secret_set) == '(hidden)'
    assert source.current(secret_unset) == '(not set)'

    secret_source = ModelFieldSource(host, _SampleSettings, title='Secrets', rows=(secret_set, secret_unset))
    secret_menu = FieldMenu(secret_source)
    items = secret_menu.items()
    assert 'alice' not in items[0].label
    assert '(hidden)' in items[0].label
    assert 'alice' not in secret_menu.details(items[0])
    assert '(not set)' in items[1].label
    web_fields = {field.key: field.value for field in menu_info(SettingsMenu(source=secret_source), ()).fields}
    assert web_fields == {'name': '(hidden)', 'optional_text': '(not set)'}


def test_parse_and_apply_across_types() -> None:
    host, saved = _host()
    source = ModelFieldSource(host, _SampleSettings, title='Sample')

    # Pure str / str | None / Annotated[str, ...] / Literal[str, ...] never JSON-decode.
    name_row = FieldRow(key='name', label='Name', description='Name', default='default-name')
    assert source.apply(name_row, 'true') == 'Saved Name.'
    assert source.settings.name == 'true'

    opt_row = FieldRow(key='optional_text', description='Opt', default='(not set)')
    # Empty label falls back to row.key in the returned message.
    assert source.apply(opt_row, '12345') == 'Saved optional_text.'
    assert source.settings.optional_text == '12345'

    ann_row = FieldRow(key='annotated_text', label='Annotated', description='Ann', default='(not set)')
    assert source.apply(ann_row, '  HELLO  ') == 'Saved Annotated.'
    assert source.settings.annotated_text == 'hello'
    assert source.problem(ann_row, '   ') == 'Value error, Must not be blank.'

    mode_row = FieldRow(key='mode', label='Mode', description='Mode', default='auto')
    assert source.apply(mode_row, 'manual') == 'Saved Mode.'
    assert source.settings.mode == 'manual'

    nullable_lit_row = FieldRow(key='nullable_literal', label='Fast', description='Fast', default='(not set)')
    assert source.apply(nullable_lit_row, 'fast') == 'Saved Fast.'
    assert source.settings.nullable_literal == 'fast'

    # Pure non-str types JSON-decode cleanly and report validation errors.
    enabled_row = FieldRow(key='enabled', label='Enabled', description='Flag', default='true')
    assert source.apply(enabled_row, 'false') == 'Saved Enabled.'
    assert source.settings.enabled is False
    assert source.problem(enabled_row, 'not-bool') is not None

    count_row = FieldRow(key='count', label='Count', description='Count', default='10')
    assert source.apply(count_row, '25') == 'Saved Count.'
    assert source.settings.count == 25
    assert source.problem(count_row, '0') is not None
    assert source.problem(count_row, 'abc') is not None

    tags_row = FieldRow(key='tags', label='Tags', description='Tags', default='[]')
    assert source.apply(tags_row, '["x", "y"]') == 'Saved Tags.'
    assert source.settings.tags == ['x', 'y']

    nested_row = FieldRow(key='nested', label='Nested', description='Nested', default='{}')
    assert source.apply(nested_row, '{"a": {"value": 3}}') == 'Saved Nested.'
    assert source.settings.nested == {'a': _Nested(value=3)}

    # Mixed str + non-str Literals coerce non-str JSON ('false' -> False) and keep str text.
    mixed_row = FieldRow(key='mixed', label='Mixed', description='Mixed', default='if-token-present')
    assert source.apply(mixed_row, 'false') == 'Saved Mixed.'
    assert source.settings.mixed is False
    assert source.apply(mixed_row, 'if-token-present') == 'Saved Mixed.'
    assert source.settings.mixed == 'if-token-present'
    assert source.problem(mixed_row, 'true') is not None
    assert source.problem(mixed_row, '"if-token-present"') is not None

    mixed_null_row = FieldRow(key='mixed_nullable', label='Mixed null', description='Mixed', default='(not set)')
    assert source.apply(mixed_null_row, 'false') == 'Saved Mixed null.'
    assert source.settings.mixed_nullable is False
    assert source.apply(mixed_null_row, 'a') == 'Saved Mixed null.'
    assert source.settings.mixed_nullable == 'a'

    # Unknown field key falls back to raw string and fails extra='forbid' validation.
    unknown_row = FieldRow(key='unknown', label='Unknown', description='Unknown', default='')
    assert source.problem(unknown_row, 'anything') is not None

    assert len(saved) == 13


def test_reset_and_sparse_serializer() -> None:
    host, _ = _host({'flag': True})
    source = ModelFieldSource(host, _SparseSettings, title='Sparse')
    flag_row = FieldRow(key='flag', label='Flag', description='Flag', default='false')
    limit_row = FieldRow(key='limit', description='Limit', default='100')

    assert source.reset(flag_row) == 'Reset Flag.'
    assert source.settings.flag is False
    # Resetting an unset field on a sparse-dumping model succeeds without KeyError and falls back to key when unlabeled.
    assert source.reset(limit_row) == 'Reset limit.'
    assert source.settings.limit == 100


def test_subclass_hooks_and_plain_value_error() -> None:
    class _CustomSource(ModelFieldSource[_SampleSettings]):
        def updated(self, row: FieldRow, raw: str) -> _SampleSettings:
            if row.key == 'name' and raw == 'forbidden':
                raise ValueError('That name is reserved.')
            return super().updated(row, raw)

    host, _ = _host()
    source = _CustomSource(host, _SampleSettings, title='Custom')
    name_row = FieldRow(key='name', label='Name', description='Name', default='default-name')
    assert source.problem(name_row, 'forbidden') == 'That name is reserved.'
    assert source.problem(name_row, 'allowed') is None


@pytest.mark.parametrize('model', [_AliasedStrict, _AliasedDefault])
def test_aliased_fields_apply_and_reset(model: type[_AliasedStrict | _AliasedDefault]) -> None:
    row = FieldRow(key='api_url', label='URL', description='API URL.', default='https://default.example')
    host, saved = _host({'apiUrl': 'https://initial.example'})
    source = ModelFieldSource(host, model, title='Aliased', rows=(row,))
    assert source.current(row) == 'https://initial.example'
    assert source.problem(row, 'https://next.example') is None
    assert source.apply(row, 'https://next.example') == 'Saved URL.'
    assert source.settings.api_url == 'https://next.example'
    assert saved[-1] == {'apiUrl': 'https://next.example'}
    assert source.reset(row) == 'Reset URL.'
    assert source.settings.api_url == 'https://default.example'
    assert saved[-1] == {'apiUrl': 'https://default.example'}


def test_string_backed_types_stay_text_and_round_trip() -> None:
    host, _ = _host()
    source = ModelFieldSource(host, _StringBackedSettings, title='StringBacked')

    folder_row = FieldRow(key='folder', label='Folder', description='Folder.', default='default')
    assert source.apply(folder_row, '2024') == 'Saved Folder.'
    assert source.settings.folder == Path('2024')
    assert source.current(folder_row) == '2024'
    assert source.apply(folder_row, 'true') == 'Saved Folder.'
    assert source.settings.folder == Path('true')
    assert source.current(folder_row) == 'true'

    code_row = FieldRow(key='code', label='Code', description='Code.', default='1')
    assert source.apply(code_row, 'true') == 'Saved Code.'
    assert source.settings.code is _StrCode.TRUE
    assert source.apply(code_row, '1') == 'Saved Code.'
    assert source.settings.code is _StrCode.ONE
    assert source.current(code_row) == '1'

    label_row = FieldRow(key='label', label='Label', description='Label.', default='1')
    assert source.apply(label_row, '1') == 'Saved Label.'
    assert source.settings.label is _TextEnum.ONE
    assert source.current(label_row) == '1'

    when_row = FieldRow(key='when', label='When', description='When.', default='(not set)')
    # Must stay raw text rather than JSON-decoding `'2024'` into `int(2024)`.
    assert source.parse(when_row, '2024') == '2024'
    assert source.apply(when_row, '2026-12-03T12:00:00Z') == 'Saved When.'
    assert source.settings.when == datetime(2026, 12, 3, 12, 0, tzinfo=UTC)
    assert source.current(when_row) == '2026-12-03T12:00:00Z'

    point_row = FieldRow(key='point', label='Point', description='Point.', default='(not set)')
    assert source.apply(point_row, '{"x": 3}') == 'Saved Point.'
    assert source.settings.point == _Point(x=3)
    assert source.current(point_row) == '{"x": 3}'


def test_secret_and_excluded_fields_survive_unrelated_edits_and_resets() -> None:
    initial = _SecretAndExcludedSettings(
        name='initial',
        token=SecretStr('top-secret'),
        raw_secret=SecretBytes(b'raw-top-secret'),
        internal='keep-me',
    )
    host = _MemoryHost(initial)
    source = ModelFieldSource(host, _SecretAndExcludedSettings, title='SecretsAndExcluded')
    name_row = FieldRow(key='name', label='Name', description='Name.', default='default')
    token_row = FieldRow(key='token', label='Token', description='Token.', default='(not set)', secret=True)

    assert source.current(token_row) == '(hidden)'
    assert source.apply(name_row, 'updated') == 'Saved Name.'
    assert host.value.name == 'updated'
    assert host.value.token.get_secret_value() == 'top-secret'
    assert host.value.raw_secret.get_secret_value() == b'raw-top-secret'
    assert host.value.internal == 'keep-me'

    assert source.reset(name_row) == 'Reset Name.'
    assert host.value.name == 'default'
    assert host.value.token.get_secret_value() == 'top-secret'
    assert host.value.raw_secret.get_secret_value() == b'raw-top-secret'
    assert host.value.internal == 'keep-me'
