import json
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Annotated, Any, Literal, cast
from unittest.mock import Mock

import pytest
from pydantic import AfterValidator, BaseModel, PlainValidator, create_model

from pydantic_ai import RunContext
from pydantic_ai._function_schema import function_schema, takes_ctx as _takes_ctx
from pydantic_ai.messages import AudioUrl, DocumentUrl, FileUrl, ImageUrl, VideoUrl
from pydantic_ai.tools import GenerateToolJsonSchema


def test_regular_function_with_ctx():
    """Test regular function that takes RunContext as first parameter."""

    def func_with_ctx(ctx: RunContext[Any], x: int) -> str: ...  # pragma: no cover

    assert _takes_ctx(func_with_ctx) is True


def test_regular_function_without_ctx():
    """Test regular function that doesn't take RunContext as first parameter."""

    def func_without_ctx(x: int, y: str) -> str: ...  # pragma: no cover

    assert _takes_ctx(func_without_ctx) is False


def test_regular_function_no_params():
    """Test regular function with no parameters."""

    def func_no_params() -> str: ...  # pragma: no cover

    assert _takes_ctx(func_no_params) is False


def test_regular_function_ctx_not_first():
    """Test regular function where RunContext is not the first parameter."""

    def func_ctx_not_first(x: int, ctx: RunContext[Any]) -> str: ...  # pragma: no cover

    assert _takes_ctx(func_ctx_not_first) is False


def test_partial_function_with_ctx():
    """Test partial function where original function takes RunContext as first parameter."""

    def original_func(ctx: RunContext[Any], x: int, y: str) -> str: ...  # pragma: no cover

    # Create partial with y bound
    partial_func = partial(original_func, y='bound')

    assert _takes_ctx(partial_func) is True


def test_partial_function_without_ctx():
    """Test partial function where original function doesn't take RunContext."""

    def original_func(x: int, y: str, z: float) -> str: ...  # pragma: no cover

    # Create partial with z bound
    partial_func = partial(original_func, z=3.14)

    assert _takes_ctx(partial_func) is False


def test_partial_function_ctx_bound():
    """Test partial function where RunContext parameter is bound."""

    def original_func(ctx: RunContext[Any], x: int, y: str) -> str: ...  # pragma: no cover

    mock_ctx = Mock(spec=RunContext[Any])
    partial_func = partial(original_func, ctx=mock_ctx)

    assert _takes_ctx(partial_func) is True


def test_callable_class_with_ctx():
    """Test callable class where __call__ takes RunContext as first parameter."""

    class CallableWithCtx:
        def __call__(self, ctx: RunContext[Any], x: int) -> str: ...  # pragma: no cover

    callable_obj = CallableWithCtx()

    assert _takes_ctx(callable_obj) is True


def test_callable_class_without_ctx():
    """Test callable class where __call__ doesn't take RunContext."""

    class CallableWithoutCtx:
        def __call__(self, x: int, y: str) -> str: ...  # pragma: no cover

    callable_obj = CallableWithoutCtx()

    assert _takes_ctx(callable_obj) is False


def test_callable_class_ctx_not_first():
    """Test callable class where RunContext is not the first parameter."""

    class CallableCtxNotFirst:
        def __call__(self, x: int, ctx: RunContext[Any]) -> str: ...  # pragma: no cover

    callable_obj = CallableCtxNotFirst()

    assert _takes_ctx(callable_obj) is False


def test_method_with_ctx():
    """Test bound method that takes RunContext as first parameter (after )."""

    class TestClass:
        def method_with_ctx(self, ctx: RunContext[Any], x: int) -> str: ...  # pragma: no cover

    obj = TestClass()
    bound_method = obj.method_with_ctx

    assert _takes_ctx(bound_method) is True


def test_method_without_ctx():
    """Test bound method that doesn't take RunContext."""

    class TestClass:
        def method_without_ctx(self, x: int, y: str) -> str: ...  # pragma: no cover

    obj = TestClass()
    bound_method = obj.method_without_ctx

    assert _takes_ctx(bound_method) is False


def test_static_method_with_ctx():
    """Test static method that takes RunContext as first parameter."""

    class TestClass:
        @staticmethod
        def static_method_with_ctx(ctx: RunContext[Any], x: int) -> str: ...  # pragma: no cover

    assert _takes_ctx(TestClass.static_method_with_ctx) is True


def test_static_method_without_ctx():
    """Test static method that doesn't take RunContext."""

    class TestClass:
        @staticmethod
        def static_method_without_ctx(x: int, y: str) -> str: ...  # pragma: no cover

    assert _takes_ctx(TestClass.static_method_without_ctx) is False


def test_class_method_with_ctx():
    """Test class method that takes RunContext as first parameter (after cls)."""

    class TestClass:
        @classmethod
        def class_method_with_ctx(cls, ctx: RunContext[Any], x: int) -> str: ...  # pragma: no cover

    assert _takes_ctx(TestClass.class_method_with_ctx) is True


def test_class_method_without_ctx():
    """Test class method that doesn't take RunContext."""

    class TestClass:
        @classmethod
        def class_method_without_ctx(cls, x: int, y: str) -> str: ...  # pragma: no cover

    assert _takes_ctx(TestClass.class_method_without_ctx) is False


def test_function_no_annotations():
    """Test function with no type annotations."""

    def func_no_annotations(ctx, x):  # pyright: ignore[reportMissingParameterType, reportUnknownParameterType]
        ...  # pragma: no cover

    # Without annotations, _takes_ctx should return False
    assert _takes_ctx(func_no_annotations) is False  # pyright: ignore[reportUnknownArgumentType]


def test_function_wrong_annotation_type():
    """Test function with wrong annotation type for first parameter."""

    def func_wrong_annotation(ctx: str, x: int) -> str: ...  # pragma: no cover

    assert _takes_ctx(func_wrong_annotation) is False


def test_lambda_with_ctx():
    """Test lambda function that takes RunContext as first parameter."""
    lambda_with_ctx = lambda ctx, x: f'{ctx.deps} {x}'  # pyright: ignore[reportUnknownLambdaType, reportUnknownMemberType, reportUnknownVariableType]  # noqa: E731

    # Lambda without annotations should return False
    assert _takes_ctx(lambda_with_ctx) is False  # pyright: ignore[reportUnknownArgumentType]


def test_builtin_function():
    """Test builtin function."""
    assert _takes_ctx(len) is False
    assert _takes_ctx(str) is False
    assert _takes_ctx(int) is False


class _NestedFile(BaseModel):
    image: ImageUrl


class _ValidatorWrappedFile(BaseModel):
    image: Annotated[ImageUrl, AfterValidator(lambda value: value)]


class _UserFile(BaseModel):
    url: str
    force_download: bool = False


def _direct_file(image: ImageUrl) -> str: ...


def _multiple_files(image: ImageUrl, document: DocumentUrl, audio: AudioUrl, video: VideoUrl) -> str: ...


def _nested_file(payload: _NestedFile) -> str: ...


def _collection_files(images: list[ImageUrl], by_name: dict[str, ImageUrl]) -> str: ...


def _validator_wrapped_file(image: Annotated[ImageUrl, AfterValidator(lambda value: value)]) -> str: ...


def _plain_validator(value: object) -> ImageUrl:
    if isinstance(value, ImageUrl):
        return value
    assert isinstance(value, dict)
    return ImageUrl(**value)


def _plain_validator_wrapped_file(image: Annotated[ImageUrl, PlainValidator(_plain_validator)]) -> str: ...


def _nested_validator_wrapped_file(payload: _ValidatorWrappedFile) -> str: ...


def _keyword_files(**files: ImageUrl) -> str: ...


def _user_file(payload: _UserFile) -> str: ...


def _file_argument(force_download: Any) -> dict[str, Any]:
    return {
        'url': 'https://example.com/file.png',
        'force_download': force_download,
        'vendor_metadata': {'detail': 'high'},
        'media_type': 'image/png',
        'identifier': 'file-id',
    }


def _direct_args(force_download: Any) -> dict[str, Any]:
    return {'image': _file_argument(force_download)}


def _multiple_args(force_download: Any) -> dict[str, Any]:
    return {
        'image': _file_argument(force_download),
        'document': _file_argument(force_download),
        'audio': _file_argument(force_download),
        'video': _file_argument(force_download),
    }


def _nested_args(force_download: Any) -> dict[str, Any]:
    return {'payload': {'image': _file_argument(force_download)}}


def _collection_args(force_download: Any) -> dict[str, Any]:
    return {
        'images': [_file_argument(force_download)],
        'by_name': {'one': _file_argument(force_download)},
    }


def _validator_wrapped_args(force_download: Any) -> dict[str, Any]:
    return {'image': _file_argument(force_download)}


def _nested_validator_wrapped_args(force_download: Any) -> dict[str, Any]:
    return {'payload': {'image': _file_argument(force_download)}}


def _keyword_args(force_download: Any) -> dict[str, Any]:
    return {'first': _file_argument(force_download), 'second': _file_argument(force_download)}


@dataclass(frozen=True)
class _Case:
    id: str
    function: Callable[..., Any]
    args: Callable[[Any], dict[str, Any]]
    file_count: int


CASES = [
    _Case('direct', _direct_file, _direct_args, 1),
    _Case('multiple', _multiple_files, _multiple_args, 4),
    _Case('nested', _nested_file, _nested_args, 1),
    _Case('collections', _collection_files, _collection_args, 2),
    _Case('validator-wrapped', _validator_wrapped_file, _validator_wrapped_args, 1),
    _Case('nested-validator-wrapped', _nested_validator_wrapped_file, _nested_validator_wrapped_args, 1),
    _Case('kwargs', _keyword_files, _keyword_args, 2),
]


def _file_url_schemas(value: object) -> list[dict[str, object]]:
    if isinstance(value, dict):
        mapping = cast(dict[str, object], value)
        properties = mapping.get('properties')
        found: list[dict[str, object]] = []
        if isinstance(properties, dict) and 'url' in properties:
            found.append(cast(dict[str, object], properties))
        for item in mapping.values():
            found.extend(_file_url_schemas(item))
        return found
    if isinstance(value, list):
        found = []
        for item in cast(list[object], value):
            found.extend(_file_url_schemas(item))
        return found
    return []


def _file_urls(value: object) -> list[FileUrl]:
    if isinstance(value, FileUrl):
        return [value]
    if isinstance(value, BaseModel):
        return [file_url for name in type(value).model_fields for file_url in _file_urls(getattr(value, name))]
    if isinstance(value, dict):
        return [file_url for item in cast(dict[object, object], value).values() for file_url in _file_urls(item)]
    if isinstance(value, (list, tuple)):
        return [file_url for item in cast(list[object] | tuple[object, ...], value) for file_url in _file_urls(item)]
    return []


@pytest.mark.parametrize('case', [pytest.param(case, id=case.id) for case in CASES])
def test_file_url_force_download_not_in_tool_schema(case: _Case):
    """A `FileUrl` tool argument doesn't advertise `force_download` to the model."""
    json_schema = function_schema(case.function, GenerateToolJsonSchema).json_schema

    file_url_schemas = _file_url_schemas(json_schema)
    assert file_url_schemas
    assert all('force_download' not in properties for properties in file_url_schemas)


@pytest.mark.parametrize('case', [pytest.param(case, id=case.id) for case in CASES])
@pytest.mark.parametrize('force_download', [True, 'allow-local'])
def test_file_url_force_download_reset_in_validated_tool_arguments(case: _Case, force_download: Any):
    """A model-supplied `force_download` is reset, while the file's other fields survive validation."""
    schema = function_schema(case.function, GenerateToolJsonSchema)
    validated = schema.validator.validate_python(case.args(force_download))

    file_urls = _file_urls(validated)
    assert len(file_urls) == case.file_count
    assert all(file_url.force_download is False for file_url in file_urls)
    assert all(file_url.vendor_metadata == {'detail': 'high'} for file_url in file_urls)
    assert all(file_url.media_type == 'image/png' for file_url in file_urls)
    assert all(file_url.identifier == 'file-id' for file_url in file_urls)


def test_non_file_url_force_download_is_kept():
    """A user model with its own `url` and `force_download` fields keeps both."""
    schema = function_schema(_user_file, GenerateToolJsonSchema)
    assert any('force_download' in properties for properties in _file_url_schemas(schema.json_schema))

    validated = schema.validator.validate_python({'payload': {'url': 'https://example.com', 'force_download': True}})
    assert validated['payload'].force_download is True


def test_file_url_force_download_reset_with_plain_validator():
    """A `PlainValidator` that hides the `FileUrl` in its serialization schema still resets `force_download`."""
    schema = function_schema(_plain_validator_wrapped_file, GenerateToolJsonSchema)
    assert 'force_download' not in json.dumps(schema.json_schema)

    validated = schema.validator.validate_python({'image': _file_argument('allow-local')})
    assert validated['image'].force_download is False


class _UrlOnly(BaseModel):
    url: str


class _UrlKindOnly(BaseModel):
    url: str
    kind: Literal['image-url'] = 'image-url'


_CollidingImageUrl = create_model('ImageUrl', url=(str, ...))


def _url_only(payload: _UrlOnly) -> str: ...


def _url_kind_only(payload: _UrlKindOnly) -> str: ...


def _colliding_image_url(payload: _CollidingImageUrl) -> str: ...


@pytest.mark.parametrize(
    'function,payload,expected',
    [
        (_url_only, {'payload': {'url': 'https://example.com'}}, 'https://example.com'),
        (_url_kind_only, {'payload': {'url': 'https://example.com'}}, 'https://example.com'),
        (_colliding_image_url, {'payload': {'url': 'https://example.com'}}, 'https://example.com'),
    ],
    ids=['url-only', 'url-kind-only', 'name-collision'],
)
def test_user_url_model_without_force_download_is_not_stripped(function, payload, expected):
    """A user model that only looks like a FileUrl by name/url/kind must not crash or be mutated."""
    schema = function_schema(function, GenerateToolJsonSchema)
    properties = _file_url_schemas(schema.json_schema)
    assert properties
    assert all('force_download' not in value for value in properties)
    assert 'force_download' not in json.dumps(schema.json_schema)

    validated = schema.validator.validate_python(payload)
    assert validated['payload'].url == expected
    assert not hasattr(validated['payload'], 'force_download')
