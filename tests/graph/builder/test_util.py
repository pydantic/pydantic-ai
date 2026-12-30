"""Tests for pydantic_graph.util module."""

from pydantic_graph.util import (
    Some,
    TypeExpression,
    get_callable_name,
    unpack_type_expression,
)


def test_type_expression_unpacking():
    """Test TypeExpression wrapper and unpacking."""
    # Test with a direct type
    result = unpack_type_expression(int)
    assert result is int

    # Test with TypeExpression wrapper
    wrapped = TypeExpression[str | int]
    result = unpack_type_expression(wrapped)
    assert result == str | int


def test_some_wrapper():
    """Test Some wrapper for Maybe pattern."""
    value = Some(42)
    assert value.value == 42

    none_value = Some(None)
    assert none_value.value is None


def test_get_callable_name():
    """Test extracting names from callables."""

    def my_function():
        pass

    assert get_callable_name(my_function) == 'my_function'

    class MyClass:
        pass

    assert get_callable_name(MyClass) == 'MyClass'

    # Test with object without __name__ attribute
    obj = object()
    name = get_callable_name(obj)
    assert isinstance(name, str)
    assert 'object' in name


def test_get_callable_name_does_not_stringify_named_callable():
    """The `str()` fallback is not evaluated when `__name__` is present.

    A unit test because this is a local name lookup, which no recorded provider exchange exercises.
    """

    class NamedCallable:
        __name__ = 'named_callable'

        def __str__(self) -> str:
            raise RuntimeError('boom')  # pragma: no cover

        __repr__ = __str__

    assert get_callable_name(NamedCallable()) == 'named_callable'


def test_get_callable_name_falls_back_to_str():
    """Without `__name__`, the name is `str()` of the object.

    A unit test because this is a local name lookup, which no recorded provider exchange exercises.
    """

    class Unnamed:
        def __str__(self) -> str:
            return 'unnamed callable'

    assert get_callable_name(Unnamed()) == 'unnamed callable'
