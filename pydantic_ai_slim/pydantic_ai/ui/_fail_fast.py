"""Request validation that stops at the first invalid item of each client-supplied list.

Without this, an invalid request body costs one error per invalid item, all of them built in memory.
Only the adapters' validation of a request goes through here: the public request types validate Python
values as their annotations say.
"""

from collections.abc import Mapping
from types import NoneType, UnionType
from typing import Annotated, TypeVar, Union, get_args, get_origin

from pydantic import BaseModel, Field, create_model

from .._utils import is_list, is_str_dict

_ModelT = TypeVar('_ModelT', bound=BaseModel)


def _stop_at_first_error(annotation: object) -> object:
    origin = get_origin(annotation)
    if origin is list:
        return Annotated[annotation, Field(fail_fast=True)]
    if origin is Union or origin is UnionType:
        return Union[tuple(_stop_at_first_error(arg) for arg in get_args(annotation))]  # noqa: UP007
    return annotation


def fail_fast_model(model: type[_ModelT], annotations: Mapping[str, object] | None = None) -> type[_ModelT]:
    """A subclass of `model` with the same name and fields, whose lists stop at their first invalid item.

    Pydantic only reads `fail_fast` from the field that declares a list. `annotations` replaces the type of
    a field, for a list whose items are validated by such a subclass too.
    """
    # Derived from the installed fields: which ones hold a list, and which are required, can depend on the
    # version of the package that declares the model.
    fields: dict[str, tuple[object, object]] = {}
    for name, field in model.model_fields.items():
        annotation = (annotations or {}).get(name, field.annotation)
        if (fail_fast := _stop_at_first_error(annotation)) != field.annotation:
            fields[name] = (fail_fast, field)
    # `create_model` takes field definitions as keyword arguments, which only a computed `**` can't type.
    return create_model(model.__name__, __base__=model, **fields)  # pyright: ignore[reportCallIssue, reportArgumentType, reportUnknownVariableType]


def restore_class(instance: BaseModel, public: type[BaseModel]) -> None:
    """Make an instance of a `fail_fast_model()` subclass an instance of the class it derives from.

    The subclass adds no fields, so swapping the class is exact. Left in place, the instance would compare
    unequal to the same value built with the public class.
    """
    object.__setattr__(instance, '__class__', public)


def is_json_value(value: object) -> bool:
    """Whether `value` is made only of the exact types that parsing JSON produces.

    A client can't send anything else, so anything else was built in Python, and is validated as the
    public types say.
    """
    pending = [value]
    seen: set[int] = set()
    while pending:
        item = pending.pop()
        if type(item) in (str, int, float, bool, NoneType) or id(item) in seen:
            continue
        seen.add(id(item))
        if is_list(item) and type(item) is list:
            pending.extend(item)
        elif is_str_dict(item) and type(item) is dict and all(type(key) is str for key in item):
            pending.extend(item.values())
        else:
            return False
    return True
