import inspect
from typing import Self, get_args, get_origin
from pydantic import BaseModel

def resolve_self_in_annotation(annotation, owner_cls: type):
    if annotation is Self:
        return owner_cls

    origin = get_origin(annotation)
    args = get_args(annotation)
    if not origin or not args:
        return annotation

    new_args = tuple(resolve_self_in_annotation(arg, owner_cls) for arg in args)
    if new_args == args:
        return annotation

    # Union / X | Y 等联合类型重建
    if origin is inspect._empty:
        return annotation
    try:
        return origin[new_args] if len(new_args) > 1 else origin[new_args[0]]
    except TypeError:
        return annotation

class Item(BaseModel):
    @classmethod
    def make(cls) -> Self: ...

owner = Item.make.__self__ if isinstance(Item.make.__self__, type) else type(Item.make.__self__)
assert owner is Item
