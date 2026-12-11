"""The types of the provider table in `_spec_providers`, which `scripts/generate_spec_providers.py` generates."""

from __future__ import annotations as _annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class SpecProviderArgument:
    """An argument a spec can give a provider."""

    name: str
    json_schema: dict[str, Any]
    """The argument's JSON schema in an agent spec, where a secret is an `EnvVar` reference."""
    required: bool
    secret: bool
    """Whether the argument takes a `SecretStr`, which a spec can only read from an environment variable."""


@dataclass(frozen=True)
class SpecProvider:
    """A built-in provider class an agent spec can name."""

    class_key: str
    """The class-style name a spec can use, like `OpenAICompatible`."""
    names: tuple[str, ...]
    """The provider names from model names that resolve to this class, like `openai-compatible`."""
    module: str
    attribute: str
    """The provider class is `attribute` in `module`, so loading it imports only this provider."""
    packages: tuple[str, ...]
    """The packages the provider needs, by the name `importlib.util.find_spec` takes."""
    arguments: tuple[SpecProviderArgument, ...]
