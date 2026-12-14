"""A `CustomEvent` and a `DataCapabilityPart` for tests of classes whose module a workflow sandbox hasn't imported.

Their postponed `Any` annotations resolve only against this module's namespace. Import this module only outside the
sandbox, so the sandbox's re-import of the test module doesn't import it too.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from pydantic_ai.messages import CustomEvent, DataCapabilityPart


@dataclass(kw_only=True)
class SandboxUnimportedEvent(CustomEvent, name='sandbox_unimported'):
    payload: Any = None


@dataclass(kw_only=True)
class SandboxUnimportedPart(DataCapabilityPart, namespace='sandbox_unimported_test', tag='sandbox_unimported'):
    meta: Any = None
