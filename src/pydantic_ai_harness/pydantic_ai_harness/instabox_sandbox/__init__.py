"""InstaBox sandbox capability: gives agents an isolated cloud sandbox to work in.

`InstaboxSandbox` is the supported entry point; build an agent with it and add tools that use the
workspace, such as `Coder`. `InstaboxSandboxBackend` is the InstaBox implementation of Pydantic AI's
workspace backend protocol, public for applications that want to create or attach to a sandbox
themselves and pass it to a run as `workspace=`.
"""

from pydantic_ai_harness.instabox_sandbox._backend import InstaboxSandboxBackend
from pydantic_ai_harness.instabox_sandbox._capability import InstaboxSandbox

__all__ = [
    'InstaboxSandbox',
    'InstaboxSandboxBackend',
]
