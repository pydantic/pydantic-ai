"""Azure Container Apps sandbox capability: gives agents an isolated Azure-hosted computer to work in.

`AzureContainerAppsSandbox` is the supported entry point; build an agent with it and add tools that use the
workspace, such as `Coder`. `AzureContainerAppsSandboxBackend` is the Azure Container Apps Sandboxes implementation of
Pydantic AI's workspace backend protocol, public for applications that want to create or attach to a sandbox
themselves and pass it to a run as `workspace=`. Needs Python 3.13 or later, as the Azure SDK does.
"""

from pydantic_ai_harness.azure_container_apps_sandbox._backend import AzureContainerAppsSandboxBackend
from pydantic_ai_harness.azure_container_apps_sandbox._capability import AzureContainerAppsSandbox

__all__ = [
    'AzureContainerAppsSandbox',
    'AzureContainerAppsSandboxBackend',
]
