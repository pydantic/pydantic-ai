"""`/workspace kubernetes`: the GitHub token is written into the sandbox pod, where anything run there can read it.

The sandbox is a pod claimed from a kubernetes-sigs/agent-sandbox warm pool on the cluster `kubectl`'s current
context names. No proxy there can sign requests, so `give_github_login` writes the token into the pod's home.
sandboxd, the pod's command server, has no file API the backend uses, so the token reaches the pod base64-encoded
inside a command sent to sandboxd, through `kubectl port-forward`, as `Workspace` writes files there; anyone who
can exec into the pod or read its volume can read it too. It goes when the claim is deleted, pod and volume with it.

The claim has no time limit, so the sandbox lives until `/workspace delete`.
"""

import shutil
import sys
from dataclasses import dataclass
from importlib.util import find_spec
from typing import TYPE_CHECKING

import anyio

from pydantic_ai.workspaces import WorkspaceRef
from pydantic_ai_pax.builtin_plugins.sandbox.providers.base import (
    SANDBOX_ENV,
    GitHubCredential,
    saved_key,
)
from pydantic_ai_pax.builtin_plugins.sandbox.seed import SandboxBackend
from pydantic_ai_pax.cli.install import install_hint
from pydantic_ai_pax.runtime.processes import working_directory_program

if TYPE_CHECKING:
    from pydantic_ai_harness.kubernetes_sandbox import KubernetesSandboxBackend

WARM_POOL_NAME = 'PAX_KUBERNETES_WARM_POOL'
_LEGACY_WARM_POOL_NAME = 'CLAI_KUBERNETES_WARM_POOL'
NAMESPACE_NAME = 'PAX_KUBERNETES_NAMESPACE'
_LEGACY_NAMESPACE_NAME = 'CLAI_KUBERNETES_NAMESPACE'


def _saved_key(name: str, legacy: str) -> str | None:
    return saved_key(name) or saved_key(legacy)


@dataclass(frozen=True)
class KubernetesProvider:
    """Pods from an [agent-sandbox](https://agent-sandbox.sigs.k8s.io) warm pool, named by `PAX_KUBERNETES_WARM_POOL`."""

    name: str = 'kubernetes'
    title: str = 'Kubernetes'
    working_dir: str = '/workspace/checkout'
    """Below sandboxd's default root, which the docs' templates also make the home, so the token is not in the checkout."""
    token_in_sandbox: bool = True
    desktop_at_create: bool = False

    def missing(self, *, desktop: bool = False) -> str | None:
        del desktop
        if find_spec('k8s_agent_sandbox') is None or find_spec('grpc') is None:
            return f'Kubernetes support is not installed. Install Pax with it: {install_hint("kubernetes")}.'
        if sys.platform == 'win32' and (kubectl := working_directory_program('kubectl')) is not None:
            return (
                f'The folder Pax runs in holds {kubectl}, which Windows would run instead of the kubectl on PATH. '
                'Move it out, or start Pax from another folder.'
            )
        if shutil.which('kubectl') is None:
            return 'Install kubectl: Pax reaches the sandbox pods through kubectl port-forward.'
        if _saved_key(WARM_POOL_NAME, _LEGACY_WARM_POOL_NAME) is None:
            return (
                f'Add the agent-sandbox warm pool to claim sandboxes from in /keys as {WARM_POOL_NAME}, '
                f"and its namespace as {NAMESPACE_NAME} if it is not 'default'. kubectl's current context names the cluster."
            )
        return None

    async def create(
        self, *, github: GitHubCredential | None, desktop: bool = False
    ) -> tuple[WorkspaceRef, SandboxBackend]:
        from pydantic_ai_harness.kubernetes_sandbox import KubernetesSandboxBackend

        backend = KubernetesSandboxBackend(
            warm_pool=_saved_key(WARM_POOL_NAME, _LEGACY_WARM_POOL_NAME),
            namespace=_saved_key(NAMESPACE_NAME, _LEGACY_NAMESPACE_NAME) or 'default',
            sandbox_timeout=None,
            working_dir=self.working_dir,
            env=SANDBOX_ENV,
            desktop=desktop,
        )
        try:
            # A claim that fails is rolled back by the backend, so only its `kubectl port-forward` is left to stop.
            await backend.get_sandbox()
        except BaseException:
            with anyio.CancelScope(shield=True):
                await backend.aclose()
            raise
        assert backend.ref is not None
        return backend.ref, backend

    def reopen(self, ref: WorkspaceRef, *, desktop: bool = False) -> SandboxBackend:
        from pydantic_ai_harness.kubernetes_sandbox import KubernetesSandboxBackend

        return KubernetesSandboxBackend(ref=ref, working_dir=self.working_dir, env=SANDBOX_ENV, desktop=desktop)

    async def close(self, backend: SandboxBackend) -> None:
        # Stops the `kubectl port-forward` the backend started.
        await _kubernetes(backend).aclose()

    async def delete(self, ref: WorkspaceRef) -> None:
        from pydantic_ai_harness.kubernetes_sandbox import KubernetesSandbox

        # The ref names the claim's namespace; the warm pool is only for new claims.
        namespace = ref.id.partition('/')[0]
        await KubernetesSandbox[None](warm_pool='', namespace=namespace).destroy(ref)


def _kubernetes(backend: SandboxBackend) -> 'KubernetesSandboxBackend':
    from pydantic_ai_harness.kubernetes_sandbox import KubernetesSandboxBackend

    assert isinstance(backend, KubernetesSandboxBackend)
    return backend
