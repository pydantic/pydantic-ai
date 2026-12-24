"""`/workspace kubernetes`: the GitHub token is written into the sandbox pod, where anything run there can read it.

The sandbox is a pod claimed from a kubernetes-sigs/agent-sandbox warm pool on the cluster `kubectl`'s current
context names. No proxy there can sign requests, so `give_github_login` writes the token into the pod's home.
sandboxd, the pod's command server, has no file API the backend uses, so the token reaches the pod base64-encoded
inside a command sent to sandboxd, through `kubectl port-forward`, as `Workspace` writes files there; anyone who
can exec into the pod or read its volume can read it too. It goes when the claim is deleted, pod and volume with it.

The claim has no time limit, so the sandbox lives until `/workspace delete`.
"""

import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING

from anyio import to_thread

from pydantic_ai.workspaces import WorkspaceRef
from pydantic_ai_pax.builtin_plugins.sandbox.providers.base import (
    SANDBOX_ENV,
    GitHubCredential,
    not_installed,
    saved_key,
    undo,
)
from pydantic_ai_pax.builtin_plugins.sandbox.seed import SandboxBackend
from pydantic_ai_pax.runtime.processes import absolute_program, shadowing_program, working_directory_program

if TYPE_CHECKING:
    from pydantic_ai_harness.kubernetes_sandbox import KubernetesSandboxBackend

WARM_POOL_NAME = 'PAX_KUBERNETES_WARM_POOL'
_LEGACY_WARM_POOL_NAME = 'CLAI_KUBERNETES_WARM_POOL'
NAMESPACE_NAME = 'PAX_KUBERNETES_NAMESPACE'
_LEGACY_NAMESPACE_NAME = 'CLAI_KUBERNETES_NAMESPACE'


def _saved_key(name: str, legacy: str) -> str | None:
    return saved_key(name) or saved_key(legacy)


def _claim_keys() -> tuple[str | None, str]:
    """The warm pool and namespace to claim from, read from `/keys`."""
    return _saved_key(WARM_POOL_NAME, _LEGACY_WARM_POOL_NAME), (
        _saved_key(NAMESPACE_NAME, _LEGACY_NAMESPACE_NAME) or 'default'
    )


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
        if (
            missing := not_installed(title=self.title, extra='kubernetes', modules=['k8s_agent_sandbox', 'grpc'])
        ) is not None:
            return missing
        if sys.platform == 'win32' and (kubectl := working_directory_program('kubectl')) is not None:
            return (
                f'The folder Pax runs in holds {kubectl}, which Windows would run instead of the kubectl on PATH. '
                'Move it out, or start Pax from another folder.'
            )
        # Not `shutil.which`, which honours relative `PATH` entries such as `.`.
        if absolute_program('kubectl') is None:
            return 'Install kubectl: Pax reaches the sandbox pods through kubectl port-forward.'
        # k8s_agent_sandbox 1.0.11 starts `kubectl` by bare name with no way to pass a path or `env`
        # (`asyncio.create_subprocess_exec('kubectl', 'port-forward', ...)` in its `async_connector.py`,
        # inheriting `os.environ`), so a relative `PATH` entry, or one inside the folder Pax runs in, ahead of the
        # installed one would run that `kubectl` instead. Pax can't give that one process a clean `PATH`, so refuse.
        if (shadow := shadowing_program('kubectl')) is not None:
            return (
                f'A PATH entry inside the folder Pax runs in, or a relative one, would run {shadow} instead of an '
                'installed kubectl. Remove that entry from PATH, or start Pax from another folder.'
            )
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

        warm_pool, namespace = await to_thread.run_sync(_claim_keys)
        backend = KubernetesSandboxBackend(
            warm_pool=warm_pool,
            namespace=namespace,
            sandbox_timeout=None,
            working_dir=self.working_dir,
            env=SANDBOX_ENV,
            desktop=desktop,
        )
        try:
            # A claim that fails is rolled back by the backend, so only its `kubectl port-forward` is left to stop.
            await backend.get_sandbox()
        except BaseException:
            await undo(backend.aclose)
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
