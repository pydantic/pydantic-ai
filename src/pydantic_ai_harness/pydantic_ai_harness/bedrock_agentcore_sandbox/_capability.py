"""Capability that supplies an Amazon Bedrock AgentCore Code Interpreter session to an agent run."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.capabilities.abstract import DeferLoading
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import Authority
from pydantic_ai.tools import AgentDepsT, RunContext
from pydantic_ai.workspaces import WorkspaceBackend, WorkspaceRef
from pydantic_ai_harness._workspace import authority_workspace
from pydantic_ai_harness._workspace_provider import (
    check_env,
    check_integer,
    check_working_dir,
    reject_defer_loading,
    workspace_authority,
)
from pydantic_ai_harness.bedrock_agentcore_sandbox._backend import (
    DEFAULT_CODE_INTERPRETER,
    DEFAULT_SESSION_TIMEOUT,
    MAX_SESSION_TIMEOUT,
    PROVIDER,
    BedrockAgentCoreSandboxBackend,
    stop_session,
)

if TYPE_CHECKING:
    import boto3


@dataclass(kw_only=True)
class BedrockAgentCoreSandbox(AbstractCapability[AgentDepsT]):
    """Supply an isolated [Amazon Bedrock AgentCore Code Interpreter](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/code-interpreter-tool.html) session as the run's workspace.

    A run with no reference starts a fresh session on first use; pass a `WorkspaceRef` to attach to
    one that is still running. Ending a run does not stop the session: it runs until `destroy` stops
    it or its `session_timeout` runs out, and it cannot be resumed after that. AWS credentials and
    the region come from `session`, or boto3's usual configuration.

    This capability supplies execution only. Compose it with tools or capabilities that use the
    workspace, such as `Coder`, `Shell`, or `FileSystem`. Shell commands run under `sh -c`.
    """

    session: boto3.Session | None = field(default=None, repr=False)
    """A `boto3.Session` to start, attach and destroy with, for its credentials and region; boto3's default
    chain when `None`. A spec cannot set it.

    To use different credentials for each user, supply the workspace from a capability of your own, which
    can build the session from the run's `deps` and pass it to `BedrockAgentCoreSandboxBackend`.
    """

    region_name: str | None = None
    """AWS region of the code interpreter; `session`'s, or boto3's configured region, when `None`.

    A ref does not record its region, so a run that attaches to a session must use the region it was started in.
    """

    code_interpreter: str = DEFAULT_CODE_INTERPRETER
    """The AWS-managed `aws.codeinterpreter.v1`, or the id of a code interpreter you created.

    The AWS-managed one runs in sandbox network mode, which reaches Amazon S3 but not the internet;
    create your own in public or VPC network mode for more.
    An unknown one raises `WorkspaceUnavailableError` on first use.
    """

    session_timeout: int = DEFAULT_SESSION_TIMEOUT
    """Total lifetime of a newly started session in seconds, up to 28800 (8 hours).

    It is not an idle timeout: the session ends when it runs out, whatever it is doing, and its files go with it.
    """

    working_dir: str | None = None
    """Absolute directory commands start in and relative paths resolve against; `None` uses the session's own.

    Created in a session this capability starts; an attached session must already have it.
    """

    env: Mapping[str, str] | None = field(default=None, repr=False)
    """Environment variables every command gets, also in an attached session; nothing is read from the host.

    The agent's commands can read them.
    """

    authority: Authority | Mapping[str, Authority] = 'operator'
    """The [authority][pydantic_ai.messages.Authority] of the session's files: `'none'` for files nobody on the
    application's side wrote, such as a cloned third-party repository, and `'user'` for the user's own files.
    Anything below `'operator'` wraps the workspace in an [`AuthorityWorkspace`][pydantic_ai.workspaces.AuthorityWorkspace].

    It can also map paths to levels, such as `{'vendor': 'none'}`: `'.'` is the working directory (`'operator'`
    when left out), and the most specific path wins, so a file beats its directory. Paths are session paths: relative
    ones resolve against the working directory, and `~` isn't expanded. See
    [`Workspace.authority_of`][pydantic_ai.workspaces.Workspace.authority_of]."""

    path_authority: Mapping[str, Authority] | None = None
    """Deprecated: put these paths in the `authority` mapping instead."""

    def __post_init__(self) -> None:
        reject_defer_loading('BedrockAgentCoreSandbox', self.defer_loading)
        check_integer('session_timeout', self.session_timeout)
        if self.session_timeout > MAX_SESSION_TIMEOUT:
            raise UserError(f'session_timeout must be at most {MAX_SESSION_TIMEOUT}, got {self.session_timeout!r}.')
        check_working_dir(self.working_dir)
        self.authority = workspace_authority('BedrockAgentCoreSandbox', self.authority, self.path_authority)  # pyright: ignore[reportIncompatibleVariableOverride]
        self.path_authority = None
        try:
            check_env(self.env)
        except (TypeError, ValueError) as error:
            raise UserError(f'`env`: {error}.') from None

    @classmethod
    def from_spec(
        cls,
        *,
        id: str | None = None,
        description: str | None = None,
        defer_loading: DeferLoading = False,
        region_name: str | None = None,
        code_interpreter: str = DEFAULT_CODE_INTERPRETER,
        session_timeout: int = DEFAULT_SESSION_TIMEOUT,
        working_dir: str | None = None,
        env: Mapping[str, str] | None = None,
        authority: Authority | Mapping[str, Authority] = 'operator',
        path_authority: Mapping[str, Authority] | None = None,
    ) -> BedrockAgentCoreSandbox[Any]:
        """Build from an agent spec, naming the fields a spec can express.

        Core reads this signature to generate the spec's JSON schema. Inherited, core falls back to the
        variadic base `from_spec`, because `session`'s `boto3.Session` hint is a `TYPE_CHECKING` import, and
        publishes only the bare `'BedrockAgentCoreSandbox'`.
        """
        return cls(
            id=id,
            description=description,
            defer_loading=defer_loading,
            region_name=region_name,
            code_interpreter=code_interpreter,
            session_timeout=session_timeout,
            working_dir=working_dir,
            env=env,
            authority=authority,
            path_authority=path_authority,
        )

    def backend(self, ref: WorkspaceRef) -> BedrockAgentCoreSandboxBackend:
        """Attach lazily to a running session."""
        return BedrockAgentCoreSandboxBackend(
            ref=ref, session=self.session, region_name=self.region_name, working_dir=self.working_dir, env=self.env
        )

    async def destroy(self, ref: WorkspaceRef) -> None:
        """Stop a session by its ref. One that has already ended returns quietly."""
        await stop_session(ref, session=self.session, region_name=self.region_name)

    def get_workspace(self, ctx: RunContext[AgentDepsT], *, ref: WorkspaceRef | None) -> WorkspaceBackend | None:
        """The backend for this run, in an `AuthorityWorkspace` when `authority` asks for one."""
        del ctx
        return authority_workspace(self._run_backend(ref), self.authority)

    def _run_backend(self, ref: WorkspaceRef | None) -> BedrockAgentCoreSandboxBackend | None:
        """Build the backend for this run. No I/O here: it starts or attaches on first use."""
        if ref is not None and ref.provider != PROVIDER:
            return None
        return BedrockAgentCoreSandboxBackend(
            ref=ref,
            session=self.session,
            region_name=self.region_name,
            code_interpreter=self.code_interpreter,
            session_timeout=self.session_timeout,
            working_dir=self.working_dir,
            env=self.env,
        )
