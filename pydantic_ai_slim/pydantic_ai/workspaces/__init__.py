"""Workspace API, backend protocols, and implementations."""

from ._host import host_realpath
from .authority import AuthorityWorkspace
from .local import LocalWorkspaceBackend
from .protocol import (
    CommandResult,
    FileEntry,
    SupportsCommands,
    SupportsCopy,
    SupportsFilesystem,
    SupportsMove,
    SupportsPlatform,
    SupportsRealpath,
    SupportsRunInDirectory,
    WorkspaceBackend,
    WorkspaceCommand,
    WorkspaceError,
    WorkspaceOutputLimitError,
    WorkspacePlatform,
    WorkspaceReadOnlyError,
    WorkspaceRef,
    WorkspaceTimeoutError,
    WorkspaceUnavailableError,
)
from .readonly import ReadOnlyWorkspace
from .unavailable import UnavailableWorkspace
from .windows import WindowsWorkspaceBackend
from .workspace import LoadedText, RefusedText, Workspace, WorkspacePaths, WrapperWorkspace, lowest_authority_under

__all__ = (
    'AuthorityWorkspace',
    'CommandResult',
    'FileEntry',
    'LoadedText',
    'LocalWorkspaceBackend',
    'ReadOnlyWorkspace',
    'RefusedText',
    'WindowsWorkspaceBackend',
    'Workspace',
    'WorkspacePaths',
    'WorkspacePlatform',
    'WrapperWorkspace',
    'WorkspaceBackend',
    'WorkspaceCommand',
    'WorkspaceError',
    'WorkspaceOutputLimitError',
    'WorkspaceReadOnlyError',
    'WorkspaceRef',
    'WorkspaceTimeoutError',
    'WorkspaceUnavailableError',
    'SupportsCommands',
    'SupportsCopy',
    'SupportsFilesystem',
    'SupportsMove',
    'SupportsPlatform',
    'SupportsRealpath',
    'SupportsRunInDirectory',
    'UnavailableWorkspace',
    'host_realpath',
    'lowest_authority_under',
)
