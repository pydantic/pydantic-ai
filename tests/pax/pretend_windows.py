"""Pretend this POSIX test machine is Windows, for the workspace backend Pax picks."""

from __future__ import annotations

import sys

import pytest

from pydantic_ai.workspaces import LocalWorkspaceBackend, WindowsWorkspaceBackend, WorkspacePlatform


def pretend_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    """Report `win32`, so `WindowsWorkspaceBackend` starts (keeping this machine's paths) and `LocalWorkspaceBackend` refuses to, as on Windows."""

    def posix(self: WindowsWorkspaceBackend) -> WorkspacePlatform:
        return 'posix'

    def refuse(self: LocalWorkspaceBackend, *args: object, **kwargs: object) -> None:
        raise NotImplementedError('`LocalWorkspaceBackend` only supports POSIX platforms')

    monkeypatch.setattr(sys, 'platform', 'win32')
    monkeypatch.setattr(WindowsWorkspaceBackend, 'workspace_platform', property(posix))
    monkeypatch.setattr(LocalWorkspaceBackend, '__init__', refuse)
