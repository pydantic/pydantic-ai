"""Shrink `Coder`'s bundled-skills budget, so tests prove its limits with small files."""

from __future__ import annotations

import dataclasses
import sys

import pytest

from pydantic_ai_harness.coder import Coder


def shrink_bundled_skills_budget(monkeypatch: pytest.MonkeyPatch, **limits: int) -> None:
    module = sys.modules[Coder.__module__]
    monkeypatch.setattr(
        module, '_BUNDLED_SKILLS_BUDGET', dataclasses.replace(vars(module)['_BUNDLED_SKILLS_BUDGET'], **limits)
    )
