"""Tool kind of `IPythonCodeMode`'s `run_code` tool, so other capabilities can recognize it without importing `jupyter_client`.

A leaf module: `PlanMode` denies `IPythonCodeMode` cells by kind without pulling in the optional `ipython` extra.
"""

from __future__ import annotations

from pydantic_ai import ToolKind

IPYTHON_RUN_CODE_KIND = ToolKind('ipython_code_mode', 'run_code')
"""The kind of `IPythonCodeMode`'s `run_code` tool, whatever it is named."""
