"""Tell the model when files it read have changed in the workspace."""

import warnings
from typing import TYPE_CHECKING

from pydantic_ai._warnings import PydanticAIDeprecationWarning
from pydantic_ai_harness.report_stale_files import _capability
from pydantic_ai_harness.report_stale_files._capability import ReportStaleFiles, StaleFilesState

if TYPE_CHECKING:
    from pydantic_ai_harness.report_stale_files._capability import StaleFilesPart as StaleFilesPart

__all__ = [
    'ReportStaleFiles',
    'StaleFilesState',
]


def __getattr__(name: str) -> object:
    if name == 'StaleFilesPart':
        warnings.warn(
            '`StaleFilesPart` is no longer sent: `ReportStaleFiles` states the stale files as a `StaleFilesState`, '
            "which `StaleFilesState.current(messages, 'stale_files')` reads back. It stays registered so histories "
            'that hold one still load.',
            PydanticAIDeprecationWarning,
            stacklevel=2,
        )
        return _capability.StaleFilesPart
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
