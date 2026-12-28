"""Functions whose parameters are only counted can be hinted with `TYPE_CHECKING`-only imports on Python 3.14+.

This module has no `from __future__ import annotations`, which would turn every hint into a string that
`inspect.signature` never evaluates.

No cassettes: the parameters are counted in process, so a recorded provider exchange would add nothing.
"""

import sys
from typing import TYPE_CHECKING

import pytest

from pydantic_ai import Agent, Choice, Choices
from pydantic_ai.exceptions import UserError
from pydantic_ai.models.test import TestModel

if TYPE_CHECKING:
    from decimal import Decimal

pytestmark = pytest.mark.skipif(
    sys.version_info < (3, 14), reason='an unquoted `TYPE_CHECKING`-only hint needs PEP 649'
)


def test_callable_choice_value_requiring_arguments():
    def one(value: int) -> Decimal:
        raise NotImplementedError

    with pytest.raises(UserError, match='requires some'):
        Choice(value=one)


def test_callable_choice_value():
    def one() -> Decimal:
        return 1  # pyright: ignore[reportReturnType]

    agent = Agent(TestModel(), output_type=Choices({'one': Choice(value=one)}))

    assert agent.run_sync('Hello').output == 1


def test_choice_value_whose_hint_raises_type_error_is_accepted():
    """Only a `NameError` is worked around: `Choice` keeps accepting a value whose hint raises a `TypeError`."""

    class Later:
        pass

    def pick(value: str | 'Later') -> object:  # pyright: ignore[reportGeneralTypeIssues]
        raise NotImplementedError

    Choice(value=pick)
