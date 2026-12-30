from __future__ import annotations

from dataclasses import dataclass
from io import StringIO
from typing import TYPE_CHECKING

from rich.console import Console, RenderableType

from ..conftest import try_import

with try_import() as imports_successful:
    from pydantic_evals.evaluators import EvaluationReason, Evaluator, EvaluatorContext


def trim_trailing_whitespace(rendered: str) -> str:
    """Trim end-of-line whitespace to prevent snapshot diffs after pre-commit removes the whitespace."""
    return '\n'.join([line.rstrip() for line in rendered.split('\n')])


def render_table(table: RenderableType) -> str:
    """Render a rich renderable as a string."""
    string_io = StringIO()
    Console(width=300, file=string_io).print(table)
    return trim_trailing_whitespace(string_io.getvalue())


if TYPE_CHECKING or imports_successful():

    @dataclass
    class QuoteInReason(Evaluator):
        """Explains its score with the run's inputs and output, which `include_content=False` keeps out of telemetry."""

        def evaluate(self, ctx: EvaluatorContext) -> EvaluationReason:
            return EvaluationReason(value=False, reason=f'{ctx.inputs} gave {ctx.output}')

    @dataclass
    class RaiseQuoting(Evaluator):
        """Raises an exception whose message quotes the run's inputs."""

        def evaluate(self, ctx: EvaluatorContext) -> bool:
            raise ValueError(f'could not judge {ctx.inputs}')
