"""A join reducer whose parameters are only counted can be hinted with `TYPE_CHECKING`-only names on Python 3.14+.

This module has no `from __future__ import annotations`, which would turn every hint into a string that
`inspect.signature` never evaluates.

No cassettes: the parameters are counted in process, so a recorded provider exchange would add nothing.
"""

import sys
from typing import TYPE_CHECKING

import pytest

from pydantic_graph import GraphBuilder, StepContext

if TYPE_CHECKING:
    # Undefined at runtime on purpose.
    LazyInt = int

pytestmark = pytest.mark.skipif(
    sys.version_info < (3, 14), reason='an unquoted `TYPE_CHECKING`-only hint needs PEP 649'
)


async def test_graph_join_reducer():
    g = GraphBuilder(output_type=int)

    @g.step
    async def source(ctx: StepContext[None, None, None]) -> list[int]:
        return [1, 2]

    @g.step
    async def process(ctx: StepContext[None, None, int]) -> int:
        return ctx.inputs

    def add(current: LazyInt, inputs: LazyInt) -> int:
        return current + inputs

    total = g.join(add, initial=0)
    g.add(
        g.edge_from(g.start_node).to(source),
        g.edge_from(source).map().to(process),
        g.edge_from(process).to(total),
        g.edge_from(total).to(g.end_node),
    )

    assert await g.build().run() == 3
