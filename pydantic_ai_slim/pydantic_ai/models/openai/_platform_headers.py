"""Keeping the OpenAI SDK's platform headers off the event loop."""

from __future__ import annotations

from openai import AsyncOpenAI

from ..._utils import run_in_executor

_built = False
"""Whether this process has built the platform headers in a thread."""


async def load_platform_headers(client: AsyncOpenAI) -> None:
    """Have the SDK build `client`'s platform headers in a thread, before `default_headers` is read on the event loop.

    The first build in a process runs `uname -p` in a subprocess. `default_headers` itself is still read on the loop,
    as its `X-Stainless-Async` header depends on where it's read.

    Only that first build blocks: the SDK and `platform` cache what they read, so later calls don't pay for a thread
    hop and a suspension point. Concurrent first calls may each hop, which is harmless.
    """
    global _built
    if not _built:
        await run_in_executor(client.platform_headers)
        _built = True
