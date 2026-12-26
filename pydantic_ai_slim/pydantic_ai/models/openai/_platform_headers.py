"""Keeping the OpenAI SDK's platform headers off the event loop."""

from __future__ import annotations

from openai import AsyncOpenAI

from ..._utils import run_in_executor


async def load_platform_headers(client: AsyncOpenAI) -> None:
    """Have the SDK build `client`'s platform headers in a thread, before `default_headers` is read on the event loop.

    The first build in a process runs `uname -p` in a subprocess, and the SDK caches the result. `default_headers`
    itself is still read on the loop, as its `X-Stainless-Async` header depends on where it's read.
    """
    await run_in_executor(client.platform_headers)
