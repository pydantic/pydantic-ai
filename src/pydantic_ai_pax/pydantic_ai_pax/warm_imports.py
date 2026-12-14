"""Import the modules startup defers on a background thread once the prompt is ready.

Startup skips these so the prompt appears sooner. Without warming, the first prompt pays for
them instead: the OpenAI and Anthropic model modules load their SDKs, which takes about a second.
The import system locks each module, so a turn that needs a module the thread is still importing
waits for it instead of importing it twice.
"""

import importlib
import logging
from collections.abc import Sequence
from threading import Event, Thread

FIRST_USE_MODULES = (
    'pydantic_ai.models.openai',
    'pydantic_ai.models.anthropic',
    'pydantic_ai_pax.models.model_settings',
    'pydantic_ai_pax.auth',
    'pydantic_ai_pax.models.openrouter',
    'pydantic_ai_pax.models.compatible',
    'pydantic_ai_pax.models.github_copilot',
    'pydantic_ai_pax.ui.menus.model_menu',
    'pydantic_ai.mcp',
    'pydantic_ai_pax.mcp.client',
)
"""Every turn loads `model_settings` and the model's provider module, usually OpenAI or Anthropic; the rest serve
model resolution, `/login`, the model menus, and the first turn or sign-in with an MCP server (FastMCP and the MCP SDK)."""


class Warming(Thread):
    """Imports its modules in turn until `stop()`, so exiting waits only for the one being imported.

    Not a daemon: finalizing the interpreter mid-import of a native extension aborts the process.
    """

    def __init__(self, modules: tuple[str, ...]) -> None:
        super().__init__(name='pax-warm-imports')
        self.modules = modules
        self.stopped = Event()

    def stop(self) -> None:
        self.stopped.set()

    def run(self) -> None:
        for name in self.modules:
            if self.stopped.is_set():
                return
            try:
                importlib.import_module(name)
            except Exception:
                logging.getLogger(__name__).debug('Could not warm %s', name, exc_info=True)


def start(modules: Sequence[str] = FIRST_USE_MODULES) -> Warming:
    """Import `modules` on a background thread. A failure is logged; first use imports it again and raises."""
    thread = Warming(tuple(modules))
    thread.start()
    return thread
