"""The built-in `plugin_loading` plugin: `load_plugin`, so the model can use a drop-in plugin it just wrote."""

from collections.abc import Sequence
from typing import cast

from pydantic_ai.capabilities import AgentCapability
from pydantic_ai_pax.plugins import DepsT, NoSettings, Plugin
from pydantic_ai_pax.plugins.loader import SessionPlugins
from pydantic_ai_pax.runtime.plugin_loading import LoadAuthoredPlugin


class PluginLoadingPlugin(Plugin[NoSettings, DepsT]):
    """Let the model load a plugin it wrote into the drop-in folder and call its tools in the same run."""

    def get_capabilities(self) -> Sequence[AgentCapability[DepsT]]:
        plugins: object = self.host.plugins
        # Only the shell's own session plugins can load a drop-in; another host offers nothing to load into.
        if not isinstance(plugins, SessionPlugins):
            return ()
        return (LoadAuthoredPlugin[DepsT](cast('SessionPlugins[DepsT]', plugins)),)
