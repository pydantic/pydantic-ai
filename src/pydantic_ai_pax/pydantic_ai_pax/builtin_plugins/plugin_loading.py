"""The built-in `plugin_loading` plugin: `load_plugin`, so the model can use a drop-in plugin it just wrote."""

from collections.abc import Sequence
from typing import cast

from pydantic_ai.capabilities import AgentCapability
from pydantic_ai_pax.config import PERMISSIONS_SETTING
from pydantic_ai_pax.plugins import DepsT, NoSettings, Plugin
from pydantic_ai_pax.plugins.loader import SessionPlugins
from pydantic_ai_pax.runtime.plugin_loading import LoadAuthoredPlugin


class PluginLoadingPlugin(Plugin[NoSettings, DepsT]):
    """Let the model load a plugin it wrote into the drop-in folder and call its tools in the same run."""

    def get_capabilities(self) -> Sequence[AgentCapability[DepsT]]:
        plugins = self.host.plugins
        if not isinstance(plugins, SessionPlugins):
            return ()
        session = cast('SessionPlugins[DepsT]', plugins)
        return (LoadAuthoredPlugin[DepsT](session, full_access=self.full_access),)

    def full_access(self) -> bool:
        """Whether `/permissions` is `full`, which loads without asking."""
        return self.host.setting(PERMISSIONS_SETTING) == 'full'
