"""The plugin declarations Pax ships, kept apart from the shell so `pax plugins` reads them without importing it."""

from pydantic_ai_pax.config import PluginSettings

DEFAULT_PLUGINS: tuple[PluginSettings, ...] = (
    PluginSettings(id='freehand', factory='pydantic_ai_pax.builtin_plugins.freehand', enabled=False),
    PluginSettings(id='compaction', factory='pydantic_ai_pax.builtin_plugins.compaction', settings={}),
    PluginSettings(
        id='coder',
        factory='pydantic_ai_pax.builtin_plugins.coder',
        settings={
            'unrestricted_filesystem': True,
            'repo_context': False,
            'sub_agents': False,
            'agent_folders': ['agents'],
        },
    ),
    PluginSettings(id='ask_user', factory='pydantic_ai_pax.builtin_plugins.ask_user_menu'),
    PluginSettings(id='cdp_browser', factory='pydantic_ai_pax.builtin_plugins.cdp_browser', enabled=False),
    PluginSettings(id='repo_context', factory='pydantic_ai_pax.builtin_plugins.repo_context'),
    PluginSettings(id='current_time', factory='pydantic_ai_pax.builtin_plugins.current_time'),
    PluginSettings(id='label_cross_model_history', factory='pydantic_ai_pax.builtin_plugins.label_cross_model_history'),
    PluginSettings(id='refinement', factory='pydantic_ai_pax.builtin_plugins.refinement'),
    PluginSettings(id='advisor', factory='pydantic_ai_pax.builtin_plugins.advisor', enabled=False),
    PluginSettings(id='memory', factory='pydantic_ai_pax.builtin_plugins.memory', enabled=False),
    PluginSettings(id='system_one', factory='pydantic_ai_pax.builtin_plugins.system_one'),
    PluginSettings(id='detect_loops', factory='pydantic_ai_pax.builtin_plugins.detect_loops'),
    PluginSettings(id='plugin_loading', factory='pydantic_ai_pax.builtin_plugins.plugin_loading'),
    PluginSettings(id='planning', factory='pydantic_ai_pax.builtin_plugins.planning', enabled=False),
    PluginSettings(id='persistence', factory='pydantic_ai_pax.runtime.sessions'),
    PluginSettings(id='timers', factory='pydantic_ai_pax.builtin_plugins.timers'),
    PluginSettings(id='diffs', factory='pydantic_ai_pax.builtin_plugins.diffs'),
    PluginSettings(id='observability', factory='pydantic_ai_pax.builtin_plugins.logfire'),
    PluginSettings(id='notifications', factory='pydantic_ai_pax.builtin_plugins.notifications'),
    PluginSettings(id='terminal_status', factory='pydantic_ai_pax.builtin_plugins.terminal_status'),
    PluginSettings(id='hooks', factory='pydantic_ai_pax.builtin_plugins.hooks'),
    PluginSettings(id='mcp', factory='pydantic_ai_pax.mcp'),
    PluginSettings(id='github', factory='pydantic_ai_pax.builtin_plugins.github', enabled=False),
    PluginSettings(id='pylon', factory='pydantic_ai_pax.builtin_plugins.pylon', enabled=False),
    PluginSettings(id='google_workspace', factory='pydantic_ai_pax.builtin_plugins.google_workspace', enabled=False),
    PluginSettings(id='day_ai', factory='pydantic_ai_pax.builtin_plugins.day_ai', enabled=False),
    PluginSettings(id='ordinal', factory='pydantic_ai_pax.builtin_plugins.ordinal', enabled=False),
    PluginSettings(id='notion', factory='pydantic_ai_pax.builtin_plugins.notion', enabled=False),
    PluginSettings(id='slack', factory='pydantic_ai_pax.builtin_plugins.slack', enabled=False),
    PluginSettings(id='logfire_mcp', factory='pydantic_ai_pax.builtin_plugins.logfire_mcp', enabled=False),
    PluginSettings(id='posthog', factory='pydantic_ai_pax.builtin_plugins.posthog', enabled=False),
    PluginSettings(id='grain', factory='pydantic_ai_pax.builtin_plugins.grain', enabled=False),
    PluginSettings(id='linear', factory='pydantic_ai_pax.builtin_plugins.linear', enabled=False),
    PluginSettings(id='pydantic_ai_docs', factory='pydantic_ai_pax.builtin_plugins.pydantic_ai_docs', enabled=False),
    PluginSettings(id='web_search', factory='pydantic_ai_pax.builtin_plugins.web_search', enabled=False),
    PluginSettings(id='browser', factory='pydantic_ai_pax.builtin_plugins.browser', enabled=False),
    PluginSettings(id='macroscope', factory='pydantic_ai_pax.builtin_plugins.macroscope', enabled=False),
    PluginSettings(id='herdr', factory='pydantic_ai_pax.builtin_plugins.herdr'),
    PluginSettings(id='aoe', factory='pydantic_ai_pax.builtin_plugins.aoe', enabled=False),
    PluginSettings(id='web', factory='pydantic_ai_pax.builtin_plugins.web', enabled=False),
    PluginSettings(id='worktrees', factory='pydantic_ai_pax.builtin_plugins.workspaces', enabled=False),
    PluginSettings(id='workspace', factory='pydantic_ai_pax.builtin_plugins.sandbox'),
    PluginSettings(id='spend_limits', factory='pydantic_ai_pax.builtin_plugins.spend_limits', enabled=False),
)
"""Built-in declarations. `remove` restores their defaults.

Most are integrated with the shell; other harness capabilities are added on purpose with `/plugins add` or a plugin
module unless Pax ships them as curated built-ins.

`coder` leaves out its own `RepoContext` and `DetectLoops` because `repo_context` and `detect_loops` bind them.
`compaction` runs alongside `coder` and is listed first: the first compaction handler to answer a request wins, and `coder`'s
`ClearToolResults` answers whenever it has old tool results to clear, so in a tool loop the `compaction` chain (native compaction, then the summarizer) would almost
never run after it; see `plugins.compatibility`.
`detect_loops` binds harness `DetectLoops(action='nudge')` with only thinking checked within a response.
"""

MINIMAL_PLUGINS: frozenset[str] = frozenset({'coder', 'ask_user', 'persistence'})
"""What `pax --minimal` loads: the coding tools, questions to the user, and saved sessions. Nothing else, saved or not."""

STOCK_PLUGINS: tuple[PluginSettings, ...] = tuple(
    plugin.model_copy(update={'settings': {**plugin.settings, 'sub_agents': True}}) if plugin.id == 'coder' else plugin
    for plugin in DEFAULT_PLUGINS
)
"""CLI-owned agents bind plugins at construction, so Coder can delegate safely.

`DEFAULT_PLUGINS` keeps its run-level delegation opt-out for caller-supplied agents.
"""
