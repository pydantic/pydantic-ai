"""The built-in `diffs` plugin: `/diffs` reviews the checkout's Git diffs with checkpoints and line-anchored notes."""

from collections.abc import Sequence

from pydantic_ai_pax.commands import Command
from pydantic_ai_pax.plugins import ConversationChanged, ConversationDeleted, DepsT, NoSettings, Plugin, PluginHost
from pydantic_ai_pax.runtime.diff_review import (
    DiffScope,
    delete_checkpoint,
    format_notes_for_prompt,
    write_checkpoint_ref,
)
from pydantic_ai_pax.runtime.session import latest_workspace_ref, local_workspace_provider
from pydantic_ai_pax.ui.menus.diff_browser import open_diff_browser
from pydantic_ai_pax.ui.prompt.image_input import MARKER
from pydantic_ai_pax.ui.rendering.tool_output import terminal_text

_SCOPES: dict[str, DiffScope] = {'all': 'all', 'uncommitted': 'uncommitted', 'since-review': 'since_review'}
_USAGE = 'Usage: /diffs [all|uncommitted|since-review]'


class DiffsPlugin(Plugin[NoSettings, DepsT]):
    """`/diffs`: browse the checkout's diffs, mark them reviewed, and add line notes to the prompt draft."""

    def __init__(self, host: PluginHost[DepsT], settings: NoSettings) -> None:
        super().__init__(host, settings)
        self._checkpoints: dict[str, str] = {}
        """Checkpoint tree OIDs of conversations not saved yet, written to their ref once saved."""

    def get_commands(self) -> Sequence[Command]:
        return (
            Command(
                name='diffs',
                description='Review git diffs with checkpoints and line-anchored notes: /diffs [all|uncommitted|since-review]',
                handler=self._diffs,
                complete=lambda args: tuple(_SCOPES) if len(args) <= 1 else (),
                during_turn=True,
                args_during_turn=True,
            ),
        )

    async def _diffs(self, args: list[str]) -> str:
        if len(args) > 1 or (args and args[0] not in _SCOPES):
            raise ValueError(_USAGE)
        conversation = self.host.conversation
        ref = latest_workspace_ref(conversation.messages)
        if ref is not None and ref.provider != local_workspace_provider():
            raise ValueError("/diffs reviews this machine's checkout, but this conversation works in a sandbox.")
        conversation_id = conversation.conversation_id
        notes = await open_diff_browser(
            self.host.workspace,
            conversation_id=conversation_id,
            persistent=lambda: conversation.conversation_id == conversation_id and conversation.title is not None,
            memory_checkpoints=self._checkpoints,
            scope=_SCOPES[args[0]] if args else None,
        )
        if not notes:
            return ''
        # Repository text must not read as an image attachment marker, which would reject the prompt.
        draft = MARKER.sub(lambda match: f'({match.group(0)[1:-1]})', format_notes_for_prompt(notes))
        if not self.host.append_to_draft(draft):
            return terminal_text(draft)
        return f'Added {len(notes)} review note{"s" if len(notes) != 1 else ""} to the prompt draft.'

    async def on_conversation_changed(self, event: ConversationChanged) -> None:
        for stale in [cid for cid in self._checkpoints if cid != event.conversation_id]:
            del self._checkpoints[stale]
        if event.title is not None and (oid := self._checkpoints.pop(event.conversation_id, None)) is not None:
            await write_checkpoint_ref(self.host.workspace, conversation_id=event.conversation_id, tree_oid=oid)

    async def on_conversation_deleted(self, event: ConversationDeleted) -> None:
        self._checkpoints.pop(event.conversation_id, None)
        workspace = event.workspace or self.host.workspace
        await delete_checkpoint(workspace, event.conversation_id)
        if workspace != self.host.workspace:
            await delete_checkpoint(self.host.workspace, event.conversation_id)
