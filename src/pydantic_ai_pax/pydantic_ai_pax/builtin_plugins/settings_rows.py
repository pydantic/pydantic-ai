"""Settings menu pieces the built-in SaaS and MCP plugins share: on/off rows, the sign-in picker, checklist marks."""

from collections.abc import Callable

from anyio import to_thread

from pydantic_ai_pax.plugins.menus import Dialogs, FieldRow, FieldSource, Option
from pydantic_ai_pax.plugins.sign_in import SignInMethod, is_signed_in, sign_in_now


def toggle_row(key: str, *, label: str, description: str, labels: tuple[str, str] | None) -> FieldRow:
    """A `true`/`false` row defaulting to `true`; `labels` names the two values, or `None` shows them as typed."""
    return FieldRow(
        key=key,
        label=label,
        description=description,
        default='true',
        choices=('true', 'false'),
        choice_labels=dict(zip(('true', 'false'), labels)) if labels else {},
        allow_custom=False,
    )


def read_only_row(
    description: str, *, label: str = 'Tools', labels: tuple[str, str] | None = ('read-only', 'read and write')
) -> FieldRow:
    """The `read_only` row."""
    return toggle_row('read_only', label=label, description=description, labels=labels)


def server_instructions_row(
    description: str, *, labels: tuple[str, str] | None = ('forwarded', 'left out')
) -> FieldRow:
    """The `include_instructions` row."""
    return toggle_row('include_instructions', label='Server instructions', description=description, labels=labels)


def checkbox(checked: bool, label: str) -> str:
    """A checklist option's label, `[x]` marking a checked one."""
    return f'[{"x" if checked else " "}] {label}'


async def choose_value(
    dialogs: Dialogs, source: FieldSource, row: FieldRow, *, current: str | None = None, description: str = ''
) -> str | None:
    """One of `row`'s choices, or `None` when the user backed out; `current` defaults to the source's value."""
    return await dialogs.choose(
        title=f'Choose {row.label}',
        options=[Option(value=choice, label=row.display(choice)) for choice in row.choices],
        current=await to_thread.run_sync(source.current, row) if current is None else current,
        description=description,
    )


async def sign_in_if_needed(method: SignInMethod, dialogs: Dialogs) -> list[str]:
    """Sign in behind the waiting screen unless a sign-in is stored; what happened, if anything."""
    return [] if await is_signed_in(method) else [await sign_in_now(method, dialogs=dialogs)]


async def choose_sign_in(
    dialogs: Dialogs,
    source: FieldSource,
    row: FieldRow,
    sign_in: Callable[[str], SignInMethod | None],
    *,
    description: str = '',
) -> list[str]:
    """Pick and save `row`'s value, then sign in now when `sign_in(picked)`, called off the loop, names a method."""
    picked = await choose_value(dialogs, source, row, description=description)
    if picked is None:
        return []
    saved = await to_thread.run_sync(source.apply, row, picked)
    method = await to_thread.run_sync(sign_in, picked)
    return [saved] if method is None else [saved, *await sign_in_if_needed(method, dialogs)]
