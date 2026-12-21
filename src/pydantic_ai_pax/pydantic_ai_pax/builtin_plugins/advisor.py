"""Let the model consult a second, stronger model; the built-in `advisor` plugin, off until enabled.

Harness `Advisor` gives the model an `advisor` tool. Pax builds the advisor model each run through the
session's own resolver, the one `/model` uses, so saved `/keys` entries, `/login` sign-ins, accounts,
plugin model prefixes, and `chain:` names work for it, and its saved `/model settings` apply to every
consultation. A name Pax leaves to core stays a name, so an `anthropic:` or `openrouter:` advisor beside
a conversation model on the same service still gets that service's own advisor tool; harness has no way
yet to give that name's local consultation saved settings (#18177).

It binds its capability eagerly rather than deferred: it is one small tool the user turned on to be
used, and a deferred one would cost the model a `load_capability` call before every first consultation.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field, field_validator

from pydantic_ai.capabilities import AbstractCapability, AgentCapability
from pydantic_ai.exceptions import UserError
from pydantic_ai.models import Model
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.settings import ModelSettings, merge_model_settings
from pydantic_ai.tools import RunContext
from pydantic_ai_harness.advisor import Advisor
from pydantic_ai_pax.models.profiles import parse_model
from pydantic_ai_pax.plugins import DepsT, Plugin, SessionStart
from pydantic_ai_pax.plugins.menus import FieldRow, ModelFieldSource, SettingsMenu
from pydantic_ai_pax.ui.menus.field_menu import shown

CONFIGURE = '/plugins configure advisor'
NO_MODEL = f'Advisor: no model is set, so the model has no advisor to consult. Choose one with {CONFIGURE}.'


class AdvisorSettings(BaseModel):
    """The JSON an `advisor` declaration may carry."""

    model_config = ConfigDict(extra='forbid', frozen=True, strict=True)
    model: str | None = Field(
        default=None,
        description=(
            'The model to consult, named as in /model: PROVIDER[@ACCOUNT]:MODEL or chain:NAME. '
            'Until one is set, the advisor adds nothing.'
        ),
    )

    @field_validator('model')
    @classmethod
    def _valid_model(cls, value: str | None) -> str | None:
        if value is None:
            return None
        ref = parse_model(value)
        if not ref.provider or not ref.name or value != value.strip() or not value.isprintable():
            raise ValueError('Use a nonempty PROVIDER[@ACCOUNT]:MODEL or chain:NAME.')
        return value


class AdvisorPlugin(Plugin[AdvisorSettings, DepsT]):
    """Harness `Advisor` on a model Pax resolves, and a settings menu to choose it."""

    def get_capabilities(self) -> Sequence[AgentCapability[DepsT]]:
        if self.settings.model is None:
            return ()
        return (_RunAdvisor[DepsT](self),)

    async def advisor(self) -> Advisor[DepsT]:
        """Harness `Advisor` on the model resolved now, so a key or sign-in changed in `/keys` or `/login` reaches the next prompt."""
        name = self.settings.model
        assert name is not None, '`get_capabilities` binds nothing without a model'
        try:
            model = await self.host.resolve_model(name)
        except UserError as exc:
            raise UserError(f'Advisor model {name}: {exc} Choose another with {CONFIGURE}.') from exc
        if isinstance(model, Model) and (saved := self.host.model_settings(name)):
            model = _SavedSettingsModel(model, saved=saved)
        return Advisor[DepsT](model)

    def settings_menu(self) -> SettingsMenu:
        return SettingsMenu(source=_Settings(self.host, AdvisorSettings, title='Advisor settings', rows=(_MODEL_ROW,)))

    async def on_session_start(self, event: SessionStart) -> None:
        if self.settings.model is None:
            self.host.warn(NO_MODEL)


@dataclass
class _RunAdvisor(AbstractCapability[DepsT]):
    """`AdvisorPlugin.advisor` for each run.

    Code mode can't see what this builds before the run and trusts it, so it must bind no `FileSystem`,
    `Permissions` or tool guard.
    """

    plugin: AdvisorPlugin[DepsT]

    async def for_run(self, ctx: RunContext[DepsT]) -> AbstractCapability[DepsT]:
        return await (await self.plugin.advisor()).for_run(ctx)


@dataclass(init=False)
class _SavedSettingsModel(WrapperModel):
    """`wrapped` with the advisor model's saved `/model settings` over its own, beneath the consultation's `max_tokens`."""

    saved: ModelSettings

    def __init__(self, wrapped: Model, *, saved: ModelSettings) -> None:
        super().__init__(wrapped)
        filtered: ModelSettings = {**saved}
        filtered.pop('display_name', None)
        self.saved = filtered

    @property
    def settings(self) -> ModelSettings | None:
        return merge_model_settings(self.wrapped.settings, self.saved)


_MODEL_ROW = FieldRow(
    key='model',
    label='Advisor model',
    description=AdvisorSettings.model_fields['model'].description or '',
    default=shown(None),
)


class _Settings(ModelFieldSource[AdvisorSettings]):
    """The advisor's one row, saying what each change does."""

    def apply(self, row: FieldRow, raw: str) -> str:
        super().apply(row, raw)
        return f'The advisor is {raw} from the next prompt.'

    def reset(self, row: FieldRow) -> str:
        super().reset(row)
        return 'The advisor has no model, so it adds nothing.'
