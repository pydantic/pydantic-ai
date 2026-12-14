"""The context window `/model settings` saves for a model, in place of the one its profile detects."""

from dataclasses import dataclass

from pydantic_ai.models import Model
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.profiles import ModelProfile, merge_profile
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.models.profiles import ALL, base_model, with_profile


def saved_context_window(store: SettingsStore, model: str) -> int | None:
    """The window saved for `model`, or else for its pooled `PROVIDER@*:NAME` or plain `PROVIDER:NAME`."""
    plain = base_model(model)
    for candidate in dict.fromkeys((model, with_profile(plain, ALL), plain)):
        window = store.model_settings(candidate).get('context_window')
        if isinstance(window, int) and not isinstance(window, bool) and window > 0:
            return window
    return None


@dataclass(init=False)
class ContextWindowModel(WrapperModel):
    """`wrapped` with `profile={'context_window': window}` over its own profile, so the status row and compaction read it."""

    window: int

    def __init__(self, wrapped: Model, *, window: int) -> None:
        super().__init__(wrapped)
        self.window = window

    @property
    def profile(self) -> ModelProfile:
        return merge_profile(self.wrapped.profile, ModelProfile(context_window=self.window))

    @property
    def context_window(self) -> int:
        return self.window
