"""The `run.decision_model` setting: the decision model the `system_one` and `compaction` plugins use."""

from contextlib import AsyncExitStack

from anyio import to_thread

from pydantic_ai.exceptions import UserError
from pydantic_ai.models import Model, infer_model
from pydantic_ai_pax.plugins import DepsT, PluginHost

DECISION_MODEL = 'run.decision_model'
"""The setting naming the decision model."""


async def decision_model(host: PluginHost[DepsT], models: AsyncExitStack) -> Model | None:
    """The `run.decision_model` setting's model, built with its saved settings; `None` while unset.

    Built now, so a model with no endpoint raises `UserError` at load rather than on a later request. It is entered
    on `models`, so closing that closes its HTTP client.
    """
    try:
        name = host.setting(DECISION_MODEL)
    except KeyError:  # A host without Pax's settings, such as `open_stock_agent`'s.
        return None
    if not isinstance(name, str):
        return None
    model = await host.resolve_model(name)
    if not isinstance(model, Model):
        try:
            model = await to_thread.run_sync(infer_model, model)
        except UserError as exc:
            raise UserError(f'{exc} Or set base_url in /model settings {name}.') from None
    return await models.enter_async_context(model)
