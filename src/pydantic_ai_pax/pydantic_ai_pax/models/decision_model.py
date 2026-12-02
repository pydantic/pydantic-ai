"""The `run.decision_model` setting: the System One decision model used by `system_one`, `compaction`, and `cdp_browser`."""

from anyio import to_thread

from pydantic_ai.exceptions import UserError
from pydantic_ai.models import Model, infer_model
from pydantic_ai_pax.plugins import DepsT, PluginHost

DECISION_MODEL = 'run.decision_model'
"""The setting naming the decision model."""


async def decision_model(host: PluginHost[DepsT]) -> Model | None:
    """The `run.decision_model` setting's model, built with its saved settings; `None` while unset.

    Built now, so a model with no endpoint raises `UserError` at load rather than on a later request.
    """
    try:
        name = host.setting(DECISION_MODEL)
    except KeyError:  # A host without Pax's settings, such as `open_stock_agent`'s.
        return None
    if not isinstance(name, str):
        return None
    model = await host.resolve_model(name)
    if isinstance(model, Model):
        return model
    try:
        return await to_thread.run_sync(infer_model, model)
    except UserError as exc:
        raise UserError(f'{exc} Or set base_url in /model settings {name}.') from None
