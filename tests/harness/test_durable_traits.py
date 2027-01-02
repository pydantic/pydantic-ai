"""`durable_traits()` declarations of harness capabilities.

These inspect what capabilities declare directly, with no model exchange, so they aren't VCR tests.
"""

from pydantic_ai import Agent
from pydantic_ai.capabilities import DurableTraits, Instrumentation, PrefixTools, WrapperCapability
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness import DynamicWorkflow, GuardrailResult, InputGuardrail, SystemReminders
from pydantic_ai_harness.system_reminders import GoalReanchor


def test_concurrent_work_is_declared_and_forwarded_by_wrappers() -> None:
    """`InputGuardrail(parallel=True)` and `DynamicWorkflow` declare concurrent work, and a wrapper forwards it."""
    guard = InputGuardrail(guard=lambda prompt: GuardrailResult.allow(), parallel=True)
    assert guard.durable_traits() == DurableTraits(runs_concurrent_work=True)
    assert InputGuardrail(guard=lambda prompt: GuardrailResult.allow()).durable_traits() == DurableTraits()
    assert PrefixTools(wrapped=guard, prefix='p').durable_traits().runs_concurrent_work
    assert DynamicWorkflow(agents=[Agent(TestModel(), name='sub')]).durable_traits().runs_concurrent_work


def test_system_reminders_declare_the_run_scoped_goal_replay_patch() -> None:
    """`SystemReminders` declares the patch before `for_run` asks it, so a durable engine performs the ask."""
    assert SystemReminders[None](dynamic_reminders=[GoalReanchor()]).durable_traits() == DurableTraits(
        replay_patches=('pydantic_ai_harness.system_reminders.run_scoped_goal',)
    )


def test_a_wrapper_is_not_safe_at_runtime_because_what_it_wraps_is() -> None:
    """`safe_at_runtime` covers the wrapper's own contributions, so it isn't forwarded."""
    assert Instrumentation().durable_traits().safe_at_runtime
    assert not WrapperCapability(wrapped=Instrumentation()).durable_traits().safe_at_runtime
