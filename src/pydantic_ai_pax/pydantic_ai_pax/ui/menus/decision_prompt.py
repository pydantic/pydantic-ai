"""The inline question Pax asks on startup when `TYPESAFE_API_KEY` is set and `run.decision_model` is unset."""

from functools import partial

from rich.console import Console

from pydantic_ai_harness.ask_user import Question, QuestionOption
from pydantic_ai_pax.ui.menus.menu_worker import run_worker
from pydantic_ai_pax.ui.menus.question_menu import QuestionMenu
from pydantic_ai_pax.ui.prompt.question_input import question_input

TYPESAFE_DECISION_MODEL = 'typesafe:jev-latest'
ENABLE = f'Yes, use {TYPESAFE_DECISION_MODEL}'
SKIP = 'No, skip for now'


async def ask_typesafe_decision_model(*, console: Console) -> bool | None:
    """Whether to configure `typesafe:jev-latest` as `run.decision_model`; `None` when dismissed."""
    details = (
        'TYPESAFE_API_KEY is set in your environment, and run.decision_model is unset.\n'
        f'Enabling {TYPESAFE_DECISION_MODEL} speeds up smart_search, relevance compaction, '
        'cdp_browser (`drive`), and the system_one tool.'
    )
    menu = QuestionMenu(
        question=Question(
            header='Decision model',
            question=f'Configure {TYPESAFE_DECISION_MODEL} as your decision model?',
            options=(QuestionOption(label=ENABLE), QuestionOption(label=SKIP)),
        ),
        position=1,
        total=1,
        allow_custom=False,
        details=details,
        cursor=1,
    )
    with question_input() as key_source:
        answer = await run_worker(partial(menu.run, console=console, key_source=key_source), inline=True)
    return None if answer is None else answer == (ENABLE,)
