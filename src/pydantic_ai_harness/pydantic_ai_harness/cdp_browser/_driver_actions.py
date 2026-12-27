"""The page state `browser_drive` reads and the actions it can take, turned into `Choices` and back.

Everything here is pure: `PageDriver` in `_driver.py` does the I/O.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, Field, TypeAdapter

from pydantic_ai_harness._typeguards import is_str_keyed_dict

TIEBREAK_MIN_PROB = 0.10
TIEBREAK_MAX_CANDIDATES = 6
SETTLE_QUIET_MS = 300.0
MAX_CHOICES = 200
"""The most choices offered at one step, well under the 255 options decision models such as TypeSafe's Jev take."""

_PROBABILITIES = TypeAdapter(dict[str, float])

ReportStatus = Literal['done', 'stuck', 'max_steps', 'error']


class Option(BaseModel):
    value: str
    label: str


class Element(BaseModel):
    id: int
    role: str
    label: str
    offscreen: str | None = None
    checked: str | None = None
    selected: str | None = None
    expanded: str | None = None
    editable: bool = False
    value: str | None = None
    secret: bool = False
    called: str | None = None
    placeholder: str | None = None
    near: str | None = None
    options: list[Option] = Field(default_factory=list[Option])


class Snapshot(BaseModel):
    loading: bool = False
    url: str = ''
    title: str = ''
    text: str = ''
    elements: list[Element] = Field(default_factory=list[Element])
    omitted: int = 0
    ready_state: str = Field(default='complete', alias='readyState')
    quiet_for: float = Field(default=1000.0, alias='quietFor')
    busy: bool = False
    can_scroll_down: bool = Field(default=False, alias='canScrollDown')
    can_scroll_up: bool = Field(default=False, alias='canScrollUp')
    typing: bool = False

    @property
    def settled(self) -> bool:
        """Whether the page has finished loading and gone quiet, so a snapshot of it is worth deciding on."""
        return (
            not self.loading and self.ready_state != 'loading' and not self.busy and self.quiet_for >= SETTLE_QUIET_MS
        )

    @property
    def still_loading(self) -> bool:
        return self.loading or self.ready_state == 'loading'


class LocateResult(BaseModel):
    x: float | None = None
    y: float | None = None
    error: str | None = None
    detail: str | None = None
    consent: bool = False


class ConsentResult(BaseModel):
    x: float | None = None
    y: float | None = None
    label: str | None = None


class OpResult(BaseModel):
    """The answer of a `prepare` or `select` op: empty on success."""

    error: str | None = None
    detail: str | None = None


class PageText(BaseModel):
    url: str = ''
    title: str = ''
    text: str = ''


class TextEntry(BaseModel):
    text: str = Field(description='The exact text to type into the field.')
    press_enter: bool = Field(
        default=False,
        description='Whether to press Enter immediately after typing (e.g. a search box with no separate submit button).',
    )


@dataclass(frozen=True)
class ClickAction:
    element: Element


@dataclass(frozen=True)
class TypeAction:
    element: Element


@dataclass(frozen=True)
class SelectAction:
    element: Element
    option: Option


@dataclass(frozen=True)
class SubmitAction:
    pass


@dataclass(frozen=True)
class ScrollAction:
    direction: Literal[1, -1]


@dataclass(frozen=True)
class DoneAction:
    pass


@dataclass(frozen=True)
class StuckAction:
    pass


Step = ClickAction | TypeAction | SelectAction | SubmitAction | ScrollAction
"""An action that acts on the page, as opposed to one that ends the drive."""

Action = Step | DoneAction | StuckAction


def describe_element(el: Element) -> str:
    parts: list[str] = [f'{el.role} "{el.label}"']
    if el.near:
        parts.append(f'near "{el.near}"')
    if el.called and el.called != el.label:
        parts.append(f'name={el.called}')
    if el.placeholder:
        parts.append(f'placeholder="{el.placeholder}"')
    if el.value:
        parts.append(f'value="{el.value}"')
    if el.checked is not None:
        parts.append(f'checked={el.checked}')
    if el.selected is not None:
        parts.append(f'selected={el.selected}')
    if el.expanded is not None:
        parts.append(f'expanded={el.expanded}')
    if el.offscreen:
        parts.append(f'({el.offscreen})')
    return ' '.join(parts)


def _name(el: Element) -> str:
    """The name choices and the page state give an element, built from the snapshot's numbering, never page text."""
    return f'element {el.id}'


def element_name(action: Action) -> str | None:
    """The name a choice gives the element it acts on, as in `Click element 3`, or `None` for one that acts on none."""
    match action:
        case ClickAction(element=el) | TypeAction(element=el) | SelectAction(element=el):
            return _name(el)
        case _:
            return None


def _element_choices(el: Element, limit: int) -> tuple[dict[str, str], dict[str, Action], str]:
    """The choices for one element, at most `limit` of them, with each key's action, and what the page says about it."""
    name = _name(el)
    if not el.options:
        action: Action = TypeAction(element=el) if el.editable else ClickAction(element=el)
        key = f'type_{el.id}' if el.editable else f'click_{el.id}'
        description = f'Type into {name}' if el.editable else f'Click {name}'
        return {key: description}, {key: action}, describe_element(el)
    descriptions: dict[str, str] = {}
    actions: dict[str, Action] = {}
    offered = el.options[:limit]
    for idx, opt in enumerate(offered):
        key = f'select_{el.id}_{idx}'
        descriptions[key] = f'Select option {idx} in {name}'
        actions[key] = SelectAction(element=el, option=opt)
    listed = ', '.join(f'{idx}="{opt.label}"' for idx, opt in enumerate(offered))
    return descriptions, actions, f'{describe_element(el)} options: {listed}'


def build_choices(snapshot: Snapshot) -> tuple[dict[str, str], dict[str, str], dict[str, Action]]:
    """The `Choices` descriptions offered to the decision model, the elements they name, and each key's action.

    The descriptions go in the output schema, which a model reads with the application's authority, so they hold no
    page text: a choice names its element, as in `Click element 3`. What the page says about that element (its label,
    nearby text, placeholder, value, and options) goes in the second mapping, keyed by that name, for the framed page
    state.

    At most `MAX_CHOICES` in all, under the 255 options decision models take: the stop, scroll and Enter choices are
    always offered, and controls and `<select>` options fill the rest in snapshot order.
    """
    descriptions: dict[str, str] = {}
    elements: dict[str, str] = {}
    actions: dict[str, Action] = {}
    room = MAX_CHOICES - 2 - snapshot.typing - snapshot.can_scroll_down - snapshot.can_scroll_up

    for el in snapshot.elements:
        if len(actions) >= room:
            break
        el_descriptions, el_actions, details = _element_choices(el, room - len(actions))
        descriptions.update(el_descriptions)
        actions.update(el_actions)
        elements[_name(el)] = details

    if snapshot.typing:
        descriptions['press_enter'] = 'Press Enter to submit the active input field'
        actions['press_enter'] = SubmitAction()
    if snapshot.can_scroll_down:
        descriptions['scroll_down'] = 'Scroll down the page to see more content'
        actions['scroll_down'] = ScrollAction(direction=1)
    if snapshot.can_scroll_up:
        descriptions['scroll_up'] = 'Scroll up the page'
        actions['scroll_up'] = ScrollAction(direction=-1)

    descriptions['done'] = 'Stop: the goal is accomplished on this page'
    actions['done'] = DoneAction()
    descriptions['stuck'] = 'Stop: the goal cannot be accomplished from this page'
    actions['stuck'] = StuckAction()
    return descriptions, elements, actions


def step_signature(step: Step) -> str:
    """Identify a step, so the same step repeated on an unchanged page can be caught."""
    match step:
        case ClickAction(element=el):
            return f'click:{el.id}:{el.label}'
        case TypeAction(element=el):
            return f'type:{el.id}:{el.label}'
        case SelectAction(element=el, option=opt):
            return f'select:{el.id}:{opt.value}'
        case SubmitAction():
            return 'submit'
        case _:
            return f'scroll:{step.direction}'


def page_fingerprint(snapshot: Snapshot) -> str:
    """What has to stay the same for a repeated step to count as making no progress."""
    el_sig = [
        (el.id, el.role, el.label, el.value, el.checked, el.selected, el.expanded) for el in snapshot.elements[:30]
    ]
    return f'{snapshot.url}|{snapshot.title}|{snapshot.text}|{el_sig}'


def extract_probabilities(provider_details: Mapping[str, object] | None) -> dict[str, float] | None:
    """The decision model's probability per choice, when its provider reports them."""
    probs = provider_details.get('probabilities') if provider_details else None
    raw = probs.get('response') if is_str_keyed_dict(probs) else None
    return _PROBABILITIES.validate_python(raw) if is_str_keyed_dict(raw) else None


def tiebreak_candidates(picked: str, probs: dict[str, float] | None, *, below: float, margin: float) -> list[str]:
    """The choices worth a second opinion when the decision model is unsure, or `[]` when it is not.

    It is unsure when its top choice's probability is under `below`, or leads the runner-up by less than `margin`.
    """
    ranked = sorted((probs or {}).items(), key=lambda kv: kv[1], reverse=True)
    if len(ranked) < 2:
        return []
    top1_prob = ranked[0][1]
    top2_prob = ranked[1][1]
    if top1_prob >= below and (top1_prob - top2_prob) >= margin:
        return []
    candidates = [key for key, prob in ranked if prob >= TIEBREAK_MIN_PROB][:TIEBREAK_MAX_CANDIDATES]
    if picked not in candidates:
        candidates.insert(0, picked)
    return candidates if len(candidates) >= 2 else []


def format_report(
    *,
    status: ReportStatus,
    goal: str,
    steps: list[str],
    page: PageText,
    detail: str | None,
    max_page_chars: int,
) -> str:
    lines = [
        f'status: {status}',
        f'goal: {goal}',
        f'url: {page.url}',
        f'title: {page.title}',
        f'steps ({len(steps)}):',
    ]
    lines.extend(f'  - {step}' for step in steps)
    if detail:
        lines.append(f'detail: {detail}')
    text = page.text.strip()
    if len(text) > max_page_chars:
        text = text[:max_page_chars] + '\n... (truncated)'
    if text:
        lines.extend(['', 'page_text:', text])
    return '\n'.join(lines)
