"""Inline per-prompt `$MODEL`, `$MODEL+EFFORT`, and `+EFFORT` overrides."""

import re
from collections.abc import Awaitable, Callable, Collection, Iterable, Sequence
from contextlib import suppress
from dataclasses import dataclass, field

from anyio import move_on_after, to_thread
from pydantic import JsonValue

from pydantic_ai.exceptions import UserError
from pydantic_ai.models import Model, infer_model
from pydantic_ai_pax.models.profiles import parse_model
from pydantic_ai_pax.runtime.session import ModelNameResolver, resolve_model_name

_TOKEN = re.compile(r'\S+')
_URL_NAME = re.compile(r'[a-z][a-z0-9+.-]*://', re.IGNORECASE)
_Span = tuple[int, int]
_Token = tuple[int, int, str]
_ModelMatch = tuple[str, str | None, str | None, dict[str, Model], _Span]


def _effort_control(model: str) -> tuple[str, tuple[str, ...]] | None:
    # Loaded here, not at import time: model_settings is a first-use module and must stay out of startup.
    from pydantic_ai_pax.models.model_options import effort_control

    return effort_control(model=model)


@dataclass(kw_only=True)
class PromptOverrides:
    """One-turn model and reasoning-effort overrides extracted from a prompt."""

    text: str
    model: str | None = None
    effort_key: str | None = None
    effort: str | None = None
    resolved_models: dict[str, Model] = field(default_factory=dict[str, Model])

    @property
    def active(self) -> bool:
        """Whether the prompt specifies a model or effort override."""
        return self.model is not None or self.effort is not None

    @property
    def extra_settings(self) -> dict[str, JsonValue] | None:
        """Per-turn effort override to merge above saved model settings, if any."""
        if self.effort_key is None or self.effort is None:
            return None
        return {self.effort_key: self.effort}

    def notice(self, *, session_model: str) -> str:
        """Short muted notice naming the model and effort this turn runs on."""
        target = self.model or session_model
        if self.effort is not None:
            return f'Using {target} (effort: {self.effort}) for this turn.'
        return f'Using {target} for this turn.'

    async def close(self) -> None:
        """Close any pre-resolved models that were not handed off to a run."""
        if not self.resolved_models:
            return
        models = list(self.resolved_models.values())
        self.resolved_models.clear()
        with move_on_after(5, shield=True):
            await _close_models(models)


async def parse_prompt_overrides(
    text: str,
    *,
    session_model: str,
    expand_model: Callable[[str], Sequence[str] | Awaitable[Sequence[str]]],
    resolve_model: ModelNameResolver,
    settings_model: Callable[[str], str],
    known_models: Collection[str] | Callable[[], Collection[str]] = (),
) -> PromptOverrides:
    """Extract at most one resolved `$MODEL[+EFFORT]` and one valid `+EFFORT` word from `text`."""
    if '$' not in text and '+' not in text:
        return PromptOverrides(text=text)
    known = known_models() if callable(known_models) else known_models
    tokens: list[_Token] = [(match.start(), match.end(), match.group()) for match in _TOKEN.finditer(text)]
    model: str | None = None
    effort_key: str | None = None
    effort: str | None = None
    resolved_models: dict[str, Model] = {}
    removed: list[_Span] = []
    if (
        found := await _find_model_override(
            tokens,
            expand_model=expand_model,
            resolve_model=resolve_model,
            settings_model=settings_model,
            known_models=known,
        )
    ) is not None:
        model, effort_key, effort, resolved_models, span = found
        removed.append(span)
    if (
        effort is None
        and (bare := _find_effort_override(tokens, settings_as=settings_model(model or session_model))) is not None
    ):
        effort_key, effort, span = bare
        removed.append(span)
    if not removed:
        return PromptOverrides(text=text)
    return PromptOverrides(
        text=_strip_spans(text, removed),
        model=model,
        effort_key=effort_key,
        effort=effort,
        resolved_models=resolved_models,
    )


async def _find_model_override(
    tokens: Sequence[_Token],
    *,
    expand_model: Callable[[str], Sequence[str] | Awaitable[Sequence[str]]],
    resolve_model: ModelNameResolver,
    settings_model: Callable[[str], str],
    known_models: Collection[str],
) -> _ModelMatch | None:
    for start, end, word in tokens:
        if not word.startswith('$'):
            continue
        matched = await _match_model_word(
            word,
            expand_model=expand_model,
            resolve_model=resolve_model,
            settings_model=settings_model,
            known_models=known_models,
        )
        if matched is not None:
            return (*matched, (start, end))
    return None


def _find_effort_override(tokens: Sequence[_Token], *, settings_as: str) -> tuple[str, str, _Span] | None:
    control = _effort_control(settings_as)
    if control is None:
        return None
    key, choices = control
    for start, end, word in tokens:
        if word.startswith('+') and word[1:] in choices:
            return key, word[1:], (start, end)
    return None


async def _match_model_word(
    word: str,
    *,
    expand_model: Callable[[str], Sequence[str] | Awaitable[Sequence[str]]],
    resolve_model: ModelNameResolver,
    settings_model: Callable[[str], str],
    known_models: Collection[str],
) -> tuple[str, str | None, str | None, dict[str, Model]] | None:
    raw = word[1:]
    if ':' not in raw or not raw.isprintable() or _is_url_shaped(raw, known_models):
        return None
    if '+' in raw and raw not in known_models:
        model_part, _, effort_part = raw.rpartition('+')
        if ':' not in model_part or not effort_part or _is_url_shaped(model_part, known_models):
            return None
        control = _effort_control(settings_model(model_part))
        if control is None or effort_part not in control[1]:
            return None
        resolved = await _try_resolve_model(
            model_part, expand_model=expand_model, resolve_model=resolve_model, known_models=known_models
        )
        return None if resolved is None else (model_part, control[0], effort_part, resolved)
    resolved = await _try_resolve_model(
        raw, expand_model=expand_model, resolve_model=resolve_model, known_models=known_models
    )
    return None if resolved is None else (raw, None, None, resolved)


async def _expand_candidate(
    candidate: str, *, expand_model: Callable[[str], Sequence[str] | Awaitable[Sequence[str]]]
) -> Sequence[str] | None:
    try:
        ref = parse_model(candidate)
    except ValueError:
        return None
    if not ref.provider or not ref.name:
        return None
    try:
        expanded = expand_model(candidate)
        return (await expanded if isinstance(expanded, Awaitable) else expanded) or None
    except (UserError, ValueError):
        return None


async def _probe_member(member: str, *, resolve_model: ModelNameResolver) -> Model | None:
    member_ref = parse_model(member)
    if not member_ref.provider or not member_ref.name:
        raise ValueError(member)
    built = await resolve_model_name(resolve_model, member)
    if built is not None:
        return built
    probed = await to_thread.run_sync(infer_model, member, abandon_on_cancel=True)
    async with probed:
        pass
    return None


async def _try_resolve_model(
    candidate: str,
    *,
    expand_model: Callable[[str], Sequence[str] | Awaitable[Sequence[str]]],
    resolve_model: ModelNameResolver,
    known_models: Collection[str] = (),
) -> dict[str, Model] | None:
    expanded = await _expand_candidate(candidate, expand_model=expand_model)
    if expanded is None or any(_is_url_shaped(member, known_models) for member in expanded):
        return None
    resolved: dict[str, Model] = {}
    try:
        for member in dict.fromkeys(expanded):
            if (built := await _probe_member(member, resolve_model=resolve_model)) is not None:
                resolved[member] = built
    except (UserError, ValueError, ImportError):
        await _close_models(resolved.values())
        return None
    except BaseException:
        with move_on_after(5, shield=True):
            await _close_models(resolved.values())
        raise
    return resolved


async def _close_models(models: Iterable[Model]) -> None:
    for model in models:
        with suppress(Exception):
            async with model:
                pass


def _strip_spans(text: str, spans: Sequence[_Span]) -> str:
    """Remove matched token spans while collapsing only adjacent spacing cleanly."""
    for start, end in sorted(spans, reverse=True):
        text = _strip_span(text, start, end)
    return text


def _strip_span(text: str, start: int, end: int) -> str:
    before_h = start
    while before_h > 0 and text[before_h - 1] in ' \t':
        before_h -= 1
    after_h = end
    while after_h < len(text) and text[after_h] in ' \t':
        after_h += 1
    at_line_start = before_h == 0 or text[before_h - 1] == '\n'
    at_line_end = after_h == len(text) or text[after_h] == '\n'
    if at_line_start and at_line_end:
        if after_h < len(text):
            return text[:before_h] + text[after_h + 1 :]
        if before_h > 0:
            return text[: before_h - 1] + text[after_h:]
        return ''
    if at_line_start:
        return text[:start] + text[after_h:]
    return text[:before_h] + text[end:]


def _is_url_shaped(name: str, known_models: Collection[str] = ()) -> bool:
    # A URL-valued model name (e.g. `huggingface:https://host`) would redirect the request, and its
    # credentials, to a prompt-supplied endpoint. Only a name the operator saved is exempt.
    if name in known_models:
        return False
    try:
        ref = parse_model(name)
    except ValueError:
        return False
    return bool(ref.name and _URL_NAME.match(ref.name))
