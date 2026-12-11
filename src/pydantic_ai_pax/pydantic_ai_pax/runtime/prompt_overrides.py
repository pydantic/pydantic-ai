"""Inline per-prompt `$MODEL`, `$MODEL+EFFORT`, and `+EFFORT` overrides."""

import re
from collections.abc import Awaitable, Callable, Collection, Iterable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from json import dumps

from anyio import move_on_after, to_thread
from pydantic import JsonValue, ValidationError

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


class PromptOverrideError(ValueError):
    """The prompt's override words leave nothing to send, or pair badly with saved settings."""


class InlineEffortError(PromptOverrideError):
    """The prompt's effort override conflicts with the target model's saved settings."""

    def __init__(self, message: str, *, model: str | None = None) -> None:
        super().__init__(message)
        self.model = model


@dataclass(kw_only=True)
class PromptOverrides:
    """One-turn model and reasoning-effort overrides extracted from a prompt."""

    text: str
    model: str | None = None
    effort_key: str | None = None
    effort: str | None = None
    needs_prompt: bool = False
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

    def take_models(self) -> dict[str, Model] | None:
        """Hand the pre-resolved models to a run, giving up ownership of them."""
        if not self.resolved_models:
            return None
        models = self.resolved_models
        self.resolved_models = {}
        return models

    async def close(self) -> None:
        """Close any pre-resolved models that were not handed off to a run."""
        if not self.resolved_models:
            return
        models = list(self.resolved_models.values())
        self.resolved_models.clear()
        with move_on_after(5, shield=True):
            await _close_models(models)


def _prompt_tokens(text: str) -> list[_Token]:
    # Tokens come from the masked text, so code spans never match; a token touching a masked
    # span is not a standalone word (no whitespace boundary in the original) and stays text.
    masked = _mask_code_spans(text)
    return [
        (match.start(), match.end(), match.group())
        for match in _TOKEN.finditer(masked)
        if (match.start() == 0 or text[match.start() - 1].isspace())
        and (match.end() == len(text) or text[match.end()].isspace())
    ]


async def parse_prompt_overrides(
    text: str,
    *,
    session_model: str,
    expand_model: Callable[[str], Sequence[str] | Awaitable[Sequence[str]]],
    resolve_model: ModelNameResolver,
    settings_model: Callable[[str], str],
    known_models: Collection[str] | Callable[[], Collection[str]] = (),
    saved_settings: Callable[[str], Mapping[str, JsonValue]] | None = None,
) -> PromptOverrides:
    """Extract at most one resolved `$MODEL[+EFFORT]` and one valid `+EFFORT` word from `text`.

    With `saved_settings`, an effort that `validate_model_options` would refuse against the
    target model's saved settings, or that saved `custom_params` already override, raises
    `InlineEffortError` instead of returning a mismatched override. A word that reads as a known
    provider's model but will not build for want of its credentials raises `ModelBuildError`.
    """
    if '$' not in text and '+' not in text:
        return PromptOverrides(text=text)
    known = known_models() if callable(known_models) else known_models
    tokens = _prompt_tokens(text)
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
        and (
            bare := _find_effort_override(
                tokens,
                settings_as=settings_model(model or session_model),
                # With a `$MODEL` override the prompt already carries an explicit override word, so
                # a bare `+EFFORT` may sit anywhere; alone, it must be the first or last word.
                edge_only=model is None,
            )
        )
        is not None
    ):
        effort_key, effort, span = bare
        removed.append(span)
    if not removed:
        return PromptOverrides(text=text)
    if saved_settings is not None:
        try:
            _check_effort_override(
                settings_model(model or session_model),
                effort_key=effort_key,
                effort=effort,
                saved_settings=saved_settings(model or session_model),
            )
        except PromptOverrideError:
            await _close_models(resolved_models.values())
            raise
    stripped = _strip_spans(text, removed)
    return PromptOverrides(
        text=stripped,
        model=model,
        effort_key=effort_key,
        effort=effort,
        needs_prompt=not stripped.strip(),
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


def _find_effort_override(
    tokens: Sequence[_Token], *, settings_as: str, edge_only: bool = False
) -> tuple[str, str, _Span] | None:
    control = _effort_control(settings_as)
    if control is None:
        return None
    key, choices = control
    # With `edge_only` a bare `+EFFORT` counts only as the first or last token: people type it at
    # an edge of the prompt, and mid-prompt a `+low` is just as likely pasted text (a diff hunk,
    # a version pin) as an instruction. A `$MODEL+EFFORT` word is unambiguous and stays valid anywhere.
    edge_tokens = {tokens[0], tokens[-1]} if tokens and edge_only else None
    for start, end, word in tokens:
        if edge_tokens is not None and (start, end, word) not in edge_tokens:
            continue
        if word.startswith('+') and word[1:] in choices:
            return key, word[1:], (start, end)
    return None


def _check_effort_override(
    target: str,
    *,
    effort_key: str | None,
    effort: str | None,
    saved_settings: Mapping[str, JsonValue],
) -> None:
    """Refuse an inline effort `validate_model_options` or saved `custom_params` would contradict."""
    if effort_key is None or effort is None:
        return
    from pydantic_ai_pax.models.custom_params import custom_effort_override
    from pydantic_ai_pax.models.model_options import validate_model_options
    from pydantic_ai_pax.models.model_settings import ModelSettingsForm

    custom = saved_settings.get('custom_params')
    if isinstance(custom, dict):
        override = custom_effort_override(custom, settings_as=target, key=effort_key)
        if override is not None:
            path, value = override
            rendered = f'{path}={dumps(value)}'
            raise InlineEffortError(
                f'Custom {rendered} overrides effort for {target}. '
                'Remove it with /model settings before using a `+EFFORT` word.'
            )
    try:
        form = ModelSettingsForm.model_validate(
            {
                **{key: value for key, value in saved_settings.items() if key in ModelSettingsForm.model_fields},
                effort_key: effort,
            },
            extra='ignore',
        )
    except ValidationError as exc:
        # Invalid saved settings (e.g. a negative `max_tokens`): route them to the same friendly
        # reporting `_run_turn` uses for `live_model_overrides`, instead of escaping as a turn crash.
        raise InlineEffortError(f'Invalid saved model settings for {target}: {exc}', model=target) from exc
    try:
        validate_model_options(model=target, form=form)
    except ValueError as exc:
        raise InlineEffortError(str(exc)) from exc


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


class ModelBuildError(PromptOverrideError):
    """A word that reads as a known provider's model, but whose build failed: its credentials or account."""


def _known_provider(provider: str) -> bool:
    """Whether core has a provider class for `provider`, which no profile/account gap can turn into a miss."""
    from pydantic_ai.providers import infer_provider_class

    try:
        infer_provider_class(provider)
    except (UserError, ImportError, ValueError):
        return False
    return True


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
    except UserError as exc:
        # Expansion raises `UserError` for a missing chain, account or credential. A known provider
        # with a named model was clearly meant as an override, so surface that instead of leaving the
        # word as text; an unknown provider stays a miss, like `$USD:50` or `$foo:bar`.
        if _known_provider(ref.provider):
            raise ModelBuildError(str(exc)) from exc
        return None
    except ValueError:
        return None


async def _probe_member(member: str, *, resolve_model: ModelNameResolver) -> Model | None:
    member_ref = parse_model(member)
    if not member_ref.provider or not member_ref.name:
        raise ValueError(member)
    known = _known_provider(member_ref.provider)
    try:
        built = await resolve_model_name(resolve_model, member)
    except UserError as exc:
        # Resolvers raise `UserError` both for names they do not own and for names they do own
        # whose build fails (a signed-out account, a missing chain member). Ownership is decided
        # structurally: for a known provider the resolver only raises `UserError` when it owns the
        # name, so any failure is a build error; for an unknown provider the resolver cannot own
        # it, so it is a whole-candidate miss. Never read the message text to tell the two apart.
        if known:
            raise ModelBuildError(str(exc)) from exc
        raise  # resolver does not own an unknown provider's name: whole-candidate miss
    if built is not None:
        return built
    if not known:
        # The resolver could not build it and core has no provider for it: raise so the caller
        # treats the whole candidate as a miss (partial chains stay misses), like `Unknown model`.
        raise UserError(f'Unknown model: {member}')
    try:
        probed = await to_thread.run_sync(infer_model, member, abandon_on_cancel=True)
    except UserError as exc:
        raise ModelBuildError(str(exc)) from exc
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
    except ModelBuildError:
        await _close_models(resolved.values())
        raise
    except UserError as exc:
        await _close_models(resolved.values())
        # The core probe raises for a missing credential on a known provider; surface it as a build
        # failure rather than quietly leaving the word as text. Unknown-provider misses stay misses.
        member_ref = parse_model(candidate)
        if member_ref.provider and _known_provider(member_ref.provider):
            raise ModelBuildError(str(exc)) from exc
        return None
    except (ValueError, ImportError):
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


_FENCE_LINE = re.compile(r'^[ \t]{0,3}(```+|~~~+)')


def _mask_code_spans(text: str) -> str:
    """Blank chars inside fenced blocks and inline backtick runs, keeping length and newlines."""
    chars = list(text)
    pos = 0
    in_fence: str | None = None
    while pos < len(text):
        line_end = text.find('\n', pos)
        line_end = len(text) if line_end == -1 else line_end
        line = text[pos:line_end]
        fence = _FENCE_LINE.match(line)
        if fence is not None and (in_fence is None or line.lstrip().startswith(in_fence)):
            in_fence = fence.group(1) if in_fence is None else None
            _blank(chars, pos, line_end)
        elif in_fence is not None:
            _blank(chars, pos, line_end)
        else:
            _mask_inline(chars, text, pos, line_end)
        pos = line_end + 1
    return ''.join(chars)


def _blank(chars: list[str], start: int, end: int) -> None:
    # Callers bound `_blank` to a single line, so the span holds no newline to preserve.
    chars[start:end] = ' ' * (end - start)


def _mask_inline(chars: list[str], text: str, start: int, end: int) -> None:
    index = start
    while index < end:
        if text[index] != '`':
            index += 1
            continue
        run_end = index
        while run_end < end and text[run_end] == '`':
            run_end += 1
        closer = text.find('`' * (run_end - index), run_end, end)
        if closer == -1:
            index = run_end
            continue
        span_end = closer + (run_end - index)
        _blank(chars, index, span_end)
        index = span_end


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
