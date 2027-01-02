"""Wire-contract tests for reasoning settings (`thinking` and provider-specific effort).

Each case asserts on the actual request wire body (`vcr.requests[0].body`), NOT on mock
kwargs or `_translate_thinking` return values. The cassette matcher isn't sensitive to the
request body, so asserting the body directly is what catches disable-signal regressions on
the wire (the methodology that surfaced the OpenRouter `enabled: True` miss).
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import pytest
from cassetter import Cassette

from pydantic_ai import Agent
from pydantic_ai.direct import model_request
from pydantic_ai.messages import ModelRequest, ThinkingPart
from pydantic_ai.settings import ModelSettings, ThinkingLevel

from .cassette_utils import single_request_body
from .conftest import try_import

with try_import() as groq_imports:
    from pydantic_ai.models.groq import GroqModel, GroqModelSettings
    from pydantic_ai.providers.groq import GroqProvider

with try_import() as cerebras_imports:
    from pydantic_ai.models.cerebras import CerebrasModel
    from pydantic_ai.providers.cerebras import CerebrasProvider

with try_import() as google_imports:
    from google.genai.types import ThinkingLevel as GoogleThinkingLevel

    from pydantic_ai.models.google import GoogleModel
    from pydantic_ai.models.google_interactions import GoogleInteractionsModel
    from pydantic_ai.providers.gateway import gateway_provider
    from pydantic_ai.providers.google import GoogleProvider

with try_import() as mistral_imports:
    from pydantic_ai.models.mistral import MistralModel
    from pydantic_ai.providers.mistral import MistralProvider

with try_import() as openai_imports:
    from pydantic_ai.models.openai import OpenAIChatModel, OpenAIResponsesModel, OpenAIResponsesModelSettings
    from pydantic_ai.providers.openai import OpenAIProvider
    from pydantic_ai.providers.openai_compatible import OpenAICompatibleProvider

if TYPE_CHECKING:
    from pydantic_ai.models import Model

pytestmark = [pytest.mark.vcr]

# Per-provider skip mark, keyed by a case's `provider`. A case naming a provider missing from this
# map fails loudly at collection (KeyError) rather than silently skipping on the wrong SDK's presence.
_PROVIDER_SKIP_MARKS: dict[str, pytest.MarkDecorator] = {
    'groq': pytest.mark.skipif(not groq_imports(), reason='groq not installed'),
    'cerebras': pytest.mark.skipif(not cerebras_imports(), reason='cerebras (openai) not installed'),
    'google': pytest.mark.skipif(not google_imports(), reason='google-genai not installed'),
    'google-interactions': pytest.mark.skipif(not google_imports(), reason='google-genai not installed'),
    'gateway-google-cloud': pytest.mark.skipif(not google_imports(), reason='google-genai not installed'),
    'mistral': pytest.mark.skipif(not mistral_imports(), reason='mistral not installed'),
    'deepinfra': pytest.mark.skipif(not openai_imports(), reason='openai not installed'),
    'openai': pytest.mark.skipif(not openai_imports(), reason='openai not installed'),
}


# google-genai's `ThinkingLevel` enum lists `XHIGH` from 3.3; earlier releases warn and send the value anyway.
_GOOGLE_XHIGH_WARNING = (
    None if google_imports() and 'XHIGH' in GoogleThinkingLevel.__members__ else 'XHIGH is not a valid ThinkingLevel'
)


@dataclass(frozen=True)
class WireCase:
    id: str
    provider: str
    model_name: str
    thinking: ThinkingLevel | None = None
    """Unified `thinking` setting; `None` leaves it unset (for cases that exercise only a provider-specific knob)."""
    groq_reasoning_effort: Literal['none', 'default', 'low', 'medium', 'high'] | None = None
    """Explicit `GroqModelSettings.groq_reasoning_effort`, to exercise the effort setting independently of `thinking`."""
    extra_body: dict[str, object] | None = None
    """User-supplied `extra_body` passed via `ModelSettings`, to exercise the disable-signal merge path."""
    temperature: float | None = None
    """`ModelSettings.temperature`, to show a sampling parameter stays dropped while reasoning stays on."""
    present: dict[str, object] = field(default_factory=dict[str, object])
    """Keys that must appear in the request body with exactly these values."""
    absent: tuple[str, ...] = ()
    """Keys that must NOT appear in the request body."""
    expect_warning: str | None = None
    """If set, a `UserWarning` matching this regex must be emitted during the run."""
    thinks: bool | None = None
    """Whether the response must carry a `ThinkingPart`, to show the setting changed what the model did; `None` skips
    the check."""
    match_body: bool = False
    """Make the request body part of the cassette match.

    Without it the default matchers ignore the body, so `present`/`absent` assert against the frozen
    recording and stay green even when the code starts sending something else. With it, a drifted body
    fails to match its cassette, so the case pins the wire rather than describing it.
    """

    @property
    def marks(self) -> tuple[pytest.MarkDecorator, ...]:
        """Skip mark gating this case on its provider's SDK — derived from `provider`, the single source of truth."""
        marks = (_PROVIDER_SKIP_MARKS[self.provider],)
        if self.match_body:
            marks += (pytest.mark.vcr(additional_matchers=['body']),)
        return marks


CASES = [
    WireCase(
        id='google-interactions-unset',
        provider='google-interactions',
        model_name='gemini-3.8-flash',
        absent=('generation_config',),
        match_body=True,
    ),
    WireCase(
        id='google-interactions-enabled',
        provider='google-interactions',
        model_name='gemini-3.8-flash',
        thinking=True,
        present={'generation_config': {'thinking_summaries': 'auto'}},
        match_body=True,
    ),
    WireCase(
        id='google-interactions-disabled',
        provider='google-interactions',
        model_name='gemini-3.8-flash',
        thinking=False,
        present={'generation_config': {'thinking_summaries': 'none', 'thinking_level': 'low'}},
        match_body=True,
    ),
    WireCase(
        id='google-interactions-high',
        provider='google-interactions',
        model_name='gemini-3.8-flash',
        thinking='high',
        present={'generation_config': {'thinking_summaries': 'auto', 'thinking_level': 'high'}},
        match_body=True,
    ),
    WireCase(
        id='google-interactions-gemini-4-neon-disabled',
        provider='google-interactions',
        model_name='gemini-4-neon',
        thinking=False,
        present={'generation_config': {'thinking_summaries': 'none', 'thinking_level': 'low'}},
        match_body=True,
    ),
    WireCase(
        id='google-interactions-gemini-4-neon-xhigh',
        provider='google-interactions',
        model_name='gemini-4-neon',
        thinking='xhigh',
        present={'generation_config': {'thinking_summaries': 'auto', 'thinking_level': 'xhigh'}},
        match_body=True,
    ),
    WireCase(
        id='google-interactions-gemini-helium-disabled',
        provider='google-interactions',
        model_name='gemini-helium',
        thinking=False,
        present={'generation_config': {'thinking_summaries': 'none', 'thinking_level': 'minimal'}},
        match_body=True,
    ),
    WireCase(
        id='google-interactions-gemini-helium-xhigh',
        provider='google-interactions',
        model_name='gemini-helium',
        thinking='xhigh',
        present={'generation_config': {'thinking_summaries': 'auto', 'thinking_level': 'xhigh'}},
        match_body=True,
    ),
    WireCase(
        id='google-interactions-gemini-3.1-flash-image-medium',
        provider='google-interactions',
        model_name='gemini-3.1-flash-image',
        thinking='medium',
        present={'generation_config': {'thinking_summaries': 'auto', 'thinking_level': 'high'}},
        match_body=True,
    ),
    WireCase(
        id='google-interactions-prefixed-minimal',
        provider='google-interactions',
        model_name='models/gemini-3.8-flash',
        thinking='minimal',
        present={'generation_config': {'thinking_summaries': 'auto', 'thinking_level': 'low'}},
        match_body=True,
    ),
    WireCase(
        id='groq-qwen3-disable',
        provider='groq',
        model_name='qwen/qwen3-32b',
        thinking=False,
        present={'reasoning_effort': 'none'},
        absent=('reasoning_format',),
    ),
    WireCase(
        id='groq-qwen3-disable-merges-user-extra-body',
        provider='groq',
        model_name='qwen/qwen3-32b',
        thinking=False,
        extra_body={'service_tier': 'on_demand'},
        # The user's own `extra_body` must survive the merge that injects `reasoning_effort='none'`.
        present={'reasoning_effort': 'none', 'service_tier': 'on_demand'},
        absent=('reasoning_format',),
    ),
    WireCase(
        id='cerebras-zai-clear-thinking',
        provider='cerebras',
        model_name='zai-glm-4.7',
        thinking=False,
        # GLM disables via the standard `reasoning_effort='none'`, not the upstream-deprecated
        # `extra_body['disable_reasoning']` (https://inference-docs.cerebras.ai/resources/glm-47-migration).
        # `clear_thinking=false` is injected by default for the `zai` `<think>`-replay path so Cerebras
        # doesn't strip replayed reasoning — no user setting needed.
        present={'reasoning_effort': 'none', 'clear_thinking': False},
        absent=('disable_reasoning',),
    ),
    WireCase(
        id='groq-qwen3-effort-setting',
        provider='groq',
        model_name='qwen/qwen3-32b',
        groq_reasoning_effort='default',
        extra_body={'service_tier': 'on_demand'},
        # `groq_reasoning_effort` rides on the wire as `reasoning_effort`, merged with the user's own `extra_body`.
        present={'reasoning_effort': 'default', 'service_tier': 'on_demand'},
        # `thinking` is unset, so `_translate_thinking` returns NOT_GIVEN and `reasoning_format` stays off the wire.
        absent=('reasoning_format',),
    ),
    WireCase(
        id='groq-qwen3-disable-overrides-effort-setting',
        provider='groq',
        model_name='qwen/qwen3-32b',
        thinking=False,
        groq_reasoning_effort='high',
        # The qwen3 disable signal (`thinking=False` → `'none'`) wins over an explicit `groq_reasoning_effort`,
        # and the user is warned that their `groq_reasoning_effort` is ignored.
        present={'reasoning_effort': 'none'},
        absent=('reasoning_format',),
        expect_warning='`groq_reasoning_effort` will be ignored',
    ),
    # gpt-oss on Groq: unified `thinking` levels drive the graded `reasoning_effort` (low/medium/high).
    WireCase(
        id='groq-gpt-oss-thinking-high',
        provider='groq',
        model_name='openai/gpt-oss-120b',
        thinking='high',
        present={'reasoning_effort': 'high', 'reasoning_format': 'parsed'},
    ),
    WireCase(
        id='groq-gpt-oss-thinking-medium',
        provider='groq',
        model_name='openai/gpt-oss-120b',
        thinking='medium',
        present={'reasoning_effort': 'medium', 'reasoning_format': 'parsed'},
    ),
    WireCase(
        id='groq-gpt-oss-thinking-minimal-folds-to-low',
        provider='groq',
        model_name='openai/gpt-oss-120b',
        thinking='minimal',
        # gpt-oss has no `minimal`, so it folds to the nearest accepted value, `low`.
        present={'reasoning_effort': 'low', 'reasoning_format': 'parsed'},
    ),
    WireCase(
        id='groq-gpt-oss-thinking-xhigh-folds-to-high',
        provider='groq',
        model_name='openai/gpt-oss-120b',
        thinking='xhigh',
        # gpt-oss has no `xhigh`, so it folds to the nearest accepted value, `high`.
        present={'reasoning_effort': 'high', 'reasoning_format': 'parsed'},
    ),
    WireCase(
        id='groq-gpt-oss-thinking-true-maps-to-medium',
        provider='groq',
        model_name='openai/gpt-oss-120b',
        thinking=True,
        # Bare enable maps to the neutral `medium`, mirroring other providers' default.
        present={'reasoning_effort': 'medium', 'reasoning_format': 'parsed'},
    ),
    WireCase(
        id='groq-gpt-oss-thinking-false-lowest-effort',
        provider='groq',
        model_name='openai/gpt-oss-120b',
        thinking=False,
        # gpt-oss always reasons and can't disable via effort (none/default → 400), so `thinking=False`
        # sends its lowest effort, `low`, and `reasoning_format='hidden'` keeps the reasoning out of the response.
        present={'reasoning_effort': 'low', 'reasoning_format': 'hidden'},
        match_body=True,
    ),
    WireCase(
        id='groq-gpt-oss-explicit-effort-overrides-thinking',
        provider='groq',
        model_name='openai/gpt-oss-120b',
        thinking='low',
        groq_reasoning_effort='high',
        # Explicit `groq_reasoning_effort` wins over the unified `thinking` mapping (`low` → `low`).
        present={'reasoning_effort': 'high', 'reasoning_format': 'parsed'},
    ),
    WireCase(
        id='groq-gpt-oss-thinking-merges-user-extra-body',
        provider='groq',
        model_name='openai/gpt-oss-120b',
        thinking='high',
        extra_body={'service_tier': 'on_demand'},
        # The user's own `extra_body` must survive the merge that injects the mapped `reasoning_effort`.
        present={'reasoning_effort': 'high', 'reasoning_format': 'parsed', 'service_tier': 'on_demand'},
    ),
    WireCase(
        id='groq-qwen3-enable-level-sends-no-effort',
        provider='groq',
        model_name='qwen/qwen3-32b',
        thinking='high',
        # qwen3 only accepts none/default effort (no gradation), so a unified enable *level* sends no
        # `reasoning_effort` — reasoning is still enabled via `reasoning_format='parsed'`.
        present={'reasoning_format': 'parsed'},
        absent=('reasoning_effort',),
    ),
    WireCase(
        id='cerebras-gpt-oss-always-on',
        provider='cerebras',
        model_name='gpt-oss-120b',
        thinking=False,
        # gpt-oss can't disable reasoning on Cerebras (`disable_reasoning=True` → 400, and the spec
        # rejects `reasoning_effort='none'` for gpt-oss too), so `thinking=False` must be silently
        # ignored: no disable signal of any kind on the wire, request accepted.
        absent=('disable_reasoning', 'reasoning_effort'),
    ),
    WireCase(
        id='google-gemini-25-disable',
        provider='google',
        model_name='gemini-2.5-flash-lite',
        thinking=False,
        present={'generationConfig.thinkingConfig.thinking_budget': 0},
        match_body=True,
    ),
    WireCase(
        id='google-gemini-25-flash-false-min-budget',
        provider='google',
        model_name='gemini-2.5-flash',
        thinking=False,
        # From 2026-12-01 the Gemini API routes `gemini-2.5-flash` to `gemini-3.5-flash-lite`, which rejects
        # `thinking_budget=0`, so `thinking=False` sends the minimum budget, as for Gemini 2.5 Pro.
        present={'generationConfig.thinkingConfig.thinking_budget': 128},
        match_body=True,
    ),
    WireCase(
        id='google-gemini-25-pro-false-min-budget',
        provider='google',
        model_name='gemini-2.5-pro',
        thinking=False,
        # Gemini 2.5 Pro can't turn thinking off (`thinking_budget=0` → 400 "This model only works in thinking
        # mode"), so `thinking=False` sends its minimum budget, without asking for the thoughts back.
        present={'generationConfig.thinkingConfig.thinking_budget': 128},
        match_body=True,
    ),
    WireCase(
        id='google-gemini-25-flash-minimal-budget',
        provider='google',
        model_name='gemini-2.5-flash',
        thinking='minimal',
        present={'generationConfig.thinkingConfig.thinking_budget': 128},
        match_body=True,
    ),
    WireCase(
        id='google-gemini-25-flash-lite-minimal-budget',
        provider='google',
        model_name='gemini-2.5-flash-lite',
        thinking='minimal',
        # Gemini 2.5 Flash-Lite 400s on a budget below 512 ("Please choose a value between 512 and 24576"), so
        # `minimal` sends 512 there rather than the 128 the other Gemini 2.5 models get.
        present={'generationConfig.thinkingConfig.thinking_budget': 512},
        match_body=True,
    ),
    WireCase(
        id='google-gemini-31-pro-false-lowest-level',
        provider='google',
        model_name='gemini-3.1-pro-preview',
        thinking=False,
        # Gemini 3.1 Pro can't turn thinking off and rejects `MINIMAL`, so `thinking=False` sends `LOW`.
        present={'generationConfig.thinkingConfig.thinking_level': 'LOW'},
        match_body=True,
    ),
    WireCase(
        id='google-gemini-38-flash-disable',
        provider='google',
        model_name='gemini-3.8-flash',
        thinking=False,
        # Gemini 3+ takes `thinking_level` rather than a budget, and 3.8 Flash rejects `MINIMAL`,
        # so the disable signal folds to the lowest level it accepts.
        present={'generationConfig.thinkingConfig.thinking_level': 'LOW'},
        match_body=True,
    ),
    WireCase(
        id='google-gemini-31-flash-lite-image-low-snaps-down',
        provider='google',
        model_name='gemini-3.1-flash-lite-image',
        thinking='low',
        # Documented levels are `minimal, high` only (#8022): `low` snaps down to `minimal`.
        present={'generationConfig.thinkingConfig.thinking_level': 'MINIMAL'},
        match_body=True,
    ),
    WireCase(
        id='google-gemini-31-flash-lite-image-medium-snaps-up',
        provider='google',
        model_name='gemini-3.1-flash-lite-image',
        thinking='medium',
        # `medium` snaps up to `high`, the higher of the model's two documented levels.
        present={'generationConfig.thinkingConfig.thinking_level': 'HIGH'},
        match_body=True,
    ),
    WireCase(
        id='google-gemini-31-flash-image-low-snaps-down',
        provider='google',
        model_name='gemini-3.1-flash-image',
        thinking='low',
        # Documented levels are `minimal, high` only; the Gemini API 400s on `LOW`.
        present={'generationConfig.thinkingConfig.thinking_level': 'MINIMAL'},
        match_body=True,
    ),
    WireCase(
        id='google-gemini-31-flash-image-medium-snaps-up',
        provider='google',
        model_name='gemini-3.1-flash-image',
        thinking='medium',
        # The Gemini API 400s on `MEDIUM`; it snaps up to `high`.
        present={'generationConfig.thinkingConfig.thinking_level': 'HIGH'},
        match_body=True,
    ),
    WireCase(
        id='google-gemini-3-flash-xhigh-snaps-to-high',
        provider='google',
        model_name='gemini-3-flash-preview',
        thinking='xhigh',
        # No documented level set, so `xhigh` snaps to `HIGH`; the Gemini API 400s on `XHIGH` here.
        present={'generationConfig.thinkingConfig.thinking_level': 'HIGH'},
        match_body=True,
    ),
    WireCase(
        id='google-gemini-4-hydrogen-xhigh',
        provider='google',
        model_name='gemini-4-hydrogen',
        thinking='xhigh',
        present={'generationConfig.thinkingConfig.thinking_level': 'XHIGH'},
        expect_warning=_GOOGLE_XHIGH_WARNING,
        match_body=True,
    ),
    WireCase(
        id='google-gemini-4-neon-xhigh',
        provider='google',
        model_name='gemini-4-neon',
        thinking='xhigh',
        present={'generationConfig.thinkingConfig.thinking_level': 'XHIGH'},
        expect_warning=_GOOGLE_XHIGH_WARNING,
        match_body=True,
    ),
    WireCase(
        id='google-gemini-helium-disabled',
        provider='google',
        model_name='gemini-helium',
        thinking=False,
        present={'generationConfig.thinkingConfig.thinking_level': 'MINIMAL'},
        match_body=True,
    ),
    WireCase(
        id='google-gemini-helium-xhigh',
        provider='google',
        model_name='gemini-helium',
        thinking='xhigh',
        present={'generationConfig.thinkingConfig.thinking_level': 'XHIGH'},
        expect_warning=_GOOGLE_XHIGH_WARNING,
        match_body=True,
    ),
    # Vertex rejects `MINIMAL` on Neon as the Gemini API does, so `thinking=False` sends `LOW`, and it accepts `XHIGH`.
    # Recorded through the Gateway's Google Cloud route, which forwards the Vertex request body.
    WireCase(
        id='gateway-google-cloud-gemini-4-neon-disabled',
        provider='gateway-google-cloud',
        model_name='gemini-4-neon',
        thinking=False,
        present={'generationConfig.thinkingConfig.thinking_level': 'LOW'},
        match_body=True,
    ),
    WireCase(
        id='gateway-google-cloud-gemini-4-neon-xhigh',
        provider='gateway-google-cloud',
        model_name='gemini-4-neon',
        thinking='xhigh',
        present={'generationConfig.thinkingConfig.thinking_level': 'XHIGH'},
        expect_warning=_GOOGLE_XHIGH_WARNING,
        match_body=True,
    ),
    # Gemma 4 on the Gemini API takes only `MINIMAL` and `HIGH`, and 400s on any `thinking_budget` or other level.
    WireCase(
        id='google-gemma-4-disable-sends-minimal',
        provider='google',
        model_name='gemma-4-31b-it',
        thinking=False,
        present={'generationConfig.thinkingConfig.thinking_level': 'MINIMAL'},
        thinks=False,
        match_body=True,
    ),
    WireCase(
        id='google-gemma-4-low-snaps-to-minimal',
        provider='google',
        model_name='gemma-4-31b-it',
        thinking='low',
        present={'generationConfig.thinkingConfig.thinking_level': 'MINIMAL'},
        thinks=False,
        match_body=True,
    ),
    WireCase(
        id='google-gemma-4-high',
        provider='google',
        model_name='gemma-4-31b-it',
        thinking='high',
        present={'generationConfig.thinkingConfig.thinking_level': 'HIGH'},
        thinks=True,
        match_body=True,
    ),
    # Gemma 4 on an OpenAI-compatible host, through the Google family profile: `thinking` becomes `reasoning_effort`.
    WireCase(
        id='deepinfra-gemma-4-disable',
        provider='deepinfra',
        model_name='google/gemma-4-31B-it',
        thinking=False,
        present={'reasoning_effort': 'none'},
        thinks=False,
        match_body=True,
    ),
    WireCase(
        id='deepinfra-gemma-4-high',
        provider='deepinfra',
        model_name='google/gemma-4-31B-it',
        thinking='high',
        present={'reasoning_effort': 'high'},
        thinks=True,
        match_body=True,
    ),
    # Mistral: Small 4 and Medium 3.5 take the binary `reasoning_effort` ('high'/'none');
    # dated (always-on) magistral ids must never receive it (https://docs.mistral.ai/capabilities/reasoning/).
    WireCase(
        id='mistral-small-thinking-high',
        provider='mistral',
        model_name='mistral-small-latest',
        thinking='high',
        present={'reasoning_effort': 'high'},
    ),
    WireCase(
        id='mistral-small-disable',
        provider='mistral',
        model_name='mistral-small-latest',
        thinking=False,
        present={'reasoning_effort': 'none'},
    ),
    WireCase(
        id='mistral-small-unset-omits-effort',
        provider='mistral',
        model_name='mistral-small-latest',
        # No thinking config: the SDK must serialize UNSET as the field omitted from the body.
        absent=('reasoning_effort',),
    ),
    WireCase(
        id='mistral-magistral-latest-thinking-true',
        provider='mistral',
        model_name='magistral-small-latest',
        thinking=True,
        # `magistral-small-latest` aliases Small 4, which reasons only with `reasoning_effort='high'`.
        present={'reasoning_effort': 'high'},
        match_body=True,
    ),
    WireCase(
        id='mistral-magistral-latest-disable',
        provider='mistral',
        model_name='magistral-medium-latest',
        thinking=False,
        present={'reasoning_effort': 'none'},
        match_body=True,
    ),
    # Mistral Large 4 accepts `'low'`/`'medium'`/`'high'` and rejects `'none'`, so `thinking=False` sends its
    # lowest effort.
    WireCase(
        id='mistral-large-4-disable',
        provider='mistral',
        model_name='mistral-large-4',
        thinking=False,
        present={'reasoning_effort': 'low'},
        match_body=True,
    ),
    WireCase(
        id='mistral-large-4-thinking-medium',
        provider='mistral',
        model_name='mistral-large-4',
        thinking='medium',
        present={'reasoning_effort': 'medium'},
        match_body=True,
    ),
    WireCase(
        id='mistral-large-4-unset-omits-effort',
        provider='mistral',
        model_name='mistral-large-4',
        absent=('reasoning_effort',),
        match_body=True,
    ),
    WireCase(
        id='mistral-large-latest-disable',
        provider='mistral',
        model_name='mistral-large-latest',
        thinking=False,
        # `mistral-large-latest` aliases Large 4, so it gets Large 4's lowest effort too.
        present={'reasoning_effort': 'low'},
        match_body=True,
    ),
    # DeepSeek V4.1 Flash on Mistral reasons only when asked to, and accepts `'none'`/`'low'`/`'high'`/`'xhigh'`
    # (and `'max'`, which Pydantic AI maps to `'xhigh'` for now, #19603).
    WireCase(
        id='mistral-deepseek-v4-1-flash-thinking-true',
        provider='mistral',
        model_name='deepseek-v4-1-flash-1017',
        thinking=True,
        present={'reasoning_effort': 'high'},
        thinks=True,
        match_body=True,
    ),
    WireCase(
        id='mistral-deepseek-v4-1-flash-disable',
        provider='mistral',
        model_name='deepseek-v4-1-flash-1017',
        thinking=False,
        present={'reasoning_effort': 'none'},
        thinks=False,
        match_body=True,
    ),
    WireCase(
        id='mistral-deepseek-v4-1-flash-max',
        provider='mistral',
        model_name='deepseek-v4-1-flash-1017',
        thinking='max',
        present={'reasoning_effort': 'xhigh'},
        thinks=True,
        match_body=True,
    ),
    # GLM-5.3 on Mistral accepts `'low'`/`'high'` (and `'max'`) and rejects `'none'`, so like Large 4,
    # `thinking=False` sends its lowest effort.
    WireCase(
        id='mistral-zai-glm-5-3-disable',
        provider='mistral',
        model_name='zai-glm-5-3',
        thinking=False,
        present={'reasoning_effort': 'low'},
        match_body=True,
    ),
    WireCase(
        id='mistral-zai-glm-5-3-flash-disable',
        provider='mistral',
        model_name='zai-glm-5-3-flash',
        thinking=False,
        present={'reasoning_effort': 'low'},
        match_body=True,
    ),
    # `zai-glm-5`, `zai-glm-latest` and `glm-5-latest` alias `zai-glm-5-3`, so they get its lowest effort too.
    WireCase(
        id='mistral-zai-glm-5-disable',
        provider='mistral',
        model_name='zai-glm-5',
        thinking=False,
        present={'reasoning_effort': 'low'},
        match_body=True,
    ),
    WireCase(
        id='mistral-zai-glm-latest-disable',
        provider='mistral',
        model_name='zai-glm-latest',
        thinking=False,
        present={'reasoning_effort': 'low'},
        match_body=True,
    ),
    WireCase(
        id='mistral-glm-5-latest-disable',
        provider='mistral',
        model_name='glm-5-latest',
        thinking=False,
        present={'reasoning_effort': 'low'},
        match_body=True,
    ),
    # OpenAI's API answers any `reasoning_effort` on `gpt-5-search-api` with a 400, so `thinking` sends none. The
    # model still counts as always reasoning, so `temperature`, which it rejects too, stays dropped.
    WireCase(
        id='openai-gpt-5-search-api-disable',
        provider='openai',
        model_name='gpt-5-search-api',
        thinking=False,
        temperature=0.5,
        present={'model': 'gpt-5-search-api'},
        absent=('reasoning_effort', 'temperature'),
        expect_warning='Sampling parameters',
        match_body=True,
    ),
    WireCase(
        id='openai-gpt-5-search-api-thinking-low',
        provider='openai',
        model_name='gpt-5-search-api',
        thinking='low',
        temperature=0.5,
        present={'model': 'gpt-5-search-api'},
        absent=('reasoning_effort', 'temperature'),
        expect_warning='Sampling parameters',
        match_body=True,
    ),
    WireCase(
        id='openai-gpt-5-search-api-unset-omits-effort',
        provider='openai',
        model_name='gpt-5-search-api',
        present={'model': 'gpt-5-search-api'},
        absent=('reasoning_effort',),
        match_body=True,
    ),
]


def _build_model(
    case: WireCase,
    *,
    groq_api_key: str,
    cerebras_api_key: str,
    gemini_api_key: str,
    mistral_api_key: str,
    deepinfra_api_key: str,
    openai_api_key: str,
    gateway_api_key: str | None,
) -> Model:
    if case.provider == 'groq':
        return GroqModel(case.model_name, provider=GroqProvider(api_key=groq_api_key))
    if case.provider == 'cerebras':
        return CerebrasModel(case.model_name, provider=CerebrasProvider(api_key=cerebras_api_key))
    if case.provider == 'google':
        return GoogleModel(case.model_name, provider=GoogleProvider(api_key=gemini_api_key))
    if case.provider == 'google-interactions':
        return GoogleInteractionsModel(case.model_name, provider=GoogleProvider(api_key=gemini_api_key))
    if case.provider == 'gateway-google-cloud':
        provider = gateway_provider(
            'google-cloud',
            api_key=gateway_api_key or 'test-api-key',
            base_url=os.getenv('PYDANTIC_AI_GATEWAY_BASE_URL', 'https://gateway.pydantic.info/proxy'),
        )
        return GoogleModel(case.model_name, provider=provider)
    if case.provider == 'mistral':
        return MistralModel(case.model_name, provider=MistralProvider(api_key=mistral_api_key))
    if case.provider == 'deepinfra':
        provider = OpenAICompatibleProvider(
            'deepinfra', base_url='https://api.deepinfra.com/v1/openai', api_key=deepinfra_api_key
        )
        return OpenAIChatModel(case.model_name, provider=provider)
    if case.provider == 'openai':
        return OpenAIChatModel(case.model_name, provider=OpenAIProvider(api_key=openai_api_key))
    raise ValueError(f'unknown provider {case.provider!r}')  # pragma: no cover


@pytest.mark.parametrize('case', [pytest.param(c, id=c.id, marks=c.marks) for c in CASES])
async def test_reasoning_wire_contract(
    case: WireCase,
    allow_model_requests: None,
    groq_api_key: str,
    cerebras_api_key: str,
    gemini_api_key: str,
    mistral_api_key: str,
    deepinfra_api_key: str,
    openai_api_key: str,
    gateway_api_key: str | None,
    vcr: Cassette,
):
    """Reasoning settings produce the correct request wire body: a `thinking` disable signal where the model
    supports it, its absence where reasoning is always on, and `groq_reasoning_effort` mapped to `reasoning_effort`."""
    model = _build_model(
        case,
        groq_api_key=groq_api_key,
        cerebras_api_key=cerebras_api_key,
        gemini_api_key=gemini_api_key,
        mistral_api_key=mistral_api_key,
        deepinfra_api_key=deepinfra_api_key,
        openai_api_key=openai_api_key,
        gateway_api_key=gateway_api_key,
    )
    if case.groq_reasoning_effort is not None:
        settings = GroqModelSettings(groq_reasoning_effort=case.groq_reasoning_effort)
    else:
        settings = ModelSettings()
    if case.thinking is not None:
        settings['thinking'] = case.thinking
    if case.extra_body is not None:
        settings['extra_body'] = case.extra_body
    if case.temperature is not None:
        settings['temperature'] = case.temperature
    agent = Agent(model, model_settings=settings)
    if case.expect_warning is not None:
        with pytest.warns(UserWarning, match=case.expect_warning):
            result = await agent.run('What is 2+2? Reply with just the number.')
    else:
        result = await agent.run('What is 2+2? Reply with just the number.')
    if case.thinks is not None:
        assert any(isinstance(part, ThinkingPart) for part in result.response.parts) is case.thinks

    body = single_request_body(vcr)
    for path, value in case.present.items():
        # `path` is dotted where a provider nests the signal (Google: `generationConfig.thinkingConfig.thinking_budget`);
        # flat keys are just a single segment.
        node: Any = body
        for key in path.split('.'):
            node = node[key]
        assert node == value, f'expected {path}={value!r} on the wire, got {node!r}'
    for key in case.absent:
        assert key not in body, f'expected {key!r} absent from the wire, got {body[key]!r}'


# A provider-specific effort from a broader scope still wins over a narrower `thinking`, as documented, and the
# caller is told which setting took precedence. Each scope records its own exchange, matched on the body so the
# recording pins that the explicit effort is what goes out.

_OVERRIDE_PROMPT = 'What is 2+2? Reply with just the number.'


def _openai_responses_model(api_key: str, settings: ModelSettings | None = None) -> OpenAIResponsesModel:
    return OpenAIResponsesModel('gpt-5-mini', provider=OpenAIProvider(api_key=api_key), settings=settings)


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
@pytest.mark.vcr(additional_matchers=['body'])
async def test_model_reasoning_effort_overrides_run_thinking_with_warning(
    allow_model_requests: None, openai_api_key: str, vcr: Cassette
):
    model = _openai_responses_model(openai_api_key, OpenAIResponsesModelSettings(openai_reasoning_effort='low'))
    with pytest.warns(
        UserWarning,
        match=re.escape(
            "`openai_reasoning_effort` from the model's `settings` takes precedence over `thinking='high'` from the "
            "run's `model_settings`. Set `openai_reasoning_effort` in the run's `model_settings` instead of "
            "`thinking`, or remove it from the model's `settings`."
        ),
    ):
        await Agent(model).run(_OVERRIDE_PROMPT, model_settings=ModelSettings(thinking='high'))
    assert single_request_body(vcr)['reasoning'] == {'effort': 'low'}


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
@pytest.mark.vcr(additional_matchers=['body'])
async def test_agent_reasoning_effort_overrides_run_thinking_with_warning(
    allow_model_requests: None, openai_api_key: str, vcr: Cassette
):
    agent = Agent(
        _openai_responses_model(openai_api_key),
        model_settings=OpenAIResponsesModelSettings(openai_reasoning_effort='low'),
    )
    with pytest.warns(
        UserWarning,
        match=re.escape(
            "`openai_reasoning_effort` from the agent's `model_settings` takes precedence over `thinking='high'` "
            "from the run's `model_settings`."
        ),
    ):
        await agent.run(_OVERRIDE_PROMPT, model_settings=ModelSettings(thinking='high'))
    assert single_request_body(vcr)['reasoning'] == {'effort': 'low'}


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
@pytest.mark.vcr(additional_matchers=['body'])
async def test_model_reasoning_effort_overrides_direct_request_thinking_with_warning(
    allow_model_requests: None, openai_api_key: str, vcr: Cassette
):
    model = _openai_responses_model(openai_api_key, OpenAIResponsesModelSettings(openai_reasoning_effort='low'))
    with pytest.warns(
        UserWarning,
        match=re.escape(
            "`openai_reasoning_effort` from the model's `settings` takes precedence over `thinking='high'` from the "
            "request's `model_settings`."
        ),
    ):
        await model_request(
            model, [ModelRequest.user_text_prompt(_OVERRIDE_PROMPT)], model_settings=ModelSettings(thinking='high')
        )
    assert single_request_body(vcr)['reasoning'] == {'effort': 'low'}
