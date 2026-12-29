from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields as dataclass_fields, is_dataclass
from textwrap import dedent
from typing import Any, Literal, cast, get_args

from pydantic import AliasChoices, BaseModel, Field, RootModel
from pydantic.dataclasses import is_pydantic_dataclass
from pydantic.fields import FieldInfo
from pydantic.json_schema import JsonSchemaValue
from pydantic_core import to_json

from pydantic_ai import Agent, StructuredDict, UserContent, models
from pydantic_ai._file_input import text_file_content
from pydantic_ai._utils import has_yaml_structured_suffix, is_model_like, is_str_dict, is_text_like_media_type
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import MULTI_MODAL_CONTENT_TYPES, BinaryContent, ModelResponse
from pydantic_ai.models.decision import DecisionModel
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.profiles.decision import DecisionModelProfile
from pydantic_ai.settings import ModelSettings

__all__ = (
    'GEvalOutput',
    'GradingOutput',
    'JudgeAnswer',
    'judge_g_eval',
    'judge_input_output',
    'judge_input_output_expected',
    'judge_output',
    'judge_output_expected',
    'judge_questions',
    'set_default_judge_model',
)


_default_model: models.Model | models.KnownModelName | str = 'openai:gpt-5.2'
_MAX_G_EVAL_SCORE_LEVELS = 20
_JUDGE_REASON_DESCRIPTION = 'A concise 1-2 sentence justification for the verdict.'


class GradingOutput(BaseModel, populate_by_name=True):
    """The output of a grading operation."""

    reason: str = Field(description=_JUDGE_REASON_DESCRIPTION)
    pass_: bool = Field(validation_alias='pass', serialization_alias='pass')
    score: float


@dataclass(frozen=True)
class _GradingResult:
    reason: str | None
    pass_: bool
    score: float


_SectionName = Literal['Input', 'Output', 'ExpectedOutput', 'Rubric']


def _context_clause(tags: Mapping[_SectionName, str]) -> str:
    """The end of a question, which names the context sections the prompt carries and is empty without any."""
    context = [tags[name] for name in ('Input', 'ExpectedOutput') if name in tags]
    return f', taking {" and ".join(context)} into account' if context else ''


def _binary_grading_output_type(tags: Mapping[_SectionName, str]) -> type[JsonSchemaValue]:
    """A pass/fail verdict for a judge that cannot write the reason.

    The question lives in the field description, so it names only the sections this prompt
    actually carries: a judge told to take an `<ExpectedOutput>` into account when there is
    none is being asked about something it cannot see.
    """
    considering = _context_clause(tags)
    return StructuredDict(
        {
            'type': 'object',
            'properties': {
                'pass': {
                    'type': 'boolean',
                    'description': f'Is the statement in {tags["Rubric"]} true for {tags["Output"]}{considering}?',
                }
            },
            'required': ['pass'],
            'additionalProperties': False,
        },
        name='BinaryGrading',
        description='Judge an output against a rubric.',
    )


_non_text_judge_agent = Agent(name='judge_without_text')


def _resolve_judge_model(model: models.Model | models.KnownModelName | str | None) -> models.Model:
    model = model or _default_model
    if isinstance(model, models.Model):
        return model
    return models.infer_model(model)


def _judge_score_levels(model: models.Model) -> int | None:
    """The most rubric levels every model that may handle the request can score, `None` for no limit."""
    if isinstance(model, FallbackModel):
        limits = [limit for candidate in model.models if (limit := _judge_score_levels(candidate)) is not None]
        return min(limits, default=None)
    if isinstance(model, WrapperModel):
        return _judge_score_levels(model.wrapped)
    default = model.max_score_levels if isinstance(model, DecisionModel) else None
    return cast(DecisionModelProfile, model.profile).get('decision_max_score_levels', default)


def _model_supports_text_output(model: models.Model) -> bool:
    """Whether every model that may handle the request can produce the text judge's output shape."""
    if isinstance(model, FallbackModel):
        return all(_model_supports_text_output(candidate) for candidate in model.models)
    if isinstance(model, WrapperModel):
        return _model_supports_text_output(model.wrapped)
    return model.profile.get('supports_text_output', True)


async def _run_grading_agent(
    agent: Agent[None, GradingOutput],
    user_prompt: str | Sequence[str | UserContent],
    tags: Mapping[_SectionName, str],
    model: models.Model | models.KnownModelName | str | None,
    model_settings: ModelSettings | None,
    *,
    allow_reasonless: bool,
) -> _GradingResult:
    resolved_model = _resolve_judge_model(model)
    if not _model_supports_text_output(resolved_model):
        if not allow_reasonless:
            raise UserError(
                'This judge model cannot generate the reason required by the `judge_*` helpers. '
                'Use the `LLMJudge` evaluator to record a reasonless verdict.'
            )
        verdict = (
            await _non_text_judge_agent.run(
                user_prompt,
                model=resolved_model,
                model_settings=model_settings,
                output_type=_binary_grading_output_type(tags),
            )
        ).output.get('pass')
        if not isinstance(verdict, bool):
            raise ValueError(f'Judge returned an invalid verdict: {verdict!r}')
        return _GradingResult(reason=None, pass_=verdict, score=float(verdict))
    output = (await agent.run(user_prompt, model=resolved_model, model_settings=model_settings)).output
    return _GradingResult(reason=output.reason, pass_=output.pass_, score=output.score)


def _grading_output_with_reason(result: _GradingResult) -> GradingOutput:
    assert result.reason is not None
    return GradingOutput(reason=result.reason, pass_=result.pass_, score=result.score)


_JUDGE_REASON_INSTRUCTION = (
    '\nThe "reason" field must be a concise 1-2 sentence justification. '
    'Do not include your reasoning process, self-corrections, or re-checking in the reason. '
    'State only the final justification.'
)


_judge_output_agent = Agent(
    name='judge_output',
    system_prompt=dedent(
        """
        You are grading output according to a user-specified rubric. If the statement in the rubric is true, then the output passes the test. You respond with a JSON object with this structure: {reason: string, pass: boolean, score: number}

        Examples:

        <Output>Hello world</Output>
        <Rubric>Content contains a greeting</Rubric>
        {"reason": "the content contains the word 'Hello'", "pass": true, "score": 1.0}

        <Output>Avast ye swabs, repel the invaders!</Output>
        <Rubric>Does not speak like a pirate</Rubric>
        {"reason": "'avast ye' is a common pirate term", "pass": false, "score": 0.0}
        """
    )
    + _JUDGE_REASON_INSTRUCTION,
    output_type=GradingOutput,
)


async def _judge_output(
    output: Any,
    rubric: str,
    model: models.Model | models.KnownModelName | str | None = None,
    model_settings: ModelSettings | None = None,
    *,
    allow_reasonless: bool,
) -> _GradingResult:
    user_prompt, tags = _build_prompt(output=output, rubric=rubric)
    return await _run_grading_agent(
        _judge_output_agent, user_prompt, tags, model, model_settings, allow_reasonless=allow_reasonless
    )


async def judge_output(
    output: Any,
    rubric: str,
    model: models.Model | models.KnownModelName | str | None = None,
    model_settings: ModelSettings | None = None,
) -> GradingOutput:
    """Judge the output of a model based on a rubric.

    If the model is not specified, a default model is used. The default model starts as 'openai:gpt-5.2',
    but this can be changed using the `set_default_judge_model` function.
    """
    result = await _judge_output(output, rubric, model, model_settings, allow_reasonless=False)
    return _grading_output_with_reason(result)


_judge_input_output_agent = Agent(
    name='judge_input_output',
    system_prompt=dedent(
        """
        You are grading output according to a user-specified rubric. If the statement in the rubric is true for the provided input and output, then the output passes the test. You respond with a JSON object with this structure: {reason: string, pass: boolean, score: number}

        Examples:

        <Input>Hello world</Input>
        <Output>Hello</Output>
        <Rubric>Content contains a greeting word which is present in the input</Rubric>
        {"reason": "the content contains the word 'Hello'", "pass": true, "score": 1.0}

        <Input>Pirate</Input>
        <Output>Avast ye swabs, repel the invaders!</Output>
        <Rubric>Does not speak in the style described by the input</Rubric>
        {"reason": "'avast ye' is a common pirate term", "pass": false, "score": 0.0}
        """
    )
    + _JUDGE_REASON_INSTRUCTION,
    output_type=GradingOutput,
)


async def _judge_input_output(
    inputs: Any,
    output: Any,
    rubric: str,
    model: models.Model | models.KnownModelName | str | None = None,
    model_settings: ModelSettings | None = None,
    *,
    allow_reasonless: bool,
) -> _GradingResult:
    user_prompt, tags = _build_prompt(inputs=inputs, output=output, rubric=rubric)
    return await _run_grading_agent(
        _judge_input_output_agent, user_prompt, tags, model, model_settings, allow_reasonless=allow_reasonless
    )


async def judge_input_output(
    inputs: Any,
    output: Any,
    rubric: str,
    model: models.Model | models.KnownModelName | str | None = None,
    model_settings: ModelSettings | None = None,
) -> GradingOutput:
    """Judge the output of a model based on the inputs and a rubric.

    If the model is not specified, a default model is used. The default model starts as 'openai:gpt-5.2',
    but this can be changed using the `set_default_judge_model` function.
    """
    result = await _judge_input_output(inputs, output, rubric, model, model_settings, allow_reasonless=False)
    return _grading_output_with_reason(result)


_judge_input_output_expected_agent = Agent(
    name='judge_input_output_expected',
    system_prompt=dedent(
        """
        You are grading output according to a user-specified rubric. If the statement in the rubric is true for the provided input, expected output, and output, then the output passes the test. You respond with a JSON object with this structure: {reason: string, pass: boolean, score: number}

        Examples:

        <Input>What color is the sky?</Input>
        <Output>Cerulean</Output>
        <ExpectedOutput>Blue</ExpectedOutput>
        <Rubric>The output is consistent with the expected output but doesn't have to match exactly</Rubric>
        {"reason": "'Cerulean' is a shade of blue", "pass": true, "score": 1.0}

        <Input>How many legs does a spider have?</Input>
        <Output>Six</Output>
        <ExpectedOutput>8</ExpectedOutput>
        <Rubric>The output is factually consistent with the expected output</Rubric>
        {"reason": "Spiders have 8 legs", "pass": false, "score": 0.0}
        """
    )
    + _JUDGE_REASON_INSTRUCTION,
    output_type=GradingOutput,
)


async def _judge_input_output_expected(
    inputs: Any,
    output: Any,
    expected_output: Any,
    rubric: str,
    model: models.Model | models.KnownModelName | str | None = None,
    model_settings: ModelSettings | None = None,
    *,
    allow_reasonless: bool,
) -> _GradingResult:
    user_prompt, tags = _build_prompt(inputs=inputs, output=output, rubric=rubric, expected_output=expected_output)
    return await _run_grading_agent(
        _judge_input_output_expected_agent,
        user_prompt,
        tags,
        model,
        model_settings,
        allow_reasonless=allow_reasonless,
    )


async def judge_input_output_expected(
    inputs: Any,
    output: Any,
    expected_output: Any,
    rubric: str,
    model: models.Model | models.KnownModelName | str | None = None,
    model_settings: ModelSettings | None = None,
) -> GradingOutput:
    """Judge the output of a model based on the inputs and a rubric.

    If the model is not specified, a default model is used. The default model starts as 'openai:gpt-5.2',
    but this can be changed using the `set_default_judge_model` function.
    """
    result = await _judge_input_output_expected(
        inputs, output, expected_output, rubric, model, model_settings, allow_reasonless=False
    )
    return _grading_output_with_reason(result)


_judge_output_expected_agent = Agent(
    name='judge_output_expected',
    system_prompt=dedent(
        """
        You are grading output according to a user-specified rubric. If the statement in the rubric is true for the provided expected output and output, then the output passes the test. You respond with a JSON object with this structure: {reason: string, pass: boolean, score: number}

        Examples:

        <Output>Cerulean</Output>
        <ExpectedOutput>Blue</ExpectedOutput>
        <Rubric>The output should be a shade of the expected output color</Rubric>
        {"reason": "'Cerulean' is a shade of blue", "pass": true, "score": 1.0}

        <Output>Six</Output>
        <ExpectedOutput>8</ExpectedOutput>
        <Rubric>The output should be a number written in words which matches the number written in digits in the expected output</Rubric>
        {"reason": "The output is 'Six' which is a different number than 8", "pass": false, "score": 0.0}
        """
    )
    + _JUDGE_REASON_INSTRUCTION,
    output_type=GradingOutput,
)


async def _judge_output_expected(
    output: Any,
    expected_output: Any,
    rubric: str,
    model: models.Model | models.KnownModelName | str | None = None,
    model_settings: ModelSettings | None = None,
    *,
    allow_reasonless: bool,
) -> _GradingResult:
    user_prompt, tags = _build_prompt(output=output, rubric=rubric, expected_output=expected_output)
    return await _run_grading_agent(
        _judge_output_expected_agent, user_prompt, tags, model, model_settings, allow_reasonless=allow_reasonless
    )


async def judge_output_expected(
    output: Any,
    expected_output: Any,
    rubric: str,
    model: models.Model | models.KnownModelName | str | None = None,
    model_settings: ModelSettings | None = None,
) -> GradingOutput:
    """Judge the output of a model based on the expected output, output, and a rubric.

    If the model is not specified, a default model is used. The default model starts as 'openai:gpt-5.2',
    but this can be changed using the `set_default_judge_model` function.
    """
    result = await _judge_output_expected(
        output, expected_output, rubric, model, model_settings, allow_reasonless=False
    )
    return _grading_output_with_reason(result)


def set_default_judge_model(model: models.Model | models.KnownModelName | str) -> None:
    """Set the default model used for judging.

    This model is used if `None` is passed to the `model` argument of `judge_output` and `judge_input_output`.
    """
    global _default_model
    _default_model = model


def _is_byte_buffer(value: object) -> bool:
    """Whether `value` is binary data as bytes. A `memoryview` of any other format holds elements, not bytes."""
    if isinstance(value, (bytes, bytearray)):
        return True
    if not isinstance(value, memoryview):
        return False
    try:
        return value.format in ('B', 'c')
    except ValueError:  # A released `memoryview` raises on every attribute access.
        return False


def _stringify(value: Any) -> str:
    if isinstance(value, str):
        return value
    if _is_byte_buffer(value) and isinstance(value, memoryview):
        # A `memoryview` that holds bytes: `to_json` raises on it, and its `repr` is only an address.
        value = value.tobytes()
    try:
        # If the value can be serialized to JSON, use that.
        # If that behavior is undesirable, the user could manually call repr on the arguments to the judge_* functions
        return to_json(value).decode()
    except Exception:
        return repr(value)


_SECTION_NAMES = '|'.join(get_args(_SectionName))
_SECTION_TAG = re.compile(
    rf'<\s*(?:\\*/\s*(?:{_SECTION_NAMES})(?=[\s/>"\\]|$)|(?:{_SECTION_NAMES})\s*>)', re.IGNORECASE
)
"""A closing tag of a section, or an opening one without attributes, which is how the prompt writes them.

An element that only shares its name with a section, like HTML's `<input type="text">`, doesn't match. Any case does,
and so do backslashes before the `/`, which JSON allows, and a closing tag whose name ends the content.
"""
_NUMBERED_SECTION_NAME = re.compile(rf'(?:{_SECTION_NAMES})_([0-9]+)', re.IGNORECASE)


def _section_items(content: Any) -> list[str | UserContent]:
    """The content of a section as a list of strings or UserContent, handling different content types."""
    # A byte buffer is a `Sequence`, so it would otherwise become one item per byte.
    if _is_byte_buffer(content):
        return [_stringify(content)]
    items: Sequence[str | UserContent] = (  # pyright: ignore[reportUnknownVariableType]
        content if isinstance(content, Sequence) and not isinstance(content, str) else [content]
    )
    return [item if isinstance(item, (str, *MULTI_MODAL_CONTENT_TYPES)) else _stringify(item) for item in items]


def _text_file_texts(sections: Sequence[Sequence[str | UserContent]]) -> list[str]:
    """The text of each file in `sections` that an adapter inlines into the prompt as text, framed as it writes it.

    The judge has no model when it builds the prompt, so a file counts when any adapter inlines it: the widest rule,
    which is the Mistral one and includes every file any adapter inlines.
    """
    texts = (
        text_file_content(
            item,
            inlines_text_file=lambda file: (
                isinstance(file, BinaryContent)
                and (
                    is_text_like_media_type(file.media_type)
                    or (has_yaml_structured_suffix(file.media_type) and not file.is_image)
                )
            ),
        )
        for items in sections
        for item in items
    )
    return [text for text in texts if text is not None]


def _section_tag_suffix(sections: Sequence[Sequence[str | UserContent]], rubric: str | None) -> str:
    """The suffix for every section's tags, which is empty unless one of `sections` contains a section tag, in a string or a text file."""
    # Next to multimodal content, strings are separate parts, which a provider may join with nothing between them.
    multimodal = any(not isinstance(item, str) for items in sections for item in items)
    separators = ('\n', '') if multimodal else ('\n',)
    texts = [
        separator.join(item for item in items if isinstance(item, str))
        for items in sections
        for separator in separators
    ]
    texts.extend(_text_file_texts(sections))
    if not any(_SECTION_TAG.search(text) for text in texts):
        return ''
    used = set(_NUMBERED_SECTION_NAME.findall('\n'.join([*texts, str(rubric)])))
    number = 1
    while str(number) in used:
        number += 1
    return f'_{number}'


def _build_prompt(
    output: Any,
    rubric: str | None = None,
    inputs: Any | None = None,
    expected_output: Any | None = None,
) -> tuple[str | Sequence[str | UserContent], Mapping[_SectionName, str]]:
    """Build a prompt that includes input, output, expected output, and rubric.

    Sections are emitted in the same order the judge agents' system-prompt few-shot
    examples demonstrate — `Input → Output → ExpectedOutput → Rubric`, matching the
    `judge_input_output_expected` naming — so the runtime prompt matches the format the
    model was primed with and the rubric (the instruction) comes last, after all the
    context it applies to.

    A judge whose questions live on its output type rather than in the prompt passes no `rubric`,
    so the prompt carries only the material to judge.

    When the input, output or expected output contains a section tag, in a string or a text file, every section's tags get the
    first number not used in any of them or in the rubric, as in `<Output_1>`. So the content goes in as
    written, in tags it can't contain. The rubric doesn't trigger this and goes in as written too, so
    once the tags are numbered, a rubric that names a section by its tag, such as `<Output>`, refers
    to whatever in the content uses that tag.

    Returns the prompt along with the opening tag of each section it carries by section name, so that
    a judge which has to put its question in a field description can name what it was actually given.
    """
    contents: dict[_SectionName, object] = {'Input': inputs, 'Output': output, 'ExpectedOutput': expected_output}
    sections: dict[_SectionName, list[str | UserContent]] = {
        name: _section_items(content) for name, content in contents.items() if name == 'Output' or content is not None
    }
    suffix = _section_tag_suffix(list(sections.values()), rubric)
    if rubric is not None:
        sections['Rubric'] = _section_items(rubric)

    prompt: list[str | UserContent] = []
    for name, items in sections.items():
        prompt.extend([f'<{name}{suffix}>', *items, f'</{name}{suffix}>'])
    tags: dict[_SectionName, str] = {name: f'<{name}{suffix}>' for name in sections}
    if all(isinstance(item, str) for item in prompt):
        return '\n'.join(prompt), tags  # type: ignore[arg-type]
    return prompt, tags


_judge_questions_agent = Agent(name='judge_questions')


@dataclass(frozen=True)
class JudgeAnswer:
    """The judge's answer to one question from [`judge_questions`][pydantic_evals.evaluators.llm_as_a_judge.judge_questions]."""

    value: object
    """The answer, as the question's field validated it, so an `Enum` field's answer is an `Enum` member."""

    confidence: float | None = None
    """How sure the judge is of the answer, from 0 to 1, or `None` when the judge reports no confidence.

    A [decision model](https://pydantic.dev/docs/ai/models/decision/), such as TypeSafe's Jev, reports one per
    question in `provider_details['confidence']`.
    """


def _question_fields(questions: type[object] | Mapping[str, str]) -> dict[str, str]:
    """Each question, mapped to the name it is asked under, refusing questions that name no measure.

    `StructuredJudge` calls this at construction and `judge_questions` before its request, so both refuse the same
    questions with the same error. A rubric is asked under its key, and a field as `_model_fields` says.
    """
    if isinstance(questions, Mapping):
        fields = {name: name for name in questions}
    elif not is_model_like(questions):
        raise ValueError(
            'A class passed as `questions` must be a Pydantic model, dataclass or `TypedDict` whose fields are the '
            'questions'
        )
    elif issubclass(questions, RootModel):
        # A root model has one unnamed value, so there is no question to name a measure after.
        raise ValueError('`questions` must be a model with named fields, not a `RootModel`')
    else:
        fields = _model_fields(questions)
    if not fields:
        raise ValueError('`questions` must contain at least one question')
    return fields


def _model_fields(questions: type[object]) -> dict[str, str]:
    """Each field of a model-like type, mapped to the name it is asked under.

    A model, a dataclass and a `TypedDict` all answer with an object of named fields, but only Pydantic's own
    classes record an alias, so the rest are asked under the names they were written with. A Pydantic field is
    asked under the name its JSON schema gives it: its validation alias, else its alias, and for an
    `AliasChoices` the first choice that is a single name. A field with no such name, such as one validated from
    an `AliasPath`, is asked under its own name.
    """
    if issubclass(questions, BaseModel) or is_pydantic_dataclass(questions):
        return {name: _schema_name(name, field) for name, field in questions.__pydantic_fields__.items()}
    if is_dataclass(questions):
        return {field.name: field.name for field in dataclass_fields(questions)}
    return {name: name for name in questions.__annotations__}


def _schema_name(name: str, field: FieldInfo) -> str:
    """The property a Pydantic field's JSON schema names it by, the name its answer and confidence come back under."""
    alias = field.validation_alias or field.alias
    if isinstance(alias, AliasChoices):
        alias = next(
            (path[0] for path in alias.convert_to_aliases() if len(path) == 1 and isinstance(path[0], str)),
            None,
        )
    return alias if isinstance(alias, str) else name


def _answer_confidence(response: ModelResponse) -> Mapping[str, float]:
    """The confidence a decision model reports for each question, keyed by the name it was asked under."""
    return (response.provider_details or {}).get('confidence') or {}


def _refuse_invalid_verdicts(rubrics: Mapping[str, str], values: Mapping[str, object]) -> None:
    """Refuse a rubric answered with anything but a `bool`.

    A rubric is a yes-or-no question, and not every model is held to the schema it was given. A `'false'` that got
    through would be recorded as a label rather than as the assertion the rubric asked for.
    """
    for name in rubrics:
        if not isinstance(values[name], bool):
            raise ValueError(f'Judge returned an invalid verdict for {name!r}: {values[name]!r}')


async def judge_questions(
    output: Any,
    questions: type[object] | Mapping[str, str],
    inputs: Any | None = None,
    expected_output: Any | None = None,
    model: models.Model | models.KnownModelName | str | None = None,
    model_settings: ModelSettings | None = None,
) -> dict[str, JudgeAnswer]:
    """Answer several questions about one output in a single model request.

    The questions go on the output type rather than into the prompt, which carries only the material to
    judge, so that a judge which takes its questions from the type can tell them apart. See
    [`StructuredJudge`][pydantic_evals.evaluators.StructuredJudge] for the evaluator built on this.

    Args:
        output: The output being judged.
        questions: A Pydantic model, dataclass or `TypedDict` whose fields are the questions, or a mapping of
            question name to a rubric answered with a yes or a no.
        inputs: Optional inputs to show alongside the output.
        expected_output: Optional expected output to show alongside the output.
        model: The model to use. If not specified, the default judge model is used.
        model_settings: Optional model settings.

    Returns:
        The answers keyed by question name, in the order the questions were declared, each with the
        confidence the judge reported for it.

    Raises:
        ValueError: Before any request, if `questions` is empty, a `RootModel`, or a class that is not a model,
            dataclass or `TypedDict`; after it, if a rubric is answered with anything but a yes or a no.
    """
    fields = _question_fields(questions)
    user_prompt, tags = _build_prompt(output=output, inputs=inputs, expected_output=expected_output)
    # The framing that applies to every question goes in the instructions rather than the prompt,
    # which carries only what is being judged.
    instructions = f'Answer each question about {tags["Output"]}{_context_clause(tags)}.'
    output_type: type[object]
    if isinstance(questions, Mapping):
        # One yes/no question per rubric. The rubrics live in the field descriptions rather than in a `<Rubric>`
        # section of the prompt, because that is the only place a judge can tell them apart: a judge that takes its
        # questions from the output type, like TypeSafe's Jev, reads everything in the prompt as material to judge.
        output_type = StructuredDict(
            {
                'type': 'object',
                'properties': {
                    name: {'type': 'boolean', 'description': f'Is this statement true? {rubric}'}
                    for name, rubric in questions.items()
                },
                'required': list(questions),
                'additionalProperties': False,
            },
            name='Grading',
            description='Judge an output against each rubric.',
        )
    else:
        output_type = questions
    result = await _judge_questions_agent.run(
        user_prompt,
        model=_resolve_judge_model(model),
        model_settings=model_settings,
        instructions=instructions,
        output_type=output_type,
    )
    confidence = _answer_confidence(result.response)
    # Read the validated answer field by field rather than dumping it: the dump is the model's
    # serialization, which a computed field, an alias or a custom `@model_serializer` can add to,
    # rename or replace, and none of that is what the judge was asked.
    values: dict[str, object]
    if is_str_dict(result.output):
        # Rubrics answer with a `dict`, and so does a `TypedDict`, which leaves out a key that is not required and
        # was not answered.
        values = {name: result.output.get(name) for name in fields}
    else:
        values = {name: getattr(result.output, name) for name in fields}
    if isinstance(questions, Mapping):
        _refuse_invalid_verdicts(questions, values)
    return {name: JudgeAnswer(values[name], confidence.get(asked_as)) for name, asked_as in fields.items()}


class GEvalOutput(BaseModel):
    """The output of a G-Eval grading operation.

    G-Eval asks the judge to emit a short chain-of-thought `reason` followed by an
    integer `score` in a user-specified range (see [`judge_g_eval`][pydantic_evals.evaluators.llm_as_a_judge.judge_g_eval]).
    """

    reason: str
    score: int


@dataclass(frozen=True)
class _GEvalResult:
    reason: str | None
    score: int


def _g_eval_output_type(score_range: tuple[int, int], *, rubric: bool) -> type[JsonSchemaValue]:
    """A normalized integer rubric for a judge that cannot write the reasoning trace.

    With `rubric=False`, the levels are left unmarked, which a decision model asks as a pick-one: for a range with
    more levels than the judge can score as a rubric.
    """
    minimum, maximum = score_range
    levels: list[dict[str, int | str]] = []
    for score in range(minimum, maximum + 1):
        if score == minimum:
            description = f'{score}: the worst score according to the evaluation criteria.'
        elif score == maximum:
            description = f'{score}: the best score according to the evaluation criteria.'
        else:
            description = f'{score}: an intermediate score between the worst and best.'
        levels.append({'const': score - minimum, 'description': description})
    score_schema: JsonSchemaValue = {
        'description': 'What score does the output earn according to the criteria and evaluation steps?',
        'anyOf': levels,
    }
    if rubric:
        # The bounds mark the levels as an ordered rubric rather than a pick-one.
        score_schema |= {'minimum': 0, 'maximum': maximum - minimum}
    return StructuredDict(
        {
            'type': 'object',
            'properties': {'score': score_schema},
            'required': ['score'],
            'additionalProperties': False,
        },
        name='GEvalScore',
        description='Grade the output using the evaluation criteria and steps.',
    )


_judge_g_eval_agent = Agent(
    name='judge_g_eval',
    system_prompt=dedent(
        """
        You are a rigorous evaluator scoring LLM outputs using the G-Eval framework.

        Follow the evaluation steps exactly, then return a JSON object with this structure:
        {"reason": string, "score": integer}

        - `reason`: a concise chain-of-thought summary of how you applied the evaluation steps.
        - `score`: a single integer within the score range specified in the prompt.

        Do not include any other keys or prose outside the JSON object.
        """
    ),
    output_type=GEvalOutput,
)


async def _judge_g_eval(
    output: Any,
    criteria: str,
    evaluation_steps: Sequence[str],
    score_range: tuple[int, int] = (1, 5),
    inputs: Any | None = None,
    model: models.Model | models.KnownModelName | str | None = None,
    model_settings: ModelSettings | None = None,
    *,
    allow_reasonless: bool,
) -> _GEvalResult:
    if score_range[0] >= score_range[1]:
        raise ValueError(f'`score_range` must satisfy min < max, got {score_range!r}')
    if not evaluation_steps:
        raise ValueError('`evaluation_steps` must contain at least one step')

    numbered_steps = '\n'.join(f'{i}. {step}' for i, step in enumerate(evaluation_steps, start=1))
    rubric = '\n'.join(
        [
            f'Evaluation criteria: {criteria}',
            '',
            'Evaluation steps (apply each step in order):',
            numbered_steps,
            '',
            f'Produce a single integer score between {score_range[0]} and {score_range[1]} inclusive,',
            f'where {score_range[0]} is the worst and {score_range[1]} is the best according to the criteria.',
        ]
    )
    user_prompt, _ = _build_prompt(output=output, rubric=rubric, inputs=inputs)
    resolved_model = _resolve_judge_model(model)
    if not _model_supports_text_output(resolved_model):
        if not allow_reasonless:
            raise UserError(
                'This judge model cannot generate the reason required by `judge_g_eval`. '
                'Use the `GEval` evaluator to record a reasonless score.'
            )
        score_levels = score_range[1] - score_range[0] + 1
        if score_levels > _MAX_G_EVAL_SCORE_LEVELS:
            raise UserError(
                f'`score_range` can contain at most {_MAX_G_EVAL_SCORE_LEVELS} levels for a judge that does not '
                f'support text output; got {score_levels} in {score_range!r}.'
            )
        normalized = (
            await _non_text_judge_agent.run(
                user_prompt,
                model=resolved_model,
                model_settings=model_settings,
                # A range with more levels than the judge scores as a rubric is asked as a pick-one, as it was
                # before rubrics were marked, rather than refused.
                output_type=_g_eval_output_type(
                    score_range, rubric=(limit := _judge_score_levels(resolved_model)) is None or score_levels <= limit
                ),
            )
        ).output.get('score')
        if not isinstance(normalized, int) or isinstance(normalized, bool):
            raise ValueError(f'Judge returned an invalid score: {normalized!r}')
        result = _GEvalResult(reason=None, score=normalized + score_range[0])
    else:
        output = (
            await _judge_g_eval_agent.run(user_prompt, model=resolved_model, model_settings=model_settings)
        ).output
        result = _GEvalResult(reason=output.reason, score=output.score)
    if not score_range[0] <= result.score <= score_range[1]:
        raise ValueError(f'Judge returned score {result.score}, outside the requested `score_range` {score_range!r}')
    return result


async def judge_g_eval(
    output: Any,
    criteria: str,
    evaluation_steps: Sequence[str],
    score_range: tuple[int, int] = (1, 5),
    inputs: Any | None = None,
    model: models.Model | models.KnownModelName | str | None = None,
    model_settings: ModelSettings | None = None,
) -> GEvalOutput:
    """Judge an output using a G-Eval style chain-of-thought prompt.

    This is a simplified implementation of G-Eval (Liu et al., 2023, "G-Eval: NLG Evaluation using
    GPT-4 with Better Human Alignment"). The original paper computes an expectation over the
    distribution of score tokens using log-probs. We skip that step and simply ask the model for
    a direct integer score. This keeps the evaluator provider-agnostic at the cost of some
    correlation with human judgments.

    Args:
        output: The output being evaluated.
        criteria: The aspect being evaluated (e.g. "coherence", "fluency").
        evaluation_steps: Explicit chain-of-thought steps the judge should follow.
        score_range: Inclusive `(min, max)` integer score range.
        inputs: Optional inputs/context to show alongside the output.
        model: The model to use. If not specified, the default judge model is used.
        model_settings: Optional model settings.

    Returns:
        A [`GEvalOutput`][pydantic_evals.evaluators.llm_as_a_judge.GEvalOutput] containing
        the judge's reasoning and integer score.

    Raises:
        UserError: If the judge cannot generate the required reason.
        ValueError: If `score_range` is invalid, `evaluation_steps` is empty, or the judge
            returns a score outside the range.
    """
    result = await _judge_g_eval(
        output,
        criteria,
        evaluation_steps,
        score_range,
        inputs,
        model,
        model_settings,
        allow_reasonless=False,
    )
    assert result.reason is not None
    return GEvalOutput(reason=result.reason, score=result.score)
