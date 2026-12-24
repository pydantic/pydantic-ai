"""Fast browser driver backed by a decision model for `CDPBrowser`.

The main agent calls `browser_drive(goal, url=...)` with a high-level goal. Each step takes a compact DOM
snapshot via `_driver.js`, asks the decision model to pick one action from the available controls
(`Choices`), and executes it over CDP. Only two narrow sub-tasks call a language model: writing text
into an input field, and breaking close ties when the decision model is split between candidates.
"""

from __future__ import annotations

import math
from collections.abc import Generator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any, TypeVar

import anyio
from opentelemetry import context as otel_context
from pydantic import BaseModel

from pydantic_ai import Agent, AgentRunResult, Choices, RunContext, StructuredContent
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.exceptions import ModelAPIError, UnexpectedModelBehavior, UsageLimitExceeded
from pydantic_ai.settings import ModelSettings, merge_model_settings
from pydantic_ai_harness._inherited_settings import inherited_run_settings
from pydantic_ai_harness._models import host_instrumentation, is_request_response_model
from pydantic_ai_harness._standalone_toolset import recording_ctx
from pydantic_ai_harness._typeguards import is_str_keyed_dict
from pydantic_ai_harness._usage import has_request_room, limits_before_parent_request, run_with_count_tokens_fallback
from pydantic_ai_harness.cdp_browser._client import CLOSED_ERRORS, CDPClient, CDPError, CDPSession
from pydantic_ai_harness.cdp_browser._driver_actions import (
    ClickAction,
    ConsentResult,
    DoneAction,
    Element,
    LocateResult,
    OpResult,
    Option,
    PageText,
    ReportStatus,
    ScrollAction,
    SelectAction,
    Snapshot,
    Step,
    StuckAction,
    SubmitAction,
    TextEntry,
    TypeAction,
    build_choices,
    describe_element,
    element_name,
    extract_probabilities,
    format_report,
    page_fingerprint,
    step_signature,
    tiebreak_candidates,
)
from pydantic_ai_harness.cdp_browser._driver_config import (
    DIALOG_INSTRUCTIONS,
    DRIVER_INSTRUCTIONS,
    TEXT_INSTRUCTIONS,
    TIEBREAK_INSTRUCTIONS,
    CDPDriver,
    DriverModel,
)

DRIVER_JS = Path(__file__).with_name('_driver.js').read_text(encoding='utf-8')

REQUEST_TIMEOUT_SECONDS = 30.0
OP_TIMEOUT_SECONDS = 10.0
INPUT_TIMEOUT_SECONDS = 10.0
DIALOG_DECISION_SECONDS = 8.0
MAX_DIALOG_DECISIONS = 5
SETTLE_TIMEOUT_SECONDS = 2.5
SETTLE_POLL_SECONDS = 0.15
STOP_LOADING_SECONDS = 2.0
NAV_LOAD_TIMEOUT_SECONDS = 10.0
CONSENT_PAUSE_SECONDS = 0.25
REPEAT_LIMIT = 3

MODEL_ERRORS = (ModelAPIError, UnexpectedModelBehavior, UsageLimitExceeded)
"""What a nested driver model run can fail with; the drive reports it instead of failing the outer run.

A `UserError`, such as an unknown model name, is a mistake in the code and propagates.
"""

BROWSER_ERRORS = (CDPError, TimeoutError, *CLOSED_ERRORS)
"""What talking to the tab can fail with; the drive reports it instead of failing the outer run."""


def _page_state(value: dict[str, object]) -> StructuredContent:
    """The page and goal for a language model, framed as data in `<page_state>` so page text can't close the frame."""
    return StructuredContent(
        value=value, tag='page_state', format='json', description='The goal and the web page it is pursued on.'
    )


_AnswerT = TypeVar('_AnswerT', bound=BaseModel)
_OutputT = TypeVar('_OutputT')


class _StepFailed(Exception):
    """A step that could not be carried out on the page, reported to the decision model in the history."""

    def __init__(self, summary: str, detail: str) -> None:
        super().__init__(detail)
        self.summary = summary
        self.detail = detail


class _StandaloneCDPBrowser(AbstractCapability[Any]):
    """Stands in as the capability a directly registered toolset's drive span is recorded for, as no capability contributed it."""

    telemetry_namespace = 'cdp_browser'


_STANDALONE_CDP_BROWSER = _StandaloneCDPBrowser()

DRIVER_WORLD = 'pydantic_ai_driver'
"""The isolated JavaScript world the driver's script runs in, out of the page's reach."""


class PageDriver:
    """Runs one `browser_drive` session against a live `CDPSession`."""

    def __init__(
        self,
        *,
        config: CDPDriver,
        tab: CDPSession,
        client: CDPClient,
        ctx: RunContext[object],
        goal: str,
    ) -> None:
        self.config = config
        self.tab = tab
        self.client = client
        self.ctx = ctx
        self.goal = goal
        self._history: list[str] = []
        self._context_id: int | None = None
        self._last_step: tuple[str, str] | None = None
        self._repeats = 0
        self._instrument = host_instrumentation(ctx)
        self._trace_context = otel_context.get_current()
        self._waiting: anyio.CancelScope | None = None
        self._dialog_decisions = 0
        self._dialog_error: Exception | None = None

    def _text_model(self) -> DriverModel | None:
        if self.config.text_model is not None:
            return self.config.text_model
        return self.ctx.model if is_request_response_model(self.ctx.model) else None

    def _tiebreak_model(self) -> DriverModel | None:
        if self.config.tiebreak_model is not None:
            return self.config.tiebreak_model
        return self._text_model()

    async def _run_nested(
        self, agent: Agent[None, _OutputT], prompt: str | list[StructuredContent]
    ) -> AgentRunResult[_OutputT]:
        """Run a nested model on the run's usage, keeping the request the outer model needs to read the report.

        `has_request_room` is checked before each nested run, so the drive stops with a partial report instead of
        a nested `UsageLimitExceeded` aborting it. A model that can't count tokens runs without
        `count_tokens_before_request`, as other harness nested runs do.
        """
        return await run_with_count_tokens_fallback(
            lambda limits: agent.run(prompt, usage=self.ctx.usage, usage_limits=limits),
            limits_before_parent_request(self.ctx.usage_limits),
            self.ctx.usage,
        )

    def _settings_for(self, model: DriverModel) -> ModelSettings:
        """A `REQUEST_TIMEOUT_SECONDS` timeout, so a hung request can't hold the tab for a provider's default.

        Reusing the run's own model also inherits its data-handling settings (such as not storing), but not its
        output, tool, reasoning or timeout settings, which belong to the outer run.
        """
        timeout: ModelSettings = {'timeout': REQUEST_TIMEOUT_SECONDS}
        if model is not self.ctx.model:
            return timeout
        return merge_model_settings(timeout, inherited_run_settings(self.ctx.model_settings)) or timeout

    async def handle_dialog(self, session_id: str, params: dict[str, object]) -> None:
        """Answer a JS dialog opened during `browser_drive`: accept an `alert`, ask the model about the rest.

        Chrome delivers the dialog on its event loop, outside the drive's task, so the drive's trace context is
        attached here for the dialog model's run. The dialog is answered whatever happens, since an open dialog holds
        the command that opened it; an error from the decision is kept and raised from the drive after the step.
        """
        dialog_type = str(params.get('type', ''))
        message = str(params.get('message', ''))
        accept = dialog_type in ('alert', 'beforeunload')
        token = otel_context.attach(self._trace_context)
        try:
            if dialog_type in ('confirm', 'beforeunload'):
                accept = await self._decide_dialog(dialog_type, message)
        except Exception as exc:
            self._dialog_error = exc
        finally:
            otel_context.detach(token)
            await self.client.send('Page.handleJavaScriptDialog', {'accept': accept}, session_id)

    async def _decide_dialog(self, dialog_type: str, message: str) -> bool:
        """Ask the decision model; without it, leave a page that asks to be left and stay on any other.

        The command that opened the dialog, an input event, a driver op or a navigation, is held until it is answered,
        so its deadline is paused while the model decides and resumes with the time it had left. Each decision is
        bounded by `DIALOG_DECISION_SECONDS`, and a drive asks about at most `MAX_DIALOG_DECISIONS` dialogs, so a page
        opening them in a loop cannot hold the tab.
        """
        fallback = dialog_type == 'beforeunload'
        if self._dialog_decisions >= MAX_DIALOG_DECISIONS or not has_request_room(self.ctx):
            return fallback
        self._dialog_decisions += 1
        agent: Agent[None, bool] = Agent(
            self.config.model,
            name='cdp_driver_dialog',
            output_type=bool,
            retries=0,
            instructions=DIALOG_INSTRUCTIONS,
            model_settings=self._settings_for(self.config.model),
        )
        agent.instrument = self._instrument
        state = StructuredContent(
            value={'goal': self.goal, 'dialog_type': dialog_type, 'message': message, 'history': self._history[-5:]}
        )
        # With no command waiting, a fresh scope stands in: pausing it changes nothing.
        waiting = self._waiting or anyio.CancelScope()
        remaining = waiting.deadline - anyio.current_time()
        waiting.deadline = math.inf
        try:
            with anyio.move_on_after(DIALOG_DECISION_SECONDS):
                return (await self._run_nested(agent, [state])).output
        except MODEL_ERRORS:
            pass
        finally:
            waiting.deadline = anyio.current_time() + remaining
        return fallback

    async def _resolve_context_id(self) -> int:
        """Create an isolated JS world on the main frame so page scripts cannot see `_driver.js`."""
        tree = await self.tab.send('Page.getFrameTree')
        frame_tree = tree.get('frameTree')
        frame = frame_tree.get('frame') if is_str_keyed_dict(frame_tree) else None
        frame_id = frame.get('id') if is_str_keyed_dict(frame) else None
        if not isinstance(frame_id, str):
            raise CDPError(f'Could not resolve main frame id: {tree!r}')
        world = await self.tab.send('Page.createIsolatedWorld', {'frameId': frame_id, 'worldName': DRIVER_WORLD})
        ctx_id = world.get('executionContextId')
        if not isinstance(ctx_id, int):
            raise CDPError(f'Could not create isolated world: {world!r}')
        return ctx_id

    async def _call_function(self, op: str, arg: int | None, value: str | None) -> dict[str, object]:
        if self._context_id is None:
            self._context_id = await self._resolve_context_id()
        return await self.tab.send(
            'Runtime.callFunctionOn',
            {
                'executionContextId': self._context_id,
                'functionDeclaration': DRIVER_JS,
                'arguments': [{'value': op}, {'value': arg}, {'value': value}],
                'returnByValue': True,
            },
        )

    @contextmanager
    def _deadline(self, seconds: float) -> Generator[anyio.CancelScope]:
        """A deadline for one command to the page, which a dialog the command opens pauses while it is decided.

        A page can open a dialog from an input event or from a driver op (a `select` firing `onchange`, a `focus()`),
        and Chrome holds that command until the dialog is answered.
        """
        with anyio.CancelScope(deadline=anyio.current_time() + seconds) as scope:
            self._waiting = scope
            try:
                yield scope
            finally:
                self._waiting = None

    async def _call_js(
        self, op: str, answer: type[_AnswerT], arg: int | None = None, value: str | None = None
    ) -> _AnswerT:
        """Run one `_driver.js` op in the isolated world and validate its answer."""
        with self._deadline(OP_TIMEOUT_SECONDS) as scope:
            try:
                call_res = await self._call_function(op, arg, value)
            except CDPError:
                # A navigation destroys the isolated world, so retry once in a fresh one.
                self._context_id = None
                call_res = await self._call_function(op, arg, value)
        if scope.cancelled_caught:
            # The renderer is still busy with the page's script or this op; stop it so the tab answers again.
            await self.tab.stop_script(OP_TIMEOUT_SECONDS)
            raise TimeoutError(
                f'Driver JS op {op!r} did not answer within {OP_TIMEOUT_SECONDS:g}s, so the page script was stopped'
            )
        if 'exceptionDetails' in call_res:
            raise CDPError(f'Driver JS error in {op!r}: {call_res["exceptionDetails"]!r}')
        result_obj = call_res.get('result')
        raw_value = result_obj.get('value') if is_str_keyed_dict(result_obj) else None
        return answer.model_validate(raw_value if is_str_keyed_dict(raw_value) else {})

    async def _page_text(self) -> PageText:
        try:
            # One character over the cap, so the report can tell the text was cut.
            return await self._call_js('text', PageText, arg=self.config.max_page_chars + 1)
        except BROWSER_ERRORS:
            return PageText()

    async def _settle(self) -> Snapshot:
        """Snapshot the page once it is quiet, or stop it loading once `SETTLE_TIMEOUT_SECONDS` have passed."""
        deadline = anyio.current_time() + SETTLE_TIMEOUT_SECONDS
        snap = await self._call_js('snapshot', Snapshot)
        while not snap.settled and anyio.current_time() < deadline:
            await anyio.sleep(SETTLE_POLL_SECONDS)
            snap = await self._call_js('snapshot', Snapshot)
        if snap.still_loading:
            with anyio.move_on_after(STOP_LOADING_SECONDS), suppress(CDPError, *CLOSED_ERRORS):
                await self.tab.send('Page.stopLoading')
            snap = await self._call_js('snapshot', Snapshot)
        return snap

    async def _navigate(self, url: str) -> None:
        event = self.tab.wait_for_event('Page.loadEventFired')
        committed = False
        try:
            # Under `_deadline`, so a `beforeunload` dialog the old page raises pauses it while it is decided.
            with self._deadline(NAV_LOAD_TIMEOUT_SECONDS) as scope:
                result = await self.tab.send('Page.navigate', {'url': url})
                # A refused or unreachable page is an answer, not a protocol error.
                if error := result.get('errorText'):
                    raise CDPError(f'Navigation to {url} failed: {error}')
                committed = True
                # A page that commits but never finishes loading is still driven, from what has loaded.
                await event
        finally:
            event.cancel()
        self._context_id = None
        if scope.cancelled_caught and not committed:
            raise CDPError(f'Navigation to {url} did not start within {NAV_LOAD_TIMEOUT_SECONDS:g}s')

    async def _input(self, method: str, params: dict[str, object]) -> None:
        """Send one input event, which Chrome answers only once the page has handled it.

        A page whose handler never returns would hold the tab, and `browser_drive`, forever, so the page script is
        stopped after `INPUT_TIMEOUT_SECONDS`, as `browser_cdp` does.
        """
        with self._deadline(INPUT_TIMEOUT_SECONDS) as scope:
            await self.tab.send(method, params)
        if scope.cancelled_caught:
            await self.tab.stop_script(OP_TIMEOUT_SECONDS)
            raise CDPError(f'{method} did not answer within {INPUT_TIMEOUT_SECONDS:g}s, so the page script was stopped')

    async def _click_point(self, x: float, y: float) -> None:
        await self._input('Input.dispatchMouseEvent', {'type': 'mouseMoved', 'x': x, 'y': y})
        for kind in ('mousePressed', 'mouseReleased'):
            await self._input(
                'Input.dispatchMouseEvent', {'type': kind, 'x': x, 'y': y, 'button': 'left', 'clickCount': 1}
            )

    async def _press_enter(self) -> None:
        await self._input('Input.dispatchKeyEvent', {'type': 'keyDown', 'key': 'Enter', 'text': '\r'})
        await self._input('Input.dispatchKeyEvent', {'type': 'keyUp', 'key': 'Enter'})

    async def _click_element(self, el: Element, failed: str) -> None:
        """Click the middle of an element, dismissing a cookie banner first when one covers it."""
        hit = await self._call_js('locate', LocateResult, arg=el.id)
        if hit.error == 'covered' and hit.consent:
            consent = await self._call_js('consent', ConsentResult)
            if consent.x is not None and consent.y is not None:
                await self._click_point(consent.x, consent.y)
                self._history.append(f'Dismissed cookie banner ({consent.label or "button"})')
                await anyio.sleep(CONSENT_PAUSE_SECONDS)
                hit = await self._call_js('locate', LocateResult, arg=el.id)
        if hit.error or hit.x is None or hit.y is None:
            raise _StepFailed(failed, hit.detail or hit.error or 'could not locate the control')
        await self._click_point(hit.x, hit.y)

    async def _pick_action(self, snapshot: Snapshot) -> tuple[Step | DoneAction | StuckAction, str | None]:
        descriptions, elements, actions = build_choices(snapshot)
        # The choices name elements by number only; what the page says about them is in the framed page state.
        choice_type = Choices(descriptions, name='browser_action', description='Pick the next browser action.')
        agent: Agent[None, str] = Agent(
            self.config.model,
            name='cdp_driver',
            output_type=choice_type,
            retries=0,
            instructions=DRIVER_INSTRUCTIONS,
            model_settings=self._settings_for(self.config.model),
        )
        agent.instrument = self._instrument
        state = _page_state(
            {
                'goal': self.goal,
                'url': snapshot.url,
                'title': snapshot.title,
                'text': snapshot.text,
                'elements': elements,
                'history': self._history[-10:],
            }
        )
        result = await self._run_nested(agent, [state])
        picked = result.output
        candidates = tiebreak_candidates(
            picked,
            extract_probabilities(result.response.provider_details),
            below=self.config.tiebreak_below,
            margin=self.config.tiebreak_margin,
        )
        tiebreak_model = self._tiebreak_model()
        if candidates and tiebreak_model is not None and has_request_room(self.ctx):
            tiebroken = await self._tiebreak(tiebreak_model, snapshot, descriptions, elements, actions, candidates)
            if tiebroken in actions:
                return actions[tiebroken], 'tiebreak'
        return actions[picked], None

    async def _tiebreak(
        self,
        model: DriverModel,
        snapshot: Snapshot,
        descriptions: dict[str, str],
        elements: dict[str, str],
        actions: dict[str, Step | DoneAction | StuckAction],
        candidates: list[str],
    ) -> str | None:
        narrowed = {key: descriptions[key] for key in candidates}
        named = {element_name(actions[key]) for key in candidates}
        choice_type = Choices(narrowed, name='browser_action', description='Pick the best action.')
        agent: Agent[None, str] = Agent(
            model,
            name='cdp_driver_tiebreak',
            output_type=choice_type,
            retries=2,
            instructions=TIEBREAK_INSTRUCTIONS,
            model_settings=self._settings_for(model),
        )
        agent.instrument = self._instrument
        state = _page_state(
            {
                'goal': self.goal,
                'url': snapshot.url,
                'title': snapshot.title,
                'text': snapshot.text[:4000],
                'elements': {name: details for name, details in elements.items() if name in named},
                'history': self._history[-10:],
                'options': narrowed,
            }
        )
        try:
            result = await self._run_nested(agent, [state])
        except MODEL_ERRORS:
            # Fall back to the decision model's top choice instead of aborting the whole drive.
            return None
        return result.output

    async def _write_text(self, snapshot: Snapshot, el: Element, failed: str) -> TextEntry:
        model = self._text_model()
        # Only a run whose own model is not request-response, such as a realtime session, has none to fall back on.
        if model is None:
            raise _StepFailed(failed, 'no language model available to compose text')
        if not has_request_room(self.ctx):
            raise _StepFailed(failed, 'the run has no request budget left to compose text')
        agent: Agent[None, TextEntry] = Agent(
            model,
            name='cdp_driver_text',
            output_type=TextEntry,
            retries=2,
            instructions=TEXT_INSTRUCTIONS,
            model_settings=self._settings_for(model),
        )
        agent.instrument = self._instrument
        state = _page_state(
            {
                'goal': self.goal,
                'field': describe_element(el),
                'url': snapshot.url,
                'title': snapshot.title,
                'text': snapshot.text[:3000],
                'history': self._history[-10:],
            }
        )
        result = await self._run_nested(agent, [state])
        return result.output

    async def _type(self, el: Element, snapshot: Snapshot) -> str:
        failed = f'Type into "{el.label}" failed'
        entry = await self._write_text(snapshot, el, failed)
        await self._click_element(el, failed)
        prep = await self._call_js('prepare', OpResult, arg=el.id)
        if prep.error:
            raise _StepFailed(failed, prep.detail or prep.error)
        await self._input('Input.dispatchKeyEvent', {'type': 'keyDown', 'key': 'Backspace'})
        await self._input('Input.dispatchKeyEvent', {'type': 'keyUp', 'key': 'Backspace'})
        await self._input('Input.insertText', {'text': entry.text})
        if entry.press_enter:
            await self._press_enter()
        shown = '(hidden)' if el.secret else repr(entry.text)
        suffix = ' + Enter' if entry.press_enter else ''
        return f'Typed {shown} into "{el.label}"{suffix}'

    async def _select(self, el: Element, opt: Option) -> str:
        res = await self._call_js('select', OpResult, arg=el.id, value=opt.value)
        if res.error:
            raise _StepFailed(f'Select "{opt.label}" failed', res.detail or res.error)
        return f'Selected "{opt.label}" in "{el.label}"'

    async def _execute(self, step: Step, snapshot: Snapshot) -> str:
        """Carry out one step and describe it, or raise `_StepFailed`."""
        match step:
            case ClickAction(element=el):
                await self._click_element(el, f'Click "{el.label}" failed')
                return f'Clicked {el.role} "{el.label}"'
            case TypeAction(element=el):
                return await self._type(el, snapshot)
            case SelectAction(element=el, option=opt):
                return await self._select(el, opt)
            case SubmitAction():
                await self._press_enter()
                return 'Pressed Enter'
            case _:
                await self._call_js('scroll', OpResult, arg=step.direction)
                return 'Scrolled down' if step.direction > 0 else 'Scrolled up'

    async def _finish(self, status: ReportStatus, detail: str | None = None) -> tuple[ReportStatus, str]:
        page = await self._page_text()
        report = format_report(
            status=status,
            goal=self.goal,
            steps=self._history,
            page=page,
            detail=detail,
            max_page_chars=self.config.max_page_chars,
        )
        return status, report

    def _repeated_too_often(self, step: Step, snap: Snapshot) -> int | None:
        """Count a step repeated on an unchanged page, and return the count once it reaches `REPEAT_LIMIT`."""
        current = (step_signature(step), page_fingerprint(snap))
        repeated = current == self._last_step and not isinstance(step, ScrollAction)
        self._repeats = self._repeats + 1 if repeated else 1
        self._last_step = current
        return self._repeats if self._repeats >= REPEAT_LIMIT else None

    async def _step(self) -> tuple[ReportStatus, str] | None:
        """Run one decide-and-act step. Returns the final status and report when finished, or `None` to continue."""
        if not has_request_room(self.ctx):
            return await self._finish('stuck', 'Stopped: the run has no request budget left for another driver step.')
        try:
            snap = await self._settle()
            action, note = await self._pick_action(snap)
        except BROWSER_ERRORS as exc:
            return await self._finish('error', f'Browser error: {exc}')
        except MODEL_ERRORS as exc:
            return await self._finish('error', f'Driver model error: {type(exc).__name__}: {exc}')

        if isinstance(action, DoneAction):
            return await self._finish('done')
        if isinstance(action, StuckAction):
            return await self._finish('stuck', 'The driver determined the goal cannot be completed from this page.')
        if (count := self._repeated_too_often(action, snap)) is not None:
            return await self._finish(
                'stuck', f'Stopped: repeated {step_signature(action)!r} {count} times without the page changing.'
            )

        tag = f' [{note}]' if note else ''
        try:
            summary = await self._execute(action, snap)
        except _StepFailed as exc:
            self._history.append(f'{exc.summary}{tag}: {exc.detail}')
            return None
        except BROWSER_ERRORS as exc:
            return await self._finish('error', f'Action failed: {exc}')
        except MODEL_ERRORS as exc:
            return await self._finish('error', f'Text model error: {type(exc).__name__}: {exc}')
        self._history.append(f'{summary}{tag}')
        return None

    async def run(self, *, url: str | None = None, max_steps: int | None = None) -> str:
        """Drive the browser toward `self.goal` and return a structured text report.

        The drive is one `cdp_browser.drive` span; the nested decision, text, tiebreak and dialog model runs appear
        inside it, with the host run's own instrumentation settings (see `host_instrumentation`).
        """
        # The configured limit is a ceiling: the model can ask for fewer steps, never more.
        limit = self.config.max_steps if max_steps is None else min(max_steps, self.config.max_steps)
        with recording_ctx(self.ctx, _STANDALONE_CDP_BROWSER).instrumentation.open_span(
            'cdp_browser.drive',
            attributes={'pydantic_ai.cdp_browser.drive.max_steps': limit},
            content={'pydantic_ai.cdp_browser.drive.goal': self.goal},
        ) as span:
            self._trace_context = otel_context.get_current()
            status, report = await self._drive(url, limit)
            span.set_attributes(
                {
                    'pydantic_ai.cdp_browser.drive.status': status,
                    'pydantic_ai.cdp_browser.drive.steps': len(self._history),
                }
            )
        return report

    async def _drive(self, url: str | None, limit: int) -> tuple[ReportStatus, str]:
        if url is not None:
            try:
                await self._navigate(url)
            except BROWSER_ERRORS as exc:
                return await self._finish('error', f'Browser error: {exc}')
            self._history.append(f'Navigated to {url}')
        for _ in range(limit):
            finished = await self._step()
            if self._dialog_error is not None:
                raise self._dialog_error
            if finished is not None:
                return finished
        return await self._finish('max_steps', f'Reached max_steps ({limit}) without finishing.')


__all__ = ['PageDriver']
