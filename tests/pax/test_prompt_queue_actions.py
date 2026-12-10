"""Direct unit tests for `PromptQueuePanel`, `PromptDeliveryChoice`, `KeyTest`, and `PromptCalibration`."""

import anyio
import pytest

from pydantic_ai_pax.config.input_bindings import BusyDelivery, InputAction, InputBindings, KeyboardLabels
from pydantic_ai_pax.ui.prompt.input_setup import InputContext, KeyTest, PromptCalibration, SendRoute
from pydantic_ai_pax.ui.prompt.prompt_buffer import PromptBuffer
from pydantic_ai_pax.ui.prompt.prompt_queue import QueuedPrompt
from pydantic_ai_pax.ui.prompt.prompt_queue_actions import PromptDeliveryChoice, PromptQueuePanel


async def test_prompt_queue_panel_lifecycle_actions_and_frame() -> None:
    first, second = QueuedPrompt('first'), QueuedPrompt('second')
    entries: list[QueuedPrompt] = [first, second]
    mode: list[BusyDelivery] = ['after-turn']
    edited: list[QueuedPrompt] = []
    discarded: list[QueuedPrompt] = []
    steered: list[str] = []
    pasted: list[str] = []
    notices: list[str] = []
    toggled: list[bool] = []
    allow_steer = True

    panel = PromptQueuePanel(
        runnable=lambda: list(entries),
        busy_delivery=lambda: mode[-1],
        remember_busy_delivery=mode.append,
        edit=edited.append,
        discard=discarded.append,
        steer=lambda text: (steered.append(text), allow_steer)[1],
        paste=pasted.append,
        set_notice=notices.append,
        on_toggle=lambda: toggled.append(True),
    )
    draft = PromptBuffer()
    bindings = InputBindings()

    # Inactive panel ignores non-queue keys and renders no frame.
    assert not panel.feed('a', '', draft=draft, bindings=bindings)
    assert panel.frame(draft=draft, width=80, height=12) is None

    # Opening captures the first runnable entry and keeps typeahead in the draft until armed.
    assert panel.feed('f4', '', draft=draft, bindings=bindings)
    assert panel.open and panel.selected is first and toggled == [True]
    assert panel.feed('paste', 'clip', draft=draft, bindings=bindings)
    assert panel.feed('x', '', draft=draft, bindings=bindings)
    assert panel.feed('enter', '', draft=draft, bindings=bindings)
    assert pasted == ['clip'] and draft.text == 'x'
    await anyio.lowlevel.checkpoint()

    # Armed mode toggle, Up/Down wrapping, and entry frame.
    assert panel.feed('m', '', draft=draft, bindings=bindings)
    assert mode[-1] == 'next-checkpoint'
    assert panel.feed('m', '', draft=draft, bindings=bindings)
    assert mode[-1] == 'after-turn'
    assert panel.feed('up', '', draft=draft, bindings=bindings)
    assert panel.selected is second
    assert panel.feed('down', '', draft=draft, bindings=bindings)
    assert panel.selected is first
    frame = panel.frame(draft=draft, width=80, height=12)
    assert frame is not None and 'e Edit - d Remove - s Steer - Esc close' in frame[0]
    assert 'first' in frame[3]

    # Edit, discard, steer success, steer refusal, and unhandled key fall-through.
    assert panel.feed('e', '', draft=draft, bindings=bindings)
    assert edited == [first] and not panel.open

    assert panel.feed('f4', '', draft=draft, bindings=bindings)
    await anyio.lowlevel.checkpoint()
    assert panel.feed('d', '', draft=draft, bindings=bindings)
    assert discarded == [first] and not panel.open

    assert panel.feed('f4', '', draft=draft, bindings=bindings)
    await anyio.lowlevel.checkpoint()
    assert panel.feed('s', '', draft=draft, bindings=bindings)
    assert steered == ['first'] and discarded == [first, first] and not panel.open

    allow_steer = False
    assert panel.feed('f4', '', draft=draft, bindings=bindings)
    await anyio.lowlevel.checkpoint()
    assert panel.feed('s', '', draft=draft, bindings=bindings)
    assert notices[-1] == 'Cannot steer this input now. Commands and shell lines never steer.'
    assert not panel.open

    assert panel.feed('f4', '', draft=draft, bindings=bindings)
    await anyio.lowlevel.checkpoint()
    assert not panel.feed('z', '', draft=draft, bindings=bindings)
    assert not panel.open

    # Escape, Ctrl+C, and close() dismiss the panel.
    for closer in ('escape', 'ctrl-c'):
        assert panel.feed('f4', '', draft=draft, bindings=bindings)
        await anyio.lowlevel.checkpoint()
        assert panel.feed(closer, '', draft=draft, bindings=bindings)
        assert not panel.open
    assert panel.feed('f4', '', draft=draft, bindings=bindings)
    panel.close()
    assert not panel.open

    # Stale selected entry reports notice for e/d/s and falls through for other keys.
    assert panel.feed('f4', '', draft=draft, bindings=bindings)
    await anyio.lowlevel.checkpoint()
    entries.remove(first)
    assert panel.feed('e', '', draft=draft, bindings=bindings)
    assert notices[-1] == 'That message is no longer queued.' and not panel.open

    assert panel.feed('f4', '', draft=draft, bindings=bindings)
    await anyio.lowlevel.checkpoint()
    entries.clear()
    assert not panel.feed('z', '', draft=draft, bindings=bindings)
    assert not panel.open

    # Empty queue opens mode-only frame and falls through on entry keys.
    assert panel.feed('f4', '', draft=draft, bindings=bindings)
    await anyio.lowlevel.checkpoint()
    empty_frame = panel.frame(draft=draft, width=80, height=12)
    assert empty_frame is not None and 'New busy: after turn - m change - Esc close' in empty_frame[0]
    assert not panel.feed('e', '', draft=draft, bindings=bindings)
    assert not panel.open


async def test_prompt_delivery_choice_checkpoint_keys_and_frame() -> None:
    mode: list[BusyDelivery] = ['after-turn']
    steered: list[str] = []
    finished: list[str] = []
    kept: list[bool] = []
    pasted: list[str] = []
    notices: list[str] = []
    opened: list[bool] = []
    allow_steer = True

    choice = PromptDeliveryChoice(
        busy_delivery=lambda: mode[-1],
        steer=lambda text: (steered.append(text), allow_steer)[1],
        finish_steering=finished.append,
        keep_position=lambda: kept.append(True),
        paste=pasted.append,
        set_notice=notices.append,
        on_open=lambda: opened.append(True),
    )
    draft = PromptBuffer()
    draft.replace('prompt')

    # Inactive choice passes keys through and renders no frame.
    assert not choice.feed('q', '', draft=draft)
    assert choice.frame(draft=draft, width=80, height=12, active_turn=True, notice='') is None

    # checkpoint() returns False unless next-checkpoint + steerable + busy/editing/queued.
    assert not choice.checkpoint('prompt', draft=draft, active_turn=True, editing=False, has_queued=False)
    mode.append('next-checkpoint')
    assert not choice.checkpoint('/help', draft=draft, active_turn=True, editing=False, has_queued=False)
    assert not choice.checkpoint('prompt', draft=draft, active_turn=False, editing=False, has_queued=False)

    # Unambiguous active turn steers immediately; failed steer opens choice with notice.
    assert choice.checkpoint('prompt', draft=draft, active_turn=True, editing=False, has_queued=False)
    assert finished == ['prompt'] and not choice.active

    allow_steer = False
    assert choice.checkpoint('prompt', draft=draft, active_turn=True, editing=False, has_queued=False)
    assert choice.active and notices[-1] == 'Cannot steer; nothing was sent.' and opened == [True]
    choice.close()
    assert not choice.active

    # Mixed queue or held edit opens explicit choice; typeahead and paste are protected.
    assert choice.checkpoint('prompt', draft=draft, active_turn=False, editing=False, has_queued=True)
    assert choice.active
    assert choice.feed('paste', 'p', draft=draft)
    assert choice.feed('x', '', draft=draft)
    assert choice.feed('enter', '', draft=draft)
    assert pasted == ['p'] and draft.text == 'promptx'
    await anyio.lowlevel.checkpoint()

    # Frame reflects active_turn, draft eligibility, and notice.
    frame_busy = choice.frame(draft=draft, width=80, height=14, active_turn=True, notice='warn')
    assert frame_busy is not None
    assert 's Steer/promote: next checkpoint' in frame_busy
    assert 'q Keep queue position: after turn' in frame_busy
    assert 'warn' in frame_busy
    draft.replace('/help')
    frame_cmd = choice.frame(draft=draft, width=80, height=14, active_turn=False, notice='')
    assert frame_cmd is not None
    assert 'Steer unavailable: commands/shell/blank' in frame_cmd
    assert 'q Keep queue position: separate turn' in frame_cmd

    # Armed keys: unhandled consumed, s failure keeps active, s success closes, q keeps position, esc/ctrl-c cancel.
    draft.replace('prompt')
    assert choice.feed('z', '', draft=draft) and choice.active
    assert choice.feed('s', '', draft=draft) and choice.active
    assert notices[-1] == 'Cannot steer; nothing was sent.'

    allow_steer = True
    assert choice.feed('s', '', draft=draft) and not choice.active
    assert finished[-1] == 'prompt'

    choice.choose()
    await anyio.lowlevel.checkpoint()
    assert choice.feed('q', '', draft=draft) and not choice.active
    assert kept == [True] and notices[-1] == ''

    for closer in ('escape', 'ctrl-c'):
        choice.choose()
        await anyio.lowlevel.checkpoint()
        assert choice.feed(closer, '', draft=draft) and not choice.active
        assert notices[-1] == ''


async def test_key_test_and_prompt_calibration_direct() -> None:
    test = KeyTest()
    test.observe('enter', keyboard='mac', action='send', steer='Option+Return', newline='Ctrl+J')
    assert 'Return/Ctrl+M share' in test.report and 'Option+Return' in test.report
    test.observe('enter', keyboard='pc', action='send', steer='Alt+Enter', newline='Ctrl+J')
    assert 'Enter/Ctrl+M share' in test.report
    test.observe('a', keyboard='neutral', action='edit', steer='Alt+Enter', newline='Ctrl+J')
    assert test.report.startswith('Decoded: text key; action: edit.')
    test.observe('paste', keyboard='neutral', action='edit', steer='Alt+Enter', newline='Ctrl+J')
    assert 'bracketed paste (contents hidden)' in test.report
    test.observe_unsupported()
    assert 'Unsupported terminal key report' in test.report
    assert len(test.frame(width=20, height=4)) == 2

    paints: list[bool] = []
    keyboard: list[KeyboardLabels] = ['neutral']
    state = InputContext(
        bindings=InputBindings(),
        send_route='send',
        question_hint='question hint',
        turn_active=False,
        editing=False,
        draft_text='',
        has_queued=False,
        has_question=False,
        backtab_toggles_plan_mode=False,
    )
    calibration = PromptCalibration(
        paint=lambda: paints.append(True),
        keyboard_labels=lambda: keyboard[-1],
        effective_key=lambda key: key,
        key_label=lambda action: InputBindings().label(action, keyboard=keyboard[-1]),
        context=lambda: state,
    )
    draft = PromptBuffer()

    # Inactive calibration passes keys through, renders no frame, and ignores unrecognized sequences.
    assert not calibration.feed('enter', '', draft=draft)
    assert calibration.frame(width=80, height=10) is None
    calibration.unrecognized('\x1b[999u')
    assert paints == []

    # Active calibration observes keys, keeps typed/pasted text, reports unsupported bytes, and defers ctrl-g close.
    calibration.start()
    assert calibration.test is not None
    assert calibration.frame(width=80, height=10) is not None
    assert calibration.feed('a', '', draft=draft)
    assert calibration.feed('paste', 'bc', draft=draft)
    assert calibration.feed('enter', '', draft=draft)
    assert draft.text == 'abc'
    calibration.unrecognized('\x1b[999u')
    assert 'Unsupported terminal key report' in calibration.test.report and len(paints) == 1
    assert calibration.feed('ctrl-g', '', draft=draft)
    assert calibration.test is not None
    await anyio.lowlevel.checkpoint()
    assert calibration.test is None and len(paints) == 2


@pytest.mark.parametrize(
    ('route', 'expected'),
    [
        ('save', 'save queued edit'),
        ('choose-save', 'choose save delivery'),
        ('question', 'custom hint'),
        ('choose', 'choose delivery'),
        ('send', 'send'),
        ('after-turn', 'after turn'),
        ('next-checkpoint', 'next checkpoint'),
    ],
)
def test_prompt_calibration_binding_action_covers_every_send_route(route: SendRoute, expected: str) -> None:
    state = InputContext(
        bindings=InputBindings(),
        send_route=route,
        question_hint='custom hint',
        turn_active=False,
        editing=False,
        draft_text='',
        has_queued=False,
        has_question=False,
        backtab_toggles_plan_mode=False,
    )
    calibration = PromptCalibration(
        paint=lambda: None,
        keyboard_labels=lambda: 'neutral',
        effective_key=lambda key: key,
        key_label=lambda action: action,
        context=lambda: state,
    )
    assert calibration.binding_action('send') == expected


@pytest.mark.parametrize(
    ('action', 'turn_active', 'draft_text', 'has_queued', 'has_question', 'expected'),
    [
        ('steer', False, '', False, False, 'no active steering target'),
        ('steer', True, '', True, False, 'steer oldest queued'),
        ('steer', False, 'hi', False, False, 'send'),
        ('steer', True, 'hi', False, False, 'steer'),
        ('newline', False, '', False, False, 'newline'),
        ('question', False, '', False, False, 'no pending question'),
        ('question', False, '', False, True, 'focus question'),
        ('queue', False, '', False, False, 'queue actions'),
    ],
)
def test_prompt_calibration_binding_action_other_actions(
    action: InputAction, turn_active: bool, draft_text: str, has_queued: bool, has_question: bool, expected: str
) -> None:
    state = InputContext(
        bindings=InputBindings(),
        send_route='send',
        question_hint='',
        turn_active=turn_active,
        editing=False,
        draft_text=draft_text,
        has_queued=has_queued,
        has_question=has_question,
        backtab_toggles_plan_mode=False,
    )
    calibration = PromptCalibration(
        paint=lambda: None,
        keyboard_labels=lambda: 'neutral',
        effective_key=lambda key: key,
        key_label=lambda name: name,
        context=lambda: state,
    )
    assert calibration.binding_action(action) == expected


@pytest.mark.parametrize(
    ('key', 'turn_active', 'editing', 'draft_text', 'plan_mode', 'expected'),
    [
        ('ctrl-c', False, False, '', False, 'clear draft / exit gesture'),
        ('ctrl-c', True, False, '', False, 'interrupt'),
        ('escape', False, True, '', False, 'stop editing'),
        ('escape', True, False, '', False, 'interrupt'),
        ('escape', False, False, '', False, 'dismiss / rewind gesture'),
        ('ctrl-d', False, False, '', False, 'exit'),
        ('ctrl-d', False, False, 'x', False, 'delete'),
        ('ctrl-l', False, False, '', False, 'clear transcript'),
        ('ctrl-v', False, False, '', False, 'paste image'),
        ('alt-v', False, False, '', False, 'paste image'),
        ('ctrl-r', False, False, '', False, 'search history'),
        ('backtab', False, False, '', True, 'toggle plan mode'),
        ('backtab', False, False, '', False, 'complete'),
        ('tab', False, False, '', True, 'complete'),
        ('ctrl-n', False, False, '', False, 'steer oldest queued prompt'),
        ('a', False, False, '', False, 'edit'),
    ],
)
def test_prompt_calibration_input_action_fixed_keys(
    key: str, turn_active: bool, editing: bool, draft_text: str, plan_mode: bool, expected: str
) -> None:
    state = InputContext(
        bindings=InputBindings(),
        send_route='send',
        question_hint='',
        turn_active=turn_active,
        editing=editing,
        draft_text=draft_text,
        has_queued=False,
        has_question=False,
        backtab_toggles_plan_mode=plan_mode,
    )
    calibration = PromptCalibration(
        paint=lambda: None,
        keyboard_labels=lambda: 'neutral',
        effective_key=lambda k: k,
        key_label=lambda name: name,
        context=lambda: state,
    )
    assert calibration.input_action(key) == expected
