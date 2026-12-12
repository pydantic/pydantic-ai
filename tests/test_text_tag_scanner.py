"""The text tag scanner finds tags in streamed text however the stream is chunked.

These are unit tests rather than recorded model requests: no public API reaches `TagSpec.named`, `'json'` bodies or
`skip_code` yet, a cassette can't control how a stream is chunked, and the properties that the segments are the same
for every chunking and that no text is lost need many synthetic inputs. The thinking tags the parts manager scans for
are tested through it in `tests/test_parts_manager.py`.
"""

from __future__ import annotations as _annotations

import random

import pytest

from pydantic_ai._text_tag_scanner import (
    DEFAULT_HOLDBACK_CAP,
    Segment,
    TagBody,
    TagEnd,
    TagSpec,
    TagStart,
    Text,
    TextTagScanner,
)

STAGE = TagSpec.named('stage', body='json')
APP_STAGE = TagSpec.named('app:stage', body='json')
NOTE = TagSpec.named('note', body='text')
THINK = TagSpec.literal('<think>', '</think>')
START_THINK = TagSpec.literal('<think>', '</think>', start_only=True)
EMPTY_OPEN_THINK = TagSpec.literal('', '</think>')
EMPTY_OPEN_START_THINK = TagSpec.literal('', '</think>', start_only=True)


def md(text: str) -> str:
    """Write the backticks of Markdown as `~`, which the RST check doesn't mistake for RST."""
    return text.replace('~', '`')


def scan_chunks(specs: list[TagSpec], chunks: list[str], *, skip_code: bool = False) -> list[Segment]:
    scanner = TextTagScanner(specs, skip_code=skip_code)
    # Join the adjacent text and body segments that different chunkings split differently.
    merged: list[Segment] = []
    for segment in [*(s for chunk in chunks for s in scanner.feed(chunk)), *scanner.flush()]:
        if merged and isinstance(segment, Text) and isinstance(last := merged[-1], Text):
            merged[-1] = Text(last.text + segment.text)
        elif (
            merged
            and isinstance(segment, TagBody)
            and isinstance(last := merged[-1], TagBody)
            and last.spec == segment.spec
        ):
            merged[-1] = TagBody(segment.spec, last.text + segment.text)
        else:
            merged.append(segment)
    return merged


def scan(specs: list[TagSpec], text: str, *, skip_code: bool = False) -> list[Segment]:
    return scan_chunks(specs, [text], skip_code=skip_code)


def test_json_tag():
    assert scan([STAGE], 'hi <stage>{"stage": "intake"}</stage> bye') == [
        Text('hi '),
        TagStart(STAGE, '<stage>'),
        TagBody(STAGE, '{"stage": "intake"}'),
        TagEnd(STAGE, '</stage>', closed=True),
        Text(' bye'),
    ]


def test_text_tag_streams_its_body():
    scanner = TextTagScanner([NOTE])
    assert scanner.feed('<note id="1">ab') == [TagStart(NOTE, '<note id="1">'), TagBody(NOTE, 'ab')]
    assert scanner.streaming_spec == NOTE
    assert scanner.feed('c</no') == [TagBody(NOTE, 'c')]
    assert scanner.holding
    assert scanner.feed('te>d') == [TagEnd(NOTE, '</note>', closed=True), Text('d')]
    assert scanner.streaming_spec is None
    assert not scanner.holding


def test_literal_tag_that_is_not_xml():
    spec = TagSpec.literal(' thinking', ' response')
    assert scan([spec], 'a thinking b response c') == [
        Text('a'),
        TagStart(spec, ' thinking'),
        TagBody(spec, ' b'),
        TagEnd(spec, ' response', closed=True),
        Text(' c'),
    ]


def test_namespaced_tag_and_whitespace_after_angle_bracket():
    assert scan([APP_STAGE], '< app:stage >{}</ app:stage >') == [
        TagStart(APP_STAGE, '< app:stage >'),
        TagBody(APP_STAGE, '{}'),
        TagEnd(APP_STAGE, '</ app:stage >', closed=True),
    ]
    assert scan([APP_STAGE], '<\n app:stage\tid="1">{}</app:stage>')[0] == TagStart(APP_STAGE, '<\n app:stage\tid="1">')


@pytest.mark.parametrize(
    'text',
    [
        'a < b and c > d',
        '<stage2>{}</stage2>',
        '<stagey>',
        '<stage/>',
        '<stage x<y>',
        '< 3',
        '<',
        '</stage>',
        'x <stage',
        '<<stage',
    ],
)
def test_not_a_tag_is_plain_text(text: str):
    assert scan([STAGE], text) == [Text(text)]


def test_unclosed_tags_are_released_as_text():
    assert scan([STAGE], 'a <stage>{"x": 1}') == [Text('a <stage>{"x": 1}')]
    assert scan([STAGE], 'a <stage>') == [Text('a <stage>')]
    assert scan([STAGE], '<stage>{}</sta') == [Text('<stage>{}</sta')]
    assert scan([STAGE], '<stage>{}</stagex>') == [Text('<stage>{}</stagex>')]
    assert scan([STAGE], '<stage>{}< /x>') == [Text('<stage>{}< /x>')]
    assert scan([STAGE], '<stage>{}</ stage') == [Text('<stage>{}</ stage')]


def test_unclosed_text_tag_ends_unclosed():
    assert scan([NOTE], '<note>a</no') == [
        TagStart(NOTE, '<note>'),
        TagBody(NOTE, 'a</no'),
        TagEnd(NOTE, '', closed=False),
    ]


def test_text_tag_body_may_contain_angle_brackets():
    assert scan([NOTE], '<note>a < b</note>') == [
        TagStart(NOTE, '<note>'),
        TagBody(NOTE, 'a < b'),
        TagEnd(NOTE, '</note>', closed=True),
    ]


def test_several_specs_and_adjacent_tags():
    assert scan([STAGE, NOTE], '<stage>{}</stage><note>n</note>') == [
        TagStart(STAGE, '<stage>'),
        TagBody(STAGE, '{}'),
        TagEnd(STAGE, '</stage>', closed=True),
        TagStart(NOTE, '<note>'),
        TagBody(NOTE, 'n'),
        TagEnd(NOTE, '</note>', closed=True),
    ]


def test_holds_back_only_while_the_text_can_still_become_a_tag():
    scanner = TextTagScanner([STAGE])
    assert scanner.feed('a ') == [Text('a ')]
    assert scanner.feed('<') == []
    assert scanner.feed(' sta') == []
    assert scanner.holding
    assert scanner.feed('x') == [Text('< stax')]
    assert not scanner.holding
    assert scanner.feed('<stage>{"a":') == []
    assert scanner.feed('1}') == []
    assert scanner.feed('</stage>b') == [
        TagStart(STAGE, '<stage>'),
        TagBody(STAGE, '{"a":1}'),
        TagEnd(STAGE, '</stage>', closed=True),
        Text('b'),
    ]


def test_flush_releases_held_text():
    scanner = TextTagScanner([STAGE])
    assert scanner.feed('a <sta') == [Text('a ')]
    assert scanner.flush() == [Text('<sta')]
    assert scanner.flush() == []
    assert scanner.feed('<stage>{}') == []
    assert scanner.flush() == [Text('<stage>{}')]
    assert scanner.feed('<stage>') == []
    assert scanner.flush() == [Text('<stage>')]


def test_flush_without_ending_an_open_text_tag():
    scanner = TextTagScanner([NOTE])
    assert scanner.feed('<note>a</n') == [TagStart(NOTE, '<note>'), TagBody(NOTE, 'a')]
    assert scanner.flush(end_tag=False) == [TagBody(NOTE, '</n')]
    assert scanner.streaming_spec == NOTE
    assert scanner.feed('b</note>') == [TagBody(NOTE, 'b'), TagEnd(NOTE, '</note>', closed=True)]
    assert scanner.feed('<note>c') == [TagStart(NOTE, '<note>'), TagBody(NOTE, 'c')]
    assert scanner.flush() == [TagEnd(NOTE, '', closed=False)]


def test_holdback_cap_releases_a_long_opening_tag_as_text():
    spec = TagSpec.named('stage', body='json', holdback_cap=20)
    attrs = 'x' * 30
    scanner = TextTagScanner([spec])
    assert scanner.feed('<stage ') == []
    assert scanner.feed(attrs[:10]) == []
    assert scanner.feed(attrs[10:] + '>{}</stage>') == [Text(f'<stage {attrs}>{{}}</stage>')]
    assert scan([spec], f'<stage {attrs}>{{}}</stage>') == [Text(f'<stage {attrs}>{{}}</stage>')]


def test_holdback_cap_releases_a_long_json_body_as_text():
    spec = TagSpec.named('stage', body='json', holdback_cap=20)
    assert scan([spec], '<stage>{"k": "01234567890123456789"}</stage>') == [
        Text('<stage>{"k": "01234567890123456789"}</stage>')
    ]
    # The body is scanned again once the tag is released, so a tag inside it is still found.
    assert scan([spec], '<stage>0123456789012345678901234<stage>{}</stage>') == [
        Text('<stage>0123456789012345678901234'),
        TagStart(spec, '<stage>'),
        TagBody(spec, '{}'),
        TagEnd(spec, '</stage>', closed=True),
    ]
    assert scan([spec], '<stage>' + 'x' * 5 + '</stage>' + 'y' * 100) == [
        TagStart(spec, '<stage>'),
        TagBody(spec, 'xxxxx'),
        TagEnd(spec, '</stage>', closed=True),
        Text('y' * 100),
    ]


def test_default_holdback_cap():
    assert DEFAULT_HOLDBACK_CAP == 400
    body = 'x' * 395
    assert scan([STAGE], f'<stage>{body}</stage>') == [Text(f'<stage>{body}</stage>')]


def test_start_only_tag_is_recognized_at_the_start_of_the_text_and_after_whitespace():
    assert scan([START_THINK], ' \n<think>a</think>b') == [
        Text(' \n'),
        TagStart(START_THINK, '<think>'),
        TagBody(START_THINK, 'a'),
        TagEnd(START_THINK, '</think>', closed=True),
        Text('b'),
    ]


def test_start_only_tag_is_text_after_other_text_and_stops_holding():
    assert scan([START_THINK], 'a<think>b</think>') == [Text('a<think>b</think>')]
    scanner = TextTagScanner([START_THINK])
    assert scanner.feed('a') == [Text('a')]
    assert scanner.feed('<thi') == [Text('<thi')]
    assert not scanner.holding


def test_start_only_tag_is_recognized_again_after_it_ends_or_the_text_is_flushed():
    assert scan([START_THINK], '<think>a</think> <think>b</think>c<think>') == [
        TagStart(START_THINK, '<think>'),
        TagBody(START_THINK, 'a'),
        TagEnd(START_THINK, '</think>', closed=True),
        Text(' '),
        TagStart(START_THINK, '<think>'),
        TagBody(START_THINK, 'b'),
        TagEnd(START_THINK, '</think>', closed=True),
        Text('c<think>'),
    ]
    scanner = TextTagScanner([START_THINK])
    scanner.feed('a')
    scanner.flush()
    assert scanner.feed('<think>b')[0] == TagStart(START_THINK, '<think>')


def test_start_only_tag_still_leaves_other_tags_anywhere():
    assert scan([START_THINK, STAGE], 'a<think>b</think><stage>{}</stage>')[1:] == [
        TagStart(STAGE, '<stage>'),
        TagBody(STAGE, '{}'),
        TagEnd(STAGE, '</stage>', closed=True),
    ]


def test_non_start_only_tag_uses_up_the_start_of_the_text():
    assert scan([START_THINK, NOTE], '<note>x</note><think>y</think>') == [
        TagStart(NOTE, '<note>'),
        TagBody(NOTE, 'x'),
        TagEnd(NOTE, '</note>', closed=True),
        Text('<think>y</think>'),
    ]


def test_earlier_spec_that_may_still_match_wins_however_the_text_is_chunked():
    longer = TagSpec.literal(md('~~~thinking'), md('~~~'))
    shorter = TagSpec.literal(md('~~~'), md('~~~'))
    expected = [TagStart(longer, md('~~~thinking')), TagBody(longer, 'a'), TagEnd(longer, md('~~~'), closed=True)]
    for chunks in [
        [md('~~~thinking'), 'a', md('~~~')],
        [md('~~~'), 'thinking', 'a', md('~~~')],
        list(md('~~~thinkinga~~~')),
    ]:
        assert scan_chunks([longer, shorter], chunks) == expected
    # Once the earlier spec can't match, the later one does, and at the end of the text it doesn't wait.
    assert scan_chunks([longer, shorter], [md('~~~'), 'x', md('~~~')])[0] == TagStart(shorter, md('~~~'))
    assert scan_chunks([longer, shorter], [md('~~~')])[0] == TagStart(shorter, md('~~~'))


def test_delimiter_heavy_text_is_scanned_in_linear_time(monkeypatch: pytest.MonkeyPatch):
    """However long a run of `<` is, each character is scanned, and each `<` matched against the opening tags, a
    bounded number of times: held-back text isn't scanned again and again as the stream goes on.

    The work is counted rather than timed, so the result is the same on any runner.
    """
    scanned = matched = 0
    drain = TextTagScanner._drain  # pyright: ignore[reportPrivateUsage]
    match_open = TextTagScanner._match_open  # pyright: ignore[reportPrivateUsage]

    def counting_drain(self: TextTagScanner, *, final: bool) -> list[Segment]:
        nonlocal scanned
        scanned += len(self._buf)  # pyright: ignore[reportPrivateUsage]
        return drain(self, final=final)

    def counting_match_open(
        self: TextTagScanner, buf: str, start: int, final: bool
    ) -> tuple[TagSpec | None, int, bool]:
        nonlocal matched
        matched += 1
        return match_open(self, buf, start, final)

    monkeypatch.setattr(TextTagScanner, '_drain', counting_drain)
    monkeypatch.setattr(TextTagScanner, '_match_open', counting_match_open)

    for n in (1_000, 10_000, 100_000):
        text = 'x' + '<' * n + '<think>a' + 'b' * n
        chunks = [text[i : i + 10] for i in range(0, len(text), 10)]
        assert scan_chunks([THINK, NOTE], chunks) == [
            Text('x' + '<' * n),
            TagStart(THINK, '<think>'),
            TagBody(THINK, 'a' + 'b' * n),
            TagEnd(THINK, '', closed=False),
        ]
        # A `<` that ends a chunk is held back in case it starts a tag, and scanned again with the next chunk.
        assert scanned <= len(text) + len(chunks)
        assert matched <= n + 1 + len(chunks)
        scanned = matched = 0


def test_literal_tag_longer_than_the_cap_still_matches():
    spec = TagSpec.literal('<' + 'a' * 30 + '>', '</a>', holdback_cap=5)
    assert spec.holdback_cap == 32
    assert scan([spec], '<' + 'a' * 30 + '>x</a>')[0] == TagStart(spec, '<' + 'a' * 30 + '>')


def test_skips_inline_code():
    text = md('use ~<stage>{}</stage>~ or ~~a <stage>{}</stage> b~~ then <stage>{}</stage>')
    assert scan([STAGE], text, skip_code=True) == [
        Text(md('use ~<stage>{}</stage>~ or ~~a <stage>{}</stage> b~~ then ')),
        TagStart(STAGE, '<stage>'),
        TagBody(STAGE, '{}'),
        TagEnd(STAGE, '</stage>', closed=True),
    ]
    assert scan([STAGE], text) == [
        Text(md('use ~')),
        TagStart(STAGE, '<stage>'),
        TagBody(STAGE, '{}'),
        TagEnd(STAGE, '</stage>', closed=True),
        Text(md('~ or ~~a ')),
        TagStart(STAGE, '<stage>'),
        TagBody(STAGE, '{}'),
        TagEnd(STAGE, '</stage>', closed=True),
        Text(md(' b~~ then ')),
        TagStart(STAGE, '<stage>'),
        TagBody(STAGE, '{}'),
        TagEnd(STAGE, '</stage>', closed=True),
    ]


def test_skips_code_fences():
    text = md('a\n~~~xml\n<stage>{}</stage>\n~~ <stage>{}</stage>\n~~~\n<stage>{}</stage>')
    assert scan([STAGE], text, skip_code=True) == [
        Text(md('a\n~~~xml\n<stage>{}</stage>\n~~ <stage>{}</stage>\n~~~\n')),
        TagStart(STAGE, '<stage>'),
        TagBody(STAGE, '{}'),
        TagEnd(STAGE, '</stage>', closed=True),
    ]
    # A longer fence is only closed by an equally long one, and it may be indented.
    text = '````\n```\n<stage>{}</stage>\n  ````\n<stage>{}</stage>'
    assert [s for s in scan([STAGE], text, skip_code=True) if isinstance(s, TagStart)] == [TagStart(STAGE, '<stage>')]


def test_a_blank_line_ends_inline_code_that_was_never_closed():
    assert scan([STAGE], 'a ` b\n\n<stage>{}</stage>', skip_code=True)[1:] == [
        TagStart(STAGE, '<stage>'),
        TagBody(STAGE, '{}'),
        TagEnd(STAGE, '</stage>', closed=True),
    ]


def test_a_mismatched_backtick_run_keeps_inline_code_open_until_a_blank_line():
    text = md('a ~~ b ~ <stage>{}</stage>')
    assert scan([STAGE], text, skip_code=True) == [Text(text)]
    text = md('a ~~ b ~ <stage>{}</stage>\n\n<stage>{}</stage>')
    assert [s for s in scan([STAGE], text, skip_code=True) if isinstance(s, TagStart)] == [TagStart(STAGE, '<stage>')]


def test_backticks_in_the_middle_of_a_line_do_not_open_a_fence():
    text = 'a ```b``` <stage>{}</stage>'
    assert [s for s in scan([STAGE], text, skip_code=True) if isinstance(s, TagStart)] == [TagStart(STAGE, '<stage>')]


def test_flush_resets_code_state():
    scanner = TextTagScanner([STAGE], skip_code=True)
    scanner.feed('```\n')
    scanner.flush()
    assert [s for s in scanner.feed('<stage>{}</stage>') if isinstance(s, TagStart)] == [TagStart(STAGE, '<stage>')]


@pytest.mark.parametrize('spec', [EMPTY_OPEN_THINK, EMPTY_OPEN_START_THINK])
def test_empty_open_tag_starts_at_beginning_and_stops_at_first_close(spec: TagSpec):
    assert scan([spec], 'thinking</think>answer</think>more') == [
        TagStart(spec, ''),
        TagBody(spec, 'thinking'),
        TagEnd(spec, '</think>', closed=True),
        Text('answer</think>more'),
    ]
    assert scan([spec], '</think>answer') == [
        TagStart(spec, ''),
        TagEnd(spec, '</think>', closed=True),
        Text('answer'),
    ]
    assert scan([spec], '  \nthinking</think>answer') == [
        TagStart(spec, ''),
        TagBody(spec, '  \nthinking'),
        TagEnd(spec, '</think>', closed=True),
        Text('answer'),
    ]
    assert scan([spec], 'no close tag') == [
        TagStart(spec, ''),
        TagBody(spec, 'no close tag'),
        TagEnd(spec, '', closed=False),
    ]
    assert scan([spec], '') == []
    assert scan_chunks([spec], []) == []


def test_empty_open_tag_with_split_close_tag_and_flush():
    scanner = TextTagScanner([EMPTY_OPEN_THINK])
    assert scanner.awaiting_empty_open
    assert scanner.feed('') == []
    assert scanner.awaiting_empty_open
    assert scanner.feed('a</th') == [TagStart(EMPTY_OPEN_THINK, ''), TagBody(EMPTY_OPEN_THINK, 'a')]
    assert not scanner.awaiting_empty_open
    assert scanner.holding
    assert scanner.feed('ing</th') == [TagBody(EMPTY_OPEN_THINK, '</thing')]
    assert scanner.feed('ink>b</think>c') == [
        TagEnd(EMPTY_OPEN_THINK, '</think>', closed=True),
        Text('b</think>c'),
    ]
    assert not scanner.awaiting_empty_open
    assert scanner.flush() == []
    assert scanner.awaiting_empty_open


def test_empty_open_tag_alongside_other_spec():
    assert scan([EMPTY_OPEN_THINK, STAGE], 'reason</think>hi <stage>{}</stage>') == [
        TagStart(EMPTY_OPEN_THINK, ''),
        TagBody(EMPTY_OPEN_THINK, 'reason'),
        TagEnd(EMPTY_OPEN_THINK, '</think>', closed=True),
        Text('hi '),
        TagStart(STAGE, '<stage>'),
        TagBody(STAGE, '{}'),
        TagEnd(STAGE, '</stage>', closed=True),
    ]


def test_empty_open_json_tag_falls_back_without_looping():
    spec = TagSpec.literal('', '</tag>', body='json', holdback_cap=5)
    assert scan([spec], '0123456789') == [Text('0123456789')]


@pytest.mark.parametrize('open_tag', ['', '<think>'])
def test_literal_tag_rejects_empty_close_tag(open_tag: str):
    with pytest.raises(ValueError, match='`close_tag` must not be empty'):
        TagSpec.literal(open_tag, '')


FRAGMENTS = [
    '<',
    '>',
    '/',
    ' ',
    '\n',
    '\n\n',
    '`',
    md('~~'),
    '```',
    '```\n',
    'a',
    'x y',
    '{"a": 1}',
    'stage',
    'note',
    'think',
    '<stage>',
    '</stage>',
    '< stage',
    '</ stage >',
    '<note id="1">',
    '</note>',
    '<think>',
    '</think>',
    '<start>',
    '</start>',
    '<app:stage>',
    '</app:stage>',
    ' thinking',
    ' response',
]


def random_chunks(rng: random.Random, text: str) -> list[str]:
    cuts = sorted(rng.sample(range(len(text) + 1), k=rng.randint(0, min(len(text), 8)))) if text else []
    bounds = [0, *cuts, len(text)]
    return [text[a:b] for a, b in zip(bounds, bounds[1:])]


@pytest.mark.parametrize('skip_code', [False, True])
@pytest.mark.parametrize('cap', [6, 12, DEFAULT_HOLDBACK_CAP])
def test_every_chunking_gives_the_same_segments(skip_code: bool, cap: int):
    specs = [
        TagSpec.named('stage', body='json', holdback_cap=cap),
        TagSpec.named('app:stage', body='json', holdback_cap=cap),
        TagSpec.named('note', body='text', holdback_cap=cap),
        TagSpec.literal('<think>', '</think>', holdback_cap=cap),
        TagSpec.literal(' thinking', ' response', holdback_cap=cap),
        TagSpec.literal('<start>', '</start>', holdback_cap=cap, start_only=True),
    ]
    rng = random.Random(3007)
    for _ in range(600):
        text = ''.join(rng.choices(FRAGMENTS, k=rng.randint(0, 14)))
        expected = scan(specs, text, skip_code=skip_code)
        # One character at a time is the extreme, and the rest are random.
        for chunks in [list(text), *(random_chunks(rng, text) for _ in range(4))]:
            assert scan_chunks(specs, chunks, skip_code=skip_code) == expected, (text, chunks)


@pytest.mark.parametrize('skip_code', [False, True])
@pytest.mark.parametrize('cap', [6, 12, DEFAULT_HOLDBACK_CAP])
@pytest.mark.parametrize('start_only', [False, True])
def test_empty_open_tag_every_chunking_gives_the_same_segments(skip_code: bool, cap: int, start_only: bool):
    specs = [TagSpec.literal('', '</think>', holdback_cap=cap, start_only=start_only)]
    rng = random.Random(4740)
    for _ in range(300):
        text = ''.join(rng.choices(FRAGMENTS, k=rng.randint(0, 14)))
        expected = scan(specs, text, skip_code=skip_code)
        for chunks in [list(text), *(random_chunks(rng, text) for _ in range(4))]:
            assert scan_chunks(specs, chunks, skip_code=skip_code) == expected, (text, chunks)


@pytest.mark.parametrize('skip_code', [False, True])
def test_no_text_is_lost_or_invented(skip_code: bool):
    """Each segment's text, joined, is the input, except where a text tag that never closed has no closing tag."""
    specs = [STAGE, APP_STAGE, NOTE, THINK]
    rng = random.Random(12359)
    for _ in range(600):
        text = ''.join(rng.choices(FRAGMENTS, k=rng.randint(0, 14)))
        chunks = random_chunks(rng, text)
        assert (
            ''.join(
                s.text if isinstance(s, Text | TagBody) else s.raw
                for s in scan_chunks(specs, chunks, skip_code=skip_code)
            )
            == text
        ), (text, chunks)
