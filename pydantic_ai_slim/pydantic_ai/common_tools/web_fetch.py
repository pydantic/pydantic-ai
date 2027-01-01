"""Web fetch tool for Pydantic AI agents.

Fetches web pages and converts their content to markdown using SSRF-protected
HTTP requests and the `markdownify` library for HTML-to-markdown conversion.
"""

from __future__ import annotations

import codecs
import io
import json
import re
import sys
from collections.abc import Callable
from dataclasses import KW_ONLY, dataclass, field
from html.parser import HTMLParser
from typing import Any, TypeAlias

import anyio
import httpx2
from anyio.lowlevel import RunVar
from typing_extensions import TypedDict

from pydantic_ai._ssrf import OutgoingRequest, PerRequestHeadersFunc, safe_download
from pydantic_ai._utils import is_text_like_media_type, run_in_executor
from pydantic_ai.exceptions import ModelRetry
from pydantic_ai.messages import BinaryContent
from pydantic_ai.models._transport_errors import redact_echoed_header_value
from pydantic_ai.tools import Tool

try:
    from bs4 import BeautifulSoup, Tag
    from bs4.element import Comment, Doctype, NavigableString, PageElement
    from markdownify import MarkdownConverter
except ImportError as _import_error:
    raise ImportError(
        'Please install `markdownify` to use the web fetch tool, '
        'you can use the `web-fetch` optional group — `pip install "pydantic-ai-slim[web-fetch]"`'
    ) from _import_error

__all__ = ('OutgoingRequest', 'PerRequestHeadersFunc', 'WebFetchResult', 'web_fetch_tool')

_EXCESSIVE_NEWLINES_RE = re.compile(r'\n{3,}')
# `HTMLParser`'s tag grammar in current CPython patch releases, with each separator run matched by
# one character class so the match takes constant memory. Attribute names skip the parser's
# lookbehind, so these never count fewer attributes or separators than the parser does.
_HTML_TAG_NAME_RE = re.compile(r'[a-zA-Z][^\t\n\r\f />]*')
_HTML_TAG_SEPARATORS_RE = re.compile(r'[\t\n\r\f /]*')
_HTML_TAG_ATTRIBUTE_RE = re.compile(
    r'[^\t\n\r\f />][^\t\n\r\f /=>]*'
    r'(?:[\t\n\r\f ]*=[\t\n\r\f ]*(?:\'[^\']*\'|"[^"]*"|(?![\'"])[^>\t\n\r\f ]*))?'
)
_WHITESPACE_RUN_RE = re.compile(r'[\t \r\n]+')
_LINE_WITH_CONTENT_RE = re.compile(r'^(.*)', flags=re.MULTILINE)
# `markdownify`'s stub doesn't declare its per-tag `convert_<tag>` methods, which it looks up by name.
_upstream_convert_li: Callable[[MarkdownConverter, Tag, str, set[str]], str] = getattr(MarkdownConverter, 'convert_li')
_upstream_convert_td: Callable[[MarkdownConverter, Tag, str, set[str]], str] = getattr(MarkdownConverter, 'convert_td')
_upstream_convert_th: Callable[[MarkdownConverter, Tag, str, set[str]], str] = getattr(MarkdownConverter, 'convert_th')
_upstream_process_text: Callable[[MarkdownConverter, NavigableString, set[str] | None], str] = getattr(
    MarkdownConverter, 'process_text'
)
_upstream_get_conv_fn: Callable[[MarkdownConverter, str], Callable[[Tag, str, set[str]], str] | None] = getattr(
    MarkdownConverter, 'get_conv_fn'
)
_DECIMAL_CHARREF_RE = re.compile(r'&#([0-9]+)')
_TITLE_OPEN_RE = re.compile(r'<title', re.IGNORECASE)
_TITLE_CLOSE_RE = re.compile(r'</title>', re.IGNORECASE)
_HTML_HEADING_RE = re.compile(r'h\d+')
_MAX_DOWNLOAD_BYTES = 50 * 1024 * 1024
# This rejects 15 nested `<dd>` tags with 300k short lines before 600 KB of HTML expands
# to ~19 MB of Markdown (0.7 s in a local conversion benchmark).
_MAX_HTML_CONVERSION_COST = 20_000_000
# Bound parsing and conversion work by parser events (tags, attributes, entities, comments)
# before building the tree. A 2.9 MB Wikipedia article has ~100k events and converts in ~3 s;
# 500k events of `<p>x</p>` take ~20 s.
_MAX_HTML_MARKUP_EVENTS = 500_000
# `html.parser` loops once per `<` or `&`, including ones that produce no event (`< `, `</>`).
# The same Wikipedia article has ~50k of them.
_MAX_HTML_MARKUP_DELIMITERS = 500_000
# `html.parser` matches a whole start or end tag before any handler runs, taking memory per
# attribute (a 1.9 MB tag with 500k attributes peaks at ~300-490 MiB on CPython 3.11-3.15) and per
# whitespace or `/` character between them (~140-220 bytes each).
_MAX_HTML_TAG_ATTRIBUTES = 2_000
_MAX_HTML_TAG_SEPARATORS = 100_000
# Unchanged text is copied much faster: 10 MB inside 300 `<div>` tags took ~0.85 s,
# despite ~2.8 billion estimated character copies. Budget those separately.
_MAX_HTML_TEXT_SCAN_COST = 5_000_000_000
# Reserve most of AnyIO's default 40 worker slots for other tools during HTML conversion.
_MAX_CONCURRENT_HTML_CONVERSIONS = 4
_HTML_CONVERSION_LIMITER: RunVar[anyio.Semaphore] = RunVar('_HTML_CONVERSION_LIMITER')
# With no `max_content_length`, JSON whose indented form passes this many characters is returned as
# fetched, so formatting work is bounded by this length rather than by nesting depth times body size.
_MAX_JSON_FORMATTED_LENGTH = 20_000_000


class WebFetchResult(TypedDict):
    """Result of fetching a web page."""

    url: str
    """The URL that was fetched."""
    title: str
    """The page title, or empty string if not found."""
    content: str
    """The page content converted to markdown."""


@dataclass
class WebFetchLocalTool:
    """Fetches a URL and converts the response to markdown."""

    _: KW_ONLY

    max_content_length: int | None
    """Maximum character length of returned content. None for no limit."""

    allow_local_urls: bool
    """Whether to allow fetching from private/local IP addresses."""

    timeout: int
    """Request timeout in seconds."""

    max_download_bytes: int | None = field(default=_MAX_DOWNLOAD_BYTES)
    """Maximum size in bytes of the response body to download. None for no limit."""

    allowed_domains: list[str] | None = field(default=None)
    """Only fetch from these domains (exact hostname match, ignoring case, a trailing dot, and IDNA spelling).

    Raises `ModelRetry` on violation.
    """

    blocked_domains: list[str] | None = field(default=None)
    """Never fetch from these domains (exact hostname match, ignoring case, a trailing dot, and IDNA spelling).

    Raises `ModelRetry` on violation.
    """

    headers: dict[str, str] | None = field(default=None)
    """Additional HTTP headers to include in the request.

    The model controls the URL, so use `allowed_domains` when these include credentials.
    """

    per_request_headers: PerRequestHeadersFunc | None = field(default=None)
    """A sync or async function that returns headers to add to each request, redirects included.

    The model controls the URL, so check `request.url` before the function adds a credential.
    See the `per_request_headers` argument of [`web_fetch_tool`][pydantic_ai.common_tools.web_fetch.web_fetch_tool].
    """

    async def __call__(self, url: str) -> WebFetchResult | BinaryContent:
        """Fetches the content of a web page at the given URL and returns it as markdown.

        For textual content (HTML, JSON, plain text), returns a
        [`WebFetchResult`][pydantic_ai.common_tools.web_fetch.WebFetchResult].
        For binary content (PDF, images, etc.), returns a
        [`BinaryContent`][pydantic_ai.messages.BinaryContent] so the model can
        process it natively.

        Args:
            url: The URL to fetch.

        Returns:
            The fetched page content.
        """
        request_headers = {'Accept': 'text/markdown, text/html;q=0.9, */*;q=0.8'}
        if self.headers:
            request_headers.update(self.headers)

        try:
            response = await safe_download(
                url,
                allow_local=self.allow_local_urls,
                timeout=self.timeout,
                headers=request_headers,
                allowed_domains=self.allowed_domains,
                blocked_domains=self.blocked_domains,
                max_bytes=self.max_download_bytes,
                per_request_headers=self.per_request_headers,
            )
        # The model picks the URL, so every way one can be bad has to come back as something it can
        # act on. `InvalidURL` (an IDNA hostname httpx2 rejects, say) subclasses neither `ValueError`
        # nor `HTTPError`, so it needs naming separately.
        except (ValueError, httpx2.InvalidURL, httpx2.HTTPStatusError, httpx2.RequestError) as e:
            raise ModelRetry(f'Failed to fetch {url}: {redact_echoed_header_value(str(e))}') from e

        media_type = response.headers.get('content-type', '')
        media_type = media_type.split(';')[0].strip().lower()

        if media_type and not is_text_like_media_type(media_type):
            return BinaryContent(data=response.content, media_type=media_type)

        title = ''

        # Decoding costs time proportional to the (server-controlled) body, so run it in a worker
        # thread rather than on the event loop.
        text = await run_in_executor(_decode_text, response)

        match media_type:
            case 'text/markdown' | 'text/x-markdown':
                content = text
            case '' | 'text/html' | 'application/xhtml+xml':
                # Parsing and converting is CPU-bound and scales with the (server-controlled) body
                # size, so run it in a worker thread rather than on the event loop.
                limiter = _HTML_CONVERSION_LIMITER.get(None)
                if limiter is None:
                    limiter = anyio.Semaphore(_MAX_CONCURRENT_HTML_CONVERSIONS)
                    _HTML_CONVERSION_LIMITER.set(limiter)
                try:
                    async with limiter:
                        title, content = await run_in_executor(_convert_html, text)
                except RecursionError as e:
                    # `markdownify` walks the document recursively, so a page nested deeper than the
                    # interpreter's recursion limit can't be converted; let the model try elsewhere.
                    raise ModelRetry(f'Failed to convert {url}: the HTML is nested too deeply') from e
                except ModelRetry as e:
                    raise ModelRetry(f'Failed to convert {url}: {e}') from e
            case 'application/json':
                # Indentation grows with nesting depth, so the formatted document can be far larger
                # than the body: format it in a worker thread, and only as much as will be returned.
                content = await run_in_executor(_format_json, text, self.max_content_length)
            case _:
                content = text

        content = _clean_whitespace(content)

        if self.max_content_length is not None and len(content) > self.max_content_length:
            content = content[: self.max_content_length] + '\n\n[Content truncated]'

        return WebFetchResult(url=url, title=title, content=content)


# Python codec names (as `codecs.lookup(label).name` reports them) for the text encodings in the
# WHATWG Encoding Standard. Other registered codecs (`punycode`, `rot_13`, `idna`, ...) aren't web
# text encodings, and some take quadratic time to decode.
_WEB_TEXT_CODECS = frozenset(
    {
        'utf-8', 'utf-16', 'utf-16-le', 'utf-16-be', 'ascii', 'big5', 'big5hkscs', 'euc_jp', 'euc_kr',
        'gb2312', 'gbk', 'gb18030', 'iso2022_jp', 'shift_jis', 'koi8-r', 'koi8-u', 'mac-roman',
        'mac-cyrillic', 'tis-620', 'cp866', 'cp874', *(f'cp{n}' for n in range(1250, 1259)),
        *(f'iso8859-{n}' for n in (1, 2, 3, 4, 5, 6, 7, 8, 10, 13, 14, 15, 16)),
    }
)  # fmt: skip


def _decode_text(response: httpx2.Response) -> str:
    """Decode the body with the charset the server declared, or UTF-8 if it declared none or a non-web one."""
    # `response.encoding` only reports a charset label Python knows, so the lookup can't fail.
    encoding = response.encoding or 'utf-8'
    if codecs.lookup(encoding).name not in _WEB_TEXT_CODECS:
        encoding = 'utf-8'
    return response.content.decode(encoding, errors='replace')


def _format_json(text: str, max_length: int | None) -> str:
    r"""Pretty-print a JSON body in a code block, stopping once the result is longer than `max_length`.

    Non-ASCII characters stay literal, so each counts once toward `max_length` rather than as a
    `\uXXXX` escape. `DEL` and lone surrogates stay escaped.

    A stopped result ends in a value or bracket rather than indentation, so stripping its ends keeps
    it longer than `max_length`, and truncating it gives the same content as truncating the whole
    document. With no `max_length`, the body is returned as-is once the result passes
    `_MAX_JSON_FORMATTED_LENGTH`, as is a body that doesn't parse or is nested deeper than the
    interpreter's recursion limit.
    """
    limit = _MAX_JSON_FORMATTED_LENGTH if max_length is None else max_length
    try:
        parsed = json.loads(text)
        content = io.StringIO()
        content.write('```json\n')
        for chunk in json.JSONEncoder(indent=2, ensure_ascii=False).iterencode(parsed):
            # UTF-8 can't encode a lone surrogate, so `backslashreplace` writes its `\uXXXX` escape. `DEL` is
            # ASCII, so it needs its own `replace`. Other ASCII chunks skip the round trip.
            if not chunk.isascii() or '\x7f' in chunk:
                chunk = chunk.replace('\x7f', r'\u007f').encode('utf-8', 'backslashreplace').decode()
            content.write(chunk)
            if content.tell() > limit and not chunk.endswith((' ', '\n')):
                return text if max_length is None else content.getvalue()
        content.write('\n```')
        return content.getvalue()
    except (json.JSONDecodeError, ValueError, RecursionError):
        return text


class _HTMLMarkupBudget(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self.count = 0

    def _count(self, amount: int = 1) -> None:
        self.count += amount
        if self.count > _MAX_HTML_MARKUP_EVENTS:
            raise ModelRetry('the document is too complex')

    def _check_tag(self, name_start: int) -> int:
        name = _HTML_TAG_NAME_RE.match(self.rawdata, name_start)
        assert name is not None
        position, attributes, separator_count = name.end(), 0, 0
        while True:
            separators = _HTML_TAG_SEPARATORS_RE.match(self.rawdata, position)
            assert separators is not None
            separator_count += separators.end() - position
            if separator_count > _MAX_HTML_TAG_SEPARATORS:
                raise ModelRetry('the document is too complex')
            attribute = _HTML_TAG_ATTRIBUTE_RE.match(self.rawdata, separators.end())
            if attribute is None:
                return attributes
            attributes += 1
            if attributes > _MAX_HTML_TAG_ATTRIBUTES:
                raise ModelRetry('the document is too complex')
            position = attribute.end()

    def check_for_whole_start_tag(self, i: int) -> int:
        self._check_tag(i + 1)
        return super().check_for_whole_start_tag(i)

    def parse_endtag(self, i: int) -> int:
        if self.rawdata.find('>', i + 2) != -1 and _HTML_TAG_NAME_RE.match(self.rawdata, i + 2):
            # `handle_endtag` doesn't report end-tag attributes, so charge the walked ones here.
            self._count(self._check_tag(i + 2))
        return super().parse_endtag(i)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self._count(1 + len(attrs))

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self._count(1 + len(attrs))

    def handle_endtag(self, tag: str) -> None:
        self._count()

    def handle_comment(self, data: str) -> None:
        self._count()

    def handle_decl(self, decl: str) -> None:
        self._count()

    def unknown_decl(self, data: str) -> None:
        self._count()

    def handle_pi(self, data: str) -> None:
        self._count()

    def handle_entityref(self, name: str) -> None:
        self._count()

    def handle_charref(self, name: str) -> None:
        self._count()


def _convert_html(html: str) -> tuple[str, str]:
    """Return the raw `<title>` text (empty if there is none) and the markdown conversion of the HTML."""
    if html.count('<') + html.count('&') > _MAX_HTML_MARKUP_DELIMITERS:
        raise ModelRetry('the document is too complex')
    try:
        soup = _parse_html(html)
    except ValueError:
        # `int()` raises on a decimal character reference with more digits than
        # `sys.get_int_max_str_digits()`, in `bs4`'s text handling and in `html.unescape` for
        # attribute values. Parse again with each such reference shortened to one that reads as the
        # same character: drop its leading zeros, and of more than 7 significant digits keep 8, which
        # stay above U+10FFFF and so read as U+FFFD. The rewrite also shortens such references in
        # raw-text elements like `<xmp>`, which show them as written, but only a page that raised
        # takes this path.
        soup = _parse_html(
            _DECIMAL_CHARREF_RE.sub(
                lambda ref: ref[0] if _is_parsable_decimal(ref[1]) else '&#' + (ref[1].lstrip('0')[:8] or '0'),
                html,
            )
        )
    converter = _MarkdownConverter(strip=['img'])
    _HTMLConversionEstimate(converter).check(soup)
    return _extract_title(html), converter.convert_soup(soup)


def _parse_html(html: str) -> BeautifulSoup:
    budget = _HTMLMarkupBudget()
    budget.feed(html)
    budget.close()
    return BeautifulSoup(html, 'html.parser')


# Depth, indent depth, indent width, and whether the node is inline, unformatted, and inside `<pre>`.
_HTMLWalkContext: TypeAlias = tuple[int, int, int, bool, bool, bool]


class _HTMLConversionEstimate:
    """Estimates `markdownify`'s work on a parsed document, and raises `ModelRetry` once it passes a budget.

    `markdownify` repeatedly scans each descendant's converted text as it walks back up the
    tree. Blockquotes, definition items, and list items also indent every line at each level.
    Estimate scans beyond 16 levels and indentation at any depth before conversion so a small,
    deeply nested page cannot produce a huge intermediate string or hold the GIL for seconds.
    """

    def __init__(self, converter: _MarkdownConverter) -> None:
        self.converter = converter
        self.cost = 0
        self.text_scan_cost = 0
        self.link_probe_cost = 0
        self.nodes: list[PageElement] = []
        self.contentful: set[int] = set()
        self.text_metrics: dict[int, tuple[int, int]] = {}
        self.direct_link_text: dict[int, str] = {}
        self.anchors: list[tuple[Tag, int, bool]] = []
        self.videos: list[tuple[Tag, int, bool]] = []
        self.code_tags: list[tuple[Tag, int, bool]] = []
        self.headings: list[tuple[Tag, int, bool]] = []
        self.rows: list[Tag] = []
        self.subtree_sizes: dict[int, int] = {}
        self.first_sources: dict[int, str] = {}
        self.descendant_td: set[int] = set()

    def check(self, soup: BeautifulSoup) -> None:
        self._walk(soup)
        self._measure_subtrees()
        self._charge_anchors()
        self._charge_code_and_headings()
        self._charge_rows()
        self._charge_videos()

    @staticmethod
    def _check_limit(cost: int, limit: int) -> None:
        if cost > limit:
            raise ModelRetry('the document is too complex')

    def _walk(self, soup: BeautifulSoup) -> None:
        pending: list[tuple[PageElement, _HTMLWalkContext]] = [(soup, (0, 0, 0, False, False, False))]
        while pending:
            node, context = pending.pop()
            self.nodes.append(node)
            if node.next_sibling is not None:
                pending.append((node.next_sibling, context))
            match node:
                case Comment() | Doctype():
                    continue
                case Tag():
                    self._visit_tag(node, context, pending)
                case _:
                    assert isinstance(node, NavigableString)
                    self._visit_text(node, context)
            if self.cost > _MAX_HTML_CONVERSION_COST or self.text_scan_cost > _MAX_HTML_TEXT_SCAN_COST:
                raise ModelRetry('the document is too complex')

    def _visit_tag(
        self, tag: Tag, context: _HTMLWalkContext, pending: list[tuple[PageElement, _HTMLWalkContext]]
    ) -> None:
        depth, indent_depth, indent_width, inline, noformat, in_pre = context
        depth += 1
        if tag.name == 'li' or (tag.name in ('blockquote', 'dd') and not inline):
            indent_depth += 1
            indent_width += self._indent_step(tag)
        # A tag can emit line breaks even without any text children (for example, `<br>`).
        self.cost += indent_width + indent_depth
        work = 8 * (indent_depth + 1)
        if tag.name in ('td', 'th'):
            colspan_attr = tag.get('colspan')
            digits = (
                colspan_attr.lstrip('0') if isinstance(colspan_attr, str) and _is_parsable_decimal(colspan_attr) else ''
            )
            colspan = min(1000, int(digits[:4] or '1'))
            # A first-row cell can also generate two full-width header lines.
            work += 8 * colspan
            self.cost += 8 * colspan
        match tag.name:
            case 'a' if depth > 16:
                self.anchors.append((tag, depth, noformat))
            case 'video':
                self.videos.append((tag, depth, inline))
            case 'code' | 'kbd' | 'samp' if depth > 16:
                self.code_tags.append((tag, depth, noformat))
            case 'h1' | 'h2' if depth > 16:
                self.headings.append((tag, depth, inline))
            case 'tr':
                self.rows.append(tag)
            case _:
                pass
        if tag.contents:
            child_inline = inline or tag.name in ('td', 'th') or _HTML_HEADING_RE.match(tag.name) is not None
            child_noformat = noformat or tag.name in ('pre', 'code', 'kbd', 'samp')
            child_in_pre = in_pre or tag.name == 'pre'
            child_context = (depth, indent_depth, indent_width, child_inline, child_noformat, child_in_pre)
            pending.append((tag.contents[0], child_context))
        self.cost += max(depth - 16, 0) * work

    @staticmethod
    def _indent_step(tag: Tag) -> int:
        """Return the indent width a list item, blockquote, or definition item adds to each line."""
        parent = tag.parent
        if tag.name != 'li' or not isinstance(parent, Tag) or parent.name != 'ol':
            return 4
        start_attr = parent.get('start')
        start_digits = 1
        if isinstance(start_attr, str) and _is_parsable_decimal(start_attr):
            start_digits = len(start_attr.lstrip('0')) or 1
        return max(start_digits, len(str(len(parent.contents)))) + 3

    def _visit_text(self, text: NavigableString, context: _HTMLWalkContext) -> None:
        depth, indent_depth, indent_width, inline, noformat, in_pre = context
        parent_tags: set[str] = {'pre', '_noformat'} if in_pre else {'_noformat'} if noformat else set()
        converted_text = self.converter.process_text(text, parent_tags)
        self.text_metrics[id(text)] = (len(converted_text), converted_text.count('`'))
        self.direct_link_text[id(text)] = converted_text
        if converted_text.strip():
            self.contentful.add(id(text))
        # Inline and preformatted containers can discard these lines before an outer tag
        # sees them; the converter's output meter charges what actually survives.
        if not inline and not in_pre:
            self.cost += (indent_depth + indent_width) * converted_text.count('\n')
            self.text_scan_cost += max(depth - 16, 0) * len(converted_text)

    def _measure_subtrees(self) -> None:
        video_inline = {id(node): inline for node, _, inline in self.videos}
        for node in reversed(self.nodes):
            if isinstance(node, Tag):
                self._measure_tag(node, video_inline)

    def _measure_tag(self, tag: Tag, video_inline: dict[int, bool]) -> None:
        tag_id = id(tag)
        self.subtree_sizes[tag_id] = 1
        text_length = backticks = 0
        if tag.name == 'td':
            self.descendant_td.add(tag_id)
        if tag.name == 'source' and tag.has_attr('src'):
            self.first_sources[tag_id] = str(tag.get('src') or '')
        for child in tag.contents:
            child_id = id(child)
            self.subtree_sizes[tag_id] += self.subtree_sizes.get(child_id, 1)
            child_length, child_backticks = self.text_metrics.get(child_id, (0, 0))
            text_length += child_length
            backticks += child_backticks
            if child_id in self.contentful:
                self.contentful.add(tag_id)
            if child_id in self.descendant_td:
                self.descendant_td.add(tag_id)
            if tag_id not in self.first_sources and child_id in self.first_sources:
                self.first_sources[tag_id] = self.first_sources[child_id]
        self.text_metrics[tag_id] = (text_length, backticks)
        if self._converts_to_content(tag, video_inline):
            self.contentful.add(tag_id)

    def _converts_to_content(self, tag: Tag, video_inline: dict[int, bool]) -> bool:
        """Whether `markdownify` emits content for the tag even when its text is blank."""
        if tag.name in ('hr', 'q', 'td', 'th', 'tr'):
            return True
        return (
            tag.name == 'video'
            and not video_inline[id(tag)]
            and bool(tag.get('src') or tag.get('poster') or self.first_sources.get(id(tag)))
        )

    def _charge_anchors(self) -> None:
        for anchor, depth, noformat in self.anchors:
            href = anchor.get('href')
            if not href or noformat or not any(id(child) in self.contentful for child in anchor.contents):
                continue
            title = str(anchor.get('title') or '')
            if title or not self._probe_autolink(anchor, href):
                self.text_scan_cost += (depth - 16) * (len(str(href)) + len(title) + title.count('"'))
            self._check_limit(self.text_scan_cost, _MAX_HTML_TEXT_SCAN_COST)

    def _probe_autolink(self, anchor: Tag, href: object) -> bool:
        """Whether `markdownify` renders the anchor as an autolink, which adds no `href` or title to its text."""
        # Keep only direct child references. Flattening text fragments at every
        # transparent ancestor would retain depth * fragment-count references.
        link_nodes: list[PageElement] = [anchor]
        for child in anchor.descendants:
            if isinstance(child, (Comment, Doctype)):
                continue
            self.cost += 8
            self._check_limit(self.cost, _MAX_HTML_CONVERSION_COST)
            if isinstance(child, Tag) and _lookup_conv_fn(self.converter, child.name) is not None:
                return False
            link_nodes.append(child)
        rendered: dict[int, str] = {}
        for child in reversed(link_nodes):
            if isinstance(child, Tag):
                rendered[id(child)] = self._render_link_tag(child, rendered)
            else:
                rendered[id(child)] = self.direct_link_text[id(child)]
        candidate = rendered[id(anchor)]
        self.link_probe_cost += len(candidate)
        self._check_limit(self.link_probe_cost, _MAX_HTML_TEXT_SCAN_COST)
        return candidate.strip().replace(r'\_', '_') == href

    def _render_link_tag(self, tag: Tag, rendered: dict[int, str]) -> str:
        child_strings: list[str] = []
        for child in tag.contents:
            child_string = rendered.pop(id(child), '')
            if child_string:
                child_strings.append(child_string)
        if len(child_strings) <= 1:
            return child_strings[0] if child_strings else ''
        # Match markdownify's collapse at *each* tag boundary. A flat
        # leaf join is different when a nested child is all newlines.
        parts = ['']
        for child_string in child_strings:
            self.link_probe_cost += len(child_string)
            self._check_limit(self.link_probe_cost, _MAX_HTML_TEXT_SCAN_COST)
            leading_count = len(child_string) - len(child_string.lstrip('\n'))
            trailing_count = len(child_string) - len(child_string.rstrip('\n'))
            if leading_count == len(child_string):
                trailing_count = 0
            leading = child_string[:leading_count]
            middle = child_string[leading_count : len(child_string) - trailing_count]
            trailing = child_string[len(child_string) - trailing_count :] if trailing_count else ''
            if parts[-1] and leading:
                previous = parts.pop()
                leading = '\n' * min(2, max(len(previous), len(leading)))
            parts.extend((leading, middle, trailing))
        text = ''.join(parts)
        self.link_probe_cost += len(text)
        self._check_limit(self.link_probe_cost, _MAX_HTML_TEXT_SCAN_COST)
        return text

    def _charge_code_and_headings(self) -> None:
        for tag, depth, noformat in self.code_tags:
            if not noformat:
                self.text_scan_cost += (depth - 16) * 2 * self.text_metrics[id(tag)][1]
        for tag, depth, inline in self.headings:
            if not inline:
                self.text_scan_cost += (depth - 16) * self.text_metrics[id(tag)][0]
        self._check_limit(self.text_scan_cost, _MAX_HTML_TEXT_SCAN_COST)

    def _charge_rows(self) -> None:
        for row in self.rows:
            self.cost += 8 * self.subtree_sizes[id(row)]
            parent = row.parent
            if isinstance(parent, Tag) and parent.name == 'thead' and id(row) in self.descendant_td:
                self.cost += 8 * self.subtree_sizes[id(parent)]
            elif (
                isinstance(parent, Tag)
                and parent.name == 'tbody'
                and row.find_previous_sibling() is None
                and isinstance(parent.parent, Tag)
            ):
                self.cost += 8 * self.subtree_sizes[id(parent.parent)]
            self._check_limit(self.cost, _MAX_HTML_CONVERSION_COST)

    def _charge_videos(self) -> None:
        for video, depth, inline in self.videos:
            if inline:
                continue
            src = video.get('src')
            if not src:
                # `markdownify` searches descendants for the first source without its own URL.
                self.cost += 8 * self.subtree_sizes[id(video)]
                src = self.first_sources.get(id(video))
            if depth > 16:
                self.text_scan_cost += (depth - 16) * (len(str(src or '')) + len(str(video.get('poster') or '')))
            self._check_limit(self.cost, _MAX_HTML_CONVERSION_COST)
            self._check_limit(self.text_scan_cost, _MAX_HTML_TEXT_SCAN_COST)


class _MarkdownConverter(MarkdownConverter):
    r"""`markdownify`'s converter with linear-time replacements for its super-linear steps.

    Three of its steps take time quadratic in a run of server-controlled input, and the regex
    ones hold the GIL while they run, so a worker thread doesn't shield the event loop from them:

    - text outside `<pre>` is normalized with `[\t \r\n]*[\r\n][\t \r\n]*`, which restarts at
      every character of a long run of spaces that has no newline;
    - `<pre>` blocks are stripped with `[ \n]*$`, which does the same on a run of spaces that
      isn't at the very end;
    - each `<li>` in an `<ol>` is numbered by counting all of its previous siblings.

    Each formatting override produces exactly what the upstream step produces. The conversion
    hook stops once generated output or repeated scans exceed the measured work budgets.
    """

    def __init__(self, **options: Any):
        super().__init__(**options)
        self._ol_indexes: dict[int, int] = {}
        self._conversion_cost = 0
        self._text_scan_cost = 0

    def get_conv_fn(self, tag_name: str) -> Callable[[Tag, str, set[str]], str]:
        convert_fn = _lookup_conv_fn(self, tag_name)

        def budgeted_convert(el: Tag, text: str, parent_tags: set[str]) -> str:
            result = convert_fn(el, text, parent_tags) if convert_fn is not None else text
            self._conversion_cost += max(len(result) - len(text), 0)
            if el.name in ('blockquote', 'dd', 'li'):
                self._conversion_cost += result.count('\n')
            self._text_scan_cost += len(result)
            if self._conversion_cost > _MAX_HTML_CONVERSION_COST or self._text_scan_cost > _MAX_HTML_TEXT_SCAN_COST:
                raise ModelRetry('the document is too complex')
            return result

        return budgeted_convert

    def process_text(self, el: NavigableString, parent_tags: set[str] | None = None) -> str:
        # Collapse whitespace runs ahead of time, the way upstream's regexes would, so they only
        # ever see runs of one character. Upstream reads the node's text and its neighbours, so
        # hand it a detached stand-in carrying the same links rather than editing the tree:
        # `replace_with` has to find the node among its siblings, which is linear per node.
        if 'pre' not in (parent_tags or ()):
            normalized = _WHITESPACE_RUN_RE.sub(_collapse_whitespace_run, el)
            if normalized != el:
                stand_in = type(el)(normalized)
                stand_in.parent = el.parent
                stand_in.previous_sibling = el.previous_sibling
                stand_in.next_sibling = el.next_sibling
                el = stand_in
        return _upstream_process_text(self, el, parent_tags)

    def convert_pre(self, el: Tag, text: str, parent_tags: set[str]) -> str:
        # Mirrors upstream with its default `strip_pre='strip'` applied linearly; the code language
        # options upstream consults here are never set on this converter.
        if not text:
            return ''
        return f'\n\n```\n{_strip_pre(text)}\n```\n\n'

    def convert_li(self, el: Tag, text: str, parent_tags: set[str]) -> str:
        parent = el.parent
        if parent is None or parent.name != 'ol':
            return _upstream_convert_li(self, el, text, parent_tags)
        # The rest mirrors upstream's ordered-list branch, with the sibling count replaced by
        # a per-list index.
        text = (text or '').strip()
        if not text:
            return '\n'
        if id(el) not in self._ol_indexes:
            # Upstream counts each item's previous siblings, which is quadratic per list; index
            # the list once instead.
            index = 0
            for child in parent.children:
                if isinstance(child, Tag) and child.name == 'li':
                    self._ol_indexes[id(child)] = index
                    index += 1
        bullet = self._ordered_list_bullet(el, parent)
        bullet_indent = ' ' * len(bullet)
        if len(bullet_indent) * text.count('\n') > _MAX_HTML_CONVERSION_COST:
            raise ModelRetry('the document is too complex')

        def indent_line(match: re.Match[str]) -> str:
            line = match.group(1)
            return bullet_indent + line if line else ''

        text = _LINE_WITH_CONTENT_RE.sub(indent_line, text)
        return f'{bullet}{text[len(bullet) :]}\n'

    def _ordered_list_bullet(self, el: Tag, parent: Tag) -> str:
        index = self._ol_indexes[id(el)]
        start_attr = parent.get('start')
        # Upstream checks `isnumeric()` before `int()`, which raises on digits like `²` and on too
        # many digits; treat those as no start rather than letting the page abort the run.
        start = int(start_attr) if isinstance(start_attr, str) and _is_parsable_decimal(start_attr) else 1
        try:
            return f'{start + index}. '
        except ValueError:
            # A start `int()` parses can still take an item's number past the digits `str()` writes;
            # number that item as if the list had no start.
            return f'{index + 1}. '

    def convert_td(self, el: Tag, text: str, parent_tags: set[str]) -> str:
        self._drop_unparsable_colspan(el)
        return _upstream_convert_td(self, el, text, parent_tags)

    def convert_th(self, el: Tag, text: str, parent_tags: set[str]) -> str:
        self._drop_unparsable_colspan(el)
        return _upstream_convert_th(self, el, text, parent_tags)

    @staticmethod
    def _drop_unparsable_colspan(cell: Tag) -> None:
        # Upstream checks `isdigit()` before `int()`, which raises on digits like `²` and on too many
        # digits. Without the attribute the cell spans one column, as for any other non-number.
        # `convert_tr` reads its cells' `colspan` again, but only after converting them.
        colspan = cell.get('colspan')
        if isinstance(colspan, str) and not _is_parsable_decimal(colspan):
            del cell['colspan']


def _lookup_conv_fn(converter: MarkdownConverter, tag_name: str) -> Callable[[Tag, str, set[str]], str] | None:
    """Look up `markdownify`'s conversion function for a tag, treating an `<hN>` whose level `int()` rejects as unknown.

    Upstream parses any `<hN>` level with `int()`, which raises on too many digits.
    """
    heading = _HTML_HEADING_RE.match(tag_name)
    if heading is not None and not _is_parsable_decimal(heading.group()[1:]):
        return None
    return _upstream_get_conv_fn(converter, tag_name)


def _is_parsable_decimal(value: str) -> bool:
    """Whether `value` is decimal digits `int()` parses: none like `²`, and no more than `sys.get_int_max_str_digits()`."""
    # The limit is 0 when the interpreter sets none. Compare the length before scanning the digits:
    # every list item or cell that reads a value passes it here again.
    return not 0 < sys.get_int_max_str_digits() < len(value) and value.isdecimal()


def _collapse_whitespace_run(match: re.Match[str]) -> str:
    run = match.group()
    return '\n' if '\n' in run or '\r' in run else ' '


def _strip_pre(text: str) -> str:
    r"""Strip all leading and trailing newlines from a `<pre>` string, like `markdownify.strip_pre`.

    Upstream removes `^[ \n]*\n` and `[ \n]*$`; this walks each end once instead.
    """
    leading = len(text) - len(text.lstrip(' \n'))
    last_newline = text.rfind('\n', 0, leading)
    if last_newline != -1:
        text = text[last_newline + 1 :]
    return text.rstrip(' \n')


def _extract_title(html: str) -> str:
    """Extract the raw text of the first `<title>` element.

    A single forward scan: the first `<title` start and the `</title>` end are matched
    case-insensitively, the `>` closing the start tag literally. Each step either finds its
    marker or settles the result, and the patterns are plain literals with nothing to backtrack
    over, so the cost is linear in the size of the document regardless of how malformed it is.
    """
    opening = _TITLE_OPEN_RE.search(html)
    if opening is None:
        return ''
    open_end = html.find('>', opening.end())
    if open_end == -1:
        return ''
    closing = _TITLE_CLOSE_RE.search(html, open_end + 1)
    if closing is None:
        return ''
    return html[open_end + 1 : closing.start()].strip()


def _clean_whitespace(text: str) -> str:
    """Collapse runs of 3+ newlines into 2 newlines."""
    return _EXCESSIVE_NEWLINES_RE.sub('\n\n', text).strip()


def web_fetch_tool(
    *,
    max_content_length: int | None = 50_000,
    allow_local_urls: bool = False,
    timeout: int = 30,
    max_download_bytes: int | None = _MAX_DOWNLOAD_BYTES,
    allowed_domains: list[str] | None = None,
    blocked_domains: list[str] | None = None,
    headers: dict[str, str] | None = None,
    per_request_headers: PerRequestHeadersFunc | None = None,
) -> Tool[Any]:
    """Creates a web fetch tool that fetches URLs and converts content to markdown.

    This tool uses SSRF protection via [`safe_download`][pydantic_ai.models.safe_download].

    By default, sends `Accept: text/markdown` to request markdown directly from
    servers that support it (e.g. Cloudflare, Vercel, Mintlify). This reduces
    token usage and improves content quality. Falls back to HTML-to-markdown
    conversion when the server doesn't support markdown responses.

    Args:
        max_content_length: Maximum character length of returned content.
            Defaults to 50,000 (~12,500 tokens). Use `None` for no limit.
        allow_local_urls: Whether to allow fetching from private/local IP addresses.
            Defaults to `False`.
        timeout: Request timeout in seconds. Defaults to 30.
        max_download_bytes: Maximum size in bytes of the response body to download, applied
            before the body is buffered. Defaults to 50 MiB. Use `None` for no limit, which
            lets a response of any size be read into memory.
        allowed_domains: Only fetch from these domains (exact hostname match, ignoring case and a
            trailing dot). Raises `ModelRetry` on violation.
        blocked_domains: Never fetch from these domains (exact hostname match, ignoring case and a
            trailing dot; an IP address matches in any spelling of it). Raises `ModelRetry` on violation.
        headers: Additional HTTP headers to include in requests.
            Overrides the default `Accept: text/markdown` header if `Accept` is provided.
            The URL is controlled by the model, so a credential configured here (e.g.
            `Authorization`) can be sent to any URL the model requests that passes the
            domain filters, which match the hostname only, not scheme or port. On
            redirects, configured sensitive headers (`Authorization`, `Cookie`,
            `Proxy-Authorization`) are only forwarded to the same origin (scheme,
            host, and port) or a same-host http→https upgrade on the default ports.
        per_request_headers: A sync or async function that returns headers to add to each request
            the tool sends, for headers that must be computed per request, such as an HTTP message
            signature. It is called before each request, redirects included, once the request's
            host has passed the domain filters and address checks, with an
            [`OutgoingRequest`][pydantic_ai.models.OutgoingRequest] whose URL names
            that host. The headers it returns are added to that request only. It cannot set `Host`.
            From the first redirect that leaves the origin on, other than an `http` to `https`
            upgrade on the same host and default ports, the `Authorization`, `Cookie` and
            `Proxy-Authorization` headers it returns are dropped, as they are from `headers`; other
            headers it returns are sent to whatever host the request names. A `ValueError` or httpx
            error the function raises reaches the model as a `ModelRetry` carrying its message, in
            which the value in an `Illegal header value` or `Invalid header value` error from the
            HTTP client is replaced with `[redacted]`; any other exception, a returned `Host` or a
            return value that isn't a mapping included, ends the run.
    """
    return Tool[Any](
        WebFetchLocalTool(
            max_content_length=max_content_length,
            allow_local_urls=allow_local_urls,
            timeout=timeout,
            max_download_bytes=max_download_bytes,
            allowed_domains=allowed_domains,
            blocked_domains=blocked_domains,
            headers=headers,
            per_request_headers=per_request_headers,
        ).__call__,
        name='web_fetch',
        description='Fetches the content of a web page at the given URL and returns it as markdown or binary content.',
    )
