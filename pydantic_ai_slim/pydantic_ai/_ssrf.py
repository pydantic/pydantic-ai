"""SSRF (Server-Side Request Forgery) protection for URL downloads.

This module provides security measures to prevent SSRF attacks when downloading
content from URLs. It validates protocols, resolves hostnames to IP addresses,
and blocks requests to private/internal networks and cloud metadata endpoints.
"""

from __future__ import annotations

import ipaddress
import socket
import zlib
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import TYPE_CHECKING
from urllib.parse import ParseResult, unquote, urljoin, urlparse, urlunparse

import httpx2

from ._http import create_async_httpx2_client, legacy_httpx as _legacy_httpx
from ._utils import run_in_executor

if TYPE_CHECKING:
    from .capabilities.egress import EgressProxy, EgressProxyParam

__all__ = ['safe_download']

_DOWNLOAD_EXCEEDS_TEMPLATE = 'Download exceeds the maximum size of {max_bytes} bytes.'
# Bounded downloads only negotiate encodings we can size-limit while streaming.
# Brotli/Zstandard can expand a few compressed bytes into multi-MiB output in one
# decoder step, and `deflate` has to be buffered whole before its zlib-wrapped vs raw
# framing can be told apart, so all three are excluded from Accept-Encoding and
# rejected if a server still returns them.
_BOUNDED_ACCEPT_ENCODING = 'identity, gzip'

# Private IP ranges that should be blocked by default (i.e. unless allow_local=True).
# IPv6 transition forms (6to4, NAT64, IPv4-mapped/-compatible, ISATAP) are not listed here;
# they are decoded to their embedded IPv4 by `_embedded_ipv4s()` and checked against this table.
# Teredo and IPv4-translated prefixes are listed whole instead.
_PRIVATE_NETWORKS: tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...] = (
    # IPv4 private ranges
    ipaddress.IPv4Network('0.0.0.0/8'),  # "This" network
    ipaddress.IPv4Network('10.0.0.0/8'),  # Private
    ipaddress.IPv4Network('100.64.0.0/10'),  # CGNAT (RFC 6598), includes Alibaba Cloud metadata
    ipaddress.IPv4Network('127.0.0.0/8'),  # Loopback
    ipaddress.IPv4Network('169.254.0.0/16'),  # Link-local (includes cloud metadata)
    ipaddress.IPv4Network('172.16.0.0/12'),  # Private
    ipaddress.IPv4Network('192.168.0.0/16'),  # Private
    # IPv4 IANA-reserved / special-purpose ranges (not globally routable)
    ipaddress.IPv4Network('192.0.0.0/24'),  # IETF Protocol Assignments (RFC 6890)
    ipaddress.IPv4Network('192.0.2.0/24'),  # TEST-NET-1 (RFC 5737)
    ipaddress.IPv4Network('192.88.99.2/32'),  # 6a44-relay anycast (RFC 6751)
    ipaddress.IPv4Network('198.18.0.0/15'),  # Network benchmarking (RFC 2544)
    ipaddress.IPv4Network('198.51.100.0/24'),  # TEST-NET-2 (RFC 5737)
    ipaddress.IPv4Network('203.0.113.0/24'),  # TEST-NET-3 (RFC 5737)
    ipaddress.IPv4Network('224.0.0.0/4'),  # Multicast (RFC 5771)
    ipaddress.IPv4Network('240.0.0.0/4'),  # Reserved + limited broadcast 255.255.255.255 (RFC 1112)
    # IPv6 private ranges
    ipaddress.IPv6Network('::/128'),  # Unspecified address
    ipaddress.IPv6Network('::1/128'),  # Loopback
    ipaddress.IPv6Network('fe80::/10'),  # Link-local
    ipaddress.IPv6Network('fc00::/7'),  # Unique local address
    ipaddress.IPv6Network('fec0::/10'),  # Site-local, deprecated by RFC 3879
    # IPv6 IANA-reserved / special-purpose ranges
    ipaddress.IPv6Network('::ffff:0:0:0/96'),  # IPv4-translated (RFC 2765, obsoleted), inside IETF-reserved ::/8
    ipaddress.IPv6Network('100::/64'),  # Discard prefix (RFC 6666)
    ipaddress.IPv6Network('100:0:0:1::/64'),  # Dummy prefix (RFC 9780)
    ipaddress.IPv6Network('2001::/23'),  # IETF Protocol Assignments (RFC 2928), less `_PRIVATE_NETWORK_EXCEPTIONS`
    ipaddress.IPv6Network('2001::/32'),  # Teredo tunneling (RFC 4380)
    ipaddress.IPv6Network('2001:2::/48'),  # Benchmarking (RFC 5180)
    ipaddress.IPv6Network('2001:db8::/32'),  # Documentation (RFC 3849)
    ipaddress.IPv6Network('3fff::/20'),  # Documentation (RFC 9637)
    ipaddress.IPv6Network('5f00::/16'),  # Segment Routing (SRv6) SIDs (RFC 9602)
    ipaddress.IPv6Network('ff00::/8'),  # Multicast (RFC 4291)
)

# The globally reachable assignments inside `2001::/23`, which IANA marks not globally reachable
# unless a more specific assignment is. The table does not block these addresses, but an IPv4
# that one embeds is still checked against it.
_PRIVATE_NETWORK_EXCEPTIONS: tuple[ipaddress.IPv6Network, ...] = (
    ipaddress.IPv6Network('2001:1::1/128'),  # Port Control Protocol anycast (RFC 7723)
    ipaddress.IPv6Network('2001:1::2/128'),  # TURN anycast (RFC 8155)
    ipaddress.IPv6Network('2001:1::3/128'),  # DNS-SD Service Registration Protocol anycast (RFC 9665)
    ipaddress.IPv6Network('2001:3::/32'),  # AMT (RFC 7450)
    ipaddress.IPv6Network('2001:4:112::/48'),  # AS112-v6 (RFC 7535)
    ipaddress.IPv6Network('2001:20::/28'),  # ORCHIDv2 (RFC 7343)
    ipaddress.IPv6Network('2001:30::/28'),  # Drone Remote ID entity tags (RFC 9374)
)

# RFC 6052 §2.2: byte offsets (within the 16-byte address) of the embedded IPv4 for each
# standardized NAT64 prefix length, plus the 6to4 (RFC 3056) position. Byte 8 is the
# reserved "u" octet that the IPv4 skips in the shorter NAT64 prefixes.
_NAT64_OFFSETS_BY_PREFIX_LEN: dict[int, tuple[int, int, int, int]] = {
    32: (4, 5, 6, 7),
    40: (5, 6, 7, 9),
    48: (6, 7, 9, 10),
    56: (7, 9, 10, 11),
    64: (9, 10, 11, 12),
    96: (12, 13, 14, 15),
}
_LOW32_OFFSETS = (12, 13, 14, 15)  # IPv4-mapped/-compatible, NAT64 /96, ISATAP, generic
_SIXTOFOUR_OFFSETS = (2, 3, 4, 5)  # 6to4 2002::/16 (bits 16-47)
_ALL_EMBEDDED_OFFSETS: tuple[tuple[int, int, int, int], ...] = (
    *_NAT64_OFFSETS_BY_PREFIX_LEN.values(),
    _SIXTOFOUR_OFFSETS,
)

# NAT64 prefixes paired with the embedding lengths an operator may use within them.
# RFC 6052 well-known prefix is /96-only; the RFC 8215 local-use prefix is a /48 that
# operators may further subnet to /56, /64, or /96.
_NAT64_PREFIXES: tuple[tuple[ipaddress.IPv6Network, tuple[tuple[int, int, int, int], ...]], ...] = (
    (ipaddress.IPv6Network('64:ff9b::/96'), (_NAT64_OFFSETS_BY_PREFIX_LEN[96],)),
    (
        ipaddress.IPv6Network('64:ff9b:1::/48'),
        tuple(_NAT64_OFFSETS_BY_PREFIX_LEN[pl] for pl in (48, 56, 64, 96)),
    ),
)

# ISATAP (RFC 5214) interface identifiers: `::0:5efe:a.b.c.d` and `::200:5efe:a.b.c.d`,
# i.e. bytes 8-11 of the address carry the marker and bytes 12-15 carry the IPv4.
_ISATAP_INTERFACE_IDS = (b'\x00\x00\x5e\xfe', b'\x02\x00\x5e\xfe')

# Teredo (RFC 4380): 2001::/32 carries the client IPv4 in the low 32 bits, XOR'd with
# all-ones (obfuscated). The raw low-32 bytes are meaningless, so it needs its own decode.
_TEREDO_PREFIX = ipaddress.IPv6Network('2001::/32')

# Cloud metadata / credential endpoints - always blocked, even with allow_local=True.
# When allow_local=True we skip the private-IP check, so these must be caught explicitly.
# Most are also covered by the private ranges above, but 168.63.129.16 (Azure) is a public
# IP, so the metadata guard is the only thing that blocks it.
_CLOUD_METADATA_IPV4: frozenset[ipaddress.IPv4Address] = frozenset(
    ipaddress.IPv4Address(ip)
    for ip in (
        '169.254.169.254',  # AWS IMDS, GCP, Azure, OCI, DigitalOcean, Hetzner, IBM, OpenStack, ...
        '169.254.170.2',  # AWS ECS task IAM role credentials
        '169.254.170.23',  # AWS EKS Pod Identity Agent
        '168.63.129.16',  # Azure WireServer / platform channel (public IP)
        '100.100.100.200',  # Alibaba Cloud
        '192.0.0.192',  # Oracle Cloud (Classic)
        '169.254.42.42',  # Scaleway
        '169.254.0.23',  # Tencent Cloud
    )
)
_CLOUD_METADATA_IPV6: frozenset[ipaddress.IPv6Address] = frozenset(
    ipaddress.IPv6Address(ip)
    for ip in (
        'fd00:ec2::254',  # AWS IMDS IPv6
        'fd00:ec2::23',  # AWS EKS Pod Identity Agent IPv6
        'fd20:ce::254',  # GCP IPv6 (IPv6-only instances)
        'fd00:42::42',  # Scaleway IPv6
    )
)

_MAX_REDIRECTS = 10
_DEFAULT_TIMEOUT = 30  # seconds
DEFAULT_MAX_DOWNLOAD_BYTES = 50 * 1024 * 1024
"""Default maximum response body size of a download, also the per-file limit for file URLs."""
_SENSITIVE_HEADERS = frozenset(('authorization', 'cookie', 'proxy-authorization'))


# These initialize classes inheriting from both HTTPX families, so they call `Exception.__init__`
# directly: `super().__init__` would walk a diamond MRO spanning two libraries and run only the
# first family's initializer. `_request` is the private backing field of the `request` property in
# both libraries, so an upstream rename of it breaks these silently.
def _compatible_request_error_init(self: Exception, message: str, *, request: httpx2.Request | None = None) -> None:
    Exception.__init__(self, message)
    self.__dict__['_request'] = request


def _compatible_http_status_error_init(
    self: Exception, message: str, *, request: httpx2.Request, response: httpx2.Response
) -> None:
    Exception.__init__(self, message)
    self.__dict__['_request'] = request
    self.__dict__['response'] = response


# TODO(v3): remove the compatibility classes below and raise the plain httpx2 errors; they exist
# only so exception handlers written against legacy `httpx` keep matching during the v2 window.
if _legacy_httpx is not None:
    _CompatibleRequestError = type(
        '_CompatibleRequestError',
        (httpx2.RequestError, _legacy_httpx.RequestError),
        {'__init__': _compatible_request_error_init},
    )
    _CompatibleHTTPStatusError = type(
        '_CompatibleHTTPStatusError',
        (httpx2.HTTPStatusError, _legacy_httpx.HTTPStatusError),
        {'__init__': _compatible_http_status_error_init},
    )
    _CompatibleDecodingError = type(
        '_CompatibleDecodingError',
        (httpx2.DecodingError, _legacy_httpx.DecodingError),
        {'__init__': _compatible_request_error_init},
    )
else:
    _CompatibleRequestError = httpx2.RequestError
    _CompatibleHTTPStatusError = httpx2.HTTPStatusError
    _CompatibleDecodingError = httpx2.DecodingError


def _compatible_request_error(error: httpx2.RequestError) -> Exception:
    return _CompatibleRequestError(str(error), request=error.request)


async def _send_request(client: httpx2.AsyncClient, request: httpx2.Request) -> httpx2.Response:
    try:
        return await client.send(request, follow_redirects=False, stream=True)
    except httpx2.RequestError as e:
        raise _compatible_request_error(e) from e


async def _read_body(response: httpx2.Response) -> None:
    try:
        await response.aread()
    except httpx2.RequestError as e:
        raise _compatible_request_error(e) from e


@dataclass
class ResolvedUrl:
    """Result of URL validation and DNS resolution."""

    resolved_ip: str
    """The resolved IP address to connect to, with an IPv6 zone identifier in the spelling `socket` reads.

    A URL writes a zone identifier as `%25zone` (RFC 6874) and the socket layer reads the digits after a bare
    `%` as the zone, so this holds `fe80::1%1` for `http://[fe80::1%251]/`. `hostname` keeps the URL's spelling.
    """

    hostname: str
    """The original hostname (used for Host header)."""

    port: int
    """The port number."""

    is_https: bool
    """Whether to use HTTPS."""

    path: str
    """The path including query string and fragment."""


def _embedded_ipv4s(ip: ipaddress.IPv6Address, *, exhaustive: bool) -> set[ipaddress.IPv4Address]:
    """Return the IPv4 addresses `ip` may route to via an IPv6 transition mechanism.

    An IPv6 literal can carry an IPv4 destination (IPv4-mapped, IPv4-compatible, 6to4,
    NAT64, ISATAP, Teredo, ...) that dual-stack or translating networks deliver to the
    embedded IPv4 endpoint. The blocklist guards must therefore consider that embedded
    IPv4, not just the IPv6 wrapper, or an attacker can smuggle a blocked IPv4 past them
    in IPv6 clothing.

    With `exhaustive=False`, only well-recognized transition contexts are decoded, so a
    real public IPv6 address whose bytes happen to coincide with a private range is never
    misclassified. With `exhaustive=True`, every standardized embedding position is
    decoded unconditionally; this is only used for the cloud-metadata guard, whose target
    set is small enough that a coincidental match is effectively impossible, and it
    additionally covers operator-chosen NAT64 prefixes that we cannot enumerate.
    """
    if exhaustive:
        return _exhaustive_embedded_ipv4s(ip)

    packed = ip.packed
    candidates: set[ipaddress.IPv4Address] = set()
    if ip.ipv4_mapped is not None:  # ::ffff:a.b.c.d (RFC 4291 §2.5.5.2)
        candidates.add(ip.ipv4_mapped)
    if ip.sixtofour is not None:  # 2002::/16 (RFC 3056)
        candidates.add(ip.sixtofour)
    for prefix, offsets_list in _NAT64_PREFIXES:  # 64:ff9b::/96 (RFC 6052), 64:ff9b:1::/48 (RFC 8215)
        if ip in prefix:
            candidates.update(_ipv4_at(packed, offsets) for offsets in offsets_list)
    if int(ip) >> 32 == 0 and not ip.is_loopback and not ip.is_unspecified:  # ::a.b.c.d (deprecated)
        candidates.add(_ipv4_at(packed, _LOW32_OFFSETS))
    if packed[8:12] in _ISATAP_INTERFACE_IDS:  # ...:[0|200]:5efe:a.b.c.d (RFC 5214)
        candidates.add(_ipv4_at(packed, _LOW32_OFFSETS))
    return candidates


def _exhaustive_embedded_ipv4s(ip: ipaddress.IPv6Address) -> set[ipaddress.IPv4Address]:
    """Return the IPv4 at every standardized embedding position of `ip`, for `_embedded_ipv4s(exhaustive=True)`."""
    packed = ip.packed
    candidates = {_ipv4_at(packed, offsets) for offsets in _ALL_EMBEDDED_OFFSETS}
    if ip in _TEREDO_PREFIX:  # client IPv4 = low 32 bits XOR all-ones (RFC 4380)
        candidates.add(ipaddress.IPv4Address(int.from_bytes(packed[12:16], 'big') ^ 0xFFFFFFFF))
    return candidates


def _ipv4_at(packed: bytes, offsets: tuple[int, int, int, int]) -> ipaddress.IPv4Address:
    """Return the IPv4 address made of the bytes of `packed` at `offsets`."""
    return ipaddress.IPv4Address(bytes(packed[i] for i in offsets))


_OCTAL_DIGITS = frozenset('01234567')
_DECIMAL_DIGITS = frozenset('0123456789')
_HEX_DIGITS = frozenset('0123456789abcdefABCDEF')


def _parse_inet_aton_part(part: str) -> int | None:
    """Parse one dot-separated unsigned integer component under POSIX `inet_aton` rules."""
    if not part:
        return None
    if part.startswith(('0x', '0X')):
        return int(part[2:], 16) if len(part) > 2 and set(part[2:]) <= _HEX_DIGITS else None
    if part.startswith('0') and len(part) > 1:
        return int(part[1:], 8) if set(part[1:]) <= _OCTAL_DIGITS else None
    return int(part, 10) if set(part) <= _DECIMAL_DIGITS else None


def _parse_inet_aton_ipv4(host: str) -> ipaddress.IPv4Address | None:
    """Parse non-canonical 1- to 4-part decimal, octal or hex IPv4 literals accepted by `inet_aton`."""
    parts = host.split('.')
    if not 1 <= len(parts) <= 4:
        return None
    values: list[int] = []
    for part in parts:
        val = _parse_inet_aton_part(part)
        if val is None:
            return None
        values.append(val)
    if any(v > 0xFF for v in values[:-1]):
        return None
    tail_bits = 8 * (5 - len(parts))
    if values[-1] >= (1 << tail_bits):
        return None
    addr = 0
    for val in values[:-1]:
        addr = (addr << 8) | val
    return ipaddress.IPv4Address((addr << tail_bits) | values[-1])


def _parse_ip(ip_str: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    """Parse an IP address for blocklist comparison, or return `None` if it is not one.

    An IPv6 literal may carry a zone identifier (`fd00:ec2::254%251`, RFC 4007 §11), which
    Python folds into address equality and hashing. A zone is only meaningful for a
    link-local destination — the kernel ignores it for anything else and delivers the
    request to the address regardless — so it must never change how a guard classifies
    the address. Dropping it once, here, keeps every guard comparing the address itself,
    whether it compares by set membership or by network containment.
    """
    try:
        ip = ipaddress.ip_address(ip_str)
    except ValueError:
        return _parse_inet_aton_ipv4(ip_str)
    if isinstance(ip, ipaddress.IPv6Address) and ip.scope_id is not None:
        ip = ipaddress.IPv6Address(ip.packed)
    return ip


def is_cloud_metadata_ip(ip_str: str) -> bool:
    """Check if an IP address is a cloud metadata/credential endpoint.

    These are always blocked for security reasons, even with allow_local=True. IPv6
    transition forms are decoded, and zone identifiers dropped, so a metadata IP cannot be
    smuggled in as IPv6.
    """
    ip = _parse_ip(ip_str)
    if ip is None:
        return False
    if isinstance(ip, ipaddress.IPv4Address):
        return ip in _CLOUD_METADATA_IPV4
    if ip in _CLOUD_METADATA_IPV6:
        return True
    return any(candidate in _CLOUD_METADATA_IPV4 for candidate in _embedded_ipv4s(ip, exhaustive=True))


def is_private_ip(ip_str: str) -> bool:
    """Check if an IP address is in a private/internal range.

    Handles both IPv4 and IPv6 addresses, including IPv6 transition forms that embed an
    IPv4 address (IPv4-mapped, IPv4-compatible, 6to4, ISATAP, and NAT64 under
    `64:ff9b::/96` and `64:ff9b:1::/48`) and zone-scoped literals.
    """
    ip = _parse_ip(ip_str)
    if ip is None:
        # Invalid IP address, treat as potentially dangerous
        return True
    targets: list[ipaddress.IPv4Address | ipaddress.IPv6Address] = [ip]
    if isinstance(ip, ipaddress.IPv6Address):
        targets.extend(_embedded_ipv4s(ip, exhaustive=False))
    return any(
        any(target in network for network in _PRIVATE_NETWORKS)
        and not any(target in network for network in _PRIVATE_NETWORK_EXCEPTIONS)
        for target in targets
    )


async def resolve_hostname(hostname: str) -> list[str]:
    """Resolve a hostname to its IP addresses using DNS.

    Uses run_in_executor to run DNS resolution in a thread pool to avoid blocking.

    Returns:
        List of IP address strings, preserving DNS order with duplicates removed.

    Raises:
        ValueError: If DNS resolution fails.
    """
    try:
        # getaddrinfo returns list of (family, type, proto, canonname, sockaddr)
        # sockaddr is (ip, port) for IPv4 or (ip, port, flowinfo, scope_id) for IPv6
        results = await run_in_executor(socket.getaddrinfo, hostname, None, socket.AF_UNSPEC, socket.SOCK_STREAM)
        # Extract unique IP addresses, preserving order (first IP is typically preferred)
        seen: set[str] = set()
        ips: list[str] = []
        for result in results:
            ip = str(result[4][0])
            if ip not in seen:
                seen.add(ip)
                ips.append(ip)
        if not ips:
            raise ValueError(f'DNS resolution failed for hostname: {hostname}')  # pragma: no cover
        return ips
    except socket.gaierror as e:
        raise ValueError(f'DNS resolution failed for hostname "{hostname}": {e}') from e


def validate_url_protocol(url: str) -> tuple[str, bool]:
    """Validate that the URL uses an allowed protocol (http or https).

    Args:
        url: The URL to validate.

    Returns:
        Tuple of (scheme, is_https).

    Raises:
        ValueError: If the protocol is not http or https.
    """
    parsed = urlparse(url)
    scheme = parsed.scheme.lower()

    if scheme not in ('http', 'https'):
        raise ValueError(f'URL protocol "{scheme}" is not allowed. Only http:// and https:// are supported.')

    return scheme, scheme == 'https'


def _normalized_host(host: str) -> str:
    """Drop the FQDN root label from a hostname or a domain-list entry.

    DNS treats `host.` and `host` as the same name, so both spellings have to land on one value
    before an exact-match comparison. Leaving the root label in would also bypass the
    allow/blocklists and skip the IP-literal fast path (e.g. `169.254.169.254.`).

    Case and any IPv6 zone identifier after `%` are deliberately left alone here. `urlparse` has
    already lowercased a URL's host, and the part it leaves cased is an IPv6 zone identifier, which
    names an interface and *is* case-sensitive (`if_nametoindex('ETH0')` is not `if_nametoindex('eth0')`)
    and may itself end in `.` — so only the address before `%` is stripped. Entries are case-folded in
    `_domain_key` instead, where the result is only ever compared, never dialed.
    """
    address, separator, zone = host.partition('%')
    return f'{address.rstrip(".")}{separator}{zone}'


def extract_host_and_port(url: str) -> tuple[str, str, int, bool]:
    """Extract hostname, path, port, and protocol info from a URL.

    Returns:
        Tuple of (hostname, path_with_query, port, is_https)

    Raises:
        ValueError: If the URL is malformed or uses an unsupported protocol.
    """
    # Validate protocol first, before trying to extract hostname
    _, is_https = validate_url_protocol(url)

    parsed = urlparse(url)
    hostname = parsed.hostname

    bracketed = '[' in parsed.netloc or ']' in parsed.netloc
    if hostname and not bracketed:
        hostname = _decoded_hostname(hostname, url)

    if hostname:
        hostname = _normalized_host(hostname)

    if not hostname:
        raise ValueError(f'Invalid URL: no hostname found in "{url}"')

    if bracketed and not _is_ipv6_host(hostname):
        raise ValueError(f'Invalid URL: invalid IPv6 literal in "{url}"')

    default_port = 443 if is_https else 80
    port = parsed.port or default_port

    return hostname, _path_with_params(parsed), port, is_https


def _decoded_hostname(hostname: str, url: str) -> str:
    """Decode and lowercase a `reg-name` hostname, refusing one that cannot be an authority.

    `httpx2` percent-decodes reg-name hostnames when parsing the request URL, so decoding and lowercasing here first
    makes domain lists, IP-literal checks, origin comparisons, and the dialed authority observe the exact same host.
    """
    decoded = unquote(hostname).lower()
    if any(ord(c) <= 0x20 or ord(c) == 0x7F or c in '/?#@:[]\\%' for c in decoded):
        raise ValueError(f'Invalid URL: invalid hostname in "{url}"')
    return decoded


def _path_with_params(parsed: ParseResult) -> str:
    """Rebuild the path a request names, with the `;params` segment `urlparse` split off it, and its query and fragment."""
    path = parsed.path or '/'
    if parsed.params:
        # A server naming a `;params` segment wants it back.
        path = f'{path};{parsed.params}'
    if parsed.query:
        path = f'{path}?{parsed.query}'
    if parsed.fragment:
        path = f'{path}#{parsed.fragment}'
    return path


def _decode_zone_id(host: str) -> str:
    """Decode an IPv6 zone identifier from its URL form to the form the socket layer takes.

    RFC 6874 spells the `%` separating a zone identifier from an address as `%25`, so a URL names zone 1 as
    `http://[fe80::1%251]/`. `socket` and `ipaddress` read the digits after a literal `%` as the zone, so passing
    the URL's spelling on would connect out of interface 251 instead.
    """
    address, separator, zone = host.partition('%25')
    return f'{address}%{unquote(zone)}' if separator else host


def _build_url(host: str, path: str, port: int, is_https: bool) -> str:
    """Build a request URL from its parts, bracketing an IPv6 literal and writing a non-default port."""
    scheme = 'https' if is_https else 'http'
    default_port = 443 if is_https else 80

    # IPv6 addresses (including RFC 6874 `%25zone` literals) need brackets in URLs
    if _is_ipv6_host(host):
        host_part = f'[{host}]'
    else:
        host_part = host

    # Only include port if non-default
    if port != default_port:
        host_part = f'{host_part}:{port}'

    return urlunparse((scheme, host_part, path, '', '', ''))


def _is_ipv6_host(host: str) -> bool:
    """Whether `host` (in URL `%25zone` or socket `%zone` form, unbracketed) is an IPv6 literal."""
    address, _, _ = host.partition('%')
    try:
        return isinstance(ipaddress.ip_address(address), ipaddress.IPv6Address)
    except ValueError:
        return False


def build_url_with_ip(resolved: ResolvedUrl) -> str:
    """Build a URL using a resolved IP address instead of the hostname.

    For IPv6 addresses, wraps them in brackets as required by URL syntax.
    """
    return _build_url(resolved.resolved_ip, resolved.path, resolved.port, resolved.is_https)


async def validate_and_resolve_url(url: str, allow_local: bool) -> ResolvedUrl:
    """Validate URL and resolve hostname to IP addresses.

    Performs protocol validation, DNS resolution, and IP validation.

    Args:
        url: The URL to validate.
        allow_local: Whether to allow private/internal IP addresses.

    Returns:
        ResolvedUrl with all the information needed to make the request.

    Raises:
        ValueError: If the URL fails validation.
    """
    hostname, path, port, is_https = extract_host_and_port(url)

    # Check if hostname is already an IP address
    try:
        # Handle IPv6 addresses in brackets
        ip_str = _decode_zone_id(hostname.strip('[]'))
        ipaddress.ip_address(ip_str)
        ips = [ip_str]
    except ValueError:
        # It's a hostname, resolve it
        ips = await resolve_hostname(hostname)

    # Validate all resolved IPs
    for ip in ips:
        # Cloud metadata IPs are always blocked
        if is_cloud_metadata_ip(ip):
            raise ValueError(f'Access to cloud metadata service ({ip}) is blocked for security reasons.')

        # Private IPs are blocked unless allow_local is True
        if not allow_local and is_private_ip(ip):
            raise ValueError(
                f'Access to private/internal IP address ({ip}) is blocked. '
                "Pass `allow_local=True` to allow local network access, or set `force_download='allow-local'` "
                'on a file URL.'
            )

    # Use the first resolved IP
    return ResolvedUrl(
        resolved_ip=ips[0],
        hostname=hostname,
        port=port,
        is_https=is_https,
        path=path,
    )


def resolve_redirect_url(current_url: str, location: str) -> str:
    """Resolve a redirect location against the current URL.

    Reference resolution is `urljoin`'s, so every `Location` form RFC 3986 section 5 defines lands where it
    says: an absolute URL replaces the whole thing, a network-path reference (`//other.example/path`) keeps
    only the scheme, an absolute or relative path keeps the authority, and a query-only (`?page=2`) or
    fragment-only (`#section`) reference keeps the current path and the parts it does not restate.

    Args:
        current_url: The URL that returned the redirect.
        location: The Location header value (absolute or relative).

    Returns:
        The absolute URL to follow.
    """
    return urljoin(current_url, location)


# Characters the IDNA codec turns into a label separator: the three RFC 3490 section 3.1 forms
# (ideographic, fullwidth and halfwidth ideographic full stop) plus the two more the codec's NFKC
# pass maps to `.` (one dot leader, small full stop). This list only has to cover the spellings the
# codec rejects outright, since `_domain_key` strips the root label again after encoding.
_IDNA_LABEL_SEPARATORS = ('\u3002', '\uff0e', '\uff61', '\u2024', '\ufe52')


def _domain_key(host: str) -> str:
    """The form a hostname and a domain-list entry are compared in.

    `getaddrinfo` IDNA-encodes a non-ASCII hostname before resolving it, and that encoding
    folds spellings that a comparison on the raw string reads as different domains:
    `\uff45\uff56\uff49\uff4c.\uff43\uff4f\uff4d` written in fullwidth characters, or
    `evil\u3002com` with an ideographic full stop, both resolve to `evil.com`. Comparing the
    raw string would let those past a blocklist while the request still reached the blocked
    host, so both sides are compared in the ASCII form the resolver will actually use.

    The host is case-folded here rather than in `_normalized_host`, because this result is only
    ever compared, never dialed: see that function on IPv6 zone identifiers.

    The root label is stripped again *after* encoding, because a non-ASCII separator is only
    turned into a `.` by the codec, i.e. after the first strip has already run: `evil.com\u2024`
    would otherwise key as `evil.com.` and miss an `evil.com` entry. Stripping afterwards covers
    every character the codec maps to a separator without this having to enumerate them.

    A label the codec rejects (empty, or longer than 63 characters) is left as-is: it names a
    host DNS cannot resolve, so the raw string is the only key it can have. The separators are
    folded before encoding as well, so that a repeated one does not push the host onto that path.
    """
    for separator in _IDNA_LABEL_SEPARATORS:
        host = host.replace(separator, '.')
    normalized = _normalized_host(host.strip().strip('[]'))
    ip_address, ip_separator, ip_zone = _decode_zone_id(normalized).partition('%')
    if (ip := _parse_ip(ip_address)) is not None:
        return f'{ip}{ip_separator}{ip_zone}'
    address, separator, zone = normalized.partition('%')
    # Only the address is case-folded. A zone identifier names an interface and is
    # case-sensitive, so `fe80::1%25eth0` and `fe80::1%25ETH0` are different destinations
    # and must not collapse to one key -- an `allowed_domains` entry for one would
    # otherwise authorize the other.
    host = address.lower() + separator + zone
    try:
        return host.encode('idna').decode('ascii').rstrip('.')
    except UnicodeError:
        return host


def _check_domain(hostname: str, *, allowed_domains: list[str] | None, blocked_domains: list[str] | None) -> None:
    """Validate a hostname against allowed/blocked domain lists.

    Raises:
        ValueError: If the hostname is not allowed or is blocked.
    """
    key = _domain_key(hostname)
    if allowed_domains is not None and key not in {_domain_key(d) for d in allowed_domains}:
        raise ValueError(f'Domain {hostname!r} is not in the allowed domains list. Allowed: {allowed_domains}')
    if blocked_domains is not None and key in {_domain_key(d) for d in blocked_domains}:
        raise ValueError(f'Domain {hostname!r} is blocked.')


def _origin(url: str) -> tuple[str, str, int]:
    """Return the normalized origin (scheme, host, port) of a URL for redirect credential decisions.

    Normalization is delegated to `extract_host_and_port`, so the trailing-dot and
    lowercasing rules are the ones the request itself uses for DNS, `Host` and SNI, and
    the port defaults to 443 for https and 80 for http as in httpx's origin computation.

    Raises:
        ValueError: If the URL is malformed or uses an unsupported protocol, matching
            what `validate_and_resolve_url` would raise for the same URL.
    """
    hostname, _, port, is_https = extract_host_and_port(url)
    return 'https' if is_https else 'http', hostname, port


def _keeps_credentials(from_url: str, to_url: str) -> bool:
    """Whether sensitive headers may be forwarded from `from_url` to `to_url`.

    Credentials are kept on a same-origin redirect (scheme + host + port all
    match) and on an http→https upgrade on the same host (from http:80 to
    https:443); they are stripped on every other redirect, including port
    changes, https→http downgrades, and cross-host hops. This applies the
    origin rule httpx uses for `Authorization`, including its http→https
    upgrade exemption, to every header in `_SENSITIVE_HEADERS`.
    """
    from_scheme, from_host, from_port = _origin(from_url)
    to_scheme, to_host, to_port = _origin(to_url)
    if (from_scheme, from_host, from_port) == (to_scheme, to_host, to_port):
        return True
    return (
        from_scheme == 'http' and from_port == 80 and to_scheme == 'https' and to_port == 443 and from_host == to_host
    )


def _apply_cookie_header(
    cookies: httpx2.Cookies, cookie_scope_request: httpx2.Request, headers: dict[str, str]
) -> None:
    cookies.set_cookie_header(cookie_scope_request)
    if not any(name.lower() == 'cookie' for name in headers):
        if cookie_header := cookie_scope_request.headers.get('cookie'):
            headers['Cookie'] = cookie_header


def _update_cookie_jar(
    cookies: httpx2.Cookies, response: httpx2.Response, cookie_scope_request: httpx2.Request
) -> None:
    if not response.headers.get('set-cookie'):
        return

    cookies.extract_cookies(
        httpx2.Response(response.status_code, headers=response.headers, request=cookie_scope_request)
    )


async def safe_download(
    url: str,
    *,
    allow_local: bool = False,
    max_redirects: int = _MAX_REDIRECTS,
    timeout: int = _DEFAULT_TIMEOUT,
    headers: dict[str, str] | None = None,
    allowed_domains: list[str] | None = None,
    blocked_domains: list[str] | None = None,
    max_bytes: int | None = DEFAULT_MAX_DOWNLOAD_BYTES,
    proxy: EgressProxyParam = None,
) -> httpx2.Response:
    """Download content from a URL with SSRF protection.

    Use it to fetch a URL your application doesn't control, such as one a user or a model supplied.
    [`download_item`][pydantic_ai.models.download_item] downloads file URLs through this function.

    This function:

    1. Validates the URL protocol (only http/https allowed)
    2. Validates the hostname against allowed/blocked domain lists
    3. Resolves the hostname to IP addresses
    4. Validates that no resolved IP is private (unless `allow_local=True`), see
       [Blocked addresses](../../input.md#blocked-addresses)
    5. Refuses cloud metadata addresses, also when `allow_local=True`
    6. Makes the request to the resolved IP with the Host header set
    7. Manually follows redirects, validating each hop
    8. Keeps server-set cookies isolated by original hostname rather than the
       resolved-IP URL used for the network request

    With a `proxy`, steps 3, 4 and 6 become the proxy's: the request goes to the proxy with the hostname the URL
    names, so nothing is resolved here and a name that only resolves on the proxy's network still works.
    Protocol, domain-list, literal cloud-metadata IP, redirect and `max_bytes` checks are unchanged, and `allow_local`
    no longer applies, since non-metadata addresses and DNS resolution are the proxy's to judge.

    Args:
        url: The URL to download from.
        allow_local: If True, allows requests to private/internal IP addresses.
                    Cloud metadata addresses are refused regardless.
        max_redirects: Maximum number of redirects to follow (default: 10).
        timeout: Request timeout in seconds (default: 30).
        max_bytes: Maximum response-body size in bytes (default: 50 MiB). The response body
            is read as a stream and rejected once either the decoded body or the
            encoded stream it arrives in exceeds this limit. With a limit, only unencoded
            and `gzip`- or `x-gzip`-encoded bodies are accepted. Pass `None` to read the body without a limit.
        headers: Additional HTTP headers to include in the request.
                The `Host` header is always set to the original host, including a
                non-default port, and cannot be overridden. Sensitive headers (`Authorization`,
                `Cookie`, `Proxy-Authorization`) are stripped when a redirect
                crosses origins (scheme + host + port), except for a same-host
                http:80→https:443 upgrade. Caller-supplied headers are sent to the
                initial URL, and headers outside that sensitive set (such as `X-API-Key`)
                are forwarded across origins on redirects. Avoid passing credentials
                when fetching untrusted URLs; for authenticated downloads, validate
                the full HTTPS origin first and pass `max_redirects=0`.
        allowed_domains: If set, only these hostnames are permitted (exact match, ignoring case,
                a trailing dot, and IDNA spelling). Checked on every hop including redirects.
        blocked_domains: If set, these hostnames are rejected (exact match, ignoring case,
                a trailing dot, and IDNA spelling). Checked on every hop including redirects.
        proxy: An [`EgressProxy`][pydantic_ai.capabilities.EgressProxy] or proxy URL to send every hop through, `False` to
            connect directly even when the run has one, or `None` to use the run's.

    Returns:
        The `httpx2.Response`, with its body already read.

    Raises:
        ValueError: If the URL fails SSRF validation or domain validation, too many
                redirects occur, the body exceeds `max_bytes`, or `max_bytes` is set and the body
                has a content encoding other than `gzip` or `x-gzip`.
        httpx2.HTTPStatusError: If the response has an error status code. When legacy
            `httpx` is installed, this also matches `httpx.HTTPStatusError` handlers.
        httpx2.RequestError: If the request fails or the response body cannot be read.
            Request errors are re-raised at family level, so the specific subclass
            (`ConnectError`, `TimeoutException`, ...) is not preserved and handlers must
            catch `httpx2.RequestError` itself; when legacy `httpx` is installed, they also
            match `httpx.RequestError` handlers.
        httpx2.DecodingError: If a `gzip`-encoded body is malformed. When legacy `httpx` is
            installed, this also matches `httpx.DecodingError` handlers.
    """
    if max_bytes is not None and max_bytes < 0:
        raise ValueError('max_bytes must be non-negative')

    # Imported here: `pydantic_ai._egress` imports `pydantic_ai.capabilities` while `pydantic_ai` is initializing.
    from ._egress import resolve_egress_proxy

    effective_proxy: EgressProxy | None = resolve_egress_proxy(proxy)

    current_url = url
    redirects_followed = 0
    effective_headers: dict[str, str] = dict(headers) if headers else {}
    cookie_jars: dict[str, httpx2.Cookies] = {}

    client_timeout = httpx2.Timeout(timeout, connect=5)
    client = await _download_client(client_timeout, effective_proxy)
    async with client:
        while True:
            # The domain lists are checked before anything is resolved, so a rejected host is rejected for that
            # reason wherever it points.
            hop = await _hop_target(
                current_url,
                allow_local=allow_local,
                proxy=effective_proxy,
                allowed_domains=allowed_domains,
                blocked_domains=blocked_domains,
            )
            request_headers = _hop_request_headers(effective_headers, hop.hostname, hop.port, hop.is_https, max_bytes)

            # Stream the raw response so gzip members can be decoded and validated before
            # httpx2's automatic content decoder discards member boundaries.
            # Each original hostname gets its own jar while the network request uses
            # the verified IP. The jar still applies ordinary Path and Secure rules.
            cookies = cookie_jars.setdefault(hop.cookie_scope_request.url.host, httpx2.Cookies())
            _apply_cookie_header(cookies, hop.cookie_scope_request, request_headers)

            request = client.build_request('GET', hop.request_url, headers=request_headers, extensions=hop.extensions)
            response = await _send_request(client, request)

            # Store response cookies using the original hostname, then remove the
            # unsafe copies HTTPX automatically stored against the resolved IP.
            _update_cookie_jar(cookies, response, hop.cookie_scope_request)
            client.cookies.clear()

            # Check if we need to follow a redirect
            if response.is_redirect:
                await response.aclose()
                redirects_followed += 1
                previous_url = current_url
                current_url = _redirect_target(response, current_url, redirects_followed, max_redirects)

                # Drop caller-supplied credentials when the redirect crosses origins, as
                # RFC 9110 section 15.4 advises for headers added by the calling context.
                if not _keeps_credentials(previous_url, current_url):
                    effective_headers = _without_sensitive_headers(effective_headers)

                continue

            # Not a redirect, we're done
            try:
                return await _read_final_response(response, max_bytes)
            finally:
                await response.aclose()


@dataclass(frozen=True)
class _HopTarget:
    """Where one hop of a download is sent, and what its `Host` header and cookies are keyed on."""

    hostname: str
    port: int
    is_https: bool
    request_url: str
    extensions: dict[str, str]
    cookie_scope_request: httpx2.Request


async def _download_client(timeout: httpx2.Timeout, proxy: EgressProxy | None) -> httpx2.AsyncClient:
    """Build the client one download uses, on the route its `proxy` asks for."""
    if proxy is None:
        # The direct path calls the factory exactly as it always has, so a stubbed client still sees the same call.
        return create_async_httpx2_client(timeout=timeout)
    from ._egress import prepare_egress_proxy_for_async

    return create_async_httpx2_client(timeout=timeout, proxy=await prepare_egress_proxy_for_async(proxy))


async def _hop_target(
    current_url: str,
    *,
    allow_local: bool,
    proxy: EgressProxy | None,
    allowed_domains: list[str] | None,
    blocked_domains: list[str] | None,
) -> _HopTarget:
    """Work out where one hop of a download goes, on the route its `proxy` asks for.

    Without a proxy the request goes to the address the hostname resolved to, keeping the hostname for SNI and
    certificate checks. With one the hostname goes to the proxy as written: a locally resolved address would both
    miss a name only the proxy resolves and bypass its access list.
    """
    hostname, path, port, is_https = extract_host_and_port(current_url)
    _check_domain(hostname, allowed_domains=allowed_domains, blocked_domains=blocked_domains)
    decoded_host = _decode_zone_id(hostname)
    if is_cloud_metadata_ip(decoded_host):
        raise ValueError(f'Access to cloud metadata service ({decoded_host}) is blocked for security reasons.')
    url = _build_url(hostname, path, port, is_https)
    if proxy is not None:
        return _HopTarget(hostname, port, is_https, url, {}, httpx2.Request('GET', url))
    resolved = await validate_and_resolve_url(current_url, allow_local)
    # RFC 6066 section 3 restricts TLS SNI `HostName` to DNS names; IP literals carry no SNI extension.
    is_ip_literal = _parse_ip(decoded_host) is not None
    extensions = {'sni_hostname': hostname} if is_https and not is_ip_literal else {}
    return _HopTarget(
        hostname,
        port,
        is_https,
        build_url_with_ip(resolved),
        extensions,
        httpx2.Request('GET', url),
    )


def _hop_request_headers(
    effective_headers: dict[str, str], hostname: str, port: int, is_https: bool, max_bytes: int | None
) -> dict[str, str]:
    """Return one hop's request headers: the caller's headers with `Host` set to the original host.

    `Accept-Encoding` is set to the encodings a bounded download can size-limit when
    `max_bytes` is set and the caller did not send one.
    """
    request_headers: dict[str, str] = {k: v for k, v in effective_headers.items() if k.lower() != 'host'}
    host = hostname
    # `urlparse` strips an IPv6 literal's brackets. `Host` needs them back (RFC 3986 §3.2.2), with or without a
    # port, on a default port too, matching the connect URL from build_url_with_ip.
    if _is_ipv6_host(host):
        host = f'[{host}]'
    default_port = 443 if is_https else 80
    request_headers['Host'] = host if port == default_port else f'{host}:{port}'
    if max_bytes is not None and not any(k.lower() == 'accept-encoding' for k in request_headers):
        request_headers['Accept-Encoding'] = _BOUNDED_ACCEPT_ENCODING
    return request_headers


def _redirect_target(response: httpx2.Response, current_url: str, redirects_followed: int, max_redirects: int) -> str:
    """Return the URL a redirect response points to, after checking the redirect budget.

    Raises:
        ValueError: If `redirects_followed` exceeds `max_redirects`, or the response has no `Location`.
    """
    if redirects_followed > max_redirects:
        raise ValueError(f'Too many redirects ({redirects_followed}). Maximum allowed: {max_redirects}')

    location = response.headers.get('location')
    if not location:
        raise ValueError('Redirect response missing Location header')

    return resolve_redirect_url(current_url, location)


def _without_sensitive_headers(headers: dict[str, str]) -> dict[str, str]:
    """Return `headers` without the ones in `_SENSITIVE_HEADERS`, matching names case-insensitively."""
    return {k: v for k, v in headers.items() if k.lower() not in _SENSITIVE_HEADERS}


async def _read_final_response(response: httpx2.Response, max_bytes: int | None) -> httpx2.Response:
    """Raise for an error status, then read the body of the last hop's response, decoding gzip."""
    try:
        response.raise_for_status()
    except httpx2.HTTPStatusError as e:
        raise _CompatibleHTTPStatusError(str(e), request=e.request, response=e.response) from e
    if max_bytes is not None:
        content = await _read_capped_body(response, max_bytes)
        return _response_with_decoded_content(response, content)
    if _content_encodings(response) in (['gzip'], ['x-gzip']):
        content = await _read_gzip_body(response)
        return _response_with_decoded_content(response, content)
    await _read_body(response)
    return response


class DownloadTooLargeError(ValueError):
    """A response body exceeded the `max_bytes` passed to `safe_download`."""


def _download_exceeds(max_bytes: int) -> ValueError:
    return DownloadTooLargeError(_DOWNLOAD_EXCEEDS_TEMPLATE.format(max_bytes=max_bytes))


def _response_with_decoded_content(response: httpx2.Response, content: bytes) -> httpx2.Response:
    # Body is already decoded, so the reconstructed response must not carry the content
    # coding, or `httpx2.Response` would run it through the decoder again. `content-length`
    # described the encoded body and no longer applies; httpx2 recomputes it from `content`.
    decoded_headers = [
        (key, value)
        for key, value in response.headers.multi_items()
        if key.lower() not in ('content-encoding', 'content-length')
    ]
    return httpx2.Response(
        response.status_code,
        headers=decoded_headers,
        content=content,
        request=response.request,
        history=response.history,
        extensions=response.extensions,
    )


def _content_encodings(response: httpx2.Response) -> list[str]:
    encodings: list[str] = []
    for value in response.headers.get_list('content-encoding'):
        for part in value.split(','):
            coding = part.strip().lower()
            if coding and coding != 'identity':
                encodings.append(coding)
    return encodings


async def _read_capped_body(response: httpx2.Response, max_bytes: int) -> bytes:
    """Read a streamed response body without buffering more than `max_bytes` of decoded data.

    Streams the *encoded* body via `aiter_raw` so oversized wire traffic is rejected as it
    arrives, and applies gzip with zlib's output `max_length` so a highly compressible payload
    cannot expand past `max_bytes` mid-decode.

    Only `identity` and `gzip`/`x-gzip` are supported on this path. Codings that cannot be
    size-limited while streaming are rejected; callers with `max_bytes` also send
    `Accept-Encoding: identity, gzip` so servers are not invited to use them.

    Some transports (e.g. httpx2 mock responses built from an in-memory `content=` bytes object)
    preload the body and mark the stream consumed; in that case the decoded body is already in
    `response.content` and we only enforce the size cap on it.
    """
    if response.is_stream_consumed:
        data = response.content
        if len(data) > max_bytes:
            raise _download_exceeds(max_bytes)
        return data

    encodings = _content_encodings(response)

    if not encodings:
        return await _read_capped_identity(response, max_bytes)
    if encodings in (['gzip'], ['x-gzip']):
        return await _read_gzip_body(response, max_bytes)
    raise ValueError(
        f'Unsupported content-encoding for bounded download: {encodings}. '
        f'Only identity and gzip can be size-limited while streaming.'
    )


async def _aiter_raw(response: httpx2.Response) -> AsyncIterator[bytes]:
    """Stream the raw response body, re-raising read failures through the dual-family error type.

    The translation lives in the generator rather than around the consuming loop so that errors the
    loop body raises itself (the size cap, malformed gzip) keep their own type.
    """
    try:
        async for raw in response.aiter_raw():
            yield raw
    except httpx2.RequestError as e:
        raise _compatible_request_error(e) from e


async def _read_capped_identity(response: httpx2.Response, max_bytes: int) -> bytes:
    content = bytearray()
    async for raw in _aiter_raw(response):
        if len(content) + len(raw) > max_bytes:
            raise _download_exceeds(max_bytes)
        content.extend(raw)
    return bytes(content)


class _GzipBodyDecoder:
    """Decodes a gzip body one raw chunk at a time, member after member, within an optional size cap."""

    def __init__(self, response: httpx2.Response, max_bytes: int | None) -> None:
        self._response = response
        self._max_bytes = max_bytes
        self._content = bytearray()
        self._decompressor = zlib.decompressobj(zlib.MAX_WBITS | 16)
        self._member_started = False

    def feed(self, raw: bytes) -> None:
        while raw:
            if not self._member_started:
                self._member_started = True
            elif self._decompressor.eof:
                # CPython's gzip reader accepts zero padding between/after members. Preserve
                # that compatibility while treating any other remaining bytes as a new member.
                raw = raw.lstrip(b'\x00')
                if not raw:
                    break
                self._decompressor = zlib.decompressobj(zlib.MAX_WBITS | 16)

            # Decompressing one byte past the cap distinguishes an oversized body from one that
            # exactly fills it, so a gzip CRC/ISIZE trailer arriving in a later chunk is still
            # consumed (it produces no output) instead of being rejected.
            max_length = self._max_bytes + 1 - len(self._content) if self._max_bytes is not None else 0
            try:
                self._content.extend(self._decompressor.decompress(raw, max_length=max_length))
            except zlib.error as e:
                raise _CompatibleDecodingError(
                    f'Invalid gzip response body: {e}', request=self._response.request
                ) from e
            self._check_size()

            raw = self._decompressor.unconsumed_tail or self._decompressor.unused_data

    def finish(self) -> bytes:
        if not self._member_started:
            return b''
        try:
            self._content.extend(self._decompressor.flush())
        except zlib.error as e:
            raise _CompatibleDecodingError(f'Invalid gzip response body: {e}', request=self._response.request) from e
        self._check_size()
        if not self._decompressor.eof:
            raise _CompatibleDecodingError('Received an incomplete gzip response body', request=self._response.request)
        return bytes(self._content)

    def _check_size(self) -> None:
        if self._max_bytes is not None and len(self._content) > self._max_bytes:
            raise _download_exceeds(self._max_bytes)


async def _read_gzip_body(response: httpx2.Response, max_bytes: int | None = None) -> bytes:
    decoder = _GzipBodyDecoder(response, max_bytes)
    encoded_total = 0
    async for raw in _aiter_raw(response):
        encoded_total += len(raw)
        if max_bytes is not None and encoded_total > max_bytes:
            raise _download_exceeds(max_bytes)
        decoder.feed(raw)
    return decoder.finish()
