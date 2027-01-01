"""SSRF (Server-Side Request Forgery) protection for URL downloads.

This module provides security measures to prevent SSRF attacks when downloading
content from URLs. It validates protocols, resolves hostnames to IP addresses,
and blocks requests to private/internal networks and cloud metadata endpoints.
"""

from __future__ import annotations

import ipaddress
import re
import socket
import zlib
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from dataclasses import KW_ONLY, dataclass
from types import MappingProxyType
from typing import TypeAlias
from urllib.parse import unquote, urljoin, urlparse, urlunparse

import httpx2
import idna

from ._egress import create_proxied_client
from ._http import create_async_httpx2_client, legacy_httpx as _legacy_httpx
from ._run_context import get_current_run_context
from ._utils import await_maybe, run_in_executor
from .exceptions import UserError

__all__ = ['OutgoingRequest', 'PerRequestHeadersFunc', 'safe_download']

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
        # Oracle Cloud, IPv6-only VNICs: https://docs.oracle.com/en-us/iaas/Content/Compute/Tasks/gettingmetadata.htm
        'fd00:c1::a9fe:a9fe',
        # Akamai (Linode): https://techdocs.akamai.com/cloud-computing/docs/access-the-metadata-service-api
        'fd00:a9fe:a9fe::1',
        # OpenStack Nova: https://docs.openstack.org/nova/latest/user/metadata.html
        'fe80::a9fe:a9fe',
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


async def _send_request(client: httpx2.AsyncClient, request: httpx2.Request, *, proxied: bool) -> httpx2.Response:
    try:
        return await client.send(request, follow_redirects=False, stream=True)
    except httpx2.RequestError as e:
        if proxied and not isinstance(e, httpx2.ProxyError):
            # A connection or TLS failure on the hop to the egress proxy can name the proxy's host, and the message
            # reaches whoever is shown the run's errors. A `ProxyError` carries only the proxy's answer, such as its
            # status line, so it keeps its message. The original stays the cause.
            raise _CompatibleRequestError(_PROXIED_REQUEST_FAILED, request=e.request) from e
        raise _compatible_request_error(e) from e


_PROXIED_REQUEST_FAILED = 'The request through the egress proxy failed.'


async def _read_body(response: httpx2.Response) -> None:
    try:
        await response.aread()
    except httpx2.RequestError as e:
        raise _compatible_request_error(e) from e


@dataclass(frozen=True)
class OutgoingRequest:
    """A request that `safe_download` is about to send, as passed to a `per_request_headers` function."""

    _: KW_ONLY

    method: str
    """The request method."""

    url: str
    """The URL of the request, without its fragment.

    It names the host the request is for, as `Host` and certificate validation do, not the IP address the
    request connects to.
    """

    headers: Mapping[str, str]
    """The headers the request carries before the function adds its own, `Host` included.

    Names are matched case-sensitively as sent: `Host` and `Accept-Encoding` are spelled as the tool
    sets them, and a header you passed in keeps the case you gave it.
    """


PerRequestHeadersFunc: TypeAlias = Callable[
    [OutgoingRequest], Mapping[str, str] | None | Awaitable[Mapping[str, str] | None]
]
"""A sync or async function that returns headers to add to one request `safe_download` sends."""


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
        return None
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

    if hostname:
        hostname = _normalized_host(hostname)
        if not hostname.isascii():
            # The name that is checked against the domain lists, resolved, sent as `Host` and used for SNI is the
            # one `_domain_key` compares, so a list entry and the host it names agree on every one of them.
            try:
                hostname = _normalized_host(_idna_ascii(hostname))
            except UnicodeError as e:
                raise ValueError(
                    f'Invalid URL: the host "{hostname}" is not a valid internationalized domain name.'
                ) from e

    if not hostname:
        raise ValueError(f'Invalid URL: no hostname found in "{url}"')

    default_port = 443 if is_https else 80
    port = parsed.port or default_port

    path = parsed.path or '/'
    if parsed.params:
        path = f'{path};{parsed.params}'
    if parsed.query:
        path = f'{path}?{parsed.query}'
    if parsed.fragment:
        path = f'{path}#{parsed.fragment}'

    return hostname, path, port, is_https


_ZONE_ID = re.compile(r'[A-Za-z0-9._~-]+')
"""The characters a zone identifier may hold once decoded: RFC 3986 `unreserved`, which RFC 6874 lets a `ZoneID` spell without percent-encoding."""


def _decode_zone_id(host: str) -> str:
    """Decode an IPv6 zone identifier from its URL form to the form the socket layer takes.

    RFC 6874 spells the `%` separating a zone identifier from an address as `%25`, so a URL names zone 1 as
    `http://[fe80::1%251]/`. `socket` and `ipaddress` read the digits after a literal `%` as the zone, so passing
    the URL's spelling on would connect out of interface 251 instead.

    Only a host whose part before `%25` is an IPv6 address is decoded. The decoded zone has to be a bare interface
    name, so a zone that decodes to anything else is refused.

    Raises:
        ValueError: If the decoded zone is not a plain token.
    """
    address, separator, zone = host.partition('%25')
    if not separator:
        return host
    try:
        ipaddress.IPv6Address(address)
    except ValueError:
        return host
    decoded = unquote(zone)
    if not _ZONE_ID.fullmatch(decoded):
        raise ValueError(f'Invalid URL: the IPv6 zone identifier in "{host}" is not a plain token.')
    return f'{address}%{decoded}'


def _build_url(resolved: ResolvedUrl, host: str) -> str:
    scheme = 'https' if resolved.is_https else 'http'
    default_port = 443 if resolved.is_https else 80

    # IPv6 addresses need brackets in URLs
    try:
        ip_obj = ipaddress.ip_address(host)
        if isinstance(ip_obj, ipaddress.IPv6Address):
            host_part = f'[{host}]'
        else:
            host_part = host
    except ValueError:
        host_part = host

    # Only include port if non-default
    if resolved.port != default_port:
        host_part = f'{host_part}:{resolved.port}'

    return urlunparse((scheme, host_part, resolved.path, '', '', ''))


def build_url_with_ip(resolved: ResolvedUrl) -> str:
    """Build a URL using a resolved IP address instead of the hostname.

    For IPv6 addresses, wraps them in brackets as required by URL syntax.

    Raises:
        ValueError: If the URL names a different address than a zone-scoped `resolved_ip`.
    """
    url = _build_url(resolved, resolved.resolved_ip)
    if '%' in resolved.resolved_ip:
        # The connect URL must name the validated address.
        try:
            names_validated_address = ipaddress.ip_address(httpx2.URL(url).host) == ipaddress.ip_address(
                resolved.resolved_ip
            )
        except (ValueError, httpx2.InvalidURL):
            names_validated_address = False
        if not names_validated_address:
            raise ValueError(f'Invalid URL: "{resolved.hostname}" does not name the address it resolved to.')
    return url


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
    ip_str = _decode_zone_id(hostname)
    try:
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


# Characters read as a label separator: the three RFC 3490 section 3.1 forms (ideographic, fullwidth and
# halfwidth ideographic full stop) plus the dot leader and small full stop, which the stdlib codec's NFKC pass
# turned into `.` and UTS 46 leaves unmapped. `_idna_ascii` folds them to `.` before encoding, so a repeated one
# does not make the host unencodable.
_IDNA_LABEL_SEPARATORS = ('\u3002', '\uff0e', '\uff61', '\u2024', '\ufe52')


_MAX_HOST_LENGTH = 253
"""The longest a DNS name can be, so a longer host is refused before the encoder spends time on it."""


def _idna_ascii(host: str) -> str:
    """Encode a hostname to ASCII under UTS 46 non-transitional rules, which is how browsers read it.

    The stdlib `idna` codec implements IDNA 2003 and maps `\u00df` to `ss` and a final `\u03c2` to `\u03c3`, so it keys
    `fa\u00df.de` as `fass.de`, a different domain from the `xn--fa-hia.de` a browser opens for it.

    Raises:
        UnicodeError: If the host is longer than a DNS name, or a label is empty, too long or not allowed in a
            domain name.
    """
    if len(host) > _MAX_HOST_LENGTH:
        raise UnicodeError('host is longer than a DNS name')
    # UTS 46 leaves the dot leader and the small full stop unmapped, which the stdlib codec read as `.`.
    for separator in _IDNA_LABEL_SEPARATORS:
        host = host.replace(separator, '.')
    return idna.encode(host.rstrip('.'), uts46=True, transitional=False).decode('ascii')


_INET_ATON_PART = r'(?:0[xX][0-9a-fA-F]*|[0-9]+)'
_INET_ATON_HOST = re.compile(rf'{_INET_ATON_PART}(?:\.{_INET_ATON_PART}){{0,3}}')
"""The shapes of an IPv4 address that `inet_aton` reads: one to four decimal, octal or hexadecimal parts."""


def _ip_literal_key(address: str) -> str | None:
    """The canonical spelling of an IP address literal, or `None` when `address` is not one.

    An IPv4 address is spelled as the resolver reads it, so `127.1`, `2130706433` and `0x7f.0.0.1` all give
    `127.0.0.1`. An IPv6 address is written in its compressed form, and an IPv4-mapped one as the IPv4 address it wraps.
    """
    if ':' in address:
        try:
            ip = ipaddress.IPv6Address(address)
        except ValueError:
            return None
        return str(ip.ipv4_mapped or ip)
    if _INET_ATON_HOST.fullmatch(address):
        try:
            return socket.inet_ntoa(socket.inet_aton(address))
        except OSError:
            return None
    return None


def _domain_key(host: str, *, canonical_ip: bool = False) -> str:
    """The form a hostname and a domain-list entry are compared in.

    With `canonical_ip`, a host that is an IP address literal is keyed by its address alone, whatever its
    spelling or IPv6 zone (see `_ip_literal_key`), so one entry covers every spelling of that address.

    `extract_host_and_port` encodes a non-ASCII hostname before it is resolved, and that encoding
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
    every character that maps to a separator without this having to enumerate them.

    A host `idna` rejects, such as one with the symbol label `\u2603`, keys as the stdlib codec spells it, which
    is the spelling a punycode URL for it keys to. Only a host neither codec encodes (an empty label, or one over 63
    characters) or one longer than a DNS name is left as-is: it names a host DNS cannot resolve, so the raw string
    is the only key it can have. The separators are folded before encoding as well, so that a repeated one does not
    push the host onto that path.
    """
    for separator in _IDNA_LABEL_SEPARATORS:
        host = host.replace(separator, '.')
    address, separator, zone = _normalized_host(host).partition('%')
    # Only the address is case-folded. A zone identifier names an interface and is
    # case-sensitive, so `fe80::1%25eth0` and `fe80::1%25ETH0` are different destinations
    # and must not collapse to one key -- an `allowed_domains` entry for one would
    # otherwise authorize the other.
    host = address.lower() + separator + zone
    # An IP literal is keyed even where the encoder below gives up on its length.
    unencodable_key = (_ip_literal_key(address.lower()) if canonical_ip else None) or host
    try:
        key = _idna_ascii(host)
    except UnicodeError:
        if len(host) > _MAX_HOST_LENGTH:
            return unencodable_key
        try:
            key = host.encode('idna').decode('ascii')
        except UnicodeError:
            return unencodable_key
    # A zone identifier may itself end in `.`, and `_normalized_host` already stripped the address's root label.
    key = key if separator else key.rstrip('.')
    if canonical_ip and (ip_key := _ip_literal_key(key.partition('%')[0])) is not None:
        return ip_key
    return key


def _check_domain(hostname: str, *, allowed_domains: list[str] | None, blocked_domains: list[str] | None) -> None:
    """Validate a hostname against allowed/blocked domain lists.

    Raises:
        ValueError: If the hostname is not allowed or is blocked.
    """
    key = _domain_key(hostname)
    if allowed_domains is not None and key not in {_domain_key(d) for d in allowed_domains}:
        raise ValueError(f'Domain {hostname!r} is not in the allowed domains list. Allowed: {allowed_domains}')
    if blocked_domains is not None:
        blocked_key = _domain_key(hostname, canonical_ip=True)
        host_keys = {blocked_key}
        try:
            ip = ipaddress.IPv6Address(blocked_key)
        except ValueError:
            pass
        else:
            # An IPv6 literal that embeds an IPv4 address also names that address, as `_embedded_ipv4s` explains.
            host_keys.update(str(ipv4) for ipv4 in _embedded_ipv4s(ip, exhaustive=False))
        if not host_keys.isdisjoint(_domain_key(d, canonical_ip=True) for d in blocked_domains):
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
    per_request_headers: PerRequestHeadersFunc | None = None,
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

    Inside an agent run under [`Egress`][pydantic_ai.capabilities.Egress], steps 3, 4 and 6 become the proxy's:
    the request goes to the proxy with the hostname the URL names, so nothing is resolved here and a name that only
    resolves on the proxy's network still works. The protocol, domain-list, literal cloud-metadata address,
    redirect and `max_bytes` checks are unchanged, and `allow_local` no longer applies, since other addresses and
    DNS resolution are the proxy's to judge.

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
                a trailing dot, and IDNA spelling as browsers encode it, so `fa\u00df.de` matches `xn--fa-hia.de` but not
                `fass.de`). Checked on every hop including redirects.
        blocked_domains: If set, these hostnames are rejected (exact match, ignoring case,
                a trailing dot, and IDNA spelling as browsers encode it, so `fa\u00df.de` matches `xn--fa-hia.de` but not
                `fass.de`). An IP address matches in any spelling of it, such as `127.1` or `[::ffff:127.0.0.1]`
                for `127.0.0.1`. Checked on every hop including redirects.
        per_request_headers: A sync or async function that returns headers to add to one request,
                for headers that must be computed per request, such as an HTTP message signature.
                It is called before each request, redirects included, once the request's host has
                passed the checks above, with an
                [`OutgoingRequest`][pydantic_ai.models.OutgoingRequest] whose URL names that host.
                The headers it returns are added to that request only, replacing any of the same name.
                It cannot set `Host`: returning one raises `UserError`, `request.headers | {...}`
                included, so return only the headers to add. From the first redirect that
                leaves the origin on, other than an `http` to `https` upgrade on the same host and
                default ports, the `Authorization`, `Cookie` and `Proxy-Authorization` headers it
                returns are dropped, as they are from `headers`. Other headers it returns are sent
                to whatever host the request names. Exceptions it raises propagate.

    Returns:
        The `httpx2.Response`, with its body already read.

    Raises:
        ValueError: If the URL fails SSRF validation or domain validation, too many
                redirects occur, the body exceeds `max_bytes`, or `max_bytes` is set and the body
                has a content encoding other than `gzip` or `x-gzip`.
        UserError: If `per_request_headers` returns a `Host` header, or anything other than a mapping or `None`.
            Under `Egress`, also if `headers` or what `per_request_headers` returns has a `Proxy-Authorization`
            header: set the proxy's credential on [`EgressProxy`][pydantic_ai.capabilities.EgressProxy].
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

    current_url = url
    redirects_followed = 0
    effective_headers: dict[str, str] = dict(headers) if headers else {}
    sensitive_headers_dropped = False
    cookie_jars: dict[str, httpx2.Cookies] = {}

    client_timeout = httpx2.Timeout(timeout, connect=5)
    run_context = get_current_run_context()
    proxy = run_context.network.proxy if run_context is not None else None
    if proxy is None:
        # The direct path calls the factory exactly as it always has.
        client = create_async_httpx2_client(timeout=client_timeout)
    else:
        _refuse_proxy_authorization(effective_headers)
        client = await create_proxied_client(client_timeout, proxy)
    async with client:
        while True:
            # Check domain restrictions on every hop, before resolving, so a rejected host
            # is rejected for that reason wherever it points
            hostname, *_ = extract_host_and_port(current_url)
            _check_domain(hostname, allowed_domains=allowed_domains, blocked_domains=blocked_domains)

            resolved, request_url, extensions = await _hop_target(current_url, allow_local, proxy is not None)

            request_headers = _hop_request_headers(effective_headers, resolved, max_bytes)

            # Stream the raw response so gzip members can be decoded and validated before
            # httpx2's automatic content decoder discards member boundaries.
            # Each original hostname gets its own jar while the network request uses
            # the verified IP. The jar still applies ordinary Path and Secure rules.
            cookie_scope_request = _cookie_scope_request(resolved)
            cookies = cookie_jars.setdefault(cookie_scope_request.url.host, httpx2.Cookies())
            _apply_cookie_header(cookies, cookie_scope_request, request_headers)
            request_headers = await _add_per_request_headers(
                per_request_headers,
                cookie_scope_request.url,
                request_headers,
                sensitive_headers_dropped=sensitive_headers_dropped,
                proxied=proxy is not None,
            )

            request = client.build_request('GET', request_url, headers=request_headers, extensions=extensions)
            response = await _send_request(client, request, proxied=proxy is not None)

            # Store response cookies using the original hostname, then remove the
            # unsafe copies HTTPX automatically stored against the resolved IP.
            _update_cookie_jar(cookies, response, cookie_scope_request)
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
                    sensitive_headers_dropped = True

                continue

            # Not a redirect, we're done
            try:
                return await _read_final_response(response, max_bytes)
            finally:
                await response.aclose()


async def _hop_target(current_url: str, allow_local: bool, proxied: bool) -> tuple[ResolvedUrl, str, dict[str, str]]:
    """Work out where one hop of a download goes: the validated URL, the URL to request, and its request extensions.

    Without a proxy the request goes to the address the hostname resolved to. With one, the proxy gets the hostname as
    written: a locally resolved address would both miss a name only the proxy resolves and bypass its access list.
    """
    if proxied:
        resolved = _unresolved_url(current_url)
        return resolved, _build_url(resolved, resolved.hostname), {}
    resolved = await validate_and_resolve_url(current_url, allow_local)
    extensions: dict[str, str] = {}
    # For HTTPS, set sni_hostname so TLS uses the original hostname for SNI
    # and certificate validation, even though we're connecting to the resolved IP.
    # RFC 6066 section 3 restricts TLS SNI `HostName` to DNS names, and `ssl` sends none for an IP address.
    # A zone-scoped literal such as `fe80::1%eth0` is not one to `ssl`, so it names the address without its zone.
    if resolved.is_https:
        literal = _parse_ip(_decode_zone_id(resolved.hostname))
        extensions['sni_hostname'] = resolved.hostname if literal is None else str(literal)
    return resolved, build_url_with_ip(resolved), extensions


_PLAIN_NAME = re.compile(r'[A-Za-z0-9_.-]+')
"""The characters a host that is not an IP literal may hold when a proxy resolves it, whatever its length."""

_NUMERIC_HOST = re.compile(rf'{_INET_ATON_PART}(?:\.{_INET_ATON_PART})*')
"""Hosts made only of dot-separated `inet_aton` number parts, however many, which a proxy might read as an address."""


def _unresolved_url(url: str) -> ResolvedUrl:
    """Validate `url` without resolving its hostname, for a download whose proxy resolves it.

    The proxy reads the host as written, so a spelling this module would not recognize as an address or a listed
    name but a proxy might (a percent-encoded name, a space, a backslash, `2852039166` or `0xa9fea9fe` for an IPv4
    address) is refused rather than passed on: the domain lists and the metadata check would not have seen what the
    proxy resolves. Outside an IP literal, a host may hold only letters, digits, `-`, `.` and `_`.

    Raises:
        ValueError: If the URL is malformed, its host is spelled in a form that is not a plain name or a canonical IP
            literal, or the host is a cloud metadata address, which is refused whatever the proxy would allow.
    """
    hostname, path, port, is_https = extract_host_and_port(url)
    address = _decode_zone_id(hostname)
    try:
        ipaddress.ip_address(address)
        is_ip_literal = True
    except ValueError:
        is_ip_literal = False
    if not is_ip_literal and (not _PLAIN_NAME.fullmatch(hostname) or _NUMERIC_HOST.fullmatch(hostname)):
        raise ValueError(f'Invalid URL: the host "{hostname}" is not a plain name or a canonical IP literal.')
    if is_cloud_metadata_ip(address):
        raise ValueError(f'Access to cloud metadata service ({hostname}) is blocked for security reasons.')
    return ResolvedUrl(resolved_ip=hostname, hostname=hostname, port=port, is_https=is_https, path=path)


def _cookie_scope_request(resolved: ResolvedUrl) -> httpx2.Request:
    """Build the request that keys a hop's cookies on its original hostname, not the resolved IP.

    Raises:
        ValueError: If a zone-scoped host cannot be built into a request URL.
    """
    try:
        return httpx2.Request('GET', _build_url(resolved, resolved.hostname))
    except httpx2.InvalidURL as e:
        # On Python 3.11.1, httpx2 raises `InvalidURL` for some `%25` zone spellings that pass validation,
        # and `safe_download` promises `ValueError`.
        if '%' not in resolved.hostname:
            raise
        raise ValueError(
            f'Invalid URL: the zone-scoped host "{resolved.hostname}" cannot be used as a request host.'
        ) from e


async def _add_per_request_headers(
    per_request_headers: PerRequestHeadersFunc | None,
    url: httpx2.URL,
    headers: dict[str, str],
    *,
    sensitive_headers_dropped: bool,
    proxied: bool,
) -> dict[str, str]:
    """Return one request's `headers` with the ones `per_request_headers` returns for it, if it is set.

    Raises:
        UserError: If `per_request_headers` returns a `Host` header, or anything other than a mapping or `None`, or,
            when `proxied`, a `Proxy-Authorization` header.
    """
    if per_request_headers is None:
        return headers
    # The function gets a copy: `request.headers | obj` hands `obj.__ror__` the mapping behind the view.
    request = OutgoingRequest(
        method='GET', url=str(url.copy_with(fragment=None)), headers=MappingProxyType(dict(headers))
    )
    # Read what it returns once, so the `Host` check covers what is sent.
    returned = await await_maybe(per_request_headers(request))
    if returned is None:
        return headers
    if not isinstance(returned, Mapping):
        raise UserError(
            f'`per_request_headers` must return a mapping of headers or `None`, not {type(returned).__name__}.'
        )
    added = dict(returned)
    if not added:
        return headers
    if any(name.lower() == 'host' for name in added):
        raise UserError('`per_request_headers` cannot set `Host`: `safe_download` sets it to the host the URL names.')
    if proxied:
        _refuse_proxy_authorization(added)
    if sensitive_headers_dropped:
        added = _without_sensitive_headers(added)
    replaced = {name.lower() for name in added}
    return {**{name: value for name, value in headers.items() if name.lower() not in replaced}, **added}


def _hop_request_headers(
    effective_headers: dict[str, str], resolved: ResolvedUrl, max_bytes: int | None
) -> dict[str, str]:
    """Return one hop's request headers: the caller's headers with `Host` set to the original host.

    `Accept-Encoding` is set to the encodings a bounded download can size-limit when
    `max_bytes` is set and the caller did not send one.
    """
    request_headers: dict[str, str] = {k: v for k, v in effective_headers.items() if k.lower() != 'host'}
    host = resolved.hostname
    # `urlparse` strips an IPv6 literal's brackets. `Host` needs them back (RFC 3986 §3.2.2),
    # with or without a port, matching the connect URL from build_url_with_ip.
    try:
        if isinstance(ipaddress.ip_address(host), ipaddress.IPv6Address):
            host = f'[{host}]'
    except ValueError:
        pass
    default_port = 443 if resolved.is_https else 80
    request_headers['Host'] = host if resolved.port == default_port else f'{host}:{resolved.port}'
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


def _refuse_proxy_authorization(headers: Mapping[str, str]) -> None:
    """Refuse a `Proxy-Authorization` in a download's own headers while the download goes through an egress proxy.

    On a plain `http://` hop the forwarded request's own headers win over the ones `EgressProxy` configures, so the
    header would replace the proxy's credential; on an `https://` hop it would reach the origin instead.

    Raises:
        UserError: If `headers` has a `Proxy-Authorization` header, matching its name case-insensitively.
    """
    if any(name.lower() == 'proxy-authorization' for name in headers):
        raise UserError("`Proxy-Authorization` is the egress proxy's; set it on `EgressProxy`.")


def _without_sensitive_headers(headers: Mapping[str, str]) -> dict[str, str]:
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
