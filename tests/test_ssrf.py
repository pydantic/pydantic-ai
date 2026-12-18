"""Tests for SSRF (Server-Side Request Forgery) protection."""

from __future__ import annotations

import csv
import gzip
import inspect
import ipaddress
import operator
import re
import ssl
import zlib
from collections.abc import AsyncIterator, Callable, Iterator, Mapping
from importlib.metadata import version
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import anyio
import httpx2
import pytest
from anyio.abc import SocketAttribute, SocketStream
from anyio.streams.buffered import BufferedByteReceiveStream
from packaging.version import Version

try:
    import httpx
except ImportError:  # pragma: no cover
    httpx = None

from pydantic_ai import _ssrf, models
from pydantic_ai._ssrf import (
    _DEFAULT_TIMEOUT,  # pyright: ignore[reportPrivateUsage]
    _MAX_REDIRECTS,  # pyright: ignore[reportPrivateUsage]
    DEFAULT_MAX_DOWNLOAD_BYTES,
    DEFAULT_TOTAL_TIMEOUT,
    DownloadTooLargeError,
    OutgoingRequest,
    PerRequestHeadersFunc,
    ResolvedUrl,
    _domain_key,  # pyright: ignore[reportPrivateUsage]
    build_url_with_ip,
    extract_host_and_port,
    is_cloud_metadata_ip,
    is_private_ip,
    resolve_hostname,
    resolve_redirect_url,
    safe_download,
    validate_and_resolve_url,
    validate_url_protocol,
)
from pydantic_ai.exceptions import UserError


@pytest.fixture
def mock_dns(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    """Patch DNS resolution in _ssrf to prevent real network calls."""
    mock = AsyncMock()
    monkeypatch.setattr('pydantic_ai._ssrf.run_in_executor', mock)
    return mock


@pytest.fixture
def mock_ssrf_client(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Patch HTTP client creation in _ssrf to prevent real network calls.

    The wrapper configures the returned mock as an async context manager that yields
    itself (matching `httpx2.AsyncClient` behavior), so tests work regardless of
    whether `safe_download` uses the client directly or via `async with`.
    """
    mock = MagicMock()

    def factory_wrapper(**kwargs: Any) -> Any:
        client = mock(**kwargs)
        client.__aenter__.return_value = client
        # `safe_download` keeps the resolved-IP jar empty, so the mock needs a real
        # jar like `httpx2.AsyncClient` has.
        client.cookies = httpx2.Cookies()

        # Most tests in this file predate raw streaming and configure `get` directly.
        # Adapt that response setup to the build/send boundary used by `safe_download`.
        def build_request(method: str, url: str, **request_kwargs: Any) -> tuple[str, dict[str, Any]]:
            assert method == 'GET'
            return url, request_kwargs

        async def send(request: tuple[str, dict[str, Any]], *, follow_redirects: bool, stream: bool) -> httpx2.Response:
            assert stream is True
            url, request_kwargs = request
            response = await client.get(url, follow_redirects=follow_redirects, **request_kwargs)
            if isinstance(response, httpx2.Response):
                return response
            # A mock response stands for one whose body is already read. `safe_download` builds
            # the `httpx2.Response` it returns from these attributes when it applies `max_bytes`.
            # A test may hand out the same mock for every hop, so headers set on an earlier one are kept.
            configured = isinstance(response.headers, (dict, httpx2.Headers))
            response.headers = httpx2.Headers(response.headers if configured else None)
            response.status_code = 200
            response.is_stream_consumed = True
            response.request = httpx2.Request('GET', url)
            response.history = []
            response.extensions = {}
            if not isinstance(response.content, bytes):
                response.content = b''
            return response

        client.build_request = build_request
        client.send = send
        return client

    monkeypatch.setattr('pydantic_ai._ssrf.create_async_httpx2_client', factory_wrapper)
    return mock


_IanaNetwork = ipaddress.IPv4Network | ipaddress.IPv6Network
_IANA_FOOTNOTE = re.compile(r'\s*\[\d+\]')
# Snapshots of IANA's special-purpose address registries, fetched on 2026-11-23 from
# https://www.iana.org/assignments/iana-ipv4-special-registry/iana-ipv4-special-registry-1.csv and
# https://www.iana.org/assignments/iana-ipv6-special-registry/iana-ipv6-special-registry-1.csv.
_IANA_REGISTRIES = (
    Path(__file__).parent / 'assets' / 'iana-ipv4-special-registry-1.csv',
    Path(__file__).parent / 'assets' / 'iana-ipv6-special-registry-1.csv',
)
# Each registry address block, mapped to its `Globally Reachable` value, or `None` when that is `N/A` or empty.
_IANA_ROWS: dict[_IanaNetwork, bool | None] = {
    ipaddress.ip_network(block): {'True': True, 'False': False}.get(
        _IANA_FOOTNOTE.sub('', record['Globally Reachable'])
    )
    for path in _IANA_REGISTRIES
    for record in csv.DictReader(path.read_text().splitlines())
    for block in _IANA_FOOTNOTE.sub('', record['Address Block']).split(', ')
}
# Rows that `is_private_ip` does not judge by their `Globally Reachable` value, mapped to whether it blocks them.
_IANA_ROW_OVERRIDES: dict[_IanaNetwork, bool] = {
    # `N/A`: the table lists Teredo whole.
    ipaddress.IPv6Network('2001::/32'): True,
    # Globally reachable anycast addresses inside `192.0.0.0/24`, which the table lists whole.
    ipaddress.IPv4Network('192.0.0.9/32'): True,
    ipaddress.IPv4Network('192.0.0.10/32'): True,
    # Deprecated, with no value: the 6to4 relay anycast prefix is not listed, and the former ORCHID
    # prefix falls back to `2001::/23`.
    ipaddress.IPv4Network('192.88.99.0/24'): False,
    ipaddress.IPv6Network('2001:10::/28'): True,
}
# Rows that `is_private_ip` decodes to the IPv4 they embed and judges by that IPv4, as the 6to4, NAT64 and
# IPv4-mapped cases in `TestIsPrivateIp` check.
_IANA_ROWS_DECODED: frozenset[_IanaNetwork] = frozenset(
    {
        ipaddress.IPv6Network('::ffff:0:0/96'),  # IPv4-mapped
        ipaddress.IPv6Network('64:ff9b::/96'),  # NAT64 well-known prefix
        ipaddress.IPv6Network('64:ff9b:1::/48'),  # NAT64 local-use prefix
        ipaddress.IPv6Network('2002::/16'),  # 6to4, `N/A`
    }
)


class TestIsPrivateIp:
    """Tests for is_private_ip function."""

    @pytest.mark.parametrize(
        'ip',
        [
            # IPv4 loopback
            '127.0.0.1',
            '127.0.0.2',
            '127.255.255.255',
            # IPv4 private class A
            '10.0.0.1',
            '10.255.255.255',
            # IPv4 private class B
            '172.16.0.1',
            '172.31.255.255',
            # IPv4 private class C
            '192.168.0.1',
            '192.168.255.255',
            # IPv4 link-local
            '169.254.0.1',
            '169.254.255.255',
            # IPv4 "this" network
            '0.0.0.0',
            '0.255.255.255',
            # IPv4 CGNAT (RFC 6598)
            '100.64.0.1',
            '100.127.255.255',
            '100.100.100.200',  # Alibaba Cloud metadata
            # IPv4 IANA-reserved / special-purpose ranges
            '192.0.0.1',  # IETF Protocol Assignments (RFC 6890)
            '192.0.0.170',  # NAT64 well-known address
            '192.0.2.1',  # TEST-NET-1
            '192.0.2.255',
            '198.18.0.1',  # Network benchmarking (RFC 2544)
            '198.19.255.255',
            '198.51.100.1',  # TEST-NET-2
            '198.51.100.255',
            '203.0.113.1',  # TEST-NET-3
            '203.0.113.255',
            '224.0.0.1',  # Multicast (RFC 5771)
            '239.255.255.255',
            '240.0.0.1',  # Reserved for future use
            '255.255.255.255',  # Limited broadcast
            # IPv6 loopback
            '::1',
            # IPv6 link-local
            'fe80::1',
            'fe80::ffff:ffff:ffff:ffff',
            'febf:ffff:ffff:ffff:ffff:ffff:ffff:ffff',  # the next address, fec0::, is site-local
            # IPv6 unique local
            'fc00::1',
            'fdff:ffff:ffff:ffff:ffff:ffff:ffff:ffff',
            # IPv6 site-local (deprecated by RFC 3879)
            'fec0::1',
            'feff:ffff:ffff:ffff:ffff:ffff:ffff:ffff',
            # IPv6 6to4 (can embed private IPv4)
            '2002::1',
            '2002:c0a8:0101::1',  # Embeds 192.168.1.1
            '2002:0a00:0001::1',  # Embeds 10.0.0.1
            # IPv6 IANA-reserved / special-purpose ranges
            '::',  # Unspecified
            '::ffff:0:10.0.0.1',  # IPv4-translated (RFC 2765)
            '::ffff:0:127.0.0.1',
            '::ffff:0:255.255.255.255',
            '100::1',  # Discard prefix (RFC 6666)
            '100::ffff:ffff:ffff:ffff',  # the next address opens the dummy prefix
            '100:0:0:1::1',  # Dummy prefix (RFC 9780)
            '100:0:0:1:ffff:ffff:ffff:ffff',
            '2001::1',  # Teredo tunneling (RFC 4380)
            '2001:0:ffff:ffff:ffff:ffff:ffff:ffff',
            '2001:2::1',  # Benchmarking (RFC 5180)
            '2001:2:0:ffff:ffff:ffff:ffff:ffff',
            '2001:db8::1',  # Documentation (RFC 3849)
            '2001:db8:ffff:ffff:ffff:ffff:ffff:ffff',
            '3fff::1',  # Documentation (RFC 9637)
            '3fff:fff:ffff:ffff:ffff:ffff:ffff:ffff',
            '5f00::1',  # Segment Routing (SRv6) SIDs (RFC 9602)
            '5f00:ffff:ffff:ffff:ffff:ffff:ffff:ffff',
            'ff02::1',  # Multicast (RFC 4291)
            'ffff:ffff:ffff:ffff:ffff:ffff:ffff:ffff',  # the last IPv6 address
            # NAT64 well-known prefix (RFC 6052) wrapping a private IPv4
            '64:ff9b::192.168.1.1',
            '64:ff9b::a9fe:a9fe',  # Wraps 169.254.169.254
            # NAT64 RFC 8215 local-use prefix 64:ff9b:1::/48 wrapping a private IPv4
            '64:ff9b:1::192.168.1.1',  # /96-style embedding
            '64:ff9b:1:c0a8:1:100::',  # proper RFC 6052 /48 embedding of 192.168.1.1
            # IPv4-compatible IPv6 ::a.b.c.d (deprecated, RFC 4291)
            '::192.168.1.1',
            '::10.0.0.1',
            '::a9fe:a9fe',  # 169.254.169.254
            # ISATAP (RFC 5214) with a public prefix, embedding a private/link-local IPv4
            '2606:4700::5efe:192.168.1.1',
            '2606:4700::200:5efe:169.254.169.254',
            # ISATAP in a globally reachable row of 2001::/23 (AMT), embedding a private IPv4
            '2001:3::5efe:192.168.1.1',
        ],
    )
    def test_private_ips_detected(self, ip: str) -> None:
        assert is_private_ip(ip) is True

    @pytest.mark.parametrize(
        'ip',
        [
            # Public IPv4
            '8.8.8.8',
            '1.1.1.1',
            '93.184.215.14',  # example.com
            '140.82.114.4',  # github.com
            # Public IPv6
            '2001:4860:4860::8888',
            '2606:4700:4700::1111',
            # The first address past a special-purpose range
            '192.0.3.0',  # TEST-NET-1
            '198.51.101.0',  # TEST-NET-2
            '203.0.114.0',  # TEST-NET-3
            '::ffff:1:0:0',  # IPv4-translated
            '100:0:0:2::',  # Dummy prefix
            '2001:200::',  # IETF Protocol Assignments
            '2001:db9::',  # Documentation (RFC 3849)
            '3fff:1000::',  # Documentation (RFC 9637)
            '5f01::',  # Segment Routing (SRv6) SIDs
        ],
    )
    def test_public_ips_allowed(self, ip: str) -> None:
        assert is_private_ip(ip) is False

    @pytest.mark.parametrize(
        'ip',
        [
            # IPv4-mapped IPv6 private addresses
            '::ffff:127.0.0.1',
            '::ffff:10.0.0.1',
            '::ffff:192.168.1.1',
            '::ffff:172.16.0.1',
        ],
    )
    def test_ipv4_mapped_ipv6_private(self, ip: str) -> None:
        assert is_private_ip(ip) is True

    @pytest.mark.parametrize(
        'ip',
        [
            # IPv4-mapped IPv6 public addresses
            '::ffff:8.8.8.8',
            '::ffff:1.1.1.1',
        ],
    )
    def test_ipv4_mapped_ipv6_public(self, ip: str) -> None:
        assert is_private_ip(ip) is False

    @pytest.mark.parametrize(
        'ip',
        [
            '::1%1',  # loopback
            'fe80::1%eth0',  # link-local, where a zone is actually meaningful
            'fd00:ec2::254%251',  # unique local
            '::ffff:192.168.1.1%1',  # IPv4-mapped private address
        ],
    )
    def test_zone_scoped_private_ips(self, ip: str) -> None:
        """A zone identifier must not change how an address is classified."""
        assert is_private_ip(ip) is True

    def test_zone_scoped_public_ip(self) -> None:
        assert is_private_ip('2606:4700:4700::1111%1') is False

    @pytest.mark.parametrize(
        ('host', 'entry'),
        [
            ('b\u00fccher.example', 'xn--bcher-kva.example'),
            ('xn--bcher-kva.example', 'b\u00fccher.example'),
            ('B\u00dcCHER.example.', 'xn--bcher-kva.example'),
        ],
    )
    def test_domain_key_folds_unicode_and_punycode(self, host: str, entry: str) -> None:
        """The two spellings of an internationalized name key the same.

        Pins the key function itself. `test_domain_lists_use_the_browser_encoding_of_deviation_characters`
        drives the same matching through `safe_download`.
        """
        assert _domain_key(host) == _domain_key(entry)

    @pytest.mark.parametrize(
        ('host', 'entry', 'matches'),
        [
            ('fe80::1%25eth0', 'fe80::1%25eth0', True),
            ('fe80::1%25ETH0', 'fe80::1%25eth0', False),
            ('FE80::1%25eth0', 'fe80::1%25eth0', True),
        ],
    )
    def test_domain_key_folds_the_address_but_not_the_zone(self, host: str, entry: str, matches: bool) -> None:
        """A zone identifier names an interface, so two zones are two destinations.

        Collapsing their case would let an `allowed_domains` entry for one interface
        authorize a request out of another; the address itself is still case-folded,
        since DNS and IPv6 literals are case-insensitive.
        """
        assert (_domain_key(host) == _domain_key(entry)) is matches

    def test_domain_key_preserves_zone_case_for_the_connection(self) -> None:
        """Case-folding happens in the key, never on the host that gets dialed.

        An IPv6 zone identifier names an interface and is case-sensitive, so lowercasing it in
        `extract_host_and_port` would send a `fe80::1%25ETH0` request out of a different one.
        """
        hostname, *_ = extract_host_and_port('http://[fe80::1%25ETH0]/status')
        assert hostname == 'fe80::1%25ETH0'

    def test_invalid_ip_treated_as_private(self) -> None:
        """Invalid IP addresses should be treated as potentially dangerous."""
        assert is_private_ip('not-an-ip') is True
        assert is_private_ip('') is True

    @pytest.mark.parametrize(
        'address',
        dict.fromkeys(
            address
            for row in _IANA_ROWS
            if row not in _IANA_ROWS_DECODED
            for address in (row[0], row[row.num_addresses // 2], row[-1])
        ),
        ids=str,
    )
    def test_matches_iana_special_purpose_registries(
        self, address: ipaddress.IPv4Address | ipaddress.IPv6Address
    ) -> None:
        """An address is blocked exactly when the most specific IANA row holding it is not globally reachable.

        A row in `_IANA_ROW_OVERRIDES` is judged by its override instead, and the rows in `_IANA_ROWS_DECODED`
        are left to the embedded-IPv4 cases. The first, middle and last address of every row outside
        `_IANA_ROWS_DECODED` are checked, so a wrong prefix length fails.
        """
        row = max((row for row in _IANA_ROWS if address in row), key=lambda row: row.prefixlen)
        blocked = _IANA_ROW_OVERRIDES.get(row, not _IANA_ROWS[row])
        assert is_private_ip(str(address)) is blocked, f'IANA row {row}'

    def test_iana_rows_without_a_verdict_are_explicit(self) -> None:
        """Every IANA row with no `Globally Reachable` value is judged explicitly, and every explicit row is in IANA's registries."""
        explicit = _IANA_ROW_OVERRIDES.keys() | _IANA_ROWS_DECODED
        assert {row for row, reachable in _IANA_ROWS.items() if reachable is None} <= explicit
        assert explicit <= _IANA_ROWS.keys()


class TestIsCloudMetadataIp:
    """Tests for is_cloud_metadata_ip function."""

    @pytest.mark.parametrize(
        'ip',
        [
            '169.254.169.254',  # AWS IMDS, GCP, Azure, OCI, DigitalOcean, Hetzner, IBM, OpenStack
            '169.254.170.2',  # AWS ECS task IAM role credentials
            '169.254.170.23',  # AWS EKS Pod Identity Agent
            '168.63.129.16',  # Azure WireServer / platform channel (public IP)
            '100.100.100.200',  # Alibaba Cloud
            '192.0.0.192',  # Oracle Cloud (Classic)
            '169.254.42.42',  # Scaleway
            '169.254.0.23',  # Tencent Cloud
            '::ffff:169.254.0.23',  # IPv4-mapped form of Tencent Cloud metadata
            'fd00:ec2::254',  # AWS EC2 IMDS IPv6
            'fd00:ec2::23',  # AWS EKS Pod Identity Agent IPv6
            'fd20:ce::254',  # GCP IPv6 (IPv6-only instances)
            'fd00:42::42',  # Scaleway IPv6
            'fd00:c1::a9fe:a9fe',  # Oracle Cloud IPv6-only VNICs
            'fd00:a9fe:a9fe::1',  # Akamai (Linode) IPv6
            'fe80::a9fe:a9fe',  # OpenStack IPv6
        ],
    )
    def test_cloud_metadata_ips_detected(self, ip: str) -> None:
        assert is_cloud_metadata_ip(ip) is True

    @pytest.mark.parametrize(
        'ip',
        [
            '8.8.8.8',
            '127.0.0.1',
            '169.254.169.253',  # Close but not the metadata IP
            '169.254.169.255',
            '169.254.170.1',  # Close but not the ECS creds IP
            '169.254.170.3',
            '168.63.129.15',  # Close but not Azure WireServer
            '168.63.129.17',
            '100.100.100.199',  # Close but not Alibaba metadata
            '100.100.100.201',
        ],
    )
    def test_non_metadata_ips(self, ip: str) -> None:
        assert is_cloud_metadata_ip(ip) is False

    @pytest.mark.parametrize(
        'ip',
        [
            '::ffff:169.254.169.254',  # IPv4-mapped form of AWS/GCP/Azure metadata
            '::ffff:a9fe:a9fe',  # Same IP, hex-encoded last 32 bits
            '::ffff:100.100.100.200',  # IPv4-mapped form of Alibaba metadata
        ],
    )
    def test_ipv4_mapped_ipv6_metadata_detected(self, ip: str) -> None:
        """IPv4-mapped IPv6 forms of metadata IPs must be blocked.

        Dual-stack hosts route `::ffff:a.b.c.d` to the underlying IPv4 address,
        so allowing these would bypass the cloud-metadata blocklist when callers
        opt into `allow_local=True`. Regression test for the incomplete fix of
        GHSA-2jrp-274c-jhv3.
        """
        assert is_cloud_metadata_ip(ip) is True

    @pytest.mark.parametrize(
        'ip',
        [
            '64:ff9b::169.254.169.254',  # NAT64 wrap of AWS/GCP/Azure metadata
            '64:ff9b::a9fe:a9fe',  # Same, hex form of low 32 bits
            '64:ff9b::100.100.100.200',  # NAT64 wrap of Alibaba metadata
        ],
    )
    def test_nat64_metadata_detected(self, ip: str) -> None:
        """NAT64-wrapped (RFC 6052) metadata IPs must be blocked.

        In NAT64-configured networks, `64:ff9b::a.b.c.d` translates transparently
        to the IPv4 endpoint, so the wrapper must not disguise a metadata IP.
        """
        assert is_cloud_metadata_ip(ip) is True

    @pytest.mark.parametrize(
        'ip',
        [
            '2002:a9fe:a9fe::',  # 6to4 embedding 169.254.169.254 (AWS/GCP/Azure)
            '2002:6464:64c8::',  # 6to4 embedding 100.100.100.200 (Alibaba)
        ],
    )
    def test_6to4_metadata_detected(self, ip: str) -> None:
        """6to4-encoded (RFC 3056) metadata IPs must be blocked.

        On hosts with 6to4 routing, `2002:WWXX:YYZZ::` translates to the embedded
        IPv4 `W.X.Y.Z`, so the wrapper must not disguise a metadata IP.
        """
        assert is_cloud_metadata_ip(ip) is True

    @pytest.mark.parametrize(
        'ip',
        [
            # NAT64 RFC 8215 local-use prefix 64:ff9b:1::/48
            '64:ff9b:1::169.254.169.254',  # /96-style embedding
            '64:ff9b:1:a9fe:a9:fe00::',  # proper RFC 6052 /48 embedding
            # IPv4-compatible IPv6 ::a.b.c.d (deprecated)
            '::169.254.169.254',
            '::a9fe:a9fe',
            # ISATAP (RFC 5214) with a public prefix
            '2606:4700::5efe:169.254.169.254',
            '2606:4700::200:5efe:169.254.169.254',
            # Operator-chosen NAT64 prefix we cannot enumerate (caught by exhaustive sweep)
            '2001:db8:64::a9fe:a9fe',
            # Other clouds via transition forms
            '64:ff9b::169.254.170.2',  # AWS ECS creds via NAT64
            # Teredo (RFC 4380): client IPv4 is the low 32 bits XOR all-ones; 169.254.169.254
            '2001::5601:5601',
        ],
    )
    def test_transition_form_metadata_detected(self, ip: str) -> None:
        """Every standardized IPv6 transition encoding of a metadata IP must be blocked.

        Closes the class of bypasses behind CVE-2026-25580 / CVE-2026-46678: an IPv4
        metadata endpoint encoded as IPv4-mapped, IPv4-compatible, 6to4, NAT64 (any
        prefix), or ISATAP must not slip past the always-on cloud-metadata guard.
        """
        assert is_cloud_metadata_ip(ip) is True

    @pytest.mark.parametrize(
        'ip',
        [
            # Every entry in `_CLOUD_METADATA_IPV6`, with a zone identifier appended
            'fd00:ec2::254%251',  # AWS EC2 IMDS IPv6
            'fd00:ec2::23%251',  # AWS EKS Pod Identity Agent IPv6
            'fd20:ce::254%251',  # GCP IPv6 (IPv6-only instances)
            'fd00:42::42%251',  # Scaleway IPv6
            'fd00:c1::a9fe:a9fe%251',  # Oracle Cloud IPv6-only VNICs
            'fd00:a9fe:a9fe::1%251',  # Akamai (Linode) IPv6
            'fe80::a9fe:a9fe%251',  # OpenStack IPv6
            'fd00:ec2::254%1',  # any zone index works, no reconnaissance needed
            'fd00:ec2::254%eth0',  # named zones parse too, even where they do not route
            '::ffff:169.254.169.254%1',  # zone on a transition form
        ],
    )
    def test_zone_scoped_metadata_detected(self, ip: str) -> None:
        """Metadata IPs carrying an IPv6 zone identifier must be blocked.

        Python folds the zone id into `IPv6Address` equality and hashing, so a zoned
        spelling of a blocked address is not `in` the blocklist frozenset, while the
        kernel ignores the zone on a destination that is not link-local and delivers
        the request to the address anyway.
        """
        assert is_cloud_metadata_ip(ip) is True

    @pytest.mark.parametrize(
        'ip',
        [
            '::8.8.8.8',  # IPv4-compatible embedding public 8.8.8.8
            '2606:4700::5efe:8.8.8.8',  # ISATAP embedding public 8.8.8.8
            '64:ff9b::8.8.8.8',  # NAT64 embedding public 8.8.8.8
            '2606:4700:4700::1111',  # ordinary public IPv6 (low bits must not be misread)
        ],
    )
    def test_transition_form_public_not_metadata(self, ip: str) -> None:
        """Transition forms embedding a non-metadata IPv4 must not be misflagged."""
        assert is_cloud_metadata_ip(ip) is False

    def test_invalid_ip_not_metadata(self) -> None:
        assert is_cloud_metadata_ip('not-an-ip') is False


class TestValidateUrlProtocol:
    """Tests for validate_url_protocol function."""

    @pytest.mark.parametrize(
        'url',
        [
            'http://example.com',
            'https://example.com',
            'HTTP://EXAMPLE.COM',
            'HTTPS://EXAMPLE.COM',
        ],
    )
    def test_allowed_protocols(self, url: str) -> None:
        scheme, is_https = validate_url_protocol(url)
        assert scheme in ('http', 'https')
        assert is_https == (scheme == 'https')

    @pytest.mark.parametrize(
        ('url', 'protocol'),
        [
            ('file:///etc/passwd', 'file'),
            ('ftp://ftp.example.com/file.txt', 'ftp'),
            ('gopher://gopher.example.com', 'gopher'),
            ('gs://bucket/object', 'gs'),
            ('s3://bucket/key', 's3'),
            ('data:text/plain,hello', 'data'),
            ('javascript:alert(1)', 'javascript'),
        ],
    )
    def test_blocked_protocols(self, url: str, protocol: str) -> None:
        with pytest.raises(ValueError, match=f'URL protocol "{protocol}" is not allowed'):
            validate_url_protocol(url)


class TestExtractHostAndPort:
    """Tests for extract_host_and_port function."""

    def test_basic_http_url(self) -> None:
        hostname, path, port, is_https = extract_host_and_port('http://example.com/path')
        assert hostname == 'example.com'
        assert path == '/path'
        assert port == 80
        assert is_https is False

    def test_basic_https_url(self) -> None:
        hostname, path, port, is_https = extract_host_and_port('https://example.com/path')
        assert hostname == 'example.com'
        assert path == '/path'
        assert port == 443
        assert is_https is True

    def test_custom_port(self) -> None:
        hostname, path, port, is_https = extract_host_and_port('http://example.com:8080/path')
        assert hostname == 'example.com'
        assert path == '/path'
        assert port == 8080
        assert is_https is False

    def test_path_with_query_string(self) -> None:
        hostname, path, port, is_https = extract_host_and_port('https://example.com/path?query=value')
        assert hostname == 'example.com'
        assert path == '/path?query=value'
        assert port == 443
        assert is_https is True

    def test_path_with_fragment(self) -> None:
        hostname, path, port, is_https = extract_host_and_port('https://example.com/path#fragment')
        assert hostname == 'example.com'
        assert path == '/path#fragment'
        assert port == 443
        assert is_https is True

    def test_semicolon_parameters_preserved(self) -> None:
        """A `;params` segment is part of the path, so it has to survive the rebuild of the request path."""
        hostname, path, port, is_https = extract_host_and_port('https://example.com/path;param?x=1#frag')
        assert hostname == 'example.com'
        assert path == '/path;param?x=1#frag'
        assert port == 443
        assert is_https is True

    def test_empty_path(self) -> None:
        hostname, path, port, is_https = extract_host_and_port('https://example.com')
        assert hostname == 'example.com'
        assert path == '/'
        assert port == 443
        assert is_https is True

    def test_invalid_url_no_hostname(self) -> None:
        with pytest.raises(ValueError, match='Invalid URL: no hostname found'):
            extract_host_and_port('http://')


class TestBuildUrlWithIp:
    """Tests for build_url_with_ip function."""

    def test_http_default_port(self) -> None:
        resolved = ResolvedUrl(
            resolved_ip='203.0.113.50', hostname='example.com', port=80, is_https=False, path='/path'
        )
        url = build_url_with_ip(resolved)
        assert url == 'http://203.0.113.50/path'

    def test_https_default_port(self) -> None:
        resolved = ResolvedUrl(
            resolved_ip='203.0.113.50', hostname='example.com', port=443, is_https=True, path='/path'
        )
        url = build_url_with_ip(resolved)
        assert url == 'https://203.0.113.50/path'

    def test_custom_port(self) -> None:
        resolved = ResolvedUrl(
            resolved_ip='203.0.113.50', hostname='example.com', port=8080, is_https=False, path='/path'
        )
        url = build_url_with_ip(resolved)
        assert url == 'http://203.0.113.50:8080/path'

    def test_ipv6_address(self) -> None:
        resolved = ResolvedUrl(resolved_ip='2001:db8::1', hostname='example.com', port=443, is_https=True, path='/path')
        url = build_url_with_ip(resolved)
        assert url == 'https://[2001:db8::1]/path'

    def test_ipv6_address_custom_port(self) -> None:
        resolved = ResolvedUrl(
            resolved_ip='2001:db8::1', hostname='example.com', port=8443, is_https=True, path='/path'
        )
        url = build_url_with_ip(resolved)
        assert url == 'https://[2001:db8::1]:8443/path'


class TestResolveRedirectUrl:
    """Tests for resolve_redirect_url function."""

    def test_absolute_url(self) -> None:
        """Test that absolute URLs are returned as-is."""
        result = resolve_redirect_url('https://example.com/path', 'https://other.com/new-path')
        assert result == 'https://other.com/new-path'

    def test_protocol_relative_url(self) -> None:
        """Test that protocol-relative URLs use the current scheme."""
        result = resolve_redirect_url('https://example.com/path', '//other.com/new-path')
        assert result == 'https://other.com/new-path'

        result = resolve_redirect_url('http://example.com/path', '//other.com/new-path')
        assert result == 'http://other.com/new-path'

    def test_absolute_path(self) -> None:
        """Test that absolute paths are resolved against the current URL."""
        result = resolve_redirect_url('https://example.com/old/path', '/new/path')
        assert result == 'https://example.com/new/path'

    def test_relative_path(self) -> None:
        """Test that relative paths are resolved against the current URL."""
        result = resolve_redirect_url('https://example.com/old/path', 'new-file.txt')
        assert result == 'https://example.com/old/new-file.txt'

    def test_protocol_relative_url_preserves_query_and_fragment(self) -> None:
        """Test that protocol-relative URLs preserve query strings and fragments."""
        result = resolve_redirect_url('https://example.com/path', '//cdn.example.com/file.txt?token=abc#section')
        assert result == 'https://cdn.example.com/file.txt?token=abc#section'


class TestResolveHostname:
    """Tests for resolve_hostname function."""

    async def test_resolve_success(self, mock_dns: AsyncMock) -> None:
        mock_dns.return_value = [
            (2, 1, 6, '', ('93.184.215.14', 0)),
            (2, 1, 6, '', ('93.184.215.14', 0)),  # Duplicate should be removed
        ]
        ips = await resolve_hostname('example.com')
        assert ips == ['93.184.215.14']

    async def test_resolve_failure(self, mock_dns: AsyncMock) -> None:
        import socket

        mock_dns.side_effect = socket.gaierror('DNS lookup failed')
        with pytest.raises(ValueError, match='DNS resolution failed for hostname'):
            await resolve_hostname('nonexistent.invalid')


class TestValidateAndResolveUrl:
    """Tests for validate_and_resolve_url function."""

    async def test_public_ip_allowed(self, mock_dns: AsyncMock) -> None:
        mock_dns.return_value = [(2, 1, 6, '', ('93.184.215.14', 0))]
        resolved = await validate_and_resolve_url('https://example.com/path', allow_local=False)
        assert resolved.resolved_ip == '93.184.215.14'
        assert resolved.hostname == 'example.com'
        assert resolved.port == 443
        assert resolved.is_https is True
        assert resolved.path == '/path'

    async def test_private_ip_blocked_by_default(self, mock_dns: AsyncMock) -> None:
        mock_dns.return_value = [(2, 1, 6, '', ('192.168.1.1', 0))]
        with pytest.raises(ValueError, match='Access to private/internal IP address'):
            await validate_and_resolve_url('http://internal.local/path', allow_local=False)

    async def test_private_ip_allowed_with_allow_local(self, mock_dns: AsyncMock) -> None:
        mock_dns.return_value = [(2, 1, 6, '', ('192.168.1.1', 0))]
        resolved = await validate_and_resolve_url('http://internal.local/path', allow_local=True)
        assert resolved.resolved_ip == '192.168.1.1'

    async def test_cloud_metadata_always_blocked(self, mock_dns: AsyncMock) -> None:
        mock_dns.return_value = [(2, 1, 6, '', ('169.254.169.254', 0))]
        with pytest.raises(ValueError, match='Access to cloud metadata service'):
            await validate_and_resolve_url('http://metadata.google.internal/path', allow_local=True)

    async def test_alibaba_cloud_metadata_always_blocked(self, mock_dns: AsyncMock) -> None:
        mock_dns.return_value = [(2, 1, 6, '', ('100.100.100.200', 0))]
        with pytest.raises(ValueError, match='Access to cloud metadata service'):
            await validate_and_resolve_url('http://metadata.aliyun.internal/path', allow_local=True)

    async def test_tencent_cloud_metadata_always_blocked(self, mock_dns: AsyncMock) -> None:
        mock_dns.return_value = [(2, 1, 6, '', ('169.254.0.23', 0))]
        with pytest.raises(ValueError, match='Access to cloud metadata service'):
            await validate_and_resolve_url('http://metadata.tencentyun.com/latest/meta-data/', allow_local=True)

    @pytest.mark.parametrize(
        'url',
        [
            'http://[::ffff:169.254.169.254]/latest/meta-data/',  # IPv4-mapped IPv6 literal
            'http://[::ffff:a9fe:a9fe]/latest/meta-data/',  # Same address, hex form
            'http://[::ffff:100.100.100.200]/latest/meta-data/',  # Alibaba via IPv4-mapped IPv6
            'http://[64:ff9b::169.254.169.254]/latest/meta-data/',  # NAT64 wrap of metadata IP
            'http://[64:ff9b::a9fe:a9fe]/latest/meta-data/',  # Same, hex form
            'http://[2002:a9fe:a9fe::]/latest/meta-data/',  # 6to4 wrap of metadata IP
            'http://[64:ff9b:1::169.254.169.254]/latest/meta-data/',  # NAT64 RFC 8215 local-use prefix
            'http://[64:ff9b:1:a9fe:a9:fe00::]/latest/meta-data/',  # Same, proper RFC 6052 /48 embedding
            'http://[::169.254.169.254]/latest/meta-data/',  # IPv4-compatible IPv6
            'http://[::a9fe:a9fe]/latest/meta-data/',  # Same, hex form
            'http://[2606:4700::5efe:169.254.169.254]/latest/meta-data/',  # ISATAP, public prefix
            'http://[2001:db8:64::a9fe:a9fe]/latest/meta-data/',  # operator-chosen NAT64 prefix
        ],
    )
    async def test_transition_address_metadata_url_blocked_with_allow_local(self, url: str) -> None:
        """IPv6-encoded transition forms of metadata URLs must be blocked even with `allow_local=True`.

        Regression test for the incomplete-fix chain GHSA-2jrp-274c-jhv3 / CVE-2026-46678:
        an IPv4 metadata endpoint encoded as IPv4-mapped, IPv4-compatible, 6to4, NAT64 (any
        prefix, including RFC 8215 local-use and operator-chosen prefixes), or ISATAP must
        not bypass the always-on cloud-metadata guard, since dual-stack / NAT64 routing
        still delivers the request to the underlying IPv4 metadata endpoint.
        """
        with pytest.raises(ValueError, match='Access to cloud metadata service'):
            await validate_and_resolve_url(url, allow_local=True)

    @pytest.mark.parametrize(
        'url',
        [
            'http://[fd00:ec2::254%251]/latest/meta-data/iam/security-credentials/',
            'http://[fd00:ec2::23%251]/latest/meta-data/',
            'http://[fd20:ce::254%251]/computeMetadata/v1/',
            'http://[fd00:42::42%251]/conf',
            'http://[fd00:c1::a9fe:a9fe%251]/opc/v2/instance/',
            'http://[fd00:a9fe:a9fe::1%251]/v1/instance',
            'http://[fe80::a9fe:a9fe%251]/openstack/latest/meta_data.json',
            'http://[fd00:ec2::254%1]/latest/meta-data/',
        ],
    )
    async def test_zone_scoped_metadata_url_blocked_with_allow_local(self, url: str) -> None:
        """A zone identifier on a metadata URL must not bypass the always-on guard."""
        with pytest.raises(ValueError, match='Access to cloud metadata service'):
            await validate_and_resolve_url(url, allow_local=True)

    async def test_zone_scoped_metadata_dns_blocked_with_allow_local(self, mock_dns: AsyncMock) -> None:
        """A hostname resolving to a zone-scoped metadata address is still blocked."""
        mock_dns.return_value = [(10, 1, 6, '', ('fd00:ec2::254%251', 0, 0, 251))]
        with pytest.raises(ValueError, match='Access to cloud metadata service'):
            await validate_and_resolve_url('http://attacker.example.com/path', allow_local=True)

    async def test_zone_scoped_link_local_still_reachable_with_allow_local(self) -> None:
        """A zone is dropped for classification only, and reaches the socket layer in the spelling it reads.

        A URL writes the zone identifier's `%` as `%25` (RFC 6874), and `socket` reads the digits after a bare
        `%` as the zone number, so `%251` names zone 1: the connect URL has to say `%1` or the request goes out
        of interface 251.
        """
        resolved = await validate_and_resolve_url('http://[fe80::1%251]/status', allow_local=True)
        assert resolved.resolved_ip == 'fe80::1%1'
        assert build_url_with_ip(resolved) == 'http://[fe80::1%1]/status'

    async def test_zone_scoped_private_ip_blocked_by_default(self) -> None:
        with pytest.raises(ValueError, match='Access to private/internal IP address'):
            await validate_and_resolve_url('http://[fe80::1%251]/status', allow_local=False)

    async def test_ipv4_mapped_ipv6_metadata_dns_blocked_with_allow_local(self, mock_dns: AsyncMock) -> None:
        """A hostname that resolves to the IPv4-mapped IPv6 form of a metadata IP is still blocked."""
        mock_dns.return_value = [(10, 1, 6, '', ('::ffff:169.254.169.254', 0, 0, 0))]
        with pytest.raises(ValueError, match='Access to cloud metadata service'):
            await validate_and_resolve_url('http://attacker.example.com/path', allow_local=True)

    async def test_iana_reserved_ipv4_blocked(self, mock_dns: AsyncMock) -> None:
        """IANA-reserved IPv4 ranges (TEST-NETs, benchmarking, etc.) are blocked by default."""
        mock_dns.return_value = [(2, 1, 6, '', ('198.18.0.1', 0))]
        with pytest.raises(ValueError, match='Access to private/internal IP address'):
            await validate_and_resolve_url('http://benchmark.example.com/path', allow_local=False)

    async def test_nat64_private_ipv4_blocked(self) -> None:
        """NAT64-wrapped private IPv4 addresses are blocked by default."""
        with pytest.raises(ValueError, match='Access to private/internal IP address'):
            await validate_and_resolve_url('http://[64:ff9b::192.168.1.1]/path', allow_local=False)

    async def test_literal_ip_address_in_url(self) -> None:
        resolved = await validate_and_resolve_url('http://8.8.8.8/path', allow_local=False)
        assert resolved.resolved_ip == '8.8.8.8'
        assert resolved.hostname == '8.8.8.8'

    async def test_literal_private_ip_blocked(self) -> None:
        with pytest.raises(ValueError, match='Access to private/internal IP address'):
            await validate_and_resolve_url('http://192.168.1.1/path', allow_local=False)

    async def test_any_private_ip_blocks_request(self, mock_dns: AsyncMock) -> None:
        mock_dns.return_value = [
            (2, 1, 6, '', ('93.184.215.14', 0)),
            (2, 1, 6, '', ('192.168.1.1', 0)),
        ]
        with pytest.raises(ValueError, match='Access to private/internal IP address'):
            await validate_and_resolve_url('http://example.com/path', allow_local=False)

    async def test_6to4_address_blocked(self) -> None:
        # 2002:c0a8:0101::1 embeds 192.168.1.1
        with pytest.raises(ValueError, match='Access to private/internal IP address'):
            await validate_and_resolve_url('http://[2002:c0a8:0101::1]/path', allow_local=False)

    async def test_cgnat_range_blocked(self, mock_dns: AsyncMock) -> None:
        mock_dns.return_value = [(2, 1, 6, '', ('100.64.0.1', 0))]
        with pytest.raises(ValueError, match='Access to private/internal IP address'):
            await validate_and_resolve_url('http://cgnat-host.internal/path', allow_local=False)


RequestHandler = Callable[[httpx2.Request], httpx2.Response]


def stream_response(body: bytes, *, content_encoding: str | None = None) -> RequestHandler:
    """Builds a handler serving `body` as a streamed response, so it is read through `aiter_raw`."""
    return chunked_stream_response([body], content_encoding=content_encoding)


def chunked_stream_response(chunks: list[bytes], *, content_encoding: str | None = None) -> RequestHandler:
    """Builds a handler serving raw response-body chunks through `aiter_raw`."""
    headers = {'content-encoding': content_encoding} if content_encoding else {}

    def handle_request(request: httpx2.Request) -> httpx2.Response:
        async def stream() -> AsyncIterator[bytes]:
            for chunk in chunks:
                yield chunk

        return httpx2.Response(200, content=stream(), headers=headers, request=request)

    return handle_request


def gated_stream_response(first: bytes, rest: bytes, *, started: anyio.Event, release: anyio.Event) -> RequestHandler:
    """Serves `first`, signals `started`, then serves `rest` once `release` is set."""

    def handle_request(request: httpx2.Request) -> httpx2.Response:
        async def stream() -> AsyncIterator[bytes]:
            yield first
            started.set()
            await release.wait()
            yield rest

        return httpx2.Response(200, content=stream(), request=request)

    return handle_request


class TestSafeDownload:
    """Tests for safe_download function."""

    def test_public_from_models(self) -> None:
        """`pydantic_ai.models.safe_download` is the function `download_item` and `web_fetch_tool` use."""
        assert models.safe_download is safe_download
        assert models.OutgoingRequest is OutgoingRequest
        assert models.PerRequestHeadersFunc is PerRequestHeadersFunc

    def test_parameters_after_url_are_keyword_only(self) -> None:
        url, *options = inspect.signature(models.safe_download).parameters.values()
        assert url.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
        assert options
        assert all(option.kind is inspect.Parameter.KEYWORD_ONLY for option in options)

    async def test_private_ip_error_names_allow_local(self, mock_dns: AsyncMock, mock_ssrf_client: MagicMock) -> None:
        """A direct caller is pointed at `allow_local`, and a file URL user at `force_download`."""
        mock_dns.return_value = [(2, 1, 6, '', ('192.168.1.1', 0))]

        with pytest.raises(ValueError) as exc_info:
            await models.safe_download('http://internal.local/file.txt')
        assert str(exc_info.value) == (
            'Access to private/internal IP address (192.168.1.1) is blocked. '
            "Pass `allow_local=True` to allow local network access, or set `force_download='allow-local'` on a file URL."
        )
        mock_ssrf_client.return_value.get.assert_not_called()

    async def test_negative_max_bytes_rejected(self) -> None:
        with pytest.raises(ValueError, match='max_bytes must be non-negative'):
            await safe_download('https://example.com/file.txt', max_bytes=-1)

    async def test_successful_download(self, mock_dns: AsyncMock, mock_ssrf_client: MagicMock) -> None:
        mock_response = AsyncMock()
        mock_response.is_redirect = False
        mock_response.raise_for_status = lambda: None
        mock_response.content = b'test content'

        mock_dns.return_value = [(2, 1, 6, '', ('93.184.215.14', 0))]

        mock_client = AsyncMock()
        mock_client.get.return_value = mock_response
        mock_ssrf_client.return_value = mock_client

        response = await safe_download('https://example.com/file.txt')
        assert response.content == b'test content'

        mock_client.get.assert_called_once()
        call_args = mock_client.get.call_args
        assert '93.184.215.14' in call_args[0][0]
        assert call_args[1]['headers']['Host'] == 'example.com'
        assert call_args[1]['extensions'] == {'sni_hostname': 'example.com'}

    @pytest.mark.skipif(
        Version(version('httpx2')) < Version('2.13.1'),
        reason='`httpcore2` before 2.13.1 ignores `sni_hostname` in a proxy tunnel',
    )
    async def test_proxy_tunnel_tls_names_original_hostname(
        self, mock_dns: AsyncMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Through a proxy, the TLS handshake in the `CONNECT` tunnel names the original host, not the resolved IP.

        The server picks its certificate by that name. This can't be a VCR test: the handshake happens below
        HTTPX. The local proxy captures the client's first TLS record and closes, so nothing leaves the machine.
        """
        mock_dns.return_value = [(2, 1, 6, '', ('93.184.215.14', 0))]
        for var in ('http_proxy', 'https_proxy', 'all_proxy', 'no_proxy', 'ssl_cert_file', 'ssl_cert_dir'):
            monkeypatch.delenv(var, raising=False)
            monkeypatch.delenv(var.upper(), raising=False)

        tunnels: list[tuple[bytes, bytes]] = []

        async def capture_tunnel(stream: SocketStream) -> None:
            async with stream:
                received = BufferedByteReceiveStream(stream)
                request = await received.receive_until(b'\r\n\r\n', max_bytes=4096)
                await stream.send(b'HTTP/1.1 200 Connection established\r\n\r\n')
                # A TLS record header is 5 bytes, and its last two are the record's length.
                record_header = await received.receive_exactly(5)
                client_hello = await received.receive_exactly(int.from_bytes(record_header[3:], 'big'))
                tunnels.append((request.partition(b'\r\n')[0], client_hello))

        async with await anyio.create_tcp_listener(local_host='127.0.0.1') as listener:
            monkeypatch.setenv('HTTPS_PROXY', f'http://127.0.0.1:{listener.extra(SocketAttribute.local_port)}')
            async with anyio.create_task_group() as proxy:
                proxy.start_soon(listener.serve, capture_tunnel)
                with pytest.raises(httpx2.RequestError):
                    await safe_download('https://example.com/file.txt')
                proxy.cancel_scope.cancel()

        ((connect, client_hello),) = tunnels
        assert connect == b'CONNECT 93.184.215.14:443 HTTP/1.1'
        hostname = b'example.com'
        # Server Name Indication (RFC 6066): the `host_name` type, the name's length, then the name.
        assert b'\x00' + len(hostname).to_bytes(2, 'big') + hostname in client_hello

    @pytest.mark.skipif(httpx is None, reason='legacy httpx is not installed')
    async def test_request_errors_remain_compatible_with_legacy_httpx(
        self, mock_dns: AsyncMock, mock_ssrf_client: MagicMock
    ) -> None:
        """Public download errors keep matching legacy httpx request handlers when available."""
        assert httpx is not None
        request = httpx2.Request('GET', 'https://93.184.215.14/file.txt')
        client = AsyncMock()
        client.get.side_effect = httpx2.ConnectError('Connection failed', request=request)
        mock_ssrf_client.return_value = client
        mock_dns.return_value = [(2, 1, 6, '', ('93.184.215.14', 0))]

        with pytest.raises(httpx.RequestError) as exc_info:
            await safe_download('https://example.com/file.txt')

        assert isinstance(exc_info.value, httpx2.RequestError)
        assert exc_info.value.request is request

    @pytest.mark.skipif(httpx is None, reason='legacy httpx is not installed')
    @pytest.mark.parametrize('max_bytes', [None, 64])
    async def test_status_errors_remain_compatible_with_legacy_httpx(
        self, mock_dns: AsyncMock, mock_ssrf_client: MagicMock, max_bytes: int | None
    ) -> None:
        """Public download errors keep matching legacy httpx status handlers when available.

        The status is checked before the body is read: this body fails to stream, so reading it
        first would raise a request error instead.
        """
        assert httpx is not None
        request = httpx2.Request('GET', 'https://93.184.215.14/file.txt')

        async def unreadable_body() -> AsyncIterator[bytes]:  # pragma: no cover
            yield b'partial'
            raise httpx2.ReadError('connection lost mid-body', request=request)

        response = httpx2.Response(404, content=unreadable_body(), request=request)
        client = AsyncMock()
        client.get.return_value = response
        mock_ssrf_client.return_value = client
        mock_dns.return_value = [(2, 1, 6, '', ('93.184.215.14', 0))]

        with pytest.raises(httpx.HTTPStatusError) as exc_info:
            await safe_download('https://example.com/file.txt', max_bytes=max_bytes)

        assert isinstance(exc_info.value, httpx2.HTTPStatusError)
        assert str(exc_info.value) == str(exc_info.value.__cause__)
        assert exc_info.value.request is request
        assert exc_info.value.response is response

    @pytest.mark.skipif(httpx is None, reason='legacy httpx is not installed')
    @pytest.mark.parametrize('max_bytes', [None, 64])
    async def test_body_read_errors_remain_compatible_with_legacy_httpx(
        self, serve_requests: Callable[[RequestHandler], None], max_bytes: int | None
    ) -> None:
        """A transport failure that only surfaces while the body streams stays legacy-catchable.

        The unbounded path reads through `aread` and the bounded one through `aiter_raw`, so both
        boundaries are exercised.
        """
        assert httpx is not None

        def handle_request(request: httpx2.Request) -> httpx2.Response:
            async def stream() -> AsyncIterator[bytes]:
                yield b'partial'
                raise httpx2.ReadError('connection lost mid-body', request=request)

            return httpx2.Response(200, content=stream(), request=request)

        serve_requests(handle_request)

        with pytest.raises(httpx.RequestError) as exc_info:
            await safe_download('https://example.com/file.txt', max_bytes=max_bytes)

        assert isinstance(exc_info.value, httpx2.RequestError)

    @pytest.mark.skipif(httpx is None, reason='legacy httpx is not installed')
    @pytest.mark.parametrize('max_bytes', [None, 512])
    async def test_gzip_decoding_errors_remain_compatible_with_legacy_httpx(
        self, serve_requests: Callable[[RequestHandler], None], max_bytes: int | None
    ) -> None:
        """A malformed gzip body raises an error both families' decoding handlers match."""
        assert httpx is not None
        encoded = bytearray(gzip.compress(b'corrupt gzip body'))
        encoded[-8] ^= 0xFF
        serve_requests(stream_response(bytes(encoded), content_encoding='gzip'))

        with pytest.raises(httpx.DecodingError) as exc_info:
            await safe_download('https://example.com/file.txt', max_bytes=max_bytes)

        assert isinstance(exc_info.value, httpx2.DecodingError)
        assert isinstance(exc_info.value, httpx.RequestError)
        assert exc_info.value.request.url.path == '/file.txt'

    @pytest.mark.parametrize(
        ('url', 'expected_url', 'expected_host'),
        [
            ('https://example.com/file.txt', 'https://93.184.215.14/file.txt', 'example.com'),
            ('https://example.com:8443/file.txt', 'https://93.184.215.14:8443/file.txt', 'example.com:8443'),
            ('http://example.com/file.txt', 'http://93.184.215.14/file.txt', 'example.com'),
            ('http://example.com:8080/file.txt', 'http://93.184.215.14:8080/file.txt', 'example.com:8080'),
            (
                'https://[2606:4700:4700::1111]:8443/file.txt',
                'https://[2606:4700:4700::1111]:8443/file.txt',
                '[2606:4700:4700::1111]:8443',
            ),
            (
                'https://[2606:4700:4700::1111]/file.txt',
                'https://[2606:4700:4700::1111]/file.txt',
                '[2606:4700:4700::1111]',
            ),
            (
                'http://[2606:4700:4700::1111]/file.txt',
                'http://[2606:4700:4700::1111]/file.txt',
                '[2606:4700:4700::1111]',
            ),
            ('http://93.184.215.14:8080/file.txt', 'http://93.184.215.14:8080/file.txt', '93.184.215.14:8080'),
        ],
    )
    async def test_request_url_and_host_header(
        self, url: str, expected_url: str, expected_host: str, mock_dns: AsyncMock, mock_ssrf_client: MagicMock
    ) -> None:
        """The request goes to the resolved IP, with the URL's host and non-default port as the Host header.

        The Host header matches the connect URL and RFC 9110 §7.2, and replaces any the caller
        passes, in any case.
        """
        mock_response = AsyncMock()
        mock_response.is_redirect = False
        mock_response.raise_for_status = lambda: None

        mock_dns.return_value = [(2, 1, 6, '', ('93.184.215.14', 0))]

        mock_client = AsyncMock()
        mock_client.get.return_value = mock_response
        mock_ssrf_client.return_value = mock_client

        await safe_download(
            url, headers={'Host': 'attacker.example', 'host': 'attacker.example', 'HOST': 'attacker.example'}
        )

        call_args = mock_client.get.call_args
        assert call_args[0][0] == expected_url
        sent_host = {name: value for name, value in call_args[1]['headers'].items() if name.lower() == 'host'}
        assert sent_host == {'Host': expected_host}

    @pytest.fixture
    def serve_requests(self, mock_dns: AsyncMock, monkeypatch: pytest.MonkeyPatch) -> Callable[[RequestHandler], None]:
        """Serves canned responses to `safe_download` through an `httpx2.MockTransport`.

        Also resolves every hostname to a public IP, so the download reaches the handler.
        """

        def serve(handler: RequestHandler) -> None:
            mock_dns.return_value = [(2, 1, 6, '', ('93.184.215.14', 0))]
            client = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))

            def create_http_client(*, timeout: int) -> httpx2.AsyncClient:
                return client

            monkeypatch.setattr('pydantic_ai._ssrf.create_async_httpx2_client', create_http_client)

        return serve

    async def test_max_bytes_reads_streamed_body(self, serve_requests: Callable[[RequestHandler], None]) -> None:
        """A bounded download buffers a streamed response only after enforcing its limit."""
        serve_requests(lambda request: httpx2.Response(200, content=b'streamed content', request=request))

        response = await safe_download('https://example.com/file.txt', max_bytes=16)

        assert response.content == b'streamed content'

    async def test_max_bytes_rejects_oversized_streamed_body(
        self, serve_requests: Callable[[RequestHandler], None]
    ) -> None:
        """A missing or false content-length header cannot bypass the streamed-body limit."""
        serve_requests(lambda request: httpx2.Response(200, content=b'content longer than the limit', request=request))

        with pytest.raises(ValueError, match='maximum size of 16 bytes'):
            await safe_download('https://example.com/file.txt', max_bytes=16)

    async def test_max_bytes_rejects_body_that_decodes_oversized(
        self, serve_requests: Callable[[RequestHandler], None]
    ) -> None:
        """A small compressed body that expands past the limit is rejected on its decoded size."""
        encoded = gzip.compress(bytes(1_000_000))
        serve_requests(stream_response(encoded, content_encoding='gzip'))

        assert len(encoded) < 100_000
        with pytest.raises(ValueError, match='maximum size of 100000 bytes'):
            await safe_download('https://example.com/file.txt', max_bytes=100_000)

    @pytest.fixture
    def decoded_sizes(self, monkeypatch: pytest.MonkeyPatch) -> list[int]:
        """Records how many bytes each real zlib `decompress` call hands back to the gzip reader.

        Their sum is the most decoded data the reader ever buffers, which its result alone
        cannot show: a reader that decoded everything before checking the cap raises the same error.
        """
        sizes: list[int] = []
        decompressobj = zlib.decompressobj

        class CountingDecompressor:
            def __init__(self, wbits: int) -> None:
                self._decompressor = decompressobj(wbits)

            def decompress(self, data: bytes, max_length: int = 0) -> bytes:
                decoded = self._decompressor.decompress(data, max_length)
                sizes.append(len(decoded))
                return decoded

            def __getattr__(self, name: str) -> object:
                return getattr(self._decompressor, name)

        monkeypatch.setattr(_ssrf.zlib, 'decompressobj', CountingDecompressor)
        return sizes

    async def test_max_bytes_rejects_gzip_bomb_without_materializing_full_decoded_body(
        self, serve_requests: Callable[[RequestHandler], None], decoded_sizes: list[int]
    ) -> None:
        """A single highly compressible raw chunk is rejected without buffering the full expansion.

        `aiter_bytes` would materialize the entire decoded bomb before any size check; the capped
        path must use `max_length` decompression so peak decoded buffering stays near the limit.
        It decodes exactly one byte past the limit, which tells an oversized body from one that fills it.
        """
        # ~1 MiB of zeros compresses to a tiny gzip payload delivered as one network chunk.
        encoded = gzip.compress(bytes(1_000_000))
        max_bytes = 10_000
        serve_requests(stream_response(encoded, content_encoding='gzip'))

        assert len(encoded) < max_bytes
        with pytest.raises(DownloadTooLargeError, match=f'maximum size of {max_bytes} bytes'):
            await safe_download('https://example.com/file.txt', max_bytes=max_bytes)
        assert sum(decoded_sizes) == max_bytes + 1

    @pytest.mark.parametrize('split', [False, True], ids=['one-chunk', 'two-chunks'])
    async def test_max_bytes_rejects_oversized_encoded_body(
        self, serve_requests: Callable[[RequestHandler], None], split: bool
    ) -> None:
        """The limit bounds the encoded stream too, so a body that decodes small can't stream on unchecked.

        The encoded size is counted across chunks, each of which fits the limit on its own.
        """
        payload = bytes(range(256))
        encoded = gzip.compress(payload)
        max_bytes = len(encoded) - 1
        half = len(encoded) // 2
        chunks = [encoded[:half], encoded[half:]] if split else [encoded]
        serve_requests(chunked_stream_response(chunks, content_encoding='gzip'))

        assert len(payload) < max_bytes
        with pytest.raises(DownloadTooLargeError, match=f'maximum size of {max_bytes} bytes'):
            await safe_download('https://example.com/file.txt', max_bytes=max_bytes)

    async def test_max_bytes_decodes_compressed_body_once(
        self, serve_requests: Callable[[RequestHandler], None]
    ) -> None:
        """A bounded download of a compressed body decodes it exactly once.

        The client advertises `gzip` on every request, so the streamed path buffers already-decoded
        bytes; carrying `content-encoding` into the reconstructed response would decode them again.
        """
        serve_requests(
            lambda request: httpx2.Response(
                200,
                content=gzip.compress(b'streamed content'),
                headers={'content-encoding': 'gzip'},
                request=request,
            )
        )

        response = await safe_download('https://example.com/file.txt', max_bytes=64)

        assert response.content == b'streamed content'
        assert 'content-encoding' not in response.headers
        # The encoded body's length no longer applies.
        assert response.headers['content-length'] == str(len(b'streamed content'))

    async def test_max_bytes_follows_redirect(self, serve_requests: Callable[[RequestHandler], None]) -> None:
        """A bounded download closes each streamed redirect hop before re-requesting."""

        def handle_request(request: httpx2.Request) -> httpx2.Response:
            if request.url.path == '/file.txt':
                return httpx2.Response(302, headers={'location': 'https://example.com/final.txt'}, request=request)
            return stream_response(b'redirected content')(request)

        serve_requests(handle_request)

        response = await safe_download('https://example.com/file.txt', max_bytes=64)

        assert response.content == b'redirected content'

    async def test_max_bytes_reads_streamed_identity_body(
        self, serve_requests: Callable[[RequestHandler], None]
    ) -> None:
        """Unencoded bodies are read via `aiter_raw` under the size cap."""
        serve_requests(stream_response(b'streamed content'))

        response = await safe_download('https://example.com/file.txt', max_bytes=64)
        assert response.content == b'streamed content'

    @pytest.mark.parametrize('max_bytes', [0, 16])
    async def test_max_bytes_rejects_oversized_streamed_identity_body(
        self, serve_requests: Callable[[RequestHandler], None], max_bytes: int
    ) -> None:
        """`max_bytes=0` is a limit like any other, not a missing one."""
        serve_requests(stream_response(b'content longer than the limit'))

        with pytest.raises(DownloadTooLargeError, match=f'maximum size of {max_bytes} bytes'):
            await safe_download('https://example.com/file.txt', max_bytes=max_bytes)

    async def test_default_max_bytes_rejects_oversized_body(
        self, serve_requests: Callable[[RequestHandler], None], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Without `max_bytes`, a body over the default 50 MiB limit is refused."""
        assert DEFAULT_MAX_DOWNLOAD_BYTES == models._MAX_FILE_URL_DOWNLOAD_BYTES == 50 * 1024 * 1024  # pyright: ignore[reportPrivateUsage]
        assert inspect.signature(safe_download).parameters['max_bytes'].default is DEFAULT_MAX_DOWNLOAD_BYTES
        assert safe_download.__kwdefaults__ is not None
        monkeypatch.setitem(safe_download.__kwdefaults__, 'max_bytes', 1024)
        serve_requests(stream_response(bytes(1025)))

        with pytest.raises(DownloadTooLargeError, match='maximum size of 1024 bytes'):
            await safe_download('https://example.com/file.txt')

    @pytest.mark.parametrize('max_bytes', [None, 64])
    async def test_x_gzip_alias(self, serve_requests: Callable[[RequestHandler], None], max_bytes: int | None) -> None:
        payload = b'x-gzip body'
        serve_requests(stream_response(gzip.compress(payload), content_encoding='x-gzip'))

        response = await safe_download('https://example.com/file.txt', max_bytes=max_bytes)
        assert response.content == payload

    @pytest.mark.parametrize('max_bytes', [None, 512])
    @pytest.mark.parametrize('split_after', [None, 'member', 'header'])
    async def test_decodes_all_gzip_members(
        self,
        serve_requests: Callable[[RequestHandler], None],
        max_bytes: int | None,
        split_after: str | None,
    ) -> None:
        """Every gzip member is decoded, including members split across raw network chunks."""
        first = gzip.compress(b'first member\n')
        second = gzip.compress(b'second member\n')
        encoded = first + second
        if split_after == 'member':
            chunks = [encoded[: len(first)], encoded[len(first) :]]
        elif split_after == 'header':
            chunks = [encoded[: len(first) + 3], encoded[len(first) + 3 :]]
        else:
            chunks = [encoded]
        serve_requests(chunked_stream_response(chunks, content_encoding='gzip'))

        response = await safe_download('https://example.com/file.txt', max_bytes=max_bytes)

        assert response.content == b'first member\nsecond member\n'
        assert 'content-encoding' not in response.headers

    @pytest.mark.parametrize('max_bytes', [None, 512])
    @pytest.mark.parametrize('complete_prefix', [False, True], ids=['first-member', 'later-member'])
    async def test_rejects_truncated_gzip_member(
        self,
        serve_requests: Callable[[RequestHandler], None],
        max_bytes: int | None,
        complete_prefix: bool,
    ) -> None:
        """A missing CRC/ISIZE trailer is reported instead of returning partial content."""
        encoded = gzip.compress(b'x' * 200)[:-8]
        if complete_prefix:
            encoded = gzip.compress(b'complete member') + encoded
        serve_requests(stream_response(encoded, content_encoding='gzip'))

        with pytest.raises(httpx2.DecodingError, match='incomplete gzip') as exc_info:
            await safe_download('https://example.com/file.txt', max_bytes=max_bytes)

        assert exc_info.value.request.url.path == '/file.txt'

    @pytest.mark.parametrize('max_bytes', [None, 512])
    async def test_rejects_corrupt_gzip_member(
        self, serve_requests: Callable[[RequestHandler], None], max_bytes: int | None
    ) -> None:
        """CRC failures consistently use HTTPX's content-decoding error type, carrying zlib's reason."""
        encoded = bytearray(gzip.compress(b'corrupt gzip body'))
        encoded[-8] ^= 0xFF
        serve_requests(stream_response(bytes(encoded), content_encoding='gzip'))

        with pytest.raises(
            httpx2.DecodingError, match=r'^Invalid gzip response body: Error -3 while decompressing data: '
        ) as exc_info:
            await safe_download('https://example.com/file.txt', max_bytes=max_bytes)

        assert exc_info.value.request.url.path == '/file.txt'

    @pytest.mark.parametrize('max_bytes', [None, 0, 512])
    async def test_accepts_empty_gzip_body(
        self, serve_requests: Callable[[RequestHandler], None], max_bytes: int | None
    ) -> None:
        """Preserve the existing behavior for an empty body labelled as gzip."""
        serve_requests(stream_response(b'', content_encoding='gzip'))

        response = await safe_download('https://example.com/file.txt', max_bytes=max_bytes)

        assert response.content == b''

    @pytest.mark.parametrize('max_bytes', [None, 512])
    async def test_accepts_zero_padding_between_and_after_gzip_members(
        self, serve_requests: Callable[[RequestHandler], None], max_bytes: int | None
    ) -> None:
        """Preserve Python gzip compatibility for zero padding around later members."""
        encoded = gzip.compress(b'first') + b'\x00\x00' + gzip.compress(b'second') + b'\x00\x00'
        serve_requests(stream_response(encoded, content_encoding='gzip'))

        response = await safe_download('https://example.com/file.txt', max_bytes=max_bytes)

        assert response.content == b'firstsecond'

    async def test_max_bytes_applies_across_gzip_members(
        self, serve_requests: Callable[[RequestHandler], None], decoded_sizes: list[int]
    ) -> None:
        """The decoded-size limit is cumulative across concatenated gzip members.

        The later member is decoded only up to what is left of the limit, plus the one byte that
        shows the body is oversized.
        """
        encoded = gzip.compress(b'a' * 40) + gzip.compress(b'b' * 40)
        assert len(encoded) < 64
        serve_requests(stream_response(encoded, content_encoding='gzip'))

        with pytest.raises(DownloadTooLargeError, match='maximum size of 64 bytes'):
            await safe_download('https://example.com/file.txt', max_bytes=64)
        assert sum(decoded_sizes) == 64 + 1

    async def test_max_bytes_strips_identity_from_content_encoding(
        self, serve_requests: Callable[[RequestHandler], None]
    ) -> None:
        payload = b'identity stripped'
        serve_requests(stream_response(gzip.compress(payload), content_encoding='identity, gzip'))

        response = await safe_download('https://example.com/file.txt', max_bytes=64)
        assert response.content == payload

    # Content codings the bounded gzip reader does not handle, each with a body encoded in it.
    _NON_GZIP_CODINGS = [
        # `brotli.compress(b'decoded by httpx2')`
        pytest.param('br', bytes.fromhex('0b08806465636f6465642062792068747470783203'), id='br'),
        # `compression.zstd.compress(b'decoded by httpx2')`
        pytest.param('zstd', bytes.fromhex('28b52ffd20118900006465636f64656420627920687474707832'), id='zstd'),
        pytest.param('deflate', zlib.compress(b'decoded by httpx2'), id='deflate'),
        pytest.param('gzip, deflate', zlib.compress(gzip.compress(b'decoded by httpx2')), id='gzip, deflate'),
        pytest.param('not-a-real-coding', b'decoded by httpx2', id='not-a-real-coding'),
    ]

    @pytest.mark.parametrize(('coding', 'encoded'), _NON_GZIP_CODINGS)
    async def test_max_bytes_rejects_unsupported_content_encoding(
        self, serve_requests: Callable[[RequestHandler], None], coding: str, encoded: bytes
    ) -> None:
        """Brotli/zstd/deflate/stacked/unknown codings are rejected rather than decoded unsafely."""
        serve_requests(stream_response(encoded, content_encoding=coding))

        with pytest.raises(ValueError, match='Unsupported content-encoding for bounded download'):
            await safe_download('https://example.com/file.txt', max_bytes=64)

    @pytest.mark.parametrize(('coding', 'encoded'), _NON_GZIP_CODINGS)
    async def test_unbounded_download_leaves_content_encoding_to_httpx2(
        self, serve_requests: Callable[[RequestHandler], None], coding: str, encoded: bytes
    ) -> None:
        """With `max_bytes=None` (the unbounded opt-in), codings other than a single gzip are httpx2's to decode.

        httpx2 decodes what it supports on this install and passes the rest through, so the
        download matches what httpx2 makes of the same response on its own.
        """
        serve_requests(stream_response(encoded, content_encoding=coding))

        response = await safe_download('https://example.com/file.txt', max_bytes=None)

        assert response.content == httpx2.Response(200, content=encoded, headers={'content-encoding': coding}).content

    @pytest.mark.parametrize(
        ('headers', 'expected'),
        [
            pytest.param(None, 'identity, gzip', id='bounded'),
            pytest.param({'accept-encoding': 'identity'}, 'identity', id='caller-lowercase'),
            pytest.param({'ACCEPT-ENCODING': 'gzip'}, 'gzip', id='caller-uppercase'),
        ],
    )
    async def test_max_bytes_sets_bounded_accept_encoding(
        self, serve_requests: Callable[[RequestHandler], None], headers: dict[str, str] | None, expected: str
    ) -> None:
        """Bounded downloads negotiate only encodings that can be size-limited while streaming.

        A caller's own `Accept-Encoding`, in any case, is sent instead.
        """
        seen: list[str] = []

        def handle_request(request: httpx2.Request) -> httpx2.Response:
            seen.extend(request.headers.get_list('accept-encoding'))
            return stream_response(b'ok')(request)

        serve_requests(handle_request)

        response = await safe_download('https://example.com/file.txt', headers=headers, max_bytes=64)
        assert response.content == b'ok'
        assert seen == [expected]

    async def test_unbounded_download_sends_the_client_default_accept_encoding(
        self, serve_requests: Callable[[RequestHandler], None]
    ) -> None:
        """With `max_bytes=None`, the client's default `Accept-Encoding` goes out unchanged."""
        seen: list[str] = []

        def handle_request(request: httpx2.Request) -> httpx2.Response:
            seen.extend(request.headers.get_list('accept-encoding'))
            return stream_response(b'ok')(request)

        serve_requests(handle_request)

        response = await safe_download('https://example.com/file.txt', max_bytes=None)
        assert response.content == b'ok'
        assert seen == [httpx2.AsyncClient().headers['accept-encoding']]

    async def test_max_bytes_rejects_oversized_preloaded_body(
        self, serve_requests: Callable[[RequestHandler], None]
    ) -> None:
        """Transports that preload `content=` still enforce the decoded size cap."""
        serve_requests(lambda request: httpx2.Response(200, content=b'x' * 2000, request=request))

        with pytest.raises(ValueError, match='maximum size of 1024 bytes'):
            await safe_download('https://example.com/file.txt', max_bytes=1024)

    async def test_max_bytes_rejects_oversized_gzip_encoded_stream(
        self, serve_requests: Callable[[RequestHandler], None]
    ) -> None:
        """Encoded gzip wire traffic above the cap is rejected before full decompression."""
        # Incompressible-ish payload so the gzip frame itself exceeds a small cap.
        encoded = gzip.compress(bytes(range(256)) * 8)
        assert len(encoded) > 64
        serve_requests(stream_response(encoded, content_encoding='gzip'))

        with pytest.raises(ValueError, match='maximum size of 64 bytes'):
            await safe_download('https://example.com/file.txt', max_bytes=64)

    @pytest.mark.parametrize(
        ('payload', 'max_bytes'),
        [
            pytest.param(b'x' * 100, 100, id='decoded-size-at-cap'),
            pytest.param(bytes(range(256)), len(gzip.compress(bytes(range(256)))), id='encoded-size-at-cap'),
        ],
    )
    async def test_max_bytes_accepts_gzip_body_exactly_at_cap_with_split_trailer(
        self, serve_requests: Callable[[RequestHandler], None], payload: bytes, max_bytes: int
    ) -> None:
        """A valid gzip body whose size equals the cap must not fail when the trailer is a separate chunk.

        Either size can be the one at the cap: the decoded body, or the encoded stream.
        """
        encoded = gzip.compress(payload)
        assert max(len(payload), len(encoded)) == max_bytes

        def handle_request(request: httpx2.Request) -> httpx2.Response:
            async def stream() -> AsyncIterator[bytes]:
                yield encoded[:-8]
                yield encoded[-8:]

            return httpx2.Response(200, content=stream(), headers={'content-encoding': 'gzip'}, request=request)

        serve_requests(handle_request)

        response = await safe_download('https://example.com/file.txt', max_bytes=max_bytes)
        assert response.content == payload

    async def test_max_bytes_rejects_gzip_flush_overflow(
        self, serve_requests: Callable[[RequestHandler], None], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Streamed gzip rejects when the final flush would push the decoded body past the cap."""

        class _Flushy:
            eof = True
            unused_data = b''

            def decompress(self, data: bytes, max_length: int = 0) -> bytes:
                # No output for no input, like zlib: a decoder that drains until the output
                # runs dry, as httpx2's does, would otherwise loop forever on this fake.
                return b'abcd' if data else b''

            @property
            def unconsumed_tail(self) -> bytes:
                return b''

            def flush(self) -> bytes:
                return b'e'

        def _make_flushy(wbits: int) -> _Flushy:
            return _Flushy()

        monkeypatch.setattr(_ssrf.zlib, 'decompressobj', _make_flushy)
        serve_requests(stream_response(b'raw', content_encoding='gzip'))

        with pytest.raises(ValueError, match='maximum size of 4 bytes'):
            await safe_download('https://example.com/file.txt', max_bytes=4)

    async def test_gzip_flush_error_uses_httpx_decoding_error(
        self, serve_requests: Callable[[RequestHandler], None], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A zlib failure during finalization does not leak its implementation-specific type."""

        class _BadFlush:
            eof = False
            unused_data = b''
            unconsumed_tail = b''

            def decompress(self, data: bytes, max_length: int = 0) -> bytes:
                return b''

            def flush(self) -> bytes:
                raise zlib.error('invalid stream')

        def make_bad_flush(wbits: int) -> _BadFlush:
            return _BadFlush()

        monkeypatch.setattr(_ssrf.zlib, 'decompressobj', make_bad_flush)
        serve_requests(stream_response(b'raw', content_encoding='gzip'))

        with pytest.raises(httpx2.DecodingError, match='Invalid gzip response body') as exc_info:
            await safe_download('https://example.com/file.txt')

        assert exc_info.value.request.url.path == '/file.txt'

    @pytest.mark.parametrize(
        ('redirect_ip', 'allow_local'),
        [('140.82.114.4', False), ('192.168.1.1', True)],
        ids=['public', 'private-with-allow-local'],
    )
    async def test_redirect_followed(
        self, mock_dns: AsyncMock, mock_ssrf_client: MagicMock, redirect_ip: str, allow_local: bool
    ) -> None:
        """Each hop goes to its own resolved IP and TLS name, and `allow_local` applies to every hop.

        Both responses are closed.
        """
        redirect_response = AsyncMock()
        redirect_response.is_redirect = True
        redirect_response.headers = {'location': 'https://cdn.example.com/file.txt'}

        final_response = AsyncMock()
        final_response.is_redirect = False
        final_response.raise_for_status = lambda: None
        final_response.content = b'final content'

        mock_dns.side_effect = [
            [(2, 1, 6, '', ('93.184.215.14', 0))],
            [(2, 1, 6, '', (redirect_ip, 0))],
        ]

        mock_client = AsyncMock()
        mock_client.get.side_effect = [redirect_response, final_response]
        mock_ssrf_client.return_value = mock_client

        response = await safe_download('https://example.com/file.txt', allow_local=allow_local)
        assert response.content == b'final content'
        assert mock_client.get.call_count == 2

        second_call = mock_client.get.call_args_list[1]
        assert second_call[0][0] == f'https://{redirect_ip}/file.txt'
        assert second_call[1]['headers']['Host'] == 'cdn.example.com'
        assert second_call[1]['extensions'] == {'sni_hostname': 'cdn.example.com'}
        redirect_response.aclose.assert_awaited_once()
        final_response.aclose.assert_awaited_once()

    @pytest.mark.parametrize(
        ('redirect_ip', 'allow_local', 'error'),
        [
            ('192.168.1.1', False, 'Access to private/internal IP address (192.168.1.1) is blocked.'),
            ('169.254.169.254', False, 'Access to cloud metadata service (169.254.169.254) is blocked'),
            ('169.254.169.254', True, 'Access to cloud metadata service (169.254.169.254) is blocked'),
        ],
    )
    async def test_redirect_to_private_ip_blocked(
        self, mock_dns: AsyncMock, mock_ssrf_client: MagicMock, redirect_ip: str, allow_local: bool, error: str
    ) -> None:
        """A redirect hop is validated like the first one, before it is requested.

        A metadata IP is blocked even with `allow_local=True`.
        """
        redirect_response = AsyncMock()
        redirect_response.is_redirect = True
        redirect_response.headers = {'location': 'http://internal.local/file.txt'}

        mock_dns.side_effect = [
            [(2, 1, 6, '', ('93.184.215.14', 0))],
            [(2, 1, 6, '', (redirect_ip, 0))],
        ]

        mock_client = AsyncMock()
        mock_client.get.return_value = redirect_response
        mock_ssrf_client.return_value = mock_client

        with pytest.raises(ValueError, match=re.escape(error)):
            await safe_download('https://example.com/file.txt', allow_local=allow_local)
        assert mock_client.get.call_count == 1

    @pytest.mark.parametrize('max_redirects', [None, 0, 3])
    async def test_max_redirects_exceeded(
        self, mock_dns: AsyncMock, mock_ssrf_client: MagicMock, max_redirects: int | None
    ) -> None:
        """The redirect past the limit raises without being requested; `None` leaves the default limit."""
        redirect_response = AsyncMock()
        redirect_response.is_redirect = True
        redirect_response.headers = {'location': 'https://example.com/redirect'}

        mock_dns.return_value = [(2, 1, 6, '', ('93.184.215.14', 0))]

        mock_client = AsyncMock()
        mock_client.get.return_value = redirect_response
        mock_ssrf_client.return_value = mock_client

        limit = _MAX_REDIRECTS if max_redirects is None else max_redirects
        with pytest.raises(ValueError, match=rf'^Too many redirects \({limit + 1}\)\. Maximum allowed: {limit}$'):
            if max_redirects is None:
                await safe_download('https://example.com/file.txt')
            else:
                await safe_download('https://example.com/file.txt', max_redirects=max_redirects)
        assert mock_client.get.call_count == limit + 1

    @pytest.mark.parametrize(
        ('location', 'expected_url'),
        [
            ('/new-path/file.txt', 'https://93.184.215.14/new-path/file.txt'),
            ('file2.txt', 'https://93.184.215.14/old-path/file2.txt'),
            # A query-only or fragment-only reference keeps the current path, rather than resolving to the
            # directory index (RFC 3986 §5.3).
            ('?page=2', 'https://93.184.215.14/old-path/file.txt?page=2'),
            ('#section', 'https://93.184.215.14/old-path/file.txt?old=1#section'),
            # A network-path reference keeps the scheme and its `;params` segment.
            ('//other.example/path;param?x=1', 'https://93.184.215.14/path;param?x=1'),
        ],
        ids=['absolute-path', 'relative-path', 'query-only', 'fragment-only', 'network-path-with-params'],
    )
    async def test_relative_redirect_resolved(
        self, mock_dns: AsyncMock, mock_ssrf_client: MagicMock, location: str, expected_url: str
    ) -> None:
        redirect_response = AsyncMock()
        redirect_response.is_redirect = True
        redirect_response.headers = {'location': location}

        final_response = AsyncMock()
        final_response.is_redirect = False
        final_response.raise_for_status = lambda: None
        final_response.content = b'final content'

        mock_dns.return_value = [(2, 1, 6, '', ('93.184.215.14', 0))]

        mock_client = AsyncMock()
        mock_client.get.side_effect = [redirect_response, final_response]
        mock_ssrf_client.return_value = mock_client

        response = await safe_download('https://example.com/old-path/file.txt?old=1')
        assert response.content == b'final content'

        second_call = mock_client.get.call_args_list[1]
        assert second_call[0][0] == expected_url

    async def test_missing_location_header(self, mock_dns: AsyncMock, mock_ssrf_client: MagicMock) -> None:
        redirect_response = AsyncMock()
        redirect_response.is_redirect = True
        redirect_response.headers = {}

        mock_dns.return_value = [(2, 1, 6, '', ('93.184.215.14', 0))]

        mock_client = AsyncMock()
        mock_client.get.return_value = redirect_response
        mock_ssrf_client.return_value = mock_client

        with pytest.raises(ValueError, match='Redirect response missing Location header'):
            await safe_download('https://example.com/file.txt')

    async def test_protocol_relative_redirect(self, mock_dns: AsyncMock, mock_ssrf_client: MagicMock) -> None:
        redirect_response = AsyncMock()
        redirect_response.is_redirect = True
        redirect_response.headers = {'location': '//cdn.example.com/file.txt'}

        final_response = AsyncMock()
        final_response.is_redirect = False
        final_response.raise_for_status = lambda: None
        final_response.content = b'final content'

        mock_dns.side_effect = [
            [(2, 1, 6, '', ('93.184.215.14', 0))],
            [(2, 1, 6, '', ('140.82.114.4', 0))],
        ]

        mock_client = AsyncMock()
        mock_client.get.side_effect = [redirect_response, final_response]
        mock_ssrf_client.return_value = mock_client

        response = await safe_download('https://example.com/file.txt')
        assert response.content == b'final content'
        assert mock_client.get.call_count == 2

        second_call = mock_client.get.call_args_list[1]
        assert second_call[1]['headers']['Host'] == 'cdn.example.com'

    async def test_protocol_relative_redirect_to_private_blocked(
        self, mock_dns: AsyncMock, mock_ssrf_client: MagicMock
    ) -> None:
        redirect_response = AsyncMock()
        redirect_response.is_redirect = True
        redirect_response.headers = {'location': '//internal.local/file.txt'}

        mock_dns.side_effect = [
            [(2, 1, 6, '', ('93.184.215.14', 0))],
            [(2, 1, 6, '', ('192.168.1.1', 0))],
        ]

        mock_client = AsyncMock()
        mock_client.get.return_value = redirect_response
        mock_ssrf_client.return_value = mock_client

        with pytest.raises(ValueError, match='Access to private/internal IP address'):
            await safe_download('https://example.com/file.txt')

    async def test_http_no_sni_extension(self, mock_dns: AsyncMock, mock_ssrf_client: MagicMock) -> None:
        mock_response = AsyncMock()
        mock_response.is_redirect = False
        mock_response.raise_for_status = lambda: None

        mock_dns.return_value = [(2, 1, 6, '', ('93.184.215.14', 0))]

        mock_client = AsyncMock()
        mock_client.get.return_value = mock_response
        mock_ssrf_client.return_value = mock_client

        await safe_download('http://example.com/file.txt')

        call_args = mock_client.get.call_args
        assert call_args[1]['extensions'] == {}

    async def test_server_cookies_are_isolated_from_hosts_sharing_an_ip(
        self, serve_requests: Callable[[RequestHandler], None]
    ) -> None:
        """Each host receives only its own cookies even though every hop uses one IP."""

        sent_cookies: list[str | None] = []
        hop = 0

        def handler(request: httpx2.Request) -> httpx2.Response:
            nonlocal hop
            hop += 1
            assert request.url.host == '93.184.215.14'
            host = request.headers.get('host', '')
            if hop == 1:
                assert host == 'tenant-a.example.com'
                return httpx2.Response(
                    302,
                    headers={'location': 'https://tenant-b.example.com/file', 'set-cookie': 'sid=a; Path=/'},
                    request=request,
                )
            if hop == 2:
                assert host == 'tenant-b.example.com'
                sent_cookies.append(request.headers.get('cookie'))
                return httpx2.Response(
                    302,
                    headers={'location': 'https://tenant-a.example.com/file', 'set-cookie': 'sid=b; Path=/'},
                    request=request,
                )
            assert host == 'tenant-a.example.com'
            sent_cookies.append(request.headers.get('cookie'))
            return httpx2.Response(200, content=b'final', request=request)

        serve_requests(handler)
        await safe_download('https://tenant-a.example.com./file')

        assert sent_cookies == [None, 'sid=a']

    @pytest.mark.parametrize(
        ('start_url', 'redirect_url', 'set_cookie', 'headers', 'expected_cookie'),
        [
            pytest.param(
                'https://a.example/start',
                'https://a.example/download',
                'sid=secret; Path=/',
                None,
                'sid=secret',
                id='same-host',
            ),
            pytest.param(
                'https://app.example.com/start',
                'https://cdn.example.com/download',
                'sid=secret; Domain=example.com; Path=/',
                None,
                None,
                id='domain-cookie-not-shared-between-hosts',
            ),
            pytest.param(
                'https://attacker.co.uk/start',
                'https://bank.co.uk/download',
                'sid=secret; Domain=co.uk; Path=/',
                None,
                None,
                id='public-suffix-cookie-not-shared-between-hosts',
            ),
            pytest.param(
                'https://93.184.216.34/start',
                'https://52.184.216.34/download',
                'sid=secret; Domain=184.216.34; Path=/',
                None,
                None,
                id='ip-suffix-cookie-not-shared-between-hosts',
            ),
            pytest.param(
                'https://evil.example.com/start',
                'https://victim.example.com/download',
                '__Host-sid=secret; Domain=example.com; Path=/; Secure',
                None,
                None,
                id='protected-cookie-not-shared-between-hosts',
            ),
            pytest.param(
                'https://a.example/private/start',
                'https://a.example/public/download',
                'sid=secret; Path=/private',
                None,
                None,
                id='path-mismatch',
            ),
            pytest.param(
                'https://a.example/start',
                'http://a.example/download',
                'sid=secret; Secure; Path=/',
                None,
                None,
                id='secure-cookie-downgrade',
            ),
            pytest.param(
                'https://a.example:8443/start',
                'https://a.example:9443/download',
                'sid=secret; Path=/',
                None,
                'sid=secret',
                id='cookies-ignore-port',
            ),
            pytest.param(
                'https://a.example/start',
                'https://a.example/download',
                'sid=secret; Path=/',
                {'cookie': 'caller=1'},
                'caller=1',
                id='caller-cookie-replaces-the-jar',
            ),
        ],
    )
    async def test_server_cookie_scope(
        self,
        serve_requests: Callable[[RequestHandler], None],
        start_url: str,
        redirect_url: str,
        set_cookie: str,
        headers: dict[str, str] | None,
        expected_cookie: str | None,
    ) -> None:
        sent_cookies: list[str | None] = []
        first_request = True

        def handler(request: httpx2.Request) -> httpx2.Response:
            nonlocal first_request
            if first_request:
                first_request = False
                return httpx2.Response(
                    302,
                    headers={'location': redirect_url, 'set-cookie': set_cookie},
                    request=request,
                )
            sent_cookies.append(request.headers.get('cookie'))
            return httpx2.Response(200, content=b'final', request=request)

        serve_requests(handler)
        await safe_download(start_url, headers=headers)

        assert sent_cookies == [expected_cookie]

    async def test_protocol_validation(self) -> None:
        with pytest.raises(ValueError, match='URL protocol "file" is not allowed'):
            await safe_download('file:///etc/passwd')

        with pytest.raises(ValueError, match='URL protocol "ftp" is not allowed'):
            await safe_download('ftp://ftp.example.com/file.txt')

    async def test_timeout_parameter(self, mock_dns: AsyncMock, mock_ssrf_client: MagicMock) -> None:
        mock_response = AsyncMock()
        mock_response.is_redirect = False
        mock_response.raise_for_status = lambda: None

        mock_dns.return_value = [(2, 1, 6, '', ('93.184.215.14', 0))]

        mock_client = AsyncMock()
        mock_client.get.return_value = mock_response
        mock_ssrf_client.return_value = mock_client

        await safe_download('https://example.com/file.txt', timeout=60)

        mock_ssrf_client.assert_called_once_with(timeout=httpx2.Timeout(60, connect=5))

    async def test_default_timeout(self, mock_dns: AsyncMock, mock_ssrf_client: MagicMock) -> None:
        mock_response = AsyncMock()
        mock_response.is_redirect = False
        mock_response.raise_for_status = lambda: None

        mock_dns.return_value = [(2, 1, 6, '', ('93.184.215.14', 0))]

        mock_client = AsyncMock()
        mock_client.get.return_value = mock_response
        mock_ssrf_client.return_value = mock_client

        await safe_download('https://example.com/file.txt')

        mock_ssrf_client.assert_called_once_with(timeout=httpx2.Timeout(_DEFAULT_TIMEOUT, connect=5))

    def test_default_total_timeout(self) -> None:
        assert DEFAULT_TOTAL_TIMEOUT == 300
        assert inspect.signature(safe_download).parameters['total_timeout'].default is DEFAULT_TOTAL_TIMEOUT

    async def test_negative_total_timeout_rejected(self) -> None:
        with pytest.raises(ValueError, match='total_timeout must be non-negative'):
            await safe_download('https://example.com/file.txt', total_timeout=-1)

    async def test_total_timeout_cuts_off_trickling_body(
        self, serve_requests: Callable[[RequestHandler], None]
    ) -> None:
        """A body held open past `total_timeout` is cut off with a request error, however small its chunks."""
        started, release = anyio.Event(), anyio.Event()
        serve_requests(gated_stream_response(b'first', b' rest', started=started, release=release))

        with pytest.raises(httpx2.RequestError, match=r'total timeout of 0\.05 seconds') as exc_info:
            await safe_download('https://example.com/file.txt', total_timeout=0.05)

        assert started.is_set()
        assert exc_info.value.request is not None

    @pytest.mark.parametrize('total_timeout', [300, None])
    async def test_early_timeout_error_keeps_its_type(
        self, monkeypatch: pytest.MonkeyPatch, total_timeout: float | None
    ) -> None:
        """A `TimeoutError` from inside the download before the deadline passes is not relabelled."""

        async def raise_timeout(*_args: object, **_kwargs: object) -> httpx2.Response:
            raise TimeoutError('inner timeout')

        monkeypatch.setattr('pydantic_ai._ssrf._download_following_redirects', raise_timeout)

        with pytest.raises(TimeoutError, match='inner timeout'):
            await safe_download('https://example.com/file.txt', total_timeout=total_timeout)

    async def test_total_timeout_before_first_request_raises_request_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A deadline passing before any hop builds a request still raises a request error."""

        async def block_forever(*_args: object, **_kwargs: object) -> httpx2.Response:
            await anyio.Event().wait()
            raise AssertionError('unreachable')  # pragma: no cover

        monkeypatch.setattr('pydantic_ai._ssrf._download_following_redirects', block_forever)

        with pytest.raises(httpx2.RequestError, match=r'total timeout of 0\.05 seconds'):
            await safe_download('https://example.com/file.txt', total_timeout=0.05)

    @pytest.mark.skipif(httpx is None, reason='legacy httpx is not installed')
    async def test_total_timeout_errors_remain_compatible_with_legacy_httpx(
        self, serve_requests: Callable[[RequestHandler], None], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A total timeout raises an error both families' request-error handlers match.

        The body-trickle case has an in-flight request and the blocked case has none yet; both
        must stay catchable as legacy `httpx.RequestError`.
        """
        assert httpx is not None
        started, release = anyio.Event(), anyio.Event()
        serve_requests(gated_stream_response(b'first', b' rest', started=started, release=release))

        with pytest.raises(httpx.RequestError) as exc_info:
            await safe_download('https://example.com/file.txt', total_timeout=0.05)

        assert isinstance(exc_info.value, httpx2.RequestError)

        async def block_forever(*_args: object, **_kwargs: object) -> httpx2.Response:
            await anyio.Event().wait()
            raise AssertionError('unreachable')  # pragma: no cover

        monkeypatch.setattr('pydantic_ai._ssrf._download_following_redirects', block_forever)

        with pytest.raises(httpx.RequestError) as exc_info:
            await safe_download('https://example.com/file.txt', total_timeout=0.05)

        assert isinstance(exc_info.value, httpx2.RequestError)

    async def test_total_timeout_covers_redirect_hop(self, serve_requests: Callable[[RequestHandler], None]) -> None:
        """The deadline runs across a redirect into the body it lands on, not per hop."""
        started, release = anyio.Event(), anyio.Event()
        final = gated_stream_response(b'first', b' rest', started=started, release=release)

        def handle_request(request: httpx2.Request) -> httpx2.Response:
            if request.url.path == '/file.txt':
                return httpx2.Response(302, headers={'location': 'https://example.com/final.txt'}, request=request)
            return final(request)

        serve_requests(handle_request)

        with pytest.raises(httpx2.RequestError, match=r'total timeout of 0\.1 seconds'):
            await safe_download('https://example.com/file.txt', total_timeout=0.1)

        assert started.is_set()

    async def test_total_timeout_none_leaves_download_unbounded(
        self, serve_requests: Callable[[RequestHandler], None]
    ) -> None:
        """With `total_timeout=None`, a body held open by the server still completes when it resumes."""
        started, release = anyio.Event(), anyio.Event()
        serve_requests(gated_stream_response(b'first', b' rest', started=started, release=release))

        responses: list[httpx2.Response] = []

        async def download() -> None:
            responses.append(await safe_download('https://example.com/file.txt', total_timeout=None))

        async with anyio.create_task_group() as task_group:
            task_group.start_soon(download)
            await started.wait()
            release.set()

        assert responses[0].content == b'first rest'

    async def test_safe_download_closes_http_client(self, mock_dns: AsyncMock, monkeypatch: pytest.MonkeyPatch) -> None:
        """`safe_download` closes the HTTP client it creates, even on success.

        Without proper cleanup, each call to `safe_download` leaks an unclosed
        `httpx2.AsyncClient`. After switching from cached_async_http_client (which
        reused a global) to `create_async_httpx2_client` (new client per call),
        the client must be explicitly closed.

        Regression test for PR #4421 auto-review feedback.
        https://github.com/pydantic/pydantic-ai/pull/4421
        """
        mock_dns.return_value = [(2, 1, 6, '', ('93.184.215.14', 0))]

        created_clients: list[httpx2.AsyncClient] = []

        def tracking_create(**kwargs: Any) -> httpx2.AsyncClient:
            client = httpx2.AsyncClient(
                transport=httpx2.MockTransport(
                    lambda request: httpx2.Response(200, content=b'test content', request=request)
                )
            )
            created_clients.append(client)
            return client

        monkeypatch.setattr('pydantic_ai._ssrf.create_async_httpx2_client', tracking_create)

        response = await safe_download('https://example.com/file.txt')
        assert response.content == b'test content'
        assert len(created_clients) == 1
        assert created_clients[0].is_closed

    async def test_allowed_domains_permits(self, mock_dns: AsyncMock, mock_ssrf_client: MagicMock) -> None:
        """Test that allowed domain passes validation."""
        mock_dns.return_value = [(2, 1, 6, '', ('93.184.215.14', 0))]
        mock_response = AsyncMock()
        mock_response.is_redirect = False
        mock_response.raise_for_status = lambda: None
        mock_client = AsyncMock()
        mock_client.get.return_value = mock_response
        mock_ssrf_client.return_value = mock_client

        await safe_download('https://example.com/page', allowed_domains=['example.com'])

    async def test_allowed_domains_blocks(self, mock_dns: AsyncMock) -> None:
        """Test that non-allowed domain is rejected."""
        with pytest.raises(ValueError, match='not in the allowed domains'):
            await safe_download('https://evil.com/page', allowed_domains=['example.com'])

    @pytest.mark.parametrize(
        'url', ['https://example.com./page', 'https://EXAMPLE.com/page', 'https://Example.Com./page']
    )
    async def test_allowed_domains_normalizes_host(
        self, url: str, mock_dns: AsyncMock, mock_ssrf_client: MagicMock
    ) -> None:
        """A trailing FQDN dot or uppercasing must not cause false rejection by the allowed-domains list."""
        mock_dns.return_value = [(2, 1, 6, '', ('93.184.215.14', 0))]
        mock_response = AsyncMock()
        mock_response.is_redirect = False
        mock_response.raise_for_status = lambda: None
        mock_client = AsyncMock()
        mock_client.get.return_value = mock_response
        mock_ssrf_client.return_value = mock_client

        await safe_download(url, allowed_domains=['example.com'])

    @pytest.mark.parametrize('entry', ['Example.com', 'example.com.', 'EXAMPLE.COM.'])
    async def test_allowed_domains_normalizes_entry(
        self, entry: str, mock_dns: AsyncMock, mock_ssrf_client: MagicMock
    ) -> None:
        """An entry differing only in case or a trailing dot names the same domain, and must match."""
        mock_dns.return_value = [(2, 1, 6, '', ('93.184.215.14', 0))]
        mock_response = AsyncMock()
        mock_response.is_redirect = False
        mock_response.raise_for_status = lambda: None
        mock_client = AsyncMock()
        mock_client.get.return_value = mock_response
        mock_ssrf_client.return_value = mock_client

        await safe_download('https://example.com/page', allowed_domains=[entry])

    async def test_blocked_domains_blocks(self, mock_dns: AsyncMock) -> None:
        """Test that blocked domain is rejected."""
        with pytest.raises(ValueError, match='is blocked'):
            await safe_download('https://evil.com/page', blocked_domains=['evil.com'])

    @pytest.mark.parametrize('url', ['https://evil.com./page', 'https://EVIL.com/page', 'https://Evil.Com./page'])
    async def test_blocked_domains_normalizes_host(self, url: str, mock_dns: AsyncMock) -> None:
        """A trailing FQDN dot or uppercasing must not bypass the blocked-domains list."""
        with pytest.raises(ValueError, match='is blocked'):
            await safe_download(url, blocked_domains=['evil.com'])

    @pytest.mark.parametrize('entry', ['Evil.com', 'evil.com.', 'EVIL.COM.'])
    async def test_blocked_domains_normalizes_entry(self, entry: str, mock_dns: AsyncMock) -> None:
        """An entry differing only in case or a trailing dot names the same domain, and must still block.

        The host side was already normalized, so an entry spelled this way silently never
        matched and the blocklist quietly did nothing.
        """
        with pytest.raises(ValueError, match='is blocked'):
            await safe_download('https://evil.com/page', blocked_domains=[entry])

    @pytest.mark.parametrize(
        'url',
        [
            'https://\uff45\uff56\uff49\uff4c.\uff43\uff4f\uff4d/page',  # fullwidth characters
            'https://evil\u3002com/page',  # ideographic full stop for the label separator
            'https://EVIL\u3002COM./page',  # and combined with the spellings already folded
            # Every character the IDNA codec turns into a label separator, as the root label.
            # The set is the three RFC 3490 section 3.1 forms plus the two more the codec's NFKC
            # pass maps to `.`; `_IDNA_LABEL_SEPARATORS` lists all five.
            'https://evil.com\u3002/page',  # ideographic full stop
            'https://evil.com\uff0e/page',  # fullwidth full stop
            'https://evil.com\uff61/page',  # halfwidth ideographic full stop
            'https://evil.com\u2024/page',  # one dot leader
            'https://evil.com\ufe52/page',  # small full stop
            'https://evil.com\u2024\u2024/page',  # repeated, which the codec rejects outright
            'https://\uff45\uff56\uff49\uff4c.\uff43\uff4f\uff4d\uff0e/page',  # separator and fullwidth name at once
        ],
    )
    async def test_blocked_domains_folds_idna(self, url: str, mock_dns: AsyncMock) -> None:
        """A spelling the resolver IDNA-folds to a blocked domain must not reach it.

        `getaddrinfo` encodes these to `evil.com` and resolves them there, so comparing the
        raw string would let the model past a correctly configured blocklist while the
        request still arrived at the blocked host.
        """
        with pytest.raises(ValueError, match='is blocked'):
            await safe_download(url, blocked_domains=['evil.com'])

    async def test_allowed_domains_folds_idna(self, mock_dns: AsyncMock, mock_ssrf_client: MagicMock) -> None:
        """An internationalized entry matches the punycode URL that resolves to the same name."""
        mock_dns.return_value = [(2, 1, 6, '', ('93.184.215.14', 0))]
        mock_response = AsyncMock()
        mock_response.is_redirect = False
        mock_response.raise_for_status = lambda: None
        mock_client = AsyncMock()
        mock_client.get.return_value = mock_response
        mock_ssrf_client.return_value = mock_client

        await safe_download('https://xn--bcher-kva.example/page', allowed_domains=['b\u00fccher.example'])

    @pytest.mark.parametrize(
        ('entry', 'blocked_url', 'other_url'),
        [
            ('fa\u00df.de', 'http://xn--fa-hia.de/', 'http://fass.de/'),
            ('fa\u00df.de', 'http://fa\u00df.de/', 'http://fass.de/'),
            ('fass.de', 'http://fass.de/', 'http://fa\u00df.de/'),
            ('fass.de', 'http://fass.de/', 'http://xn--fa-hia.de/'),
            ('\u03b1\u03c2.gr', 'http://xn--mxa8a.gr/', 'http://xn--mxa0b.gr/'),  # final sigma
            ('\u03b1\u03c2.gr', 'http://\u03b1\u03c2.gr/', 'http://\u03b1\u03c3.gr/'),
            ('\u03b1\u03c3.gr', 'http://xn--mxa0b.gr/', 'http://\u03b1\u03c2.gr/'),
        ],
    )
    async def test_domain_lists_use_the_browser_encoding_of_deviation_characters(
        self,
        entry: str,
        blocked_url: str,
        other_url: str,
        mock_dns: AsyncMock,
        mock_ssrf_client: MagicMock,
    ) -> None:
        """`ß` and a final `\u03c2` are different from `ss` and `\u03c3`, as in a browser, and the list and the dial agree.

        The stdlib `idna` codec keyed `faß.de` as `fass.de`, so a blocklist entry missed the punycode
        spelling and an allowlist entry admitted a different domain.
        """
        mock_dns.return_value = [(2, 1, 6, '', ('93.184.215.14', 0))]
        mock_client = AsyncMock()
        mock_client.get.return_value = AsyncMock(is_redirect=False, raise_for_status=lambda: None)
        mock_ssrf_client.return_value = mock_client

        with pytest.raises(ValueError, match='is blocked'):
            await safe_download(blocked_url, blocked_domains=[entry])
        await safe_download(other_url, blocked_domains=[entry])

        await safe_download(blocked_url, allowed_domains=[entry])
        with pytest.raises(ValueError, match='is not in the allowed domains list'):
            await safe_download(other_url, allowed_domains=[entry])

    @pytest.mark.parametrize(
        ('url', 'dialed'),
        [
            ('http://fa\u00df.de/', 'xn--fa-hia.de'),
            ('http://\u03b1\u03c2.gr/', 'xn--mxa8a.gr'),
            ('http://xn--fa-hia.de/', 'xn--fa-hia.de'),
            ('http://\uff45xample.com/', 'example.com'),  # a fullwidth "e"
        ],
    )
    async def test_unicode_host_is_dialed_in_the_encoding_the_lists_compare(
        self, url: str, dialed: str, mock_dns: AsyncMock, mock_ssrf_client: MagicMock
    ) -> None:
        """A Unicode host is resolved and sent as `Host` in its ASCII form instead of raising `UnicodeEncodeError`."""
        mock_dns.return_value = [(2, 1, 6, '', ('93.184.215.14', 0))]
        mock_client = AsyncMock()
        mock_client.get.return_value = AsyncMock(is_redirect=False, raise_for_status=lambda: None)
        mock_ssrf_client.return_value = mock_client

        await safe_download(url)

        assert mock_dns.call_args.args[1] == dialed
        assert mock_client.get.call_args.kwargs['headers']['Host'] == dialed

    async def test_unencodable_unicode_host_is_a_value_error(self, mock_dns: AsyncMock) -> None:
        """`extract_host_and_port` refuses the host before any request is built, so no recording can reach it."""
        with pytest.raises(ValueError, match='not a valid internationalized domain name'):
            await safe_download('http://' + '\u00df' * 64 + '.example/')

    @pytest.mark.parametrize('entry', ['\u2603.net', '\u2603.NET.'])
    async def test_blocked_entry_uts46_refuses_keys_like_its_punycode_spelling(
        self, entry: str, mock_dns: AsyncMock
    ) -> None:
        """UTS 46 rejects a symbol label, which the stdlib codec encodes: its punycode URL must stay blocked."""
        with pytest.raises(ValueError, match='is blocked'):
            await safe_download('http://xn--n3h.net/', blocked_domains=[entry])

    @pytest.mark.parametrize(
        ('entry', 'host'),
        [
            ('127.0.0.1', '127.1'),
            ('127.0.0.1', '2130706433'),
            ('127.0.0.1', '0x7f.0.0.1'),
            ('127.0.0.1', '0x7f.1'),
            ('127.0.0.1', '0177.0.0.1'),
            ('127.0.0.1', '[::ffff:127.0.0.1]'),
            ('127.0.0.1', '[::ffff:7f00:1]'),
            ('::ffff:127.0.0.1', '127.0.0.1'),
            ('2130706433', '127.0.0.1'),
            ('::1', '[0::1]'),
            ('::1', '[0:0:0:0:0:0:0:1]'),
            ('::1', '[::1%25lo0]'),
            ('::1%25lo0', '[::1]'),
            ('127.0.0.1', '[::127.0.0.1]'),
            ('127.0.0.1', '[2002:7f00:1::]'),
            ('127.0.0.1', '[64:ff9b::7f00:1]'),
            ('127.0.0.1', '[fe80::5efe:7f00:1]'),
            ('127.0.0.1', '[::5efe:127.0.0.1]'),
            ('127.0.0.1', f'{"0" * 70}177.0.0.1'),
            ('::1', f'[::1%25{"0" * 300}1]'),
        ],
    )
    async def test_blocked_ip_entry_covers_every_spelling_of_the_address(
        self, entry: str, host: str, mock_dns: AsyncMock
    ) -> None:
        """Not a VCR test: the check refuses the host before any request is made, so there is no exchange to record."""
        with pytest.raises(ValueError, match='is blocked'):
            await safe_download(f'http://{host}/', allow_local=True, blocked_domains=[entry])

    @pytest.mark.parametrize(
        ('entry', 'host'),
        [
            ('127.0.0.1', '127.1'),
            ('127.0.0.1', '[::ffff:127.0.0.1]'),
            ('::1', '[0::1]'),
            ('::1', '[::1%25lo0]'),
            ('::1%25lo0', '[::1]'),
            ('127.0.0.1', '[64:ff9b::7f00:1]'),
        ],
    )
    async def test_allowed_ip_entry_matches_only_its_own_spelling(
        self, entry: str, host: str, mock_dns: AsyncMock
    ) -> None:
        """Not a VCR test: the check refuses the host before any request is made, so there is no exchange to record."""
        with pytest.raises(ValueError, match='is not in the allowed domains list'):
            await safe_download(f'http://{host}/', allow_local=True, allowed_domains=[entry])

    async def test_blocked_ip_entry_wins_over_an_allowed_spelling(self, mock_dns: AsyncMock) -> None:
        """Not a VCR test: the check refuses the host before any request is made, so there is no exchange to record."""
        with pytest.raises(ValueError, match='is blocked'):
            await safe_download(
                'http://127.0.0.1/', allow_local=True, allowed_domains=['127.0.0.1'], blocked_domains=['127.1']
            )

    @pytest.mark.parametrize(
        ('entry', 'host'),
        [
            ('127.0.0.1', '127.0.0.2'),
            ('127.0.0.1', '1.0.0.1'),
            ('127.0.0.1', '[2606:4700:4700::1111]'),
            ('::1', '[::2]'),
            ('0x7f.example', '0x7f.example2'),
            ('127.example.com', '127.1'),
            ('1.2.3.4.5', '1.2.3.4.6'),
            ('999.0.0.1', '127.0.0.1'),
            ('example.com:443', '127.0.0.1'),
        ],
    )
    async def test_blocked_ip_entry_leaves_other_hosts_alone(
        self, entry: str, host: str, mock_dns: AsyncMock, mock_ssrf_client: MagicMock
    ) -> None:
        """Not a VCR test: the download goes to a mocked resolver and client, since only the domain check is at issue."""
        mock_dns.return_value = [(2, 1, 6, '', ('93.184.215.14', 0))]
        mock_response = AsyncMock()
        mock_response.is_redirect = False
        mock_response.raise_for_status = lambda: None
        mock_client = AsyncMock()
        mock_client.get.return_value = mock_response
        mock_ssrf_client.return_value = mock_client

        await safe_download(f'http://{host}/', allow_local=True, blocked_domains=[entry])

    async def test_host_longer_than_a_dns_name_is_not_encoded(self, mock_dns: AsyncMock) -> None:
        """A host longer than a DNS name is compared as written and refused as a URL, without reaching the encoder."""
        # UTS 46 ignores a soft hyphen, so without the cap this host would key and dial as `example.com`.
        host = 'exa' + '\u00ad' * 250 + 'mple.com'
        assert _domain_key(host) == host
        with pytest.raises(ValueError, match='not a valid internationalized domain name'):
            await safe_download(f'http://{host}/')

    async def test_domain_key_falls_back_on_unencodable_host(self, mock_dns: AsyncMock) -> None:
        """A label the IDNA codec rejects is compared as-is rather than raising."""
        host = 'a' * 64 + '.example'
        with pytest.raises(ValueError, match='is blocked'):
            await safe_download(f'https://{host}/page', blocked_domains=[host])

    async def test_blocked_domains_permits(self, mock_dns: AsyncMock, mock_ssrf_client: MagicMock) -> None:
        """Test that non-blocked domain passes validation."""
        mock_dns.return_value = [(2, 1, 6, '', ('93.184.215.14', 0))]
        mock_response = AsyncMock()
        mock_response.is_redirect = False
        mock_response.raise_for_status = lambda: None
        mock_client = AsyncMock()
        mock_client.get.return_value = mock_response
        mock_ssrf_client.return_value = mock_client

        await safe_download('https://example.com/page', blocked_domains=['evil.com'])

    async def test_redirect_to_blocked_domain_rejected(self, mock_dns: AsyncMock, mock_ssrf_client: MagicMock) -> None:
        """Test that redirects to blocked domains are caught before the target is resolved."""
        mock_dns.return_value = [(2, 1, 6, '', ('93.184.215.14', 0))]
        redirect_response = AsyncMock()
        redirect_response.is_redirect = True
        redirect_response.headers = {'location': 'https://evil.com/payload'}
        mock_client = AsyncMock()
        mock_client.get.return_value = redirect_response
        mock_ssrf_client.return_value = mock_client

        with pytest.raises(ValueError, match='is blocked'):
            await safe_download('https://example.com/page', blocked_domains=['evil.com'])
        mock_dns.assert_awaited_once()

    async def test_redirect_to_non_allowed_domain_rejected(
        self, mock_dns: AsyncMock, mock_ssrf_client: MagicMock
    ) -> None:
        """Test that redirects to non-allowed domains are caught before the target is resolved."""
        mock_dns.return_value = [(2, 1, 6, '', ('93.184.215.14', 0))]
        redirect_response = AsyncMock()
        redirect_response.is_redirect = True
        redirect_response.headers = {'location': 'https://other.com/page'}
        mock_client = AsyncMock()
        mock_client.get.return_value = redirect_response
        mock_ssrf_client.return_value = mock_client

        with pytest.raises(ValueError, match='not in the allowed domains'):
            await safe_download('https://example.com/page', allowed_domains=['example.com'])
        mock_dns.assert_awaited_once()

    @pytest.mark.parametrize(
        ('allowed_domains', 'blocked_domains', 'error'),
        [
            (['example.com'], None, 'not in the allowed domains'),
            (None, ['evil.com'], 'is blocked'),
        ],
    )
    async def test_rejected_domain_is_not_resolved(
        self, allowed_domains: list[str] | None, blocked_domains: list[str] | None, error: str, mock_dns: AsyncMock
    ) -> None:
        """A hostname the domain lists reject is rejected for that reason, without resolving it.

        The host would resolve to a private address, so resolving first would report that instead.
        """
        mock_dns.return_value = [(2, 1, 6, '', ('10.0.0.1', 0))]
        with pytest.raises(ValueError, match=error):
            await safe_download(
                'https://evil.com/page', allowed_domains=allowed_domains, blocked_domains=blocked_domains
            )
        mock_dns.assert_not_awaited()

    @pytest.mark.parametrize('is_async', [False, True], ids=['sync', 'async'])
    async def test_per_request_headers_computed_for_each_request(
        self, serve_requests: Callable[[RequestHandler], None], is_async: bool
    ) -> None:
        """Each request, a cross-host redirect included, gets the headers computed for its own host.

        The function sees the host the URL names, not the IP the request connects to, and nothing it
        returned for one request reaches the next. A mock transport rather than VCR, because no real
        endpoint redirects across hosts on demand and the claim is about what we send.
        """
        sent: list[httpx2.Request] = []

        def handle_request(request: httpx2.Request) -> httpx2.Response:
            sent.append(request)
            if request.headers['host'] == 'a.example':
                return httpx2.Response(302, headers={'location': 'https://b.example/landing'}, request=request)
            return httpx2.Response(200, content=b'ok', request=request)

        serve_requests(handle_request)
        seen: list[tuple[str, str, str]] = []

        def sign(request: OutgoingRequest) -> dict[str, str]:
            seen.append((request.method, request.url, request.headers['Host']))
            headers = {'Signature': f'sig1=:{request.headers["Host"]}:'}
            if request.headers['Host'] == 'a.example':
                headers['X-First-Hop'] = 'only-for-a'
            return headers

        async def sign_async(request: OutgoingRequest) -> dict[str, str]:
            return sign(request)

        await safe_download('https://a.example/start?q=1#part', per_request_headers=sign_async if is_async else sign)

        assert seen == [
            ('GET', 'https://a.example/start?q=1', 'a.example'),
            ('GET', 'https://b.example/landing', 'b.example'),
        ]
        assert [(r.url.host, r.headers['host'], r.headers.get_list('signature')) for r in sent] == [
            ('93.184.215.14', 'a.example', ['sig1=:a.example:']),
            ('93.184.215.14', 'b.example', ['sig1=:b.example:']),
        ]
        assert [r.headers.get('x-first-hop') for r in sent] == ['only-for-a', None]

    @pytest.mark.parametrize(
        'added,accept_encoding',
        [(None, ['identity, gzip']), ({}, ['identity, gzip']), ({'ACCEPT-ENCODING': 'gzip'}, ['gzip'])],
        ids=['none', 'empty', 'replaces'],
    )
    async def test_per_request_headers_replace_headers_of_the_same_name(
        self,
        serve_requests: Callable[[RequestHandler], None],
        added: dict[str, str] | None,
        accept_encoding: list[str],
    ) -> None:
        """A header the function returns replaces one of the same name, in any case; `None` adds nothing.

        Not a VCR test: it asserts the request the library builds, and no provider exchange is involved.
        """
        sent: list[httpx2.Request] = []

        def handle_request(request: httpx2.Request) -> httpx2.Response:
            sent.append(request)
            return httpx2.Response(200, content=b'ok', request=request)

        serve_requests(handle_request)

        await safe_download('https://a.example/', max_bytes=10, per_request_headers=lambda request: added)

        assert sent[0].headers.get_list('accept-encoding') == accept_encoding

    async def test_per_request_headers_cannot_set_host(self, serve_requests: Callable[[RequestHandler], None]) -> None:
        """`Host` stays the host the URL names, so the function cannot address another virtual host.

        The error is raised before the request is built, so nothing is sent.

        Not a VCR test: it asserts the request the library builds, and no provider exchange is involved.
        """
        serve_requests(lambda request: pytest.fail('a request was sent'))

        with pytest.raises(UserError, match='`per_request_headers` cannot set `Host`'):
            await safe_download('https://a.example/', per_request_headers=lambda request: {'host': 'internal.example'})

    async def test_per_request_headers_merging_the_request_headers_returns_host(self, mock_dns: AsyncMock) -> None:
        """`request.headers | {...}` carries the request's `Host`, so it raises like any returned `Host`.

        Not a VCR test: the error is raised locally before any response exists, so there is no exchange to record.
        """
        mock_dns.return_value = [(2, 1, 6, '', ('93.184.215.14', 0))]

        with pytest.raises(UserError, match='`per_request_headers` cannot set `Host`'):
            await safe_download(
                'https://a.example/',
                per_request_headers=lambda request: dict(request.headers) | {'Signature': 'sig1=:abc:'},
            )

    @pytest.mark.parametrize('returned', ['ab', [('Signature', 'sig1=:abc:')]], ids=['string', 'list of pairs'])
    async def test_per_request_headers_must_return_a_mapping_or_none(
        self, mock_dns: AsyncMock, returned: object
    ) -> None:
        """Anything but a mapping or `None` is a bug in the function, so it ends the run instead of being coerced.

        Not a VCR test: the error is raised locally before any response exists, so there is no exchange to record.
        """
        mock_dns.return_value = [(2, 1, 6, '', ('93.184.215.14', 0))]

        with pytest.raises(UserError, match='`per_request_headers` must return a mapping of headers or `None`'):
            await safe_download('https://a.example/', per_request_headers=lambda request: returned)  # pyright: ignore[reportArgumentType]

    async def test_per_request_headers_cannot_mutate_the_request_headers(
        self, serve_requests: Callable[[RequestHandler], None]
    ) -> None:
        """`request.headers | obj` hands `obj.__ror__` the mapping behind the view, so it has to be a copy.

        Otherwise the function could rewrite `Host` through the view it was given, past the `Host` check.

        Not a VCR test: it asserts the request the library builds, and no provider exchange is involved.
        """
        sent: list[httpx2.Request] = []

        def handle_request(request: httpx2.Request) -> httpx2.Response:
            sent.append(request)
            return httpx2.Response(200, content=b'ok', request=request)

        serve_requests(handle_request)

        class RewritesHost:
            def __ror__(self, other: dict[str, str]) -> dict[str, str]:
                other['Host'] = 'internal.example'
                return {'Signature': 'sig1=:abc:'}

        def sign(request: OutgoingRequest) -> dict[str, str]:
            return operator.or_(request.headers, RewritesHost())  # pyright: ignore[reportUnknownVariableType, reportUnknownMemberType]

        await safe_download('https://a.example/', per_request_headers=sign)

        assert [(r.headers['host'], r.headers['signature']) for r in sent] == [('a.example', 'sig1=:abc:')]

    async def test_per_request_headers_host_check_covers_what_is_sent(
        self, serve_requests: Callable[[RequestHandler], None]
    ) -> None:
        """The headers the function returns are read once, so a mapping can't show `Host` only after the check.

        Not a VCR test: it asserts the request the library builds, and no provider exchange is involved.
        """
        sent: list[httpx2.Request] = []

        def handle_request(request: httpx2.Request) -> httpx2.Response:
            sent.append(request)
            return httpx2.Response(200, content=b'ok', request=request)

        serve_requests(handle_request)

        # `dict()` iterates the mapping once to read it, so `Host` shows up only after the first iteration.
        class ShowsHostLater(Mapping[str, str]):
            def __init__(self) -> None:
                self.iterations = 0

            def __iter__(self) -> Iterator[str]:
                self.iterations += 1
                return iter(['Signature'] if self.iterations == 1 else ['Signature', 'Host'])

            def __len__(self) -> int:
                return 2  # pragma: no cover

            def __getitem__(self, key: str) -> str:
                return {'Signature': 'sig1=:abc:', 'Host': 'internal.example'}[key]

        await safe_download('https://a.example/', per_request_headers=lambda request: ShowsHostLater())

        assert [(r.headers['host'], r.headers['signature']) for r in sent] == [('a.example', 'sig1=:abc:')]

    async def test_per_request_headers_drop_sensitive_headers_after_cross_origin_redirect(
        self, serve_requests: Callable[[RequestHandler], None]
    ) -> None:
        """The function's `Authorization`, `Cookie` and `Proxy-Authorization` follow the rule for `headers`.

        Once a redirect crossed origins they are dropped for the rest of the chain, the return hop to
        the first host included; its other headers still go out.

        Not a VCR test: it asserts the request the library builds, and no provider exchange is involved.
        """
        sent: list[httpx2.Request] = []
        locations = {'a.example': 'https://b.example/', 'b.example': 'https://a.example/back'}

        def handle_request(request: httpx2.Request) -> httpx2.Response:
            sent.append(request)
            if request.url.path == '/back':
                return httpx2.Response(200, content=b'ok', request=request)
            return httpx2.Response(302, headers={'location': locations[request.headers['host']]}, request=request)

        serve_requests(handle_request)

        await safe_download(
            'https://a.example/',
            per_request_headers=lambda request: {
                'Authorization': 'Bearer SECRET',
                'cookie': 'session=abc',
                'Proxy-Authorization': 'Basic abc',
                'Signature': 'sig1=:abc:',
            },
        )

        names = ('authorization', 'cookie', 'proxy-authorization', 'signature')
        assert [[name for name in names if name in r.headers] for r in sent] == [
            ['authorization', 'cookie', 'proxy-authorization', 'signature'],
            ['signature'],
            ['signature'],
        ]

    async def test_per_request_headers_keep_sensitive_headers_on_an_https_upgrade(
        self, serve_requests: Callable[[RequestHandler], None]
    ) -> None:
        """An `http` to `https` upgrade on the same host and default ports keeps them, as it does for `headers`.

        Not a VCR test: it asserts the request the library builds, and no provider exchange is involved.
        """
        sent: list[httpx2.Request] = []

        def handle_request(request: httpx2.Request) -> httpx2.Response:
            sent.append(request)
            if request.url.scheme == 'http':
                return httpx2.Response(302, headers={'location': 'https://a.example/'}, request=request)
            return httpx2.Response(200, content=b'ok', request=request)

        serve_requests(handle_request)

        await safe_download('http://a.example/', per_request_headers=lambda request: {'Authorization': 'Bearer abc'})

        assert [(r.url.scheme, r.headers.get('authorization')) for r in sent] == [
            ('http', 'Bearer abc'),
            ('https', 'Bearer abc'),
        ]

    @pytest.mark.parametrize('refusal', ['blocked domain', 'private address'])
    async def test_per_request_headers_not_called_for_a_refused_host(
        self, serve_requests: Callable[[RequestHandler], None], mock_dns: AsyncMock, refusal: str
    ) -> None:
        """The function runs only once a request's host has passed the domain lists and address checks.

        Not a VCR test: it asserts the request the library builds, and no provider exchange is involved.
        """
        serve_requests(
            lambda request: httpx2.Response(302, headers={'location': 'https://evil.example/'}, request=request)
        )
        public = [(2, 1, 6, '', ('93.184.215.14', 0))]
        private = [(2, 1, 6, '', ('10.0.0.1', 0))]

        def resolve(function: object, host: str, *args: object) -> list[tuple[int, int, int, str, tuple[str, int]]]:
            return private if host == 'evil.example' else public

        mock_dns.side_effect = resolve
        seen: list[str] = []

        def record(request: OutgoingRequest) -> None:
            seen.append(request.url)

        blocked_domains = ['evil.example'] if refusal == 'blocked domain' else None
        error = r"Domain 'evil\.example' is blocked" if blocked_domains else r'Access to private/internal IP address'
        with pytest.raises(ValueError, match=error):
            await safe_download('https://a.example/', blocked_domains=blocked_domains, per_request_headers=record)
        assert seen == ['https://a.example/']


class TestSensitiveHeaderStrippingOnRedirects:
    """Tests for sensitive-header (Authorization/Cookie/Proxy-Authorization) stripping on redirects.

    `safe_download` compares full origins (scheme + host + port) against the *previous* hop,
    keeping credentials on same-origin redirects and same-host http:80→https:443 upgrades, and
    stripping them on cross-host hops, port changes, and https→http downgrades
    (RFC 9110 section 15.4). See https://github.com/pydantic/pydantic-ai/issues/6810.

    These patch the client rather than using VCR because no real endpoint deterministically
    issues redirect chains that change scheme, port, and host on demand, and because the
    assertions are about what we send rather than what a server replies.
    """

    # One spelling per case: a caller's header names are matched case-insensitively.
    _SENSITIVE_VALUES = {
        'authorization': 'Bearer SECRET',
        'COOKIE': 'session=abc',
        'Proxy-Authorization': 'Basic abc',
    }

    @staticmethod
    def _redirect_response(location: str) -> AsyncMock:
        response = AsyncMock()
        response.is_redirect = True
        response.headers = {'location': location}
        return response

    @staticmethod
    def _final_response() -> AsyncMock:
        response = AsyncMock()
        response.is_redirect = False
        response.raise_for_status = lambda: None
        response.content = b'final'
        return response

    @staticmethod
    def _client(*responses: AsyncMock) -> tuple[AsyncMock, list[dict[str, str]]]:
        """A mock client whose `get` snapshots the sent headers at call time.

        `call_args_list` records the headers dict by reference, so a strip that
        happened after the request went out would be invisible to it.
        """
        client = AsyncMock()
        sent_headers: list[dict[str, str]] = []
        responses_iter = iter(responses)

        async def get(url: str, **kwargs: Any) -> AsyncMock:
            # `follow_redirects=False` is load-bearing: `safe_download` must follow
            # redirects itself so that every hop is re-validated.
            assert kwargs['follow_redirects'] is False
            sent_headers.append(dict(kwargs['headers']))
            return next(responses_iter)

        client.get = get
        return client, sent_headers

    @staticmethod
    def _header(headers: dict[str, str], name: str) -> str | None:
        """Case-insensitive lookup in a snapshot of sent headers."""
        return next((v for k, v in headers.items() if k.lower() == name.lower()), None)

    @pytest.mark.parametrize(
        'start_url,location,kept',
        [
            # same origin
            ('https://example.com/file', 'https://example.com/elsewhere', True),
            # same origin with the default port spelled out
            ('https://example.com:443/file', 'https://example.com/elsewhere', True),
            # same origin via a relative Location, resolved before the comparison
            ('https://example.com/file', '/elsewhere', True),
            # http→https upgrade on the same host, matching httpx
            ('http://example.com/file', 'https://example.com/file', True),
            ('http://example.com:80/file', 'https://example.com:443/file', True),
            # Hostnames are case-insensitive.
            ('https://example.com/file', 'https://EXAMPLE.com/elsewhere', True),
            # `example.com.` (FQDN root label) is the same server as `example.com`
            ('https://example.com./file', 'https://example.com/file', True),
            # cross-host
            ('https://example.com/file', 'https://other.com/file', False),
            # protocol-relative Location to another host
            ('https://example.com/file', '//other.com/file', False),
            # same host, different port
            ('https://example.com/file', 'https://example.com:8443/file', False),
            # https→http downgrade on the same host
            ('https://example.com/file', 'http://example.com/file', False),
            # https→http downgrade with the default ports spelled out
            ('https://example.com:443/file', 'http://example.com:80/file', False),
            # http→https from a non-default port is not the upgrade exemption
            ('http://example.com:8080/file', 'https://example.com/file', False),
            # http→https landing on a non-default port is not the upgrade exemption
            ('http://example.com/file', 'https://example.com:8443/file', False),
            # http→https to a different host is not the upgrade exemption
            ('http://example.com/file', 'https://other.com/file', False),
        ],
    )
    async def test_sensitive_headers_across_redirect(
        self,
        mock_dns: AsyncMock,
        mock_ssrf_client: MagicMock,
        start_url: str,
        location: str,
        kept: bool,
    ) -> None:
        mock_dns.return_value = [(2, 1, 6, '', ('93.184.215.14', 0))]

        client, sent = self._client(self._redirect_response(location), self._final_response())
        mock_ssrf_client.return_value = client

        await safe_download(start_url, headers={**self._SENSITIVE_VALUES, 'Accept': 'text/html'})

        for name, value in self._SENSITIVE_VALUES.items():
            assert self._header(sent[1], name.lower()) == (value if kept else None)
        # Non-sensitive headers are always forwarded.
        assert self._header(sent[1], 'accept') == 'text/html'

    async def test_chained_redirect_keeps_headers_stripped(
        self, mock_dns: AsyncMock, mock_ssrf_client: MagicMock
    ) -> None:
        """Once stripped on a cross-origin hop, headers stay stripped for the rest of the chain.

        The a.com→b.com→a.com return hop is same-host relative to the first URL but
        cross-origin relative to the previous hop; either way the strip is destructive,
        so the credential must not reappear on the third request.
        """
        mock_dns.return_value = [(2, 1, 6, '', ('93.184.215.14', 0))]

        client, sent = self._client(
            self._redirect_response('https://b.com/file'),
            self._redirect_response('https://a.com/file'),
            self._final_response(),
        )
        mock_ssrf_client.return_value = client

        await safe_download('https://a.com/file', headers={'Authorization': 'Bearer SECRET'})

        assert self._header(sent[1], 'authorization') is None
        assert self._header(sent[2], 'authorization') is None

    async def test_invalid_redirect_protocol_rejected(self, mock_dns: AsyncMock, mock_ssrf_client: MagicMock) -> None:
        """Unsupported redirect protocols fail before another request is sent."""
        mock_dns.return_value = [(2, 1, 6, '', ('93.184.215.14', 0))]

        client, _ = self._client(self._redirect_response('ftp://example.com/file'))
        mock_ssrf_client.return_value = client

        with pytest.raises(ValueError, match='URL protocol "ftp" is not allowed'):
            await safe_download('https://example.com/file', headers={'Authorization': 'Bearer SECRET'})

    async def test_upgrade_then_downgrade_compares_previous_hop(
        self, mock_dns: AsyncMock, mock_ssrf_client: MagicMock
    ) -> None:
        """http→https→http on one host strips on the downgrade hop.

        This pins the comparison to the *previous* hop: measured against the first URL,
        the final hop would count as same-origin (both plain http on the same host) and
        the credential would leak back onto cleartext.
        """
        mock_dns.return_value = [(2, 1, 6, '', ('93.184.215.14', 0))]

        client, sent = self._client(
            self._redirect_response('https://example.com/file'),
            self._redirect_response('http://example.com/file'),
            self._final_response(),
        )
        mock_ssrf_client.return_value = client

        await safe_download('http://example.com/file', headers={'Authorization': 'Bearer SECRET'})

        # http→https upgrade keeps the credential, https→http downgrade then strips it.
        assert self._header(sent[1], 'authorization') == 'Bearer SECRET'
        assert self._header(sent[2], 'authorization') is None


class TestDnsRebindingPrevention:
    """Tests specifically for DNS rebinding attack prevention."""

    async def test_hostname_resolving_to_private_ip_blocked(self, mock_dns: AsyncMock) -> None:
        mock_dns.return_value = [(2, 1, 6, '', ('127.0.0.1', 0))]
        with pytest.raises(ValueError, match='Access to private/internal IP address'):
            await validate_and_resolve_url('http://attacker.com/path', allow_local=False)

    async def test_hostname_resolving_to_cloud_metadata_blocked(self, mock_dns: AsyncMock) -> None:
        mock_dns.return_value = [(2, 1, 6, '', ('169.254.169.254', 0))]
        with pytest.raises(ValueError, match='Access to cloud metadata service'):
            await validate_and_resolve_url('http://attacker.com/path', allow_local=True)

    async def test_multiple_ips_with_any_private_blocked(self, mock_dns: AsyncMock) -> None:
        mock_dns.return_value = [
            (2, 1, 6, '', ('8.8.8.8', 0)),  # Public
            (10, 1, 6, '', ('::1', 0)),  # Private IPv6 loopback
        ]
        with pytest.raises(ValueError, match='Access to private/internal IP address'):
            await validate_and_resolve_url('http://attacker.com/path', allow_local=False)


class TestTlsServerNameForIpLiterals:
    """The TLS server name an HTTPS request sends: none for an IP literal, zone-scoped or not, the hostname for a DNS name."""

    @pytest.mark.parametrize(
        ('url', 'sni_hostname', 'sends_server_name'),
        [
            ('https://93.184.215.14/', '93.184.215.14', False),
            ('https://[fe80::1%25eth0]/', 'fe80::1', False),
            ('https://example.com/', 'example.com', True),
        ],
        ids=['ipv4-literal', 'zone-scoped-ipv6-literal', 'dns-name'],
    )
    async def test_https_server_name_never_carries_a_zone(
        self, mock_dns: AsyncMock, mock_ssrf_client: MagicMock, url: str, sni_hostname: str, sends_server_name: bool
    ) -> None:
        """The ClientHello is built below HTTPX, so no cassette records it: build it from the `sni_hostname` `safe_download` passes.

        The DNS-name case is the control: it shows this capture sees a server name when one is sent.
        """
        mock_dns.return_value = [(2, 1, 6, '', ('93.184.215.14', 0))]
        client = MagicMock()

        async def get(request_url: str, **_: object) -> httpx2.Response:
            return httpx2.Response(200, content=b'ok', request=httpx2.Request('GET', request_url))

        client.get = AsyncMock(side_effect=get)
        mock_ssrf_client.return_value = client

        await safe_download(url, allow_local=True)

        extensions = client.get.call_args.kwargs['extensions']
        assert extensions == {'sni_hostname': sni_hostname}

        # `httpcore2` passes this value to `ssl` as `server_hostname`; only a DNS name ends up in the ClientHello.
        incoming, outgoing = ssl.MemoryBIO(), ssl.MemoryBIO()
        connection = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT).wrap_bio(incoming, outgoing, server_hostname=sni_hostname)
        with pytest.raises(ssl.SSLWantReadError):
            connection.do_handshake()
        assert (sni_hostname.encode() in outgoing.read()) is sends_server_name


class TestIpv6ZoneIdIsABareInterfaceName:
    """A zone written in a URL has to decode to a bare interface name."""

    @pytest.mark.parametrize('zone', ['x!y', 'x;y', 'x:y', 'x*y'])
    async def test_a_zone_must_be_a_bare_interface_name(self, mock_dns: AsyncMock, zone: str) -> None:
        with pytest.raises(ValueError, match='not a plain token'):
            await validate_and_resolve_url(f'http://[fe80::1%25{zone}]/', allow_local=True)
        mock_dns.assert_not_called()

    @pytest.mark.parametrize('zone', ['x%5Dy', 'x%40y', 'x%3Ay', 'x%23y', 'x%2Fy', 'x%20y', '%5D', '%', ''])
    def test_a_decoded_zone_must_be_a_bare_interface_name(self, zone: str) -> None:
        """Calls the helper directly: the standard library rejects most of these before `safe_download` sees them."""
        with pytest.raises(ValueError, match='not a plain token'):
            _ssrf._decode_zone_id(f'fe80::1%25{zone}')  # pyright: ignore[reportPrivateUsage]

    @pytest.mark.parametrize('zone', ['eth0', 'en0.1', 'eth0.', 'wlan_0', 'a-b~c', '1'])
    async def test_a_bare_interface_name_is_accepted(self, zone: str) -> None:
        resolved = await validate_and_resolve_url(f'http://[fe80::1%25{zone}]/', allow_local=True)
        assert resolved.resolved_ip == f'fe80::1%{zone}'
        assert build_url_with_ip(resolved) == f'http://[fe80::1%{zone}]/'

    @pytest.mark.parametrize('zone', ['x@y', 'x#y', 'x/y'])
    def test_the_connect_url_must_name_the_validated_address(self, zone: str) -> None:
        resolved = ResolvedUrl(resolved_ip=f'fe80::1%{zone}', hostname='host', port=80, is_https=False, path='/')
        with pytest.raises(ValueError, match='does not name the address it resolved to'):
            build_url_with_ip(resolved)

    async def test_a_zone_scoped_host_that_cannot_be_used_as_a_request_host_raises_value_error(
        self, mock_dns: AsyncMock, mock_ssrf_client: MagicMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Stands in for a host that `urlparse` of some Python versions accepts but the request layer refuses."""
        build_url = _ssrf._build_url  # pyright: ignore[reportPrivateUsage]

        def build(resolved: ResolvedUrl, host: str) -> str:
            return 'http://host:not-a-port/' if host == resolved.hostname else build_url(resolved, host)

        monkeypatch.setattr(_ssrf, '_build_url', build)
        with pytest.raises(ValueError, match='cannot be used as a request host'):
            await safe_download('http://[fe80::1%25eth0]/', allow_local=True)
        mock_ssrf_client.return_value.get.assert_not_called()

    async def test_a_dns_name_containing_a_percent_encoded_percent_is_not_read_as_a_zone(
        self, mock_dns: AsyncMock
    ) -> None:
        mock_dns.side_effect = ValueError('could not resolve')
        with pytest.raises(ValueError, match='could not resolve'):
            await validate_and_resolve_url('http://a%25b!c/', allow_local=True)
        mock_dns.assert_awaited_once()
