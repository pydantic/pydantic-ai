import pytest

from pydantic_ai_harness._citations import is_web_citation


@pytest.mark.parametrize('url', ['https://a.dev', 'HTTP://a.dev:8080/p?q#f', 'https://[::1]/'])
def test_accepts_absolute_web_urls(url: str) -> None:
    assert is_web_citation(url)


@pytest.mark.parametrize(
    'url',
    [
        'javascript:void(0)',
        'javascript://a.dev/%0aalert(1)',
        'data:text/html,x',
        'file:///etc/passwd',
        'ftp://a.dev',
        '/relative',
        'https:///missing',
        'https://[bad',
        'https://a.dev:bad',
        'https://a.dev:65536',
        'https://a.dev\\@b.dev',
        'https://a.dev/x y',
        'https://a.dev/\x00',
        'https://a.dev/\x7f',
    ],
)
def test_rejects_non_web_or_malformed_urls(url: str) -> None:
    assert not is_web_citation(url)
