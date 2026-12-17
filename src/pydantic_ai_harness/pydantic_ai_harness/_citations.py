from urllib.parse import urlsplit


def is_web_citation(url: str) -> bool:
    """Only expose absolute HTTP(S) links in citation metadata."""
    if any(c.isspace() or not c.isprintable() for c in url):
        return False
    try:
        parts = urlsplit(url)
        _ = parts.port  # raises `ValueError` on a malformed or out-of-range port
        return parts.scheme in ('http', 'https') and bool(parts.hostname) and '\\' not in parts.netloc
    except ValueError:
        return False
