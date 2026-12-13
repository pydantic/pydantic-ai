from urllib.parse import urlsplit


def is_web_citation(url: str) -> bool:
    """Only expose absolute HTTP(S) links in citation metadata."""
    if any(c.isspace() or ord(c) < 32 for c in url):
        return False
    try:
        parts = urlsplit(url)
        return parts.scheme in ('http', 'https') and bool(parts.hostname) and '\\' not in parts.netloc
    except ValueError:
        return False
