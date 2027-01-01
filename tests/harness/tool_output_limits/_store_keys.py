"""Keys and the file names both filesystem overflow stores give them."""

from __future__ import annotations

from hashlib import sha256

_FITS = f'{"?" * 84}.0'
_LONG = f'{"?" * 86}.0'
_DEEP = '/'.join(['?' * 80] * 18)


def _digest(text: str) -> str:
    return f'%h{sha256(text.encode()).hexdigest()}'


KEY_FILENAMES = [
    ('run-1/3/call_1.0', 'run-1/3/call_1.0'),
    ('run/call.', 'run/call.'),
    ('run/call:one.0', 'run/call%3Aone.0'),
    ('run/call?one.0', 'run/call%3Fone.0'),
    ('run/50%.0', 'run/50%25.0'),
    ('run/a~b', 'run/a%7Eb'),
    ('./../c', '_/_/c'),
    ('', '_'),
    (f'run/{_FITS}', f'run/{"%3F" * 84}.0'),
    (f'run/{_LONG}', f'run/{_digest(_LONG)}'),
    (_DEEP, _digest(_DEEP)),
    ('/'.join(['ordinary-0123456789'] * 18), '/'.join(['ordinary-0123456789'] * 18)),
]

DISTINCT_KEYS = [
    'run/call:one.0',
    'run/call?one.0',
    'run/call_one.0',
    'run/call%3Aone.0',
    'run/call.',
    'run/call',
    'run/call\udcff.0',
    f'run/{"?" * 300}.0',
    f'run/{"!" * 300}.0',
]
