"""Give memory that Pax freed back to the operating system."""

import ctypes
import sys
import threading
from contextlib import suppress


def release_freed_memory() -> None:
    """Return the heap glibc keeps after large allocations are freed to the operating system.

    Loading, saving and snapshotting a long conversation parses and serializes the whole history, mostly
    in worker threads, and glibc holds on to what those free for reuse instead of returning it, which
    adds up to hundreds of megabytes in a long-lived process. Other C libraries either return it
    themselves or have no `malloc_trim`, and other platforms have neither, so this does nothing there.
    It never raises.
    """
    if sys.platform != 'linux':
        return
    with suppress(AttributeError, OSError):
        ctypes.CDLL(None).malloc_trim(0)


def release_freed_memory_soon() -> None:
    """`release_freed_memory` on a background thread on Linux, as trimming a large heap can take tens of milliseconds."""
    if sys.platform == 'linux':
        threading.Thread(target=release_freed_memory, name='release-freed-memory', daemon=True).start()
