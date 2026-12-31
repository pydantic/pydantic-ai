"""Rewrites the test modules' `assert`s once in CI, before the `pytest-xdist` workers start.

Registered by `tests/conftest.py`. A fresh checkout has no rewritten `.pyc` files, and workers that start together
collect the same modules in the same order, so most modules are rewritten by several workers at once. Here the
controller instead splits the files pytest will collect between as many processes as there are workers, and each writes
the `.pyc` files pytest then loads.

It only fills pytest's cache. If anything goes wrong it says so in the log, and pytest rewrites as it would have.

The processes run this file as a script. Only they use pytest's private functions, so a pytest upgrade that changes
those fails them, not the test run.
"""

from __future__ import annotations

import os
import subprocess
import sys
import warnings
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import pytest

_SCRIPT = __file__
# Only there so that a hung process can't hang the run: rewriting the whole suite in one process takes about a minute.
_TIMEOUT_SECONDS = 120


def rewrite_files(paths: Sequence[Path]) -> int:
    """Write pytest's rewritten `.pyc` for each file that lacks a current one, and return how many were written.

    A file that doesn't compile, or warns as it does, is left to pytest, so that the run reports it as usual.
    """
    # Imported here, so that the controller never depends on it.
    from _pytest.assertion import rewrite

    written = 0
    for path in paths:
        cache_dir = rewrite.get_cache_dir(path)
        pyc = cache_dir / (path.name[:-3] + rewrite.PYC_TAIL)
        if rewrite._read_pyc(path, pyc) is not None:  # pyright: ignore[reportPrivateUsage]
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('error')
                # Without a config, `enable_assertion_pass_hook` is off.
                source_hash, code = rewrite._rewrite_test(path, None)  # pyright: ignore[reportPrivateUsage, reportArgumentType]
        except (SyntaxError, Warning):
            continue
        cache_dir.mkdir(parents=True, exist_ok=True)
        partial = Path(f'{pyc}.{os.getpid()}')
        with partial.open('wb') as file:
            rewrite._write_pyc_fp(file, source_hash, code)  # pyright: ignore[reportPrivateUsage]
        partial.replace(pyc)
        if rewrite._read_pyc(path, pyc) is None:  # pyright: ignore[reportPrivateUsage]
            raise RuntimeError(f'pytest does not accept the `.pyc` written for {path}')
        written += 1
    return written


def _files_to_collect(config: pytest.Config) -> list[Path]:
    """The files pytest will rewrite as it collects: not those it ignores, such as other shards' modules."""
    patterns: list[str] = config.getini('python_files')
    pending = [Path(os.path.abspath(config.invocation_params.dir / arg.split('::')[0])) for arg in config.args]
    named = set(pending)
    session: pytest.Session | None = config.pluginmanager.get_plugin('session')
    assert session is not None, 'pytest has a session by the time `pytest-xdist` sets up its workers'
    files: set[Path] = set()
    while pending:
        path = pending.pop()
        if path.is_dir():
            # Only the `conftest.py` files that apply to this directory get a say, as when pytest collects it.
            hooks = session.gethookproxy(path)
            pending.extend(
                child
                for child in path.iterdir()
                # Cassettes and other data files outnumber the modules, and never need the hook.
                if (child.suffix == '.py' or child.is_dir())
                and not hooks.pytest_ignore_collect(collection_path=child, config=config)
            )
        elif path.suffix == '.py' and (
            path in named or path.name == 'conftest.py' or any(path.match(pattern) for pattern in patterns)
        ):
            files.add(path)
    # Largest first, so that dealing them out in turn gives each process a similar share.
    return sorted(files, key=lambda path: (-path.stat().st_size, path))


def _rewrite_in_process(paths: Sequence[Path]) -> int:
    result = subprocess.run(
        # `-P` keeps this file's directory, `tests/`, off `sys.path`.
        [sys.executable, '-P', _SCRIPT],
        input='\n'.join(map(str, paths)),
        capture_output=True,
        encoding='utf-8',
        timeout=_TIMEOUT_SECONDS,
    )
    if result.returncode:
        raise RuntimeError(f'exit code {result.returncode}: {result.stderr.strip()[-2000:]}')
    return int(result.stdout)


@pytest.hookimpl(optionalhook=True)
def pytest_xdist_setupnodes(config: pytest.Config, specs: Sequence[object]) -> None:
    """Runs in the controller, before it starts the first worker."""
    processes = len(specs)
    if not os.environ.get('CI') or processes < 2 or sys.dont_write_bytecode:
        return
    if config.getoption('assertmode') != 'rewrite' or config.getini('enable_assertion_pass_hook'):
        return
    start = perf_counter()
    try:
        files = _files_to_collect(config)
        with ThreadPoolExecutor(processes) as executor:
            written = sum(executor.map(_rewrite_in_process, [files[i::processes] for i in range(processes)]))
        message = f'assert prewarm: rewrote {written} of {len(files)} files in {perf_counter() - start:.1f}s'
    except Exception as e:  # Whatever fails, pytest can still rewrite for itself.
        # A GitHub `warning` workflow command annotates the run, so that a fallback does not go unnoticed.
        message = f'::warning::assert prewarm failed, so pytest rewrites as usual: {type(e).__name__}: {e}'
        message = message.replace('\n', ' | ')
    reporter: pytest.TerminalReporter | None = config.pluginmanager.get_plugin('terminalreporter')
    if reporter is not None:  # pragma: no branch
        reporter.write_line(message)


if __name__ == '__main__':
    print(rewrite_files([Path(line) for line in sys.stdin.read().splitlines()]))
