"""Install or remove the Pydantic AI Browser Control extension and its relay.

    python -m pydantic_ai_harness.cdp_browser install-extension
    python -m pydantic_ai_harness.cdp_browser uninstall-extension

On macOS, run it at the Mac rather than over SSH: macOS can refuse writes into the browsers' directories in
`~/Library/Application Support` from an SSH session.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from pydantic_ai_harness.cdp_browser._extension import ExtensionError, install, uninstall


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line, and return its exit status."""
    parser = argparse.ArgumentParser(
        prog='python -m pydantic_ai_harness.cdp_browser',
        description='Install or remove the Pydantic AI Browser Control extension and its relay.',
    )
    commands = parser.add_subparsers(dest='command', required=True)
    browser_dir_help = (
        'a browser user data directory to use instead of the browsers found (repeatable): '
        'for a browser this does not know, or one started with --user-data-dir'
    )
    install_parser = commands.add_parser(
        'install-extension',
        help='install the extension and register its relay with every Chromium browser found',
    )
    install_parser.add_argument('--browser-dir', type=Path, action='append', default=[], help=browser_dir_help)
    install_parser.add_argument('--python', help='the Python 3.11 or later that runs the relay')
    uninstall_parser = commands.add_parser('uninstall-extension', help='remove what install-extension wrote')
    uninstall_parser.add_argument('--browser-dir', type=Path, action='append', default=[], help=browser_dir_help)
    args = parser.parse_args(argv)
    browser_dirs: list[Path] = args.browser_dir

    if args.command == 'uninstall-extension':
        uninstall(browser_dirs)
        print('Relay uninstalled. Remove the extension itself at chrome://extensions.')
        return 0
    python: str | None = args.python
    try:
        extension, browsers = install(browser_dirs, python)
    except (ExtensionError, OSError) as e:
        # An `OSError` is a write the system refused, as macOS does for the browsers' directories over SSH.
        print(f'Not installed: {e}', file=sys.stderr)
        return 1
    print(f'Relay registered with {", ".join(browsers)}.')
    print('Now open chrome://extensions, turn on Developer mode, click "Load unpacked" and choose:')
    print(f'  {extension}')
    print("Then click the extension's toolbar button to check that it is connected.")
    return 0


if __name__ == '__main__':  # pragma: no cover
    sys.exit(main())
