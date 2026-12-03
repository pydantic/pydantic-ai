"""Install or remove the relay the Pydantic AI Browser Control extension talks to.

    python -m pydantic_ai_harness.cdp_browser install-relay
    python -m pydantic_ai_harness.cdp_browser uninstall-relay

The extension itself is installed in the browser, from the Chrome Web Store.

On macOS, run it at the Mac rather than over SSH: macOS can refuse writes into the browsers' directories in
`~/Library/Application Support` from an SSH session.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from pydantic_ai_harness.cdp_browser._extension import BROWSER_NAMES, ExtensionError, install, uninstall


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line, and return its exit status."""
    parser = argparse.ArgumentParser(
        prog='python -m pydantic_ai_harness.cdp_browser',
        description='Install or remove the relay the Pydantic AI Browser Control extension talks to.',
    )
    commands = parser.add_subparsers(dest='command', required=True)
    browser_help = 'a browser to use instead of every browser found (repeatable)'
    browser_dir_help = (
        'a browser user data directory to use instead of the browsers found (repeatable): '
        'for a browser this does not know, or one started with --user-data-dir'
    )
    install_parser = commands.add_parser(
        'install-relay',
        help='install the relay and register it with every Chromium browser found',
    )
    install_parser.add_argument('--browser', action='append', default=[], choices=BROWSER_NAMES, help=browser_help)
    install_parser.add_argument('--browser-dir', type=Path, action='append', default=[], help=browser_dir_help)
    install_parser.add_argument('--python', help='the Python 3.11 or later that runs the relay')
    uninstall_parser = commands.add_parser('uninstall-relay', help='remove what install-relay wrote')
    uninstall_parser.add_argument('--browser', action='append', default=[], choices=BROWSER_NAMES, help=browser_help)
    uninstall_parser.add_argument('--browser-dir', type=Path, action='append', default=[], help=browser_dir_help)
    args = parser.parse_args(argv)
    browsers: list[str] = args.browser
    browser_dirs: list[Path] = args.browser_dir

    if args.command == 'uninstall-relay':
        try:
            removed = uninstall(browser_dirs, browsers)
        except ExtensionError as e:
            print(f'Not uninstalled: {e}', file=sys.stderr)
            return 1
        if removed:
            print('\n'.join(['Relay uninstalled. Removed:', '', *(f'  {path}' for path in removed)]))
        else:
            print('Nothing to remove.')
        print('\nRemove the extension itself at chrome://extensions.')
        return 0
    python: str | None = args.python
    try:
        written = install(browser_dirs, python, browsers)
    except (ExtensionError, OSError) as e:
        # An `OSError` is a file or directory that could not be written.
        print(f'Not installed: {e}', file=sys.stderr)
        return 1
    print('\n'.join(['Relay installed. Wrote:', '', *(f'  {path}' for path in written)]))
    print('\nInstall the Pydantic AI Browser Control extension in the browser if it is not there yet,')
    print("then click the extension's toolbar button to check that it is connected.")
    return 0


if __name__ == '__main__':  # pragma: no cover
    sys.exit(main())
