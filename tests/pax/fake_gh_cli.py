"""A stand-in for the GitHub CLI, so tests never read or change a real `gh` login."""

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

state = Path(os.environ['FAKE_GH_STATE'])
args = sys.argv[1:]
host = args[args.index('--hostname') + 1]
with (state / 'calls').open('a') as calls:
    calls.write(' '.join(args) + '\n')
if args[:2] == ['auth', 'token']:
    if (state / 'token-hang').exists():
        time.sleep(60)  # pragma: lax no cover - the test kills `gh` before its coverage is saved
    token = state / host
    if os.environ.get('GH_TOKEN') or os.environ.get('GITHUB_TOKEN'):
        print('token-from-the-environment')  # pragma: no cover - `gh_cli` must strip these variables
    elif token.exists():
        print(token.read_text())
    else:
        sys.exit(f'no oauth token found for {host}')
    sys.exit(0)
if args[:1] == ['api']:
    # `gh api --hostname HOST user --jq .login`: the login whose token `sign_in` saved.
    if (state / 'api-hang').exists():
        time.sleep(60)  # pragma: lax no cover - the test kills `gh` before its coverage is saved
    if not (state / host).exists():
        sys.exit('HTTP 401: Bad credentials')
    print('octocat')
    sys.exit(0)
mode = (state / 'login').read_text() if (state / 'login').exists() else 'ok'
if mode == 'silent':
    time.sleep(60)  # pragma: lax no cover - the test kills `gh` before its coverage is saved
if mode == 'stubborn':
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
if mode == 'daemon':
    # Like `xclip`'s selection daemon, a child that outlives `gh` holding its output open.
    daemon = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])
    (state / 'daemon').write_text(str(daemon.pid))
if mode == 'early':
    sys.exit('error: authentication failed before a code was issued')
print('\n! One-time code (ABCD-1234) copied to clipboard', file=sys.stderr)
print('Open this URL to continue in your web browser: https://github.com/login/device', file=sys.stderr, flush=True)
if mode in ('hang', 'stubborn'):
    time.sleep(60)  # pragma: lax no cover - the test kills `gh` before its coverage is saved
elif mode == 'fail':
    sys.exit('error: the code expired')
elif mode == 'no-token':
    sys.exit(0)
(state / host).write_text('gho_browser')
if mode == 'stall-token':
    (state / 'token-hang').write_text('')
print('Authentication complete.\nLogged in as octocat', file=sys.stderr)
