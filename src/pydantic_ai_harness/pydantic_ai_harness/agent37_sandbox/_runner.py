"""The command wrapper sent to the Agent37 instance's Python interpreter."""

# Keep the child in its own process group. The local socket lets a second exec ask the
# supervisor to stop its own child without finding a PID that may already have been reused.
# Return after the direct child exits even if a background descendant still holds a pipe.
RUNNER = """
import array
import contextlib
import fcntl
import json
import os
import selectors
import signal
import socket
import subprocess
import sys
import termios

invocation, *args = sys.argv[1:]
address = '/tmp/.pyai-agent37-' + invocation
if not args:
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as stop:
        stop.sendto(b'stop', address)
    sys.exit(0)

cwd, overlay, argv = json.loads(args[0])
with contextlib.ExitStack() as stack:
    stop = stack.enter_context(socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM))
    stop.bind(address)
    stack.callback(os.unlink, address)
    events = stack.enter_context(selectors.DefaultSelector())
    events.register(stop, selectors.EVENT_READ)
    try:
        child = subprocess.Popen(
            argv, cwd=cwd, env={**os.environ, **overlay}, stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True,
        )
    except FileNotFoundError:
        sys.exit(127)
    except PermissionError:
        sys.exit(126)
    with child:
        events.register(child.stdout, selectors.EVENT_READ, sys.stdout.buffer)
        events.register(child.stderr, selectors.EVENT_READ, sys.stderr.buffer)
        while True:
            ready = events.select(0.1)
            if child.poll() is not None:
                # The direct child's writes are now in the pipes. Drain what is ready without
                # waiting for detached descendants to close their inherited descriptors.
                for key in events.get_map().values():
                    if key.fileobj is not stop:
                        pending = array.array('i', [0])
                        fcntl.ioctl(key.fd, termios.FIONREAD, pending)
                        while pending[0] and (data := os.read(key.fd, pending[0])):
                            key.data.write(data)
                            pending[0] -= len(data)
                        key.data.flush()
                break
            for key, _ in ready:
                if key.fileobj is stop:
                    stop.recv(16)
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(child.pid, signal.SIGKILL)
                elif data := os.read(key.fd, 65536):
                    key.data.write(data)
                    key.data.flush()
                else:
                    events.unregister(key.fileobj)
    sys.exit(child.returncode if child.returncode >= 0 else 128 - child.returncode)
"""
