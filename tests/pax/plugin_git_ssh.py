"""An SSH transport that reports its Git parent and runs until the test hangs up."""

import os
import socket
import sys

assert os.environ['GIT_TERMINAL_PROMPT'] == '0'
with socket.socket(socket.AF_UNIX) as ready:
    ready.connect(sys.argv[1])
    ready.sendall(f'{os.getppid()} {os.getpid()}\n'.encode())
    # The kernel also hangs up when the test process dies, so an interrupted run leaves no orphan.
    ready.recv(1)
