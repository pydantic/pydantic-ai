"""An SSH transport that reports its Git parent and waits for cancellation."""

import os
import signal
import socket
import sys
import time

assert os.environ['GIT_TERMINAL_PROMPT'] == '0'
parent_pid = os.getppid()
with socket.socket(socket.AF_UNIX) as ready:
    ready.connect(sys.argv[1])
    ready.sendall(f'{parent_pid} {os.getpid()}'.encode())

if hasattr(signal, 'alarm'):
    signal.alarm(60)

while os.getppid() == parent_pid:
    time.sleep(0.05)
