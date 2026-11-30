# used libraries
import fcntl
import os
import pty
import shutil
import signal
import struct
import subprocess
import termios
import threading

import config


# the buffer keeps only the last characters of the shell
MAX_BUFFER_CHARACTERS = 400_000
READ_SIZE = 65536

# size of the terminal before the page sends its own
DEFAULT_ROWS = 34
DEFAULT_COLUMNS = 110


# returns bash, otherwise sh
def find_shell_program():
    return shutil.which("bash") or shutil.which("sh") or "/bin/sh"


# copies the environment and turns on the venv of the project
def build_shell_environment():
    environment = os.environ.copy()
    environment["TERM"] = "xterm-256color"
    environment["PYTHONUNBUFFERED"] = "1"

    # puts the venv first in the path when it exists
    virtual_environment = config.BASE_DIR / "venv"
    if virtual_environment.is_dir():
        environment["VIRTUAL_ENV"] = str(virtual_environment)
        environment["PATH"] = f"{virtual_environment / 'bin'}:{environment.get('PATH', '')}"

    return environment


# makes the pseudo terminal the controlling terminal of the
# shell, otherwise ctrl+c and job control do not work
def take_terminal():
    fcntl.ioctl(0, termios.TIOCSCTTY, 0)


# class that keeps one interactive shell for the dashboard
class ShellSession:

    # constructor
    def __init__(self):
        self.lock = threading.Lock()
        self.process = None
        self.terminal = None
        self.reader = None
        self.text = ""
        self.first_offset = 0
        self.rows = DEFAULT_ROWS
        self.columns = DEFAULT_COLUMNS

    # checks if the shell is still alive
    def is_running(self):
        return self.process is not None and self.process.poll() is None

    # opens the pseudo terminal and starts the shell inside it
    def start(self):
        with self.lock:
            if self.is_running():
                return

            main_side, child_side = pty.openpty()
            self.terminal = main_side

            self.process = subprocess.Popen(
                [find_shell_program(), "-i"],
                preexec_fn=take_terminal,
                stdin=child_side,
                stdout=child_side,
                stderr=child_side,
                cwd=str(config.BASE_DIR),
                env=build_shell_environment(),
                start_new_session=True,
                close_fds=True,
            )
            os.close(child_side)
            self.apply_size()

            # reads the output in another thread
            self.reader = threading.Thread(target=self.read_forever, daemon=True)
            self.reader.start()

    # reads the output of the shell until it ends
    def read_forever(self):
        terminal = self.terminal
        while True:
            try:
                chunk = os.read(terminal, READ_SIZE)
            except OSError:
                break
            if not chunk:
                break
            self.remember(chunk.decode("utf-8", errors="replace"))

        self.remember("\r\n[the shell has ended — press Restart to start a new one]\r\n")

    # keeps the output, dropping the oldest part when the buffer is full
    # first_offset counts what was dropped, so the page can still
    # ask for the output from the position it already has
    def remember(self, chunk):
        with self.lock:
            self.text += chunk
            overflow = len(self.text) - MAX_BUFFER_CHARACTERS
            if overflow > 0:
                self.text = self.text[overflow:]
                self.first_offset += overflow

    # stops the shell and every process started by it
    def stop(self):
        with self.lock:
            process = self.process
            self.process = None

        if process is None:
            return

        # sends hangup to the whole group of the shell
        try:
            os.killpg(os.getpgid(process.pid), signal.SIGHUP)
        except (ProcessLookupError, PermissionError, OSError):
            pass

        # waits a little and then kills it
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()

        # closes the pseudo terminal
        if self.terminal is not None:
            try:
                os.close(self.terminal)
            except OSError:
                pass
            self.terminal = None

    # stops the shell, clears the output and starts a new one
    def restart(self):
        self.stop()
        with self.lock:
            self.text = ""
            self.first_offset = 0
        self.start()

    # writes the text in the shell, starting it when needed
    def send(self, text):
        if not self.is_running():
            self.start()
        if not text:
            return
        os.write(self.terminal, text.encode("utf-8"))

    # sends ctrl+c
    def interrupt(self):
        self.send("\x03")

    # checks if the shell itself owns the terminal, which
    # means no command is running at the moment
    def waiting_at_the_prompt(self):
        if not self.is_running() or self.terminal is None:
            return False
        try:
            return os.tcgetpgrp(self.terminal) == self.process.pid
        except OSError:
            return False

    # tells the pseudo terminal its size
    def apply_size(self):
        if self.terminal is None:
            return

        size = struct.pack("HHHH", self.rows, self.columns, 0, 0)
        try:
            fcntl.ioctl(self.terminal, termios.TIOCSWINSZ, size)
        except OSError:
            pass

    # changes the size, keeping it inside sane limits
    def resize(self, rows, columns):
        self.rows = max(8, min(int(rows), 200))
        self.columns = max(20, min(int(columns), 400))
        self.apply_size()

    # returns the output after the offset and the new offset
    def output_since(self, offset):
        with self.lock:
            start = max(int(offset or 0), self.first_offset)
            return self.text[start - self.first_offset:], self.first_offset + len(self.text)

    # returns the state of the shell for the page
    def state(self):
        idle = self.waiting_at_the_prompt()
        with self.lock:
            if self.process:
                pid = self.process.pid
            else:
                pid = None

            return {
                "running": self.process is not None and self.process.poll() is None,
                "idle": idle,
                "pid": pid,
                "directory": str(config.BASE_DIR),
                "rows": self.rows,
                "columns": self.columns,
            }


# the only shell of the dashboard
session = ShellSession()
