import queue
import subprocess
import threading
import time


class UciProcess:
    def __init__(self, exe, args=(), *, cwd=None, name="engine", env=None):
        self.name = name
        self.process = subprocess.Popen(
            [str(exe), *map(str, args)], cwd=cwd, env=env,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, encoding="utf-8",
            errors="replace", bufsize=1,
        )
        self.lines = queue.Queue()
        self.tail = []
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()

    def _read(self):
        assert self.process.stdout is not None
        for raw in self.process.stdout:
            line = raw.rstrip("\r\n")
            self.tail.append(line)
            del self.tail[:-80]
            self.lines.put(line)
        self.lines.put(None)

    def send(self, line):
        if self.process.poll() is not None:
            raise RuntimeError(f"{self.name} exited {self.process.returncode}: {self.tail[-8:]}")
        assert self.process.stdin is not None
        self.process.stdin.write(line + "\n")
        self.process.stdin.flush()

    def collect_until(self, prefix, timeout=120.0):
        deadline = time.monotonic() + timeout
        result = []
        while time.monotonic() < deadline:
            try:
                line = self.lines.get(timeout=min(0.25, deadline - time.monotonic()))
            except queue.Empty:
                continue
            if line is None:
                raise RuntimeError(
                    f"{self.name} exited while waiting for {prefix}: {self.tail[-12:]}"
                )
            result.append(line)
            if line.startswith(prefix):
                return result
        raise TimeoutError(f"{self.name} timed out waiting for {prefix}: {self.tail[-12:]}")

    def command(self, command, prefix, timeout=120.0):
        self.send(command)
        return self.collect_until(prefix, timeout)

    def close(self):
        try:
            if self.process.poll() is None:
                self.send("quit")
                self.process.wait(timeout=5)
        except Exception:
            try:
                self.process.kill()
            except Exception:
                pass

