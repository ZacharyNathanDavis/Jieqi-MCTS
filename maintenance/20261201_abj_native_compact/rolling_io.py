"""One persistent native UCI session per fixed CPU; one command per game."""
from pathlib import Path
from threading import Thread
from queue import Queue, Empty
import os, subprocess, time


class Session:
    def __init__(self,exe,weights,cwd,logpath):
        Path(cwd).mkdir(parents=True,exist_ok=True)
        self.log=Path(logpath).open('a',encoding='utf-8',buffering=1);self.lines=Queue()
        self.process=subprocess.Popen([str(exe)],cwd=cwd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
            text=True,encoding='utf-8',errors='replace',bufsize=1,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        self.thread=Thread(target=self._read,daemon=True);self.thread.start()
        try:
            self.send('uci');self.wait('uciok',60)
            self.send('setoption name EvalFile value '+str(weights));self.send('setoption name ChaseRule value skyrule')
            self.send('isready');lines=self.wait('readyok',60)
            if not any(s.startswith('info string EvalFile loaded ') for s in lines):raise RuntimeError('Explicit teacher load unconfirmed')
            if not any('net type big (HNN W 768, JQT1 threat features width 128)' in s for s in lines):raise RuntimeError('Wrong teacher architecture')
        except BaseException:
            self.close(abort=True);raise

    def _read(self):
        try:
            for line in self.process.stdout:
                line=line.rstrip('\r\n');self.log.write(line+'\n');self.lines.put(line)
        finally:self.lines.put(None)

    def send(self,command):self.process.stdin.write(command+'\n');self.process.stdin.flush()

    def wait(self,marker,timeout):
        deadline=time.monotonic()+timeout;lines=[]
        while time.monotonic()<deadline:
            try:line=self.lines.get(timeout=min(.2,max(.001,deadline-time.monotonic())))
            except Empty:continue
            if line is None:raise RuntimeError('Native session exited: '+repr(lines[-12:]))
            lines.append(line)
            if line==marker:return lines
        raise TimeoutError('Native handshake timed out: '+repr(lines[-12:]))

    def poll(self):
        lines=[]
        while True:
            try:line=self.lines.get_nowait()
            except Empty:break
            if line is None:raise RuntimeError('Native session exited unexpectedly: '+repr(lines[-12:]))
            lines.append(line)
        return lines

    def close(self,abort=False):
        if self.process.poll() is None:
            if abort:self.process.terminate()
            else:
                try:self.send('quit')
                except (OSError,ValueError):pass
            try:self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:self.process.kill();self.process.wait()
        self.thread.join(timeout=2);self.log.close()
