"""Single generation worker. Only a new submission can retry a failed startup."""

from collections import deque
import threading
import traceback


class TaskEvents:
    """One UI consumer. Keep brief preview bursts even when the browser falls behind."""

    MAX_FRAMES = 5

    def __init__(self):
        self._condition = threading.Condition()
        self._events = deque()
        self._frames = 0

    def __deepcopy__(self, memo):
        # Gradio copies the initial State for each session. Never share its lock.
        from copy import deepcopy
        clone = type(self)()
        memo[id(self)] = clone
        with self._condition:
            clone._events = deepcopy(self._events, memo)
            clone._frames = self._frames
        return clone

    def append(self, item):
        with self._condition:
            if item[0] == 'preview':
                # A newer preview supersedes a pending text-only progress update.
                if self._events and self._events[-1][0] == 'preview' and self._events[-1][1][2] is None:
                    self._events.pop()
                if item[1][2] is not None:
                    if self._frames == self.MAX_FRAMES:
                        for i, (kind, data) in enumerate(self._events):
                            if kind == 'preview' and data[2] is not None:
                                del self._events[i]
                                break
                    else:
                        self._frames += 1
            self._events.append(item)
            self._condition.notify()

    def take(self, keep_frames, timeout=None):
        with self._condition:
            if not self._condition.wait_for(lambda: self._events, timeout):
                raise TimeoutError('No worker event received')
            while True:
                kind, data = self._events.popleft()
                if kind != 'preview':
                    return kind, data
                if data[2] is not None:
                    self._frames -= 1
                # Classic only displays the latest consecutive preview.
                if keep_frames or not self._events or self._events[0][0] != 'preview':
                    return kind, data


class WorkerQueue:
    def __init__(self, worker):
        self._worker = worker
        self._condition = threading.Condition()
        self._pending = deque()
        self._active = None
        self.state = 'idle'

    def start(self):
        with self._condition:
            if self.state in ('starting', 'ready'):
                return
            self.state = 'starting'
            try:
                threading.Thread(target=self._run, daemon=True, name='Fooocus worker').start()
            except Exception:
                self._fail()
                traceback.print_exc()

    def _run(self):
        try:
            self._worker(self)
        finally:
            # Also release callers on SystemExit or an unexpected return.
            with self._condition:
                self._fail()

    def _fail(self):
        reason = 'could not start' if self.state == 'starting' else 'stopped unexpectedly'
        self.state = 'failed'
        if self._active is not None:
            self._pending.appendleft(self._active)
            self._active = None
        while self._pending:
            task = self._pending.popleft()
            task.yields.append(['error', f'Generation worker {reason}. Check the Fooocus console and retry.'])
            self._finish(task)

    def submit(self, task):
        with self._condition:
            if task.last_stop == 'stop':
                self._finish(task)
                return
            self._pending.append(task)
            self.start()
            self._condition.notify()

    def cancel_pending(self, task):
        with self._condition:
            if task in self._pending:
                self._pending.remove(task)
                self._finish(task)

    def take(self):
        with self._condition:
            self.state = 'ready'
            self._condition.wait_for(lambda: self._pending)
            self._active = self._pending.popleft()
            return self._active

    @staticmethod
    def _finish(task):
        task.processing = False
        if hasattr(task, 'release_inputs'):
            task.release_inputs()
        task.yields.append(['finish', task.results])

    def finish(self, task):
        with self._condition:
            self._active = None
            self._finish(task)
