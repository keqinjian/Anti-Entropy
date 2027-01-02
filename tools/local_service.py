"""Short-lived ae serve instance for local tests. No model or network downloads."""
from copy import copy
import http.client
import json
import os
import secrets
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from threading import Thread, Timer

if __package__:
    from .cuda_pause import block_reason
else:
    from cuda_pause import block_reason


def _checkout_roots(root):
    """Read Git's bidirectional worktree links without spawning a process."""
    yield root
    git = root / '.git'
    if git.is_file():
        git = root / git.read_text(encoding='utf8').strip().removeprefix('gitdir: ')
        common = git / 'commondir'
        if common.is_file():
            git = (git / common.read_text(encoding='utf8').strip()).resolve()
            if git.name == '.git':
                yield git.parent
    for link in (git / 'worktrees').glob('*/gitdir'):
        path = link.parent / link.read_text(encoding='utf8').strip()
        yield path.parent


def _process_mask():
    import ctypes
    kernel = ctypes.windll.kernel32
    current, system = ctypes.c_size_t(), ctypes.c_size_t()
    if not kernel.GetProcessAffinityMask(ctypes.c_void_p(-1), ctypes.byref(current), ctypes.byref(system)):
        raise ctypes.WinError()
    return current.value


def check_benchmark_host():
    """Fail before starting an engine or probing CUDA on a paused Windows host."""
    if os.name != 'nt':
        return
    for root in _checkout_roots(Path(__file__).resolve().parents[1]):
        if reason := block_reason(root):
            raise RuntimeError(f'GPU experiments paused. {reason}')
    if _process_mask().bit_count() < 2:
        raise RuntimeError('Windows CUDA requires at least two logical CPUs. Restore normal CPU affinity.')


def cuda_order(env=None):
    # A numeric mask belongs to its parent's enumeration. Changing that order
    # can turn the same number into a different GPU before the first probe.
    env = os.environ if env is None else env
    mask = env.get("CUDA_VISIBLE_DEVICES", "").lstrip()
    default = "FASTEST_FIRST" if mask[:1].isdigit() else "PCI_BUS_ID"
    return env.get("CUDA_DEVICE_ORDER") or default


def report_mask(env=None):
    """Preserve ordinal filters in benchmark reports, never stable GPU or MIG IDs."""
    mask = (os.environ if env is None else env).get("CUDA_VISIBLE_DEVICES")
    if not mask:
        return mask
    items = (item.strip() for item in mask.split(","))
    return ",".join(item if item.isdecimal() or item == "-1" else "<device>" for item in items)


def visible_ids(ordinals):
    """Translate child ordinals without losing an enclosing CUDA device mask."""
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    if mask is None:
        return list(map(str, ordinals))
    visible = []
    for item in mask.split(","):
        item = item.strip()
        if not item or item == "-1":
            break
        visible.append(item)
    if any(not 0 <= gpu < len(visible) for gpu in ordinals):
        raise ValueError("GPU ordinal outside CUDA_VISIBLE_DEVICES")
    return [visible[gpu] for gpu in ordinals]


def benchmark_environment(env=None, *, inherit_operators=True):
    """New CLI experiments stay outside managed deployments unless explicitly admitted."""
    source = os.environ if env is None else env
    allowed = ('AE_BUNNY_OPS', 'AE_Q8_MATRIX') if inherit_operators else ()
    return {k: v for k, v in source.items() if not k.startswith('AE_') or k in allowed}


def report_devices(ae, plan, *, env=None):
    """Resolve the plan's CUDA ordinals after timing, without recording other GPUs."""
    plan = plan or {}
    used = {stage['gpu'] for stage in plan.get('stages', []) if stage['gpu'] >= 0}
    if helper := plan.get('prefill_helper'):
        used.add(helper['gpu'])
        used.update(stage['gpu'] for stage in helper.get('following', []))
    if not used:
        return []
    check_benchmark_host()
    try:
        raw = subprocess.check_output([str(ae.resolve()), 'devices'], env=benchmark_environment(env),
                                      timeout=15, stderr=subprocess.PIPE)
        cards = {row['gpu']: row for row in json.loads(raw)['devices']}
        fields = ('gpu', 'pci', 'name', 'sm', 'vram_bytes')
        return [{field: cards[gpu][field] for field in fields} for gpu in sorted(used)]
    except (OSError, subprocess.SubprocessError, ValueError, KeyError):
        print('Could not identify the planned GPUs via ae devices', file=sys.stderr)
        return None


class LocalService:
    def __init__(self, port, token, startup, plan):
        self.port = port
        self.headers = {'Authorization': 'Bearer ' + token, 'Content-Type': 'application/json'}
        self.startup = startup
        self.plan = plan
        self.timings = {}
        self._connection = None
        self.last_http = None
        self.model = self.call('models')['data'][0]['id']

    def with_token(self, token):
        client = copy(self)
        client.headers = {**self.headers, 'Authorization': 'Bearer ' + token}
        client._connection = None
        return client

    @contextmanager
    def serial(self, keep_alive=False):
        """A dedicated client for timed sequential requests. Never retry a POST."""
        client = copy(self)
        client.last_http = {}
        client._connection = http.client.HTTPConnection('127.0.0.1', self.port, timeout=600) if keep_alive else None
        try:
            yield client
        finally:
            if client._connection:
                client._connection.close()

    @contextmanager
    def response(self, path, body=None, expected=200):
        conn = self._connection or http.client.HTTPConnection('127.0.0.1', self.port, timeout=600)
        reusable = False
        try:
            if path in ('chat/completions', 'responses'):
                body = {'model': self.model, 'temperature': 0, **body}
            data = None if body is None else json.dumps(body)
            if self.last_http is not None:
                reused = conn.sock is not None
                start = time.perf_counter()
                if not reused:
                    conn.connect()
                connected = time.perf_counter()
            conn.request('GET' if data is None else 'POST', '/v1/' + path, data, self.headers)
            with conn.getresponse() as reply:
                if self.last_http is not None:
                    self.last_http = dict(reused=reused, connect_ms=0 if reused else 1000*(connected-start),
                                          request_to_headers_ms=1000*(time.perf_counter()-connected))
                if reply.status != expected:
                    raise RuntimeError(f"{path} {reply.status} {reply.read(300).decode(errors='replace')}")
                yield reply
                if self._connection and not reply.closed:
                    reply.read()  # Consume the chunk trailer after the SSE [DONE] frame.
                    reusable = True
        finally:
            # An interrupted reader may leave bytes from this reply on the socket.
            if not reusable:
                conn.close()

    def call(self, path, body=None, expected=200):
        start = time.perf_counter()
        with self.response(path, body, expected) as reply:
            raw = reply.read()
            if path in ('chat/completions', 'responses'):
                self.timings[reply.getheader('X-Request-Id')] = dict(
                    http_total_ms=1000*(time.perf_counter()-start), stream=bool(body.get('stream')))
            if body and body.get('stream'):
                # SSE uses CR/LF framing, not Unicode line or paragraph separators.
                return [json.loads(s[6:].decode()) for s in raw.splitlines()
                        if s.startswith(b'data: ') and s[6:] != b'[DONE]']
            return json.loads(raw.decode())


def serve_command(args, *, port=0):
    # Use the conventional separator before forwarding a second --gpu.
    # Otherwise argparse consumes it as a replacement for the first one.
    options = list(args.options)
    if '--' in options:
        options.remove('--')
    return [str(args.ae.resolve()), 'serve', str(args.weights), '--port', str(port),
            '--gpu', str(args.gpu), '--context', str(args.context), *options]


def stop_service(child, *, notified=False, timeout=12):
    """Allow native shutdown, then reap only this child if it stops responding."""
    if child.poll() is not None:
        return child.returncode
    try:
        if not notified:
            child.send_signal(signal.CTRL_BREAK_EVENT if os.name == 'nt' else signal.SIGINT)
        return child.wait(timeout=timeout)
    except (OSError, subprocess.TimeoutExpired, KeyboardInterrupt):
        child.kill()
        return child.wait(timeout=5)


def launch(args, *, env=None, deadline=None, observer=None):
    return launch_command(serve_command(args), env=env, deadline=deadline, observer=observer)


@contextmanager
def launch_command(cmd, *, env=None, deadline=None, observer=None):
    """Run an isolated local benchmark using an already composed serve command."""
    check_benchmark_host()
    token = secrets.token_hex(24)
    flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == 'nt' else 0
    started = time.perf_counter()
    child = subprocess.Popen(cmd, stderr=subprocess.PIPE, encoding='utf-8', errors='replace',
                             env={**(os.environ if env is None else env), 'AE_API_KEY': token}, creationflags=flags)
    watchdog = reader = None
    try:
        if deadline is not None:
            # Bound startup as well as generation. Only this isolated child is ours.
            watchdog = Timer(max(0., deadline - time.monotonic()), child.terminate)
            watchdog.start()
        if observer:
            observer.attach(child)
        plan = None
        for line in child.stderr:
            if not line.startswith('{'):
                if not observer:
                    print(line.rstrip())
                continue
            record = json.loads(line)
            if 'listening' in record:
                break
            if 'ae_load' not in record:
                plan = record
        else:
            raise RuntimeError(f"ae exited before listening ({child.wait()})")

        def drain():
            for line in child.stderr:
                if not observer:
                    print(line.rstrip())

        reader = Thread(target=drain, daemon=True)
        reader.start()
        yield LocalService(record['port'], token, time.perf_counter() - started, plan)
    finally:
        if watchdog:
            watchdog.cancel()
        stop_service(child, timeout=12 if deadline is None else max(0., min(5., deadline - time.monotonic())))
        if reader:
            reader.join(timeout=1)
        child.stderr.close()
