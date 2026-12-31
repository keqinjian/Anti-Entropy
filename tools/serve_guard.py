"""Optional foreground supervisor. One explicit fallback, no proxy or request replay."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading

if __package__:
    from .local_service import check_benchmark_host
else:
    from local_service import check_benchmark_host


def event(name, **fields):
    print(json.dumps(dict(time=datetime.now(timezone.utc).isoformat(), event=name, **fields)), flush=True)


def supervise(builds, port, stop, record=event):
    """Run a candidate and optionally one operator-approved fallback on the same port."""
    for role, cmd in builds:
        if stop.is_set():
            return 0
        if '--gpu' in cmd:
            check_benchmark_host()
        flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == 'nt' else 0
        with subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stderr=subprocess.PIPE,
                              stdout=sys.stderr, encoding='utf-8', errors='replace',
                              creationflags=flags, start_new_session=os.name != 'nt') as child:
            ready = threading.Event()
            record('starting', role=role, pid=child.pid, port=port)

            def report():
                for line in child.stderr:
                    sys.stderr.write(line)
                    if ready.is_set() or not line.startswith('{'):
                        continue
                    try:
                        data = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(data, dict) and data.get('listening') == '127.0.0.1' and data.get('port') == port:
                        ready.set()
                        record('listening', role=role, pid=child.pid, port=port)

            reader = threading.Thread(target=report)
            reader.start()
            while child.poll() is None:
                if stop.wait(.2):
                    child.send_signal(signal.CTRL_BREAK_EVENT if os.name == 'nt' else signal.SIGINT)
                    break
            code = child.wait()
            reader.join()
            record('exited', role=role, pid=child.pid, code=code, ready=ready.is_set())
        if stop.is_set() or code in (0, -signal.SIGINT, 130, 0xc000013a):
            return 0
        # No retry after a rejected plan, invalid arguments or a bind conflict.
        if not ready.is_set() or role != 'candidate':
            return 1
        record('interrupted', requests_replayed=0, cache_restored=False)
    return 1


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument('--ae', required=True, type=Path)
    p.add_argument('--fallback', required=True, type=Path)
    p.add_argument('--weights', required=True, type=Path)
    p.add_argument('--port', type=int, default=8080)
    p.add_argument('options', nargs=argparse.REMAINDER)
    args = p.parse_args()
    if not 1 <= args.port <= 65535 or any(k in args.options for k in ('--port', '--plan')):
        p.error('use a fixed port and supply only serving options after --')
    if not args.ae.is_file() or not args.fallback.is_file() or args.ae.samefile(args.fallback):
        p.error('select two different local builds')
    options = args.options[1:] if args.options[:1] == ['--'] else args.options
    tail = ['serve', args.weights, '--port', str(args.port), *options]
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    if os.name == 'nt':
        signal.signal(signal.SIGBREAK, lambda *_: stop.set())
    sys.exit(supervise([('candidate', [args.ae.resolve(), *tail]),
                        ('fallback', [args.fallback.resolve(), *tail])], args.port, stop))
