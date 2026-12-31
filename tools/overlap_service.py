"""Exercise real mixed-duration SSE calls on a fresh local ae serve process."""
import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

from compare_engines import identity
from local_service import launch, report_devices


def check(condition, reason):
    if not condition:
        raise RuntimeError(reason)


class Stream:
    """Wall timestamps are taken at the client, including admission and prefill."""

    def __init__(self, name, prompt, expected=None):
        self.name, self.prompt, self.expected = name, prompt, expected
        self.writer = expected is None
        self.headers, self.visible = Event(), Event()
        self.times = []
        self.text, self.done, self.usage = '', None, None

    def run(self, server):
        if self.writer:
            path = 'responses'
            body = dict(input=self.prompt, max_output_tokens=1024, stream=True,
                        reasoning={'effort': 'off'})
        else:
            path = 'chat/completions'
            body = dict(messages=[dict(role='user', content=self.prompt)], max_tokens=24,
                        stream=True, stream_options={'include_usage': True}, reasoning_effort='off')
        self.start = time.perf_counter()
        with server.response(path, body) as reply:
            self.id = reply.getheader('X-Request-Id')
            check(self.id, 'missing request id')
            self.headers.set()
            for raw in reply:
                if not raw.startswith(b'data: '):
                    continue
                if raw.strip() == b'data: [DONE]':
                    self.done = 'done'
                    break
                event = json.loads(raw[6:])
                if event.get('type') == 'error' or 'error' in event:
                    raise RuntimeError(f'{self.name}: {event}')
                text = ''
                if self.writer:
                    if event['type'] == 'response.output_text.delta':
                        text = event['delta']
                    elif event['type'] in ('response.cancelled', 'response.completed', 'response.incomplete'):
                        self.done = event['response']['status']
                        self.usage = event['response']['usage']
                else:
                    check(event['id'] == self.id, 'SSE crossed request ids')
                    if event['choices']:
                        text = event['choices'][0]['delta'].get('content') or ''
                    if event.get('usage'):
                        self.usage = event['usage']
                if text:
                    self.text += text
                    self.times.append(time.perf_counter())
                    if self.text.strip() and not self.visible.is_set():
                        self.first = self.times[-1]
                        self.visible.set()
        self.end = time.perf_counter()
        check(self.visible.is_set(), f'{self.name}: no visible text')

    def wait(self, event):
        deadline = time.perf_counter() + 300
        while not event.wait(0.05):
            if self.future.done():
                self.future.result()
                raise RuntimeError(f'{self.name} closed early')
            check(time.perf_counter() < deadline, f'{self.name} stalled')

    def metrics(self, origin):
        return dict(name=self.name, id=self.id, sent_ms=round(1000 * (self.start-origin), 1),
                    prompt_sha256=hashlib.sha256(self.prompt.encode()).hexdigest(),
                    output_sha256=hashlib.sha256(self.text.encode()).hexdigest(),
                    first_ms=round(1000 * (self.first-self.start), 1),
                    elapsed_ms=round(1000 * (self.end-self.start), 1), status=self.done)


def exercise(args, service):
    slots = args.parallel
    check(service.call('stats')['parallel'] == slots, 'unexpected concurrency limit')
    writer = Stream('writer', '请写一篇长篇中文科幻小说，主题是星际探险，至少写三千字，直接开始第一章。')
    prefix = ''.join(f'{i:04} task alpha is complete.\n' for i in range(args.context // 15))
    archive = Stream('archive', '以下是归档记录。\n' + prefix +
                     '记录到此结束。请只回答数字：100减去7等于多少？', '93')
    questions = [(19, 23), (21, 15), (34, 37), (46, 14), (52, 13), (58, 24)]
    probes = [Stream(f'short{i}', f'只回答数字：{a}加{b}等于几？', str(a+b))
              for i, (a, b) in enumerate(questions[:slots-2], 1)]
    follow = Stream('after_cancel', '请只给出一个数字作为答案：20乘以4是多少？', '80')
    streams = [writer, archive, *probes, follow]
    with ThreadPoolExecutor(slots + 1) as pool:
        def start(stream):
            stream.future = pool.submit(stream.run, service)

        start(writer)
        writer.wait(writer.visible)
        start(archive)
        archive.wait(archive.headers)
        # Leave a real prefill window before admitting short work.
        time.sleep(0.1)
        for probe in probes:
            start(probe)
        peak = 0
        deadline = time.perf_counter() + 3
        while time.perf_counter() < deadline:
            peak = max(peak, service.call('stats')['active'])
            if len(writer.times) >= 800:  # Keep a live cancellation target even at very high speed.
                break
            time.sleep(0.02)
        cancelled = time.perf_counter()
        service.call(f'responses/{writer.id}/cancel', {}, 202)
        start(follow)
        for stream in streams:
            stream.future.result()

    ledger, totals = service.call('requests'), service.call('stats')
    records = {r['id']: r for r in ledger['recent']}
    check(not ledger['requests'] and not totals['active'] and not totals['queued'], 'requests left behind')
    check(len(records) == len(streams) and totals['completed'] == slots and
          totals['cancelled'] == 1 and not totals['failed'], 'unexpected completion counts')
    check('task alpha' not in str(ledger) and '星际探险' not in str(ledger), 'prompt leaked to metrics')
    for stream in streams:
        row = records[stream.id]
        check(stream.usage and stream.usage['total_tokens'] == row['input_tokens'] + row['output_tokens'],
              f'{stream.name}: usage mismatch')
        if stream.writer:
            check(stream.done == row['reason'] == 'cancelled', 'writer was not cancelled')
        else:
            check(stream.done == 'done' and row['reason'] == 'stop' and stream.text.strip() == stream.expected,
                  f'{stream.name}: expected {stream.expected}, got {stream.text[:80]!r}')
    for key in ('input_tokens', 'cached_tokens', 'output_tokens', 'reasoning_tokens'):
        check(totals[key] == sum(row[key] for row in records.values()), f'{key} mismatch')
    # Include both boundaries, even if not a single delta arrived between them.
    stop = min(archive.first, cancelled, writer.end)
    visible = [archive.start, *(t for t in writer.times if archive.start < t < stop), stop]
    gaps = sorted(1000*(b-a) for a, b in zip(visible, visible[1:]) if b > a)
    summary = dict(peak_active=peak, archive_tokens=records[archive.id]['input_tokens'],
                   short_first_ms=[round(1000*(s.first-s.start), 1) for s in probes],
                   short_before_archive=sum(s.first < archive.first for s in probes),
                   archive_first_ms=round(1000*(archive.first-archive.start), 1),
                   writer_decode_tps=records[writer.id]['decode_tps'],
                   writer_gap_p95_ms=round(gaps[int((len(gaps)-1)*0.95)], 1) if gaps else None,
                   writer_gap_max_ms=round(gaps[-1], 1) if gaps else None,
                   writer_deltas_during_prefill=sum(archive.start < t < archive.first for t in writer.times),
                   cancel_to_done_ms=round(1000*(writer.end-cancelled), 1))
    return dict(startup_s=service.startup, plan=service.plan, context=args.context, options=args.options,
                summary=summary, totals=totals, clients=[s.metrics(writer.start) for s in streams],
                records=list(records.values())[::-1])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument('--ae', type=Path, required=True)
    p.add_argument('--weights', type=Path, required=True)
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--parallel', type=int, choices=(4, 8), default=4)
    p.add_argument('--context', type=int, default=8192)
    p.add_argument('--out', type=Path)
    args, extra = p.parse_known_args()
    args.options = ['--parallel', str(args.parallel), *extra]
    with launch(args) as server:
        report = exercise(args, server)
    if args.out:
        report.update(ae=identity(args.ae, True), gpu=args.gpu, devices=report_devices(args.ae, server.plan))
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report['summary']))
    print(json.dumps(report['totals']))
