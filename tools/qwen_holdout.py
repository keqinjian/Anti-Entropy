"""Frozen Qwen4 xhigh holdout. Generate with the CPU 'tokens' runner, score cold replays."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path
import random
import subprocess

if __package__:
    from .workflow_bench import source
    from .workload_source import revision
else:
    from workflow_bench import source
    from workload_source import revision


SNAPSHOT = 'e55a14194ab266d5272a12c4330fd4229357b38f'
LIMIT = 6144
WINDOW = 4096  # Fixed by tests/qwen_holdout.cpp


def dumps(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':'))


def questions(rev=None):
    rng = random.Random(26042871)
    # Source files are complete inputs. Every generated line participates
    # in a query, filter, join, or reconstruction of a system state.
    yield 'closures', 'python', """阅读 Python 3。返回打印的数组。
def make():
    v = []
    for i in range(4):
        v.append(lambda a=i: a * 10 + i)
    return v
fs = make()
print([fs[2](), fs[0](7), fs[-1](), sum(f() for f in fs)])
""", [23, 73, 33, 72]

    yield 'slices', 'cxx', """标准 C++20，d 与 a 共用底层存储。按顺序返回最终的 a 数组。
int a[] = {6,1,4,3,2,5};
auto d = std::span(a).subspan(1,4);
std::rotate(d.begin(),d.begin()+1,d.end());
for(int i=0;i<4;++i) d[i] += a[i];
std::reverse(a+2,a+6);""", [6, 10, 5, 16, 15, 13]

    orders = [''.join(p) for p in permutations('ABCDEF')
              if p.index('A') < p.index('B') < p.index('E') and
              p.index('C') + 2 == p.index('F') and p.index('D') not in (0, 5)
              and abs(p.index('B') - p.index('D')) != 1]
    yield 'lineup', 'logic', """六个工序 ABCDEF 各排一次。A 早于 B，B 早于 E；
C 在 F 前且中间恰有一道工序；D 既不在首尾，也不与 B 相邻。
返回 [方案总数, 字典序最小方案, 字典序最大方案]，每个方案为六个字母无分隔。""", [
        len(orders), min(orders), max(orders)]

    yield 'rounding', 'arithmetic', """把 71 个名额按甲乙丙丁的权重 [31,24,17,8] 比例分摊。
先对各自配额向下取整，再按小数部分从大到小分剩余名额，每个单位至多补一个，同分按甲乙丙丁顺序。
给出最终整数数组，按甲乙丙丁排列。""", [28, 21, 15, 7]

    yield 'filters', 'tool', """把下面的检索意图编译成一个 JSON 工具调用对象。
工具只有 search，参数固定有 project (字符串)、tags (去重按 ASCII 排序的字符串数组)、
max_age_hours (整数)、archived (布尔)。调用形如 {"name":"工具名","arguments":{...}}。
查找项目 luna 过去两天半内未归档的记录，同时匹配标记 z-2、a-9、z-2、A-5。
不允许附带任何其它字段。""", dict(name='search', arguments=dict(
        project='luna', tags=['A-5', 'a-9', 'z-2'], max_age_hours=60, archived=False))

    yield 'rows', 'cxx', source('src/model/container.cpp', rev) + """
将上面 GGUF 读取器用于算容量。类型 ID 为 14、23、143 的三个张量，尺寸都为 [512,7]。
依次返回它们各自的纯数据字节数，再补上类型 14、尺寸 [128,2] 是否通过行分块检查的布尔值。
返回四元素数组。""", [210*14, 136*14, 28*28, False]

    yield 'vision', 'cxx', source('src/model/qwen_vision.cpp', rev) + """
Windows 下 read_rows 读取一个合法文件，nx=7，ny=9，cap=63，float 为 4 字节。
返回 [文件总字节数, rows 元素个数, 保持文件不变把 cap 改成 62 时所抛异常的 what() 字符串]。""", [
        20+63*2048*4, 63*2048, "Image exceeds this server's patch budget."]

    yield 'forecast', 'python', source('tools/bunny_policy.py', rev) + """
只看 forecast 函数。report 初始为
{"history":{"seconds":{"a":14,"b":20}},"runs":[{"profile":"a","seconds":10},{"profile":"c","seconds":26}]}。
第一次 pending=["a","d"]。接着追加一条 run {"profile":"b","seconds":30}，
第二次 pending=["b","d","e"]。返回两次估计的秒数各自乘 10 四舍五入后的整数数组。""", [440, 990]

    yield 'manual', 'docs', source('docs/server.md', rev) + """
按这份手册检查 Qwen4 配置。返回数组 [关闭在途前缀共享但保留历史的单个命令行参数,
在途共享要求的最小窗口行数, 单主卡负担 40 层时文档明确举例可容纳循环状态的预填缓冲行数,
预填辅助最多可用的 CUDA 卡总数, shared_prefix_tokens 是否已经包含在 cached_tokens 中]。
依次为字符串、三个整数和一个布尔值。""", ['--no-prefix-share', 128, 2048, 4, True]

    runs = []
    for i in range(72):
        host = rng.choice('ABCD')
        phases = [rng.randint(6, 48), rng.randint(41, 220), rng.randint(2, 45)]
        runs.append(dict(id=f'K{i:03}', node=host, t=phases, ok=rng.random() > .22))
    fastest = sorted((sum(r['t']), r['id']) for r in runs if r['node'] == 'C' and r['ok'])
    yield 'dispatch', 'telemetry', '\n'.join(map(dumps, runs)) + """
上面是流水线记录，t 三段串行，单位毫秒。只取 node 为 C 且 ok 为真的请求。
返回 [合格请求总数, 最短总时长的 id, 该总时长毫秒数]，同分取字典序小的 id。""", [
        len(fastest), fastest[0][1], fastest[0][0]]

    depots = {f'L{i:03}': rng.randrange(1000, 9999) for i in range(95)}
    visits = list(depots)
    rng.shuffle(visits)
    pages = [f'仓位 {k} 对应物资 {v}，以件计。' for k,v in depots.items()]
    pages += [f'出库单 D{i:03} 从仓位 {k} 提取 {rng.randrange(1,100)} 件。' for i,k in enumerate(visits)]
    take = [74, 2, 39, 63]
    yield 'orders', 'join', '\n'.join(pages) + """
按 D074、D002、D039、D063 依次返回各单对应的物资编号，只要四个整数，别返回数量。""", [
        depots[visits[i]] for i in take]

    events = []
    for i in range(231):
        start = 19*i + rng.randint(1, 18)
        finish = start + rng.randint(2, 98)
        events.append((start, f'worker-{i%11} run=job{i:03} accepted'))
        events.append((finish, f'worker-{i%11} run=job{i:03} completed'))
    log = '\n'.join(f't={t:05}ms {msg}' for t,msg in sorted(events))
    yield 'timeline', 'telemetry', log + """
按 job007、job108、job227 的次序返回三笔记录各自 completed 减 accepted 的整数毫秒数数组。
时间戳是十进制，worker 可以同时执行多个任务。""", [
        events[2*i+1][0] - events[2*i][0] for i in (7,108,227)]

    tickets = []
    for i in range(379):
        lane = rng.choice(['西班', '中班', '甲班', '东班'])
        phase = rng.choice(['待修', '完工', '复核', '撤销'])
        zone = rng.randrange(1, 13)
        code = rng.randrange(10000, 99999)
        tickets.append((lane, phase, zone, code))
    book = '\n'.join(f'派工单{i:03}　{zone}号园区，{lane}接办，状态为{phase}。交接凭条{code}，'
                     f'工时{rng.randrange(2,12)}小时。' for i,(lane,phase,zone,code) in enumerate(tickets))
    yield 'checklist', 'records', book + """
按派工单 013、157、303 的次序取档，若状态为撤销则返回 null，否则取该单的交接凭条（整数）。
按原顺序返回三项组成的数组。""", [None if tickets[i][1]=='撤销' else tickets[i][3] for i in (13,157,303)]

    logs = []
    rng = random.Random(300011)
    for i in range(61):
        k = f'T{i:03}'
        x = rng.randrange(1, 400)
        logs.append((k, x, rng.randrange(0, x+1), rng.randrange(0, 2)))
    tool = [dict(ticket=k, boxes=x, cancelled=drop, rush=bool(r)) for k,x,drop,r in logs]
    yield 'shipment', 'tool', dumps(tool) + """
这是查询工具返回的发货单。依次处理 T033、T005、T057、T012，调用一个 dispatch 工具，参数对象仅有
items 字段，内含按上述顺序的对象数组，每项仅含 ticket（字符串）和 count（boxes 减 cancelled 的整数），
如 rush 为 false 则跳过该单。只返回参数对象。""", dict(items=[
        dict(ticket=logs[i][0], count=logs[i][1]-logs[i][2]) for i in (33,5,57,12) if logs[i][3]])


DOCUMENTS = (
    'src/flash/kernels.cu', 'src/codec/dense.cu', 'src/backends/gdn.cu',
    'src/flash/layers.cpp', 'src/bonsai/engine.cpp', 'src/model/qwen_text.cpp',
    'src/codec/ternary.cu', 'tools/bunny_phase.py', 'tools/studio_server.py',
    'tools/bunny_upgrade.py', 'docs/flash.md', 'docs/roadmap.md', 'docs/tuning.md',
    'docs/verification.md', 'tools/README-bunny.md',
)


def ids(path):
    return [int(x) for x in path.read_bytes().split()]


def fingerprint(folder, filenames):
    return {f: sha256((folder/f).read_bytes()).hexdigest() for f in sorted(filenames)}


def prepare(args):
    data = args.data
    data.mkdir(exist_ok=True, parents=True)
    if any(data.iterdir()):
        raise ValueError('Use an empty directory. A frozen set may not be edited in place.')

    def write(name, s):
        (data/name).write_bytes(s.encode())

    rev = args.source_rev
    suffix = '\n最终仅输出答案 JSON 值，不加代码围栏、单位或解释。数字用整数。\n'
    items = [(name, group, text + suffix, answer) for name, group, text, answer in questions(rev)]
    documents = {path: source(path, rev) for path in DOCUMENTS}
    # The native replay maps results by file stem. Separate different inputs
    # even if old result directories are reused. Preserve the frozen M5ag set.
    material = sha256(dumps([items, documents, LIMIT]).encode()).hexdigest()
    prefix = '' if rev == SNAPSHOT else material[:16] + '-'
    tasks = {}
    for name, group, text, answer in items:
        name = prefix + name
        write(name+'.txt', text)
        tasks[name] = dict(family=group, answer=answer, limit=LIMIT)
    sources = {f'{prefix}doc{i:02d}': path for i, path in enumerate(documents)}
    for doc, path in sources.items():
        write(doc+'.txt', documents[path])
    thinking = ''.join(f'{name} {LIMIT}\n' for name in tasks)
    write('thinking', thinking)
    write('tokenize', thinking+''.join(f'{name} 1\n' for name in sources))
    subprocess.run([args.tokenizer, args.weights, 'tokens', data/'tokenize', data], check=True)

    rng = random.Random(28701428)
    targets = {}
    ntokens = 0
    for doc, path in sources.items():
        x = ids(data/(doc+'.ids'))
        # Content only. Exclude the trailing chat template, and do not
        # retokenize the source on either side of the chosen position.
        last = len(x) - 32
        ends = [128, 400, 850, 1500, 2330, 3480, min(last, 6020)]
        if path in ('src/flash/layers.cpp', 'docs/flash.md', 'tools/README-bunny.md'):
            ends.append(min(last, 14200))
        for a, b in zip(ends, ends[1:]):
            n = rng.randrange(a, b)
            name = f'{doc}_{n}'
            write(name+'.ids', ' '.join(map(str, x[:n])))
            targets[name] = x[n]
            ntokens += n
    for name, task in tasks.items():
        task['length'] = len(ids(data/(name+'.ids')))
        assert task['length'] + LIMIT <= 40960
    probe = ''.join(f'{name} 1\n' for name in targets)
    write('probe', probe)
    write('all', thinking+probe)
    write('tasks.json', dumps(tasks))
    write('targets.json', dumps(targets))
    sizes = sorted(t['length'] for t in tasks.values())
    print(len(sizes), 'tasks', sizes, 'total', sum(sizes))
    print(len(targets), 'probes', ntokens, 'tokens')
    assert 150000 <= ntokens <= 220000 and sum(s >= 1024 for s in sizes) > len(sizes)//2
    assert max(sizes) > 12288
    files = fingerprint(data, [p.name for p in data.iterdir()])
    manifest = dict(source=rev or 'local', documents=sources, sha256=files)
    if prefix:
        manifest['material_sha256'] = material
    write('manifest.json', dumps(manifest))
    print('Frozen', sha256((data/'manifest.json').read_bytes()).hexdigest())


# Results contain only hashes, counters and metrics, not generated text.
def read_json(path):
    return json.loads(path.read_bytes())


def paired_interval(rows, family, value):
    """Resample whole groups, retaining within-group weights. Endpoints are one-sided."""
    import numpy as np

    groups = defaultdict(list)
    for r in rows:
        groups[r[family]].append(r[value])
    totals = np.array([(sum(g), len(g)) for g in groups.values()])
    rng = np.random.default_rng(130)
    samples = totals[rng.integers(len(groups), size=(10000, len(groups)))].sum(axis=1)
    lower, upper = np.quantile(samples[:, 0]/samples[:, 1], [.05, .95])
    return dict(groups=len(groups), lower95=float(lower), upper95=float(upper))


def read_distribution(base, name):
    import numpy as np

    path = base/(name+'.bin')
    raw = np.fromfile(path, '<f4')
    if raw.size != 248320 or not np.isfinite(raw).all():
        raise ValueError(f'Incomplete or nonfinite scores: {path}')
    if ids(path.with_suffix('.ids')) != [int(raw.argmax())]:
        raise ValueError(f'Expected one greedy token matching the scores: {path}')
    a = raw.astype(np.float64)
    a -= a.max()
    w = np.exp(a)
    s = w.sum()
    return a-np.log(s), w/s, raw.view('<u4')


def compare(args, name, target):
    a, p, ref = read_distribution(args.strict, name)
    b, q, test = read_distribution(args.candidate, name)
    u, v = int(p.argmax()), int(q.argmax())
    delta = a-b
    doc, size = name.split('_')
    return dict(name=name, document=doc, prefix=int(size), changed_logits=int((ref != test).sum()),
                tv=float(abs(p-q).sum()/2), kl=float((p*delta).sum()), rev=float(-(q*delta).sum()),
                change=int(u != v), gap=float(a[u]-a[v]), max_p=float(p[u]), max_q=float(q[v]),
                nll=float(-a[target]), dnll=float(delta[target]))


def distributions(rows):
    import numpy as np

    tv = [r['tv'] for r in rows]
    out = dict(n=len(rows), flips=sum(r['change'] for r in rows),
               bitwise_changed=sum(r['changed_logits'] > 0 for r in rows),
               changed_logits=sum(r['changed_logits'] for r in rows),
               big=sum(r['gap'] >= 2 for r in rows), gap=max(r['gap'] for r in rows),
               p95=float(np.quantile(tv, .95)), max=max(tv),
               interval=paired_interval(rows, 'document', 'dnll'))
    for metric in ('tv', 'kl', 'rev', 'nll', 'dnll'):
        out[metric] = sum(r[metric] for r in rows)/len(rows)
    return out


def vocabulary(file):
    direct = {*range(33,127), *range(161,173), *range(174,256)}
    table = {i+256: b for i,b in enumerate(sorted(set(range(256))-direct))}
    vocab = read_json(file)
    if [vocab[s] for s in ('<|endoftext|>', '<|im_end|>', '</think>')] != [248044,248046,248069]:
        raise ValueError('Incompatible Qwen4 vocabulary')
    return {i: bytes(table.get(ord(c), ord(c)) for c in s) for s,i in vocab.items()}


def grade(base, name, task, vocab):
    if __package__:
        from .quality_gate import assess
    else:
        from quality_gate import assess

    path = base/(name+'.ids')
    output = ids(path)
    if not 0 < len(output) <= task['limit'] or min(output) < 0 or max(output) >= len(vocab):
        raise ValueError(f'Invalid token sequence: {path}')
    stopped = output[-1] in (248044, 248046)
    if not stopped and len(output) < task['limit']:
        raise ValueError(f'Incomplete run: {path}')
    if not stopped:
        return dict(tokens=len(output), grade='truncated')
    if output.count(248069) != 1:
        return dict(tokens=len(output), grade='bad_boundary')
    final = b''.join(vocab[t] for t in output[output.index(248069)+1:-1])
    row = dict(finish='stop')
    try:
        result = assess(row, dict(content=final.decode()), {}, task['answer'])
    except UnicodeError:
        result = 'invalid_utf8'
    return dict(tokens=len(output), grade=result, repeat=row.get('repeat_suspected', False),
                answer_hash=sha256(final).hexdigest())


def judge(args, name, task, vocab):
    ref = grade(args.strict, name, task, vocab)
    alt = grade(args.candidate, name, task, vocab)
    return dict(name=name, family=task['family'], length=task['length'], strict=ref, candidate=alt,
                delta=(alt['grade'] == 'pass') - (ref['grade'] == 'pass'))


def tasks_report(rows):
    def counts(key, limit):
        grades = Counter(r[key]['grade'] if r[key]['tokens'] <= limit else 'truncated' for r in rows)
        return dict(score=grades['pass'], grade=dict(grades))

    budgets = {str(lim): {k: counts(k, lim) for k in ('strict', 'candidate')} for lim in (2048,4096,LIMIT)}
    return dict(n=len(rows), budgets=budgets, delta=sum(r['delta'] for r in rows)/len(rows),
                gains=[r['name'] for r in rows if r['delta'] == 1],
                losses=[r['name'] for r in rows if r['delta'] == -1],
                tokens={k: sum(r[k]['tokens'] for r in rows) for k in ('strict', 'candidate')},
                interval=paired_interval(rows, 'family', 'delta'),
                note='Exploratory. Sparse families cannot establish a 2pp non-inferiority margin.')


def score(args):
    data = args.data
    manifest = (data/'manifest.json').read_bytes()
    inputs = json.loads(manifest)
    files = inputs['sha256']
    if fingerprint(data, files) != files:
        raise ValueError('Input differs from the frozen set')
    if args.out.resolve().is_relative_to(data.resolve()):
        raise ValueError('Write results outside the frozen input directory')
    summary = dict(dataset=sha256(manifest).hexdigest(), source=inputs['source'], strict=str(args.strict),
                   candidate=str(args.candidate))
    results = dict(summary=summary)
    if args.group != 'thinking':
        rows = [compare(args, k, t) for k,t in read_json(data/'targets.json').items()]
        results['probe'] = rows
        summary['probe'] = distributions(rows)
        summary['by_prefix'] = {
            f'{lo}-{hi-1}': distributions(part) for lo,hi in ((0,1024),(1024,4096),(4096,40960))
            if (part := [r for r in rows if lo <= r['prefix'] < hi])}
        # Shape strata alone do not prove a specific kernel ran.
        tails = defaultdict(list)
        for row in rows:
            n = row['prefix'] % WINDOW or WINDOW
            group = 'below_1024' if n < 1024 else 'unaligned' if n % 64 else 'aligned'
            tails[group].append(row)
        summary['by_tail'] = {name: distributions(part) for name,part in tails.items()}
    if args.group != 'probe':
        if args.vocab is None:
            raise ValueError('Pass --vocab for task grading')
        vocab = vocabulary(args.vocab)
        rows = [judge(args, k, t, vocab) for k,t in read_json(data/'tasks.json').items()]
        results['thinking'] = rows
        summary['thinking'] = tasks_report(rows)
    args.out.write_bytes(dumps(results).encode())
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.require_bitwise and summary['probe']['bitwise_changed']:
        raise SystemExit(2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='mode', required=True)
    generate = sub.add_parser('prepare')
    generate.add_argument('data', type=Path)
    generate.add_argument('--tokenizer', type=Path, required=True)
    generate.add_argument('--weights', type=Path, required=True)
    generate.add_argument('--source-rev', type=revision,
                          help='Freeze local files by default. Use e55a141 to replay the historical dataset.')
    generate.set_defaults(run=prepare)
    pair = sub.add_parser('score')
    pair.add_argument('data', type=Path)
    pair.add_argument('strict', type=Path)
    pair.add_argument('candidate', type=Path)
    pair.add_argument('--group', choices=('all', 'probe', 'thinking'), default='all')
    pair.add_argument('--require-bitwise', action='store_true',
                      help='Exit 2 on any changed FP32 logit, even with identical probabilities')
    pair.add_argument('--vocab', type=Path, help='Qwen4 vocab.json, required for task grading')
    pair.add_argument('--out', type=Path, required=True)
    pair.set_defaults(run=score)
    args = parser.parse_args()
    if args.mode == 'score' and args.require_bitwise and args.group == 'thinking':
        pair.error('--require-bitwise needs distribution probes')
    args.run(args)


if __name__ == '__main__':
    main()
