"""Frozen inputs for the public Qwen4 benchmark. No model content leaves the host."""
import hashlib
import os
from pathlib import Path
import re
import stat
import unicodedata

if __package__:
    from .studio_weights import SHARDS
else:
    from studio_weights import SHARDS


SUITE = "qwen4-code-v1"
QWEN = "qwen4-35b-a3b"
WEIGHTS = "ud-q6-k-xl-85a51187"
WARMUP = "只回答 3+4 的结果。"
MAX_TOKENS = 128
BLOCK = 4 << 20
_CHANGED = "基准期间权重发生变化，请重新预览后再试。"


def _stamp(info):
    # Windows stat and fstat can disagree on whether ctime denotes creation or change.
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def _snapshot(path):
    """Mirror read_model: a directory can load other weights, a numbered file cannot."""
    try:
        directory = path.is_dir()
        folder = path if directory else path.parent
        parts = tuple(folder / name for name, _, _ in SHARDS)
        if directory:
            index = folder / "model.safetensors.index.json"
            inputs = {p for p in folder.iterdir()
                      if (p.suffix.lower() in (".gguf", ".safetensors") or p == index)
                      and p.is_file()}
            if inputs != set(parts):
                raise ValueError("请选择仅含官方两片 Qwen4 权重的目录，或直接选择其中一片 GGUF。")
        elif path not in parts:
            raise ValueError("标准基准需要官方 Qwen4 UD-Q6_K_XL 的两片 GGUF。")
        result = []
        for part, (_, size, _) in zip(parts, SHARDS):
            info = part.stat()
            if not stat.S_ISREG(info.st_mode) or info.st_size != size:
                raise ValueError("Qwen4 分片大小不符，请检查版本或下载进度。")
            result.append((part, part.resolve(strict=True), _stamp(info)))
        return result
    except OSError:
        raise ValueError("无法读取完整的 Qwen4 权重，请检查两片文件及访问权限。") from None


def verify_weights(path, check):
    """Hash both shards in bounded chunks. Call the returned guard again before reporting."""
    check()
    path = Path(path)
    initial = _snapshot(path)

    def recheck():
        if _snapshot(path) != initial:
            raise ValueError(_CHANGED)

    buffer = memoryview(bytearray(BLOCK))
    for (part, _, stamp), (_, _, expected) in zip(initial, SHARDS):
        sha = hashlib.sha256()
        try:
            with part.open("rb", buffering=0) as stream:
                if _stamp(os.fstat(stream.fileno())) != stamp:
                    raise ValueError(_CHANGED)
                while size := stream.readinto(buffer):
                    check()
                    sha.update(buffer[:size])
        except OSError:
            raise ValueError("读取 Qwen4 权重中断，请检查磁盘后重试。") from None
        if sha.hexdigest() != expected:
            raise ValueError("Qwen4 权重 SHA-256 与基准版本不符，请核对两片 GGUF。")
    check()
    recheck()
    return recheck


_REVIEW = """请审查一段仓库收货记录的增量导出代码。财务发现今天东库有一张已过账收货单没有进入对账文件。请找出这张单的单号，解释漏单原因并给出最小修复方案。

这是一个可重复的测试。源库是 SQLite，测试期间数据不变。ticket 是全库唯一的收货单号，posted_at 是当天的本地时间，固定存为 HH:MM 文本。一张收货单只有一条记录。调度器用默认参数运行一次 export，检查点表和输出目录起初为空。所有写入和提交都成功，没有重试。

from dataclasses import dataclass
import csv


@dataclass(frozen=True)
class Page:
    rows: list
    cursor: str


def read_page(db, depot, cursor, limit):
    sql = '''
        SELECT ticket, posted_at, supplier, units
          FROM receipts
         WHERE depot = ?
           AND state = 'posted'
           AND posted_at > ?
         ORDER BY posted_at ASC, ticket ASC
         LIMIT ?
    '''
    rows = db.execute(sql, (depot, cursor, limit)).fetchall()
    return Page(rows, rows[-1][1] if rows else cursor)


def checkpoint(db, depot, cursor):
    with db:
        db.execute('''
            INSERT INTO checkpoints(depot, last_time)
            VALUES (?, ?)
            ON CONFLICT(depot) DO UPDATE SET last_time = excluded.last_time
        ''', (depot, cursor))


def export(db, folder, depot="east", page_size=4):
    saved = db.execute(
        "SELECT last_time FROM checkpoints WHERE depot = ?", (depot,)
    ).fetchone()
    cursor = saved[0] if saved else "00:00"
    count = 0
    with (folder / "daily.csv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["ticket", "posted_at", "supplier", "units"])
        while True:
            page = read_page(db, depot, cursor, page_size)
            if not page.rows:
                break
            writer.writerows(page.rows)
            out.flush()
            count += len(page.rows)
            cursor = page.cursor
            checkpoint(db, depot, cursor)
    return count

receipts 表的完整快照如下，首行是列名。
ticket,posted_at,depot,state,supplier,units
RX-840,09:00,east,posted,Cedar,12
RX-247,09:01,east,posted,Hill,65
RX-602,09:01,west,posted,Hill,16
RX-338,09:02,east,posted,Lake,42
RX-153,09:03,east,draft,Mill,90
RX-519,09:04,east,posted,Hill,11
RX-724,09:04,east,posted,Cedar,24
RX-806,09:04,west,posted,Mill,35
RX-918,09:06,east,posted,Mill,37
RX-134,09:07,east,posted,Lake,18
RX-420,09:08,east,posted,Cedar,14
RX-117,09:10,east,posted,Hill,51
RX-333,09:10,east,void,Lake,18
RX-729,09:11,east,posted,Hill,82
RX-675,09:12,east,posted,Mill,17
RX-119,09:13,east,posted,Cedar,33

实际生成的 daily.csv 逐页核对清单（只列 ticket）：
第 1 页  RX-840  RX-247  RX-338  RX-519
第 2 页  RX-918  RX-134  RX-420  RX-117
第 3 页  RX-729  RX-675  RX-119

请将清单与快照中所有 east 且 posted 的单号逐项对照，已出现在清单中的单号不能算作漏单。
首行只写漏掉的完整单号，保留连字符。第二行起用中文说明分页边界上发生了什么，建议如何修改筛选条件和检查点。限 100 字。"""


_EXTRACT = """你在整理市政设施普查的交接日报。要填的格子是「桥东片区 / 井盖 / 批次 QD-17 / 截至 17:30 的正式入库条数」。请按下列当日原始材料核实这个数字。材料由现场、平台和验收组三方提供，各自有自己的流水号。

交接口径
1. 现场的提交包可能含重复点位，平台每次导入都会写一张回执。候选库和正式库分开。平台显示“完成”只表示这个作业跑完了。
2. 正式生效取决于验收组签发的放行单。用截止时间以内最后一张有效放行单指定的作业号，在平台回执里取“写入”列。放行单撤销后回到上一张有效单。补丁包单独验收，不合并到主批次。
3. 数量按快照记账。每张平台回执里的写入条数已经扣除了重复记录和校验退回项，不需要再扣一次。正式库的历史累计行数不填进这个格子。
4. 各时间均为同一天的本地时间。值班群里有提前发送的草稿，最终以放行登记簿为准。日报时点之后补签的单子留给晚班。

材料一　现场交付清单
提交时间  片区    对象      批次       包号     上报条数   说明
08:05    桥东    井盖      QD-16      B040      6130     昨日返工
08:20    桥西    井盖      QX-17      B041      8400     主包
08:32    桥东    井盖      QD-17      B042      7926     主包初版
09:04    桥东    路灯      QD-17      B043      2288     主包
09:20    北港    井盖      BG-09      B044      4140     主包
10:36    桥东    井盖      QD-17      B045      7908     坐标修订
11:52    桥东    井盖      QD-17-P    B046        84     补丁
13:17    桥西    路牌      QX-18      B047      1064     主包
14:08    桥东    井盖      QD-17      B048      7892     复核后全量
14:27    桥东    井盖      QD-18      B049      4980     北段主包
15:45    桥东    路灯      QD-17      B050      2290     灯杆位置修正
16:23    桥东    井盖      QD-17      B051      7897     补录五个点
16:41    北港    路灯      BG-09      B052      3382     主包
17:08    桥东    井盖      QD-17      B053      7901     当日最后一次全量

材料二　平台回执导出
作业号 完成时间 包号  目标库  读取  重复  退回  写入  状态
J301 08:18 B040 正式 6130  16   8  6106 完成
J302 08:40 B041 正式 8400  11   3  8386 完成
J303 08:56 B042 候选 7926  22  31  7873 完成
J304 09:15 B043 正式 2288   7   0  2281 完成
J305 09:48 B042 正式 7926  22  44  7860 完成
J306 10:05 B044 正式 4140   5   6  4129 完成
J307 11:03 B045 正式 7908  28  33  7847 完成
J308 12:07 B046 正式   84   2   0    82 完成
J309 13:41 B047 正式 1064   0   2  1062 完成
J310 14:20 B048 候选 7892  29  13  7850 完成
J311 14:49 B049 正式 4980  21  12  4947 完成
J312 15:02 B048 正式 7892  29  37  7826 完成
J313 16:03 B050 正式 2290   3   3  2284 完成
J314 16:47 B051 正式 7897  29  37  7831 完成
J315 16:58 B052 正式 3382   4   1  3377 完成
J316 17:21 B053 正式 7901  30  36  7835 完成

材料三　验收组放行登记簿摘录，按登记时间排列
09:11 签发 F61，放行 J302，桥西井盖主包。
09:52 签发 F62，放行 J304，桥东路灯主包。
10:13 签发 F63，放行 J305，桥东井盖初版，下次验收替换。
11:24 签发 F64，放行 J307，桥东井盖修订包。
12:20 签发 F65，放行 J308，补丁单独交付给养护队。
13:55 签发 F66，放行 J309，桥西路牌。
15:11 签发 F67，放行 J311，桥东北段井盖。
15:26 签发 F68，放行 J312，桥东井盖复核全量，替换 F64。
16:13 签发 F69，放行 J313，桥东路灯修订包。
16:59 签发 F70，放行 J314，桥东井盖补录全量，替换 F68。
17:12 撤销 F70，原因是新增点位未附原始照片，退回上一有效版本。
17:25 签发 F71，放行 J315，北港路灯。
17:38 签发 F72，放行 J316，补齐材料后验收通过。

材料四　值班群摘录
平台值班 17:23　我把作业 J316 的写入数 7835 放到日报草稿了，等验收签字。原始照片已上传。
现场负责人 17:27　注意桥东井盖的补丁还单列了 82 条，交给养护队的清单上有。桥东路灯用下午的版本。
验收员 17:29　今天两班交接仍按 17:30 截止。补录包撤销记录已经同步，下一次签发时间看登记簿。

请给出截至 17:30 桥东井盖主批次 QD-17 应填的正式入库条数。首行只写一个十进制整数，不加单位或千位分隔符。第二行起用中文列出有效放行单号、作业号和排除其他版本的理由，限 100 字。"""


def tasks():
    return [(_REVIEW, "RX-724"), (_EXTRACT, "7826")]


def passed(reply_text, expected):
    """Score only the requested first-line answer, not numbers cited in the explanation."""
    first = unicodedata.normalize("NFKC", reply_text.strip().partition("\n")[0]).strip()
    first = re.sub(r"^(?:答案|单号|漏单|入库条数)\s*:\s*", "", first)
    return first.strip(" *`。").upper() == expected
