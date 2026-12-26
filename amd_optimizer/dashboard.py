"""Render a self-contained report for one kernel suite or a matched CUDA/ROCm pair."""

import argparse
import json
import math
import re
from pathlib import Path

from .report import STYLE, _cell, _check_measurements, _table, _text

SCOPES = {"down": "下投影", "block": "SwiGLU 前馈块", "attention": "分组查询注意力"}
SCOPES_V3 = {**SCOPES, "softmax": "末维 Softmax"}
BASELINES = ("native", "compile")
LABELS = {
    "native": "PyTorch 原生",
    "compile": "torch.compile",
    "triton": "Triton",
    "fused": "融合归一化",
    "pair": "投影组合",
    "combined": "投影组合 + 融合归一化",
}
EXTRA_STYLE = """
section,header,td{overflow-wrap:anywhere}
.stats{display:flex;gap:14px;flex-wrap:wrap;margin:22px 0}
.stats div{flex:1 1 130px;padding:12px 16px;background:#f1f6f8;border-radius:10px}
.stats b{display:block;font-size:25px;color:#152b3b}
.stats span,small{color:#486272;font-size:13px}small{display:block}
.loss{color:#984218}.same{color:#486272}.missing{color:#984218;font-size:13px}
details{border-top:1px solid #dee7eb;padding-top:14px}summary:focus-visible{outline:3px solid #008276}
@media(max-width:840px){
td{padding-left:43%;position:relative}td:before{position:absolute;left:0;max-width:42%;text-align:left}
.track{margin-left:0}.stats{gap:7px}.stats div{flex-basis:43%}
}
"""


def _methods(scope):
    return BASELINES + (("fused", "pair", "combined") if scope == "block" else ("triton",))


def _validate_protocol(p):
    fields = ("width", "inner", "heads", "kv_heads", "context", "repeats", "rounds", "budget")
    rows = p["rows"]
    if (
        type(p["version"]) is not int
        or p["version"] not in (2, 3)
        or p["dtype"] not in ("fp16", "bf16")
        or type(p["graph"]) is not bool
        or type(p["seed"]) is not int
        or type(p["min_gain"]) not in (int, float)
        or not 0 <= p["min_gain"] < 1
        or not isinstance(rows, list)
        or not rows
        or any(type(r) is not int or r < 1 for r in rows)
        or len(set(rows)) != len(rows)
        or any(type(p[k]) is not int or p[k] < 1 for k in fields)
        or p["width"] > 16384
        or p["heads"] % p["kv_heads"]
        or type(p["head_dim"]) is not int
        or p["head_dim"] not in (16, 32, 64, 128)
    ):
        raise ValueError("Invalid kernel suite protocol")


def _index(run):
    if run["mode"] != "kernel_suite" or run["device"]["backend"] not in ("cuda", "rocm"):
        raise ValueError("Expected a CUDA or ROCm kernel suite")
    p = run["protocol"]
    _validate_protocol(p)
    scopes = SCOPES_V3 if p["version"] == 3 else SCOPES
    keys = [(scope, count) for scope in scopes for count in p["rows"]]
    pending = set(keys)
    cases = {}
    for case in run["cases"]:
        key = case["scope"], case["rows"]
        digest = case["input_sha256"]
        if (
            type(key[1]) is not int
            or key not in pending
            or not isinstance(digest, str)
            or not re.fullmatch("[0-9a-f]{64}", digest)
        ):
            raise ValueError("Invalid or duplicate workload, row count or SHA256")
        pending.remove(key)
        names = _methods(key[0])
        if case["selected"] not in names:
            raise ValueError("Unknown selected method")
        if not isinstance(case["history"], dict) or not isinstance(case["configs"], dict):
            raise ValueError("Expected configuration and history objects")
        for stage in ("calibration", "measurements"):
            entries = case[stage]
            if not isinstance(entries, dict) or entries.keys() - set(names):
                raise ValueError(f"Invalid {stage} methods")
            if any(
                not isinstance(r, dict) or type(r.get("valid")) is not bool
                for r in entries.values()
            ):
                raise ValueError(f"Invalid {stage} validity flag")
            _check_measurements({"measurements": entries}, p["rounds"])
        cases[key] = {**case, "_selection_problem": _audit_selection(case, p)}
    if pending:
        raise ValueError(f"Incomplete kernel suite, missing {sorted(pending)}")
    return {key: cases[key] for key in keys}


def _problem(record, p):
    if record is None:
        return "缺测"
    if not record["valid"]:
        return record.get("reason") or "未通过校验"
    # Independently check reported numerical bounds even if the producer marked a trial valid.
    limit = 0.002 if p["dtype"] == "fp16" else 0.016
    for field, upper in (("relative_l2", limit), ("peak_ratio", 2 * limit), ("max_abs", math.inf)):
        if field not in record:
            return f"缺少误差记录 {field}"
        value = record[field]
        if type(value) not in (float, int) or not math.isfinite(value) or not 0 <= value <= upper:
            return "误差超限或无效"
    return None


def _audit_selection(case, p):
    """Replay projections.choose using calibration evidence only, without importing torch."""
    calibration = case["calibration"]
    if _problem(calibration.get("native"), p):
        return "原生实现缺少有效校准"
    if _problem(calibration.get(case["selected"]), p):
        return "选中方案缺少有效校准"
    if case["measurements"].keys() - calibration.keys():
        return "部分留出实现缺少校准记录"
    times = {}
    # Use the suite's method order to break ties, regardless of JSON key ordering.
    for name in _methods(case["scope"]):
        record = calibration.get(name)
        if record is None or not record["valid"]:
            continue
        if _problem(record, p):
            return "校准记录中的误差证据不完整或超限"
        times[name] = record["median_us"]
    best = min(times, key=times.get)
    expected = best if times[best] < times["native"] * (1 - p["min_gain"]) else "native"
    if expected != case["selected"]:
        raise ValueError(
            f"{case['scope']} rows={case['rows']}: selected method disagrees with calibration "
            f"and min_gain (expected {expected})"
        )
    return None


def _time(case, name, p):
    record = case["measurements"].get(name)
    return None if _problem(record, p) else record["median_us"]


def _selected(case, p):
    name = case["selected"]
    if case["_selection_problem"]:
        return LABELS[name], None
    return LABELS[name], _time(case, name, p)


def _best(case, p):
    pairs = [(_time(case, name, p), LABELS[name]) for name in BASELINES]
    time, name = min((pair for pair in pairs if pair[0] is not None), default=(None, "—"))
    return name, time


def _load(scope, rows):
    if scope == "attention":
        return "解码注意力" if rows == 1 else "预填充注意力"
    return SCOPES_V3[scope]


def _ratio(left, right):
    if left is None or right is None:
        return "—"
    style = "same" if left == right else "loss" if left < right else "gain"
    return f'<strong class="{style}">{left / right:.3f}×</strong>'


def _summary(cases, p, other=None):
    paired = other is not None
    labels = (
        ["CUDA 方案", "CUDA μs", "ROCm 方案", "ROCm μs", "CUDA / ROCm"]
        if paired
        else ["最快基线", "基线 μs", "校准选择", "选中 μs", "基线 / 选中"]
    )
    rows = []
    comparable = faster = slower = 0
    for key, case in cases.items():
        a, left = _selected(case, p) if paired else _best(case, p)
        b, right = _selected(other[key] if paired else case, p)
        scale = max(left or 0, right or 0)
        if left is not None and right is not None:
            comparable += 1
            faster += right < left
            slower += right > left
        rows.append(
            [
                _load(*key),
                f"{key[1]:,}",
                a,
                _cell(left, scale),
                b,
                _cell(right, scale, True),
                _ratio(left, right),
            ]
        )
    subject = "ROCm" if paired else "所选方案"
    cards = [
        ("可比较", f"{comparable} / {len(cases)}"),
        (subject + "更快", faster),
        (subject + "更慢", slower),
        ("延迟相同", comparable - faster - slower),
    ]
    stats = "".join(f"<div><span>{title}</span><b>{value}</b></div>" for title, value in cards)
    return f'<div class="stats">{stats}</div>' + _table(["负载", "行数", *labels], rows)


def _diagnostics(cases, scope, p):
    rows, notes = [], []
    for (kind, count), case in cases.items():
        if scope != kind:
            continue
        config = " · ".join(f"{_text(k)} = {_text(v or '—')}" for k, v in case["configs"].items())
        pair = case["history"].get("pair", {}).get("selected")
        if pair:
            config += f" · 投影组合实际选择 {_text(pair)}"
        notes.append(f"<p>{count:,} 行 · {config or '未记录配置'}</p>")
        if case["_selection_problem"]:
            notes.append(
                f'<p class="missing">{_text(case["_selection_problem"])}，本行不计算倍率。</p>'
            )
        for name in _methods(scope):
            fields = []
            for stage in ("calibration", "measurements"):
                record = case[stage].get(name)
                problem = _problem(record, p)
                fields.append(
                    f'<span class="missing">{_text(problem)}</span>'
                    if problem
                    else f"{record['median_us']:,.3f}"
                )
            selected = "<small>校准选中</small>" if case["selected"] == name else ""
            heldout = case["measurements"].get(name, {})
            errors = []
            for metric in ("relative_l2", "peak_ratio"):
                err = heldout.get(metric)
                errors.append(
                    f"{err:.3g}" if type(err) in (int, float) and math.isfinite(err) else "—"
                )
            rows.append([f"{count:,}", LABELS[name] + selected, *fields, *errors])
    headers = ["行数", "实现", "校准 μs", "留出 μs", "留出相对 L2", "留出峰值误差比"]
    return (
        f"<details><summary>{SCOPES_V3[scope]} · 逐项计时与误差</summary>"
        + _table(headers, rows)
        + "<p>以下是各子算子的调优结果，最终选择见上表。</p>"
        + "".join(notes)
        + "</details>"
    )


def _device(device, cases, p):
    backend = "CUDA" if device["backend"] == "cuda" else "ROCm"
    scopes = SCOPES_V3 if p["version"] == 3 else SCOPES
    details = "".join(_diagnostics(cases, scope, p) for scope in scopes)
    return f"""<section><div class="kicker">{backend}　/　单卡结果</div>
    <h2>{_text(device['name'])}</h2>
    <p>{_text(device['arch'])} · Wave {_text(device['wave_size'])}
    · PyTorch {_text(device['torch'])} · Triton {_text(device['triton'])}</p>
    <p>基线取留出输入上 PyTorch 原生和 torch.compile 中有效且更快的实现。
    基线延迟除以选中方案延迟，大于 1 表示所选方案更快。</p>
    {_summary(cases, p)}
    <p>展开查看两阶段结果。融合归一化合并残差加法与 RMSNorm。
    投影组合对上投影与下投影单独调优，再实测组合，允许保留原生实现。</p>
    {details}</section>"""


def render(runs):
    if len(runs) not in (1, 2):
        raise ValueError("Expected one kernel suite or a CUDA/ROCm pair")
    p = runs[0]["protocol"]
    devices = {}
    for run in runs:
        cases = _index(run)
        backend = run["device"]["backend"]
        if backend in devices or p != run["protocol"]:
            raise ValueError("Expected distinct backends and identical protocols")
        devices[backend] = (run["device"], cases)
    comparison = ""
    if len(runs) == 2:
        cuda, rocm = devices["cuda"][1], devices["rocm"][1]
        if any(case["input_sha256"] != rocm[key]["input_sha256"] for key, case in cuda.items()):
            raise ValueError("Input SHA256 mismatch")
        status = "已核对两端的协议、负载、行数与输入摘要。"
        comparison = f"""<section><div class="kicker">CUDA　/　ROCm</div>
        <h2>各自校准后的跨卡对照</h2>
        <p>CUDA · {_text(devices["cuda"][0]["name"])}　/　ROCm · {_text(devices["rocm"][0]["name"])}</p>
        <p>两端独立选择，比较同一留出输入。CUDA 延迟除以 ROCm 延迟，大于 1 表示 ROCm 更快。</p>
        {_summary(cuda, p, rocm)}</section>"""
    elif "cuda" in devices:
        status = "当前仅有 NVIDIA 实测，尚无 AMD 真机结果。"
    else:
        status = "当前仅有 AMD 实测，尚无 NVIDIA 对照。"
    sections = "".join(_device(*devices[b], p) for b in ("cuda", "rocm") if b in devices)
    mode = "图回放" if p["graph"] else "直接调用，可能包含主机提交间隙"
    return f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>推理算子与前馈块 · 留出验证</title><style>{STYLE}{EXTRA_STYLE}</style></head>
    <body><main><header><div class="kicker">AMD OPTIMIZER　/　推理基准 V{p['version']}</div>
    <h1>推理算子与前馈块</h1><p>{status}</p>
    <p>{p['dtype'].upper()} · {mode} · {p['rounds']} 轮，每轮 {p['repeats']} 次
    · 搜索预算 {p['budget']} · 种子 {p['seed']}</p></header>
    <p class="note">先在校准输入上选择方案，候选延迟比原生低超过 {100 * p['min_gain']:.6g}%
    才切换。下表使用独立留出输入，选中方案失效时保留原选择。
    数值为各轮单次平均延迟的中位数（μs），条形仅在同行内比较，越短越快。
    “—” 代表缺测、校准证据不足或校验未通过，不参与计算。计时不含首次编译和调优。</p>
    {comparison}{sections}
    <section><h2>负载与适用范围</h2>
    <p>下投影计算 [行数, {p['inner']}] 与 [{p['width']}, {p['inner']}] 权重转置的矩阵乘积。
    前馈块隐藏宽度 {p['width']}，中间维度 {p['inner']}。{'Softmax 在隐藏宽度维计算。' if p['version'] == 3 else ''}</p>
    <p>注意力有 {p['heads']} 个查询头和 {p['kv_heads']} 个 KV 头，头维度 {p['head_dim']}。
    1 行表示单步解码，KV 长度为 {p['context']}。其余行表示预填充，Q 和 KV 等长。</p>
    <p>这些合成输入只用于测量指定设备上的算子和前馈块。共享设备的负载可能影响结果。
    本页不评估完整模型的吞吐、生成质量或成本。</p></section>
    </main></body></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.out.resolve() in (path.resolve() for path in args.runs):
            raise ValueError("Refusing to overwrite a source report")
        page = render([json.loads(path.read_text(encoding="utf-8")) for path in args.runs])
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(page, encoding="utf-8")
    except (ValueError, KeyError, TypeError, AttributeError, OverflowError, OSError) as exc:
        parser.error(str(exc))
    print(args.out)


if __name__ == "__main__":
    main()
