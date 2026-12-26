"""Render one GPU run or a matched CUDA/ROCm pair as a self-contained report."""

import argparse
import json
import math
import re
import statistics
from html import escape
from pathlib import Path

SCOPES = {"operator": "残差加法 + RMSNorm", "block": "SwiGLU 前馈块"}
LABELS = {"native": "PyTorch 原生", "compile": "torch.compile", "fused": "Triton 融合"}


def _text(value):
    return escape(str(value))


def _positive(value):
    return type(value) in (float, int) and math.isfinite(value) and value > 0


def _check_measurements(case, rounds):
    for name, result in case["measurements"].items():
        if result["valid"] is not True:
            continue
        samples = result.get("samples_us")
        if (
            not isinstance(samples, list)
            or len(samples) != rounds
            or not all(map(_positive, samples))
        ):
            raise ValueError(f"Expected {rounds} positive finite samples for {name}")
        median = result.get("median_us")
        if not _positive(median) or statistics.median(samples) != median:
            raise ValueError(f"Invalid or inconsistent median for {name}")


def _index(run):
    if run["mode"] != "benchmark" or run["device"]["backend"] not in ("cuda", "rocm"):
        raise ValueError("Expected a CUDA or ROCm benchmark")
    p = run["protocol"]
    rows, inner, rounds = p["rows"], p["inner"], p["rounds"]
    if (
        not isinstance(rows, list)
        or not rows
        or any(type(r) is not int or r < 1 for r in rows)
        or len(rows) != len(set(rows))
        or type(inner) is not int
        or inner < 0
        or type(rounds) is not int
        or rounds < 1
    ):
        raise ValueError("Invalid protocol rows, inner dimension or round count")
    scopes = SCOPES if inner else ("operator",)
    pending = {(scope, r) for scope in scopes for r in rows}
    cases = {}
    for case in run["cases"]:
        key = (case["scope"], case["rows"], case["input_sha256"])
        if (
            type(key[1]) is not int
            or key[:2] not in pending
            or not isinstance(key[2], str)
            or not re.fullmatch("[a-f0-9]{64}", key[2])
        ):
            raise ValueError("Invalid or duplicate scope, rows and input SHA256")
        pending.remove(key[:2])
        _check_measurements(case, rounds)
        cases[key] = case
    if pending:
        raise ValueError(f"Incomplete benchmark, missing cases {sorted(pending)}")
    return cases


def _times(case):
    return {
        name: result["median_us"]
        for name, result in case["measurements"].items()
        if result["valid"] is True
    }


def _ratio(baseline, fused):
    if not baseline or not fused:
        return "—"
    return f"<strong>{baseline / fused:.3f}×</strong>"


def _cell(time, maximum, fused=False):
    if time is None:
        return "—"
    color = "fusion" if fused else "base"
    return (
        f'{time:,.3f}<span class="track" aria-hidden="true">'
        f'<i class="{color}" style="width:{100 * time / maximum:.2f}%"></i></span>'
    )


def _table(headers, rows):
    head = "".join(f'<th scope="col">{_text(h)}</th>' for h in headers)
    body = "".join(
        "<tr>"
        + "".join(
            f'<td data-label="{_text(h)}">{cell}</td>' for h, cell in zip(headers, row, strict=True)
        )
        + "</tr>"
        for row in rows
    )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def _details(run, cases, names):
    body = []
    if run.get("tuning"):
        rows = []
        for entry in run["tuning"]:
            trials = entry["trials"]
            valid = sum(t["valid"] is True for t in trials)
            guided = sum(t.get("strategy") == "gp" for t in trials)
            rows.append(
                [
                    _text(entry["rows"]),
                    _text(entry["available"]),
                    str(len(trials)),
                    str(valid),
                    str(guided),
                    f'{entry["seconds"]:.3f}',
                ]
            )
        reuse = "前馈块复用同一行数的算子配置。" if run["protocol"]["inner"] else ""
        body.append(f"<p>每种行数独立调优。{reuse}</p>")
        body.append(
            _table(["行数", "候选总数", "已尝试", "有效", "高斯过程选取", "调优耗时（秒）"], rows)
        )
    rows = []
    for (scope, count, _), case in cases.items():
        profile = case.get("native_profile", {}).get("top_ops", [])
        top = "—"
        if profile:
            top = _text(profile[0]["op"])
            if "self_us_per_forward" in profile[0]:
                top += f' · {profile[0]["self_us_per_forward"]:.3f} μs'
        errors = []
        for name in names:
            result = case["measurements"].get(name, {})
            error = result.get("relative_l2")
            errors.append(
                f"{error:.3g}" if result.get("valid") is True and error is not None else "—"
            )
        rows.append([SCOPES[scope], f"{count:,}", *errors, top])
    body.append(
        "<p>各实现相对参考输出的 L2 误差。末列为原生实现单独分析时，"
        "每次前向传播中自身 GPU 耗时最高的算子。缺少记录时显示“—”。</p>"
    )
    body.append(_table(["负载", "行数", *(LABELS.get(n, n) for n in names), "原生热点"], rows))
    return "<details><summary>查看调优、误差和热点</summary>" + "".join(body) + "</details>"


def _device(run, cases):
    device = run["device"]
    names = list(LABELS) + sorted(
        {n for c in cases.values() for n in c["measurements"]} - LABELS.keys()
    )
    headers = ["负载", "行数", *(LABELS.get(n, n) for n in names), "基线 / 融合", "融合配置"]
    rows = []
    for (scope, count, _), case in cases.items():
        times = _times(case)
        best = min((v for n, v in times.items() if n != "fused"), default=None)
        cells = [_cell(times.get(n), max(times.values(), default=0), n == "fused") for n in names]
        rows.append(
            [
                SCOPES[scope],
                f"{count:,}",
                *cells,
                _ratio(best, times.get("fused")),
                _text(case.get("config") or "—"),
            ]
        )
    backend = "CUDA" if device["backend"] == "cuda" else "ROCm"
    return f"""<section><div class="kicker">{backend} · GPU 实测</div>
    <h2>{_text(device['name'])}</h2>
    <p>{_text(device['arch'])} · Wave {_text(device['wave_size'])}
     · PyTorch {_text(device['torch'])} · Triton {_text(device['triton'])}</p>
    {_table(headers, rows)}{_details(run, cases, names)}</section>"""


def _comparison(cuda, rocm):
    rows = []
    for key, case in cuda.items():
        times = _times(case)
        best = min(times, key=times.get, default=None)
        nv = times.get(best)
        amd = _times(rocm[key]).get("fused")
        maximum = max(nv or 0, amd or 0)
        rows.append(
            [
                SCOPES[key[0]],
                f"{key[1]:,}",
                _text(LABELS.get(best, best or "—")),
                _cell(nv, maximum),
                _cell(amd, maximum, True),
                _ratio(nv, amd),
            ]
        )
    headers = ["负载", "行数", "NVIDIA 最快实现", "NVIDIA 最低延迟", "AMD 融合延迟", "NVIDIA / AMD"]
    return f"""<section><div class="kicker">相同输入 · 相同测试协议</div>
    <h2>逐项比较</h2><p>将 NVIDIA 全部有效实现（含融合）的最低延迟除以 AMD 融合延迟。
    结果只适用于表中两台设备和这些输入。</p>{_table(headers, rows)}</section>"""


def _compile_report(records):
    if not records:
        return ""
    rows = []
    for record in records:
        if (
            record["mode"] != "offline_hip_compile"
            or record["hardware_timings"] is not False
            or record["kernel_executed"] is not False
        ):
            raise ValueError("Expected offline HIP compilation records")
        trials = record["trials"]
        if (
            len(trials) != record["total"]
            or not trials
            or sum(t["success"] is True for t in trials) != record["passed"]
        ):
            raise ValueError("Inconsistent HIP compilation counters")
        for arch in sorted({t["arch"] for t in trials}):
            subset = [t for t in trials if t["arch"] == arch]
            passed = sum(t["success"] is True for t in subset)
            rows.append(
                [
                    _text(arch),
                    _text(record["dtype"].upper()),
                    _text(record["width"]),
                    _text(record["triton_version"]),
                    f"{passed} / {len(subset)}",
                ]
            )
    return f"""<section><div class="kicker">HIP · 离线编译</div><h2>AMD 目标代码生成</h2>
    <p>这里只检查编译器能否生成目标文件。编译通过不代表在 AMD 显卡上运行正确或更快。</p>
    {_table(["架构", "精度", "隐藏维度", "Triton", "通过 / 尝试"], rows)}</section>"""


STYLE = """
*{box-sizing:border-box}body{margin:0;background:#f1f4f6;color:#152b3b;
font:15px/1.65 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1160px;margin:0 auto;padding:48px 24px}
header,section{padding:28px 32px;border-radius:16px;margin-bottom:20px}
header{color:white;background:#122d3e}section{background:white;border:1px solid #dee7eb}
.kicker{font-weight:700;font-size:13px;letter-spacing:.1em;color:#006e69}
header .kicker{color:#76e2c7}h1,h2{margin:6px 0;line-height:1.35}
h1{font-size:clamp(26px,4vw,42px)}h2{font-size:23px}
p{margin:6px 0;color:#486272}header p{color:#d3e5ec}
.note{margin:16px 4px 24px;font-size:14px}
details{margin-top:18px;font-size:14px}summary{cursor:pointer;font-weight:700;color:#006e69}
details p{margin-top:18px}details table{margin-top:6px}details td{overflow-wrap:anywhere}
table{margin-top:20px;width:100%;border-collapse:collapse}
th,td{padding:13px 10px;text-align:right;border-bottom:1px solid #e5ebef}
th:first-child,td:first-child{text-align:left;padding-left:0}
th{font-size:13px;color:#486272}strong{color:#006e69}
.track{display:block;height:5px;background:#edf1f4;border-radius:5px;margin-top:5px}
i{display:block;border-radius:5px;height:100%}.base{background:#688aa3}.fusion{background:#00927c}
@media(max-width:840px){
main{padding:18px 12px}section,header{padding:20px 16px}
table,tbody,tr{display:block}thead{position:absolute;clip-path:inset(50%);width:1px;overflow:hidden}
tr{padding:8px 0;border-top:1px solid #d7e0e5}
td{display:block;padding:5px 0;border:0}td:first-child{text-align:right;font-weight:700}
td:before{content:attr(data-label);float:left;font-weight:400;color:#486272}
.track{margin-left:48%}}
@media print{main{padding:0}section,tr{break-inside:avoid}*{print-color-adjust:exact}}
"""


def render(runs, hip=()):
    if len(runs) not in (1, 2):
        raise ValueError("Supply one benchmark or a CUDA/ROCm pair")
    p = runs[0]["protocol"]
    by_backend = {}
    sections = []
    for run in runs:
        cases = _index(run)
        backend = run["device"]["backend"]
        if backend in by_backend or run["protocol"] != p:
            raise ValueError("Need different backends and identical protocols")
        by_backend[backend] = cases
        sections.append(_device(run, cases))
    if len(runs) == 2:
        cuda, rocm = by_backend["cuda"], by_backend["rocm"]
        if cuda.keys() != rocm.keys():
            raise ValueError("Unmatched scope, row count or input SHA256")
        sections.append(_comparison(cuda, rocm))
        status = "已核对两端的测试协议、负载、行数和输入摘要。"
    elif "cuda" in by_backend:
        status = "当前仅有 NVIDIA 实测，尚无 AMD 显卡的运行数据。"
    else:
        status = "当前仅有 AMD 实测，尚无 NVIDIA 对照数据。"
    mode = "预热后图回放" if p["graph"] else "预热后直接调用"
    overhead = (
        "图回放计时不含捕获过程。"
        if p["graph"]
        else "直接调用的计时可能包含 Python 调度和内核启动间隙。"
    )
    inner = f" · 前馈中间维度 {p['inner']}" if p["inner"] else ""
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>残差加法与 RMSNorm 融合测试</title><style>{STYLE}</style>
    <main><header><div class="kicker">AMD OPTIMIZER　/　推理基准</div>
    <h1>残差加法与 RMSNorm 融合测试</h1><p>{status}</p>
    <p>{_text(p['dtype'].upper())} · 隐藏维度 {_text(p['width'])}{inner} · {mode}
    · {_text(p['rounds'])} 轮，每轮 {_text(p['repeats'])} 次
    · 搜索预算 {_text(p['budget'])} · 种子 {_text(p['seed'])}</p></header>
    <p class="note">每轮先算单次调用的平均延迟，表中显示各轮中位数（μs）。条形只在同一行内比较，越短越快。
    同卡倍率用最快有效基线的延迟除以融合延迟，大于 1 表示融合更快。
    “—” 表示缺测或校验未通过，不计入比较。延迟不含编译和调优耗时。{overhead}</p>
    {''.join(sections)}{_compile_report(hip)}
    <p class="note">测试使用合成输入，共享设备上的其他任务可能影响计时。
    这些数字只描述算子或前馈块，无法推断整模型吞吐、任务质量或其他显卡的表现。</p>
    </main></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, default=Path("results/report.html"))
    parser.add_argument("--hip", nargs="+", type=Path, default=[])
    args = parser.parse_args()

    def load(paths):
        return [json.loads(path.read_text(encoding="utf-8")) for path in paths]

    try:
        if args.out.resolve() in (path.resolve() for path in (*args.runs, *args.hip)):
            raise ValueError("Refusing to overwrite a source report")
        page = render(load(args.runs), load(args.hip))
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(page, encoding="utf-8")
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.error(str(exc))
    print(args.out)


if __name__ == "__main__":
    main()
