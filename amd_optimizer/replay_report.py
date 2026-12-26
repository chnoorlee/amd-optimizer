"""Render validated fixed-length Qwen2 replay benchmarks using only the standard library."""

import argparse
import json
import re
from pathlib import Path
from statistics import median

from .generation_report import (
    BACKENDS,
    PLANS,
    _integer,
    _mib,
    _number,
    _references,
    _require,
    _tokens,
    _validate_calibration,
)
from .report import STYLE, _cell, _positive, _ratio, _table, _text

METHODS = {"eager": "直接执行", "graph": "原生图", "tuned_graph": "调优图"}


def _quality(check, reference, count):
    ids = check["greedy_ids"]
    _require(_tokens(ids, count), "Invalid generated IDs")
    matches = sum(a == b for a, b in zip(ids, reference, strict=True))
    _require(
        _integer(check["greedy_matches"], 0)
        and matches == check["greedy_matches"]
        and type(check["exact_logits"]) is bool
        and type(check["finite"]) is bool
        and check["valid"] is (matches == count and check["exact_logits"] and check["finite"]),
        "Inconsistent replay quality",
    )


def _validate(run):
    p, model, results = run["protocol"], run["model"], run["results"]
    _require(
        run["mode"] == "qwen2_replay"
        and run["device"]["backend"] in BACKENDS
        and isinstance(run["transformers"], str)
        and run["transformers"].strip()
        and model["architecture"] == "Qwen2ForCausalLM"
        and all(_integer(model[k]) for k in ("layers", "hidden", "inner"))
        and all(re.fullmatch("[a-f0-9]{64}", model[k]) for k in ("config_sha256", "weights_sha256"))
        and _number(run["tuning_seconds"])
        and results.keys() == METHODS.keys(),
        "Expected a Qwen2 checkpoint and three replay methods",
    )
    _require(
        all(_integer(p[k]) and p[k] == 1 for k in ("version", "batch_size"))
        and p["dtype"] in ("fp16", "bf16")
        and p["attention"] == "sdpa"
        and p["min_gain"] == 0.03
        and type(p["seed"]) is int
        and _integer(p["rounds"])
        and _integer(p["budget"])
        and _integer(p["prompt_tokens"], 32)
        and _integer(p["new_tokens"], 2)
        and isinstance(p["token_ids"], list)
        and len(p["token_ids"]) == 3
        and all(_tokens(ids, p["prompt_tokens"]) for ids in p["token_ids"])
        and len(set(map(tuple, p["token_ids"]))) == 3,
        "Invalid replay protocol or input IDs",
    )
    _validate_calibration(run)
    references = _references(run, results["eager"], ("guard", "quality"))
    calibration, eligible = {}, {}
    for name in METHODS:
        rec = results[name]
        for field, count in (("calibration_ms", 3), ("samples_ms", p["rounds"])):
            values = rec[field]
            _require(
                isinstance(values, list) and len(values) == count and all(map(_positive, values)),
                f"Invalid {field} for {name}",
            )
        _require(
            _number(rec["setup_seconds"])
            and type(rec["resident_delta_bytes"]) is int
            and _positive(rec["median_ms"])
            and rec["median_ms"] == median(rec["samples_ms"]),
            f"Invalid memory, setup or median for {name}",
        )
        for key in ("guard", "quality"):
            _quality(rec[key], references[key], p["new_tokens"])
        if rec["guard"]["valid"]:
            calibration[name] = median(rec["calibration_ms"])
            if rec["quality"]["valid"]:
                eligible[name] = rec["median_ms"]
    _require("eager" in calibration, "Invalid eager calibration reference")
    best = min(calibration, key=calibration.get)
    expected = best if calibration[best] < calibration["eager"] * (1 - p["min_gain"]) else "eager"
    _require(run["selected"] == expected, "Selected method contradicts calibration")
    return eligible if "eager" in eligible else {}


def _check_label(q, n):
    if q["valid"]:
        return "通过"
    reasons = []
    if q["greedy_matches"] < n:
        reasons.append(f'词元 {q["greedy_matches"]}/{n}')
    if not q["finite"]:
        reasons.append("非有限值")
    if not q["exact_logits"]:
        reasons.append("logits 不同")
    return " · ".join(reasons)


def _device(run, eligible):
    d, choice = run["device"], run["selected"]
    n = run["protocol"]["new_tokens"]
    rows, overhead = [], []
    for name, label in METHODS.items():
        rec = run["results"][name]
        elapsed = (
            _cell(eligible[name], max(eligible.values()), name == choice)
            if name in eligible
            else f'{rec["median_ms"]:.3f} · 仅诊断'
        )
        rows.append(
            [
                label,
                _check_label(rec["guard"], n),
                _check_label(rec["quality"], n),
                f'{median(rec["calibration_ms"]):.3f}',
                elapsed,
                _ratio(eligible.get("eager"), eligible.get(name)) if name != "eager" else "—",
            ]
        )
        overhead.append([label, f'{rec["setup_seconds"]:.4f}', _mib(rec["resident_delta_bytes"])])
    times = _table(["方法", "校验提示", "留出提示", "校准 ms", "留出 ms", "直接 / 本项"], rows)
    costs = _table(["方法", "准备耗时 s", "常驻显存增量 MiB"], overhead)
    verdict = "留出复核通过。" if choice in eligible else "未通过留出复核，保留原选择供排查。"
    plans = [PLANS[run["calibration"][stage]["selected"]] for stage in ("prefill", "decode")]
    return f"""<section><div class="kicker">{BACKENDS[d['backend']]}</div>
    <h2>{_text(d['name'])}</h2><p>{_text(d['arch'])} · PyTorch {_text(d['torch'])}
    · Triton {_text(d['triton'])} · 运行时 {_text(d['runtime'])}</p>
    <p>校准选中<strong>{METHODS[choice]}</strong>。{verdict}</p>{times}
    <p>原生图 / 调优图　{_ratio(eligible.get('graph'), eligible.get('tuned_graph'))}。
    直接执行与原生图的差异反映静态回放效果。两张图之间的差异用于估计投影方案的影响。</p>
    <p>调优图的预填充阶段使用{plans[0]}，解码阶段使用{plans[1]}。
    权重打包和投影调优耗时 {run['tuning_seconds']:.3f} 秒。</p>{costs}
    <p>准备时间包含预热、捕获和图回放验证。三种方案共用模型，显存增量是各方案建立前后已分配量之差。</p>
    </section>"""


def _pair(runs, times):
    cuda, rocm = runs["cuda"], runs["rocm"]
    for key in ("model", "transformers", "protocol"):
        _require(cuda[key] == rocm[key], f"Unmatched {key}")
    rows = []
    for name, label in METHODS.items():
        nv, amd = cuda["results"][name], rocm["results"][name]
        same = all(nv[k]["greedy_ids"] == amd[k]["greedy_ids"] for k in ("guard", "quality"))
        a, b = times["cuda"].get(name), times["rocm"].get(name)
        rows.append(
            [
                label,
                "一致" if same else "序列不同",
                f"{a:.3f}" if a else "—",
                f"{b:.3f}" if b else "—",
                _ratio(a, b) if same and a and b else "不比较",
            ]
        )
    table = _table(["方法", "两组输出", "NVIDIA ms", "AMD ms", "NVIDIA / AMD"], rows)
    return f"""<section><h2>同一方法的跨卡对照</h2>
    <p>已核对权重、配置、Transformers 版本、协议与输入词元。两端都通过校验且两组输出词元完全一致才计算倍率。
    大于 1 表示 AMD 本次更快。两张卡分别校准，选用的投影可能不同。未核对跨卡 logits。</p>{table}</section>"""


def render(runs):
    _require(len(runs) in (1, 2), "Expected one run or a CUDA/ROCm pair")
    devices, times = {}, {}
    try:
        for run in runs:
            backend = run["device"]["backend"]
            _require(backend not in devices, "Expected different backends")
            times[backend] = _validate(run)
            devices[backend] = run
        pair = _pair(devices, times) if len(runs) == 2 else ""
        sections = "".join(_device(devices[b], times[b]) for b in ("cuda", "rocm") if b in devices)
    except (TypeError, KeyError, AttributeError, OverflowError) as exc:
        raise ValueError(f"Malformed replay data: {exc}") from exc
    p, m = runs[0]["protocol"], runs[0]["model"]
    status = "双端同协议" if pair else "单卡记录，尚无跨平台结论"
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>Qwen2 静态图回放</title><style>{STYLE}main{{overflow-wrap:anywhere}}</style>
    <main><header><div class="kicker">AMD OPTIMIZER　/　{status}</div>
    <h1>Qwen2 固定长度生成</h1>
    <p>{m['layers']} 层 · 隐藏维度 {m['hidden']} · 前馈维度 {m['inner']} · {p['dtype'].upper()}
    · SDPA · Transformers {_text(runs[0]['transformers'])}</p>
    <p>单请求，输入 {p['prompt_tokens']} 个词元，贪婪生成 {p['new_tokens']} 个。
    计时覆盖整次生成，未单独测量首个词元延迟。</p></header>
    <p class="note">校验通过后，3 轮校准的中位耗时比直接执行低超过 3% 才切换。
    留出提示单独测量 {p['rounds']} 轮，表中列出中位数，条形越短越快。
    倍率仅使用两次检查均通过的留出计时。</p>{pair}{sections}
    <section><h2>校验范围</h2><p>两组提示都要求每个输出词元与本卡直接执行一致，
    所有 logits 有限且逐元素相等。报告核对词元序列与保存的校验标记，未保存完整 logits。
    固定形状下的结果无法预测动态长度、并发服务或通用任务精度。</p>
    <details><summary>检查点</summary><p>权重 SHA-256　{m['weights_sha256']}<br>
    配置 SHA-256　{m['config_sha256']}<br>搜索预算 {p['budget']} · 随机种子 {p['seed']}</p></details>
    </section></main></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    try:
        if args.out.resolve() in {path.resolve() for path in args.runs}:
            parser.error("Refusing to overwrite input JSON")
        page = render([json.loads(path.read_text(encoding="utf-8")) for path in args.runs])
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(page, encoding="utf-8")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(args.out)


if __name__ == "__main__":
    main()
