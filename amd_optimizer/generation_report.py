"""Validate and display one Qwen2 generation run or a matched CUDA/ROCm pair."""

import argparse
import hashlib
import json
import math
import re
import statistics
from pathlib import Path

from .dashboard import _problem
from .report import STYLE, _cell, _check_measurements, _positive, _ratio, _table, _text

METHODS = {
    "native": "原生",
    "packed": "合并投影",
    "tuned": "分阶段调优",
    "decode_only": "仅调优解码",
}
PLANS = {
    "native": "合并投影",
    "gate": "Triton 门控",
    "down": "Triton 下投影",
    "both": "两项 Triton",
}
BACKENDS = {"rocm": "AMD · ROCm", "cuda": "NVIDIA · CUDA"}
CHECKS = {"calibration_quality": "独立检查", "quality": "计时提示"}
TIMINGS = ("ttft_ms", "decode_tokens_s", "total_ms")
MEMORY = ("peak_allocated_bytes", "extra_peak_bytes")
MIN_GAIN = 0.03


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _integer(value, minimum=1):
    return type(value) is int and value >= minimum


def _number(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def _tokens(ids, n):
    return isinstance(ids, list) and len(ids) == n and all(_integer(i, 0) for i in ids)


def _validate_inputs(run):
    p, model = run["protocol"], run["model"]
    _require(
        run["mode"] == "qwen2_generation"
        and run["device"]["backend"] in BACKENDS
        and isinstance(run["transformers"], str)
        and run["transformers"].strip()
        and model["architecture"] == "Qwen2ForCausalLM"
        and all(_integer(model[k]) for k in ("layers", "hidden", "inner"))
        and all(
            re.fullmatch("[0-9a-f]{64}", model[k]) for k in ("weights_sha256", "config_sha256")
        ),
        "Expected Qwen2 model and checkpoint digests",
    )
    mem = model["memory"]
    _require(
        all(
            _integer(mem[k])
            for k in (
                "before_pack_bytes",
                "packing_peak_bytes",
                "shared_resident_bytes",
                "avoided_copy_bytes",
            )
        )
        and mem["packing_peak_bytes"] >= max(mem["before_pack_bytes"], mem["shared_resident_bytes"])
        and mem["avoided_copy_bytes"] == 4 * model["layers"] * model["hidden"] * model["inner"],
        "Inconsistent packing memory",
    )
    tuning = p["tuning"]
    _require(
        type(p["version"]) is int
        and p["version"] == 2
        and p["dtype"] in ("fp16", "bf16")
        and _integer(p["prompt_tokens"], 32)
        and _integer(p["new_tokens"], 2)
        and _integer(p["rounds"])
        and type(p["seed"]) is int
        and p["attention"] == "sdpa"
        and all(_integer(p[k]) and p[k] == 1 for k in ("batch_size", "warmup"))
        and _integer(tuning["budget"])
        and tuning["rounds"] == 7
        and tuning["repeats"] == 10
        and tuning["seed"] == p["seed"]
        and tuning["graph"] is False,
        "Expected Qwen generation protocol v2",
    )
    questions = p["questions"]
    _require(
        len(questions) == 6
        and all(isinstance(q, str) and q.strip() and a in ("A", "B") for q, a in questions)
        and _tokens(p["choices"], 2)
        and len(set(p["choices"])) == 2
        and len(p["token_ids"]) == len(questions) + 3
        and all(_tokens(ids, p["prompt_tokens"]) for ids in p["token_ids"])
        and len(set(map(tuple, p["token_ids"]))) == len(questions) + 3,
        "Invalid question set, choices or input token IDs",
    )
    _require(
        set(run["results"]) == METHODS.keys()
        and len(run["orders"]) == p["rounds"]
        and all(sorted(row) == sorted(METHODS) for row in run["orders"]),
        "Expected every method once per round",
    )


def _references(run, native, keys):
    # Early logs only retained the second native run, so require agreement with
    # it when the independent reference is unavailable.
    if "reference_ids" not in run:
        return {key: native[key]["greedy_ids"] for key in keys}
    ids = run["reference_ids"]
    _require(
        isinstance(ids, dict)
        and ids.keys() == set(keys)
        and all(_tokens(row, run["protocol"]["new_tokens"]) for row in ids.values()),
        "Invalid reference token IDs",
    )
    return ids


def _validate_quality(q, native, reference_ids, p, task):
    count = p["new_tokens"]
    _require(_tokens(q["greedy_ids"], count), "Invalid generated token IDs")
    matches = sum(a == b for a, b in zip(q["greedy_ids"], reference_ids, strict=True))
    _require(
        _integer(q["greedy_matches"], 0)
        and q["greedy_matches"] == matches
        and _number(q["greedy_agreement"])
        and q["greedy_agreement"] == matches / count,
        "Inconsistent greedy agreement",
    )
    errors = q["logits"]
    if errors.get("reason") == "nonfinite logits":
        passed = False
    else:
        _require("reason" not in errors, "Unrecognized logit failure")
        limit = 0.016 if p["dtype"] == "bf16" else 0.002
        _require(
            all(_number(errors[k]) for k in ("max_relative_l2", "max_peak_ratio", "max_abs")),
            "Invalid logit errors",
        )
        passed = errors["max_relative_l2"] <= limit and errors["max_peak_ratio"] <= 2 * limit
    _require(errors["valid"] is passed, "Inconsistent logit gate")
    passed = passed and matches == count
    if task:
        pred, gold = q["predictions"], [answer for _, answer in p["questions"]]
        _require(
            isinstance(pred, list) and all(a in ("A", "B") for a in pred), "Invalid predictions"
        )
        correct = sum(a == b for a, b in zip(pred, gold, strict=True))
        _require(
            _integer(q["correct"], 0)
            and q["correct"] == correct
            and _number(q["accuracy"])
            and q["accuracy"] == correct / len(gold),
            "Inconsistent task accuracy",
        )
        passed = passed and pred == native["predictions"]
        # Earlier v2 logs only expose task finiteness through the final verdict.
        # Never upgrade an unexplained rejection to a pass.
        if "task_finite" in q:
            _require(type(q["task_finite"]) is bool, "Invalid task finiteness flag")
            passed = passed and q["task_finite"]
        elif q["valid"] is False:
            return False
    _require(q["valid"] is passed, "Inconsistent quality gate")
    return passed


def _validate_samples(record, p):
    samples = record["samples"]
    _require(len(samples) == p["rounds"], "Wrong sample count")
    for sample in samples:
        _require(
            all(_positive(sample[k]) for k in TIMINGS)
            and _integer(sample["peak_allocated_bytes"])
            and _integer(sample["extra_peak_bytes"], 0)
            and sample["extra_peak_bytes"] <= sample["peak_allocated_bytes"]
            and math.isclose(
                sample["total_ms"],
                sample["ttft_ms"] + 1000 * (p["new_tokens"] - 1) / sample["decode_tokens_s"],
            ),
            "Invalid timing, throughput or memory sample",
        )
    for k in TIMINGS + MEMORY:
        median = record["median"][k]
        _require(
            _number(median) and statistics.median(s[k] for s in samples) == median,
            f"Inconsistent median for {k}",
        )


def _pick(times):
    best = min(times, key=times.get)
    return best if times[best] < times["native"] * (1 - MIN_GAIN) else "native"


def _validate_calibration(run):
    for stage in ("prefill", "decode"):
        history = run["calibration"][stage]
        combos = history["combinations"]
        _check_measurements({"measurements": combos}, 7)
        for name, record in combos.items():
            _require(
                type(record["valid"]) is bool
                and (not record["valid"] or _problem(record, run["protocol"]) is None),
                f"Invalid {stage} calibration errors for {name}",
            )
        times = {k: v["median_us"] for k, v in combos.items() if v["valid"] is True}
        _require(
            combos.keys() <= PLANS.keys()
            and "native" in times
            and history.get("min_gain", MIN_GAIN) == MIN_GAIN
            and history["selected"] == _pick(times),
            "Inconsistent first-layer calibration",
        )


def _validate(run):
    _validate_inputs(run)
    _validate_calibration(run)
    p, results = run["protocol"], run["results"]
    references = _references(run, results["native"], CHECKS)
    eligible = {}
    for name in METHODS:
        record = results[name]
        _validate_samples(record, p)
        passes = [
            _validate_quality(record[k], results["native"][k], references[k], p, k == "quality")
            for k in CHECKS
        ]
        if all(passes):
            eligible[name] = record["median"]["total_ms"]
    decision = run["deployment"]
    if "native" not in eligible:
        _require(
            decision == {"selected": None, "reason": "invalid_native_reference"},
            "Expected no deployment with an invalid reference",
        )
        return {}
    _require(
        decision["eligible"] == list(eligible)
        and decision["metric"] == "median_total_ms"
        and decision["retrospective"] is True
        and decision["min_gain"] == MIN_GAIN
        and decision["selected"] == _pick(eligible),
        "Inconsistent deployment recommendation",
    )
    return eligible


def _quality_table(run):
    rows = []
    for name, label in METHODS.items():
        for key, check in CHECKS.items():
            q = run["results"][name][key]
            err = q["logits"]
            errors = (
                ["非有限值", "—", "—"]
                if "reason" in err
                else [f"{err[k]:.4g}" for k in ("max_relative_l2", "max_peak_ratio", "max_abs")]
            )
            task = "—"
            if key == "quality":
                task = f'{"".join(q["predictions"])} · {q["correct"]}/6'
            rows.append(
                [
                    label,
                    check,
                    "通过" if q["valid"] else "未通过",
                    f'{q["greedy_matches"]}/{run["protocol"]["new_tokens"]}',
                    *errors,
                    task,
                ]
            )
    headers = ["方法", "提示", "质量", "同位匹配", "相对 L2", "峰值比", "绝对误差", "预测与答对数"]
    return _table(headers, rows)


def _mib(value):
    return f"{value / 2**20:,.2f}"


def _device(run, eligible):
    d, mem = run["device"], run["model"]["memory"]
    selected = run["deployment"]["selected"]
    summary = "原生参考未通过，全部时间仅用于诊断。"
    if eligible:
        best = min(eligible, key=eligible.get)
        summary = (
            f"有效方法中总延迟最低的是{METHODS[best]}。"
            f"按 3% 阈值回看本轮，建议选用<strong>{METHODS[selected]}</strong>。"
        )
    rows = []
    for name, label in METHODS.items():
        med = run["results"][name]["median"]
        valid = name in eligible
        elapsed = (
            _cell(eligible[name], max(eligible.values()), name == selected)
            if valid
            else f'{med["total_ms"]:.3f}'
        )
        rows.append(
            [
                label,
                ("入选" if name == selected else "合格") if valid else "仅诊断",
                elapsed,
                f'{med["ttft_ms"]:.3f}',
                f'{med["decode_tokens_s"]:.2f}',
                _mib(med["peak_allocated_bytes"]),
                _mib(med["extra_peak_bytes"]),
                _ratio(eligible.get("native"), eligible.get(name)) if name != "native" else "—",
            ]
        )
    table = _table(
        [
            "方法",
            "状态",
            "总耗时 ms",
            "首个词元 ms",
            "解码 token/s",
            "峰值 MiB",
            "额外 MiB",
            "原生 / 本项",
        ],
        rows,
    )
    memory = _table(
        ["打包前 MiB", "打包峰值 MiB", "打包额外峰值 MiB", "共享后常驻 MiB", "共享权重 MiB"],
        [
            [
                _mib(mem["before_pack_bytes"]),
                _mib(mem["packing_peak_bytes"]),
                _mib(mem["packing_peak_bytes"] - mem["before_pack_bytes"]),
                _mib(mem["shared_resident_bytes"]),
                _mib(mem["avoided_copy_bytes"]),
            ]
        ],
    )
    plans = [PLANS[run["calibration"][s]["selected"]] for s in ("prefill", "decode")]
    return f"""<section><div class="kicker">{BACKENDS[d['backend']]}</div>
    <h2>{_text(d['name'])}</h2><p>{_text(d['arch'])} · PyTorch {_text(d['torch'])}
    · Triton {_text(d['triton'])} · 运行时 {_text(d['runtime'])}</p>
    <p>{summary}</p>{table}
    <p>首层校准为预填充选择{plans[0]}，为解码选择{plans[1]}。相同形状的各层复用该方案。</p>
    <h3>权重打包</h3>{memory}
    <p>四种方法共用合并后的权重存储。这里记录打包时的临时峰值，生成表中的额外显存则以每次生成前的已分配量为基准。
    共享权重一栏是省去的重复副本大小。所有显存均按 PyTorch 已分配量统计。</p>
    <h3>生成质量</h3>{_quality_table(run)}</section>"""


def _comparison(by_backend, eligible):
    cuda, rocm = by_backend["cuda"], by_backend["rocm"]
    for field in ("protocol", "transformers", "orders"):
        _require(cuda[field] == rocm[field], f"Unmatched {field}")

    def identity(run):
        return {k: v for k, v in run["model"].items() if k != "memory"}

    _require(identity(cuda) == identity(rocm), "Unmatched model, weights or configuration")
    rows = []
    for name, label in METHODS.items():
        nv, amd = cuda["results"][name], rocm["results"][name]
        same_ids = all(nv[k]["greedy_ids"] == amd[k]["greedy_ids"] for k in CHECKS)
        same_answers = nv["quality"]["predictions"] == amd["quality"]["predictions"]
        left, right = eligible["cuda"].get(name), eligible["rocm"].get(name)
        ok = same_ids and same_answers and left and right
        rows.append(
            [
                label,
                "一致" if same_ids else "序列不同",
                "一致" if same_answers else "判题不同",
                f"{left:.3f}" if left else "—",
                f"{right:.3f}" if right else "—",
                _ratio(left, right) if ok else "不比较",
            ]
        )
    table = _table(
        ["方法", "两组贪婪输出", "六题预测", "NVIDIA ms", "AMD ms", "NVIDIA / AMD"], rows
    )
    return f"""<section><div class="kicker">双端核验</div><h2>相同方法的总延迟</h2>
    <p>已核对模型、权重、配置、Transformers、全部输入词元和轮次顺序。只有双方均合格且两组贪婪输出和六题预测逐项一致，
    才用 NVIDIA 总延迟除以 AMD 总延迟。大于 1 表示本次 AMD 耗时较少。两端调优可能选用不同内核。</p>{table}
    <p>两端各自的 logits 与各自原生参考比较。相同的输出词元无法证明跨设备 logits 相等。</p></section>"""


def render(runs: list[dict]) -> str:
    """Validate all measurements before allowing a single-device or paired comparison."""
    _require(len(runs) in (1, 2), "Supply one Qwen2 run or a CUDA/ROCm pair")
    by_backend, eligible = {}, {}
    try:
        for run in runs:
            backend = run["device"]["backend"]
            _require(backend not in by_backend, "Expected different backends")
            eligible[backend] = _validate(run)
            by_backend[backend] = run
        comparison = _comparison(by_backend, eligible) if len(runs) == 2 else ""
        devices = "".join(_device(run, eligible[b]) for b, run in by_backend.items())
    except (KeyError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError(f"Malformed Qwen2 run: {exc}") from exc
    p, model = runs[0]["protocol"], runs[0]["model"]
    token_hash = hashlib.sha256(
        json.dumps(p["token_ids"], separators=(",", ":")).encode()
    ).hexdigest()
    status = "双端同协议" if comparison else "单卡记录，尚无跨平台结论"
    limit = 0.016 if p["dtype"] == "bf16" else 0.002
    gold = "".join(a for _, a in p["questions"])
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>Qwen2 生成实测</title><style>{STYLE}
    h3{{margin:24px 0 0}}main{{overflow-wrap:anywhere}}h3+table{{margin-top:4px}}</style>
    <main><header><div class="kicker">AMD OPTIMIZER　/　{status}</div>
    <h1>Qwen2 单请求生成</h1>
    <p>{model["layers"]} 层 · 隐藏维度 {model["hidden"]} · 前馈维度 {model["inner"]}
    · {p["dtype"].upper()} · SDPA · Transformers {_text(runs[0]["transformers"])}</p>
    <p>输入 {p["prompt_tokens"]} 个词元，固定生成 {p["new_tokens"]} 个 · 预热 1 次 · 随机顺序 {p["rounds"]} 轮</p>
    </header><p class="note">各列独立取中位数。总耗时从提示输入到最后一次贪婪选择，首个词元含预填充，
    解码吞吐从第二个词元起计。记录包含主机调度和设备同步，排除分词、加载、打包和调优。
    条形越短越快。只在两项质量检查均通过且总延迟较原生降低超过 3% 时替换。
    建议来自同批计时，未在独立请求集复验。</p>
    {comparison}{devices}
    <section><h2>怎样解读</h2>
    <p>合并投影将门控和上投影合为一次线性计算。分阶段调优在首层分别比较预填充与解码的投影组合。
    仅调优解码保留原生预填充。其余网络仍沿用原模型。</p>
    <p>两个提示各自要求贪婪输出与本卡原生逐词元相同。以原生生成前缀逐步比较 logits，
    各步相对 L2 上限 {limit}，最大绝对误差与参考峰值之比上限 {2*limit}。误差列报告各步最大值。
    另需六题 A/B 预测与原生逐题一致，标准答案为 {gold}。记录未包含原始 logits，
    这里复核保存的误差、匹配数和判分结果。六道小题和单个计时提示不足以估计通用任务精度或线上吞吐。</p>
    <details><summary>核对输入与模型</summary><p>权重 SHA-256　{model['weights_sha256']}<br>
    配置 SHA-256　{model['config_sha256']}<br>输入词元 SHA-256　{token_hash}<br>
    随机种子 {p['seed']} · 每项搜索预算 {p['tuning']['budget']}</p></details>
    </section></main></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.out.resolve() in {path.resolve() for path in args.runs}:
            parser.error("Output must differ from the input JSON")
        page = render([json.loads(path.read_text(encoding="utf-8")) for path in args.runs])
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(page, encoding="utf-8")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(args.out)


if __name__ == "__main__":
    main()
