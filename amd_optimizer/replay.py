"""Replay a whole fixed-length greedy request on one GPU with frozen Qwen2 weights."""

import argparse
import random
import statistics
import time
from pathlib import Path

import torch

from .bench import device_info
from .qwen import _inputs, _stepper, calibrate, load_model, pack, share_gate_up_weights, using_mlps
from .storage import write_json


def _run(step, prompt, count):
    # Retain per-step logits for post-run checks. Neither path concatenates
    # the full vocabulary in the timed region.
    ids, scores = [], []
    x, kv = prompt, None
    for _ in range(count):
        logits, kv = step(x, kv)
        x = logits.argmax(-1, keepdim=True)
        ids.append(x)
        scores.append(logits)
    return torch.cat(ids, 1), scores


def _quality(outputs, reference):
    tokens, logits = outputs
    expected_ids, expected_logits = reference
    matches = tokens.eq(expected_ids).sum().item()
    # Bound temporary allocations when validating longer continuations.
    finite = True
    exact = len(logits) == len(expected_logits) == tokens.numel()
    for start in range(0, len(logits), 16):
        scores = torch.cat(logits[start : start + 16])
        finite = finite and bool(torch.isfinite(scores).all().item())
        exact = exact and torch.equal(scores, torch.cat(expected_logits[start : start + 16]))
    return dict(
        valid=finite and exact and matches == tokens.numel(),
        greedy_ids=tokens[0].tolist(),
        greedy_matches=matches,
        exact_logits=exact,
        finite=finite,
    )


def _check_prompt(x, shape, device):
    if (
        not isinstance(x, torch.Tensor)
        or x.device != device
        or x.dtype != torch.long
        or x.ndim != 2
        or x.size(0) != 1
        or x.size(1) < 2
        or x.shape != shape
        or not x.is_contiguous()
    ):
        raise ValueError("expected one matching contiguous int64 prompt on the original device")


class GreedyGraph:
    """Single-stream, single-caller fixed-length inference for an immutable Qwen2 model.

    No padding, EOS stopping, sampling or concurrent execution. Capture and call on
    the same stream. The model, parameters, device and precision must stay fixed.
    """

    @torch.inference_mode()
    def __init__(self, model, example, check, *, new_tokens=16, backend="rocm"):
        if type(new_tokens) is not int or new_tokens < 1:
            raise ValueError("new_tokens must be a positive integer")
        if model.config.model_type != "qwen2" or any(
            m.training or m._forward_hooks or m._forward_pre_hooks for m in model.modules()
        ):
            raise ValueError("expected an unmodified eval-mode Qwen2 model without hooks")
        self.model = model
        self.device = next(model.parameters()).device
        # Retain the original storage even if an owner later rebinds a parameter.
        self._storage = tuple(t.detach() for t in (*model.parameters(), *model.buffers()))
        _check_prompt(example, example.shape, self.device)
        _check_prompt(check, example.shape, self.device)
        if self.device.type != "cuda" or any(t.device != self.device for t in self._storage):
            raise ValueError("expected a single GPU model")
        if example.size(1) + new_tokens > model.config.max_position_embeddings:
            raise ValueError("request exceeds model context")
        if torch.equal(example, check):
            raise ValueError("use two distinct prompts for graph validation")
        with torch.cuda.device(self.device):
            device_info(backend)
            self.stream = torch.cuda.current_stream()
            step = _stepper(model)
            self.static = example.clone()
            side = torch.cuda.Stream()
            side.wait_stream(self.stream)
            with torch.cuda.stream(side):
                for _ in range(3):
                    _run(step, self.static, new_tokens)
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph, stream=side):
                    self.outputs = _run(step, self.static, new_tokens)
            self.stream.wait_stream(side)
            # Exercise A → B → A so stale prompt data or a leaking KV cache
            # cannot silently pass validation on the capture prompt.
            for prompt in (example, check, example):
                ref = _run(step, prompt, new_tokens)
                if not _quality(self._replay(prompt), ref)["valid"]:
                    raise RuntimeError("graph differs from eager execution on validation prompts")

    def _replay(self, prompt):
        _check_prompt(prompt, self.static.shape, self.device)
        if self.model.training or torch.cuda.current_stream(self.device) != self.stream:
            raise RuntimeError("graph requires the original stream and eval mode")
        self.static.copy_(prompt)
        self.graph.replay()
        # The next invocation overwrites the graph's internal buffers.
        return self.outputs[0].clone(), self.outputs[1]

    @torch.inference_mode()
    def __call__(self, prompt):
        with torch.cuda.device(self.device):
            return self._replay(prompt)[0]


def _choose(records, min_gain):
    times = {
        name: statistics.median(records[name]["calibration_ms"])
        for name in ("eager", "graph", "tuned_graph")
        if records[name]["guard"]["valid"]
    }
    if "eager" not in times:
        raise RuntimeError("native guard failed")
    best = min(times, key=times.get)
    return best if times[best] < times["eager"] * (1 - min_gain) else "eager"


def _measure(methods, prompt, records, rounds, key, rng):
    order = list(methods)
    for run in methods.values():
        run(prompt)
    for _ in range(rounds):
        rng.shuffle(order)
        for name in order:
            torch.cuda.synchronize()
            start = time.perf_counter()
            methods[name](prompt)
            torch.cuda.synchronize()
            records[name][key].append(1000 * (time.perf_counter() - start))


@torch.inference_mode()
def benchmark(args):
    model, tokenizer, device, metadata, version = load_model(args)
    example, guard, test, *_ = _inputs(tokenizer, args.prompt_tokens)
    protocol = dict(
        version=1,
        dtype=args.dtype,
        prompt_tokens=args.prompt_tokens,
        new_tokens=args.new_tokens,
        rounds=args.rounds,
        seed=args.seed,
        budget=args.budget,
        batch_size=1,
        min_gain=0.03,
        token_ids=[t[0].tolist() for t in (example, guard, test)],
        attention="sdpa",
    )
    torch.cuda.synchronize()
    start = time.perf_counter()
    blocks = pack(model)
    share_gate_up_weights(model, blocks)
    plans, history = calibrate(
        model,
        blocks,
        example,
        device,
        dict(budget=args.budget, repeats=10, rounds=7, graph=False, seed=args.seed),
    )
    torch.cuda.synchronize()
    tuning_seconds = time.perf_counter() - start
    step = _stepper(model)

    def eager(prompt):
        return _run(step, prompt, args.new_tokens)

    methods = {"eager": eager}
    records = {
        "eager": dict(setup_seconds=0, resident_delta_bytes=0, calibration_ms=[], samples_ms=[])
    }
    for name in ("graph", "tuned_graph"):
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        start = time.perf_counter()
        settings = dict(backend=args.backend, new_tokens=args.new_tokens)
        if name == "graph":
            graph = GreedyGraph(model, example, guard, **settings)
        else:
            with using_mlps(model, blocks, plans):
                graph = GreedyGraph(model, example, guard, **settings)
        torch.cuda.synchronize()
        methods[name] = graph._replay
        records[name] = dict(
            setup_seconds=time.perf_counter() - start,
            resident_delta_bytes=torch.cuda.memory_allocated() - before,
            calibration_ms=[],
            samples_ms=[],
        )
        print(name, records[name], flush=True)
    rng = random.Random(args.seed)
    reference_ids = {}
    for key, prompt in (("guard", guard), ("quality", test)):
        reference = eager(prompt)
        reference_ids[key] = reference[0][0].tolist()
        for name, run in methods.items():
            records[name][key] = _quality(run(prompt), reference)
        del reference
        if key == "guard":
            _measure(methods, guard, records, 3, "calibration_ms", rng)
            selected = _choose(records, protocol["min_gain"])
            print("Calibration selected", selected, flush=True)
        else:
            _measure(methods, test, records, args.rounds, "samples_ms", rng)
    for name, record in records.items():
        record["median_ms"] = statistics.median(record["samples_ms"])
        print(name, record["guard"]["valid"], record["quality"]["valid"], record["median_ms"])
    return dict(
        mode="qwen2_replay",
        device=device,
        transformers=version,
        model=metadata,
        protocol=protocol,
        calibration=history,
        reference_ids=reference_ids,
        tuning_seconds=tuning_seconds,
        results=records,
        selected=selected,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--backend", choices=("rocm", "cuda"), default="rocm")
    parser.add_argument("--dtype", choices=("bf16", "fp16"), default="bf16")
    parser.add_argument("--prompt-tokens", type=int, default=128)
    parser.add_argument("--new-tokens", type=int, default=16)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--budget", type=int, default=5)
    parser.add_argument("--seed", type=int, default=73)
    args = parser.parse_args()
    if not args.model.is_dir() or min(args.rounds, args.budget) < 1:
        parser.error("provide a local model directory and positive rounds/budget")
    if args.prompt_tokens < 32 or args.new_tokens < 2:
        parser.error("require at least 32 prompt and 2 generated tokens")
    report = benchmark(args)
    write_json(args.out, report)
    return int(
        any(not report["results"][k]["quality"]["valid"] for k in ("eager", report["selected"]))
    )


if __name__ == "__main__":
    raise SystemExit(main())
