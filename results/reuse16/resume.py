"""Run the entire v16 CUDA protocol on two idle cards in a new runs/ directory."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch
import uuid


ROOT = Path(__file__).resolve().parent
PROBE = """
import torch
if torch.cuda.device_count() != 1:
    raise RuntimeError("expected one visible CUDA device")
x = torch.ones((32, 32), device="cuda", dtype=torch.bfloat16)
if not torch.all(x @ x == 32).item():
    raise ArithmeticError("BF16 CUDA probe failed")
torch.cuda.synchronize()
"""


def sample(card):
    data = subprocess.check_output([
        "nvidia-smi", "-i", str(card), "--query-gpu=uuid,utilization.gpu,memory.free,power.draw",
        "--format=csv,noheader,nounits"], text=True, timeout=15)
    identifier, load, free, watts = (part.strip() for part in data.split(","))
    if identifier != f"GPU-{uuid.UUID(identifier.removeprefix('GPU-'))}":
        raise ValueError(f"invalid GPU identifier on card {card}")
    row = [int(load), int(free), float(watts)]
    if not (0 <= row[0] <= 15 and row[1] >= 40000 and 0 < row[2] <= 130):
        raise RuntimeError(f"card {card} not idle: {row}")
    return identifier, row


def probe(card):
    identifier, _ = sample(card)
    env = dict(os.environ, CARD=str(card), CUDA_VISIBLE_DEVICES=identifier)
    try:
        result = subprocess.run([sys.executable, "-c", PROBE], env=env, capture_output=True,
                                text=True, timeout=90)
    except subprocess.TimeoutExpired:
        raise SystemExit(f"GPU {card} BF16 probe timed out after 90 seconds") from None
    if result.returncode:
        reason = result.stderr.strip().splitlines()
        message = reason[-1][:300] if reason else f"exit code {result.returncode}"
        raise SystemExit(f"GPU {card} BF16 probe failed: {message}")
    print(f"GPU {card} BF16 matmul OK")
    return identifier


def check_tests(out):
    path = out / "test_gemm16.log"
    lines = path.read_text(encoding="utf-8").splitlines()
    if "OK" not in lines or not any(line.startswith("Ran 3 tests in ") for line in lines):
        raise RuntimeError(f"expected three GPU tests with no skips, see {path}")


def run_gpu(cmd, env, log):
    """Limit each job and its private process group, including benchmark.sh's tee."""
    limit = int(env.get("REUSE16_TIMEOUT_SECONDS", "3600"))
    if limit <= 0:
        raise ValueError("expected a positive job timeout")
    with subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT,
                          start_new_session=True) as child:
        try:
            return child.wait(timeout=limit)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait()
            print(f"Timed out after {limit}s", file=log)
            return 124


def gpu_tests(out, card, identifier):
    log = out / "test_gemm16.log"
    env = dict(os.environ, CARD=str(card), CUDA_VISIBLE_DEVICES=identifier)
    with log.open("x") as f:
        code = run_gpu([sys.executable, "-m", "unittest", "discover", "-s", "tests",
                        "-p", "test_gemm16.py", "-v"], env, f)
    if code:
        raise RuntimeError(f"v16 GPU tests failed on GPU {card}, see {log}")
    check_tests(out)
    print(f"GPU {card} passed three v16 unit tests")


def launch(out, job, card, identifier):
    # Let utilization counters settle after the preceding probe or benchmark.
    time.sleep(2)
    samples = []
    for i in range(4):
        if i:
            time.sleep(1)
        current, row = sample(card)
        if current != identifier:
            raise RuntimeError(f"GPU identity changed on card {card}")
        samples.append(row)
    env = dict(os.environ, CARD=str(card), CUDA_VISIBLE_DEVICES=identifier)
    record = dict(job=job, card=card, visible=hashlib.sha256(identifier.encode()).hexdigest(),
                  samples=samples, launched=True)
    print(f"Starting {job} on GPU {card}: {samples}")
    log = out / f"{job}.log"
    repeat = job.endswith("_repeat")
    if job == "micro":
        cmd = [sys.executable, "-m", "results.reuse16.micro", "--model", env["QWEN7"],
               "--out", out / "micro.json"]
    else:
        control = job.removesuffix("_repeat")
        stage = {"direct": "vs-direct16", "tile": "vs-tile"}.get(control, "reuse")
        suite = job if stage == "reuse" else ("repeat" if repeat else "main")
        target = out / ("native" if stage == "reuse" else control)
        cmd = ["bash", ROOT / "benchmark.sh", stage, suite, "cuda"]
        if repeat:
            cmd.append(target)
    with log.open("x") as f:
        code = run_gpu(cmd, env, f)
    record["exit_code"] = code
    (out / f"{job}.launch.json").write_text(json.dumps(record) + "\n", encoding="utf-8")
    if code:
        raise RuntimeError(f"{job} failed, see {log}")
    if job != "micro" and not repeat:
        # benchmark.sh always makes a fresh directory. Merge only completed suites.
        with log.open(encoding="utf-8") as f:
            _, marker, path = f.readline().strip().partition("Saving reports to ")
        source = Path(path)
        if not marker or source.parent != Path("runs") or not source.name.startswith(f"{stage}_{suite}_"):
            raise RuntimeError(f"cannot locate new benchmark reports in {log}")
        target.mkdir(exist_ok=True)
        for src in source.glob(f"{suite}_*.json"):
            with src.open("rb") as original, (target / src.name).open("xb") as copy:
                shutil.copyfileobj(original, copy)
    print(f"Finished {job}")
    return record


def check_fresh(out):
    # verify.py already checks v11-v15. Also reject the two complete timed
    # reports from the interrupted v16 run, including swaps of either arm.
    import verify as v

    seen = set()
    for n in (1, 24):
        report = v.v12.read(ROOT / "direct" / f"main_inc{n}.json")
        v.base.fields(report, revision=16, native="direct", new_tokens=n, pairs=12, complete=True)
        for case in report["cases"]:
            v.v11.check_fresh(case, seen)
    for path, _, job in v.manifest(out / "native", out / "direct", out / "tile",
                                    ("main", "replica"), False, repeats=True):
        if job and job["pairs"] > 0:
            for case in v.v12.read(path)["cases"]:
                v.v11.check_fresh(case, seen)


def verify(out):
    import check_extra

    check_tests(out)
    check_fresh(out)
    command = [sys.executable, "-S", ROOT / "verify.py", out / "native",
               "--direct", out / "direct", "--tile", out / "tile",
               "--repeats", "--require-profile", "--details"]
    subprocess.run(command, check=True)
    # Redirect only new measurements. Keep prior-version references and source
    # fingerprints rooted at the checkout, including the archived HIP compile.
    archived = check_extra.read

    def read(name):
        if name.startswith("../"):
            return archived(name)
        return json.loads((out / name).read_text(encoding="utf-8"))

    config = check_extra.configurations()
    if any(job.get("exit_code") != 0 for job in read("load.json")["launches"]):
        raise ValueError("failed or incomplete CUDA job")
    with patch.object(check_extra, "read", read):
        check_extra.micro(check_extra.launches(), config)
    check_extra.hip(config)
    print(f"Complete v16 verification passed for {out}. See above for actual speedups.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--probe-only", action="store_true", help="only run a BF16 CUDA smoke test")
    group.add_argument("--verify", type=Path, metavar="DIR", help="recheck one completed run offline")
    parser.add_argument("cards", type=int, nargs="*", help="two nvidia-smi GPU indices")
    args = parser.parse_args()
    if args.verify:
        if args.cards:
            parser.error("--verify does not take GPU indices")
        return verify(args.verify)
    if len(args.cards) != 2 or min(args.cards) < 0 or len(set(args.cards)) != 2:
        parser.error("select two different nonnegative GPU indices")
    model = os.getenv("QWEN7")
    if not args.probe_only and not (model and (Path(model) / "config.json").is_file()):
        parser.error("set QWEN7 to the local Qwen2.5-7B checkpoint")
    with ThreadPoolExecutor(max_workers=2) as pool:
        ids = list(pool.map(probe, args.cards))
        if len(set(ids)) != 2:
            raise RuntimeError("two distinct physical GPUs required")
        if args.probe_only:
            return
        Path("runs").mkdir(exist_ok=True)
        out = Path(tempfile.mkdtemp(prefix="resume16_", dir="runs"))
        print(f"New run: {out}")
        gpu_tests(out, args.cards[0], ids[0])
        records = []
        # One job per card. Each repeat runs after its own first run on the other GPU.
        for jobs in (("main", "replica"), ("direct", "tile"),
                     ("tile_repeat", "direct_repeat"), ("micro",)):
            pending = [pool.submit(launch, out, job, args.cards[i], ids[i])
                       for i, job in enumerate(jobs)]
            records.extend(f.result() for f in pending)
    data = dict(fields=["utilization_pct", "free_MiB", "power_W"], interval_seconds=1,
                limits=dict(max_utilization_pct=15, min_free_MiB=40000, max_power_W=130),
                launches=records)
    (out / "load.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    verify(out)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        raise SystemExit(str(exc)) from None
