"""Run the kernel × DFlash2 experiment on one GPU. Never commands a robot."""

import argparse
import base64
import csv
import hashlib
import json
import os
import random
import re
import shutil
import signal
import socket
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from analyze import DRAFTS, PLATFORMS, ROOT, check, live, pooled

PEAR = "https://github.com/mit-han-lab/pear.git"
RTX = "d7a1c866e6fcf8a1481f1e3f513a45347072349e"
RECIPES = {
    "gb300": (
        "GB300",
        "b8dbee647068c3e5bfec389e7236d0b29174e6ef",
        "2f29e9a61267473cff958ccb70afcc7d5cb6681f",
    ),
    "rtx5090": ("RTX 5090", "c17176df31f59b59044470c9e566ce417432a7d5", RTX),
    "rtxpro6000": ("RTX PRO 6000", RTX, RTX),
}
MODELS = {
    "target": ("mit-han-lab/Qwen3.8-27B-PEAR-NVFP4", "550e58fc944fce57739253a9a880b7615177acc5"),
    "original": ("z-lab/Qwen3.8-27B-DFlash2", "50307d4c4cde6860d4eee73e2547cd786fe8e8a4"),
    "tuned": ("mit-han-lab/Qwen3.8-27B-PEAR-DFlash2", "25ecb81d5f895f0787e3d4c4cda836e064a2867f"),
}
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))
SWITCHES = ("ab_ctrl", "no_pacer", "no_early", "no_silu3")
LAUNCHER = "examples/models/qwen3_8_27b_pear/deploy/run_server.sh"
SHARD_BYTES = {
    "target": [9965652544, 9985757064, 1120887264],
    "original": [3848817896],
    "tuned": [3848817920],
}


def matrix(gpu, experiment):
    label, base, opt = RECIPES[gpu]
    baseline, optimized = PLATFORMS[label]
    if experiment == "ablation":
        # Hold the drafter and source revision fixed. The newer GB300 revision supports both KV formats.
        arms = SWITCHES if gpu == "rtx5090" else ("bf16kv", "fp8kv")
        return [(arm, opt, "original") for arm in arms]
    paths = [(optimized, opt)]
    if experiment == "factorial":
        paths.insert(0, (baseline, base))
    return [(k, rev, d) for k, rev in paths for d in DRAFTS]


def prompts(directory):
    if directory:
        cases = []
        for line in (ROOT / "data/prompts.sha256").read_text().splitlines():
            digest, length, name = line.split()
            spec = json.loads((directory / f"{name}.json").read_text())
            encoded = json.dumps(spec["original"], sort_keys=True).encode()
            check(hashlib.sha256(encoded).hexdigest() == digest, f"Wrong conversation: {name}")
            check(spec["served_prompt_tokens"] == int(length), f"Wrong prompt length: {name}")
            cases.append((spec["original"], int(length)))
        check(len(cases) == 16, "Incomplete original workload")
        return cases
    cases = []
    for name, task in [
        ("fruit", "Put the fruits in the box."),
        ("blocks", "Align the four blocks in a row."),
    ]:
        image = base64.b64encode((ROOT / "data" / f"{name}.jpg").read_bytes()).decode()
        content = [
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image}"}},
            {
                "type": "text",
                "text": f"{task} Describe the scene and reason through a plan for the two arms.",
            },
        ]
        cases.append(([{"role": "user", "content": content}], None))
    return cases


@dataclass
class Runtime:
    work: Path
    trees: dict
    models: dict
    server: Path
    compiled: Path
    fast: bool


def runtime(gpu, cells, fast):
    """Fast mode accepts explicit local inputs or the cache populated by the public setup."""
    _, _, opt = RECIPES[gpu]
    work = Path(os.getenv("PEAR_CACHE", ROOT / ".cache")).expanduser().resolve() / "pear-65940" / opt

    def local(key, default):
        value = os.getenv("PEAR_" + key) if fast else None
        return Path(value).expanduser().resolve() if value else default

    trees = {rev: local("OPT_SRC" if rev == opt else "BASE_SRC", work / rev) for _, rev, _ in cells}
    models = {k: local(k.upper(), work / k) for k in sorted({"target"} | {c[2] for c in cells})}
    return Runtime(
        work,
        trees,
        models,
        local("SERVER_ENV", work / "envs/server"),
        local("COMPILE_CACHE", work / "compiled"),
        fast,
    )


def validate_local(rt):
    """No installs, Hub access or Git fetches. Sizes detect partial downloads and swapped drafters."""
    check(os.access(rt.server / "bin/python", os.X_OK), f"Missing server Python in {rt.server}")
    for rev, tree in rt.trees.items():
        check((tree / LAUNCHER).is_file(), f"Missing PEAR launcher in {tree}")
        if (tree / ".git").exists():
            head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=tree, text=True).strip()
        else:
            marker = tree / ".commit"
            check(marker.is_file(), f"Exported PEAR source requires a .commit file: {tree}")
            head = marker.read_text().strip().removeprefix("commit ")
        check(head == rev, f"Expected PEAR {rev}, got {head} in {tree}")
    for name, directory in rt.models.items():
        check((directory / "config.json").is_file(), f"Missing {name} config in {directory}")
        for i, size in enumerate(SHARD_BYTES[name], 1):
            file = directory / (
                f"model-{i:05d}-of-00003.safetensors" if name == "target" else "model.safetensors"
            )
            check(
                file.is_file() and file.stat().st_size == size, f"Missing or incorrect {name} shard: {file}"
            )
    print("Local inputs checked. Skipping downloads and installation.", flush=True)


def prepare(rt, cells):
    """Fetch immutable source trees and install PEAR's server environment once, outside the project sources."""
    if rt.fast:
        validate_local(rt)
        return
    work = rt.work
    work.mkdir(parents=True, exist_ok=True)
    for rev, tree in rt.trees.items():
        if not tree.exists():
            with tempfile.TemporaryDirectory(dir=work) as tmp:
                subprocess.run(["git", "init", "-q"], cwd=tmp, check=True)
                subprocess.run(["git", "fetch", "--depth=1", PEAR, rev], cwd=tmp, check=True)
                subprocess.run(["git", "checkout", "-q", "--detach", rev], cwd=tmp, check=True)
                Path(tmp).rename(tree)
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=tree, text=True).strip()
        check(head == rev, f"Unexpected PEAR revision: {head}")
    env = dict(os.environ, WORK_DIR=str(work))
    server = rt.server / "bin"
    if not (work / ".installed").exists() or not (server / "hf").is_file():
        subprocess.run(["bash", "scripts/install.sh", "server"], cwd=work / cells[-1][1], env=env, check=True)
        (work / ".installed").touch()
    for name, directory in rt.models.items():
        repo, revision = MODELS[name]
        subprocess.run(
            [server / "hf", "download", repo, "--revision", revision, "--local-dir", directory],
            check=True,
        )


def overrides(kernel):
    if kernel == "vllm_fp8":
        return ["kernels=null", "engine.kv_cache_dtype=fp8_e4m3"]
    if kernel in ("fp8kv", "mk_fp8"):
        return ["engine.kv_cache_dtype=fp8_e4m3"]
    return []  # The stock 5090 recipes both default to FP8; the stock GB300 recipe defaults to BF16.


@contextmanager
def sources(rt, cells):
    trees = rt.trees
    if cells[0][0] not in SWITCHES:
        yield trees
        return
    # Never patch a shared checkout. Use the same switched source for control and leave-one-out builds.
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copytree(
            trees[RTX], tmp, dirs_exist_ok=True, ignore=shutil.ignore_patterns(".git", "__pycache__")
        )
        subprocess.run(["git", "apply", ROOT / "ablations/rtx5090.patch"], cwd=tmp, check=True)
        yield {RTX: Path(tmp)}


@contextmanager
def serve(rt, gpu, kernel, tree, draft, run):
    run.mkdir()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    env = dict(
        os.environ,
        WORK_DIR=str(rt.work),
        PYTHONPATH=str(tree),
        GPU=gpu,
        MODEL=str(rt.models["target"]),
        DRAFT=str(rt.models[draft]),
        PORT=str(port),
        NAME="qwen3_8_27b",
        RUN=str(run),
        LOCAL_DIR=str(rt.compiled / gpu / kernel),
        SERVER_ENV=str(rt.server),
        TINYML_ARM=kernel,
    )
    if rt.fast:
        env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    for key in ("TORCH_EXTENSIONS_DIR", "TRITON_CACHE_DIR", "VLLM_CACHE_ROOT", "TORCHINDUCTOR_CACHE_DIR"):
        env.pop(key, None)
    cmd = [
        "bash",
        LAUNCHER,
        "server.host=127.0.0.1",
        *overrides(kernel),
    ]
    with (run / "server.log").open("w") as log:
        proc = subprocess.Popen(
            cmd, cwd=tree, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            deadline = time.monotonic() + 1800
            while proc.poll() is None and time.monotonic() < deadline:
                try:
                    with HTTP.open(url + "/health", timeout=3) as response:
                        if response.status == 200:
                            break
                except (urllib.error.URLError, TimeoutError):
                    time.sleep(2)
            else:
                raise RuntimeError(f"PEAR failed to start. See {log.name}")
            if kernel in SWITCHES:
                check(
                    f"TinyML verified {kernel}:" in Path(log.name).read_text(errors="replace"),
                    f"Missing compiled 5090 build confirmation: {log.name}",
                )
            yield url
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=45)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()


def counters(url):
    names = (
        "request_decode_time_seconds_count",
        "request_decode_time_seconds_sum",
        "spec_decode_num_drafts_total",
        "spec_decode_num_accepted_tokens_total",
    )
    with HTTP.open(url + "/metrics", timeout=15) as res:
        text = res.read().decode()
    values = []
    for name in names:
        matches = re.findall(rf"^vllm:{name}(?:\{{[^}}]*\}})?\s+(\S+)", text, re.M)
        check(matches, f"Missing server metric: {name}")
        values.append(sum(map(float, matches)))
    return values


def measure(url, case, limit):
    messages, expected = case
    body = dict(
        model="qwen3_8_27b",
        temperature=1.0,
        top_p=0.95,
        top_k=-1,
        seed=0,
        max_tokens=limit,
        stream=True,
        stream_options={"include_usage": True},
    )
    if messages is None:
        rng = random.Random(f"0/4/{expected}")
        body.update(prompt=[rng.randrange(1000, 150000) for _ in range(expected)], ignore_eos=True)
        endpoint = "/v1/completions"
    else:
        body["messages"] = messages
        endpoint = "/v1/chat/completions"
    request = urllib.request.Request(
        url + endpoint, json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    before = counters(url)
    usage = None
    with HTTP.open(request, timeout=900) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                break
            event = json.loads(payload)
            check("error" not in event, "Server reported an error")
            usage = event.get("usage") or usage
        else:
            raise RuntimeError("Incomplete event stream")
    check(usage and usage["completion_tokens"] > 1, "Insufficient output")
    check(expected is None or usage["prompt_tokens"] == expected, "Prompt length mismatch")
    check(messages is not None or usage["completion_tokens"] == limit, "Short ablation output")
    for _ in range(50):
        finished, sec, steps, accepted = [b - a for a, b in zip(before, counters(url))]
        if finished:
            break
        time.sleep(0.1)
    check(
        finished == 1 and steps.is_integer() and accepted.is_integer(),
        "Missing or contaminated server metrics",
    )
    return dict(
        input_tokens=usage["prompt_tokens"],
        decode_tokens=usage["completion_tokens"] - 1,
        steps=int(steps),
        accepted=int(accepted),
        decode_ms=sec * 1000,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gpu", choices=RECIPES)
    parser.add_argument("--experiment", choices=("factorial", "dflash", "ablation"), default="factorial")
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--prompts", type=Path, help="Optional directory of the 16 original rendered chats")
    parser.add_argument(
        "--contexts", type=int, nargs="+", help="Ablation input lengths (default 1024 32768 131072)"
    )
    parser.add_argument("--plan", action="store_true", help="Show the matrix without downloads or GPU use")
    parser.add_argument(
        "--fast", action="store_true", help="Use cached inputs only; no downloads or installation"
    )
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("Need at least one round")
    gpu = RECIPES[args.gpu][0]
    cells = matrix(args.gpu, args.experiment)
    rt = runtime(args.gpu, cells, args.fast)
    if args.experiment == "ablation":
        if args.prompts:
            parser.error("Ablations use fixed token contexts, not chat prompts")
        contexts = args.contexts or [1024, 32768, 131072]
        if len(set(contexts)) != len(contexts) or not all(1 <= n <= 187000 for n in contexts):
            parser.error("Specify unique context lengths in 1..187000")
        cases = [(None, n) for n in contexts]
        workload, limit = "synthetic token IDs", 160
    else:
        if args.contexts:
            parser.error("--contexts is only for ablation")
        contexts = []
        cases = prompts(args.prompts)
        workload, limit = ("16 verified chats" if args.prompts else "two demo frames"), 2048
    print(f"{gpu}: {workload}, {len(cases)} prompts × {len(cells)} cells × {args.rounds} round(s)")
    for k, rev, d in cells:
        print(k, rev, MODELS[d][0], *overrides(k), flush=True)
    if args.plan:
        if rt.fast:
            validate_local(rt)
        return
    gpu_id = os.getenv("GPU_INDEX") or os.getenv("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    device = subprocess.check_output(
        ["nvidia-smi", "-i", gpu_id, "--query-gpu=name", "--format=csv,noheader"], text=True
    ).strip()
    expected = "b300" if args.gpu == "gb300" else args.gpu
    check(
        expected in device.lower().replace(" ", ""), f"Unexpected device: {device}. Set GPU_INDEX explicitly."
    )
    os.environ["GPU_INDEX"] = gpu_id
    prepare(rt, cells)
    (ROOT / "live").mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(dir=ROOT / "live", prefix=args.gpu + "-"))
    print(f"Live logs and measurements: {out}", flush=True)
    config = dict(
        gpu=gpu,
        setup="local inputs" if rt.fast else "public setup",
        experiment=args.experiment,
        workload=workload,
        cells=cells,
        rounds=args.rounds,
        count=len(cases),
        contexts=contexts,
        max_tokens=limit,
        models={key: MODELS[key] for key in sorted({"target"} | {c[2] for c in cells})},
    )
    (out / "run.json").write_text(json.dumps(config, indent=2) + "\n")
    with sources(rt, cells) as trees, (out / "requests.csv").open("w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames="gpu kernel draft round prompt input_tokens decode_tokens steps accepted decode_ms".split(),
        )
        writer.writeheader()
        for i in range(args.rounds):
            offset = i % len(cells)
            order = cells[offset:] + cells[:offset]
            if i % 2 and len(cells) > 2:
                order.reverse()
            for kernel, rev, draft in order:
                tag = f"r{i + 1}-{kernel}-{draft}"
                print(f"Running {tag}", flush=True)
                with serve(rt, args.gpu, kernel, trees[rev], draft, out / tag) as url:
                    measure(url, (None, 1000), 32)
                    rows = [measure(url, case, limit) for case in cases]
                stats = pooled(rows)
                for index, row in enumerate(rows):
                    writer.writerow(
                        dict(gpu=gpu, kernel=kernel, draft=draft, round=i + 1, prompt=index, **row)
                    )
                file.flush()
                print(
                    f"{tag}: {stats['tok_s']:.2f} tok/s, {stats['accepted_length']:.3f} accepted length, "
                    f"{stats['step_ms']:.3f} ms/step",
                    flush=True,
                )
    live(out)


if __name__ == "__main__":
    main()
