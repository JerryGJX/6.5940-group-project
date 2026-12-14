"""Analyze recorded counters or a fresh GPU run. Does not start a model."""

import argparse
import csv
import json
from collections import defaultdict
from html import escape
from math import isfinite
from pathlib import Path
from statistics import mean, median, stdev

ROOT = Path(__file__).resolve().parent
PLATFORMS = {
    "GB300": {"bf16kv": "BF16 KV", "fp8kv": "FP8 KV"},
    "RTX 5090": {"k_base": "Previous kernel", "k_opt": "Optimized kernel"},
    "RTX PRO 6000": {"vllm_fp8": "vLLM, FP8 KV", "mk_fp8": "Megakernel, FP8 KV"},
}
DRAFTS = ("original", "tuned")


def read(name):
    with (ROOT / "data" / name).open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def grouped(rows, *fields):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[f] for f in fields)].append(row)
    return dict(groups)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def pooled(rows):
    """The first token belongs to prefill. The last proposal can run past the stop token."""
    tokens = steps = accepted = ms = 0
    for row in rows:
        n, k, a = (int(row[key]) for key in ("decode_tokens", "steps", "accepted"))
        elapsed = float(row["decode_ms"])
        check(isfinite(elapsed) and elapsed > 0, "Invalid decode time")
        check(0 < k <= n <= k + a <= n + 7 and a <= 7 * k, "Invalid DFlash counters")
        tokens += n
        steps += k
        accepted += a
        ms += elapsed
    return dict(
        tok_s=1000 * tokens / ms,
        tokens_per_step=tokens / steps,
        accepted_length=1 + accepted / steps,
        step_ms=ms / steps,
    )


def aggregate(runs):
    values = [pooled(rows) for rows in runs]
    result = {key: mean(row[key] for row in values) for key in values[0]}
    result["tok_s_sd"] = stdev(row["tok_s"] for row in values) if len(values) > 1 else None
    return result


def factorial():
    rows = read("requests.csv")
    cells = grouped(rows, "gpu", "kernel", "draft")
    check(len(rows) == 800 and len(cells) == 18, "Incomplete factorial data")
    extras = {"GB300": ("vllm_bf16", "vllm_fp8"), "RTX PRO 6000": ("mk_bf16",)}
    reference = {}
    results = {}
    for gpu, primary in PLATFORMS.items():
        for kernel in (*primary, *extras.get(gpu, ())):
            repeats = (4 if kernel in primary else 1) if gpu == "GB300" else 3
            for draft in DRAFTS:
                key = (gpu, kernel, draft)
                runs = grouped(cells[key], "round")
                check(len(runs) == repeats, f"Missing run: {key}")
                for requests in runs.values():
                    ids = sorted(int(r["prompt"]) for r in requests)
                    check(ids == list(range(16)), f"Missing or duplicate prompt: {key}")
                    for r in requests:
                        length = int(r["input_tokens"])
                        check(reference.setdefault(r["prompt"], length) == length, "Prompt length changed")
                results[key] = aggregate(runs.values())
    return results


def throughput_table():
    results = factorial()
    lines = [
        "## Kernel × drafter",
        "Each cell is **decode tok/s ± sample SD** across runs, followed by **tokens/verify step**. "
        "Each run uses the same 16 conversations. Speedup compares the last cell to the first on each GPU.",
        "",
        "| GPU | Execution path | Original DFlash2 | Tuned DFlash2 | Combined |",
        "|---|---|---:|---:|---:|",
    ]
    for gpu, kernels in PLATFORMS.items():
        first = results[gpu, next(iter(kernels)), "original"]["tok_s"]
        for i, (kernel, label) in enumerate(kernels.items()):
            cells = []
            for draft in DRAFTS:
                m = results[gpu, kernel, draft]
                cells.append(f"{m['tok_s']:.2f} ± {m['tok_s_sd']:.2f} / {m['tokens_per_step']:.3f}")
            ratio = f"**{results[gpu, kernel, 'tuned']['tok_s'] / first:.3f}×**" if i else "—"
            lines.append(f"| {gpu} | {label} | {' | '.join(cells)} | {ratio} |")
    lines.extend(["", "Additional controls (original → tuned, tok/s):", ""])
    for gpu, kernel in [("GB300", "vllm_bf16"), ("GB300", "vllm_fp8"), ("RTX PRO 6000", "mk_bf16")]:
        rates = [results[gpu, kernel, d]["tok_s"] for d in DRAFTS]
        label = {"vllm_bf16": "vLLM BF16 KV", "vllm_fp8": "vLLM FP8 KV", "mk_bf16": "megakernel BF16 KV"}[
            kernel
        ]
        lines.append(
            f"- {gpu}, {label} ({'one run' if gpu == 'GB300' else 'three runs'}): {rates[0]:.2f} → {rates[1]:.2f}"
        )
    lines.extend(
        [
            "",
            "## DFlash2 on the optimized path",
            "Same kernel and KV format within each pair. Accepted length includes all accepted drafts plus "
            "one bonus token. It can slightly exceed delivered tokens/step at the output limit.",
            "",
            "| GPU | Drafter | Accepted length | Server ms/step | Decode tok/s | Draft gain |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for gpu, kernels in PLATFORMS.items():
        kernel = list(kernels)[1]
        baseline = results[gpu, kernel, "original"]["tok_s"]
        for draft in DRAFTS:
            m = results[gpu, kernel, draft]
            gain = f"{m['tok_s'] / baseline - 1:+.2%}" if draft == "tuned" else "—"
            lines.append(
                f"| {gpu} | {draft} | {m['accepted_length']:.3f} | {m['step_ms']:.3f} | {m['tok_s']:.2f} | {gain} |"
            )
    return lines


def ablations():
    lines = [
        "## Verify step time",
        "Reduction in mean milliseconds per step (five rounds). Positive is faster. "
        "These comparisons use different baselines and are not additive.",
        "",
        "| GPU | Change | 8 production contexts | 1,024 tokens | 32,768 | 131,072 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    times = {}
    for r in read("steps.csv"):
        key = (r["gpu"], r["arm"], int(r["context"]))
        values = [float(r[f"ms{i}"]) for i in range(1, 6)]
        check(key not in times and all(isfinite(x) and x > 0 for x in values), "Invalid timing")
        times[key] = mean(values)
    check(len(times) == 104, "Missing step times")
    production = (8003, 12011, 15980, 24727, 28548, 38162, 43325, 55947)
    for gpu, label, base, opt in [
        ("RTX 5090", "All changes", "base_main", "shipped"),
        ("RTX 5090", "Pacer warp", "no_pacer", "ab_ctrl"),
        ("RTX 5090", "Early draft reads", "no_early", "ab_ctrl"),
        ("RTX 5090", "Three-part SiLU branch", "no_silu3", "ab_ctrl"),
        ("RTX PRO 6000", "Pacer warp", "pace_off", "pace_on"),
        ("RTX PRO 6000", "FP8 vs BF16 KV", "kv_bf16", "kv_fp8"),
    ]:
        gains = []
        for contexts in (production, (1024,), (32768,), (131072,)):
            if contexts == production and gpu != "RTX 5090":
                gains.append("—")
                continue
            old, new = (mean(times[gpu, arm, n] for n in contexts) for arm in (base, opt))
            gains.append(f"{1 - new / old:+.2%}")
        lines.append(f"| {gpu} | {label} | " + " | ".join(gains) + " |")
    lines += [
        "",
        "The 5090's 170 SMs split all 5,440 stages evenly. The three-part path is dormant; its small differences are noise.",
    ]
    return lines


def replay():
    runs = grouped(read("replay.csv"), "suite", "draft")
    lines = [
        "## DFlash2 replay",
        "Accepted length = 1 + accepted draft tokens / verify steps, pooled over paired turns.",
        "",
        "| Suite | Turns per drafter | Original | Tuned | Gain |",
        "|---|---:|---:|---:|---:|",
    ]
    for suite, name, n in [
        ("libero", "LIBERO", 192),
        ("robodojo", "RoboDojo", 192),
        ("libero_plus", "LIBERO-Plus", 96),
        ("libero_pro", "LIBERO-Pro", 96),
        ("so101", "SO-101 (12 prompts × 2)", 24),
    ]:
        lengths = []
        pairs = {}
        for draft in DRAFTS:
            turns = runs[suite, draft]
            check(sorted(int(t["pair"]) for t in turns) == list(range(n)), f"Unpaired replay: {suite}")
            for t in turns:
                check(pairs.setdefault(t["pair"], t["input_tokens"]) == t["input_tokens"], "Different inputs")
                check(
                    0 <= int(t["accepted"]) <= 7 * int(t["steps"]) and int(t["steps"]) > 0, "Invalid replay"
                )
            lengths.append(1 + sum(int(t["accepted"]) for t in turns) / sum(int(t["steps"]) for t in turns))
        a, b = lengths
        lines.append(f"| {name} | {n} | {a:.3f} | {b:.3f} | {b / a - 1:+.1%} |")
    return lines


def episodes():
    groups = grouped(read("episodes.csv"), "suite", "arm")
    lines = [
        "## Closed-loop simulation on GB300",
        "All episodes count, including failures and timeouts. The small sample does not establish equal task success.",
        "",
        "| Simulator | Arm | Successes | Median episode (s) | Thinking s / 1k tokens |",
        "|---|---|---:|---:|---:|",
    ]
    for suite, name, n in [("libero", "LIBERO", 21), ("robodojo", "RoboDojo", 16)]:
        for arm, label in zip("ABC", ["Original", "Tuned draft", "Tuned draft + FP8 KV"]):
            rows = groups[suite, arm]
            check(sorted(int(r["slot"]) for r in rows) == list(range(n)), f"Missing episode: {suite}/{arm}")
            successes = sum(int(r["success"]) for r in rows)
            duration = median(float(r["episode_s"]) for r in rows)
            cost = 1000 * sum(float(r["thinking_s"]) for r in rows) / sum(int(r["generated"]) for r in rows)
            lines.append(f"| {name} | {label} | {successes}/{n} | {duration:.1f} | {cost:.2f} |")
    return lines


def recorded():
    sections = [throughput_table(), ablations(), replay(), episodes()]
    report = "# Accelerating PEAR Inference · recorded results\n\n" + "\n\n".join(
        "\n".join(s) for s in sections
    )
    (ROOT / "RESULTS.md").write_text(report + "\n", encoding="utf-8")
    print(report)


def chart(directory, results, ablation):
    """One dependency-free graphic per GPU run, with a zero baseline."""
    key, unit = (
        ("step_ms", "Server ms/step · lower is better")
        if ablation
        else ("tok_s", "Decode tok/s · higher is better")
    )
    maximum = max(m[key] for m in results.values())
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 {62 + len(results) * 40}" font-family="sans-serif">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="16" y="28" font-weight="bold">{unit}</text>',
    ]
    for i, (label, metrics) in enumerate(results.items()):
        value = metrics[key]
        y = 48 + 40 * i
        color = (
            "#971c39" if label.endswith("/tuned") or label.startswith(("ab_ctrl/", "fp8kv/")) else "#516578"
        )
        svg.extend(
            [
                f'<text x="16" y="{y + 17}">{escape(label)}</text>',
                f'<rect x="230" y="{y}" width="{430 * value / maximum:.1f}" height="22" fill="{color}"/>',
                f'<text x="740" y="{y + 17}" text-anchor="end">{value:.3f}</text>',
            ]
        )
    (directory / "comparison.svg").write_text("\n".join([*svg, "</svg>"]), encoding="utf-8")


def live(directory):
    """Require a complete, paired measurement matrix before publishing a comparison."""
    config = json.loads((directory / "run.json").read_text())
    with (directory / "requests.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    per_cell = grouped(rows, "kernel", "draft")
    cells = [(k, d) for k, _, d in config["cells"]]
    check(
        set(per_cell) == set(cells) and all(r["gpu"] == config["gpu"] for r in rows), "Wrong experiment cells"
    )
    ablation = config["experiment"] == "ablation"
    results = {}
    lengths = {}
    for kernel, draft in cells:
        runs = grouped(per_cell[kernel, draft], "round")
        check(set(runs) == {(str(i),) for i in range(1, config["rounds"] + 1)}, "Incomplete rounds")
        for requests in runs.values():
            check(
                [int(r["prompt"]) for r in requests] == list(range(config["count"])),
                "Missing or duplicate prompt",
            )
            for r in requests:
                if ablation:
                    check(
                        int(r["input_tokens"]) == config["contexts"][int(r["prompt"])]
                        and int(r["decode_tokens"]) == config["max_tokens"] - 1,
                        "Incorrect ablation length",
                    )
                check(
                    lengths.setdefault(r["prompt"], r["input_tokens"]) == r["input_tokens"],
                    "Prompt length changed",
                )
        name = f"{kernel}/{draft}"
        results[name] = aggregate(runs.values())
        if ablation:
            results[name]["by_context"] = {
                str(n): aggregate([[run[i]] for run in runs.values()])
                for i, n in enumerate(config["contexts"])
            }
    first, last = list(results)[0], list(results)[-1]
    summary = dict(config, results=results)
    lines = [
        f"# {config['gpu']} · {config['experiment']} · {config['workload']}",
        f"{config['rounds']} round(s), {config['count']} requests per run. Server timing, excluding prefill.",
        "",
        "| Kernel / drafter | tok/s | SD | Delivered/step | Accepted length | ms/step |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label, m in results.items():
        sd = "—" if m["tok_s_sd"] is None else f"{m['tok_s_sd']:.2f}"
        lines.append(
            f"| {label} | {m['tok_s']:.2f} | {sd} | {m['tokens_per_step']:.3f} | "
            f"{m['accepted_length']:.3f} | {m['step_ms']:.3f} |"
        )
    if ablation:
        switched = cells[0][0] == "ab_ctrl"
        lines.extend(
            [
                "",
                "## Server ms per verify step by starting context",
                (
                    "Parentheses: step reduction from enabling the omitted feature vs that column."
                    if switched
                    else "Parentheses: step reduction from switching BF16 KV to FP8 KV."
                ),
                "",
                "| Tokens | " + " | ".join(results) + " |",
                "|---:|" + "---:|" * len(results),
            ]
        )
        summary["step_reduction"] = {}
        for n in config["contexts"]:
            times = [m["by_context"][str(n)]["step_ms"] for m in results.values()]
            gains = [1 - times[0] / t if switched else 1 - t / times[0] for t in times[1:]]
            summary["step_reduction"][str(n)] = dict(zip(list(results)[1:], gains))
            columns = [f"{times[0]:.3f}"] + [f"{t:.3f} ({g:+.2%})" for t, g in zip(times[1:], gains)]
            lines.append(f"| {n} | " + " | ".join(columns) + " |")
    else:
        gains = {
            k: results[f"{k}/tuned"]["tok_s"] / results[f"{k}/original"]["tok_s"]
            for k, d in cells
            if d == "original"
        }
        summary["drafter_speedup"] = gains
        for k, ratio in gains.items():
            lines.append(f"\nTuned vs original on `{k}`: **{ratio:.3f}×**.")
        if config["experiment"] == "factorial":
            summary["combined_speedup"] = results[last]["tok_s"] / results[first]["tok_s"]
            lines.append(f"\nCombined ({last} vs {first}): **{summary['combined_speedup']:.3f}×**.")
    chart(directory, results, ablation)
    report = "\n".join(lines) + "\n\n![Comparison](comparison.svg)\n"
    (directory / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    (directory / "RESULTS.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory", nargs="?", type=Path, help="live run directory; omit for the archived measurements"
    )
    args = parser.parse_args()
    if args.directory:
        live(args.directory)
    else:
        recorded()
