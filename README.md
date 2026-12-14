# Accelerating PEAR Inference

MIT 6.5940 · TinyML and Efficient Deep Learning Computing · Fall 2026

Zhilei Bei, Junxian Guo, Keya Hu, Haoyu Xiong<br>
*All authors contributed equally. Names are listed alphabetically by surname, with no implied ranking.*

We speed up a 27B robot reasoning model in two ways: a fused GPU kernel shortens
each verification step, and a DFlash2 drafter tuned on PEAR rollouts gets more
tokens accepted per step. We measure one robot session at a time.

**[Results and ablations](RESULTS.md) · [PEAR source](https://github.com/mit-han-lab/pear)**

![Two real-robot tasks side by side: putting fruit in a box and aligning four blocks](data/demo_preview.gif)

**Full demo** (92 seconds, 1080p, silent) · [Compressed MP4 · 9.4 MB](https://raw.githubusercontent.com/JerryGJX/6.5940-group-project/master/tinyml_demo_web.mp4) · [Original MP4 · 28.7 MB](https://raw.githubusercontent.com/JerryGJX/6.5940-group-project/master/tinyml_demo.mp4)

The full video shows the robot's camera views and model actions. Footage plays
at 2× speed for presentation; the speedups below come from server measurements.

## Run on one GPU

```bash
bash run.sh rtx5090
```

Choose `rtx5090`, `rtxpro6000` or `gb300`. The default experiment compares
baseline and optimized kernels, each with the original and tuned
drafter. The script fetches pinned PEAR sources and weights, installs PEAR's
server environment, then starts a fresh local server per configuration. No robot,
simulator or training job is involved.

The default workload uses two public camera views from the video, **not**
the original 16 conversations behind the reported numbers.
Each run writes `live/<run>/RESULTS.md`, `comparison.svg`, `summary.json`,
the request counters and the configuration. It never falls back to recorded data.

- Linux, Python 3.10+, one matching NVIDIA GPU with a CUDA 13-compatible driver,
  `nvidia-smi`, Git, Bash, curl, taskset, a C++ compiler and internet access.
- Allow ~29 GB for weights, plus the server environment and build caches.
  Set `GPU_INDEX` to select a card or `PEAR_CACHE` to use a different disk.
- Add `--plan` to inspect a run without downloading or running anything on the GPU.
  `--rounds N` repeats the experiment in rotating order (default: one round).
- On Slurm, allocate CPUs local to the selected GPU. The PEAR launcher calls
  `taskset`; a restrictive CPU mask can prevent it from starting.

### Reuse a local installation

```bash
bash run.sh rtx5090 --fast --plan     # preflight only
bash run.sh rtx5090 --fast            # no installation or model download
```

`--fast` uses a previous run's cache and stops on missing inputs. To reuse an
existing installation instead, set `PEAR_SERVER_ENV` (the server venv),
`PEAR_TARGET`, `PEAR_ORIGINAL` and `PEAR_TUNED` (local checkpoint directories),
and `PEAR_OPT_SRC` and `PEAR_BASE_SRC` (the pinned PEAR trees below). Only
distinct, required sources and models are checked. Exported trees need a
`.commit` file containing their full revision. The preflight checks revisions
and shard sizes, not file contents; use trusted inputs.

Set `PEAR_COMPILE_CACHE` to a persistent local directory to keep separate
`<gpu>/<kernel>` caches. First use can still take several minutes to compile.

### DFlash2 timing only

```bash
bash run.sh rtx5090 --experiment dflash --rounds 3
```

This runs only the two optimized-kernel configurations, holding the target,
KV format, prompts and sampling settings fixed. It reports decode tok/s,
accepted length, delivered tokens per step and server milliseconds per step.
The tuned checkpoint was trained on roughly 14k PEAR rollouts from LIBERO and
RoboDojo, for eight epochs with peak learning rate 0.0012 and cosine decay.
We benchmark the released weights, not the training process.

### Kernel ablations

```bash
bash run.sh rtx5090 --experiment ablation --rounds 5
bash run.sh rtxpro6000 --experiment ablation --contexts 1024 32768 131072
```

Use the command for your GPU. On RTX 5090, [the ablation patch](ablations/rtx5090.patch)
adds switches to a temporary PEAR copy. Each build checks its compiled configuration:
all features on, then one at a time without the pacer warp, early draft reads or
the three-part SiLU branch. The last is a negative control on the 170-SM 5090.
On RTX PRO 6000 and GB300 the ablation compares BF16 and FP8 KV on one revision.

Each configuration uses the original drafter, deterministic token-ID prompts
(1,024, 32,768 and 131,072 tokens by default) and 160 generated tokens.
This measures **server time per verify step** during decode, including scheduling
and a growing context. It is distinct from the archived fixed-context kernel
microbenchmarks. Do not add the individual reductions.

## Recorded results

| One GPU | Baseline + original draft | Optimized + tuned draft | Speedup |
|---|---:|---:|---:|
| GB300 | 752.73 tok/s | 923.88 tok/s | 1.227× |
| RTX 5090 | 219.87 tok/s | 298.56 tok/s | 1.358× |
| RTX PRO 6000 | 147.38 tok/s | 273.73 tok/s | 1.857× |

The [full tables](RESULTS.md) use 16 multi-turn LIBERO conversations with
camera frames. These inputs are not distributed here. If you have the original
rendered `point_00.json` through `point_15.json`, add `--prompts DIR` to the
factorial or DFlash2 command. The runner verifies `original` (OpenAI messages)
and `served_prompt_tokens` against the [shared input manifest](data/prompts.sha256).

**Analysis only:** `python3 analyze.py` rebuilds [RESULTS.md](RESULTS.md) from
the bundled measurements. `python3 analyze.py live/<run>` reanalyzes a finished
GPU run. Neither command performs inference.

## Reproduction details

We use [PEAR NVFP4](https://huggingface.co/mit-han-lab/Qwen3.8-27B-PEAR-NVFP4)
with [original](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2) or
[tuned DFlash2](https://huggingface.co/mit-han-lab/Qwen3.8-27B-PEAR-DFlash2).
The project uses public [PEAR](https://github.com/mit-han-lab/pear) as a dependency,
not a vendored copy. Full model and code revisions are in [benchmark.py](benchmark.py).

| GPU | Baseline | Optimized |
|---|---|---|
| GB300 | [BF16 KV](https://github.com/mit-han-lab/pear/tree/b8dbee647068c3e5bfec389e7236d0b29174e6ef) | [FP8 KV](https://github.com/mit-han-lab/pear/tree/2f29e9a61267473cff958ccb70afcc7d5cb6681f) |
| RTX 5090 | [Earlier megakernel](https://github.com/mit-han-lab/pear/tree/c17176df31f59b59044470c9e566ce417432a7d5) | [Optimized megakernel](https://github.com/mit-han-lab/pear/tree/d7a1c866e6fcf8a1481f1e3f513a45347072349e) (both FP8 KV) |
| RTX PRO 6000 | Native vLLM (`kernels=null`) | [PEAR megakernel](https://github.com/mit-han-lab/pear/tree/d7a1c866e6fcf8a1481f1e3f513a45347072349e) (both FP8 KV) |

- **Requests:** 800 measurements across 50 runs, including controls. Seven drafts,
  temperature 1, top-p 0.95, seed 0, at most 2,048 output tokens. Per run, divide
  tokens after the first by server decode seconds or verify steps. Accepted
  length is `1 + accepted drafts / steps`; the last block can be truncated.
  Pool counters within a run, then average runs (four on GB300, three on RTX;
  GB300 native controls once). The original GB300 runs rotated across four devices;
  this script uses one card at a time.
- **Kernel timing:** five interleaved repetitions per build and context. Fixed-context
  step reductions are not application speedups. `ab_ctrl` is the switch-enabled
  build with all optimizations on; each `no_*` build disables the indicated feature.
- **Replay and simulation:** 600 paired replay observations and 111 closed-loop
  episodes. LIBERO-Plus and LIBERO-Pro were held out of drafter training. SO-101
  replay is distinct from the dual-arm video. These samples do not establish
  unchanged task success.

The patch modifies [PEAR's RTX 5090 sources](https://github.com/mit-han-lab/pear/tree/d7a1c866e6fcf8a1481f1e3f513a45347072349e/pear/models/qwen3_5/deploy/rtx_blackwell/nvfp4/rtx5090)
under the [upstream Apache 2.0 license](PEAR-LICENSE.txt). Checkpoint terms are on the respective model pages.
