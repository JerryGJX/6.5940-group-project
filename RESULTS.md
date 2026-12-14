# Accelerating PEAR Inference · recorded results

## Kernel × drafter
Each cell is **decode tok/s ± sample SD** across runs, followed by **tokens/verify step**. Each run uses the same 16 conversations. Speedup compares the last cell to the first on each GPU.

| GPU | Execution path | Original DFlash2 | Tuned DFlash2 | Combined |
|---|---|---:|---:|---:|
| GB300 | BF16 KV | 752.73 ± 7.23 / 3.243 | 902.50 ± 17.74 / 3.892 | — |
| GB300 | FP8 KV | 790.68 ± 5.47 / 3.247 | 923.88 ± 9.88 / 3.796 | **1.227×** |
| RTX 5090 | Previous kernel | 219.87 ± 3.87 / 3.221 | 258.71 ± 0.04 / 3.744 | — |
| RTX 5090 | Optimized kernel | 246.65 ± 3.33 / 3.147 | 298.56 ± 0.05 / 3.795 | **1.358×** |
| RTX PRO 6000 | vLLM, FP8 KV | 147.38 ± 0.88 / 3.314 | 170.56 ± 2.63 / 3.858 | — |
| RTX PRO 6000 | Megakernel, FP8 KV | 230.41 ± 2.89 / 3.207 | 273.73 ± 2.45 / 3.809 | **1.857×** |

Additional controls (original → tuned, tok/s):

- GB300, vLLM BF16 KV (one run): 299.84 → 363.36
- GB300, vLLM FP8 KV (one run): 296.41 → 367.33
- RTX PRO 6000, megakernel BF16 KV (three runs): 222.61 → 271.38

## DFlash2 on the optimized path
Same kernel and KV format within each pair. Accepted length includes all accepted drafts plus one bonus token. It can slightly exceed delivered tokens/step at the output limit.

| GPU | Drafter | Accepted length | Server ms/step | Decode tok/s | Draft gain |
|---|---|---:|---:|---:|---:|
| GB300 | original | 3.249 | 4.106 | 790.68 | — |
| GB300 | tuned | 3.800 | 4.109 | 923.88 | +16.85% |
| RTX 5090 | original | 3.150 | 12.761 | 246.65 | — |
| RTX 5090 | tuned | 3.798 | 12.710 | 298.56 | +21.04% |
| RTX PRO 6000 | original | 3.210 | 13.919 | 230.41 | — |
| RTX PRO 6000 | tuned | 3.813 | 13.916 | 273.73 | +18.80% |

## Verify step time
Reduction in mean milliseconds per step (five rounds). Positive is faster. These comparisons use different baselines and are not additive.

| GPU | Change | 8 production contexts | 1,024 tokens | 32,768 | 131,072 |
|---|---|---:|---:|---:|---:|
| RTX 5090 | All changes | +12.33% | +12.43% | +12.40% | +11.49% |
| RTX 5090 | Pacer warp | +11.46% | +11.64% | +11.50% | +10.25% |
| RTX 5090 | Early draft reads | +0.55% | +0.60% | +0.56% | +0.33% |
| RTX 5090 | Three-part SiLU branch | -0.08% | -0.07% | -0.06% | -0.15% |
| RTX PRO 6000 | Pacer warp | — | +13.16% | +12.46% | +9.99% |
| RTX PRO 6000 | FP8 vs BF16 KV | — | -0.10% | +4.70% | +14.75% |

The 5090's 170 SMs split all 5,440 stages evenly. The three-part path is dormant; its small differences are noise.

## DFlash2 replay
Accepted length = 1 + accepted draft tokens / verify steps, pooled over paired turns.

| Suite | Turns per drafter | Original | Tuned | Gain |
|---|---:|---:|---:|---:|
| LIBERO | 192 | 3.338 | 4.353 | +30.4% |
| RoboDojo | 192 | 3.259 | 4.211 | +29.2% |
| LIBERO-Plus | 96 | 3.289 | 4.274 | +29.9% |
| LIBERO-Pro | 96 | 3.279 | 4.140 | +26.3% |
| SO-101 (12 prompts × 2) | 24 | 3.011 | 3.429 | +13.9% |

## Closed-loop simulation on GB300
All episodes count, including failures and timeouts. The small sample does not establish equal task success.

| Simulator | Arm | Successes | Median episode (s) | Thinking s / 1k tokens |
|---|---|---:|---:|---:|
| LIBERO | Original | 17/21 | 30.3 | 1.57 |
| LIBERO | Tuned draft | 19/21 | 25.2 | 1.23 |
| LIBERO | Tuned draft + FP8 KV | 20/21 | 22.7 | 1.15 |
| RoboDojo | Original | 13/16 | 70.6 | 1.46 |
| RoboDojo | Tuned draft | 13/16 | 67.5 | 1.18 |
| RoboDojo | Tuned draft + FP8 KV | 13/16 | 58.8 | 1.08 |
