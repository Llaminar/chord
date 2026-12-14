# Chord v6.1 · Phase 2 head-to-head

[T4 measurements](t4_v61_evidence.json) · [CPU measurements](cpu_v61_evidence.json) · [Phase 1 controls](cpu_dense_evidence.json) · [Runner](run_v61_benchmark.py) · [T4 notebook](colab_t4_chord_v61_head_to_head.ipynb)

## Colab Tesla T4 findings (commit `c192538`)

All five architectures (`StdDense`, `RevDense`, `ChordV61`, `ChordV61_Mon2`, `ChordV61_NoPtr`) passed **10/10 synthetic gates on Tesla T4**, replicating the CPU flagship result and completing the `T4` and `T5` gates for `Mon2` and `NoPtr`. On **TinyStories (`1,500` steps = `24.58M` tokens, `d=256, L=6`)**, `ChordV61` (`2.03M` total / `0.98M` body — `4.93×` smaller non-embedding body than `StdDense`'s `4.82M` body) showed a real short-context capacity gap (`N=512` PPL `11.648` vs `7.899`) alongside strong length extrapolation (`N=1024` PPL **improved** to `11.429` vs `StdDense`'s degraded `10.722`) and `100/100` consistent directional entity retention across `400`-token gaps (`16.7×` outside its `W=24` window) where full quadratic `StdDense` faded to noise.

### T4 preflight, WY Delta speedup, and `6.25×` lattice-reversible VRAM

- **Clos-Monarch `T7` witness (`d=16`):** 2-factor rank `1` / residual `1.0` vs 3-factor rank `4` / residual `0.0`.
- **Chunkwise WY Gated Delta (`B=2, H=4, N=512, d_h=32, cs=16`):** max forward error `2.38e-7`, max grad error `7.63e-6`, **`26.2×` forward** (`283.3 ms -> 10.8 ms`) and **`34.5×` forward+backward** (`792.0 ms -> 23.0 ms`) speedup on T4.
- **Window locality & pointer erasure:** `outside_window_max = 0.0` at `W=16` and `W=24`; forced low keep gate drops copy boost from `1.9563` to `1.98e-6`.
- **`int64` modular-lattice rails (`scale = 2^30`):** **`0` changed integers** across random and basis inputs for all 4 Chord variants in both FP32 (`global_rel = 2.70e-7..3.00e-7`) and AMP FP16 (`global_rel = 4.09e-4..6.54e-4`).
- **T4 VRAM probe (`d=256, L=6, batch=32, N=512`, AMP FP16):** Enabling `--lattice-backward` cut peak allocated VRAM by **`6.23×–6.25×`** for **`+35%` step time** (matching the theoretical `8P / 6P = 1.33×` replay ratio):

| Chunk size | `--lattice-backward` | T4 step time | Peak VRAM | VRAM vs standard |
|---:|---|---:|---:|---:|
| `16` | Off (stored activations) | `968.7 ms` | `7.60 GB` | `1.00×` |
| `16` | On (integer replay) | `1,303.3 ms` | `1.22 GB` | **`6.23×` smaller** |
| `32` | Off (stored activations) | `938.6 ms` | `7.37 GB` | `1.00×` |
| `32` | On (integer replay) | `1,268.3 ms` | `1.18 GB` | **`6.25×` smaller** |

### T4 5-model synthetic head-to-head (`T1–T5`, `25m 06s` total, `0` skipped updates)

| Metric | Gate | StdDense | RevDense | ChordV61 | ChordV61_Mon2 | ChordV61_NoPtr |
|---|---|---:|---:|---:|---:|---:|
| **Passed / tested** | 10 total | **10/10** | **10/10** | **10/10** | **10/10** | **10/10** |
| Synthetic parameters | — | 848,000 | 848,000 | 263,338 | 246,954 | 262,304 |
| Q/K/V/O compression | — | 1.00× | 1.00× | 4.00× | 5.33× | 4.00× |
| T1 M=16 / M=24 / M=32 oldest | each ≥98% | 100 / 100 / 100% | 100 / 100 / 100% | 100 / 100 / 100% | 100 / 100 / 100% | 100 / 100 / 99.22% |
| T1 N=384 long / fixed gap | — | 100 / 100% | 100 / 100% | 100 / 100% | 100 / 100% | 99.61 / 100% |
| T2_rev acc / layer-2 swap flip | ≥95% / ≥95% | 100 / 100% | 100 / 100% | 100 / 100% | 100 / 100% | 100 / 100% |
| T3_near acc / pair | ≥95% / ≥90% | 99.61 / 99.22% | 100 / 100% | 99.80 / 99.61% | 100 / 100% | 99.80 / 99.61% |
| T3_far acc / pair | ≥95% / ≥90% | 99.41 / 98.83% | 100 / 100% | 96.68 / 93.36% | 98.05 / 96.09% | 99.02 / 98.05% |
| T4 count / mean / empty FP | ≥95 / ≥95 / ≤2% | 100 / 99.55 / 0% | 100 / 100 / 0% | 100 / 100 / 0% | 100 / 100 / 0% | 100 / 100 / 0% |
| T4 dup count / dup zero | ≥90% / ≥90% | 100 / 100% | 100 / 100% | 100 / 100% | 100 / 98.44% | 100 / 99.61% |
| T4 mean MAE | — | 0.00516 | 0.000275 | 0.00171 | 0.000750 | 0.00143 |
| T5 worst fork | ≥98% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| T5 reset_logit_shift | — | 2.7099 | 1.9017 | 1.2588 | 0.6376 | 0.4857 |

- Every `O(d^(3/2))` Chord arm passed all `10/10` gates at `3.2×–3.4×` fewer total parameters than Dense and cut `T5` pre-reset logit leakage `2.2×–5.6×` (`NoPtr` `0.486` vs `StdDense` `2.710`).
- Just as on CPU, 2-factor `ChordV61_Mon2` matched or slightly edged 3-factor `ChordV61` on `T3_far` (`98.05%` vs `96.68%`) and `T4` MAE (`0.00075` vs `0.00171`) at `d=128`; `T7` slice rank guarantees expressivity on an adversarial slice rather than automatic small-width advantage.

### T4 TinyStories & `96 / 160 / 400`-token counterfactuals (`1,500` steps = `24.58M` tokens, `d=256, L=6`)

All three arms (`StdDense`, `ChordV61`, `ChordV61_NoPtr`) completed all `1,500` steps on bit-for-bit identical code and TinyStories cache SHA-256 (`micro_batch=32`, AMP FP16, `0` skipped updates; Chord arms ran with stored activations for throughput). Phase 1 `2,500`-step dense (`40.96M` tokens) is shown for counterfactual reference.

| Metric | StdDense (1,500 st) | ChordV61 (1,500 st) | ChordV61_NoPtr (1,500 st) | Phase 1 StdDense (2,500 st) |
|---|---:|---:|---:|---:|
| Total / Body params (`emb = 1.05M`) | 5.87M / 4.82M | 2.03M / 0.98M (`4.93×`) | 2.02M / 0.98M (`4.94×`) | 5.87M / 4.82M |
| Q/K/V/O & FFN compression | `1.00×` / `1.00×` | `5.33×` / `4.89×` | `5.33×` / `4.89×` | `1.00×` / `1.00×` |
| Wall-clock (eager PyTorch, T4) | `375.7 s` | `1,481.7 s` (`3.94×`) | `1,315.2 s` (`3.50×`) | `622.7 s` |
| Val PPL `N=512` (`CE`) | **7.899** (`2.0668`) | **11.648** (`2.4551`) | 12.335 (`2.5124`) | **6.664** (`1.8967`) |
| Val PPL `N=1024` (`CE`) | **10.722** (`2.3723`) | **11.429** (`2.4362`) | 12.140 (`2.4965`) | 10.367 (`2.3386`) |
| Extrapolation `N=512 -> 1024` | `+2.823` (`+35.7%` worse) | **`-0.219` (`-1.9%` better)** | **`-0.195` (`-1.6%` better)** | `+3.703` (`+55.6%` worse) |
| Gap `96` `ΔD` (`both_agent` / `P(diff<0)`) | `-1.395 ± 0.904` (`0%` / `100%`) | `-1.365 ± 0.429` (`0%` / `100%`) | `-0.699 ± 0.296` (`0%` / `100%`) | `+1.529 ± 1.193` (`48%` / `3%`) |
| Gap `160` `ΔD` (`both_agent` / `P(diff<0)`) | `+0.051 ± 0.171` (`5%` / `38%`) | **`-1.216 ± 0.373`** (`0%` / `100%`) | **`-0.589 ± 0.277`** (`0%` / `100%`) | — |
| Gap `400` `ΔD` (`both_agent` / `P(diff<0)`) | `+0.006 ± 0.005` (`0%` / `10%`) | **`-0.774 ± 0.245`** (`0%` / `100%`) | **`-0.322 ± 0.151`** (`0%` / `100%`) | `+0.003 ± 0.005` (`0%` / `32%`) |

### T4 per-operator CUDA profile (`B=32, N=512, d=256, L=6`, AMP FP16, fwd+bwd)

| Operator (`×6` layers) | StdDense | ChordV61 | Observation |
|---|---:|---:|---|
| `StructSwiGLU_FFN` vs `Dense_SwiGLU_FFN` | `28.2 ms` | **`280.7 ms`** | **`10.0×` slower** for `4.89×` fewer FLOPs (`16×16` tiles + 3× HBM transposes) |
| `ClosMonarch_QKVO` | *(in `Dense_Attn`)* | **`238.1 ms`** | Combined Clos-Monarch = `518.8 ms` (`60%` of body runtime) |
| `ChunkDelta` (`cs=16` / `cs=32`) | — | `221.8 ms` / `174.1 ms` | `cs=32` cuts `48 ms`; FP32 `solve_triangular` + serial chunk loop |
| `WindowRead_W24` vs `Dense_Attn` | `155.0 ms` | `82.0 ms` | Competitive even in eager FP32 |
| `Pointer_S1` (+ CPU `last_2_successors`) | — | `48.0 ms` (+ `~28 ms` sync) | `ids.tolist()` Python loop stalls GPU every step |

**Honest takeaways from the complete 3-arm T4 TinyStories test:**

1. **Zero pointer drag at BPE prose scale (reversing Track D's byte-level result):** Removing the erasable `S=1` Copy Pointer (`-3,086` params = `0.15%`) **hurt** TinyStories validation PPL at both lengths (`11.648 -> 12.335` at `N=512`, `11.429 -> 12.140` at `N=1024`, `+0.057/+0.060` nats worse) and halved long-range directional retention (`-1.365 -> -0.699` at gap 96, `-0.774 -> -0.322` at gap 400). Unlike byte-level `V=256` where ASCII collisions dominate, BPE `V=4096` content tokens make the erasable `S=1` pointer a net win on real language modeling.
2. **Delta alone carries 400-token memory (`100/100` pairs):** Even with **zero pointer** (`ChordV61_NoPtr`), `W=24` sliding window + `O(N)` Contractive Gated Delta retained `100/100` consistent directional separation at gap `160` (`-0.589`, `11.5×` `StdDense`) and gap `400` (`-0.322`, `21.2σ`, `54×` `StdDense` `+0.006` and `119×` 2,500-step `StdDense` `+0.003`), while improving on `N=512 -> 1024` extrapolation (`12.335 -> 12.140`). Adding the pointer doubled that signal (`-0.774`, `31.5σ`) and cut PPL by `0.69`.
3. **True root causes of the `N=512` PPL gap (`11.65` vs `7.90`) & `3.94×` slowdown:** With pointer drag ruled out, the gap decomposes into (i) **`4.93×` fewer body parameters** at fixed `d=256` (`0.98M` vs `4.82M`), (ii) **unbalanced `Clos3` initialization (`b3 *= 0.32` vs unit `b1, b2`) + `3.65×` AdamW effective-LR deficit + `3×` weight-decay Schatten-`2/3` amplification**, (iii) **`CausalKeyConv` disabled in prose** + unnormalized/ungated `window + delta` sum, and (iv) **tiny `16×16` unfused `ClosMonarch` GEMMs (`518.8 ms` = `60%` of runtime)**. Positive semantic agent-vs-recipient binding (`ΔD > 0`) in prose also remains unproven until an equal-parameter `2,500`-step run flips the sign of `ΔD` positive.

## CPU findings

**ChordV61 passed 10/10 synthetic gates at d=128 with 263,338 parameters.** Each dense control used 848,000. The flagship used one quarter of the dense Q/K/V/O parameters and 31.1% of the total parameters. The three-factor T7 advantage did not produce a win over the two-factor model on the shared gates.

The table uses the final updates from 13 new Chord fits and the [frozen Phase 1 measurements](cpu_dense_evidence.json). All 9,100 full-width optimizer updates ran on CPU in FP32 with zero skipped updates. The schedule, learning rates, base seed 4099, streams and evaluation sizes were unchanged. Each arm has one seed per task. A dash marks a diagnostic without a threshold or a fit outside the tested subset. The ablation denominators cover only their tested gates.

| Metric | Gate | StdDense | RevDense | ChordV61 | Mon2 | NoPtr | DenseProj |
|---|---|---:|---:|---:|---:|---:|---:|
| **Passed / tested** | 10 total | **10/10** | **10/10** | **10/10** | **7/7** | **8/8** | **2/2** |
| T1 M=16 | oldest / random ≥98% | 100.00% / 100.00% | 100.00% / 100.00% | 100.00% / 100.00% | 100.00% / 100.00% | 100.00% / 100.00% | — |
| T1 M=24 | oldest / random ≥98% | 100.00% / 100.00% | 100.00% / 100.00% | 100.00% / 100.00% | 100.00% / 100.00% | 100.00% / 100.00% | — |
| T1 M=32 | oldest / random ≥98% | 100.00% / 100.00% | 100.00% / 100.00% | 100.00% / 100.00% | 100.00% / 100.00% | 99.22% / 100.00% | — |
| T2_rev | accuracy ≥95% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | — |
| T2_rev layer 2 | swap flip ≥95% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | — |
| T3 near | accuracy ≥95% / pair ≥90% | 99.61% / 99.22% | 100.00% / 100.00% | 99.80% / 99.61% | 100.00% / 100.00% | 99.80% / 99.61% | — |
| T3 far | accuracy ≥95% / pair ≥90% | 99.41% / 98.83% | 100.00% / 100.00% | 96.68% / 93.36% | 98.05% / 96.09% | 99.02% / 98.05% | — |
| T4 | count / mean ≥95%, FP ≤2% | 100.00% / 100.00% / 0.00% | 100.00% / 100.00% / 0.00% | 100.00% / 100.00% / 0.00% | — | — | 100.00% / 99.55% / 0.00% |
| T4 duplicates | count / zero ≥90% | 100.00% / 100.00% | 100.00% / 100.00% | 100.00% / 96.88% | — | — | 100.00% / 94.14% |
| T5 | worst fork ≥98% | 100.00% | 100.00% | 100.00% | — | 100.00% | — |
| T1 N=384 long / fixed gap | — | 100.00% / 100.00% | 100.00% / 100.00% | 100.00% / 100.00% | 100.00% / 100.00% | 99.61% / 100.00% | — |
| T2_rev both forks / mean patch | — | 100.00% / 44.53% | 100.00% / 51.17% | 100.00% / 55.47% | 100.00% / 39.84% | 100.00% / 51.17% | — |
| T4 mean MAE | — | 3.29248e-05 | 0.000213093 | 0.00599102 | — | — | 0.00378188 |
| T5 mean | — | 100.00% | 100.00% | 100.00% | — | 100.00% | — |
| T5 reset logit shift | — | 2.3736 | 2.3066 | 1.255 | — | 0.47925 | — |

| Last 100 updates, CE | StdDense | RevDense | ChordV61 | Mon2 | NoPtr | DenseProj |
|---|---:|---:|---:|---:|---:|---:|
| T1 | 0.000161 | 0.0001691 | 0.0004439 | 0.0004316 | 0.02239 | — |
| T2_rev | 1.059e-05 | 5.448e-05 | 5.19e-05 | 0.000156 | 0.01913 | — |
| T3 | 0.0001316 | 9.297e-05 | 0.0004718 | 0.0004078 | 0.0002843 | — |
| T4 | 7.733e-05 | 0.0005604 | 0.002444 | — | — | 0.001976 |
| T5 | 1.905e-05 | 2.768e-05 | 4.127e-06 | — | 1.286e-05 | — |

Training CE excludes the intermediate T2 objective. The flagship's final 100-step CE was higher than both controls on T1, T3 and T4, between the controls on T2_rev, and lower than both on T5.

### What the gates leave out

- **T1 and T2_rev.** ChordV61 matched the dense controls on all lookups, both length-384 probes, both forks and the layer-2 query swap. All 256 query swaps flipped to the alternate answer. Swapping only table-1 B states or table-2 C states produced zero flips. The query swap reduced the gold-versus-alternate margin by 24.29 on average, compared with 28.50 for StdDense and 26.87 for RevDense. Mon2 matched the flagship on every gated T1 and T2 probe. NoPtr missed two of 256 oldest lookups at M=32 and one long-gap lookup at N=384.
- **T3.** ChordV61 missed one of 256 near pairs, beating StdDense and falling short of RevDense. At the far gap it missed 17 pairs. StdDense missed three, RevDense zero, Mon2 ten and NoPtr five. The slice-rank result alone cannot predict retrieval performance.
- **T4.** ChordV61 got every individual count and mean label right, but missed eight duplicate-zero pairs. Its conditional numeric mean MAE was 0.005991, compared with 0.0000329 and 0.000213 for the dense controls. The separate DenseProj check also cleared both gates, with lower MAE than ChordV61 and fewer correct duplicate-zero pairs. These results leave room for error in the shared mixer even with dense projections.
- **T5.** All seven forks were perfect. Changing pre-reset payloads still moved the logits. The flagship's average shift of 1.2550 was lower than both dense controls and higher than NoPtr's 0.4793. The split matters. On RESET A the flagship was worse at 1.0924 versus 0.4363 / 0.4943. On RESET B it was better at 1.4176 versus 4.3108 / 4.1189. The forced-gate test below establishes pointer attenuation. The trained network retained measurable sensitivity.

### Numerical audit

The self-test measured zero changed integers on both rails for random sequences and basis vectors in all four variants. Maximum relative gradient error across parameter and rail gradients was 4.90×10⁻⁶ with and without the supervised split. The Delta checks included a nonmultiple chunk tail, an exact reset and a full overwrite. Across chunk sizes 16 and 32, the largest absolute forward error was 3.88×10⁻⁷ and the largest gradient error was 5.25×10⁻⁶. Out-of-window influence was exactly zero at both widths. Driving the keep gate low reduced the isolated copy bonus from 1.9563 to 1.98×10⁻⁶.

The default full fits used integer shears and stored-activation STE. Separate inverse-replay training covered five full-width updates per flagship task and all 42 two-step smoke fits with the appropriate reversible flags. In the full-width five-step comparison, loss differed by at most 1.91×10⁻⁶ and gradient norm by at most 9.54×10⁻⁷. The final code reproduced all 13 stored-activation fits' first five learning rates, losses and gradient norms exactly. The JSON records both source snapshots, the stream hashes and the post-fit Delta comparison after replacing per-chunk slices with a single unbind.

For a standalone CPU Delta measurement at B=2, H=4, N=512 and d_h=32, the median of five trials was 37.27 ms sequential versus 5.34 ms chunkwise for forward (6.97×). Forward plus backward took 211.88 ms versus 18.28 ms (11.59×). Only the combined measurement reached the 10–20× target. These ratios do not measure whole-model throughput or T4 performance.

## What the ablations measure

| Model | Q/K/V/O | SwiGLU | Pointer | Synthetic parameters | Q/K/V/O ratio vs StdDense |
|---|---|---|---|---:|---:|
| StdDense | Dense | Dense | Off | 848,000 | 1.00× |
| RevDense | Dense | Dense | Off | 848,000 | 1.00× |
| ChordV61 | Three factors | Three factors | On | 263,338 | 4.00× |
| ChordV61_Mon2 | Two factors | Three factors | On | 246,954 | 5.33× |
| ChordV61_NoPtr | Three factors | Three factors | Off | 262,304 | 4.00× |
| ChordV61_DenseProj | Dense | Dense | On | 902,314 | 1.00× |

All Chord arms use two full-width rails, four heads, the same local and Delta branches, and a SwiGLU hidden width of 3d. The frozen dense baselines use 352 hidden units at d=128 and 704 at d=256. The two-factor ablation changes only the four mixer projections. Models train on the same batches from the same seeds. Changing the parameterization changes the initialization draws.

### Projections and the T7 witness

For d = ab with balanced factors a ≤ b, the square map is `B3 Pᵀ B2 P B1`. B1 and B3 each contain b independent a×a matrices. B2 contains a independent b×b matrices. Batched products and transposes apply these factors directly. The three-leg cost is d(2a+b), or O(d^(3/2)) at balanced widths. Omitting B3 gives d(a+b). The synthetic projection costs 4,096 parameters compared with 16,384 dense. At d=256 the counts are 12,288 and 65,536, a 5.33× ratio. This ratio describes Q/K/V/O. Embeddings, the vocabulary head and memory operations have their own costs.

Independent orthogonal square legs preserve norms at initialization. The rectangular layers stack three independent maps and scale the sum of three input branches by 1/√3. The model then applies the output scaling used by the dense controls. Synthetic Q and K start identical with separate parameters. T7 fixes input block zero and reads the first coordinate of every output block. Without B3, all those rows share one row of B1. With B3, the test routes coordinate j through switch j into output block j, then moves it to coordinate zero. At d=16 the measured ranks are 1 and 4. The corresponding 2×2 identity residuals are exactly 1 and 0. This witness measures representational capacity on one slice. Training determines how much of it is useful.

### Local attention, Delta memory and pointer

- **Window.** Tiled FP32 softmax includes the learned null key at index zero with zero value. Synthetic keys use the original depthwise causal convolution and partial RoPE. Each window recomputes the leftmost key taps with zero padding at that window's start. The local receptive field is exactly bounded by 4 × 15 = 60 positions. Prose uses full RoPE and 6 × 23 = 138 positions. Delta and the pointer can access older information.
- **Delta.** Each head reads the previous matrix before writing. It normalizes the unrotated queries and contextual keys, bounds values with tanh, and predicts contraction and write strength from the normalized input. The initial biases are +4 and 0. The contraction cap is 0.999. A batched FP32 unit lower triangular solve computes the value and key terms for all 16-token chunks. Explicit products handle zero forget gates without dividing by a vanishing prefix. Only the matrix state propagates serially between chunks. The O(N) sequence cost assumes a fixed window, chunk size and head width. Per-token memory work includes H matrices of size d_h × d_h.
- **Pointer.** Each token ID indexes the last two strictly past successors, updated in constant time per token. The plan comes solely from input IDs. Each layer compares live preceding contexts, decays bindings using differences of cumulative log keep probabilities and gates the resulting content. Keep and read biases start at +4.5 and −3. A separate two-entry copy bonus starts at zero and uses the first layer's attenuated slot weights. Clamping gives a tiny positive residual for a valid, strongly erased binding. A forced low keep gate tests the mechanism. Learned reset behavior of the whole network is measured separately by T5.
- **Reversibility.** Both training modes add rounded increments to int64 rails at scale 2³⁰ with modular wraparound. They preserve the exact integers across the layer-2 split. The default saves activations and uses straight-through gradients. `--lattice-backward` instead uses inverse replay of G then F, saving final integers and shared route data for each segment. Exact inversion requires the same parameters, inputs, precision and deterministic forward kernels. The bridge intervenes on the two rail values only. The recipient's IDs, pointer slots and first-layer copy bonus stay in the recipient world.

## Reproduce Phase 2

From this directory, with CPU PyTorch 2.14.1 and NumPy 2.2.6, use the following commands. The CPU fits used one thread per process and the untuned Phase 1 schedule. Training different fits concurrently affects elapsed times.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -Werror test_tasks_local.py
python -B models_dense.py --self-test
python -B models_chord_v61.py --self-test --benchmark-delta
python -B run_v61_benchmark.py --suite smoke --lattice-backward --reversible-backward \
  --models StdDense RevDense ChordV61 ChordV61_Mon2 ChordV61_NoPtr ChordV61_DenseProj --out smoke.json
python -B run_v61_benchmark.py --suite synth --models ChordV61 \
  --tasks T1 T2_rev T3 T4 T5 --out flagship.json
python -B run_v61_benchmark.py --suite synth --models ChordV61_Mon2 \
  --tasks T1 T2_rev T3 --out mon2.json
python -B run_v61_benchmark.py --suite synth --models ChordV61_NoPtr \
  --tasks T1 T2_rev T3 T5 --out noptr.json
python -B run_v61_benchmark.py --suite synth --models ChordV61_DenseProj \
  --tasks T4 --out denseproj.json
```

The runner defaults to StdDense, RevDense and ChordV61. Omitting `--tasks` includes the additional T2_fwd diagnostic. Use `--synth-steps-scale 1` for the original budgets. The JSON includes per-step losses, rates, norms, skipped updates, source hashes, all interventions, matched duplicate probes and both reset keys. Two-step smoke results have no gate scores.

## Colab T4 and TinyStories

[Open the Phase 2 notebook on main](https://colab.research.google.com/github/Llaminar/chord/blob/main/benchmarks/v6_1_colab/colab_t4_chord_v61_head_to_head.ipynb) after the files reach that branch. The five code cells print the GPU and checkout revision, run preflight, train the five default notebook arms, train the selected TinyStories arms and download `results_phase2_v61.json`. The notebook streams subprocess output and checks exit codes. It runs prose even if a synthetic gate fails. Set `run_prose = False` for a synthetic-only report. T4 timing, memory use and convergence require a GPU run.

To run both suites outside Colab, install `datasets` and `tokenizers` in addition to PyTorch and NumPy. Use matching source hashes, seed and backward settings for merging. The prose list may be a subset of the synthetic list. Lower the microbatch if memory is limited. Accumulation keeps the effective batch at 32.

```bash
python -B run_v61_benchmark.py --suite synth --tasks T1 T2_rev T3 T4 T5 --out phase2_synth.json
python -B run_v61_benchmark.py --suite prose --prose-steps 2500 --micro-batch 8 \
  --merge-from phase2_synth.json --out results_phase2_v61.json
```

The shared TinyStories protocol below specifies the tokenizer, validation targets and paired continuation scores. The CPU evidence covers synthetic learning. The LM smoke test uses random IDs and cannot establish perplexity or counterfactual performance.

---

## Phase 1 dense positive controls

**Both models passed all 10 synthetic gates on CPU.** These are single-seed FP32 results with the revised synthetic architecture and training objectives.

### Measured CPU results

[Exact measurements and training snapshot hashes](cpu_dense_evidence.json) come from separate fits on a Ryzen 7 4700U with PyTorch 2.14.1+cpu, Python 3.10.12, NumPy 2.2.6 and one compute thread per fit. The base seed was 4099. Each model had 848,000 trainable parameters at width 128. All measurements use the final step, with zero skipped updates. The training snapshots predate some refactoring and the ablation CLI. The final runner reproduced the input and label streams and the first five losses and gradient norms for each fit.

| Probe | Steps | StdDense | RevDense | Gate |
|---|---:|---:|---:|---|
| T1 oldest and random at each M | 200 | 100% on all six | 100% on all six | Each ≥98% |
| T1 length 384, extended gap / fixed gap | same | 100% / 100% | 100% / 100% | Diagnostic |
| T2_rev accuracy / both forks | 800 | 100% / 100% | 100% / 100% | Accuracy ≥95% |
| T2_rev layer 2 query swap to alternate | same | 100% | 100% | ≥95% |
| T2_fwd accuracy / query swap | 800 | 99.61% / 99.61% | 100% / 100% | Diagnostic |
| T3 near accuracy / both directions | 500 | 99.61% / 99.22% | 100% / 100% | ≥95% / ≥90% |
| T3 far accuracy / both directions | same | 99.41% / 98.83% | 100% / 100% | ≥95% / ≥90% |
| T4 count / nonempty mean / empty FP | 1,400 | 100% / 100% / 0% | 100% / 100% / 0% | ≥95% / ≥95% / ≤2% |
| T4 duplicate count / duplicate zero | same | 100% / 100% | 100% / 100% | Both ≥90% |
| T5 worst of seven forks | 900 | 100% | 100% | Each ≥98% |

T4 mean absolute error was 0.00003292 / 0.00021309. T5 reset logit shift **increased** to 2.3736 / 2.3066 from 0.7262 / 0.7736 in the first T4 run. Both models predict EMPTY correctly, but the logits still depend on the previous payload. The accuracy test cannot establish erasure.

### What changed the outcome

The two T4 reports show that models could predict the values present without reliably binding them to the query. In the second report, StdDense T1 cross-entropy for 16 keys averaged 1.842 short and 1.832 long over the last 500 updates. The expected entropy of the empirical value histogram is 1.826 nats. T3 fell to about 0.694 nats for both models. T2_rev averaged 1.267 for StdDense and 1.542 for RevDense. The aggregate T2 loss cannot identify the accuracy of each training mode.

### T1 and T3 need local information at the stored value

A first-layer key projected from a single value token lacks the preceding identifier. The original stack had to learn that association before later attention could retrieve it. A learned **causal depthwise convolution on keys** supplies this local context. Separate heads start with different time lags. Partial RoPE lets most coordinates compare content across distances. Neither operation uses token IDs or task labels.

The table below isolates changes to StdDense at width 128. Each short probe trained for 150 steps on four keys, gap 0, four queries and batch 8. The reported score is single-query random lookup on 128 fresh examples with 16 keys and gap 96. These diagnostic runs are separate from the full gates.

| Variant | Accuracy |
|---|---:|
| Untied, scaled initialization, ordinary keys, full RoPE | 17.97% |
| Same with RoPE base 1,000 | 20.31% |
| Aligned Q/K initialization and partial RoPE, no convolution | 18.75% |
| Add the initialized key convolution | 100% |
| Use full RoPE with the convolution | 80.47% |
| Use independent Q/K initialization with the convolution and partial RoPE | 99.22% |
| Retie input and output weights in the revised model | 100% |
| Use the old 0.02 matrix scale in the revised model | 100% |

With ordinary keys and 0.02 initialization, tying raised mean pairwise key-embedding cosine from 0.0036 to 0.587, versus 0.100 untied. Untying alone still scored 18.75%. Scaling up the matrices raised the initial first-block Q gradient norm from 0.046 to 2.040 in the untied control. Neither observation establishes a universal collapse or a fixed gradient multiplier.

At width 64 on four-key T1, a 300-step sweep of AdamW decay 0, 0.01, 0.05 and 0.1, peaks 0.001–0.003 and second betas 0.95 and 0.98 left ordinary-key training accuracy at 32–38% over the last 50 updates. The revised width-128 models also passed the 16-key diagnostic after 100 steps trained exclusively on 16, 24 and 32 keys with eight queries. Full-sequence next-token training on the short four-key probe gave 93.75% / 99.22%, compared with 100% / 100% for query-only training.

In a separate 250-step near-only T3 probe, adding the convolution raised StdDense held-out near accuracy from 53.13% to 99.22% at decay 0.01 and from 53.91% to 99.22% at 0.1. Far accuracy at 0.01 was still only 76.56% with near-only training. The final schedule includes both distances. The two Colab runs changed several factors together, so the historical contributions of AMP, role count and decay remain uncertain.

### T2 needs the first lookup to guide the second

These paired CPU fits used identical seeds, data, architecture and 800-step budgets. Each cell gives **accuracy / layer-2 query swap to alternate** on 256 histories.

| `--t2-supervision` | StdDense | RevDense |
|---|---:|---:|
| `query` | 21.88% / 1.95% | 68.75% / 0.39% |
| `alignment` | 48.05% / 5.47% | 50.78% / 8.59% |
| `contrastive` (default) | 100% / 100% | 100% / 100% |

All three optimize final C cross-entropy. Alignment adds 100 times the sum of two mean squared errors at layer 2, averaged across rails. The last query state targets the embedding of the intermediate B, and the prefix targets its input embeddings. Contrastive supervision also classifies B by cosine similarity to all 160 input embeddings at logit scale 12. These targets are detached. The ordinary forward pass computes the final logits from the model's own states before constructing the auxiliary loss. No intermediate answer is inserted, sampled or supplied to layers 3 and 4.

The intervention moves only the two query states after layer 2 from a donor where the two table-1 B writes exchanged places. Both RevDense rails move together. The score counts a flip only when the original prediction was correct and the patched prediction equals the donor's answer. All 256 predictions flipped for both models. Swapping only table-1 B or table-2 C states caused zero such flips. Averaging the two worlds' query states left 44.53% / 51.17% original accuracy. This is causal evidence for a query-mediated bridge under intermediate supervision. It does not show that final-answer loss alone discovers the same computation.

### Reproduce Phase 1 locally

Run from this directory with PyTorch 2.x and NumPy. Only the first command uses the standard library alone.

```bash
python3 -B -Werror test_tasks_local.py
python3 -B models_dense.py --self-test
python3 -B run_dense_positive_control.py --suite smoke --out smoke.json
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -B run_dense_positive_control.py --suite synth --out phase1_synth.json
```

Smoke uses two updates per tiny fit and random LM tokens. It makes no convergence claims. Use `--tasks T2_rev --t2-supervision query` or `--tasks T2_rev --t2-supervision alignment` with distinct output paths to repeat the ablations. Use `--models StdDense` or `--models RevDense` to run an arm separately. Task seeds are independent of the selected subset.

[Open the notebook on main](https://colab.research.google.com/github/Llaminar/chord/blob/main/benchmarks/v6_1_colab/colab_t4_dense_positive_control.ipynb) once the updated files are on that branch. Its five code cells default to T1, T2_rev, T3, T4 and T5. T2_fwd and prose are optional. Check the printed commit. The last cell downloads the report produced in this run even if an earlier combined report exists.

To add TinyStories locally, install `datasets` and `tokenizers` and use matching code, seed, models, alpha and backward settings.

```bash
python3 -B run_dense_positive_control.py --suite prose --merge-from phase1_synth.json --out results_phase1_dense.json
```

## Protocol for both controls and Phase 2

Each task starts fresh with the base seed plus its index in T1, T2_rev, T2_fwd, T3, T4, T5 order. Both arms share initialization, hyperparameters and batches. Training seeds are even. Evaluation seeds are fixed and odd. The generator test pins the original episode fingerprint. Final probes use 256 histories each except T4's stratified count and mean probes.

- **T1** trains on 4, 8, 16, 24 or 32 distinct keys with up to eight distinct queries. Gaps are 0–8 on 75% of batches and 80–128 otherwise. Evaluation uses one query, oldest and random keys separately at each of 16, 24 and 32 keys, with gap 96. Both length-384 diagnostics use 24 keys. One extends the gap to 335, the other pads before the table at fixed gap 96.
- **T2_rev** always puts A→B before B→C. Half the batches fix the separation at 24 and the rest draw from 0–24. Training uses the extra filler from the original length-matched format, giving 1–5 or 81–113 fillers after the tables. Evaluation fixes separation 24 and gap 96. Both training and evaluation use pure two-hop inputs without either one-hop marker. T2_fwd reverses the table order.
- **T3** keeps 16 roles with separate record and query vocabularies. All 88 training and 32 held-out unordered pairs are disjoint. Training uses both directions, with 75% near and 25% distant batches. Each evaluation distance covers every held-out pair and all four relations. Both directions share the records and use opposite codes. Near uses gap 0 and far uses 96.
- **T4 and T5** train with gaps 0–4 on 85% of batches and 80–112 otherwise. Both evaluate at gap 96. T4 balances counts and positive multiplicities. It tests 37 histories per count and 256 matched duplicate pairs per operation. Mean MAE conditions on the 13 numeric labels. Empty FP counts any non-EMPTY answer to an empty mean query. T5 balances seven forks and measures the maximum absolute reset-logit change per history, averaged over histories and reset keys.

Both synthetic backbones use four layers, four heads, pre-RMSNorm, SwiGLU, a learned null key with zero value, untied 160-way heads and FP32. Matrix initialization uses standard deviation 1/√fan-in with another 1/√(2 × depth) on attention and FFN output projections. Q and K start equal and train independently. Each projected key channel has five learned causal taps initialized near lags 1–4 by head. RoPE rotates 8 of 32 coordinates per head at base 10,000. RevDense clones the input, applies sequential attention and FFN shears scaled by 1/√depth and averages the two rails before final normalization.

Four width-16 local layers have a nominal span of 60 positions. A cached convolutional key can reach four positions earlier per layer. Even a span of 76 remains shorter than the 96-filler evaluation gap. Phase 2 restricts the local key inputs to the window for a strict 60-position bound.

AdamW uses betas (0.9, 0.98), decay 0.01, peak 0.001 for T2 and 0.002 otherwise. Batch size is 16 for T1–T3 and 24 for T4–T5. Warmup lasts 10% of the budget capped at 50 steps, followed by cosine decay to 10% of peak. Gradient norms are clipped at 1. The runner records per-step loss, auxiliary loss, learning rate, unclipped norm, skipped updates, hardware and source hashes. It evaluates a smaller sample every 500 steps and at the final step, then writes the full measurements atomically.

- `--synth-steps N` and `--synth-steps-scale F` change the budget. `--no-synth-fp32` enables experimental CUDA AMP. The default is FP32.
- `--reversible-backward` enables RevDense replay. `--alpha` overrides its shear scale. The self-test checks matched initial weights, causality, the null key, split execution and FP32 inversion and gradients, including replay across the supervised split. It requires rail error below 1e−5 and relative gradient error below 1e−3.
- Prose keeps the original 5,870,336-parameter tied model with width 256, six layers, full RoPE and 0.02 initialization. It uses CUDA FP16 autocast, effective batch 32, AdamW at peak 0.001 and decay 0.1. `--micro-batch` controls accumulation, `--prose-steps` defaults to 2,500 and `--cache-dir` defaults to `/tmp/chord_v6_1_cache`.

### TinyStories and directional edits

The runner streams the first 200,000 training stories and 2,000 validation candidates from [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories). It trains a 4,096-entry byte-level BPE on the first 10,000 training stories, appends an end token per story, and memory-maps little-endian uint16 `train.bin` and `val.bin`. It excludes exact whole-story duplicates against all training stories and earlier retained validation stories. It checks every within-story 64-byte window of validation against 512 evenly spaced training stories. This sampled test cannot rule out matches elsewhere in the corpus.

The default LM fit samples 40,960,000 next-token targets from fixed-seed random offsets. Evaluation scores the same 102,400 validation targets in 200 blocks of 512 or 100 blocks of 1,024. CE is in nats per token and PPL is exp(CE).

The 100 authored facts are evaluated separately from held-out stories. The opening names exchange places while the rest of each prompt stays fixed. The runner assembles complete neutral sentences and verifies exactly 96, 160 or 400 intervening BPE tokens before the closing passage. The Phase 1 fixture uses a nominal width of 64 and a span of 378. In Phase 2 the local span is 138, so the 160- and 400-token gaps both exceed it. Offline tests use a word-and-punctuation counter as a proxy.

For each prompt, D is log P(“ A.”) − log P(“ B.”) using the original name order, the leading space and every continuation token. Single accuracy counts each correct sign separately. Both-correct requires D(original) > 0 and D(edit) < 0. Ties fail. Signed ΔD averages D(original) − D(edit). No numerical pass threshold is assigned to these diagnostics.
