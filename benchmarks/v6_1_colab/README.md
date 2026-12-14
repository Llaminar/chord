# Chord v6.1 · Phase 1 dense positive controls

**Both models passed all 10 synthetic gates on CPU.** These are single-seed FP32 results with the revised synthetic architecture and training objectives. A T4 replication and a Phase 2 Chord comparison remain separate experiments.

## Measured CPU results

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

## What changed the outcome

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

## Reproduce locally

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

Apply the same key preprocessing, initialization, training targets and scoring to Chord for a matched comparison. Four width-16 local layers have a nominal span of 60 positions. A cached convolutional key can reach four positions earlier per layer. Even a span of 76 remains shorter than the 96-filler evaluation gap. To claim a strict 60-position bound, restrict local key inputs to the window as well.

AdamW uses betas (0.9, 0.98), decay 0.01, peak 0.001 for T2 and 0.002 otherwise. Batch size is 16 for T1–T3 and 24 for T4–T5. Warmup lasts 10% of the budget capped at 50 steps, followed by cosine decay to 10% of peak. Gradient norms are clipped at 1. The runner records per-step loss, auxiliary loss, learning rate, unclipped norm, skipped updates, hardware and source hashes. It evaluates a smaller sample every 500 steps and at the final step, then writes the full measurements atomically.

- `--synth-steps N` and `--synth-steps-scale F` change the budget. `--no-synth-fp32` enables experimental CUDA AMP. The default is FP32.
- `--reversible-backward` enables RevDense replay. `--alpha` overrides its shear scale. The self-test checks matched initial weights, causality, the null key, split execution and FP32 inversion and gradients, including replay across the supervised split. It requires rail error below 1e−5 and relative gradient error below 1e−3.
- Prose keeps the original 5,870,336-parameter tied model with width 256, six layers, full RoPE and 0.02 initialization. It uses CUDA FP16 autocast, effective batch 32, AdamW at peak 0.001 and decay 0.1. `--micro-batch` controls accumulation, `--prose-steps` defaults to 2,500 and `--cache-dir` defaults to `/tmp/chord_v6_1_cache`.

### TinyStories and directional edits

The runner streams the first 200,000 training stories and 2,000 validation candidates from [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories). It trains a 4,096-entry byte-level BPE on the first 10,000 training stories, appends an end token per story, and memory-maps little-endian uint16 `train.bin` and `val.bin`. It excludes exact whole-story duplicates against all training stories and earlier retained validation stories. It checks every within-story 64-byte window of validation against 512 evenly spaced training stories. This sampled test cannot rule out matches elsewhere in the corpus.

The default LM fit samples 40,960,000 next-token targets from fixed-seed random offsets. Evaluation scores the same 102,400 validation targets in 200 blocks of 512 or 100 blocks of 1,024. CE is in nats per token and PPL is exp(CE).

The 100 authored facts are evaluated separately from held-out stories. The opening names exchange places while the rest of each prompt stays fixed. The runner assembles complete neutral sentences and verifies exactly 96, 160 or 400 intervening BPE tokens before the closing passage. The shortest exceeds 64. The longest exceeds 6 × 63 = 378. Offline tests use a word-and-punctuation counter as a proxy.

For each prompt, D is log P(“ A.”) − log P(“ B.”) using the original name order, the leading space and every continuation token. Single accuracy counts each correct sign separately. Both-correct requires D(original) > 0 and D(edit) < 0. Ties fail. Signed ΔD averages D(original) − D(edit). No numerical pass threshold is assigned to these diagnostics.
