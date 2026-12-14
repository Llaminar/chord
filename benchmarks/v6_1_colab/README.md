# Chord v6.1 · Phase 1 dense positive controls

[Open in Colab](https://colab.research.google.com/github/Llaminar/chord/blob/main/benchmarks/v6_1_colab/colab_t4_dense_positive_control.ipynb)

Select a T4 GPU and run all five code cells in order. The notebook pulls the benchmark from `main`, runs preflight checks, trains the synthetic and prose controls, then displays the scoreboard and downloads `results_phase1_dense.json`. The link requires these files to be present on GitHub.

Phase 1 tests whether two matched dense Transformers can solve the tasks before comparing future Chord mechanisms. Use the measured final gates to decide whether the controls converged. The schedule is a starting budget. There is no early stopping or guaranteed runtime.

## Run from this directory

The generator tests use only the Python standard library. For training, use a PyTorch 2.x environment with NumPy and a CUDA build for the T4. Colab supplies these packages.

```bash
python3 -B -Werror test_tasks_local.py
python3 -B models_dense.py --self-test
python3 -B run_dense_positive_control.py --suite smoke --out smoke.json
python3 -m pip install -q datasets tokenizers
python3 -B run_dense_positive_control.py --suite all
```

The smoke suite uses small models, two updates per fit and random LM tokens. It runs offline and makes no pass claims. The notebook runs the full command in two stages. To reproduce its merge locally, use matching model lists, code, seed, shear scale and backward settings.

```bash
python3 -B run_dense_positive_control.py --suite synth --out phase1_synth.json
python3 -B run_dense_positive_control.py --suite prose --merge-from phase1_synth.json --out results_phase1_dense.json
```

- `--models StdDense RevDense` and `--seed 4099` are the defaults. Each synthetic task gets a new fit with the base seed plus its zero-based position in the table below. Both arms share initialization seeds and data. Training episode seeds are even and evaluation seeds are fixed and odd.
- `--synth-steps-scale 1.5` multiplies the schedule. `--synth-steps N` overrides the base count for every synthetic fit. `--prose-steps 2500` sets the LM budget.
- `--micro-batch 8` lowers prose training memory by accumulating gradients to the same effective batch of 32. The default is 32. Validation uses at most 4,096 input tokens per batch.
- `--reversible-backward` enables block replay for RevDense. The default uses ordinary autograd for both fits. `--alpha` overrides the RevDense scale of 1/√depth.
- `--cache-dir` defaults to `/tmp/chord_v6_1_cache`. A manifest records the tokenizer and token file hashes, sample sizes, filtering counts and preparation times.

## Read the scoreboard

| Fit | Steps per model | Final pass rule |
|---|---:|---|
| T1 | 2,000 | Oldest and random accuracy each ≥98% at each of 16, 24 and 32 keys |
| T2_rev | 3,000 | Accuracy ≥95% |
| T2_fwd | 1,500 | Ordering diagnostic |
| T3 | 4,000 | Near and far each ≥95% single and ≥90% both directions |
| T4 | 3,500 | Count and nonempty mean each ≥95%, empty FP ≤2%, both duplicate metrics ≥90% |
| T5 | 2,000 | Each of the seven forks ≥98% |
| TinyStories | 2,500 | Report CE, PPL and signed edit metrics at both gaps |

Every 500 steps the runner logs recent loss and, on synthetic fits, a fixed smaller evaluation. The final evaluation uses 256 histories per probe, with T4 stratified over seven counts. JSON contains individual gates, the rendered Markdown table, hardware, source SHA-256 hashes, per-step loss, learning rate, unclipped gradient norm, skipped updates and evaluation checkpoints. Each completed fit updates the report atomically.

### What each probe measures

Four future local layers with width 16 can cover 60 positions. All distant synthetic episodes have at least 80 intervening fillers. A training batch shares its sampled gap to avoid padding. Standard distant evaluations use 96 fillers. Classification uses the entire 128-token vocabulary. For eight equiprobable answers, a uniform guess within the answer bank scores 12.5%.

- **T1** uses random key order and independent eight-way values. The 384-token probes query the oldest of 24 records. One increases the intervening gap to 335. The other prepends 239 neutral tokens and keeps the gap at 96.
- **T2_rev** places A→B before B→C so the first B positions cannot pre-read C. T2_fwd reverses the tables. The paired donor swaps only the two first-table B writes. After block two, the runner separately patches the two query states, their average across worlds, the first-table B states or all second-table C states, then reruns the remaining blocks. Both rails are patched in RevDense. `gold_to_alt` is the fraction of all examples that move from a correct original prediction to the alternate target. Margin drop is measured in gold-minus-alternate logits. These interventions test dependence on specific states. Other causal paths remain possible.
- **T3** tests all eight held-out unordered role pairs and four relations. Each near and far pair requires both passive queries to recover opposite codes from identical records. The two directions share every token before the query.
- **T4** cycles through all count and opcode combinations and balances the number of positives for each count. Exact accuracy distinguishes 13 rational means and EMPTY. MAE uses the expected mean conditional on numeric labels. Empty FP counts any answer other than EMPTY on empty mean queries. The duplicate probes require both counts or both zero means on matched balanced subsets of size two and four.
- **T5** varies all three stored payloads with identical suffixes. The reset shift averages the maximum absolute change over vocabulary logits for each history and reset key. Correct EMPTY predictions alone do not establish erasure.

### Models and numerical checks

Both models have 820,864 synthetic parameters (width 128, four layers and four heads) or 5,870,336 LM parameters (width 256, six layers and four heads). Each uses tied embeddings, pre-normalization, dense Q/K/V/O, adjacent-pair RoPE, a learned null key per head with zero value, and SwiGLU. RevDense clones the input into two full-width rails, applies the attention and FFN shears in sequence, then averages the rails before the final normalization.

The self-test checks the causal mask and null mass, parity, prefix independence, reconstruction of both rails and reversible gradients against autograd. It uses a maximum absolute rail error below 1e−5 and a maximum per-parameter relative infinity-norm error below 1e−3 in FP32. Floating-point inversion permits roundoff. A CUDA run also exercises scaled FP16 backward. All learned parameters and residual streams stay FP32. CUDA autocast is disabled around QK, the null score and softmax. No path requests BF16.

Synthetic training uses FP32, batch 64, AdamW at peak 0.0015 with weight decay 0.01, and 10% warmup. Prose uses FP16 autocast with loss scaling on CUDA, AdamW at peak 0.001 with weight decay 0.1, and 150 warmup steps at the default budget. Both decay by cosine to 10% of peak and clip the unscaled gradient norm at 1.

### TinyStories and directional edits

The runner streams the first 200,000 training stories and 2,000 validation candidates from [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories). It trains a 4,096-entry byte-level BPE on the first 10,000 training stories, appends an end token per story, and memory-maps little-endian uint16 `train.bin` and `val.bin`. It excludes exact whole-story duplicates against all training stories and earlier retained validation stories. It checks every within-story 64-byte window of validation against 512 evenly spaced training stories. This sampled test cannot rule out matches elsewhere in the corpus.

The default LM fit samples 40,960,000 next-token targets from fixed-seed random offsets. Evaluation scores the same 102,400 validation targets in 200 blocks of 512 or 100 blocks of 1,024. CE is in nats per token and PPL is exp(CE).

The 100 authored facts are evaluated separately from held-out stories. The opening names exchange places while the rest of each prompt stays fixed. The runner assembles complete neutral sentences and verifies exactly 96 or 400 intervening BPE tokens before the closing passage. The first exceeds 64. The second exceeds 6 × 63 = 378. Offline tests use a word-and-punctuation counter as a proxy.

For each prompt, D is log P(“ A.”) − log P(“ B.”) using the original name order, the leading space and every continuation token. Single accuracy counts each correct sign separately. Both-correct requires D(original) > 0 and D(edit) < 0. Ties fail. Signed ΔD averages D(original) − D(edit). No numerical pass threshold is assigned to these diagnostics.
