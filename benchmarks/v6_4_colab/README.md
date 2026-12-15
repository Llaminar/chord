# Chord v6.4 — Sequential Single Shear, Bit-Exact FP16 Packed Rails & Signed Conjunctive Keys

Verified Colab Tesla T4 evaluation of **`Chord v6.4`** ([models_chord_v64.py](models_chord_v64.py), [run_v64_ablation.py](run_v64_ablation.py), [t4_v64_evidence.json](t4_v64_evidence.json)), implementing four targeted upgrades from our Astra 6.3 residual-traffic audit and HazyResearch MAD `fuzzy-in-context-recall` diagnosis while preserving strict `O(d^(3/2))` Clos-Monarch projections, `O(N)` Window + Contractive Householder Delta (`beta <= 1.5`) + Erasable `S=1` Pointer, and exact modular-lattice reversibility:

1. **`O(sqrt(d))` `CalibratedDeltaGate` rank cap:** fixes `v6.3`'s `O(d^2 / 8)` gate scaling (`d=4096`: rank `64` / `528k` params vs `2.10M`; identical rank `16` at `d <= 256`).
2. **Bit-exact FP16 shared-residue lattice packing (Astra Idea A):** factors `q_0 = 64 * U_0 + r` (`int32` `(U, V)` + shared `uint8` `r` -> `9/16` primal bytes, `-43.75%` primal storage / `-36.7%` logical training rail traffic) with automatic lossless `int64` fallback.
3. **Sequential Mixer -> FFN inside one alternating shear (Astra Idea C):** `f = Q(F(Dx))`, `t = x + f`, `g = Q(G(Dt))`, `y' = y + f + g` (`-50%` logical rail traffic `120d -> 60d`, `2,017` paths at `L=6` vs `609`, full depth `12`, eliminates `L=2` parity isolation).
4. **Signed Conjunctive Degree-3 Short-Conv for Delta Q/K** (`a + m_2*(a*tanh b) + m_3*(a*tanh b*tanh c)` + signed linear V): eliminates `SiLU`'s positive-orthant crowding (`+0.1175` -> `-0.0012` mean cosine overlap) and builds quasi-orthogonal multiplicative 2/3-token keys.

---

## 1. Bit-Exact Self-Test Certificate (Colab Tesla T4, `cf47db7`)

- **FP16 Shared-Residue Lattice Packing Equivalence (`leapfrog` & `seq_shear`):** `u_int_diff = 0`, `v_int_diff = 0`, `logit_max_diff = 0.0`, **`grad_max_diff = 0.0`**, `fallbacks = 0`, exact **`9/16` (`0.5625`) primal rail bytes**.
- **Key Orthogonality (`R^32` heads):** `SiLU` off-diagonal mean cosine `+0.1175` -> `ConjunctiveShortConv` **`-0.0012`** (`~100x` lower baseline interference).
- **Reversibility & Exact STE Gradients across all 5 variants (`Control`, `SeqShear`, `ConjKey`, `Full`, `Full_NoPtr`):** **`[0, 0]` changed integers** on random and basis inputs in FP32, frozen-param FP32, and AMP FP16 (`ChordV64_Full`: FP32 `global_rel = 4.67e-7`, AMP `grad_max_rel = 2.55e-4`, `global_rel = 1.27e-4`).

---

## 2. Stage 1 — 1-Variable `MAD fuzzy-in-context-recall` Ablation (`athms/mad-lab` `0f49a452`)

Exact unmodified upstream `fuzzy-in-context-recall` (`vocab = 16`, `seq_len = 128`, `k_motif = 3`, `v_motif = 3`, `12,800` train / `1,280` test), `d = 128, L = 2, H = 4`, `lr = 3e-3, wd = 0.0`, `25` epochs, **full reversible backward active** on all 5 arms:

| Arm | `SeqShear` | `ConjKey` | `Pointer` | Body Params | Best Test Acc | Best Loss | Delta vs 25-ep Control |
|---|:-:|:-:|:-:|---:|---:|---:|---:|
| **`ChordV64_Control`** (`v6.3` baseline) | no | no | yes | `122,388` | `43.60%` *(ep 10)* | `1.7746` | — |
| **`ChordV64_SeqShear`** | **yes** | no | yes | `122,388` | `45.00%` *(ep 12)* | `1.7019` | `+1.40 pts` |
| **`ChordV64_ConjKey`** | no | **yes** | yes | `126,740` | `54.86%` *(ep 15)* | `1.5797` | **`+11.26 pts`** |
| **`ChordV64_Full`** | **yes** | **yes** | yes | `126,740` | `56.10%` *(ep 24)* | `1.5394` | **`+12.50 pts`** |
| **`ChordV64_Full_NoPtr`** | **yes** | **yes** | **no** | `126,224` | **`72.64%`** *(ep 24, rising)* | **`1.2890`** | **`+42.06 pts` vs `v6.3_NoPtr` (`30.58%`)** |

**Key Mechanistic Finding (Pointer Shortcut Gradient Starvation):** With the `S = 1` pointer active (`ChordV64_Full`), the pointer grabs a `43.4%` last-token shortcut in Epoch 1, starving Delta + `ConjKey` of early gradient (`56.10%` at ep 25). Without the pointer (`ChordV64_Full_NoPtr`), Epoch 1 starts at chance (`15.53%`) and forces `SeqShear + ConjKey + Householder Delta` to learn true 3-token conjunctive memory (`ep 10: 35.5% -> ep 15: 51.4% -> ep 20: 68.4% -> ep 25: 72.64%`, **more than doubling `v6.3_NoPtr`'s `30.58%`**).

---

## 3. Stage 2 — Matched TinyStories Reversible Head-to-Head (`d = 256, L = 6, 1,500` Steps = `24.58M` Tokens)

Identical dataset, BPE-4096 tokenizer, sample offsets (`seed = 4099`), optimizer groups, and `100`-pair `96 / 160 / 400`-token counterfactuals as [t4_v63_evidence.json](../v6_1_colab/t4_v63_evidence.json), with **`use_lattice_reversible = True` on all three arms** (`0` skipped updates everywhere):

| Model (`d = 256, L = 6`, `1,500` steps) | Body (`QKVO` comp) | `N = 512` PPL | **`N = 1024` PPL** | **Gap-96 `both` (`ΔD`, `t`)** | **Gap-160 `both` (`ΔD`, `t`)** | **Gap-400 `both` (`ΔD`, `t`)** | `ms/step` | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| *Ref: `StdDense` (`t4_v61`, stored)* | `4.82M` (`1.00x`) | `7.899` | `10.722` | `0.0%` (`-1.395`) | `5.0%` (`+0.051`) | `0.0%` (`+0.006`) | — | — |
| **`ChordV64_Control`** (`v6.3` reversible) | `1.05M` (`5.33x`) | `9.683` | `9.487` | `7.0%` (`+0.138`, `+2.4σ`) | `5.0%` (`+0.099`, `+2.1σ`) | `5.0%` (`+0.053`, `+2.3σ`) | `1235.5` | `1,377 MB` |
| **`ChordV64_SeqShear`** (`SeqShear` only) | `1.05M` (`5.33x`) | **`9.326`** (`-0.357`) | **`9.142`** (`-0.345`) | `6.0%` (`-0.453`, `-4.4σ`) | `8.0%` (`-0.505`, `-5.0σ`) | `5.0%` (`-0.502`, `-5.9σ`) | `1282.4` | `1,771 MB` |
| **`ChordV64_Full`** (`SeqShear` + `ConjKey`) | `1.07M` (`5.33x`) | **`9.283`** (**`-0.400`**) | **`9.095`** (**`-0.392`**) | **`27.0%` (`+1.415`, `+8.85σ`, `85/100`)** | **`19.0%` (`+1.228`, `+9.42σ`, `85/100`)** | **`7.0%` (`+0.412`, `+9.15σ`, `84/100`)** | `1357.8` | `1,828 MB` |

### Honest Systems Caveat (Eager PyTorch vs Fused Megakernel)
- **Quality & Role Binding:** `SeqShear` alone cuts TinyStories PPL by **`-0.357` / `-0.345`** at **zero extra parameters**, and `SeqShear + ConjKey` reaches **`N=512 = 9.283` / `N=1024 = 9.095`** (`-1.63` PPL ahead of `StdDense` at `2x` length with `4.5x` fewer body params) while unlocking consistent **`+8.85σ` to `+9.42σ`** positive semantic role binding across **all three gaps (`96 / 160 / 400` tokens)**.
- **Eager PyTorch Speed/VRAM:** Exactly as Astra predicted, eager PyTorch `SeqShear` + Python `.item()` packing checks does **not** realize the `-50%` / `-36.7%` theoretical rail-traffic speedup yet (`1,282–1,358 ms/step` vs `1,235 ms/step`, `+394 MB` constant `O(1)` single-block autograd scratch from holding `f` and `g` live together). Realizing the physical HBM bandwidth win requires fusing `t = x + f -> RMSNorm(t)` and bit-packed rail updates inside a Triton/CUDA/HIP megakernel.

---

## 4. Pointer Warmup & Stochastic Dropout A/B ([run_v64_ptr_ablation.py](run_v64_ptr_ablation.py), [t4_v64_ptr_evidence.json](t4_v64_ptr_evidence.json))

Tested bit-exact reversible per-example pointer dropout (`slots.masked_fill(drop, -1)` once before `advance()`, verified `[0, 0]` changed integers, `0.0` warmup boost grad, `8.44e-7` FP32 / `5.43e-4` AMP grad rel diff) and pointer-off warmup on `ChordV64_Full` across MAD `fuzzy-in-context-recall`, HazyResearch Zoology MQAR (7 slices), and matched TinyStories (`d = 256, L = 6`, reversible):

| Benchmark / Metric | `ChordV64_Full` (`ptr_drop=0.0`) | **`drop50` (`ptr_drop=0.50`)** | `warm40_drop50` | `warm40_drop75` | Verdict |
|---|---:|---:|---:|---:|---|
| **`MAD fuzzy-in-context-recall`** (`25` ep, full ptr eval) | `56.10%` | **`60.91%`** (`+4.81 pts`, `boost≈0`) | `45.30%` | `43.60%` | `drop50` wins; hard warmup fails (eval shock + ep-11 boost hijack) |
| **`Zoology MQAR` (7 slices `N=64..1024`)** | *`v6.3`: `99.89%`* | **`99.95%`** *(ep 1, `99.94%` @ `1024/256KV`)* | — | — | Exact recall & `4x` extrapolation fully preserved (even slightly higher!) |
| **`TinyStories` `N=512 / N=1024` PPL** (`1,500` steps) | **`9.283 / 9.095`** | `9.500 / 9.321` (`+0.22` worse) | — | — | **Honest negative on prose:** `ptr_drop=0.50` is too strong for BPE prose |
| **`TinyStories` `96 / 160 / 400` role binding (`ΔD`, `t`)** | **`+1.415 (+8.85σ)` / `+1.228 (+9.42σ)` / `+0.412 (+9.15σ)`** | `+0.138 (+1.16σ)` / `+0.204 (+1.87σ)` / `+0.145 (+2.16σ)` | — | — | Keeping `ptr_drop=0.0` on prose preserves entity routing & `+9σ` role binding |

**Takeaway:** Keep **`ptr_drop = 0.0` as the default for language modeling / prose** (`ChordV64_Full`: `9.283 / 9.095` PPL, `+8.85σ / +9.42σ / +9.15σ` role binding), and treat `ptr_drop = 0.50` (never hard warmup) strictly as an optional regularizer for small-vocab synthetic fuzzy-recall tasks where 1-token collisions cause shortcut starvation.

