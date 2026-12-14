# Chord

**Chord** is an Arithmetic Tensor Geometry (ATG) native neural architecture, geometry-aware optimizer, Sparse MoE scale-up design, and machine-verified Lean 4 lower-bound theorem suite developed under [Llaminar](https://github.com/Llaminar).

The goal of Chord is to train frontier-capable language models affordably on consumer heterogeneous hardware (e.g., `4x MI50 (128 GB HBM2, ROCm, on-switch P2P) + 2x RTX 3090 (48 GB GDDR6X, CUDA) + 2x CPU sockets (NUMA DDR / TieredOverlay)`) using persistent Llaminar-style megakernels.

## Core Design Principles

1. **Separated Irreducible Sequence Channels (ATG wire compression + permutation routing):**
   - Strictly `O(N)` **L1-BIBO bounded multi-timescale causal scan** with training-only 3-phase decay log-odds cycling (prevents transient settling-time distribution shift on length extrapolation).
   - **`O(1)` exact causal index/permutation router (`S = 1`)** with learned alias/homonym context disambiguation and a direct copy-logit path — zero `O(N^2)` attention matrix and zero KV cache.
2. **Factorized `O(d^(3/2))` Linear Mixing:** Monarch block-shuffled legs (`h = d/2 = a * b`) replacing dense `O(d^2)` projections.
3. **Exact `O(1)`-Depth Reversibility (`2.0t` Activation Barrier):** Two-rail symplectic shears (`u' = u + (1/L) F(v)`, `v' = v + (1/L) G(u')`) reconstruct every layer input to binary64 machine precision during backward, keeping live activation storage constant in depth `L` even when `G(u')` houses Sparse MoE FFN experts.
4. **Full-Rank Chunked Hybrid Vocabulary Bank:** Respects the ATG shared-index two-error rank floor while avoiding dense `O(B * N * V * d)` logit materialization.
5. **Geometry-Aware Path Optimizer (`Chord v5-Opt`):** Per-path shared second moments on Monarch legs (`49.22%` smaller leg optimizer state at `d = 8192`), direct `[-1/beta, +1/beta]` categorical logit-box routing updates, and event-clock sparse updates.

## Verified Baselines & Active Tracks

| Track | Scope | Status | Primary Artifacts |
|---|---|---|---|
| **Chord v5-Opt (v2)** | Pure optimizer on unmodified `Chord v2` & `v4a` | Certified (bit-exact SHA-256 verified) | [chord_v5_opt_benchmark.py](benchmarks/v5_opt/chord_v5_opt_benchmark.py), [freeze.json](benchmarks/v5_opt/freeze.json), [report.md](benchmarks/v5_opt/report.md) |
| **Chord v5-Arch (v3)** | Equal-depth `L = 4`, zero `lag`, L1-BIBO scan + 3-phase cycling + Hybrid Vocab + `v5-Opt` | Certified (bit-exact SHA-256 verified) | [chord_v5_arch_benchmark.py](benchmarks/v5_arch/chord_v5_arch_benchmark.py), [report.md](benchmarks/v5_arch/report.md) |
| **Chord v5-MoE & Rig Roofline** | Reversible `G`-branch Sparse MoE + `4x MI50 + 2x 3090 + 2x CPU` megakernel compute/VRAM/PCIe cost model | In progress | `benchmarks/v5_moe/` |
| **Lean 4 Lower-Bound Suite** | Machine-verified proofs (`--trust=0`, zero `sorry`/custom axioms) of activation, active-compute, heterogeneous rig, recall/vocab rank, and L1-BIBO bounds | In progress | [Chord.lean](Chord.lean), [Chord/](Chord/) |

### Certified `Chord v5` Highlights

- **`Chord v5-Opt v2` (pure optimizer):** `36/36` held-out `Chord v2` joint hits (vs AdamW `29/36`), `100%` (`36/36`) held-out `N = 128` recall, `-40%` to `-50%` CE FLOPs, `49.22%` smaller leg state at `d = 8192`, and `60/60` (`100%`) perfect `Chord v4a` transfer (`-25%` to `-40%` recall-hit work).
- **`Chord v5-Arch v3` (unified architecture + optimizer):**
  - `60/60` fixed-ID validation `J` (both selected and common `v2` base rates; Dense controls `0/120`),
  - `60/60` fresh `N = 64 J`, `60/60` fresh `N = 128 J`, and `14,400/14,400` (`100.00%`) fresh fixed-ID recall (including virgin seeds `15013` and `17389`),
  - `30/30` perfect `V = 24` semantic alias/homonym/conflict routing (short CE `1.1234` vs `v4a` `1.1428`; honest caveat: `N = 128` filler CE is `0.9908` vs `v4a` `0.8679`),
  - `4/4` perfect `V = 512` semantic routing beating `v4a` at both `N = 64` (`2.079` vs `2.149`) and `N = 128` (`2.737` vs `2.809`) with `-46.4%` work and `-31.2%` peak slots,
  - `60/60` CE-work, `60/60` equal-horizon work, and `60/60` peak-memory wins over both `Chord v2` AdamW and `Chord v5` AdamW.

## Verification & Reproduction

Enable the local README Markdown guard hook:

```bash
git config core.hooksPath .githooks
python3 -B -Werror scripts/check_readme_markdown.py README.md
```

Run the paranoid Lean 4 verification pipeline (`--trust=0`, `warningAsError`, zero `sorry`, axioms restricted to `{propext, Classical.choice, Quot.sound}`):

```bash
lake build --wfail
lake lint
lake test
lake env lean --trust=0 -DwarningAsError=true Chord.lean
```

Reproduce certified Python benchmarks (exact command digests in each report):

```bash
python3 -B -Werror benchmarks/v5_opt/chord_v5_opt_benchmark.py --workers 4 audit
python3 -B -Werror benchmarks/v5_arch/chord_v5_arch_benchmark.py lock --stamp ea413b3550c6697aa0c54a78dc1b8b23796ed928481040887ad6952f669976d8
```

## License

Apache License 2.0. See [LICENSE](LICENSE).
