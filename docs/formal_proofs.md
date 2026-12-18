# Chord formal proofs

[Chord.lean](https://github.com/Llaminar/chord/blob/main/Chord.lean) imports all **30** verified Lean 4.34.1 files (`6` v5 core modules + `6` v6.3 architecture & resource modules + `1` v6.4 upgrade module + `2` v6.5 P0/P1 formalization modules + `3` v6.6 multimodal, semantic paging & Polar modules + `3` v6.7 linear vision, AdamW-free unified ATG optimizer, Part V.4 box-bounded `RMSNorm`, secant/multi-hop/logit certificates, & Part VII streaming inference modules + `4` v7.0–v7.2 direct ATG weight transport, zero-backprop alignment, DeepSeek-V4.1 & O6 healing bounds, and training-time N-gram modules + `5` v7.3 compile-time SwiGLU optimality, unified `grouped_paged`, subquadratic dyadic `grouped_paged`, tied-vocabulary compression, and pure all-attention-to-hybrid transport modules). This document provides a grouped overview of the principal results across all **1,357 public named theorems** (`6,630` verified declarations at `trustLevel = 0`, axioms restricted to `{propext, Classical.choice, Quot.sound}`, `0` `sorry`/`admit`/`unsafe`, all audited by [scripts/Audit.lean](https://github.com/Llaminar/chord/blob/main/scripts/Audit.lean), `lake env leanchecker Chord`, and mandatory **Astra 6.3 `xhigh`** reviews). Lean proves the mathematical models below; benchmark execution, fitted accuracy, convergence, hardware throughput, and floating-point implementation conformance remain empirical questions verified on live Tesla T4 and NVIDIA L4 GPUs in [README.md](https://github.com/Llaminar/chord/blob/main/README.md).

**Three limits matter when applying the results.** The `2t` floor assumes simultaneous exact access to independent residual and adjoint payloads. The checkpoint bound charges independent prefix replays from fixed anchors. Uniform scan gain allows a nonzero transient shift, whose size depends on both persistence and settling.

## [Chord/Prelude.lean](https://github.com/Llaminar/chord/blob/main/Chord/Prelude.lean)

| Lean theorem | Statement and scope |
|---|---|
| `Chord.lossless_slots` | A left-invertible encoder of every length-`n` word into `m` slots over the same alphabet of size `q>1` requires `n ≤ m`. The identity attains equality. |

## [Chord/ReversibleBarrier.lean](https://github.com/Llaminar/chord/blob/main/Chord/ReversibleBarrier.lean)

### Exact inverse and boundary storage

A `RoutedLayer` updates `u'=u+α F(v)` and `v'=v+α G(u')` on an additive commutative group with a real scalar action. Here `G(x)=G_shared(x)+∑_(e ∈ S(x))w_e(x)E_e(x)`, with at most `K` of `E` experts selected. All functions may be discontinuous. Replay uses the same functions and weights, including deterministic tie breaking. The updated first rail supplies the routing input.

| Lean theorem | Statement and witness |
|---|---|
| `Chord.reverseNetwork_comp_forwardNetwork` | Reversing after forwarding gives the identity for any list of layers, including the empty list. Subtract the selected second update, then the first. |
| `Chord.forwardNetwork_comp_reverseNetwork` | Forwarding after reversing also gives the identity. Together the two laws establish bijectivity without a per-layer routing or expert tape. |
| `Chord.replay_cost` | Executing the instrumented reverse fold on the forward result returns the input, exactly `L` inverse layer calls and a peak of `2t` full-payload slots. Each call re-evaluates both shears. |
| `Chord.boundary_floor` | Encoding all pairs of independent `t`-slot words losslessly in `m` slots over one alphabet of size `q>1` requires `m ≥ 2t`, by `q^(2t) ≤ q^m`. |
| `Chord.residual_collision` | On integers `G(x)=-\|x\|` agrees at `1,-1`. The residual `x+G(x)` agrees at `0,1` and has no left inverse. Extra information or replay is necessary in this example. |

The [architecture ledger](https://github.com/Llaminar/chord/blob/main/benchmarks/v5_arch/report.md#resource-model-and-scale-grid) counts the **two rails together** as one `t`-slot residual. Its adjoint occupies the other `t`. The instrumented model charges those buffers throughout. It excludes tile and block scratch, IDs, plans, parameter tensors and optimizer state. The cardinality floor applies to simultaneous independent payloads. It does not establish a minimum for every possible gradient schedule.

### Checkpoint segments

For `C>0` stored segment inputs, let integer lengths `s_i` sum to depth `L`. To recover offset `j` the model replays `j` layers from the anchor and discards the temporary states. Add `L` initial evaluations to the replay counts. Adaptive checkpoint placement during reverse execution lies outside this model.

| Lean theorem | Statement and witness |
|---|---|
| `Chord.prefixReplays_exact` | One segment costs `∑_(0 ≤ j<s)j=s(s-1)/2` extra evaluations. |
| `Chord.checkpoint_floor` | Cauchy–Schwarz gives `∑_i s_i(s_i-1)/2 ≥ L(L/C-1)/2`, with real division. |
| `Chord.checkpoint_tradeoff` | For fixed `L>0` and `0<C<D`, the real lower bound at `D` is strictly smaller than at `C`. |
| `Chord.checkpoint_strict` | `0<C<L` forces positive replay work for every such partition. |
| `Chord.zero_replay_storage` | Zero replay implies `Ct ≥ Lt`. Storing every layer input realizes this with unit segments. |
| `Chord.uniform_checkpoint_sharp` | When `L=Cs`, equal segments attain the Cauchy–Schwarz floor exactly. |
| `Chord.segment_exchange` | For `s>t`, changing lengths `(s+1,t)` to `(s,t+1)` saves exactly `s-t>0` replays. Thus an integer optimum cannot have a gap of two or more. |

### Realized reconstruction error

Index zero denotes the common terminal buffer. For each write, `a,b` are the realized forward and recomputed increments. The two addition errors must be bounded by `u,v`. The benchmark uses ULP radii. An untouched coordinate can use zero increments and radii. Let `D_i=|a_i-b_i|+u_i+v_i`.

| Lean theorem | Statement and scope |
|---|---|
| `Chord.shear_roundoff` | From `\|x^+-(x+a)\| ≤ u` and `\|y-(y^+-b)\| ≤ v`, derive `\|y-x\| ≤ \|y^+-x^+\|+\|a-b\|+u+v`. |
| `Chord.sweep_certificate` | At any reverse prefix `n`, the coordinate discrepancy is at most `∑_(i<n)D_i` by induction. |
| `Chord.boundary_certificate` | Summing the preceding bound over any finite coordinate set controls the entrywise absolute error by `B_T=∑_j∑_(i<n)D_(ji)`. |
| `Chord.certificate_no_drift` | Matching all increments leaves exactly `∑_i(u_i+v_i)` in that coordinate's certificate. |
| `Chord.certificate_strict` | One mismatching increment makes the certificate strictly larger than the pure rounding sum at fixed radii. |
| `Chord.dyadic_certificate` | For integer increments and radii in a common unit `d ≥ 0`, real accumulation equals `d` times the integer sum. Taking `d=2^(-1074)` matches `increment_bound`. |

## [Chord/ActiveComputeAndMoE.lean](https://github.com/Llaminar/chord/blob/main/Chord/ActiveComputeAndMoE.lean)

### Direct multiply-add accounting

A call covers one pass, token and active weight, charged as a multiply and an addition. The compulsory passes are forward, input VJP and weight VJP. Each additional pass repeats the primal. This is a coverage bound in the direct algorithm. It excludes nonlinear operations, data movement and alternative bilinear algorithms.

| Lean theorem | Statement and sharp case |
|---|---|
| `Chord.direct_work_floor` | Any finite schedule covering all required incidences costs at least `(6+2r)P_actN` FLOPs with `r` additional passes. |
| `Chord.direct_work_exact` | Enumerating each incidence once costs `6P_actN` without replay and `8P_actN` with one replay. |
| `Chord.replay_work_memory` | With `P` active weights per layer, `L>2` and `t>0`, reverse replay matches the one-recompute checkpoint schedule's work and uses `2t<Lt` full-payload slots. |
| `Chord.expert_fraction` | Selecting exactly `K<E` equal positive-cost private experts costs strictly less than all `E`, in ratio `K/E`. Shared experts are excluded. |
| `Chord.router_dominated_iff` | For `d>0`, `2dE<2Kdw` iff `E<Kw`, with `w=d_ff`. This compares the router with the selected experts. |
| `Chord.routed_speedup_iff` | Router plus selected experts beat the unrouted all-expert pass iff `E<(E-K)w`. The two comparisons have different baselines. |

### Monarch legs and per-path v5-Opt

A half-width `h=ab` gives `h(a+b)` weights in two legs. One direct evaluation costs twice that count. The optimum concerns this family of two-leg shapes. Integer widths achieve the real optimum at square `h`.

| Lean theorem | Statement and sharp case |
|---|---|
| `Chord.monarch_optimum` | For `a,b>0`, `2h(a+b) ≥ 4h√h`, with equality iff `a=b=√h`. |
| `Chord.monarch_beats_dense` | For `h>0`, the pair beats `2h^2` iff `a+b<h`. |
| `Chord.balanced_threshold` | Balanced legs beat dense iff `h>4`. Equality at `4` gives the crossover. |
| `Chord.path_slots` | Summing over `h` paths gives AdamW `2h(a+b)` state slots and per-path v5-Opt `h(a+b)+2h`, with one second moment per leg per path. |
| `Chord.saving_exact` | For `h>0` and `a+b>0`, the saved fraction of AdamW **optimizer slots** is `(a+b-2)/(2(a+b))`. |
| `Chord.balanced_saving` | At `a=b=k>0` and `h=k^2`, the fraction is `(k-1)/(2k)`. |
| `Chord.saving_strict` | For `0<j<k` the balanced saving strictly increases and remains below `1/2`. |
| `Chord.saving_limit` | The positive integer sequence `k=1,2,…` converges to `1/2` in saved fraction. |
| `Chord.saving_8192` | `d=8192`, `h=4096`, `k=64` gives `63/128=49.21875%`. |

### Event-clock updates

Only decoupled decay acts on an idle weight. Write `p_i=1-η_iλ`. The algebra uses exact real arithmetic.

| Lean theorem | Statement and scope |
|---|---|
| `Chord.lazy_decay` | Starting at `t`, `n` eager idle steps equal `w_t∏_(t ≤ i<t+n)p_i`, including empty intervals and zero factors. |
| `Chord.lazy_prefix_clock` | For `P(t)=∏_(i<t)p_i ≠ 0`, two shared clock reads yield `w_tP(t+n)/P(t)`. |
| `Chord.lazy_constant` | A constant rate yields `(1-ηλ)^n w_t`. |
| `Chord.lazy_traffic` | Touching `m>0` state slots per selected expert costs `Km<Em` when `K<E`. Product maintenance and router work are separate. |
| `Chord.momentum_separation` | A single extra update `-η m` with nonzero rate and moment changes the weight. Zero current gradient alone therefore cannot justify decay-only replay of AdamW. |

## [Chord/HeterogeneousRigBounds.lean](https://github.com/Llaminar/chord/blob/main/Chord/HeterogeneousRigBounds.lean)

### Consumer capacity

`HeterogeneousRig` has positive memory pools, accelerator compute rates, switch and host bandwidths, and one shared cross-vendor uplink. `consumerRig` uses `2×24` GB for the RTX 3090 trunk A, `4×32` GB for the MI50 clique B and `2×128` GB for NUMA host H. All rates remain symbolic.

| Lean theorem | Statement and witness |
|---|---|
| `Chord.residency_iff` | With pinned loads `a,b,h` and divisible GPU-only load `m ≥ 0`, a split exists iff `a ≤ M_A`, `b ≤ M_B`, `h ≤ M_H` and `a+b+m ≤ M_A+M_B`. Allocate `min(m,M_A-a)` extra to A. |
| `Chord.consumer_separation` | A 14B-parameter checkpointed AdamW example exceeds even pooled GPU capacity. The stated v5-MoE allocation fits strictly on every tier. See the arithmetic below. |
| `Chord.pinned_separation` | Pinning `M_A+M_B/2` to A fails despite aggregate GPU slack. |

The witness uses decimal GB, two bytes each for weights and gradients, and two four-byte AdamW moments. It models 32 checkpoints of 1 GB each. All GPU weights, gradients and optimizer slots stay resident.

| Model or tier | GB calculation | Load | Capacity |
|---|---|---:|---:|
| Checkpointed AdamW on pooled GPUs | `14(2+2+8)+32` | 200 | 176 |
| A, 2B hot AdamW weights, residual and adjoint, scratch | `2(2+2+8)+2+8` | 34 | 48 |
| B, 12B expert weights at balanced path saving, scratch | `12(2+2+8(1-63/128))+16` | 112.75 | 128 |
| H, two four-byte host arrays per parameter | `14·2·4` | 112 | 256 |

This is a capacity example with chosen reserves. It assumes pooling within islands, homogeneous expert state ratios and no additional GPU master copy. Device-by-device packing, allocator behavior, offload alternatives and sustained training rates require separate evidence.

### PCIe cut and replay placement

Let `J=φ MK` be the number of remote token-expert assignments for `M` tokens and top-`K` routing. This identifies a fraction of work with a fraction of assignments for equal-cost experts. Each carries a `d`-wide vector with `b` bytes per entry in each direction. The shared cut charges the sum of both directions. There is no direct CUDA–ROCm bypass. Coalescing multiple assignments, compression and independent full-duplex budgets would change the premises.

| Lean theorem | Statement and scope |
|---|---|
| `Chord.uplink_floor` | If every dispatch and return has at least `db` bytes and total bytes fit in `TB_up`, then traffic is at least `2φ MKdb` and `T ≥ 2φ MKdb/B_up`. |
| `Chord.redispatch_penalty` | For positive jobs, width and bytes, repeating the same dispatch and return doubles saturated serialization time relative to retaining the data on B. This compares only these transfers. |
| `Chord.overlap_iff` | For `J,d,b>0`, ideal cut time is at most `JF/C_B` iff `F/(2db) ≥ C_B/B_up`. Equality is the sharp boundary for ideal overlap. |
| `Chord.critical_width` | With `F=2dw`, the maximum of ideal cut and compute times equals compute time iff `w ≥ C_B b/B_up`. Host and switch limits can add time. |
| `Chord.same_island` | Identical inputs, routing and deterministic vendor kernels, with the same island for every selected expert, give identical aggregate increments and the pure rounding certificate. Weights can be absorbed into the kernels. |
| `Chord.placement_improvement` | At fixed radii, eliminating any nonzero aggregate replay discrepancy strictly decreases `B_T`. A vendor change alone need not change the aggregate. |
| `Chord.input_drift_witness` | A single identity expert on the same island returns different increments on inputs zero and one. Placement alone cannot guarantee bitwise replay. |

## [Chord/RecallVocabAndDyadic.lean](https://github.com/Llaminar/chord/blob/main/Chord/RecallVocabAndDyadic.lean)

### Binding capacity and the causal index

A table assigns one of `q` values to each of `k` keys. Independent targets allow repetitions. If targets must be distinct, the domain consists of injections. The finite bounds concern exact recovery on every permitted table. Linear bounds concern real vectors.

| Lean theorem | Statement and witness |
|---|---|
| `Chord.recall_capacity` | Exact query recovery forces at least `q^k` states. Storing the table attains this count. For a `q`-ary slot model with `q>1`, this requires at least `k` slots. |
| `Chord.recall_collision` | Below `q^k` states there are two tables with the same encoding and a specific key on which their answers differ. |
| `Chord.linear_recall_floor` | A real linear encoder from `k` to `m` coordinates with any exact decoder requires `k ≤ m` by finite rank. |
| `Chord.linear_recall_collision` | For `m<k` the linear map identifies two inputs differing on some query coordinate. |
| `Chord.distinct_recall_capacity` | For pairwise distinct targets the floor is the falling factorial `q(q-1)·s(q-k+1)`. The domain is empty when `k>q`. |
| `Chord.lastIndex_spec` | At query position `n`, the single stored index for key `i` equals `j` iff `j<n`, key `j` is `i` and no intervening position has key `i`. The current token cannot leak in. This establishes the `S=1` index rule assuming accessible history and correct keys. |

### ATG §8 and the hybrid vocabulary

Write `E=S+UP`, with `V` rows, width `d` and inner dimension `r`. `portPermutation` enumerates the complement of a common interval of size `g`, then that interval. Its start is `0` for output ports and `d/2` for input ports, assuming the interval fits. Each token can use the common coordinates and `f` cyclic ports on the complement. For `V ≥ d` the first `d` rows provide a matching. Unused allowed entries may be zero.

| Lean theorem | Statement and witness |
|---|---|
| `Chord.factor_barrier` | If `r<d`, then `rank(UP) ≤ r<d`, so multiplication by `UP` cannot distinguish all real directions. |
| `Chord.cyclic_support` | For `f ≥ 1` every nonzero entry in `cyclicBank` is common or uses cyclic offset zero, for any coordinate permutation. |
| `Chord.cyclic_minor` | Ordering the first `d` rows by the inverse permutation produces an identity minor. This construction works for both port layouts. |
| `Chord.cyclic_full_rank` | The reordered minor has determinant `+1`, hence the sparse witness has rank `d`. |
| `Chord.filled_positive` | Adding `UP` with inner width one and both factors all ones makes every entry strictly positive. |
| `Chord.filled_full_rank` | The same filled bank has rank `d` for `V ≥ d`. Its selected minor maps `x` to `x+(∑_j x_j)1`, which is injective. |

These are existence results. An arbitrary learned fill could cancel a sparse direction. The benchmark checks specific trained matrices independently.

### Rational bit bound and identity probe

For `0 ≤ δ<1`, put `x=δ^2`. Write `D(R)=∑_(ij)(I_(ij)-R_(ij))^2`. The rank argument uses every column of the identity table.

| Lean theorem | Statement and witness |
|---|---|
| `Chord.logTwoLower_bounds` | For `n>0`, `0<ℓ_n=2∑_(k<n)1/((2k+1)3^(2k+1))<ln 2` by the positive series. |
| `Chord.bit_deficit` | `-ln(1-x)/ln 2 ≤ x/((1-x)ln 2)` by applying `ln t ≤ t-1` to `t=(1-x)⁻¹`. Equality holds at zero. |
| `Chord.rational_bit_bound` | For rational `δ` the deficit is bounded by the exact rational `x/((1-x)ℓ_(21))`, using odd exponents through 41 as in `bit_bound`. |
| `Chord.probe_kernel` | If `D(R)<1` and `Rx=0`, then `x=0`. Rowwise Cauchy–Schwarz gives `∑ x_i^2 ≤ D(R)∑ x_i^2`. |
| `Chord.probe_invertible` | A real square `n`-matrix with `D(R)<1` is a unit and has rank `n`. |
| `Chord.probe_entry_bound` | If the entrywise absolute error sum is at most `B`, then `D(R) ≤ B^2`. |
| `Chord.probe64` | For the 64-dimensional probe, the entrywise bound and `δ=B/8<1/8` give `B<1`, invertibility and rank 64. |
| `Chord.sweep_rank64` | The local forward and reverse error bounds, common terminal table, identity input, recovered table `R` and summed certificate `B_T/8<1/8` imply invertibility and rank 64 directly. |
| `Chord.probe_sharp` | The one-dimensional zero matrix has `D=1` and rank zero. A non-strict threshold would fail. |

The bit inequality bounds the analytic expression. Its information-theoretic interpretation still requires the report's spectral assumptions. The rational proof ends before conversion to binary64. The rank result certifies the recovered probe table alone.

## [Chord/L1BIBOScanInvariance.lean](https://github.com/Llaminar/chord/blob/main/Chord/L1BIBOScanInvariance.lean)

### Finite gain

`scan` counts tokens. It starts at zero, so its value after `N ≥ 1` tokens is `z_(N-1)` under `z_0=av_0`, `z_(k+1)=ρ z_k+av_(k+1)`. Write `A_N=∑_(j<N)|aρ^j|`, `T=|tanh w|` and `a_1=g(1-ρ)tanh w`. Unless weakened in the table, `g>0` and `0<ρ<1`.

| Lean theorem | Statement and sharp case |
|---|---|
| `Chord.phase_range` | `ρ=σ(sθ+ξ)` lies strictly between zero and one for any real parameters, covering `ξ ∈ {-Δ,0,+Δ}`. |
| `Chord.response_step` | For `ρ>0` and arbitrary `a`, `A_(N+1)=ρ A_N+\|a\|`. |
| `Chord.response_exact` | With `a_1`, induction gives `A_N=gT(1-ρ^N)`, including the empty prefix. |
| `Chord.response_lt` | `A_N<g` for every finite horizon and finite logit. |
| `Chord.phase_gain` | The exact formula and strict bound hold after every real logit shift. |
| `Chord.scan_bound` | If `\|v_i\| ≤ B` for `i<N` and `ρ>0`, the absolute output is at most `A_N B` for arbitrary `a`. |
| `Chord.scan_uniform` | With `a_1` and `B ≥ 0`, the bound becomes `gB` for all lengths. One may take `B` to be the input sup norm. |
| `Chord.scan_attained` | A constant unit sign matching `a` attains `A_N` exactly. Either sign works at zero gain. |
| `Chord.unit_context` | With constant input `+1`, the signed state equals `gtanh w(1-ρ^N)`. |
| `Chord.tanh_amplitude` | `w ≠ 0` implies `T>0` by injectivity of the exponential. |

### Settling time

Let `Δ_(m,n)` denote the absolute difference in unit-context outputs at horizons `m<n`. The [length bounds](https://github.com/Llaminar/chord/blob/main/benchmarks/v5_arch/report.md#length-bounds-and-checkpoint-correctness) control amplitude but allow this shift.

| Lean theorem | Statement and witness |
|---|---|
| `Chord.gap_exact` | `Δ_(m,n)=gT(ρ^m-ρ^n)`. |
| `Chord.gap_strict` | The gap is strictly positive for `w ≠ 0`. |
| `Chord.gap_zero` | At `w=0` the gap vanishes at all lengths. |
| `Chord.gap_doubling` | If `m>0`, `n ≥ 2m` and `x=ρ^m`, then `Δ_(m,n) ≥ gTx(1-x)`. The exact formula gives equality at `n=2m`. |
| `Chord.gap_window` | Under the same length condition, `c ≤ x ≤ 1-c` suffices for `Δ_(m,n) ≥ gTc(1-c)`. |
| `Chord.gap_counterexample` | With `g=w=m=1`, `n=2`, `ρ=0.9` and `c=0.5`, persistence exceeds `c` but the gap is `0.09T<0.25T`. |

**A lower persistence bound alone is insufficient.** At `n=2m`, `x(1-x)` approaches zero as `x` approaches one. The extra upper bound in `gap_window` controls this case. Phase dilation changes the training decays while retaining the gain guarantee. Whether it improves extrapolation is empirical.

### Energy normalization and derivatives

The older coefficient is `a_2=√(1-ρ^2)tanh w`. Derivatives below are with respect to `ρ`.

| Lean theorem | Statement and scope |
|---|---|
| `Chord.derivative_L1` | `a_1'=-gtanh w`, with magnitude strictly below `g` for every real `ρ`. |
| `Chord.derivative_L2` | `\|a_2'\|=ρ T/√(1-ρ^2)` on the open unit interval. |
| `Chord.energy_response` | The infinite absolute impulse series for `a_2` sums to `T√((1+ρ)/(1-ρ))`. |
| `Chord.energy_blowup` | For `w ≠ 0` and every ceiling `M`, both the infinite gain and derivative magnitude exceed `M` throughout some left neighborhood of one. |
| `Chord.energy_witness` | A common `ρ ∈ (0,1)` exceeding both ceilings exists. This explains the effect of capping decay. It does not single out the benchmark's `0.85` cap. |

### Reversible depth

Use the finite-coordinate sup norm, for example on token-by-channel arrays of any length. Each mixer coordinate is a substochastic route or a scan with `g=2`. Let `P_i` be the product of the two linear legs' induced operator norms.

| Lean theorem | Statement and scope |
|---|---|
| `Chord.mixer_bound` | Nonnegative route weights summing to at most one and the scan estimate yield `‖ z‖_ ∈ fty ≤ 2‖ v‖_ ∈ fty` for every mixture of lanes. |
| `Chord.legs_bound` | If `‖ z‖_ ∈ fty ≤ C`, the composed legs have output norm at most `CP_i`. |
| `Chord.depth_bounds` | For `L>0`, both input norms at most `E`, scale `1/L`, the specified mixers and a coordinatewise tanh second update, `‖ v_L‖_ ∈ fty ≤ E+1` and `‖ u_L‖_ ∈ fty ≤ E+2(E+1)L⁻¹∑_(i<L)P_i`. |

The induction controls the right prefix by `E+i/L`, the coarser right bound `E+1`, the accumulated left bound and the next mixer norm. The constants are independent of sequence length for fixed operator bounds. They imply no uniform bound on trained weights or loss.

## [Chord/ClosMonarch.lean](https://github.com/Llaminar/chord/blob/main/Chord/ClosMonarch.lean) (20 theorems)

Formalizes 3-factor Clos-Monarch (`B_3 P^T B_2 P B_1`) and 2-factor Hadamard-Clos (`H_a P^T B_2 P B_1`) `O(d^(3/2))` projections, the `T7` strided slice-rank obstruction/recovery separation, symmetric `g^(1/k)` leg balance, and exact `k`-factor decoupled weight-decay matching:

| Lean theorem | Statement and scope |
|---|---|
| `Chord.clos3Params_eq`, `Chord.hmon2Params_eq` | Exact parameter counts `d(2a+b)` and `d(a+b)` (`3k^3` and `2k^3` at square `a=b=k`). |
| `Chord.hmon2_amgm`, `Chord.hmon2_amgm_eq_iff`, `Chord.clos3_amgm` | Exact AM-GM lower bounds `2 d^(3/2)` (sharp iff `a=b`) and `2√2 d^(3/2)`. |
| `Chord.clos3_beats_dense_iff`, `Chord.clos3_square_threshold`, `Chord.clos3_compression_witnesses` | Dense crossover `2a+b < ab` (`k > 3` square) and concrete ratios `4×` (`d=128`), `16/3×` (`d=256`), `64/3×` (`d=4096`). |
| `Chord.mon2Slice_det2_zero`, `Chord.rank1_id2_frobenius_lower_bound`, `Chord.mon2_T7_obstruction` | Every 2-factor Monarch `T7` slice has vanishing `2×2` minors (rank `≤ 1`) and squared Frobenius distance `≥ 1` from `I_2`. |
| `Chord.clos3_T7_exact_recovery`, `Chord.hmon2_T7_exact_recovery` | Both 3-factor Clos-Monarch and 2-factor Hadamard-Clos (`H(c_0, s) ≠ 0`, only 2 learnable legs) recover **any** `a × a` target slice with `0` residual. |
| `Chord.balanced_leg_product`, `Chord.unbalanced_vs_balanced_sensitivity` | Symmetric `g^(1/k)` init preserves exact gain `g` with equal leg sensitivity `g^(2/3)` vs `1/g` imbalance under `(1, 1, g)`. |
| `Chord.exact_k_factor_weight_decay`, `Chord.first_order_k_factor_decay_bernoulli`, `Chord.uncorrected_k_factor_overdecay` | Exact `k`-factor decoupled weight-decay formula `wd_leg = (1 - (1 - η wd)^(1/k)) / (η m)`, Bernoulli bound on first-order `wd/k`, and proof that uncorrected dense decay strictly over-decays for `k ≥ 2`. |

## [Chord/HouseholderDelta.lean](https://github.com/Llaminar/chord/blob/main/Chord/HouseholderDelta.lean) (24 theorems)

Formalizes Contractive Householder Gated Delta (`β ∈ [0, 2]`), the exact forced-response resonance blow-up as `β → 2`, the certified safe cap `β ≤ 3/2`, direction-preserving soft-ball value bounding, exact WY chunkwise equivalence (even at `a_t = 0`), and the Block-Doubling Schur inverse:

| Lean theorem | Statement and scope |
|---|---|
| `Chord.householder_normSq_exact`, `Chord.householder_contraction`, `Chord.householder_on_key`, `Chord.householder_eigenvalue_separation` | Exact Pythagorean identity `‖a(I - βkk^T)x‖^2 = a^2(‖x‖^2 - β(2-β)⟨x,k⟩^2)`, spectral contraction `≤ a` on `[0, 2]`, and negative-eigenvalue unlock on `(1, 2]`. |
| `Chord.delta_sos_identity`, `Chord.householder_delta_energy_step`, `Chord.householder_delta_uniform_bound` | Exact SOS identity `(β/(2-β))‖a(2-β)s - (1-β)v‖^2 ≥ 0` yielding `‖S'‖_F^2 ≤ a^2‖S‖_F^2 + (β/(2-β))‖v‖^2` and uniform bound `(β_max/(2-β_max)) R^2 / (1 - a_max^2)`. |
| `Chord.safe_beta_cap_multiplier`, `Chord.resonance_orbit_exact`, `Chord.resonance_witnesses_and_safe_cap`, `Chord.resonance_unbounded` | Exact period-2 resonance orbit `Z* = β / (1 - a(β-1))` reaching `4000` at `a=0.9995, β=2` and unbounded as `β → 2`, contrasted with unconditional `Z* < 3` and multiplier `≤ 3` under certified cap `β ≤ 3/2`. |
| `Chord.softBall_direction_preserving`, `Chord.softBall_normSq_lt` | `softBall R v = v / √(1 + ‖v‖^2/R^2)` preserves exact direction (`c > 0`) with strict uniform bound `‖softBall R v‖^2 < R^2`. |
| `Chord.chunkwise_state_unroll`, `Chord.wy_triangular_system_exact`, `Chord.block_doubling_schur_inverse` | Exact WY triangular equivalence to sequential Delta without division (valid at `a_t = 0` resets and `β ∈ [0, 2]`) and exact two-sided Block-Doubling Schur inverse of `[[A, 0], [C, B]]`. |

## [Chord/WindowAndPointer.lean](https://github.com/Llaminar/chord/blob/main/Chord/WindowAndPointer.lean) (56 theorems)

Formalizes strict sliding-window locality with null-key safety, truncated boundary convolution locality, erasable `S=1` pointer reset attenuation, and exact online-to-radix-sort equivalence for `last_2_successors`:

| Lean theorem | Statement and scope |
|---|---|
| `Chord.windowDenom_pos`, `Chord.windowAttn_empty`, `Chord.window_outside_zero`, `Chord.window_abs_le_max`, `Chord.window_abs_lt_max` | Strictly positive denominator (zero `0/0` NaN), exact `0` empty output, exact `0` outside-window sensitivity, and strict simplex bound `< M`. |
| `Chord.stacked_window_horizon`, `Chord.stacked_window_horizon_L4_W16`, `Chord.stacked_window_horizon_L6_W24`, `Chord.truncCausalConv_locality` | Exact `L * (W - 1)` stacked causal receptive field (`60` for `L=4, W=16`; `138` for `L=6, W=24`) and zero pre-window leak for truncated boundary conv taps. |
| `Chord.eraseWeight_eq_exp_logPrefix`, `Chord.eraseWeight_reset_bound`, `Chord.eraseWeight_post_reset`, `Chord.eraseWeight_two_slot_bounds` | **Ideal unclipped retention model:** exact log-prefix identity, unclipped attenuation `≤ ε` whenever a reset `k_r ≤ ε` lies in `(s, t]`, post-reset immunity `(1 - δ)^(t - s)`, and convex 2-slot bounds (for the implementation-faithful clipped `10^-6` / `exp(-30)` floor model and counterexample, see `SuffixPointerV65.lean`). |
| `Chord.last2Online_eq_last2Spec`, `Chord.packKey_lt_iff`, `Chord.packKey_injective`, `Chord.last2_within_offset3`, `Chord.last2Online_eq_offset3_on_sorted` | Exact equivalence of online `O(1)` tracking, declarative `last2Spec`, and GPU sorted offset-3 lookup, plus exact 20-bit key-packing injectivity for `N < 2^20`. |

## [Chord/ModularLatticeRails.lean](https://github.com/Llaminar/chord/blob/main/Chord/ModularLatticeRails.lean) (49 theorems)

Formalizes bitwise-exact `BitVec 64` modular-lattice reversibility, `O(1)`-depth ResFormer anchors, general `AB = 0` dynamic bitwise-reversible Hyper-Connections, direct cross-rail shear (`rHC-Shear`), exact attenuation/Fibonacci path counts, `RMSNorm` scale invariance, and formal proofs of all four Astra 6.3 `SO(2)` critiques:

| Lean theorem | Statement and scope |
|---|---|
| `Chord.bitvec64_lattice_exact_bijection`, `Chord.bitvec64_wraparound_zero_bit_flips`, `Chord.bitvec64_anchored_exact_bijection` | Exact `0`-bit-flip two-sided bijection on `Fin d → BitVec 64` across arbitrary depth `L` and wraparound (`INT64_MAX+1`, `UINT64_MAX+1`), plus constant `1`-anchor ResFormer `V_0` replay. |
| `Chord.ab_zero_hc_bijective`, `Chord.hcReverse_comp_hcForward`, `Chord.crossRail_bitvec64_exact_bijection`, `Chord.crossRailStep_zero_coupling`, `Chord.crossRail_breaks_parity_isolation` | General `AB = 0` dynamic reversible HC theorem (zero routing tape) and zero-init direct cross-rail shear `u' = u + Q(α_f F(v) + γ_f v)` breaking parity isolation while preserving exact `BitVec 64` inversion. |
| `Chord.rev_mean_readout_exact`, `Chord.attenuation_L6_exact`, `Chord.revPathCount_depth`, `Chord.revPathCount_L6_exact`, `Chord.rmsnorm_half_eq_four_eps` | Exact attenuation coefficients (`α/2 = 1/(2√6)`, `α^2/2 = 1/12` at `L=6`), exact Fibonacci path count `Nat.fib (2L+3) - 1` (`609` vs `4096` at `L=6`), and `RMSNorm_ε((u+v)/2) = RMSNorm_{4ε}(u+v)`. |
| `Chord.three_shear_eq_rot_bounded`, `Chord.int_three_shear_not_isometry`, `Chord.twelve_rotations_cancel_shortcut`, `Chord.asymmetric_zero_rail_dead_branch` | Bounded `t = tanh r` `SO(2)` lifting over `ℝ`, explicit integer counterexample `(1,0) ↦ (1,1)` breaking norm conservation (`1 ≠ 2`), `12 × 7.5°` identity-shortcut annihilation, and dead Layer-0 branch at `(e, 0)`. |

## [Chord/ArchitectureV63.lean](https://github.com/Llaminar/chord/blob/main/Chord/ArchitectureV63.lean) (6 theorems)

End-to-end unified specification composing all v6.3 pillars and Astra audit fixes:

| Lean theorem | Statement and scope |
|---|---|
| `Chord.delta_gate_calibration` | Exact `1:1` Window-vs-Delta output calibration `sigmoid(log(σ/(1-σ))) = σ`. |
| `Chord.factored_delta_gate_beats_dense` | Rank-`r` Delta gate projection `r(d + 2d/d_h)` strictly beats dense `Θ(d^2)` gate iff `r(d_h + 2) < 2d`. |
| `Chord.chordV63_delta_certified` | Uniform `≤ 3 d_h / (1 - a_max^2)` Frobenius state bound and `Z* < 3` resonance immunity for any `ChordV63Config`. |
| `Chord.chordV63_end_to_end_certified`, `Chord.v63_scale_witnesses` | Master composition theorem combining `BitVec 64` anchored bijection, `O(d^(3/2))` `Clos3`/`T7` recovery, `N < 2^20` radix-sort pointer equivalence, and reset attenuation across concrete scales `d ∈ {128, 256, 512, 4096}`. |

## [Chord/V63ResourceBounds.lean](https://github.com/Llaminar/chord/blob/main/Chord/V63ResourceBounds.lean) (13 theorems)

Formalizes the exact per-step FLOP ledger, hardware roofline arithmetic intensity, and peak-VRAM decomposition for `Chord v6.3` versus a dense Transformer:

| Lean theorem | Statement and scope |
|---|---|
| `Chord.v63_flops_linear_in_N`, `Chord.v63_beats_dense_flops_iff`, `Chord.v63_strict_crossover_horizon` | Exact `O(B·N)` training FLOPs (`Param + Window + ChunkwiseDelta`) and explicit context-length crossover `N*` beating dense `O(B·N^2)` attention. |
| `Chord.v63_t4_prose_flop_witness`, `Chord.v63_frontier_32k_flop_witness` | Certified `> 2.6×` (`mult=6`) / `> 2.1×` (`mult=8`) FLOP reduction on T4 (`d=256, N=512`) and `> 15×` reduction at frontier (`d=4096, N=32768`, even counting `8P` replay). |
| `Chord.clos3_unfused_ai`, `Chord.clos3_fused_ai`, `Chord.roofline_fused_le_unfused`, `Chord.clos3_ai_hardware_witnesses` | Exact unfused (`√d/2`) vs SRAM-fused (`3√d/2`) Clos-Monarch arithmetic intensity (`3×` HBM traffic reduction; `8 -> 24` at `d=256`, `96` at `d=4096`). |
| `Chord.chunked_ce_vram_ratio`, `Chord.rail_int32_saves_one_third`, `Chord.reversible_vram_beats_stored_iff`, `Chord.v63_t4_vram_floor_witness` | Exact `B·N / T_chunk` logit-VRAM reduction via chunked cross-entropy, `1/3` rail savings from `int64` to `int32`, depth-`L` reversible crossover, and certified `< 265 MB` T4 reversible floor (`6×` below eager `1,590 MB`). |

## [Chord/ArchitectureV64.lean](https://github.com/Llaminar/chord/blob/main/Chord/ArchitectureV64.lean) (31 theorems)

Formalizes all four `Chord v6.4` architectural upgrades from the Astra 6.3 residual-traffic audit and HazyResearch MAD `fuzzy-in-context-recall` diagnosis:

| Lean theorem | Statement and scope |
|---|---|
| `Chord.seqShearForward_bijective`, `Chord.seqShear_bitvec_exact_bijections`, `Chord.seqShear_noninvertible_provisional_still_bijective` | Arbitrary-depth alternating Sequential Single Shear (`f = F(x), t = x + f, g = G(t), y' = y + f + g`) is a two-sided exact bijection on `Fin d → BitVec 64` and `Fin d → BitVec 32` even when `x ↦ x + F(x)` collapses to `0`. |
| `Chord.seqShear_L2_direct_composition`, `Chord.seqShear_halves_rail_traffic` | Direct Layer-0 -> Layer-1 composition at `L = 2` (eliminating leapfrog parity isolation) and exact `50%` logical training rail-traffic cut (`120d -> 60d`). |
| `Chord.pathRec_mono_m`, `Chord.meanReadoutPaths_mono_m`, `Chord.path_separation_L6_exact`, `Chord.periodic_rail_sync_annihilation_counterexample` | Exact `L = 6` compositional path separation: parallel (`337`) < `v6.3` leapfrog (`609`) < `v6.4` sequential single shear (`2,017`, `> 3.3×` leapfrog), plus explicit `(e, e) ↦ (-e, e) ↦ 0` annihilation counterexample defeating periodic rail averaging. |
| `Chord.unpack64_pack64_exact`, `Chord.bitvec64_or_unpack_exact`, `Chord.fp16_q30_divisible_by_64`, `Chord.shared_residue_invariant_exact`, `Chord.fp16_packed_and_seqShear_traffic_bounds` | Bit-exact FP16 shared-residue lattice packing (`u = 64·U + r`, `v = 64·V + r` with `(U.signExtend 64 <<< 6) \|\|\|r.zeroExtend 64`), universal Q30 divisibility `2^30 · (m/2^24) = 64m ≡ 0 (mod 64)`, inductive shared-residue invariance, and exact byte savings (`9/16` primal, `17/24` live storage, `19/30` leapfrog, `19/60` combined with `SeqShear`). |
| `Chord.conj3_odd_in_a`, `Chord.conj3_trigram_sign_cancellation`, `Chord.silu_positive_orthant_bias` | Odd sign-equivariance and exact cross-sign cancellation of overlapping degree-3 conjunctive keys contrasted with strict `SiLU(x) + SiLU(-x) > 0` positive-orthant crowding for all `x ≠ 0`. |
| `Chord.cappedGateRank_le_sqrt`, `Chord.cappedGateRank_scale_witnesses`, `Chord.chordV64_master_certified` | `O(√d)` `CalibratedDeltaGate` cap (`2 * d * cappedGateRank d H ≤ 2 d √d` for all `d ≥ 256`; `4×` cut at `d = 4096`: `524,288` vs `2,097,152`) and master `Chord v6.4` certification theorem. |

## [Chord/SuffixPointerV65.lean](https://github.com/Llaminar/chord/blob/main/Chord/SuffixPointerV65.lean) (54 theorems)

Formalizes the P0 retrieval, bounded GPU radix-merge planner (given signed-key `argsort` semantics), implementation-faithful `v6.4` pointer & clipped-erasure semantics, `0/1/2`-slot masked null softmax, `ImplementationDerived` shared-forward `forward64` vs `forward65` argmax separations, and explicit `v6.5` defeat counterexamples:

| Lean theorem | Statement and scope |
|---|---|
| `Chord.insertTop2_correct`, `Chord.suffixBackoffMerge_eq_spec`, `Chord.suffixBackoffSpec_causal`, `Chord.v65_general_fuzzy_dominance`, `Chord.v65_preserves_mqar_unigram` | Exact global top-2 characterization (`IsTop2`), **universal** Rank-1 and Rank-2 equality `∀ ids t, suffixBackoffMerge ids t = suffixBackoffSpec ids t`, strict causality, conditional latest-trigram Rank-1 dominance, and unique-key MQAR singleton retrieval. |
| `Chord.ngramCode_eq_iff_suffixMatchLen_ge`, `Chord.packedSuffixKey_bitvec_exact`, `Chord.exists_sortedKeyOrder`, `Chord.sortedSuffixBlock_complete`, `Chord.orderTop2_eq_offset3`, `Chord.gpuSuffixPlan_eq_spec` | Bounded GPU planner correctness **given signed-key `argsort` semantics** (`N < 2^20`, zero-indexed `V ≤ 16,383` via `ids k + 1 < 2^14`): prefix-masked 14-bit `m`-gram codes (`0` reserved), nonnegative 62-bit `BitVec 64` `(code <<< 20) \|\|\|pos` arithmetic + signed/unsigned order preservation, non-vacuity of `SortedKeyOrder` via `Tuple.sort`, sorted-block derivation of `hmono`/`hmem`/`hsurj`, masked per-order offset-3 extraction, and universal Rank-1/Rank-2 equality `gpuSuffixPlan = suffixBackoffSpec`. |
| `Chord.v64_fuzzy_episode_unigram_miss`, `Chord.v64_unigram_evicts_after_two_collisions`, `Chord.v64_eviction_zero_target_bonus` | Concrete (`fuzzyCollisionEpisode`, 15-token prefix `0..14`, `t = 14`) and arbitrary-`N` unigram 2-slot eviction; absence of target token from both routed successors forces zero `v6.4` target bonus. |
| `Chord.clippedEraseWeight_reset_bound`, `Chord.v64_clipped_erasure_counterexample`, `Chord.v64_pointer_weights_cases`, `Chord.v64_readGate_candidate_substitution_invariant`, `Chord.v64_readGate_candidate_blind`, `Chord.v64_selector_shift_invariant`, `Chord.v64_copyBoost_exact` | Implementation-faithful clipped erasure (`[-30, 0]`, `max(k_i, 10^-6)`) with routed finite-sigmoid counterexample (`s = 1, t = 2`, `k = σ(-log 99999999) = 10^-8`, `10^-6/3 > 10^-8`), `0/1/2`-slot weights & `v64MixerPointer` output cases with `s < 2`/`t = 0` masks, fixed-query-state outer-gate substitution invariance & equal-retention mass identity, common score-shift invariance, and exact Layer-0 `copy_boost` expansion (`boost[c - 1]`, supplied or `ImplementationDerived` effective inputs). |
| `Chord.v65_maskedNull_cases`, `Chord.v65_copy_mass_strictly_increases`, `Chord.v65_singleton_accepts_rejects`, `Chord.v65_nullSoftmax3_rejects_bad`, `Chord.v65_nullSoftmax3_accepts_confident`, `Chord.v65_clipped_erasure_bound` | Exact `0/1/2`-slot masked null softmax with `3 × 2` table `B : Fin 3 → Fin 2 → ℝ` and `v65MixerPointer`, strict copy-mass increase (and null-mass decrease) under positive common score shift, exact iff singleton acceptance/rejection thresholds `log((1 - ε)/ε)` & `log(ε/(1 - ε))`, 2-slot acceptance/rejection, and clipped erasure bound `≤ max(max ε 10^-6, exp(-30))`. |
| `Chord.v65_positive_base_margin_separation`, `Chord.v64_v65_eviction_forward_separation`, `Chord.v64_v65_same_candidates_separation`, `Chord.v64_v65_same_candidates_witness`, `Chord.v65_defeated_counterexamples`, `Chord.v65_pointer_param_delta` | General non-zero base-logit margin separation, effective-state `ImplementationDerived` (distinct Layer-0 `E0`-derived `keep64` and deep `H`-derived `keep65`, finite-sigmoid `k = σ(log 9) = 0.9`) shared-forward argmax separations for BOTH eviction (`fuzzyCollisionEpisode`, comparing routed slots `(11, 7)` vs `(3, 11)`) AND controlled same-candidate scoring (`A B C 10 D B C 11 A B C`, exact threshold `a_3 - a_7 > log(E_7 / E_3)` + separate full-argmax witness), `ImplementationDerived` defeat counterexamples (conflicting newer trigram yielding both Rank-1 AND wrong prediction, non-constant-state aggressive erasure on `keep65` with realizable `keep64`, strict `> γ65` adverse base logits on `controlledScoringEpisode` at `t = 10` for `0 ≤ γ65`), and exact pointer parameter delta `2d + 5L + 6` (`+272` MAD / `+548` prose). |

## [Chord/PipelineDynamicsV65.lean](https://github.com/Llaminar/chord/blob/main/Chord/PipelineDynamicsV65.lean) (42 theorems)

Formalizes P1 actual clipped gradient routing, Python-faithful integrated `conjConv4` + `softBall` + multi-step `HouseholderDelta` lag alignment, and checked initial-packing / FP16 reversible execution with observable terminal readout:

| Lean theorem | Statement and scope |
|---|---|
| `Chord.ce_target_bonus_residual`, `Chord.v64_copyBoost_fderiv_terminal_zero`, `Chord.v65_deepBonus_fderiv_singleton`, `Chord.v65_deepBonus_fderiv_ne_zero` | Finite-vocab softmax CE residual shrinkage (symmetric across `v6.4` and `v6.5`), zero terminal-state Fréchet derivative for `v6.4` `copy_boost` (fixed initial inputs), and smooth unclipped singleton specialization `v65SingletonBonus` derivative + nondegeneracy witness. |
| `Chord.v65_deepBonus_actual_fderiv_interior`, `Chord.v65_deepBonus_actual_fderiv_keep_saturated`, `Chord.v65_deepBonus_actual_fderiv_logsum_saturated`, `Chord.v65_deepBonus_saturated_keep_diverges_from_smooth`, `Chord.v65_deepBonus_actual_zero_cases`, `Chord.v65_deepBonus_preceding_context_nonzero_deriv` | **Actual clipped `v65DeepBonusAtQuery` `HasFDerivAt`:** routed-**singleton** strict-interior local equivalence & exact derivative (`10^-6 < k_t(h)` and `-30 < logPrefixPrev + log k_t(h)`), BOTH routed-**singleton** saturated branches (`k_t(h) < 10^-6` and log-sum `< -30`, proving `w_k` drops to `0` while retaining the read-channel term `(γ * E_sat * π₁ * (1 - π₁)) • dotCLM w_r`, which can itself vanish when `γ = 0` or `w_r = 0`; clipping kinks excluded), formalized counterexample separating actual clipped `fderiv = 0` from smooth unclipped `fderiv ≠ 0` at `k_t = 10^-8`, **all-plan** (0/1/2-slot) current-query zero-gradient cases (empty plan, non-matching target across all routed slots, `γ = 0`, `w_r = w_k = 0` with preceding states fixed), and nonzero preceding-context derivative `1 / 8` through `ρ_{3,2}` even at `w_r = w_k = 0`. |
| `Chord.hasFDerivAt_ceLoss`, `Chord.combinedCE_backbone_chain_rule`, `Chord.combinedCE_nonzero_copy_pullback_witness`, `Chord.v64_drop50_expected_raw_bonus` | Exact finite-vocab CE Fréchet derivative, combined chain rule `r^T (D_base + D_B)` (without claiming unconditional non-vanishing), concrete `V = 2` routed singleton witness proving actual CE copy pullback is strictly nonzero at `W_head = 0`, and two-point expectation of an abstract shared-mask raw bonus (does not model nonlinear backbone/logit/loss/gradient expectations). |
| `Chord.conjConv4_causal`, `Chord.conjConv4_lag0_can_encode_previous`, `Chord.laggedWriteKey_exact`, `Chord.delta_prewrite_read_unroll`, `Chord.delta_lagged_two_write_separation`, `Chord.delta_integrated_conjConv4_separation`, `Chord.delta_lagged_recovery_error_bound`, `Chord.delta_lagged_can_hurt_same_position` | Width-4 `ConjunctiveShortConv` causality & honest lag-0 1-step-shift capability, multi-step `HouseholderDelta.deltaRun` pre-write unroll, conditional projected-key recurrence identities, **Python-faithful integrated end-to-end witness** (`models_chord_v64.py:289–318`, `models_chord_v62.py:167–171`: linear projection before `conjConv4Vec`, `F.normalize` dividing by `max(‖u‖, 10^-6)`, signed `conjConv4Vec` + `softBall (√2)` values → `deltaRun`, proving strictly unequal reads `r64 ≠ r65` and exact squared error `‖r65 - v 1‖^2 = 0 < 181 / 150 = ‖r64 - v 1‖^2`), coordinatewise recovery bound, and honest same-position limitation witness. |
| `Chord.v65_seqShear_exact_64_32`, `Chord.fp16_decode_q30_multiple64`, `Chord.packedFallback_lossless`, `Chord.checkedQuotient_bitvec64_exact`, `Chord.checkedPackInitial_exact`, `Chord.checkedPackedUpdate_commutes_unpacked`, `Chord.packedAdvance_eq_wideAdvance`, `Chord.packedInvert_eq_wideInvert`, `Chord.v65_invert_advance`, `Chord.v65_advance_invert`, `Chord.v65_run_and_read_reversible` | Exact `BitVec 64`/`32` `SeqSingleShear` bijections, exact finite IEEE-754 binary16 (normal + subnormal) Q30 `mod 64` divisibility, checked initial packing (`models_chord_v64.py:383–399`) + checked `int32`/`int64` packed updates commuting with unpacked 64-bit arithmetic, BOTH directions of unpacked bit-exact reversal (up to representation widening tag), and integrated observable `v65RunAndRead` deriving `ImplementationDerived` terminal `forward65` logits while recovering `(u0, v0)` via `packedInvert` with zero readout inputs. |

## [Chord/SemanticPagingV66.lean](https://github.com/Llaminar/chord/blob/main/Chord/SemanticPagingV66.lean) (57 theorems)

Formalizes the external terminal `SemanticEvidenceHeadV66` retrieval head (`Dense` vs `Certified Paged` on identical weights), temperature concentration with a learned null/abstain gate, joint box+ball page score bounds, universal Euclidean error certificates, and Step-0 zero-init nonlinear terminal fusion:

| Lean theorem | Statement and scope |
|---|---|
| `Chord.visibleDenseZ_ge_null`, `Chord.unit_norm_sqrt64_collapse_v66`, `Chord.learned_inv_temp_concentration_with_null` | Strictly positive null-augmented semantic denominator (`Z ≥ u > 0`), `1/√64` score-concentration collapse on unit keys, and sharp `≥ 9/10` concentration via learned inverse temperature `τ` with null gate. |
| `Chord.page_score_in_interval`, `Chord.page_weighted_jensen_exp`, `Chord.paged_euclidean_error_cert`, `Chord.informative_certificate_lt`, `Chord.concretePagedRetrieval_cert` | Soundness of joint box+ball score interval `[l_c, h_c]`, weighted Jensen lower bound `Z_lb ≤ Z_dense`, universal Euclidean certificate `‖y_paged − y_dense‖₂ ≤ min(2M, 2M · E_tail / Z_lb)`, strict informativeness threshold, and deterministic top-page concrete specialization. |
| `Chord.terminalFusedLogits_zero_fusion`, `Chord.multi_read_nonlinear_separation_witness`, `Chord.strong_missed_grounding_separation_witness` | Exact `v6.5` logit equivalence at Step-0 zero-init fusion, multi-read nonlinear expressivity separation over linear readout, and concrete missed-grounding separation witness. |

## [Chord/MultimodalAndSemanticV66.lean](https://github.com/Llaminar/chord/blob/main/Chord/MultimodalAndSemanticV66.lean) (127 theorems)

Formalizes decoupled multimodal schedules (`ValidSchedule`), completed-event/document causality, protected Delta instruction heads over arbitrary media spans, pre-truncation typed 3-order GPU suffix routing, frozen lexical erasure clocks, end-to-end multimodal `[0, 0]` `BitVec 64` reversibility, and `Clos-3` Polar cubic Newton-Schulz dynamics:

| Lean theorem | Statement and scope |
|---|---|
| `Chord.docMaskedWindow_local`, `Chord.deltaRun_protected_span_exact`, `Chord.unprotected_delta_decay_trajectory_witness` | Exact completed-event & document locality (`0.0` cross-doc/future leak), exact `(a = 1, β = 0)` identity hold of protected Delta heads across arbitrary non-text media spans, and unprotected decay counterexample. |
| `Chord.typedGpuSuffixPlan_eq_spec`, `Chord.frozen_lex_clock_over_media_span`, `Chord.v66_full_prepared_multimodal_causal_and_reversible`, `Chord.v66_checked_prepared_multimodal_refinement` | Pre-truncation typed GPU suffix planner exactness over interleaved media spans, frozen lexical erasure clock (`log k = 0` on non-text tokens), end-to-end multi-head multimodal causality & `[0, 0]` `BitVec 64` reversibility, and checked int64 no-wraparound refinement. |
| `Chord.nsCubicScalar_iter_invariant`, `Chord.nsCubicMat_frobNorm_iter_contractive`, `Chord.clos3_polar_block_update_and_composition`, `Chord.clos3_polar_persistent_leg_savings` | Cubic Newton-Schulz `[0, 1]` singular-value monotonicity, Frobenius-normalized matrix contraction, 3-stage Clos-3 block update Lipschitz composition, and exact `257/512` (`49.8046875%`) persistent leg-moment state savings. |

## [Chord/OptimizationAndPagingBoundsV66.lean](https://github.com/Llaminar/chord/blob/main/Chord/OptimizationAndPagingBoundsV66.lean) (37 theorems)

Formalizes key-clustering dense invariance, FP32 centroid-rounding-safe Jensen bounds, the sharp `arcsinh(1)` informative-certificate threshold, quadratic Polar overshoot vs RMS-trust descent, and 3-stage Clos-3 operator contraction:

| Lean theorem | Statement and scope |
|---|---|
| `Chord.visibleDenseRetrieval_permits_invariant`, `Chord.page_centroid_unique_minimizer`, `Chord.page_weighted_jensen_exp_approx`, `Chord.sharpTailFactor_lt_one_iff_lt_log_one_add_sqrt_two`, `Chord.paged_cert_strictly_informative_sharp`, `Chord.paged_zero_radius_exact` | Exact invariance of dense retrieval under key-space page clustering, unique centroid variance minimizer, rounding-safe Jensen bound, sharp `arcsinh(1) = log(1 + √2) ≈ 0.8814` informative-certificate boundary, and zero-radius exact equality. |
| `Chord.nsCubicMat_frobSq_le_dim`, `Chord.polarQuadBound_unique_minimizer`, `Chord.polar_constant_step_quadratic_overshoot_witness`, `Chord.polarStepScale_saturated_descent`, `Chord.rmsTrustPolar_saturated_trajectory`, `Chord.clos3_rmsTrust_three_stage_bound` | Cubic NS Frobenius energy bound `≤ k`, optimal quadratic step & constant-step overshoot witness, implementation-faithful RMS-trust `polarStepScale` conditional descent, exact-real exponential upper envelope, and 3-stage Clos-3 operator contraction. |

## [Chord/ATGVisionAndUnifiedOptV67.lean](https://github.com/Llaminar/chord/blob/main/Chord/ATGVisionAndUnifiedOptV67.lean) (314 theorems — Parts I–V.4)

Formalizes the complete `Chord v6.7` mathematical foundation across **Parts I–V.4** (`13,540` lines): Geometry-Aware Training & low-rank first-order page moments, linear `O(P)` `ChordVisionStemV67` (`NormalizedBiExpScan2D` + 3-tier `V8 → V7` visual memory), 100% AdamW-free unified ATG dual-norm optimization (`ChordATGOptim` `O6`), Part V width-scaled NS (`Clos-3` semantic head, `BlockPolar`, Cadence-`K`), and Part V.4 box-bounded `RMSNorm` FP16/Q30 safety:

| Lean theorem | Statement and scope |
|---|---|
| `Chord.compactnessLoss_nonneg`, `Chord.compactnessLoss_trivial_collapse_witness`, `Chord.exp_firstOrder_remainder_bounds`, `Chord.page_firstOrderApprox_sharp_cosh_cert`, `Chord.page_firstOrderApprox_sharp_cosh_attains`, `Chord.firstOrderRem_lt_sharpTailFactor_on_unit` | **Part I:** Nonnegative GAT compactness loss (`L_compact`) & collapse witness, sharp `O(Δ²)` `cosh(Δ) − 1` first-order page approximation certificate (`V_p + τ C_p q`) with exact attainment and strict dominance over zero-order `sinh(Δ)` on `(0, 1]`. |
| `Chord.exact_lookup_requires_rank`, `Chord.grid_diameter_exact`, `Chord.axial_directed_edges_exact`, `Chord.normBiLine_inverse_exact`, `Chord.axial2D_inverse_exact`, `Chord.axial2D_bibo_exact`, `Chord.vision_work_linear_bound`, `Chord.vision_rail_gain_initial_pack`, `Chord.vision_checked_stack_refinement`, `Chord.crossTierRetrieval_full_exact` | **Part II:** Positive-kernel rank lower bound, exact 2D lattice diameter & communication edges, exact tridiagonal inverse and uniform BIBO bound of `NormalizedBiExpScan2D`, `O(P)` linear vision work (`172,032` vs `536,576` params), `[-0.04, 0.04]` `rail_norm` Q30 headroom, and 3-tier `V8 → V7` exact cross-tier retrieval. |
| `Chord.rect_spectral_nuclear_duality`, `Chord.rms_operator_eq_scaled_spectral`, `Chord.block_max_spectral_dual`, `Chord.head_row_logit_dual`, `Chord.tied_embedding_head_intersection`, `Chord.rectNS_cubic_transpose_equiv`, `Chord.rectNS_cubic_iter_contractive`, `Chord.rectNS_quintic_invariant`, `Chord.scalar_softSign_regularized_optimal`, `Chord.guarded_atg_optimizer_end_to_end_stationarity`, `Chord.atg_half_adam_exact`, `Chord.v67_chart_momentum_bytes_witness` | **Part III:** Unified 4-geometry ATG dual-norm optimality (`clos3_block`, `rect_matrix`, `vocab/head/tied/pos_row`, `filter_dw`/`scalar_softsign`), auto-oriented rectangular cubic & monotone-quintic Newton-Schulz contraction, zero-slack alignment safeguard `atgGuardedGroupStep` end-to-end stationarity, and exact `4N` O6 state witness (`5,458,224 B` vs `10,916,448 B` AdamW). |
| `Chord.lowRank_storage_crossover_iff`, `Chord.lowRank_page_storage_64x64_witness`, `Chord.page_lowRank_exact_when_rank_ge_card_sub_one`, `Chord.page_lowRank_svd_factors_exist`, `Chord.paged_lowRankFirstOrder_retrieval_cert`, `Chord.lowRank_truncation_term_sharp_witness` | **Part IV:** Exact page moment storage crossover (`r < m·d_K·d_V / (d_K + d_V)`), concrete `64×64, m=16` witnesses (`512` / `1,024` vs `4,096` scalars = `0.314×` / `0.564×` raw KV), truncated SVD `1/√(r+1)` Eckart–Young tail decay, certified low-rank multi-page retrieval, and sharp truncation witness. |
| `Chord.v67_clos3_semantic_head_scale_witness`, `Chord.blockwise_nuclear_l2_polar_optimal`, `Chord.blockwise_ns_flops_scale_witness`, `Chord.cadence_off_fallback_zero_ns`, `Chord.cadence_guarded_atg_stationarity`, `Chord.cadence_exec_amortized_ns_work` | **Part V.1–V.3:** Width-scaled `Clos-3` semantic head (`90,888` vs `459,528` @ `d=256`, `79.2× → 669.5×` NS FLOPs speedup), optimal `B×B` blockwise nuclear-`ℓ₂` polar updates, and Cadence-`K` amortized NS with zero-NS Frobenius off-cadence descent & end-to-end stationarity. |
| `Chord.unbounded_softSign_linear_divergence`, `Chord.unbounded_rmsNorm_swiglu_overflows_fp16_and_q30`, `Chord.unbounded_rmsNorm_swigluOut_q30_guard_violation`, `Chord.box_softSign_rmsNorm_l2_bound`, `Chord.box_rmsNorm_swiglu_fp16_q30_safe`, `Chord.v67_box_rmsNorm_fp16_q30_witness`, `Chord.v67_box_rmsNorm_nonvacuous_instantiation` | **Part V.4 (Exact-Real `ℝ` Scope):** Proves unbounded `scalar_softsign` on `RMSNorm` gains diverges linearly (`γ_T ≥ γ_0 + c·T`), driving both SwiGLU hidden product and projected `swigluOut` strictly past binary16 RNE overflow (`65,520`) and violating `checkedRoundQ30`'s `2^62` guard; conversely proves box-projected `[-B_norm, +B_norm]` (`B_norm = 4`) keeps `‖RMSNorm_γ(x)‖₂ ≤ B_norm √d` for all `T`, certifying exact-real FP16-range (`< 65,504`), Q30-guard safety, and explicit `1/2`-ULP Q30 accuracy at `0` extra persistent optimizer bytes (`4N` unchanged). |

## [Chord/SemanticScalingAndCertsV67.lean](https://github.com/Llaminar/chord/blob/main/Chord/SemanticScalingAndCertsV67.lean) (70 theorems — Parts VI.1–VI.4)

Formalizes sub-quadratic semantic training complexity, direct query-ball multi-hop retrieval composition, exact terminal-fusion `Top-1` / cross-entropy / sharp `2·tanh(ε/2)` Softmax-TV certificates, and §VI.4 secant-enhanced exponential page moments with remote-tail omission:

| Lean theorem | Statement and scope |
|---|---|
| `Chord.spherical_cone_pointwise_centroid_iff`, `Chord.temporal_cancellation_vs_cone_witness`, `Chord.causal_prefix_cone_recurrence`, `Chord.paged1Level_sqrt_complexity`, `Chord.subquad_semantic_train_complexity` | **Part VI.1:** Exact spherical-cone centroid characterization, temporal cancellation witness, causal prefix cone recurrence, `O(N√N)` 1-level paged complexity, and sub-quadratic semantic training complexity bounds. |
| `Chord.queryBall_retrieval_cert`, `Chord.queryBallPagedRetrieval_fullOpen_eq`, `Chord.multiHop_queryBall_composition`, `Chord.multiHop_queryBall_fullOpen_exact` | **Part VI.2:** Direct query-ball-to-score-radius retrieval certificate (`R_eff`), full-open exactness, and inductive `H`-hop query-ball composition. |
| `Chord.pulledBack_fusion_logit_pair_cert`, `Chord.output_logit_top1_preserved`, `Chord.output_logit_top1_preserved_linf`, `Chord.softmax_l1_le_two_tanh_half`, `Chord.softmax_l1_tanh_sharp_witness`, `Chord.output_logit_ce_and_softmax_tv_cert` | **Part VI.3:** Exact pullback of semantic retrieval perturbations through the nonlinear fusion MLP & vocab head, certified `Top-1` argmax preservation, sharp `‖softmax(z̃) − softmax(z)‖₁ ≤ 2·tanh(ε/2)` with exact attainment witness, and cross-entropy / Softmax-TV certificates. |
| `Chord.exp2_softmax_exact`, `Chord.exp_le_secantChord`, `Chord.secant_factor_lt_one_and_cosh_sub_one`, `Chord.page_secantApprox_cert`, `Chord.pagedSecantTail_le_coshTail`, `Chord.paged_secantLowRank_retrieval_cert`, `Chord.paged_tangentLowRank_secant_cert`, `Chord.paged_remoteTail_omission_cert`, `Chord.paged_remoteTail_omission_openedOnly_cert` | **Part VI.4:** Exact base-2 Flash softmax identity, secant exponential chord inequality `1 − sech(Δ) < min(1, cosh(Δ) − 1)` strictly dominating the tangent bound for all `Δ > 0`, certified low-rank secant retrieval, and certified remote-tail page omission. |

## [Chord/InferenceComplexityV67.lean](https://github.com/Llaminar/chord/blob/main/Chord/InferenceComplexityV67.lean) (70 theorems — Part VII)

Formalizes bit-exact streaming prefill-then-decode equivalence across every `Chord v6.7` component, box-free ball-only secant retrieval (`640` vs `768` MACs/page), unit-prior self-contained reopening `Top-1` certification, and universal `L ≥ 256` cache-memory, HBM-traffic, and decode-MAC crossover theorems:

| Lean theorem | Statement and scope |
|---|---|
| `Chord.convBuf_prefill_then_decode_exact`, `Chord.windowRing_prefill_then_decode_exact`, `Chord.deltaDecode_prefill_then_decode_exact`, `Chord.suffixPtr_prefill_then_decode_exact`, `Chord.boundedPtrReplay_exact_of_no_collision`, `Chord.encodedUnigramTable_exact_last2Spec`, `Chord.typedSuffixPtr_prefill_then_decode_exact`, `Chord.chordBackbone_prefill_then_decode_docConv_exact` | Exact streaming prefill-then-decode equivalence for doc-masked short convolutions, sliding-window ring buffers, segmented Delta recurrences, unbounded / fixed-capacity bounded / finite-horizon encoded / document-aware multimodal typed suffix pointers, and the composed `Chord v6.7` backbone. |
| `Chord.streamingPage_partition_exact`, `Chord.streaming_secant_lazy_top1_preserved`, `Chord.ballSecant_indep_of_box`, `Chord.paged_ballSecantLowRank_retrieval_cert`, `Chord.streaming_ballSecant_lazy_top1_preserved`, `Chord.streaming_secant_unitPrior_top1_preserved`, `Chord.streaming_ballSecant_unitPrior_top1_preserved` | Exact streaming page partitioning, lazy secant `Top-1` preservation, box-free ball-only symmetric secant retrieval (`640` vs `768` MACs/page), and self-contained unit-prior reopening `Top-1` preservation. |
| `Chord.chordBackbone_beats_denseKV_crossover`, `Chord.chordSummaryOnlyCache_beats_denseKV_crossover`, `Chord.chordCertifiedResidentCache_beats_denseKV_crossover`, `Chord.refChordSummaryOnly_beats_denseKV_crossover`, `Chord.refChordCertifiedResident_beats_denseKV_crossover`, `Chord.chordDecodeHBM_beats_dense_crossover`, `Chord.chordDecodeMacs_beats_dense_crossover`, `Chord.certified_unitPrior_decode_step_cost_bridge`, `Chord.inference_crossover_all_L_ge_256`, `Chord.inference_ref_impl_crossover_theorem`, `Chord.inference_exact_pointer_short_context_inversion_witness` | Exact `O(1)` backbone, summary-only, and certified-resident cache crossovers vs Dense KV (both analytical and reference-implementation `inference_chord_v67.py` `bounded_o1` models), HBM bandwidth & decode MAC crossovers, formal execution-to-cost bridge, universal `L ≥ 256` crossover theorems, and honest short-context exact-pointer inversion witness. |

## [Chord/ATGWeightTransportV70.lean](https://github.com/Llaminar/chord/blob/main/Chord/ATGWeightTransportV70.lean) (57 theorems — `Chord v7.0`, Waves 1–2, 5,871 lines)

Formalizes exact-real direct Arithmetic Tensor Geometry (ATG) weight and operator transport `T_ATG(W_teacher, Σ_sketch) → W_Chord` (`Qwen3.5` `→` `Chord v7.0`), Clos-3 & SwiGLU neuron merging, DeltaNet/SiLU/RoPE transplants, information-theoretic obstructions, and end-to-end spectral/logit certificates (`264` verified kernel declarations):

| Lean theorem | Statement and scope |
|---|---|
| `Chord.V70.rmsNorm_orthogonal_equivariant`, `Chord.V70.rmsNorm_retained_width_transport`, `Chord.V70.rmsNorm_retained_branch_transport`, `Chord.V70.swiglu_monomial_gauge_exact` | **§1 Residual & SwiGLU gauges:** Orthogonal equivariance of `RMSNorm`, exact retained-width and residual-branch `RMSNorm` intertwining transport laws, and exact SwiGLU monomial `(Π, D_±)` gauge invariance. |
| `Chord.V70.closDense_eq_clos3Slice`, `Chord.V70.clos3_nonsingular_crossRatio_iff`, `Chord.V70.clos3_unbounded_nonclosed_jordan`, `Chord.V70.clos3_cross_block_separation_sharp` | **§2 Clos-3 geometry & sharp gauge separation:** Exact full-matrix `closDense` representation, nonsingular cross-ratio simultaneous diagonalizability test, non-closedness of unconstrained `C_(2,2)` via a defective Jordan limit, and the sharp `4× 4` gauge separation proving every ordered PCA eigenbasis has Clos-3 squared spectral error `1 - 1/√(2)` while an explicit orthogonal gauge `Q^* ∈ O(4)` attains `0`. |
| `Chord.V70.delta_postRead_from_preRead`, `Chord.V70.deltaDecodeStep_postRead_eq`, `Chord.V70.delta_state_projection_defect`, `Chord.V70.siluAct_eq_conj3_exact`, `Chord.V70.segConjConv4_silu_exact` | **§3 Exact DeltaNet & SiLU transplants:** Zero-extra-state pre-read to post-read DeltaNet equivalence, segmented incremental decode wrapper, exact state-compression spectral/Frobenius/readout defect, and exact realization of SiLU depthwise convolution inside Chord's `segConjConv4`. |
| `Chord.V70.ordinarySoftmax_anchor_and_cov_invariant`, `Chord.V70.rope_page_phase_radius`, `Chord.V70.rope_dirichlet_centroid_and_rms`, `Chord.V70.paged_mixed_secant_remote_cert`, `Chord.V70.mixed_secant_remote_pulledBack_logit_cert` | **§4 Softmax anchor, RoPE dispersion & mixed secant-omission cert:** Zero-bias ordinary-softmax anchor embedding with anchor-shift-invariant page covariance, M-RoPE phase+content centroid radius & Dirichlet RMS dispersion, and mixed low-rank secant + remote-tail omission retrieval composed into pulled-back output-logit certificates. |
| `Chord.V70.weightOnly_twoSupports_minimax`, `Chord.V70.delta_noncommuting_singleStep_lower`, `Chord.V70.delta_commuting_rank2_obstruction`, `Chord.V70.swiglu_depth_even_part_obstruction`, `Chord.V70.swiglu_anticorrelated_gate_obstruction`, `Chord.V70.axial_scan_relay_transport_cert`, `Chord.V70.logit_rank_lower_bound` | **§5 Information-theoretic obstructions:** Weight-only two-support minimax risk `≥ r/2` vs `0` with `Σ`-aware transport, non-commuting & commuting rank-2 DeltaNet obstructions, SwiGLU 1-vs-2-layer depth obstruction (`> 19/1000`) and sharp `tanh(1/2)` anti-correlated gate-merge obstruction, axial `BiExpScan2D` relay Eckart–Young floor, and arbitrary-depth logit-rank lower bound. |
| `Chord.V70.weightedErr_empirical_transfer`, `Chord.V70.cov_sandwich_weightedFrob_transfer`, `Chord.V70.clos3_weighted_leastSquares_optimal`, `Chord.V70.downstream_doublyWeighted_opt_cert`, `Chord.V70.siluAct_lipschitz_eleven_tenths`, `Chord.V70.swiglu_cluster_merge_error`, `Chord.V70.oscillatory_rope_scan_bibo`, `Chord.V70.o6_primal_dual_healing_lower_cert` | **§6 Constructive optimality & healing lower cert:** Multiplicative empirical `Σ`-sketch transfer `(1+ξ)(1+ε)/(1-ε)`, weighted least-squares & Clos-3 middle-factor global optimality, global `11/10`-Lipschitz SiLU bound & gauge-invariant SwiGLU cluster-merge error/centroid optimality, oscillatory RoPE BIBO stability, and O6 primal-dual local healing lower certificate. |
| `Chord.V70.transportBudget_unroll_and_ATG_drift`, `Chord.V70.logit_oscillation_ce_tv_kl_cert`, `Chord.V70.pulledBack_fusion_full_logit_cert`, `Chord.V70.atg_master_transport_logit_certificate` | **§7 Master compositional certificate:** Unrolled layerwise transport + O6 three-leg drift, shift-invariant logit oscillation CE (`≤ D`), softmax `ℓ_1` (`≤ 2tanh(D/4)`), and exact Hoeffding KL (`≤ D^2/8`), composed end-to-end with mixed secant/omission retrieval, Part V.4 FP16/Q30 SwiGLU safety, and exact integer rail arithmetic. |

## [Chord/ZeroBackpropAlignmentV70.lean](https://github.com/Llaminar/chord/blob/main/Chord/ZeroBackpropAlignmentV70.lean) (10 theorems — `Chord v7.0` Tier-1 Zero-Backprop Alignment, 1,032 lines)

Formalizes the exact-real mathematical contracts for Tier-1 zero-backpropagation post-ATG alignment (`48` verified kernel declarations):

| Lean theorem | Statement and scope |
|---|---|
| `Chord.V70.ZeroBackprop.proximal_ridge_gram_posDef_invertible`, `Chord.V70.ZeroBackprop.proximal_ridge_normal_eq` | **§1 Proximal layerwise output ridge:** Symmetry, Mathlib `Matrix.PosDef`, quadratic-form lower bound `μ‖v‖_2^2`, injectivity, `IsUnit M.det`, explicit two-sided inverse `M⁻¹`, unique closed-form normal-equation solution (`∃! W_*`), exact quadratic square-completion identity, global-minimality `↔` normal-equations equivalence, and strict uniqueness for every `μ > 0`. |
| `Chord.V70.ZeroBackprop.proximal_ridge_monotone_cert`, `Chord.V70.ZeroBackprop.proximal_ridge_displacement_sharp_witness` | **§1 Monotonicity & sharp `1/(4μ)` displacement:** Exact proximal drop identity, monotone squared Frobenius residual improvement (strict whenever `W_* ≠ W_atg`), exact reflected-point identity `‖XW_atg^→p - Y‖_F^2 = ‖X(2W_* - W_atg)^→p - Y‖_F^2 + 4μ‖W_* - W_atg‖_F^2`, sharp parameter displacement bound `‖W_* - W_atg‖_F^2 ≤ ‖XW_atg^→p - Y‖_F^2 / (4μ)` (plus `1/(2μ)` and `1/μ` corollaries), and a parametric witness attaining exact equality at `1/(4μ)` for every `μ > 0`. |
| `Chord.V70.ZeroBackprop.lm_head_feature_lift_exact`, `Chord.V70.ZeroBackprop.lm_head_feature_lift_logit_mse_bound` | **§2 Exact `d_S × d_T` LM-head feature-lift ridge:** Exact algebraic collapse `X(W_H^T B^→p)^→p = (XB)(W_H^T)^→p`, one-way forward reduction from `d_S × d_T` feature-lift normal equations to full `V × d_S` vocabulary proximal-ridge normal equations / global minimality for `μ > 0` (noting the converse requires full column rank of `W_H^T`), and squared Frobenius logit-error bound `‖X(W_H^S)^→p - H_T(W_H^T)^→p‖_F^2 ≤ ‖W_H^T‖_op^2 ‖XB - H_T‖_F^2` with monotone improvement over prior lift `B_0`. |
| `Chord.V70.ZeroBackprop.klSoftmax_uniform_eq`, `Chord.V70.ZeroBackprop.forward_kl_temp_convex`, `Chord.V70.ZeroBackprop.forward_kl_temp_beats_baseline_and_prior` | **§3 Convex 1-D forward-KL logit temperature calibration (`0 < V`):** Exact uniform KL identity `log V + ∑ p_T log p_T`, exact first derivative `E_(q_β)[z] - E_(p_T)[z]`, second derivative `Var_(q_β)(z) ≥ 0`, global convexity on `ℝ`, stationarity `↔` global optimality, and finite-batch nonnegative-weight dominance `F(β_*) ≤ min(F(1), F(0))` over both uncalibrated student (`β = 1`) and pure prior (`β = 0`, uniform when `b = 0`). |
| `Chord.V70.ZeroBackprop.balanced_sigma_stage_weight` | **§4 Trace-equalized layer covariance (`0 < M`, positive stage traces, positive scalings `c_m > 0`):** Exact positive-scaling invariance of `balancedSigma`, unit total trace, uniform `1/M` per-stage trace contribution for every stage `m` (including Block 0), and separate preservation of symmetry, nonnegative quadratic forms, and standard Mathlib `Matrix.PosSemidef`. |

## [Chord/DeepSeekAndHealingBoundsV71.lean](https://github.com/Llaminar/chord/blob/main/Chord/DeepSeekAndHealingBoundsV71.lean) (36 theorems — `Chord v7.1`, 1,253 lines)

Formalizes DeepSeek-V4.1 ATG weight transport (`mHC`, hybrid attention / Lightning Indexer, DeepSeekMoE, Engram), consumer-GPU SSD-backed N-grams, and O6 healing pass convergence & displacement bounds (`118` verified kernel declarations):

| Lean theorem | Statement and scope |
|---|---|
| `Chord.V71.birkhoff_op`, `Chord.V71.birkhoff_op_eq_one`, `Chord.V71.birkhoff_tensor`, `Chord.V71.birkhoff_disagreement_contraction`, `Chord.V71.birkhoff_disagreement_op_le_one`, `Chord.V71.rail_majorant`, `Chord.V71.reversible_lift` | **§1 mHC Birkhoff contraction & reversible lifts:** Exact unit operator norm and Frobenius tensor contraction for doubly stochastic multi-rail mixers, multi-step consensus disagreement contraction, multi-rail linear error majorant across depth, and constructive bijective reversible lattice lift. |
| `Chord.V71.index_mass_bound`, `Chord.V71.mqa_shared_store`, `Chord.V71.topk_margin`, `Chord.V71.topk_bias_recalibration_margin`, `Chord.V71.router_merge`, `Chord.V71.engram_gauge`, `Chord.V71.expert_pruning_upper`, `Chord.V71.expert_energy_tail` | **§2–§3 Hybrid attention, MoE & Engram:** Lightning Indexer omission mass upper bound, shared single-KV-store MQA secant retrieval, exact top-`k` expert routing & load-balancing bias margins, router-weighted SwiGLU cluster merging, retained-width Engram gauge transport, and expert pruning upper / fractional energy-tail lower bounds. |
| `Chord.V71.ssd_prefetch_iff`, `Chord.V71.ssd_static_topC`, `Chord.V71.ssd_page_reads`, `Chord.V71.ssd_head_error`, `Chord.V71.ssd_head_centered_variance_suppression`, `Chord.V71.ssd_fiber_projection`, `Chord.V71.ssd_transport_logits` | **§4 SSD-backed N-grams:** Exact Layer-0 asynchronous prefetch zero-stall iff, global optimality of static top-`C` host-RAM pinning with Zipf integral bounds, page-packing read & lossless passthrough bounds, multi-head quantization/collision & `1/H` centered variance suppression, FFN-to-N-gram Pythagorean MSE reduction, and end-to-end logit composition. |
| `Chord.V71.product_polar`, `Chord.V71.noisy_descent`, `Chord.V71.pl_noise_envelope`, `Chord.V71.pl_strict_contraction_steady_state`, `Chord.V71.pl_deterministic_warmstart_rate`, `Chord.V71.nonconvex_telescoping_average`, `Chord.V71.path_op`, `Chord.V71.o6_min_steps_from_displacement`, `Chord.V71.trajectory_dual`, `Chord.V71.rank_floor_sq` | **§5 O6 healing convergence & lower bounds:** Multi-group block-polar steepest descent, noisy one-step descent, finite-horizon and steady-state PL noise envelopes, deterministic PL warm-start contraction rates, non-convex telescoping average bounds, multi-step O6 operator-norm path & minimum step-count lower bound (`T_min`), primal-dual trajectory lower bound, and projected rank-capacity floor. |
| `Chord.V71.healed_paged_logits`, `Chord.V71.healed_ssd_paged_master_logits` | **§6 Master healing + SSD + paged certificates:** Unified `T`-step O6 weight drift, SSD N-gram residual budget, and secant-paged retrieval composition yielding full pairwise logit, conditional Top-1, oscillation, CE, softmax `ℓ_1`/TV, and bidirectional Hoeffding KL bounds. |

## [Chord/NGramTrainingBoundsV72.lean](https://github.com/Llaminar/chord/blob/main/Chord/NGramTrainingBoundsV72.lean) (31 theorems — `Chord v7.2`, 893 lines)

Formalizes training-time external / low-rank hashed N-gram tables: VRAM/optimizer-state splits, two-way async overlap, empirical-Bayes shrinkage & dropout generalization, backbone-protected optimization, and stale-async O6 master bounds (`163` verified kernel declarations):

| Lean theorem | Statement and scope |
|---|---|
| `Chord.V72.state_split`, `Chord.V72.row_bound`, `Chord.V72.two_way`, `Chord.V72.queue_safe`, `Chord.V72.iso_sandwich` | **§1 Training VRAM & async I/O:** Exact optimizer-state byte comparison (AdamW `8N` vs O6 `4N` vs zero-moment external tier), unique touched rows per microbatch (`≤ BL`), two-way forward/backward zero-stall overlap iff, dirty write-back queue safety, and sharp iso-loss gain-interval tests. |
| `Chord.V72.fiber_ridge`, `Chord.V72.held_out`, `Chord.V72.risk_square`, `Chord.V72.risk_strict`, `Chord.V72.dropout`, `Chord.V72.profile`, `Chord.V72.backbone`, `Chord.V72.loo` | **§2 Shrinkage, dropout & starvation:** Exact weighted vector ridge, finite weighted zero-mean estimation risk, oracle linear shrinkage strict dominance & break-even count, unscaled/inverted n-gram dropout & joint profiled square completion, sharp backbone-protection bounds vs zero-protection starvation obstruction, and leave-one-out self-inclusion scaling. |
| `Chord.V72.anova_step`, `Chord.V72.anova_chain`, `Chord.V72.lowrank_variance_projection`, `Chord.V72.pca_cut`, `Chord.V72.risk_aware_basis_selection`, `Chord.V72.protected_shrinkage_opt`, `Chord.V72.refresh`, `Chord.V72.deploy_le`, `Chord.V72.selective_refresh_bounds`, `Chord.V72.control` | **§3 ATG training-time N-gram optimizations:** Hierarchical ANOVA shrinkage, exact `r/d` isotropic low-rank second-moment projection, PCA cut & variance-priced basis selection, curvature-constrained optimal protected shrinkage `min(S/(S+V), 1-γ)`, zero-optimizer-state Gauss-Seidel refresh non-increase & deployment energy bound, selective gain-vs-cost refresh interval, and optimal quadratic control variates. |
| `Chord.V72.stale_window`, `Chord.V72.lag_absorb`, `Chord.V72.mass_bound`, `Chord.V72.polar_step`, `Chord.V72.drift_correction`, `Chord.V72.average`, `Chord.V72.trained`, `Chord.V72.master` | **§4 Stale-async O6 descent & master composition:** Bounded-lag staleness drift, delayed-descent absorption, noisy O6 polar step, first-order stale residual drift correction (`a(H/2)D^2` upper bound), profiled non-convex/PL run envelopes, and end-to-end master composition into `Chord.V71.healed_ssd_paged_master_logits`. |

## [Chord/CompileTimeSwiGLUOptimalityV73.lean](https://github.com/Llaminar/chord/blob/main/Chord/CompileTimeSwiGLUOptimalityV73.lean) (17 theorems — `Chord v7.3`, 1,148 lines)

Formalizes the exact-real mathematical contracts underlying Chord v7.3's zero-backpropagation compile-time SwiGLU optimality upgrades: group OBS optimality, hybrid merge/delete/retain certificates, nonuniform Bellman DP width allocation, adaptive drift feedback, Fisher-weighted proximal ridge geometry, global `SiLU` second-derivative Taylor remainders, and damped Levenberg–Marquardt nonlinear descent (`28` verified kernel declarations at `trustLevel = 0`, standard Lean axioms only):

| Lean theorem | Statement and scope |
|---|---|
| [`Chord.V73.obs_group_gap`](https://github.com/Llaminar/chord/blob/main/Chord/CompileTimeSwiGLUOptimalityV73.lean#L263), [`Chord.V73.hybrid_cert`](https://github.com/Llaminar/chord/blob/main/Chord/CompileTimeSwiGLUOptimalityV73.lean#L344), [`Chord.V73.width_price`](https://github.com/Llaminar/chord/blob/main/Chord/CompileTimeSwiGLUOptimalityV73.lean#L430), [`Chord.V73.width_bellman`](https://github.com/Llaminar/chord/blob/main/Chord/CompileTimeSwiGLUOptimalityV73.lean#L454) | **§1 Group OBS, hybrid SwiGLU cert & nonuniform DP:** Exact group OBS feasibility `C u = b`, quadratic gap `vᵀ H v = bᵀ B b + (v - u)ᵀ H (v - u)`, global optimality & uniqueness (noting invertible symmetric `H` with nonnegative quadratic form already forces `H.PosDef`); unified hybrid neuron-partition error bound across merges, deletions, and retained singletons; Lagrangian equal-budget width optimality; and exact finite-stage discrete Bellman DP `IsLeast` global optimality for arbitrary (including nonconvex) discrete width-distortion tables. |
| [`Chord.V73.feedback_drop`](https://github.com/Llaminar/chord/blob/main/Chord/CompileTimeSwiGLUOptimalityV73.lean#L553), [`Chord.V73.drift_decomp`](https://github.com/Llaminar/chord/blob/main/Chord/CompileTimeSwiGLUOptimalityV73.lean#L592) | **§2 Adaptive drift feedback:** Exact proximal ridge residual-energy drop `‖R‖_F² - ‖R - X Dᵀ‖_F² = ‖X Dᵀ‖_F² + 2 μ ‖D‖_F²` with sharp `1 / (4 μ)` displacement bound, adaptive drift splitting `E + R - X Dᵀ = (1 - η) E + (R + η E - X Dᵀ)`, and multi-layer composition into `Chord.V70.transportBudget_unroll_and_ATG_drift` across nonuniform per-layer widths `dIn : ℕ → ℕ`. |
| [`Chord.V73.fisher_matched`](https://github.com/Llaminar/chord/blob/main/Chord/CompileTimeSwiGLUOptimalityV73.lean#L689), [`Chord.V73.fisher_argmin_iff`](https://github.com/Llaminar/chord/blob/main/Chord/CompileTimeSwiGLUOptimalityV73.lean#L737), [`Chord.V73.fisher_mismatch`](https://github.com/Llaminar/chord/blob/main/Chord/CompileTimeSwiGLUOptimalityV73.lean#L786), [`Chord.V73.fisher_token_witness`](https://github.com/Llaminar/chord/blob/main/Chord/CompileTimeSwiGLUOptimalityV73.lean#L820), [`Chord.V73.fisher_path`](https://github.com/Llaminar/chord/blob/main/Chord/CompileTimeSwiGLUOptimalityV73.lean#L859) | **§2 Fisher geometry:** Exact invariance & global optimality of unweighted proximal ridge when output and proximal metrics match (`fisher_matched`, exact `B W = B W_star` characterization in `fisher_argmin_iff`), contrasted with concrete separation witnesses under mismatched Euclidean regularization (`2/3` vs `1/2`, `fisher_mismatch`) and nonuniform token weights (`3/4` vs `1/2`, `fisher_token_witness`), plus exact Fisher path second derivative `Var_(p(zT + t δ))(δ) ≥ 0` and global convexity (`fisher_path`). |
| [`Chord.V73.gate_remainder`](https://github.com/Llaminar/chord/blob/main/Chord/CompileTimeSwiGLUOptimalityV73.lean#L923), [`Chord.V73.siluSecondDeriv_abs_le_half`](https://github.com/Llaminar/chord/blob/main/Chord/CompileTimeSwiGLUOptimalityV73.lean#L950), [`Chord.V73.silu_taylor_quad_bound`](https://github.com/Llaminar/chord/blob/main/Chord/CompileTimeSwiGLUOptimalityV73.lean#L1048), [`Chord.V73.silu_gate_remainder`](https://github.com/Llaminar/chord/blob/main/Chord/CompileTimeSwiGLUOptimalityV73.lean#L1073), [`Chord.V73.silu_gate_remainder_sum`](https://github.com/Llaminar/chord/blob/main/Chord/CompileTimeSwiGLUOptimalityV73.lean#L1086), [`Chord.V73.damped_step`](https://github.com/Llaminar/chord/blob/main/Chord/CompileTimeSwiGLUOptimalityV73.lean#L1111) | **§3 Global `SiLU` Taylor remainder & damped LM step:** Abstract bilinear gate-up linearization remainder, sharp global bound `\|siluSecondDeriv x\| ≤ 1/2` attained at `x = 0`, quadratic Taylor bound `≤ (1/4) δg²`, per-neuron and summed SwiGLU gate-up remainders (`(1/4) \|u\| δg² + (11/10) \|δg\| \|δu\|`), and strict actual nonlinear descent `L_actual ≤ L_old - (1 - ρ) δ < L_old` under damped Levenberg–Marquardt acceptance (`ρ < 1`). |

*Scope note:* All bounds hold in exact real arithmetic (`ℝ`); finite-precision floating-point solve tolerances, empirical `Σ`-sketch sampling error, and live L4 compile/eval parity are verified separately in `benchmarks/v7_0_transport/`.

## [Chord/GroupedPagedOptimalityV73.lean](https://github.com/Llaminar/chord/blob/main/Chord/GroupedPagedOptimalityV73.lean) (15 theorems — `Chord v7.3`, 952 lines)

Formalizes the exact-real and computable-rational theorems underlying Chord v7.3's unified `grouped_paged` attention estimator (explicitly separating the multiplicity-preserving deployed estimator from sound certification envelopes), outlier dispersion reduction, RoPE derotation invariance, and structural failure theorems of isotropic `paged_secant` (`51` verified kernel declarations at `trustLevel = 0`, standard Lean axioms only):

| Lean theorem | Statement and scope |
|---|---|
| [`Chord.V73.GroupedPaged.atomCert`](https://github.com/Llaminar/chord/blob/main/Chord/GroupedPagedOptimalityV73.lean#L134), [`Chord.V73.GroupedPaged.budget_witness_and_nonneg`](https://github.com/Llaminar/chord/blob/main/Chord/GroupedPagedOptimalityV73.lean#L163), [`Chord.V73.GroupedPaged.budgetCert`](https://github.com/Llaminar/chord/blob/main/Chord/GroupedPagedOptimalityV73.lean#L186), [`Chord.V73.GroupedPaged.grouped_eq`](https://github.com/Llaminar/chord/blob/main/Chord/GroupedPagedOptimalityV73.lean#L232), [`Chord.V73.GroupedPaged.closedPages`](https://github.com/Llaminar/chord/blob/main/Chord/GroupedPagedOptimalityV73.lean#L257), [`Chord.V73.GroupedPaged.closedPages_singleton_and_calibrated`](https://github.com/Llaminar/chord/blob/main/Chord/GroupedPagedOptimalityV73.lean#L284) | **§1 Sound unified `grouped_paged` cert & computable rational budget:** Sharp softmax `ℓ₁`/TV bound `‖y - mix s v‖ ≤ f + 2 tanh(δ/2) M`, computable rational `budget` with kernel-evaluated witness `budget 1 (1/4) 0 3 = 29822 / 116161` and sound real lift (`budgetCert`), exact identity between multiplicity-preserving grouped softmax and repeated-logit token softmax (`grouped_eq`), and general disjoint-partition error certificates (`closedPages`) proving `0` score error on singletons and exact `\|(β - 1) ⟨q, c_g⟩ + b\| + ‖q‖ r_g` discrepancy on calibrated centroids. |
| [`Chord.V73.GroupedPaged.ratioCert`](https://github.com/Llaminar/chord/blob/main/Chord/GroupedPagedOptimalityV73.lean#L301), [`Chord.V73.GroupedPaged.page_centroid_envelopes`](https://github.com/Llaminar/chord/blob/main/Chord/GroupedPagedOptimalityV73.lean#L335), [`Chord.V73.GroupedPaged.ratioCert_grouped_page`](https://github.com/Llaminar/chord/blob/main/Chord/GroupedPagedOptimalityV73.lean#L429) | **§2 Per-page ratio certificate:** Abstract residual ratio bound, concrete per-page Jensen lower bound `n e^m ≤ Z`, secant upper bound `Z ≤ n e^m cosh D`, sharp centered numerator envelope `‖N - Z • vbar‖ ≤ n e^m sinh D · R_v`, and concrete multi-page instantiation (`ratioCert_grouped_page`) vanishing identically on exact singletons. |
| [`Chord.V73.GroupedPaged.outlier_dispersion_reduction`](https://github.com/Llaminar/chord/blob/main/Chord/GroupedPagedOptimalityV73.lean#L502), [`Chord.V73.GroupedPaged.centered_score_linf_le_sqrt_sub_one_sigma`](https://github.com/Llaminar/chord/blob/main/Chord/GroupedPagedOptimalityV73.lean#L614), [`Chord.V73.GroupedPaged.rope_common_derotation_invariance`](https://github.com/Llaminar/chord/blob/main/Chord/GroupedPagedOptimalityV73.lean#L648) | **§3 Outlier dispersion & RoPE geometry:** Exact residual centroid shift and dispersion drop `J_(-i) = J - (n/(n-1)) ‖k_i - kbar‖²` proving farthest-key extraction attains the `IsLeast` minimum residual dispersion, directional radius bound `P x_i² ≤ (P - 1) ∑ x_j²`, and invariance of centered key radii under any linear isometry (including common page-center RoPE derotation). |
| [`Chord.V73.GroupedPaged.secant_selectivity_ceiling`](https://github.com/Llaminar/chord/blob/main/Chord/GroupedPagedOptimalityV73.lean#L679), [`Chord.V73.GroupedPaged.secant_sink_separation_p4`](https://github.com/Llaminar/chord/blob/main/Chord/GroupedPagedOptimalityV73.lean#L772), [`Chord.V73.GroupedPaged.isotropic_cosh_mass_inflation`](https://github.com/Llaminar/chord/blob/main/Chord/GroupedPagedOptimalityV73.lean#L835) | **§4 Structural failures of isotropic `paged_secant`:** Strict selectivity ceiling `< 2/P` on exact-covariance secant conditional weights, concrete `P = 4` sink witness `s = ![6, 0, 0, 0]` proving softmax weight `> 99/100` vs secant `< 1/2` for `D ≥ 9/2` (error `> 49/100` vs `0` for singleton extraction), and isotropic `cosh D` mass inflation (`cosh D > 600,000` for `D ≥ 14`) vs exact mass/value recovery by multiplicity-preserving grouped centroids. |

*Scope note:* Exact-real certificates (`closedPages`, `ratioCert_grouped_page`) bound exact softmax discrepancy; deployed BF16/FP32 runtime rounding and dual-path `certified_fp64_trace` enclosure are verified in `chord_v70_macroblock.py` and `l4_v73_p4_grouped_paged_end2end_pilot.json`.

## [Chord/SubquadraticGroupedPagedV73.lean](https://github.com/Llaminar/chord/blob/main/Chord/SubquadraticGroupedPagedV73.lean) (78 theorems — `Chord v7.3`, 1,278 lines)

Formalizes the combinatorial, asymptotic, hierarchical-promotion, and exact-real certification guarantees of Chord v7.3's subquadratic static dyadic attention pyramid (`S = 4` direct per-document sinks, `W = 256` exact local window, `P = 16` base page width, binary dyadic octave cut retaining `2–3` nodes per level, `K = 9` promoted exact tokens + `1` calibrated residual centroid per remote node = `10` groups/node; `314` verified kernel declarations at `trustLevel = 0`, standard Lean axioms only):

| Lean theorem | Statement and scope |
|---|---|
| [`Cover`](https://github.com/Llaminar/chord/blob/main/Chord/SubquadraticGroupedPagedV73.lean#L64), [`partition`](https://github.com/Llaminar/chord/blob/main/Chord/SubquadraticGroupedPagedV73.lean#L229), [`at_query`](https://github.com/Llaminar/chord/blob/main/Chord/SubquadraticGroupedPagedV73.lean#L1239), [`sink_address`](https://github.com/Llaminar/chord/blob/main/Chord/SubquadraticGroupedPagedV73.lean#L1249) | **Exact disjoint causal same-document partition:** Every query `t ∈ [s, T)` partitions `Icc s t` disjointly with zero dropped or duplicated tokens into direct `O(1)`-indexed sinks (`seg_start + i`), dyadic remote nodes, and exact local suffix (`256..271` tokens for `m ≥ 256`), using at most `G T = 275 + 30 (Nat.log 2 (T/16) + 1)` groups. |
| [`work_bound`](https://github.com/Llaminar/chord/blob/main/Chord/SubquadraticGroupedPagedV73.lean#L282), [`flat_lt_dense`](https://github.com/Llaminar/chord/blob/main/Chord/SubquadraticGroupedPagedV73.lean#L321), [`crossover`](https://github.com/Llaminar/chord/blob/main/Chord/SubquadraticGroupedPagedV73.lean#L327), [`nlogn`](https://github.com/Llaminar/chord/blob/main/Chord/SubquadraticGroupedPagedV73.lean#L432), [`subquadratic`](https://github.com/Llaminar/chord/blob/main/Chord/SubquadraticGroupedPagedV73.lean#L439), [`work_ratios`](https://github.com/Llaminar/chord/blob/main/Chord/SubquadraticGroupedPagedV73.lean#L455), [`memory_ratios`](https://github.com/Llaminar/chord/blob/main/Chord/SubquadraticGroupedPagedV73.lean#L464), [`decodeWith_bound`](https://github.com/Llaminar/chord/blob/main/Chord/SubquadraticGroupedPagedV73.lean#L1256), [`decode_bound`](https://github.com/Llaminar/chord/blob/main/Chord/SubquadraticGroupedPagedV73.lean#L1264), [`packed_maintenance`](https://github.com/Llaminar/chord/blob/main/Chord/SubquadraticGroupedPagedV73.lean#L1268) | **Subquadratic complexity & asymptotic separation:** Proves `work T = O(T log T) = o(T²)`, `O(T)` linear tree memory, `O(log T)` decode work, `O(1)` amortized packed maintenance, `flat T < dense T` for all `T ≥ 24`, explicit `work T < flat T < dense T` crossover, and vanishing asymptotic work/memory ratios against both dense `O(T²)` and flat fixed-`P = 4` `grouped_paged`. |
| [`chargedWith`](https://github.com/Llaminar/chord/blob/main/Chord/SubquadraticGroupedPagedV73.lean#L849), [`qwen35LeafFlops`](https://github.com/Llaminar/chord/blob/main/Chord/SubquadraticGroupedPagedV73.lean#L864), [`qwen35ParentFlops`](https://github.com/Llaminar/chord/blob/main/Chord/SubquadraticGroupedPagedV73.lean#L870), [`qwen35_build_charge_le`](https://github.com/Llaminar/chord/blob/main/Chord/SubquadraticGroupedPagedV73.lean#L879), [`chargedWith_crossover`](https://github.com/Llaminar/chord/blob/main/Chord/SubquadraticGroupedPagedV73.lean#L950), [`charged_crossover`](https://github.com/Llaminar/chord/blob/main/Chord/SubquadraticGroupedPagedV73.lean#L972), [`chargedWith_ratios`](https://github.com/Llaminar/chord/blob/main/Chord/SubquadraticGroupedPagedV73.lean#L979), [`charged_ratios`](https://github.com/Llaminar/chord/blob/main/Chord/SubquadraticGroupedPagedV73.lean#L1002) | **Parameterized tree-build charging & Qwen3.5 arithmetic witness:** Parameterizes tree build cost via `chargedWith k T`, proving `chargedWith k T < flat T < dense T` for all `T ≥ 4096, k ≤ 2048` and vanishing asymptotic ratios for arbitrary `k`; `qwen35_build_charge_le` bounds source-level masked vector arithmetic (`qwen35LeafFlops`, `qwen35ParentFlops`) for Qwen3.5-0.8B (`H_q = 8, H_kv = 2, d_h = 256`) at `≤ 25` group-units per leaf and aggregate `≤ 24 · slots` for all `n ≥ 2` leaves. |
| [`closed_bridge`](https://github.com/Llaminar/chord/blob/main/Chord/SubquadraticGroupedPagedV73.lean#L546), [`ratio_bridge`](https://github.com/Llaminar/chord/blob/main/Chord/SubquadraticGroupedPagedV73.lean#L592), [`policy_exists`](https://github.com/Llaminar/chord/blob/main/Chord/SubquadraticGroupedPagedV73.lean#L689), [`needle_margin`](https://github.com/Llaminar/chord/blob/main/Chord/SubquadraticGroupedPagedV73.lean#L699), [`V_linear`](https://github.com/Llaminar/chord/blob/main/Chord/SubquadraticGroupedPagedV73.lean#L737), [`strict_needle`](https://github.com/Llaminar/chord/blob/main/Chord/SubquadraticGroupedPagedV73.lean#L745), [`level_optimum`](https://github.com/Llaminar/chord/blob/main/Chord/SubquadraticGroupedPagedV73.lean#L804), [`level_optimum_wellformed`](https://github.com/Llaminar/chord/blob/main/Chord/SubquadraticGroupedPagedV73.lean#L817), [`levels_dominate`](https://github.com/Llaminar/chord/blob/main/Chord/SubquadraticGroupedPagedV73.lean#L828) | **Certification bridge, directional needle promotion & level calibration:** Composes dyadic covers directly into `GroupedPaged.closedPages` and `GroupedPaged.ratioCert_grouped_page`, proves directional promotion margin (`needle_margin`), exact `V`-linearity (`V_linear`), strict needle separation (`strict_needle`), and finite-grid level calibration optimality (`level_optimum`, `level_optimum_wellformed`, `levels_dominate`). |
| [`residual_merge`](https://github.com/Llaminar/chord/blob/main/Chord/SubquadraticGroupedPagedV73.lean#L1010), [`hierPolicy`](https://github.com/Llaminar/chord/blob/main/Chord/SubquadraticGroupedPagedV73.lean#L1132), [`hierPolicy_spec`](https://github.com/Llaminar/chord/blob/main/Chord/SubquadraticGroupedPagedV73.lean#L1153), [`hierPolicy_residual_merge`](https://github.com/Llaminar/chord/blob/main/Chord/SubquadraticGroupedPagedV73.lean#L1179), [`cut_hierPolicy_uses_treePick`](https://github.com/Llaminar/chord/blob/main/Chord/SubquadraticGroupedPagedV73.lean#L1221) | **Hierarchical recursive residual-merge invariance:** Explicitly constructs `hierPolicy` (selecting parent promotions from children's promoted sets via `treePick`) and proves `Nine (hierPolicy F base)`, recursive residual-merge exactness across every dyadic merge (`hierPolicy_residual_merge`), and that every node emitted by `cut` uses `treePick`. |

*Scope note:* All theorems live in namespace `Chord.V73.GroupedPaged.Subquadratic`. `qwen35LeafFlops` and `qwen35ParentFlops` are source-level masked vector arithmetic bounds (excluding kernel launch overhead, memory bandwidth, and hardware-specific fusion); `hierPolicy` is required for recursive `residual_merge` invariance (an arbitrary `Nine` policy need not preserve child-subset promotion).

## [Chord/VocabCompressionOptimalityV73.lean](https://github.com/Llaminar/chord/blob/main/Chord/VocabCompressionOptimalityV73.lean) (19 theorems — `Chord v7.3`, 580 lines)

Formalizes the exact-real, spectral, and discrete-DP foundations for Chord v7.3's tied head+tail compressed vocabulary (`V_head` exact rows + low-rank tail `U_tail Bᵀ`) and joint core+vocab budget allocation (`37` verified kernel declarations at `trustLevel = 0`, standard Lean axioms only; `storage` and `flagship` are axiom-free):

| Lean theorem | Statement and scope |
|---|---|
| [`Chord.V73.Vocab.pathIntegral`](https://github.com/Llaminar/chord/blob/main/Chord/VocabCompressionOptimalityV73.lean#L49), [`Chord.V73.Vocab.tiedPath`](https://github.com/Llaminar/chord/blob/main/Chord/VocabCompressionOptimalityV73.lean#L84), [`Chord.V73.Vocab.gainFold`](https://github.com/Llaminar/chord/blob/main/Chord/VocabCompressionOptimalityV73.lean#L100), [`Chord.V73.Vocab.gainOptimalAffineRidge`](https://github.com/Llaminar/chord/blob/main/Chord/VocabCompressionOptimalityV73.lean#L112), [`Chord.V73.Vocab.gainOptimal`](https://github.com/Llaminar/chord/blob/main/Chord/VocabCompressionOptimalityV73.lean#L167), [`Chord.V73.Vocab.driftKL`](https://github.com/Llaminar/chord/blob/main/Chord/VocabCompressionOptimalityV73.lean#L181) | **§1 Fisher path integral, tied norm-folding & convex gain fitting:** Exact KL path integral `klSoftmax z (z + u) = ∫_0^1 (1 - t) Var_(z + t u)(u) dt`, tied-vocabulary forward-KL expansion (`tiedPath`), exact diagonal gain-folding identity (`gainFold`), global optimality with strong-convexity quadratic gap `(ρ/2) ‖x - g‖²` for affine-bias + quadratic-ridge gain calibration (`gainOptimalAffineRidge`, specializing to `gainOptimal`), and Hoeffding logit-drift KL bound (`driftKL`). |
| [`Chord.V73.Vocab.cutoff`](https://github.com/Llaminar/chord/blob/main/Chord/VocabCompressionOptimalityV73.lean#L211), [`Chord.V73.Vocab.fixedHead`](https://github.com/Llaminar/chord/blob/main/Chord/VocabCompressionOptimalityV73.lean#L226), [`Chord.V73.Vocab.frobLower`](https://github.com/Llaminar/chord/blob/main/Chord/VocabCompressionOptimalityV73.lean#L269), [`Chord.V73.Vocab.truncEnergy`](https://github.com/Llaminar/chord/blob/main/Chord/VocabCompressionOptimalityV73.lean#L316), [`Chord.V73.Vocab.weightedEY`](https://github.com/Llaminar/chord/blob/main/Chord/VocabCompressionOptimalityV73.lean#L338), [`Chord.V73.Vocab.separation`](https://github.com/Llaminar/chord/blob/main/Chord/VocabCompressionOptimalityV73.lean#L365) | **§2 Spectral weighted Eckart–Young, fixed-head optimality & rank-1 metric separation:** Exact head-cutoff optimality (`cutoff`) and global residual-sorting optimality conditional on a fixed tail basis `U` (`fixedHead`); Frobenius rank-`r` lower bound (`frobLower`), truncated singular-energy identity (`truncEnergy`), exact weighted Eckart–Young global optimality (`weightedEY`); and explicit `2×2` separation witness (`separation`) with `X.rank = 1 ∧ Y.rank = 1` proving Euclidean SVD incurs strictly higher weighted risk than metric-weighted SVD. |
| [`Chord.V73.Vocab.jointBellman`](https://github.com/Llaminar/chord/blob/main/Chord/VocabCompressionOptimalityV73.lean#L425), [`Chord.V73.Vocab.jointBellmanApprox`](https://github.com/Llaminar/chord/blob/main/Chord/VocabCompressionOptimalityV73.lean#L460), [`Chord.V73.Vocab.frontier`](https://github.com/Llaminar/chord/blob/main/Chord/VocabCompressionOptimalityV73.lean#L501), [`Chord.V73.Vocab.price`](https://github.com/Llaminar/chord/blob/main/Chord/VocabCompressionOptimalityV73.lean#L509), [`Chord.V73.Vocab.storage`](https://github.com/Llaminar/chord/blob/main/Chord/VocabCompressionOptimalityV73.lean#L521), [`Chord.V73.Vocab.counts`](https://github.com/Llaminar/chord/blob/main/Chord/VocabCompressionOptimalityV73.lean#L526), [`Chord.V73.Vocab.jointHead`](https://github.com/Llaminar/chord/blob/main/Chord/VocabCompressionOptimalityV73.lean#L552), [`Chord.V73.Vocab.flagship`](https://github.com/Llaminar/chord/blob/main/Chord/VocabCompressionOptimalityV73.lean#L568) | **§3 Joint core+vocab Bellman DP & exact `Qwen/Qwen3.5-0.8B` witness:** Exact (`jointBellman`) and outward-rounded quantitative slack `N (εBell + εTight) + εEnd` (`jointBellmanApprox`) Bellman optimality, monotone Pareto frontier (`frontier`), Lagrangian pricing (`price`), exact tied storage arithmetic (`storage`, `counts`), conditional joint head+basis certificate (`jointHead`), and exact `Qwen/Qwen3.5-0.8B` 20%-budget flagship witness (`flagship`: `752,393,024 → 601,856,832 = 485,137,216 core + 116,719,616 vocab`, `150,536,192` removed, exact `20.008%` cut). |

*Scope note:* `storage` (`#L521`) and `flagship` (`#L568`) are axiom-free (`0` axioms, proved via kernel `decide`). `fixedHead` (`#L226`) proves global optimality conditional on a fixed basis `U`, and `jointHead` (`#L552`) is conditional on an optimal-basis oracle `hbest`; iterative alternating refinement in Python is monotone descent rather than an unconditional global joint optimum.

## [Chord/AttnToDeltaTransportV73.lean](https://github.com/Llaminar/chord/blob/main/Chord/AttnToDeltaTransportV73.lean) (30 theorems — `Chord v7.3`, 1,288 lines)

Formalizes the exact-real mathematical foundations for compiling a pure all-attention Transformer into a Chord v7.3 hybrid (`GatedDeltaNet` + subquadratic dyadic `grouped_paged` attention) at zero gradient steps (`120` verified kernel declarations at `trustLevel = 0`, all `30` public theorems using standard Lean axioms `⊆ {propext, Classical.choice, Quot.sound}`):

| Lean theorem | Statement and scope |
|---|---|
| [`Chord.V73.AttnToDelta.five`](https://github.com/Llaminar/chord/blob/main/Chord/AttnToDeltaTransportV73.lean#L82), [`Chord.V73.AttnToDelta.softDelta`](https://github.com/Llaminar/chord/blob/main/Chord/AttnToDeltaTransportV73.lean#L98), [`Chord.V73.AttnToDelta.recall`](https://github.com/Llaminar/chord/blob/main/Chord/AttnToDeltaTransportV73.lean#L124) | **§1 Five-term decomposition & retrieval floor:** Abstract (`five`) and exact causal softmax (`softDelta`) five-term error decomposition across local window (`win`), protected sinks (`sink \ win`), and remote tail (`¬win ∧ ¬sink`), plus finite-state pigeonhole retrieval cardinality floor `Fintype.card X ≤ Fintype.card S` (`recall`) on `2 ε`-separated target families. |
| [`Chord.V73.AttnToDelta.normalizedKey_normSq_le_one`](https://github.com/Llaminar/chord/blob/main/Chord/AttnToDeltaTransportV73.lean#L143), [`Chord.V73.AttnToDelta.householder_ball_contraction`](https://github.com/Llaminar/chord/blob/main/Chord/AttnToDeltaTransportV73.lean#L165), [`Chord.V73.AttnToDelta.householder_ball_perturb_bound`](https://github.com/Llaminar/chord/blob/main/Chord/AttnToDeltaTransportV73.lean#L192), [`Chord.V73.AttnToDelta.ballStep`](https://github.com/Llaminar/chord/blob/main/Chord/AttnToDeltaTransportV73.lean#L226), [`Chord.V73.AttnToDelta.stable`](https://github.com/Llaminar/chord/blob/main/Chord/AttnToDeltaTransportV73.lean#L260), [`Chord.V73.AttnToDelta.deltaStep_rescaled_key_cancel`](https://github.com/Llaminar/chord/blob/main/Chord/AttnToDeltaTransportV73.lean#L286), [`Chord.V73.AttnToDelta.valueLinear_delta`](https://github.com/Llaminar/chord/blob/main/Chord/AttnToDeltaTransportV73.lean#L307), [`Chord.V73.AttnToDelta.deltaRun_overwrite_decompose`](https://github.com/Llaminar/chord/blob/main/Chord/AttnToDeltaTransportV73.lean#L328), [`Chord.V73.AttnToDelta.deltaRun_noOverwrite_orthogonal`](https://github.com/Llaminar/chord/blob/main/Chord/AttnToDeltaTransportV73.lean#L365), [`Chord.V73.AttnToDelta.deltaMoment_noOverwrite`](https://github.com/Llaminar/chord/blob/main/Chord/AttnToDeltaTransportV73.lean#L384), [`Chord.V73.AttnToDelta.deltaRun_constant_value_factor`](https://github.com/Llaminar/chord/blob/main/Chord/AttnToDeltaTransportV73.lean#L402), [`Chord.V73.AttnToDelta.deltaRun_constant_value_readout`](https://github.com/Llaminar/chord/blob/main/Chord/AttnToDeltaTransportV73.lean#L424) | **§2 Closed-unit-ball Householder Delta & overwrite algebra:** Proves `‖k / √(‖k‖² + ε)‖² ≤ 1` (`< 1` for `ε > 0`), extends `HouseholderDelta` contraction & perturbation (`≤ min 4 ((β ‖u‖²)²) ‖x‖²`) and BIBO stability (`frobSq ≤ 3 V / (1 - r²)`, `resonanceAmp < 3`) to the closed unit ball `‖k‖² ≤ 1`; proves exact key-scale cancellation in rescaled state `B = S / β`, exact `V`-linearity of `deltaRun`, exact algebraic split between linear write moments and discounted Householder overwrites (with exact no-overwrite unnormalized cross-moment recovery), and exact constant-value row proportionality and readout invariance under arbitrary Householder overwrites. |
| [`Chord.V73.AttnToDelta.momentScan_exact`](https://github.com/Llaminar/chord/blob/main/Chord/AttnToDeltaTransportV73.lean#L450), [`Chord.V73.AttnToDelta.ageMomentScan_exact`](https://github.com/Llaminar/chord/blob/main/Chord/AttnToDeltaTransportV73.lean#L471), [`Chord.V73.AttnToDelta.expTilt_factorization`](https://github.com/Llaminar/chord/blob/main/Chord/AttnToDeltaTransportV73.lean#L494), [`Chord.V73.AttnToDelta.expTilt_affine_exact`](https://github.com/Llaminar/chord/blob/main/Chord/AttnToDeltaTransportV73.lean#L543), [`Chord.V73.AttnToDelta.decay_calibration_convex`](https://github.com/Llaminar/chord/blob/main/Chord/AttnToDeltaTransportV73.lean#L578), [`Chord.V73.AttnToDelta.tilt_logmass_bounds`](https://github.com/Llaminar/chord/blob/main/Chord/AttnToDeltaTransportV73.lean#L654), [`Chord.V73.AttnToDelta.tilt_mean_remainder`](https://github.com/Llaminar/chord/blob/main/Chord/AttnToDeltaTransportV73.lean#L729), [`Chord.V73.AttnToDelta.tilt_remote_output_cert`](https://github.com/Llaminar/chord/blob/main/Chord/AttnToDeltaTransportV73.lean#L1009) | **§3 Moment scans & second-order exponential-tilt certificates:** Exact closed-form unrolls of zeroth (`U_n`) and age-weighted first (`J_n`) geometric moment scans; exact exponential-tilt remote softmax factorization and zero-error recovery in the affine-in-age regime (`s_j = c - λ age_j`); global convexity and moment-matching stationarity of lag-decay calibration (`J''(λ) = Var_(p_λ)(age) ≥ 0`); exact log-mass bounds `0 ≤ log Z_R - (log C + μ_x) ≤ ω²/8`; exact normed-space mean remainder `‖r_R - r_lin‖ ≤ M ω²/4`; and full remote fusion certificate `0 ≤ ρ - ρ_lin ≤ ω²/32` and `‖y - y_lin‖ ≤ M ω²/16 + ρ_lin M ω²/4`. |
| [`Chord.V73.AttnToDelta.choose`](https://github.com/Llaminar/chord/blob/main/Chord/AttnToDeltaTransportV73.lean#L1096), [`Chord.V73.AttnToDelta.chooseApprox`](https://github.com/Llaminar/chord/blob/main/Chord/AttnToDeltaTransportV73.lean#L1132), [`Chord.V73.AttnToDelta.frontier`](https://github.com/Llaminar/chord/blob/main/Chord/AttnToDeltaTransportV73.lean#L1173), [`Chord.V73.AttnToDelta.conditional_hybrid_strict`](https://github.com/Llaminar/chord/blob/main/Chord/AttnToDeltaTransportV73.lean#L1185) | **§4 Bellman layer selection, Pareto frontier & conditional hybrid dominance:** Exact `IsLeast` `K`-of-`L` layer-selection optimality (`choose`), quantitative outward-rounded feasibility + `L (εBell + εTight)` slack certificate (`chooseApprox`), monotone resource Pareto frontier (`frontier`), and conditional strict unique optimality of a mixed hybrid over both homogeneous all-Delta and all-paged baselines (`conditional_hybrid_strict`). |
| [`Chord.V73.AttnToDelta.logits`](https://github.com/Llaminar/chord/blob/main/Chord/AttnToDeltaTransportV73.lean#L1237), [`Chord.V73.AttnToDelta.heal`](https://github.com/Llaminar/chord/blob/main/Chord/AttnToDeltaTransportV73.lean#L1262), [`Chord.V73.AttnToDelta.plan`](https://github.com/Llaminar/chord/blob/main/Chord/AttnToDeltaTransportV73.lean#L1280) | **§5 End-to-end logit/KL/top-1, `O6` healing & dyadic bridge:** Unrolled Lipschitz transport drift composed into KL and strict top-1 preservation (`logits`), `O6` displacement step lower bound `D/r ≤ T` paired with noisy PL steady-state contraction (`heal`), and direct bridge into `SubquadraticGroupedPagedV73` (`plan`: disjoint `Cover` of `Icc s t` + `charged T ≤ T (G T + 3)`). |

*Scope note:* All 30 public theorems depend solely on standard Lean axioms `⊆ {propext, Classical.choice, Quot.sound}` (specifically `frontier` `#L1173` uses standard axioms via `Real.instLE` on `ℝ`, while structural definitions `Parts`, `Parts.out`, and `edge` are axiom-free). `plan` (`#L1280`) uses the unit-normalized `buildCost = 24` charge (`charged T = chargedWith 24 T`) from `SubquadraticGroupedPagedV73`. `logits`, `heal`, `choose`, `chooseApprox`, and `conditional_hybrid_strict` are exact-real conditional certificates.

## Verification

From the repository root, with Lean 4.34.1 on the path, run

```bash
lake build --wfail
lake lint
lake test
lake env lean --trust=0 -DwarningAsError=true Chord.lean
lake env leanchecker Chord
python3 -B -Werror scripts/check_readme_markdown.py README.md docs/formal_proofs.md docs/historical_versions.md
python3 -B -Werror scripts/check_license_headers.py
```

The [audit driver](https://github.com/Llaminar/chord/blob/main/scripts/Audit.lean) and `leanchecker` check source hygiene, imports, and transitive dependencies across all 30 modules (`1,357` public named theorems, `6,630` verified declarations) at trust level zero. The allowed foundational dependencies are `propext`, `Classical.choice`, and `Quot.sound`.
