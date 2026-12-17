# Chord formal proofs

[Chord.lean](../Chord.lean) imports all **21** verified Lean 4.34.1 files (`6` v5 core modules + `6` v6.3 architecture & resource modules + `1` v6.4 upgrade module + `2` v6.5 P0/P1 formalization modules + `3` v6.6 multimodal, semantic paging & Polar modules + `3` v6.7 linear vision, AdamW-free unified ATG optimizer, Part V.4 box-bounded `RMSNorm`, secant/multi-hop/logit certificates, & Part VII streaming inference modules). This document provides a grouped overview of the principal results across all **1,064 public named theorems** (`5,487` verified declarations at `trustLevel = 0`, axioms restricted strictly to `{propext, Classical.choice, Quot.sound}`, `0` `sorry`/`admit`/`unsafe`, all audited by [scripts/Audit.lean](../scripts/Audit.lean), `lake env leanchecker Chord`, and mandatory **Astra 6.3 `xhigh`** reviews). Lean proves the mathematical models below; benchmark execution, fitted accuracy, convergence, hardware throughput, and floating-point implementation conformance remain empirical questions verified on live Tesla T4 in [README.md](../README.md).

**Three limits matter when applying the results.** The $2t$ floor assumes simultaneous exact access to independent residual and adjoint payloads. The checkpoint bound charges independent prefix replays from fixed anchors. Uniform scan gain allows a nonzero transient shift, whose size depends on both persistence and settling.

## [Chord/Prelude.lean](../Chord/Prelude.lean)

| Lean theorem | Statement and scope |
|---|---|
| `Chord.lossless_slots` | A left-invertible encoder of every length-$n$ word into $m$ slots over the same alphabet of size $q>1$ requires $n\le m$. The identity attains equality. |

## [Chord/ReversibleBarrier.lean](../Chord/ReversibleBarrier.lean)

### Exact inverse and boundary storage

A `RoutedLayer` updates $u'=u+\alpha F(v)$ and $v'=v+\alpha G(u')$ on an additive commutative group with a real scalar action. Here $G(x)=G_{\rm shared}(x)+\sum_{e\in S(x)}w_e(x)E_e(x)$, with at most $K$ of $E$ experts selected. All functions may be discontinuous. Replay uses the same functions and weights, including deterministic tie breaking. The updated first rail supplies the routing input.

| Lean theorem | Statement and witness |
|---|---|
| `Chord.reverseNetwork_comp_forwardNetwork` | Reversing after forwarding gives the identity for any list of layers, including the empty list. Subtract the selected second update, then the first. |
| `Chord.forwardNetwork_comp_reverseNetwork` | Forwarding after reversing also gives the identity. Together the two laws establish bijectivity without a per-layer routing or expert tape. |
| `Chord.replay_cost` | Executing the instrumented reverse fold on the forward result returns the input, exactly $L$ inverse layer calls and a peak of $2t$ full-payload slots. Each call re-evaluates both shears. |
| `Chord.boundary_floor` | Encoding all pairs of independent $t$-slot words losslessly in $m$ slots over one alphabet of size $q>1$ requires $m\ge 2t$, by $q^{2t}\le q^m$. |
| `Chord.residual_collision` | On integers $G(x)=-\lvert x\rvert$ agrees at $1,-1$. The residual $x+G(x)$ agrees at $0,1$ and has no left inverse. Extra information or replay is necessary in this example. |

The [architecture ledger](../benchmarks/v5_arch/report.md#resource-model-and-scale-grid) counts the **two rails together** as one $t$-slot residual. Its adjoint occupies the other $t$. The instrumented model charges those buffers throughout. It excludes tile and block scratch, IDs, plans, parameter tensors and optimizer state. The cardinality floor applies to simultaneous independent payloads. It does not establish a minimum for every possible gradient schedule.

### Checkpoint segments

For $C>0$ stored segment inputs, let integer lengths $s_i$ sum to depth $L$. To recover offset $j$ the model replays $j$ layers from the anchor and discards the temporary states. Add $L$ initial evaluations to the replay counts. Adaptive checkpoint placement during reverse execution lies outside this model.

| Lean theorem | Statement and witness |
|---|---|
| `Chord.prefixReplays_exact` | One segment costs $\sum_{0\le j<s}j=s(s-1)/2$ extra evaluations. |
| `Chord.checkpoint_floor` | Cauchy–Schwarz gives $\sum_i s_i(s_i-1)/2\ge L(L/C-1)/2$, with real division. |
| `Chord.checkpoint_tradeoff` | For fixed $L>0$ and $0<C<D$, the real lower bound at $D$ is strictly smaller than at $C$. |
| `Chord.checkpoint_strict` | $0<C<L$ forces positive replay work for every such partition. |
| `Chord.zero_replay_storage` | Zero replay implies $Ct\ge Lt$. Storing every layer input realizes this with unit segments. |
| `Chord.uniform_checkpoint_sharp` | When $L=Cs$, equal segments attain the Cauchy–Schwarz floor exactly. |
| `Chord.segment_exchange` | For $s>t$, changing lengths $(s+1,t)$ to $(s,t+1)$ saves exactly $s-t>0$ replays. Thus an integer optimum cannot have a gap of two or more. |

### Realized reconstruction error

Index zero denotes the common terminal buffer. For each write, $a,b$ are the realized forward and recomputed increments. The two addition errors must be bounded by $u,v$. The benchmark uses ULP radii. An untouched coordinate can use zero increments and radii. Let $D_i=\lvert a_i-b_i\rvert+u_i+v_i$.

| Lean theorem | Statement and scope |
|---|---|
| `Chord.shear_roundoff` | From $\lvert x^+-(x+a)\rvert\le u$ and $\lvert y-(y^+-b)\rvert\le v$, derive $\lvert y-x\rvert\le\lvert y^+-x^+\rvert+\lvert a-b\rvert+u+v$. |
| `Chord.sweep_certificate` | At any reverse prefix $n$, the coordinate discrepancy is at most $\sum_{i<n}D_i$ by induction. |
| `Chord.boundary_certificate` | Summing the preceding bound over any finite coordinate set controls the entrywise absolute error by $B_T=\sum_j\sum_{i<n}D_{ji}$. |
| `Chord.certificate_no_drift` | Matching all increments leaves exactly $\sum_i(u_i+v_i)$ in that coordinate's certificate. |
| `Chord.certificate_strict` | One mismatching increment makes the certificate strictly larger than the pure rounding sum at fixed radii. |
| `Chord.dyadic_certificate` | For integer increments and radii in a common unit $d\ge0$, real accumulation equals $d$ times the integer sum. Taking $d=2^{-1074}$ matches `increment_bound`. |

## [Chord/ActiveComputeAndMoE.lean](../Chord/ActiveComputeAndMoE.lean)

### Direct multiply-add accounting

A call covers one pass, token and active weight, charged as a multiply and an addition. The compulsory passes are forward, input VJP and weight VJP. Each additional pass repeats the primal. This is a coverage bound in the direct algorithm. It excludes nonlinear operations, data movement and alternative bilinear algorithms.

| Lean theorem | Statement and sharp case |
|---|---|
| `Chord.direct_work_floor` | Any finite schedule covering all required incidences costs at least $(6+2r)P_{\rm act}N$ FLOPs with $r$ additional passes. |
| `Chord.direct_work_exact` | Enumerating each incidence once costs $6P_{\rm act}N$ without replay and $8P_{\rm act}N$ with one replay. |
| `Chord.replay_work_memory` | With $P$ active weights per layer, $L>2$ and $t>0$, reverse replay matches the one-recompute checkpoint schedule's work and uses $2t<Lt$ full-payload slots. |
| `Chord.expert_fraction` | Selecting exactly $K<E$ equal positive-cost private experts costs strictly less than all $E$, in ratio $K/E$. Shared experts are excluded. |
| `Chord.router_dominated_iff` | For $d>0$, $2dE<2Kdw$ iff $E<Kw$, with $w=d_{\rm ff}$. This compares the router with the selected experts. |
| `Chord.routed_speedup_iff` | Router plus selected experts beat the unrouted all-expert pass iff $E<(E-K)w$. The two comparisons have different baselines. |

### Monarch legs and per-path v5-Opt

A half-width $h=ab$ gives $h(a+b)$ weights in two legs. One direct evaluation costs twice that count. The optimum concerns this family of two-leg shapes. Integer widths achieve the real optimum at square $h$.

| Lean theorem | Statement and sharp case |
|---|---|
| `Chord.monarch_optimum` | For $a,b>0$, $2h(a+b)\ge4h\sqrt h$, with equality iff $a=b=\sqrt h$. |
| `Chord.monarch_beats_dense` | For $h>0$, the pair beats $2h^2$ iff $a+b<h$. |
| `Chord.balanced_threshold` | Balanced legs beat dense iff $h>4$. Equality at $4$ gives the crossover. |
| `Chord.path_slots` | Summing over $h$ paths gives AdamW $2h(a+b)$ state slots and per-path v5-Opt $h(a+b)+2h$, with one second moment per leg per path. |
| `Chord.saving_exact` | For $h>0$ and $a+b>0$, the saved fraction of AdamW **optimizer slots** is $(a+b-2)/(2(a+b))$. |
| `Chord.balanced_saving` | At $a=b=k>0$ and $h=k^2$, the fraction is $(k-1)/(2k)$. |
| `Chord.saving_strict` | For $0<j<k$ the balanced saving strictly increases and remains below $1/2$. |
| `Chord.saving_limit` | The positive integer sequence $k=1,2,\ldots$ converges to $1/2$ in saved fraction. |
| `Chord.saving_8192` | $d=8192$, $h=4096$, $k=64$ gives $63/128=49.21875\%$. |

### Event-clock updates

Only decoupled decay acts on an idle weight. Write $p_i=1-\eta_i\lambda$. The algebra uses exact real arithmetic.

| Lean theorem | Statement and scope |
|---|---|
| `Chord.lazy_decay` | Starting at $t$, $n$ eager idle steps equal $w_t\prod_{t\le i<t+n}p_i$, including empty intervals and zero factors. |
| `Chord.lazy_prefix_clock` | For $P(t)=\prod_{i<t}p_i\ne0$, two shared clock reads yield $w_tP(t+n)/P(t)$. |
| `Chord.lazy_constant` | A constant rate yields $(1-\eta\lambda)^n w_t$. |
| `Chord.lazy_traffic` | Touching $m>0$ state slots per selected expert costs $Km<Em$ when $K<E$. Product maintenance and router work are separate. |
| `Chord.momentum_separation` | A single extra update $-\eta m$ with nonzero rate and moment changes the weight. Zero current gradient alone therefore cannot justify decay-only replay of AdamW. |

## [Chord/HeterogeneousRigBounds.lean](../Chord/HeterogeneousRigBounds.lean)

### Consumer capacity

`HeterogeneousRig` has positive memory pools, accelerator compute rates, switch and host bandwidths, and one shared cross-vendor uplink. `consumerRig` uses $2\times24$ GB for the RTX 3090 trunk A, $4\times32$ GB for the MI50 clique B and $2\times128$ GB for NUMA host H. All rates remain symbolic.

| Lean theorem | Statement and witness |
|---|---|
| `Chord.residency_iff` | With pinned loads $a,b,h$ and divisible GPU-only load $m\ge0$, a split exists iff $a\le M_A$, $b\le M_B$, $h\le M_H$ and $a+b+m\le M_A+M_B$. Allocate $\min(m,M_A-a)$ extra to A. |
| `Chord.consumer_separation` | A 14B-parameter checkpointed AdamW example exceeds even pooled GPU capacity. The stated v5-MoE allocation fits strictly on every tier. See the arithmetic below. |
| `Chord.pinned_separation` | Pinning $M_A+M_B/2$ to A fails despite aggregate GPU slack. |

The witness uses decimal GB, two bytes each for weights and gradients, and two four-byte AdamW moments. It models 32 checkpoints of 1 GB each. All GPU weights, gradients and optimizer slots stay resident.

| Model or tier | GB calculation | Load | Capacity |
|---|---|---:|---:|
| Checkpointed AdamW on pooled GPUs | $14(2+2+8)+32$ | 200 | 176 |
| A, 2B hot AdamW weights, residual and adjoint, scratch | $2(2+2+8)+2+8$ | 34 | 48 |
| B, 12B expert weights at balanced path saving, scratch | $12(2+2+8(1-63/128))+16$ | 112.75 | 128 |
| H, two four-byte host arrays per parameter | $14\cdot2\cdot4$ | 112 | 256 |

This is a capacity example with chosen reserves. It assumes pooling within islands, homogeneous expert state ratios and no additional GPU master copy. Device-by-device packing, allocator behavior, offload alternatives and sustained training rates require separate evidence.

### PCIe cut and replay placement

Let $J=\phi MK$ be the number of remote token-expert assignments for $M$ tokens and top-$K$ routing. This identifies a fraction of work with a fraction of assignments for equal-cost experts. Each carries a $d$-wide vector with $b$ bytes per entry in each direction. The shared cut charges the sum of both directions. There is no direct CUDA–ROCm bypass. Coalescing multiple assignments, compression and independent full-duplex budgets would change the premises.

| Lean theorem | Statement and scope |
|---|---|
| `Chord.uplink_floor` | If every dispatch and return has at least $db$ bytes and total bytes fit in $TB_{\rm up}$, then traffic is at least $2\phi MKdb$ and $T\ge2\phi MKdb/B_{\rm up}$. |
| `Chord.redispatch_penalty` | For positive jobs, width and bytes, repeating the same dispatch and return doubles saturated serialization time relative to retaining the data on B. This compares only these transfers. |
| `Chord.overlap_iff` | For $J,d,b>0$, ideal cut time is at most $JF/C_B$ iff $F/(2db)\ge C_B/B_{\rm up}$. Equality is the sharp boundary for ideal overlap. |
| `Chord.critical_width` | With $F=2dw$, the maximum of ideal cut and compute times equals compute time iff $w\ge C_B b/B_{\rm up}$. Host and switch limits can add time. |
| `Chord.same_island` | Identical inputs, routing and deterministic vendor kernels, with the same island for every selected expert, give identical aggregate increments and the pure rounding certificate. Weights can be absorbed into the kernels. |
| `Chord.placement_improvement` | At fixed radii, eliminating any nonzero aggregate replay discrepancy strictly decreases $B_T$. A vendor change alone need not change the aggregate. |
| `Chord.input_drift_witness` | A single identity expert on the same island returns different increments on inputs zero and one. Placement alone cannot guarantee bitwise replay. |

## [Chord/RecallVocabAndDyadic.lean](../Chord/RecallVocabAndDyadic.lean)

### Binding capacity and the causal index

A table assigns one of $q$ values to each of $k$ keys. Independent targets allow repetitions. If targets must be distinct, the domain consists of injections. The finite bounds concern exact recovery on every permitted table. Linear bounds concern real vectors.

| Lean theorem | Statement and witness |
|---|---|
| `Chord.recall_capacity` | Exact query recovery forces at least $q^k$ states. Storing the table attains this count. For a $q$-ary slot model with $q>1$, this requires at least $k$ slots. |
| `Chord.recall_collision` | Below $q^k$ states there are two tables with the same encoding and a specific key on which their answers differ. |
| `Chord.linear_recall_floor` | A real linear encoder from $k$ to $m$ coordinates with any exact decoder requires $k\le m$ by finite rank. |
| `Chord.linear_recall_collision` | For $m<k$ the linear map identifies two inputs differing on some query coordinate. |
| `Chord.distinct_recall_capacity` | For pairwise distinct targets the floor is the falling factorial $q(q-1)\cdots(q-k+1)$. The domain is empty when $k>q$. |
| `Chord.lastIndex_spec` | At query position $n$, the single stored index for key $i$ equals $j$ iff $j<n$, key $j$ is $i$ and no intervening position has key $i$. The current token cannot leak in. This establishes the $S=1$ index rule assuming accessible history and correct keys. |

### ATG §8 and the hybrid vocabulary

Write $E=S+UP$, with $V$ rows, width $d$ and inner dimension $r$. `portPermutation` enumerates the complement of a common interval of size $g$, then that interval. Its start is $0$ for output ports and $d/2$ for input ports, assuming the interval fits. Each token can use the common coordinates and $f$ cyclic ports on the complement. For $V\ge d$ the first $d$ rows provide a matching. Unused allowed entries may be zero.

| Lean theorem | Statement and witness |
|---|---|
| `Chord.factor_barrier` | If $r<d$, then $\operatorname{rank}(UP)\le r<d$, so multiplication by $UP$ cannot distinguish all real directions. |
| `Chord.cyclic_support` | For $f\ge1$ every nonzero entry in `cyclicBank` is common or uses cyclic offset zero, for any coordinate permutation. |
| `Chord.cyclic_minor` | Ordering the first $d$ rows by the inverse permutation produces an identity minor. This construction works for both port layouts. |
| `Chord.cyclic_full_rank` | The reordered minor has determinant $+1$, hence the sparse witness has rank $d$. |
| `Chord.filled_positive` | Adding $UP$ with inner width one and both factors all ones makes every entry strictly positive. |
| `Chord.filled_full_rank` | The same filled bank has rank $d$ for $V\ge d$. Its selected minor maps $x$ to $x+(\sum_j x_j)\mathbf{1}$, which is injective. |

These are existence results. An arbitrary learned fill could cancel a sparse direction. The benchmark checks specific trained matrices independently.

### Rational bit bound and identity probe

For $0\le\delta<1$, put $x=\delta^2$. Write $D(R)=\sum_{ij}(I_{ij}-R_{ij})^2$. The rank argument uses every column of the identity table.

| Lean theorem | Statement and witness |
|---|---|
| `Chord.logTwoLower_bounds` | For $n>0$, $0<\ell_n=2\sum_{k<n}1/((2k+1)3^{2k+1})<\ln 2$ by the positive series. |
| `Chord.bit_deficit` | $-\ln(1-x)/\ln 2\le x/((1-x)\ln 2)$ by applying $\ln t\le t-1$ to $t=(1-x)^{-1}$. Equality holds at zero. |
| `Chord.rational_bit_bound` | For rational $\delta$ the deficit is bounded by the exact rational $x/((1-x)\ell_{21})$, using odd exponents through 41 as in `bit_bound`. |
| `Chord.probe_kernel` | If $D(R)<1$ and $Rx=0$, then $x=0$. Rowwise Cauchy–Schwarz gives $\sum x_i^2\le D(R)\sum x_i^2$. |
| `Chord.probe_invertible` | A real square $n$-matrix with $D(R)<1$ is a unit and has rank $n$. |
| `Chord.probe_entry_bound` | If the entrywise absolute error sum is at most $B$, then $D(R)\le B^2$. |
| `Chord.probe64` | For the 64-dimensional probe, the entrywise bound and $\delta=B/8<1/8$ give $B<1$, invertibility and rank 64. |
| `Chord.sweep_rank64` | The local forward and reverse error bounds, common terminal table, identity input, recovered table $R$ and summed certificate $B_T/8<1/8$ imply invertibility and rank 64 directly. |
| `Chord.probe_sharp` | The one-dimensional zero matrix has $D=1$ and rank zero. A non-strict threshold would fail. |

The bit inequality bounds the analytic expression. Its information-theoretic interpretation still requires the report's spectral assumptions. The rational proof ends before conversion to binary64. The rank result certifies the recovered probe table alone.

## [Chord/L1BIBOScanInvariance.lean](../Chord/L1BIBOScanInvariance.lean)

### Finite gain

`scan` counts tokens. It starts at zero, so its value after $N\ge1$ tokens is $z_{N-1}$ under $z_0=av_0$, $z_{k+1}=\rho z_k+av_{k+1}$. Write $A_N=\sum_{j<N}\lvert a\rho^j\rvert$, $T=\lvert\tanh w\rvert$ and $a_1=g(1-\rho)\tanh w$. Unless weakened in the table, $g>0$ and $0<\rho<1$.

| Lean theorem | Statement and sharp case |
|---|---|
| `Chord.phase_range` | $\rho=\sigma(s\theta+\xi)$ lies strictly between zero and one for any real parameters, covering $\xi\in\{-\Delta,0,+\Delta\}$. |
| `Chord.response_step` | For $\rho>0$ and arbitrary $a$, $A_{N+1}=\rho A_N+\lvert a\rvert$. |
| `Chord.response_exact` | With $a_1$, induction gives $A_N=gT(1-\rho^N)$, including the empty prefix. |
| `Chord.response_lt` | $A_N<g$ for every finite horizon and finite logit. |
| `Chord.phase_gain` | The exact formula and strict bound hold after every real logit shift. |
| `Chord.scan_bound` | If $\lvert v_i\rvert\le B$ for $i<N$ and $\rho>0$, the absolute output is at most $A_N B$ for arbitrary $a$. |
| `Chord.scan_uniform` | With $a_1$ and $B\ge0$, the bound becomes $gB$ for all lengths. One may take $B$ to be the input sup norm. |
| `Chord.scan_attained` | A constant unit sign matching $a$ attains $A_N$ exactly. Either sign works at zero gain. |
| `Chord.unit_context` | With constant input $+1$, the signed state equals $g\tanh w(1-\rho^N)$. |
| `Chord.tanh_amplitude` | $w\ne0$ implies $T>0$ by injectivity of the exponential. |

### Settling time

Let $\Delta_{m,n}$ denote the absolute difference in unit-context outputs at horizons $m<n$. The [length bounds](../benchmarks/v5_arch/report.md#length-bounds-and-checkpoint-correctness) control amplitude but allow this shift.

| Lean theorem | Statement and witness |
|---|---|
| `Chord.gap_exact` | $\Delta_{m,n}=gT(\rho^m-\rho^n)$. |
| `Chord.gap_strict` | The gap is strictly positive for $w\ne0$. |
| `Chord.gap_zero` | At $w=0$ the gap vanishes at all lengths. |
| `Chord.gap_doubling` | If $m>0$, $n\ge2m$ and $x=\rho^m$, then $\Delta_{m,n}\ge gTx(1-x)$. The exact formula gives equality at $n=2m$. |
| `Chord.gap_window` | Under the same length condition, $c\le x\le1-c$ suffices for $\Delta_{m,n}\ge gTc(1-c)$. |
| `Chord.gap_counterexample` | With $g=w=m=1$, $n=2$, $\rho=0.9$ and $c=0.5$, persistence exceeds $c$ but the gap is $0.09T<0.25T$. |

**A lower persistence bound alone is insufficient.** At $n=2m$, $x(1-x)$ approaches zero as $x$ approaches one. The extra upper bound in `gap_window` controls this case. Phase dilation changes the training decays while retaining the gain guarantee. Whether it improves extrapolation is empirical.

### Energy normalization and derivatives

The older coefficient is $a_2=\sqrt{1-\rho^2}\tanh w$. Derivatives below are with respect to $\rho$.

| Lean theorem | Statement and scope |
|---|---|
| `Chord.derivative_L1` | $a_1'=-g\tanh w$, with magnitude strictly below $g$ for every real $\rho$. |
| `Chord.derivative_L2` | $\lvert a_2'\rvert=\rho T/\sqrt{1-\rho^2}$ on the open unit interval. |
| `Chord.energy_response` | The infinite absolute impulse series for $a_2$ sums to $T\sqrt{(1+\rho)/(1-\rho)}$. |
| `Chord.energy_blowup` | For $w\ne0$ and every ceiling $M$, both the infinite gain and derivative magnitude exceed $M$ throughout some left neighborhood of one. |
| `Chord.energy_witness` | A common $\rho\in(0,1)$ exceeding both ceilings exists. This explains the effect of capping decay. It does not single out the benchmark's $0.85$ cap. |

### Reversible depth

Use the finite-coordinate sup norm, for example on token-by-channel arrays of any length. Each mixer coordinate is a substochastic route or a scan with $g=2$. Let $P_i$ be the product of the two linear legs' induced operator norms.

| Lean theorem | Statement and scope |
|---|---|
| `Chord.mixer_bound` | Nonnegative route weights summing to at most one and the scan estimate yield $\lVert z\rVert_\infty\le2\lVert v\rVert_\infty$ for every mixture of lanes. |
| `Chord.legs_bound` | If $\lVert z\rVert_\infty\le C$, the composed legs have output norm at most $CP_i$. |
| `Chord.depth_bounds` | For $L>0$, both input norms at most $E$, scale $1/L$, the specified mixers and a coordinatewise tanh second update, $\lVert v_L\rVert_\infty\le E+1$ and $\lVert u_L\rVert_\infty\le E+2(E+1)L^{-1}\sum_{i<L}P_i$. |

The induction controls the right prefix by $E+i/L$, the coarser right bound $E+1$, the accumulated left bound and the next mixer norm. The constants are independent of sequence length for fixed operator bounds. They imply no uniform bound on trained weights or loss.

## [Chord/ClosMonarch.lean](../Chord/ClosMonarch.lean) (20 theorems)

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

## [Chord/HouseholderDelta.lean](../Chord/HouseholderDelta.lean) (24 theorems)

Formalizes Contractive Householder Gated Delta (`β ∈ [0, 2]`), the exact forced-response resonance blow-up as `β → 2`, the certified safe cap `β ≤ 3/2`, direction-preserving soft-ball value bounding, exact WY chunkwise equivalence (even at `a_t = 0`), and the Block-Doubling Schur inverse:

| Lean theorem | Statement and scope |
|---|---|
| `Chord.householder_normSq_exact`, `Chord.householder_contraction`, `Chord.householder_on_key`, `Chord.householder_eigenvalue_separation` | Exact Pythagorean identity `‖a(I - βkk^T)x‖^2 = a^2(‖x‖^2 - β(2-β)⟨x,k⟩^2)`, spectral contraction `≤ a` on `[0, 2]`, and negative-eigenvalue unlock on `(1, 2]`. |
| `Chord.delta_sos_identity`, `Chord.householder_delta_energy_step`, `Chord.householder_delta_uniform_bound` | Exact SOS identity `(β/(2-β))‖a(2-β)s - (1-β)v‖^2 ≥ 0` yielding `‖S'‖_F^2 ≤ a^2‖S‖_F^2 + (β/(2-β))‖v‖^2` and uniform bound `(β_max/(2-β_max)) R^2 / (1 - a_max^2)`. |
| `Chord.safe_beta_cap_multiplier`, `Chord.resonance_orbit_exact`, `Chord.resonance_witnesses_and_safe_cap`, `Chord.resonance_unbounded` | Exact period-2 resonance orbit `Z* = β / (1 - a(β-1))` reaching `4000` at `a=0.9995, β=2` and unbounded as `β → 2`, contrasted with unconditional `Z* < 3` and multiplier `≤ 3` under certified cap `β ≤ 3/2`. |
| `Chord.softBall_direction_preserving`, `Chord.softBall_normSq_lt` | `softBall R v = v / √(1 + ‖v‖^2/R^2)` preserves exact direction (`c > 0`) with strict uniform bound `‖softBall R v‖^2 < R^2`. |
| `Chord.chunkwise_state_unroll`, `Chord.wy_triangular_system_exact`, `Chord.block_doubling_schur_inverse` | Exact WY triangular equivalence to sequential Delta without division (valid at `a_t = 0` resets and `β ∈ [0, 2]`) and exact two-sided Block-Doubling Schur inverse of `[[A, 0], [C, B]]`. |

## [Chord/WindowAndPointer.lean](../Chord/WindowAndPointer.lean) (56 theorems)

Formalizes strict sliding-window locality with null-key safety, truncated boundary convolution locality, erasable `S=1` pointer reset attenuation, and exact online-to-radix-sort equivalence for `last_2_successors`:

| Lean theorem | Statement and scope |
|---|---|
| `Chord.windowDenom_pos`, `Chord.windowAttn_empty`, `Chord.window_outside_zero`, `Chord.window_abs_le_max`, `Chord.window_abs_lt_max` | Strictly positive denominator (zero `0/0` NaN), exact `0` empty output, exact `0` outside-window sensitivity, and strict simplex bound `< M`. |
| `Chord.stacked_window_horizon`, `Chord.stacked_window_horizon_L4_W16`, `Chord.stacked_window_horizon_L6_W24`, `Chord.truncCausalConv_locality` | Exact `L * (W - 1)` stacked causal receptive field (`60` for `L=4, W=16`; `138` for `L=6, W=24`) and zero pre-window leak for truncated boundary conv taps. |
| `Chord.eraseWeight_eq_exp_logPrefix`, `Chord.eraseWeight_reset_bound`, `Chord.eraseWeight_post_reset`, `Chord.eraseWeight_two_slot_bounds` | **Ideal unclipped retention model:** exact log-prefix identity, unclipped attenuation `≤ ε` whenever a reset `k_r ≤ ε` lies in `(s, t]`, post-reset immunity `(1 - δ)^(t - s)`, and convex 2-slot bounds (for the implementation-faithful clipped `10^-6` / `exp(-30)` floor model and counterexample, see `SuffixPointerV65.lean`). |
| `Chord.last2Online_eq_last2Spec`, `Chord.packKey_lt_iff`, `Chord.packKey_injective`, `Chord.last2_within_offset3`, `Chord.last2Online_eq_offset3_on_sorted` | Exact equivalence of online `O(1)` tracking, declarative `last2Spec`, and GPU sorted offset-3 lookup, plus exact 20-bit key-packing injectivity for `N < 2^20`. |

## [Chord/ModularLatticeRails.lean](../Chord/ModularLatticeRails.lean) (49 theorems)

Formalizes bitwise-exact `BitVec 64` modular-lattice reversibility, `O(1)`-depth ResFormer anchors, general `AB = 0` dynamic bitwise-reversible Hyper-Connections, direct cross-rail shear (`rHC-Shear`), exact attenuation/Fibonacci path counts, `RMSNorm` scale invariance, and formal proofs of all four Astra 6.3 `SO(2)` critiques:

| Lean theorem | Statement and scope |
|---|---|
| `Chord.bitvec64_lattice_exact_bijection`, `Chord.bitvec64_wraparound_zero_bit_flips`, `Chord.bitvec64_anchored_exact_bijection` | Exact `0`-bit-flip two-sided bijection on `Fin d → BitVec 64` across arbitrary depth `L` and wraparound (`INT64_MAX+1`, `UINT64_MAX+1`), plus constant `1`-anchor ResFormer `V_0` replay. |
| `Chord.ab_zero_hc_bijective`, `Chord.hcReverse_comp_hcForward`, `Chord.crossRail_bitvec64_exact_bijection`, `Chord.crossRailStep_zero_coupling`, `Chord.crossRail_breaks_parity_isolation` | General `AB = 0` dynamic reversible HC theorem (zero routing tape) and zero-init direct cross-rail shear `u' = u + Q(α_f F(v) + γ_f v)` breaking parity isolation while preserving exact `BitVec 64` inversion. |
| `Chord.rev_mean_readout_exact`, `Chord.attenuation_L6_exact`, `Chord.revPathCount_depth`, `Chord.revPathCount_L6_exact`, `Chord.rmsnorm_half_eq_four_eps` | Exact attenuation coefficients (`α/2 = 1/(2√6)`, `α^2/2 = 1/12` at `L=6`), exact Fibonacci path count `Nat.fib (2L+3) - 1` (`609` vs `4096` at `L=6`), and `RMSNorm_ε((u+v)/2) = RMSNorm_{4ε}(u+v)`. |
| `Chord.three_shear_eq_rot_bounded`, `Chord.int_three_shear_not_isometry`, `Chord.twelve_rotations_cancel_shortcut`, `Chord.asymmetric_zero_rail_dead_branch` | Bounded `t = tanh r` `SO(2)` lifting over `ℝ`, explicit integer counterexample `(1,0) ↦ (1,1)` breaking norm conservation (`1 ≠ 2`), `12 × 7.5°` identity-shortcut annihilation, and dead Layer-0 branch at `(e, 0)`. |

## [Chord/ArchitectureV63.lean](../Chord/ArchitectureV63.lean) (6 theorems)

End-to-end unified specification composing all v6.3 pillars and Astra audit fixes:

| Lean theorem | Statement and scope |
|---|---|
| `Chord.delta_gate_calibration` | Exact `1:1` Window-vs-Delta output calibration `sigmoid(log(σ/(1-σ))) = σ`. |
| `Chord.factored_delta_gate_beats_dense` | Rank-`r` Delta gate projection `r(d + 2d/d_h)` strictly beats dense `Θ(d^2)` gate iff `r(d_h + 2) < 2d`. |
| `Chord.chordV63_delta_certified` | Uniform `≤ 3 d_h / (1 - a_max^2)` Frobenius state bound and `Z* < 3` resonance immunity for any `ChordV63Config`. |
| `Chord.chordV63_end_to_end_certified`, `Chord.v63_scale_witnesses` | Master composition theorem combining `BitVec 64` anchored bijection, `O(d^(3/2))` `Clos3`/`T7` recovery, `N < 2^20` radix-sort pointer equivalence, and reset attenuation across concrete scales `d ∈ {128, 256, 512, 4096}`. |

## [Chord/V63ResourceBounds.lean](../Chord/V63ResourceBounds.lean) (13 theorems)

Formalizes the exact per-step FLOP ledger, hardware roofline arithmetic intensity, and peak-VRAM decomposition for `Chord v6.3` versus a dense Transformer:

| Lean theorem | Statement and scope |
|---|---|
| `Chord.v63_flops_linear_in_N`, `Chord.v63_beats_dense_flops_iff`, `Chord.v63_strict_crossover_horizon` | Exact `O(B·N)` training FLOPs (`Param + Window + ChunkwiseDelta`) and explicit context-length crossover `N*` beating dense `O(B·N^2)` attention. |
| `Chord.v63_t4_prose_flop_witness`, `Chord.v63_frontier_32k_flop_witness` | Certified `> 2.6×` (`mult=6`) / `> 2.1×` (`mult=8`) FLOP reduction on T4 (`d=256, N=512`) and `> 15×` reduction at frontier (`d=4096, N=32768`, even counting `8P` replay). |
| `Chord.clos3_unfused_ai`, `Chord.clos3_fused_ai`, `Chord.roofline_fused_le_unfused`, `Chord.clos3_ai_hardware_witnesses` | Exact unfused (`√d/2`) vs SRAM-fused (`3√d/2`) Clos-Monarch arithmetic intensity (`3×` HBM traffic reduction; `8 -> 24` at `d=256`, `96` at `d=4096`). |
| `Chord.chunked_ce_vram_ratio`, `Chord.rail_int32_saves_one_third`, `Chord.reversible_vram_beats_stored_iff`, `Chord.v63_t4_vram_floor_witness` | Exact `B·N / T_chunk` logit-VRAM reduction via chunked cross-entropy, `1/3` rail savings from `int64` to `int32`, depth-`L` reversible crossover, and certified `< 265 MB` T4 reversible floor (`6×` below eager `1,590 MB`). |

## [Chord/ArchitectureV64.lean](../Chord/ArchitectureV64.lean) (31 theorems)

Formalizes all four `Chord v6.4` architectural upgrades from the Astra 6.3 residual-traffic audit and HazyResearch MAD `fuzzy-in-context-recall` diagnosis:

| Lean theorem | Statement and scope |
|---|---|
| `Chord.seqShearForward_bijective`, `Chord.seqShear_bitvec_exact_bijections`, `Chord.seqShear_noninvertible_provisional_still_bijective` | Arbitrary-depth alternating Sequential Single Shear (`f = F(x), t = x + f, g = G(t), y' = y + f + g`) is a two-sided exact bijection on `Fin d → BitVec 64` and `Fin d → BitVec 32` even when `x ↦ x + F(x)` collapses to `0`. |
| `Chord.seqShear_L2_direct_composition`, `Chord.seqShear_halves_rail_traffic` | Direct Layer-0 -> Layer-1 composition at `L = 2` (eliminating leapfrog parity isolation) and exact `50%` logical training rail-traffic cut (`120d -> 60d`). |
| `Chord.pathRec_mono_m`, `Chord.meanReadoutPaths_mono_m`, `Chord.path_separation_L6_exact`, `Chord.periodic_rail_sync_annihilation_counterexample` | Exact `L = 6` compositional path separation: parallel (`337`) < `v6.3` leapfrog (`609`) < `v6.4` sequential single shear (`2,017`, `> 3.3×` leapfrog), plus explicit `(e, e) ↦ (-e, e) ↦ 0` annihilation counterexample defeating periodic rail averaging. |
| `Chord.unpack64_pack64_exact`, `Chord.bitvec64_or_unpack_exact`, `Chord.fp16_q30_divisible_by_64`, `Chord.shared_residue_invariant_exact`, `Chord.fp16_packed_and_seqShear_traffic_bounds` | Bit-exact FP16 shared-residue lattice packing (`u = 64·U + r`, `v = 64·V + r` with `(U.signExtend 64 <<< 6) \|\|\| r.zeroExtend 64`), universal Q30 divisibility `2^30 · (m/2^24) = 64m ≡ 0 (mod 64)`, inductive shared-residue invariance, and exact byte savings (`9/16` primal, `17/24` live storage, `19/30` leapfrog, `19/60` combined with `SeqShear`). |
| `Chord.conj3_odd_in_a`, `Chord.conj3_trigram_sign_cancellation`, `Chord.silu_positive_orthant_bias` | Odd sign-equivariance and exact cross-sign cancellation of overlapping degree-3 conjunctive keys contrasted with strict `SiLU(x) + SiLU(-x) > 0` positive-orthant crowding for all `x ≠ 0`. |
| `Chord.cappedGateRank_le_sqrt`, `Chord.cappedGateRank_scale_witnesses`, `Chord.chordV64_master_certified` | `O(√d)` `CalibratedDeltaGate` cap (`2 * d * cappedGateRank d H ≤ 2 d √d` for all `d ≥ 256`; `4×` cut at `d = 4096`: `524,288` vs `2,097,152`) and master `Chord v6.4` certification theorem. |

## [Chord/SuffixPointerV65.lean](../Chord/SuffixPointerV65.lean) (54 theorems)

Formalizes the P0 retrieval, bounded GPU radix-merge planner (given signed-key `argsort` semantics), implementation-faithful `v6.4` pointer & clipped-erasure semantics, `0/1/2`-slot masked null softmax, `ImplementationDerived` shared-forward `forward64` vs `forward65` argmax separations, and explicit `v6.5` defeat counterexamples:

| Lean theorem | Statement and scope |
|---|---|
| `Chord.insertTop2_correct`, `Chord.suffixBackoffMerge_eq_spec`, `Chord.suffixBackoffSpec_causal`, `Chord.v65_general_fuzzy_dominance`, `Chord.v65_preserves_mqar_unigram` | Exact global top-2 characterization (`IsTop2`), **universal** Rank-1 and Rank-2 equality `∀ ids t, suffixBackoffMerge ids t = suffixBackoffSpec ids t`, strict causality, conditional latest-trigram Rank-1 dominance, and unique-key MQAR singleton retrieval. |
| `Chord.ngramCode_eq_iff_suffixMatchLen_ge`, `Chord.packedSuffixKey_bitvec_exact`, `Chord.exists_sortedKeyOrder`, `Chord.sortedSuffixBlock_complete`, `Chord.orderTop2_eq_offset3`, `Chord.gpuSuffixPlan_eq_spec` | Bounded GPU planner correctness **given signed-key `argsort` semantics** (`N < 2^20`, zero-indexed `V ≤ 16,383` via `ids k + 1 < 2^14`): prefix-masked 14-bit `m`-gram codes (`0` reserved), nonnegative 62-bit `BitVec 64` `(code <<< 20) \|\|\| pos` arithmetic + signed/unsigned order preservation, non-vacuity of `SortedKeyOrder` via `Tuple.sort`, sorted-block derivation of `hmono`/`hmem`/`hsurj`, masked per-order offset-3 extraction, and universal Rank-1/Rank-2 equality `gpuSuffixPlan = suffixBackoffSpec`. |
| `Chord.v64_fuzzy_episode_unigram_miss`, `Chord.v64_unigram_evicts_after_two_collisions`, `Chord.v64_eviction_zero_target_bonus` | Concrete (`fuzzyCollisionEpisode`, 15-token prefix `0..14`, `t = 14`) and arbitrary-`N` unigram 2-slot eviction; absence of target token from both routed successors forces zero `v6.4` target bonus. |
| `Chord.clippedEraseWeight_reset_bound`, `Chord.v64_clipped_erasure_counterexample`, `Chord.v64_pointer_weights_cases`, `Chord.v64_readGate_candidate_substitution_invariant`, `Chord.v64_readGate_candidate_blind`, `Chord.v64_selector_shift_invariant`, `Chord.v64_copyBoost_exact` | Implementation-faithful clipped erasure (`[-30, 0]`, `max(k_i, 10^-6)`) with routed finite-sigmoid counterexample (`s = 1, t = 2`, `k = σ(-log 99999999) = 10^-8`, `10^-6/3 > 10^-8`), `0/1/2`-slot weights & `v64MixerPointer` output cases with `s < 2`/`t = 0` masks, fixed-query-state outer-gate substitution invariance & equal-retention mass identity, common score-shift invariance, and exact Layer-0 `copy_boost` expansion (`boost[c - 1]`, supplied or `ImplementationDerived` effective inputs). |
| `Chord.v65_maskedNull_cases`, `Chord.v65_copy_mass_strictly_increases`, `Chord.v65_singleton_accepts_rejects`, `Chord.v65_nullSoftmax3_rejects_bad`, `Chord.v65_nullSoftmax3_accepts_confident`, `Chord.v65_clipped_erasure_bound` | Exact `0/1/2`-slot masked null softmax with `3 × 2` table `B : Fin 3 → Fin 2 → ℝ` and `v65MixerPointer`, strict copy-mass increase (and null-mass decrease) under positive common score shift, exact iff singleton acceptance/rejection thresholds `log((1 - ε)/ε)` & `log(ε/(1 - ε))`, 2-slot acceptance/rejection, and clipped erasure bound `≤ max(max ε 10^-6, exp(-30))`. |
| `Chord.v65_positive_base_margin_separation`, `Chord.v64_v65_eviction_forward_separation`, `Chord.v64_v65_same_candidates_separation`, `Chord.v64_v65_same_candidates_witness`, `Chord.v65_defeated_counterexamples`, `Chord.v65_pointer_param_delta` | General non-zero base-logit margin separation, effective-state `ImplementationDerived` (distinct Layer-0 `E0`-derived `keep64` and deep `H`-derived `keep65`, finite-sigmoid `k = σ(log 9) = 0.9`) shared-forward argmax separations for BOTH eviction (`fuzzyCollisionEpisode`, comparing routed slots `(11, 7)` vs `(3, 11)`) AND controlled same-candidate scoring (`A B C 10 D B C 11 A B C`, exact threshold `a_3 - a_7 > log(E_7 / E_3)` + separate full-argmax witness), `ImplementationDerived` defeat counterexamples (conflicting newer trigram yielding both Rank-1 AND wrong prediction, non-constant-state aggressive erasure on `keep65` with realizable `keep64`, strict `> γ65` adverse base logits on `controlledScoringEpisode` at `t = 10` for `0 ≤ γ65`), and exact pointer parameter delta `2d + 5L + 6` (`+272` MAD / `+548` prose). |

## [Chord/PipelineDynamicsV65.lean](../Chord/PipelineDynamicsV65.lean) (42 theorems)

Formalizes P1 actual clipped gradient routing, Python-faithful integrated `conjConv4` + `softBall` + multi-step `HouseholderDelta` lag alignment, and checked initial-packing / FP16 reversible execution with observable terminal readout:

| Lean theorem | Statement and scope |
|---|---|
| `Chord.ce_target_bonus_residual`, `Chord.v64_copyBoost_fderiv_terminal_zero`, `Chord.v65_deepBonus_fderiv_singleton`, `Chord.v65_deepBonus_fderiv_ne_zero` | Finite-vocab softmax CE residual shrinkage (symmetric across `v6.4` and `v6.5`), zero terminal-state Fréchet derivative for `v6.4` `copy_boost` (fixed initial inputs), and smooth unclipped singleton specialization `v65SingletonBonus` derivative + nondegeneracy witness. |
| `Chord.v65_deepBonus_actual_fderiv_interior`, `Chord.v65_deepBonus_actual_fderiv_keep_saturated`, `Chord.v65_deepBonus_actual_fderiv_logsum_saturated`, `Chord.v65_deepBonus_saturated_keep_diverges_from_smooth`, `Chord.v65_deepBonus_actual_zero_cases`, `Chord.v65_deepBonus_preceding_context_nonzero_deriv` | **Actual clipped `v65DeepBonusAtQuery` `HasFDerivAt`:** routed-**singleton** strict-interior local equivalence & exact derivative (`10^-6 < k_t(h)` and `-30 < logPrefixPrev + log k_t(h)`), BOTH routed-**singleton** saturated branches (`k_t(h) < 10^-6` and log-sum `< -30`, proving `w_k` drops to `0` while retaining the read-channel term `(γ * E_sat * π₁ * (1 - π₁)) • dotCLM w_r`, which can itself vanish when `γ = 0` or `w_r = 0`; clipping kinks excluded), formalized counterexample separating actual clipped `fderiv = 0` from smooth unclipped `fderiv ≠ 0` at `k_t = 10^-8`, **all-plan** (0/1/2-slot) current-query zero-gradient cases (empty plan, non-matching target across all routed slots, `γ = 0`, `w_r = w_k = 0` with preceding states fixed), and nonzero preceding-context derivative `1 / 8` through `ρ_{3,2}` even at `w_r = w_k = 0`. |
| `Chord.hasFDerivAt_ceLoss`, `Chord.combinedCE_backbone_chain_rule`, `Chord.combinedCE_nonzero_copy_pullback_witness`, `Chord.v64_drop50_expected_raw_bonus` | Exact finite-vocab CE Fréchet derivative, combined chain rule `r^T (D_base + D_B)` (without claiming unconditional non-vanishing), concrete `V = 2` routed singleton witness proving actual CE copy pullback is strictly nonzero at `W_head = 0`, and two-point expectation of an abstract shared-mask raw bonus (does not model nonlinear backbone/logit/loss/gradient expectations). |
| `Chord.conjConv4_causal`, `Chord.conjConv4_lag0_can_encode_previous`, `Chord.laggedWriteKey_exact`, `Chord.delta_prewrite_read_unroll`, `Chord.delta_lagged_two_write_separation`, `Chord.delta_integrated_conjConv4_separation`, `Chord.delta_lagged_recovery_error_bound`, `Chord.delta_lagged_can_hurt_same_position` | Width-4 `ConjunctiveShortConv` causality & honest lag-0 1-step-shift capability, multi-step `HouseholderDelta.deltaRun` pre-write unroll, conditional projected-key recurrence identities, **Python-faithful integrated end-to-end witness** (`models_chord_v64.py:289–318`, `models_chord_v62.py:167–171`: linear projection before `conjConv4Vec`, `F.normalize` dividing by `max(‖u‖, 10^-6)`, signed `conjConv4Vec` + `softBall (√2)` values → `deltaRun`, proving strictly unequal reads `r64 ≠ r65` and exact squared error `‖r65 - v 1‖^2 = 0 < 181 / 150 = ‖r64 - v 1‖^2`), coordinatewise recovery bound, and honest same-position limitation witness. |
| `Chord.v65_seqShear_exact_64_32`, `Chord.fp16_decode_q30_multiple64`, `Chord.packedFallback_lossless`, `Chord.checkedQuotient_bitvec64_exact`, `Chord.checkedPackInitial_exact`, `Chord.checkedPackedUpdate_commutes_unpacked`, `Chord.packedAdvance_eq_wideAdvance`, `Chord.packedInvert_eq_wideInvert`, `Chord.v65_invert_advance`, `Chord.v65_advance_invert`, `Chord.v65_run_and_read_reversible` | Exact `BitVec 64`/`32` `SeqSingleShear` bijections, exact finite IEEE-754 binary16 (normal + subnormal) Q30 `mod 64` divisibility, checked initial packing (`models_chord_v64.py:383–399`) + checked `int32`/`int64` packed updates commuting with unpacked 64-bit arithmetic, BOTH directions of unpacked bit-exact reversal (up to representation widening tag), and integrated observable `v65RunAndRead` deriving `ImplementationDerived` terminal `forward65` logits while recovering `(u0, v0)` via `packedInvert` with zero readout inputs. |

## [Chord/SemanticPagingV66.lean](../Chord/SemanticPagingV66.lean) (57 theorems)

Formalizes the external terminal `SemanticEvidenceHeadV66` retrieval head (`Dense` vs `Certified Paged` on identical weights), temperature concentration with a learned null/abstain gate, joint box+ball page score bounds, universal Euclidean error certificates, and Step-0 zero-init nonlinear terminal fusion:

| Lean theorem | Statement and scope |
|---|---|
| `Chord.visibleDenseZ_ge_null`, `Chord.unit_norm_sqrt64_collapse_v66`, `Chord.learned_inv_temp_concentration_with_null` | Strictly positive null-augmented semantic denominator (`Z ≥ u > 0`), `1/√64` score-concentration collapse on unit keys, and sharp `≥ 9/10` concentration via learned inverse temperature `τ` with null gate. |
| `Chord.page_score_in_interval`, `Chord.page_weighted_jensen_exp`, `Chord.paged_euclidean_error_cert`, `Chord.informative_certificate_lt`, `Chord.concretePagedRetrieval_cert` | Soundness of joint box+ball score interval `[l_c, h_c]`, weighted Jensen lower bound `Z_lb ≤ Z_dense`, universal Euclidean certificate `‖y_paged − y_dense‖₂ ≤ min(2M, 2M · E_tail / Z_lb)`, strict informativeness threshold, and deterministic top-page concrete specialization. |
| `Chord.terminalFusedLogits_zero_fusion`, `Chord.multi_read_nonlinear_separation_witness`, `Chord.strong_missed_grounding_separation_witness` | Exact `v6.5` logit equivalence at Step-0 zero-init fusion, multi-read nonlinear expressivity separation over linear readout, and concrete missed-grounding separation witness. |

## [Chord/MultimodalAndSemanticV66.lean](../Chord/MultimodalAndSemanticV66.lean) (127 theorems)

Formalizes decoupled multimodal schedules (`ValidSchedule`), completed-event/document causality, protected Delta instruction heads over arbitrary media spans, pre-truncation typed 3-order GPU suffix routing, frozen lexical erasure clocks, end-to-end multimodal `[0, 0]` `BitVec 64` reversibility, and `Clos-3` Polar cubic Newton-Schulz dynamics:

| Lean theorem | Statement and scope |
|---|---|
| `Chord.docMaskedWindow_local`, `Chord.deltaRun_protected_span_exact`, `Chord.unprotected_delta_decay_trajectory_witness` | Exact completed-event & document locality (`0.0` cross-doc/future leak), exact `(a = 1, β = 0)` identity hold of protected Delta heads across arbitrary non-text media spans, and unprotected decay counterexample. |
| `Chord.typedGpuSuffixPlan_eq_spec`, `Chord.frozen_lex_clock_over_media_span`, `Chord.v66_full_prepared_multimodal_causal_and_reversible`, `Chord.v66_checked_prepared_multimodal_refinement` | Pre-truncation typed GPU suffix planner exactness over interleaved media spans, frozen lexical erasure clock (`log k = 0` on non-text tokens), end-to-end multi-head multimodal causality & `[0, 0]` `BitVec 64` reversibility, and checked int64 no-wraparound refinement. |
| `Chord.nsCubicScalar_iter_invariant`, `Chord.nsCubicMat_frobNorm_iter_contractive`, `Chord.clos3_polar_block_update_and_composition`, `Chord.clos3_polar_persistent_leg_savings` | Cubic Newton-Schulz `[0, 1]` singular-value monotonicity, Frobenius-normalized matrix contraction, 3-stage Clos-3 block update Lipschitz composition, and exact `257/512` (`49.8046875%`) persistent leg-moment state savings. |

## [Chord/OptimizationAndPagingBoundsV66.lean](../Chord/OptimizationAndPagingBoundsV66.lean) (37 theorems)

Formalizes key-clustering dense invariance, FP32 centroid-rounding-safe Jensen bounds, the sharp `arcsinh(1)` informative-certificate threshold, quadratic Polar overshoot vs RMS-trust descent, and 3-stage Clos-3 operator contraction:

| Lean theorem | Statement and scope |
|---|---|
| `Chord.visibleDenseRetrieval_permits_invariant`, `Chord.page_centroid_unique_minimizer`, `Chord.page_weighted_jensen_exp_approx`, `Chord.sharpTailFactor_lt_one_iff_lt_log_one_add_sqrt_two`, `Chord.paged_cert_strictly_informative_sharp`, `Chord.paged_zero_radius_exact` | Exact invariance of dense retrieval under key-space page clustering, unique centroid variance minimizer, rounding-safe Jensen bound, sharp `arcsinh(1) = log(1 + √2) ≈ 0.8814` informative-certificate boundary, and zero-radius exact equality. |
| `Chord.nsCubicMat_frobSq_le_dim`, `Chord.polarQuadBound_unique_minimizer`, `Chord.polar_constant_step_quadratic_overshoot_witness`, `Chord.polarStepScale_saturated_descent`, `Chord.rmsTrustPolar_saturated_trajectory`, `Chord.clos3_rmsTrust_three_stage_bound` | Cubic NS Frobenius energy bound `≤ k`, optimal quadratic step & constant-step overshoot witness, implementation-faithful RMS-trust `polarStepScale` conditional descent, exact-real exponential upper envelope, and 3-stage Clos-3 operator contraction. |

## [Chord/ATGVisionAndUnifiedOptV67.lean](../Chord/ATGVisionAndUnifiedOptV67.lean) (314 theorems — Parts I–V.4)

Formalizes the complete `Chord v6.7` mathematical foundation across **Parts I–V.4** (`13,540` lines): Geometry-Aware Training & low-rank first-order page moments, linear `O(P)` `ChordVisionStemV67` (`NormalizedBiExpScan2D` + 3-tier `V8 → V7` visual memory), 100% AdamW-free unified ATG dual-norm optimization (`ChordATGOptim` `O6`), Part V width-scaled NS (`Clos-3` semantic head, `BlockPolar`, Cadence-`K`), and Part V.4 box-bounded `RMSNorm` FP16/Q30 safety:

| Lean theorem | Statement and scope |
|---|---|
| `Chord.compactnessLoss_nonneg`, `Chord.compactnessLoss_trivial_collapse_witness`, `Chord.exp_firstOrder_remainder_bounds`, `Chord.page_firstOrderApprox_sharp_cosh_cert`, `Chord.page_firstOrderApprox_sharp_cosh_attains`, `Chord.firstOrderRem_lt_sharpTailFactor_on_unit` | **Part I:** Nonnegative GAT compactness loss (`L_compact`) & collapse witness, sharp `O(Δ²)` `cosh(Δ) − 1` first-order page approximation certificate (`V_p + τ C_p q`) with exact attainment and strict dominance over zero-order `sinh(Δ)` on `(0, 1]`. |
| `Chord.exact_lookup_requires_rank`, `Chord.grid_diameter_exact`, `Chord.axial_directed_edges_exact`, `Chord.normBiLine_inverse_exact`, `Chord.axial2D_inverse_exact`, `Chord.axial2D_bibo_exact`, `Chord.vision_work_linear_bound`, `Chord.vision_rail_gain_initial_pack`, `Chord.vision_checked_stack_refinement`, `Chord.crossTierRetrieval_full_exact` | **Part II:** Positive-kernel rank lower bound, exact 2D lattice diameter & communication edges, exact tridiagonal inverse and uniform BIBO bound of `NormalizedBiExpScan2D`, `O(P)` linear vision work (`172,032` vs `536,576` params), `[-0.04, 0.04]` `rail_norm` Q30 headroom, and 3-tier `V8 → V7` exact cross-tier retrieval. |
| `Chord.rect_spectral_nuclear_duality`, `Chord.rms_operator_eq_scaled_spectral`, `Chord.block_max_spectral_dual`, `Chord.head_row_logit_dual`, `Chord.tied_embedding_head_intersection`, `Chord.rectNS_cubic_transpose_equiv`, `Chord.rectNS_cubic_iter_contractive`, `Chord.rectNS_quintic_invariant`, `Chord.scalar_softSign_regularized_optimal`, `Chord.guarded_atg_optimizer_end_to_end_stationarity`, `Chord.atg_half_adam_exact`, `Chord.v67_chart_momentum_bytes_witness` | **Part III:** Unified 4-geometry ATG dual-norm optimality (`clos3_block`, `rect_matrix`, `vocab/head/tied/pos_row`, `filter_dw`/`scalar_softsign`), auto-oriented rectangular cubic & monotone-quintic Newton-Schulz contraction, zero-slack alignment safeguard `atgGuardedGroupStep` end-to-end stationarity, and exact `4N` O6 state witness (`5,458,224 B` vs `10,916,448 B` AdamW). |
| `Chord.lowRank_storage_crossover_iff`, `Chord.lowRank_page_storage_64x64_witness`, `Chord.page_lowRank_exact_when_rank_ge_card_sub_one`, `Chord.page_lowRank_svd_factors_exist`, `Chord.paged_lowRankFirstOrder_retrieval_cert`, `Chord.lowRank_truncation_term_sharp_witness` | **Part IV:** Exact page moment storage crossover (`r < m·d_K·d_V / (d_K + d_V)`), concrete `64×64, m=16` witnesses (`512` / `1,024` vs `4,096` scalars = `0.314×` / `0.564×` raw KV), truncated SVD `1/√(r+1)` Eckart–Young tail decay, certified low-rank multi-page retrieval, and sharp truncation witness. |
| `Chord.v67_clos3_semantic_head_scale_witness`, `Chord.blockwise_nuclear_l2_polar_optimal`, `Chord.blockwise_ns_flops_scale_witness`, `Chord.cadence_off_fallback_zero_ns`, `Chord.cadence_guarded_atg_stationarity`, `Chord.cadence_exec_amortized_ns_work` | **Part V.1–V.3:** Width-scaled `Clos-3` semantic head (`90,888` vs `459,528` @ `d=256`, `79.2× → 669.5×` NS FLOPs speedup), optimal `B×B` blockwise nuclear-`ℓ₂` polar updates, and Cadence-`K` amortized NS with zero-NS Frobenius off-cadence descent & end-to-end stationarity. |
| `Chord.unbounded_softSign_linear_divergence`, `Chord.unbounded_rmsNorm_swiglu_overflows_fp16_and_q30`, `Chord.unbounded_rmsNorm_swigluOut_q30_guard_violation`, `Chord.box_softSign_rmsNorm_l2_bound`, `Chord.box_rmsNorm_swiglu_fp16_q30_safe`, `Chord.v67_box_rmsNorm_fp16_q30_witness`, `Chord.v67_box_rmsNorm_nonvacuous_instantiation` | **Part V.4 (Exact-Real `ℝ` Scope):** Proves unbounded `scalar_softsign` on `RMSNorm` gains diverges linearly (`γ_T ≥ γ_0 + c·T`), driving both SwiGLU hidden product and projected `swigluOut` strictly past binary16 RNE overflow (`65,520`) and violating `checkedRoundQ30`'s `2^62` guard; conversely proves box-projected `[-B_norm, +B_norm]` (`B_norm = 4`) keeps `‖RMSNorm_γ(x)‖₂ ≤ B_norm √d` for all `T`, certifying exact-real FP16-range (`< 65,504`), Q30-guard safety, and explicit `1/2`-ULP Q30 accuracy at `0` extra persistent optimizer bytes (`4N` unchanged). |

## [Chord/SemanticScalingAndCertsV67.lean](../Chord/SemanticScalingAndCertsV67.lean) (70 theorems — Parts VI.1–VI.4)

Formalizes sub-quadratic semantic training complexity, direct query-ball multi-hop retrieval composition, exact terminal-fusion `Top-1` / cross-entropy / sharp `2·tanh(ε/2)` Softmax-TV certificates, and §VI.4 secant-enhanced exponential page moments with remote-tail omission:

| Lean theorem | Statement and scope |
|---|---|
| `Chord.spherical_cone_pointwise_centroid_iff`, `Chord.temporal_cancellation_vs_cone_witness`, `Chord.causal_prefix_cone_recurrence`, `Chord.paged1Level_sqrt_complexity`, `Chord.subquad_semantic_train_complexity` | **Part VI.1:** Exact spherical-cone centroid characterization, temporal cancellation witness, causal prefix cone recurrence, `O(N√N)` 1-level paged complexity, and sub-quadratic semantic training complexity bounds. |
| `Chord.queryBall_retrieval_cert`, `Chord.queryBallPagedRetrieval_fullOpen_eq`, `Chord.multiHop_queryBall_composition`, `Chord.multiHop_queryBall_fullOpen_exact` | **Part VI.2:** Direct query-ball-to-score-radius retrieval certificate (`R_eff`), full-open exactness, and inductive `H`-hop query-ball composition. |
| `Chord.pulledBack_fusion_logit_pair_cert`, `Chord.output_logit_top1_preserved`, `Chord.output_logit_top1_preserved_linf`, `Chord.softmax_l1_le_two_tanh_half`, `Chord.softmax_l1_tanh_sharp_witness`, `Chord.output_logit_ce_and_softmax_tv_cert` | **Part VI.3:** Exact pullback of semantic retrieval perturbations through the nonlinear fusion MLP & vocab head, certified `Top-1` argmax preservation, sharp `‖softmax(z̃) − softmax(z)‖₁ ≤ 2·tanh(ε/2)` with exact attainment witness, and cross-entropy / Softmax-TV certificates. |
| `Chord.exp2_softmax_exact`, `Chord.exp_le_secantChord`, `Chord.secant_factor_lt_one_and_cosh_sub_one`, `Chord.page_secantApprox_cert`, `Chord.pagedSecantTail_le_coshTail`, `Chord.paged_secantLowRank_retrieval_cert`, `Chord.paged_tangentLowRank_secant_cert`, `Chord.paged_remoteTail_omission_cert`, `Chord.paged_remoteTail_omission_openedOnly_cert` | **Part VI.4:** Exact base-2 Flash softmax identity, secant exponential chord inequality `1 − sech(Δ) < min(1, cosh(Δ) − 1)` strictly dominating the tangent bound for all `Δ > 0`, certified low-rank secant retrieval, and certified remote-tail page omission. |

## [Chord/InferenceComplexityV67.lean](../Chord/InferenceComplexityV67.lean) (70 theorems — Part VII)

Formalizes bit-exact streaming prefill-then-decode equivalence across every `Chord v6.7` component, box-free ball-only secant retrieval (`640` vs `768` MACs/page), unit-prior self-contained reopening `Top-1` certification, and universal `L ≥ 256` cache-memory, HBM-traffic, and decode-MAC crossover theorems:

| Lean theorem | Statement and scope |
|---|---|
| `Chord.convBuf_prefill_then_decode_exact`, `Chord.windowRing_prefill_then_decode_exact`, `Chord.deltaDecode_prefill_then_decode_exact`, `Chord.suffixPtr_prefill_then_decode_exact`, `Chord.boundedPtrReplay_exact_of_no_collision`, `Chord.encodedUnigramTable_exact_last2Spec`, `Chord.typedSuffixPtr_prefill_then_decode_exact`, `Chord.chordBackbone_prefill_then_decode_docConv_exact` | Exact streaming prefill-then-decode equivalence for doc-masked short convolutions, sliding-window ring buffers, segmented Delta recurrences, unbounded / fixed-capacity bounded / finite-horizon encoded / document-aware multimodal typed suffix pointers, and the composed `Chord v6.7` backbone. |
| `Chord.streamingPage_partition_exact`, `Chord.streaming_secant_lazy_top1_preserved`, `Chord.ballSecant_indep_of_box`, `Chord.paged_ballSecantLowRank_retrieval_cert`, `Chord.streaming_ballSecant_lazy_top1_preserved`, `Chord.streaming_secant_unitPrior_top1_preserved`, `Chord.streaming_ballSecant_unitPrior_top1_preserved` | Exact streaming page partitioning, lazy secant `Top-1` preservation, box-free ball-only symmetric secant retrieval (`640` vs `768` MACs/page), and self-contained unit-prior reopening `Top-1` preservation. |
| `Chord.chordBackbone_beats_denseKV_crossover`, `Chord.chordSummaryOnlyCache_beats_denseKV_crossover`, `Chord.chordCertifiedResidentCache_beats_denseKV_crossover`, `Chord.refChordSummaryOnly_beats_denseKV_crossover`, `Chord.refChordCertifiedResident_beats_denseKV_crossover`, `Chord.chordDecodeHBM_beats_dense_crossover`, `Chord.chordDecodeMacs_beats_dense_crossover`, `Chord.certified_unitPrior_decode_step_cost_bridge`, `Chord.inference_crossover_all_L_ge_256`, `Chord.inference_ref_impl_crossover_theorem`, `Chord.inference_exact_pointer_short_context_inversion_witness` | Exact `O(1)` backbone, summary-only, and certified-resident cache crossovers vs Dense KV (both analytical and reference-implementation `inference_chord_v67.py` `bounded_o1` models), HBM bandwidth & decode MAC crossovers, formal execution-to-cost bridge, universal `L ≥ 256` crossover theorems, and honest short-context exact-pointer inversion witness. |

## Verification

From the repository root, with Lean 4.34.1 on the path, run

```bash
lake build --wfail
lake lint
lake test
lake env lean --trust=0 -DwarningAsError=true Chord.lean
lake env leanchecker Chord
python3 -B -Werror scripts/check_readme_markdown.py README.md
python3 -B -Werror scripts/check_license_headers.py
```

The [audit driver](../scripts/Audit.lean) and `leanchecker` check source hygiene, imports, and transitive dependencies across all 21 modules (`5,487` declarations) at trust level zero. The allowed foundational dependencies are `propext`, `Classical.choice`, and `Quot.sound`.
