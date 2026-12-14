# Chord v5-MoE on a mixed-vendor rig

**Retrieval survives. The mixture CE gain is small and uncertain. The largest fitting model in this sweep is 30B.** A separate clock can skip idle work while matching an eager event-clock implementation. Applying ordinary dense v5-Opt on zero gradients gives a different trajectory.

|Question|Result|
|---|---|
|Fixed-ID MO, 32 fits|32/32 reached J, **31/32** still passed on final validation. Both fresh lengths passed 32/32. Recall 7,680/7,680.|
|Semantic MO, eight fits|All 1,728 alias and 576 homonym answers correct, including 220 older conflicts. All eight learned addresses correct in every fit. Layout 3 only.|
|Mixture, six held-out seeds|MO beat active-size dense on short CE in 5/6 pairs and long CE in 3/6. All Chord arms had perfect fresh recall. No strong evidence of grammar specialization.|
|Peak and horizon cost on held-out mixture|MO used 13,396 slots versus 9,396 for active-size dense, 13,236 for total-size dense and 87,104 for TA. MO spent 1.55% more arithmetic than DO and 47.64% less than WO.|
|Reconstruction|All 192 trained Chord endpoints passed the dyadic inequality. Largest actual Frobenius discrepancy across arms was 1.22047 × 10⁻¹⁴. MO's largest δ was 4.722 × 10⁻¹⁴.|
|Hardware|At 30B, 32K, 24 GB/s and 35% utilization, M gives 2,845 tokens/s at the roof or 945 in the serialized model. Even the roof implies about 407 days for 100B tokens. No GPU timing evidence.|
|Reproducibility|Seven commands, two passes each, exact byte comparisons. The frozen plan hash is `1c3b9fccec397569ee2f10927c26bb4ad12fd9faf56256a4ac1bffc3794edb47`.|

**MO** is Chord MoE with event-clock v5-Opt. **MA** swaps in AdamW. **DO/DA** are active-size dense Chord with v5-Opt/AdamW. **WO** is total-size dense Chord with v5-Opt. **TA** is Transformer MoE with AdamW. The hardware comparisons use the separate labels M, D and T.

## Failures and scope

* **Final validation J missed on V=32 cosine, seed 4099.** MO first reached J at step 48 and finished with context accuracy .34375 below .35 despite CE 1.68158, recall 1 and theme accuracy .6. The joint claim depends on scoring time. The controls missed 13 additional gates across the three endpoint batches. MA failed four times, DO once and DA eight times. [All failed gates](#all-failed-fixed-id-endpoint-gates) and [every paired regression](#losses-against-each-control) are listed below.
* **More capacity did not consistently preserve CE or time to goal.** MO lost short/long CE to DO on 19/32 and 20/32 fixed pairs and 6/8 and 3/8 semantic pairs. Against MA the losses were 7/32 and 3/32 fixed, 0/8 and 1/8 semantic. MO spent more goal work, full work and slots than DO on every paired case, including all eight mixture runs. The extra costs include per-expert optimization even where per-token network arithmetic is identical.
* **Mixture CE differences are fragile.** Held-out MO versus DO was 1.476360 versus 1.484444 at 64 and 1.197162 versus 1.199864 at 128. Including development seeds reverses the long mean. WO scored 1.193626 on held-out long. Five of eight all-seed long pairs lost against each dense v5-Opt control. TA missed both sampled targets in all eight runs. Its missing pointer and unequal parameter count limit interpretation. There are six independent held-out initializations, correlated schedules, three pilot rates per case, 22/25 boundary winners and no natural-language, throughput or scale-quality validation.
* **Sparse selection barely reduced optimizer visits here.** On held-out mixture, 36,644/36,864 layer-expert opportunities were visited. MO domain purity improved over the sample-majority baseline by at most .025. MO had unused pairs in seven fresh fixed-ID batches, including two dead pairs at both lengths for V=32 flat 15013. The E=16 pilot had eight dead pairs. Selection jumps at ties. The derivative witnesses deliberately stay inside smooth cells.
* **Idle-step semantics matter.** On the clock witness the maximum ordinary dense versus event weight discrepancy reached .527 after rounding. Matching full dense moments requires additional catch-up work. Clock metadata, router arithmetic and full gradient buffers remain. Real-valued algebraic inversion does not imply binary64 bitwise inversion, much less FP16 agreement.
* **Host RAM blocks the frontier cases.** At 80B the master and first moment alone need 640 GB. The modeled 80B, 120B and 235B M schedules need about 676, 1,069 and 2,222 GB of host RAM respectively. Dense 30B already fails per-3090 capacity in this placement. Transformer 30B requires the 512 GB host. No throughput claim is made for OOM configurations.
* **The shared uplink dominates short batches.** All fitting M cases at 4K are PCIe-bound across all four rate/utilization combinations. At 12 GB/s and 60%, 1B and 7B M have no finite overlap threshold. At 30B the 4K Gen4 roof is only 520 tokens/s. Remote tokens always traverse RAM. Even perfectly balanced expert loads can require a full model's gradients and refreshed weights per step. The [rig model](#rig-model-and-execution-plan) assumes favorable packing and grouping, omits stalls, and cannot establish physically achieved tokens/s.

[Contract](#experimental-contract) · [Architecture](#architecture-and-inversion) · [Clock](#event-clock) · [Budgets](#matched-budgets-and-losses) · [Mixture](#mixture-results) · [Preservation](#preservation-results) · [Routing](#routing-health) · [Numerics](#counting-convention-and-checks) · [Placement](#exact-shapes-and-placement) · [Rates](#overlap-and-rate-grid) · [Verification](#verification-transcript)

## Experimental contract

All claims below concern this [standalone binary64 benchmark](chord_v5_moe_benchmark.py) or the explicitly priced scenarios. No accelerator code ran. The synthetic languages and arithmetic kernels derive from [v5-Arch revision 3](../v5_arch/report.md) and its [implementation](../v5_arch/chord_v5_arch_benchmark.py). v5-Opt retains the row and column groups of the [optimizer reference](../v5_opt/chord_v5_opt_benchmark.py) with revision 3's rates and damping. All toy models use four layers, width 16, one 64-prediction sequence per update and all-token next-token cross entropy in nats. There are no domain inputs, trainable lag entries or explicit positions in Chord.

|Arm|G or feed-forward sublayer|Optimizer|
|---|---|---|
|MO|Shared + 2 of 8|v5-Opt with routed event clocks|
|MA|Shared + 2 of 8|Dense-state AdamW including zero gradients|
|DO|Shared + 2 always on|v5-Opt|
|DA|Shared + 2 always on|AdamW|
|WO|Shared + 8 always on|v5-Opt|
|TA|Causal Transformer, shared + 2 of 8|AdamW|

Dense Chord here increases G to match the indicated budget. A single original G would be too small. DO and DA reduce eight nonlinear router features into two logits by alternating sums. WO uses eight individual logits. Every dense block participates in every prediction. This is a continuously gated dense Monarch network. It controls for weighted mixing, with a different inductive bias from an unstructured MLP. TA uses two 8-wide causal attention heads with four relative-distance buckets, pre-RMSNorm, residuals, full-width shuffled 4 × 4 block legs, a full embedding and full output projection. Its activated width and lack of a pointer are confounds. TA is a structural baseline, outside the Chord parameter match. Toy TA stores triangular probabilities and replays its feed-forward sublayer. The production model below prices a stronger streamed, checkpointed Transformer.

### Splits and targets

* Only seed 303 chooses rates. Predictions on a fixed pilot batch from 30000 are averaged at steps 12 and 24 on six examples for fixed IDs, 8 and 16 on four for semantic, 16 and 32 on six for the mixture. Training seeds are 20000 plus step. The minimum mean CE wins separately per arm and schedule, with smaller rate breaking a tie. Boundary winners indicate limited search. No confirmation point changed a rate or horizon.
* Pre-registered development seeds 17 and 1001 and held-out seeds 2027, 4099, 6007, 8191, 15013 and 17389 have offsets 10000, 40000, 70000, 100000, 130000, 160000, 250000 and 280000. The last two are virgin for this track. The older study already used those numbers. The lock verifies distinct first 64 IDs across every pilot, training and evaluation example within each language. Reuse across arms and schedules is intentional. Treat each seed as one paired unit.
* Add the step number for training. Validate on eight examples at offset +5000 every 16 updates. Short evaluation uses 24 fresh examples at +6000, long evaluation six at +7000, extended to twelve for the mixture. Semantic uses +160000 and +180000 with 24 and twelve examples. Short/long means 64/128 predictions. Work stops at the first sampled hit for time-to-target. A miss is right-censored. Horizon work includes optimization and excludes initialization, validation, probes and audit instrumentation.
* V=16 and 32 use 192 updates with flat or cosine multiplier $(1+\cos(\pi(t-1)/191))/2$. Shuffle eight writes, fill the middle, reshuffle eight queries. V=16 uses uniform values, two themes and repeated filler. V=32 uses Zipfian values and fillers, four themes and a length-dependent transition. J requires CE ≤1.03/2.0, perfect recall, context accuracy ≥.70/.35 and theme accuracy ≥.75/.50 respectively. Context indexes 16 through N−17. The secondary CE-only goals are 1.22/1.8. We also score J separately at both fresh endpoints.
* V=24 uses layout 3, 128 steps and multiplier $\min(1,(129-t)/32)$. Six aliases and two context-dependent homonyms are queried after ten records. Score the older conflicting cases separately when the latest value differs. The validation goal requires perfect alias, homonym and conflict answers. We separately check the six alias and two homonym winning addresses. The CE-only cutoff is 1.3. One permutation limits generalization.
* Mixture uses 192 flat updates. A latent $d$ is uniform on 0 through 7 per example. Eight shuffled keys get values $8+((d+r)\bmod 8)$ for $r$ drawn uniformly from the multiset $(0,0,0,1,3)$. Start $s$ uniform on 0 through 7. Emit $16+s$ then $24+((3s+d)\bmod 8)$, advance $s$ by a uniformly drawn member of $(1,1,3,5)$ modulo 8, repeat and truncate the filler to N−31 tokens. Reshuffle the eight pairs. All grammars share symbols. A transition can reveal the grammar and a repeated token can expose its successor, so this task rewards the pointer too. The generator passes only token sequences into training. Domain tags feed the evaluation histogram exclusively. The goal combines CE ≤2.0 and perfect recall. We also score CE ≤2.0 alone. A low threshold can saturate before endpoint differences emerge.

## Architecture and inversion

Write $m=BN$, $d=16$, $h=d/2=8$, $s=h/2$, $L=4$, $\alpha=1/L$. Each layer maps

$$
u'=u+\alpha F(v),\qquad v'=v+\alpha\left(G_s(u')+\sum_{e\in I(u')}p_e E_e(u')\right).
$$

F concatenates four parallel prefix lanes with four strictly causal successor lanes. Its two linear shuffled block legs have block sizes 4 then 2. For each scan lane $\rho=\sigma(.4\theta+\xi)$, $z_{-1}=0$ and $z_i=\rho z_{i-1}+2(1-\rho)\tanh(\lambda)v_i$. Training phases cycle 0, +.4, −.4 starting at step 1. Replay uses the same phase. Evaluation uses zero. Initial time constants are log-spaced from 1.25 to 20, with $\theta=\mathrm{logit}(\exp(-1/\tau))/.4$ and $\lambda=1$. The absolute impulse sum through length N is bounded by $2|\tanh\lambda|(1-\rho^N)\le2$. This bounds the scan, without a contractivity claim for learned legs or the whole stack. Local trees have at most 32 rows, tiles at most 16. Prefix endpoints are recycled for the transposed suffix computation.

The fixed reader checks the latest equal token and uses its successor only if strictly earlier than the query. Read and write parameters gate that source with a sigmoid. The logit for its token gets an additive $6b_x$ with zero-initialized boost. Semantic S=1 picks the first maximum in each of two address digits of radices 4 and 6. It installs the successor at $i-1$ of the ID at $i-2$, keeps two positions per cell, probes one cell and mixes the two using a softmax of four-wide query/key context dot products. Non-BOS context keys start at three times their corresponding query. A singleton gets weight one. The pointer adds $4b_{x,k}$ times the slot mass for occupancy class k. After scoring, training adds $-.3/m\sum_i\log(.01+q_i)$, where $q_i$ sums digit-softmax products at multiplier 2 times slot weights for all live matching successor IDs. This auxiliary credit is for the semantic controller only. Labels cannot enter a forward shear. Both readers reuse one plan across layers. The hybrid bank uses three common and two rotating write/read coordinates, a tied rank-two token code, distinct projections and final RMS normalization. The common write lanes enter the scan. The common reads use the other rail.

Each shared and routed block applies two shuffled legs then tanh. The trainable router computes $a_e=\tanh(W_e u')$. Select the largest K values of $a_e+b_e$ with lower ID first on ties. Apply stabilized softmax to the **unbiased** selected logits. After the reverse pass change each selection bias by .002 times the sign of $mK-Ec_e$ from that layer's load. Initial offsets are .000137 times the one-based expert index. This uses the selection-only feedback idea of [DeepSeek-V3](https://arxiv.org/abs/2412.19437) with this experiment's activations, step and objective. No expert capacity cap or dropped routes. The VJP of a winning logit is $p_e(d_e-\sum_j p_jd_j)$ with $d_e$ the output cotangent dotted with expert e. Losing logits get zero, then the tanh derivative applies. A tie crossing the selection cutoff generally has a jump, so a finite derivative there cannot be certified. Hard semantic digit switches have the analogous restriction.

### What 2.0t proves

For fixed weights, IDs, offsets and phase, first subtract $\alpha G_{\rm MoE}(u')$ from $v'$, then subtract $\alpha F(v)$ from $u'$. The intact first rail suffices to repeat selection and mixing. The inverse is algebraic, even at a deterministic tie. On smooth cells the triangular Jacobians have unit determinant. With $t=md$ scalar slots, the two primal rails together use t and their two cotangents another t at reverse boundaries. The forward boundary has just t. The loop asserts the live size after every layer. No selected indices, probabilities or expert activations cross layers for the VJP. Local workspace grows with E and K. Tokens, read plans, per-step load counters, optimizer state, gradients, phase and workspace are additional allocations. An audit may copy traces explicitly. **2.0t is a boundary identity, not total peak memory or bitwise inversion.** Rounding at any deeper layer can change an earlier top-K decision near a tie. Keeping placement fixed removes one source of disagreement. It cannot ensure agreement by itself.

For the identity test, embed each basis vector of four tokens × 16 coordinates with IDs 0,1,0,1. Run the real body and backward with fixed endpoints and verify all selected sets in both directions. Match each forward increment a to its inverse recomputation b. For the corresponding post-write values x and y, add $|a-b|+\mathrm{ulp}(x)+\mathrm{ulp}(y)$ into $B_T$. This bounds the change in coordinate error by the triangle inequality for two rounded additions. Starting at identical final buffers, summing over writes bounds the entrywise sum and hence the Frobenius error at each boundary. Every operand is converted to an integer in units $2^{-1074}$ before subtraction. The benchmark checks each squared Frobenius error as an integer against the exact squared bound and emits the full dyadic as a hexadecimal mantissa and binary exponent.

Let $\delta=\mathrm{up}(B_T)/8$ where up rounds toward positive infinity. A rank-q recovered table has squared error at least $64-q$ on its nullspace, so $\delta<1/8$ certifies rank 64. With $x=\delta^2$, $\ell=2\sum_{j=1,3,\dots,41}1/(j3^j)<\ln2$ gives the rational bound $-\log_2(1-x)\le x/((1-x)\ell)$ before upward conversion. Interpreting this as a deficit from six bits requires the reference's unit-separation and spectral-flat comparison assumptions. It measures a probe, without a claim of recovered task information or low-precision stability.

## Event clock

For each row of the first leg and column of the second inside its block, v5-Opt stores a first moment per coefficient and a second moment per group. The five hybrid matrices group by row. Remaining scalars, including the router, have individual variances. At age j, group width k and gradient g, use

$$
m_j=.9m_{j-1}+g,\quad v_j=.999v_{j-1}+\sum g^2,\quad
w^+=(1-.01\eta)w-\frac{\eta s}{4}\frac{g+.3m_j/(1-.9^j)}
{\sqrt{(.001/(1-.999^j)+D_j)v_j/k}+10^{-8}} .
$$

$D_j=.005+.000003j^2$ except zero on learned address, context and semantic boost. Role multipliers are .65/1.75 for F scan/route, .55 for G, 1 for scan and router, 4 for gates, 2 for fixed boost, 1.5/1/1 for write/read/code, .75/.8 for output/input projections and .85/1.5/1.5/1.6 for address/query/key/semantic boost. AdamW uses .9 and .999 with bias corrections and the same .01 decoupled decay.

At global update t only routed MO legs use local visit age. If the last event was at r, the first use materializes all idle decays through **t−1**, before evaluating the expert. The factor is $(1-.01\eta)^{t-r-1}$ for flat rates or $P_{t-1}/P_r$ for $P_j=\prod_{i=1}^j(1-.01\eta_i)$. The current update includes its own decay exactly once. Store last step, visit count and prefix snapshot. Moments freeze when idle. Other paths use global age. Evaluation makes a read-only logically decayed copy. Real arithmetic gives the same product by induction. Floating-point powering and division change the rounding order. A production prefix would need rescaling before underflow on long runs.

**Limits of the equivalence.** Ordinary v5-Opt with $g=0$ still scales both moments and applies a nonzero momentum correction whenever the first moment and rate are nonzero. Even one idle step disproves decay-only equivalence to that rule. The audit includes a deferred full replay that matches every ordinary zero-gradient step bit for bit, at work proportional to the skipped gap. The trained sparse implementation targets eager **event** semantics. It makes zero optimizer writes or floating-point updates to untouched experts. The per-token selection has K winners, while the number of distinct updated experts per layer per step is at most $\min(E,mK)$. Router, bias control and dense gradient-buffer initialization still scale with E. This benchmark allocates a full gradient workspace each step. It demonstrates no end-to-end O(K) memory or execution bound.
### How much idle work was actually saved?

For a routed pair of legs there are 48 coefficients, 48 first moments and 16 second moments. With event clocks a visit updates those 112 model and moment entries, plus three clock fields. In the isolated flat test, 1,152 idle events would cost 55,296 coefficient multiplications and writes under eager event decay. The 227 deferred catches take 11,577 operations and 10,896 weight writes. This comparison excludes the shared prefix update. It is much more favorable than the trained mixture's nearly complete expert coverage.

In the mixture the 192-step, eight-seed run offered 49,152 expert visits. MO performed 48,846. It avoided 306 eager idle decays but needed 199 deferred catches. Relative to eager event decay, the saved 14,688 multiplications exceed the 10,149 catch operations by only 4,539, before the three global prefix operations per update. This is different from the number of full dense moment updates avoided, which depends on whether one accepts a different optimizer. On the same task the 16,640 stored attention probabilities in TA at N=64, across all four layers, would grow to 66,048 at N=128. MO has zero attention-probability tape. TA has 20,544 moment slots versus 4,260 for MO, partly due to its larger parameter budget.

## Matched budgets and losses

A slot is one tensor element. State counts moments alone. MO also stores event metadata, and all sparse arms keep selection biases and loads. Network is the range of exact full-run forward, replay and VJP totals over eight seeds. Peak slots include the optimizer. Visits divide actual layer-expert events by the full horizon times 32. A visit on MA or TA does not imply lazy optimization.

|Case|Arm|Active|Total|State|Peak|Network min|Network max|Visits|
|---|---|---|---|---|---|---|---|---|
|16 flat|MO|1456|2608|3732|12060|143210792|143225384|98.690%|
|16 flat|MA|1456|2608|5216|13448|143210792|143225384|97.489%|
|16 flat|DO|1456|1456|2196|8060|143210792|143225384|—|
|16 flat|DA|1456|1456|2912|8776|143210792|143225384|—|
|16 cos|MO|1456|2608|3732|12060|143210792|143225384|99.048%|
|16 cos|MA|1456|2608|5216|13448|143210792|143225384|97.693%|
|16 cos|DO|1456|1456|2196|8060|143210792|143225384|—|
|16 cos|DA|1456|1456|2912|8776|143210792|143225384|—|
|32 flat|MO|1792|2944|4260|13396|152935736|152958384|95.555%|
|32 flat|MA|1792|2944|5888|14928|152935736|152958384|94.574%|
|32 flat|DO|1792|1792|2724|9396|152935736|152958384|—|
|32 flat|DA|1792|1792|3584|10256|152935736|152958384|—|
|32 cos|MO|1792|2944|4260|13396|152935736|152958384|96.161%|
|32 cos|MA|1792|2944|5888|14928|152935736|152958384|95.990%|
|32 cos|DO|1792|1792|2724|9396|152935736|152958384|—|
|32 cos|DA|1792|1792|3584|10256|152935736|152958384|—|
|24 taper|MO|1892|3044|4532|14060|100938810|100992526|99.060%|
|24 taper|MA|1892|3044|6088|15520|100917039|100980075|97.455%|
|24 taper|DO|1892|1892|2996|10060|100931687|100976683|—|
|24 taper|DA|1892|1892|3784|10848|100890519|100993439|—|
|mix flat|MO|1792|2944|4260|13396|152939232|152948656|99.377%|
|mix flat|MA|1792|2944|5888|14928|152939232|152948656|96.320%|
|mix flat|DO|1792|1792|2724|9396|152939232|152948656|—|
|mix flat|WO|2944|2944|4260|13236|298035936|298045360|—|
|mix flat|TA|7200|10272|20544|87104|937058688|937058688|97.091%|

### Losses against each control

Each cell lists every seed where MO is worse than the comparator for that column. “All” includes the eight seeds. Miss against hit loses, two misses tie. A dash means no losses. Lower CE, fewer operations and fewer slots win. The following tables preserve actual values for every arm, including failures against the goal.

|Case|Against|CE64|CE128|Goal work|Full work|Peak|
|---|---|---|---|---|---|---|
|16 flat|MA|—|17389|2027|—|—|
|16 flat|DO|1001, 2027, 4099, 6007, 8191, 17389|17, 1001, 2027, 4099, 6007, 8191, 17389|All|All|All|
|16 flat|DA|—|—|17, 4099, 6007, 17389|All|All|
|16 cos|MA|2027, 6007, 15013, 17389|—|1001, 2027|—|—|
|16 cos|DO|2027, 4099, 6007, 8191, 17389|17, 4099, 15013, 17389|All|All|All|
|16 cos|DA|1001, 2027, 4099, 6007, 8191, 15013, 17389|—|2027, 4099, 6007, 8191, 17389|All|All|
|32 flat|MA|—|—|15013|—|—|
|32 flat|DO|17, 6007, 8191, 15013|2027, 8191, 17389|All|All|All|
|32 flat|DA|—|—|17, 1001, 4099, 6007, 8191, 15013|All|All|
|32 cos|MA|1001, 2027, 17389|2027, 4099|15013|—|—|
|32 cos|DO|17, 1001, 6007, 8191|1001, 2027, 4099, 6007, 8191, 17389|All|All|All|
|32 cos|DA|17, 1001, 8191, 15013, 17389|2027, 4099|17, 1001, 4099, 6007, 8191, 15013|All|All|
|24 taper|MA|—|8191|—|—|—|
|24 taper|DO|1001, 2027, 6007, 8191, 15013, 17389|4099, 6007, 15013|All|All|All|
|24 taper|DA|1001, 2027, 6007, 15013|1001, 8191|17, 1001, 2027, 4099, 6007, 8191, 15013|All|All|
|mix flat|MA|—|2027|17389|—|—|
|mix flat|DO|17, 2027|17, 1001, 4099, 6007, 8191|All|All|All|
|mix flat|WO|17|17, 1001, 2027, 6007, 8191|—|—|All|
|mix flat|TA|—|—|—|—|—|

## Mixture results

Dev, held and all are unweighted means across seeds. Hit work averages successes alone. A dash denotes no successes. Only Chord uses the causal pointer. TA has a much larger attention and optimizer budget and lacks that prior. Its retrieval deficit cannot be attributed to optimizer choice alone.

|Arm|Split|Fits|CE64|CE128|Recall64|Recall128|Hits|Mean hit ops|Mean full ops|Peak slots|
|---|---|---|---|---|---|---|---|---|---|---|
|MO|Dev|2|1.478018|1.160957|384/384|192/192|2|19915366.0|159380675.0|13396|
|MO|Held|6|1.476360|1.197162|1152/1152|576/576|6|26557180.5|159384781.5|13396|
|MO|All|8|1.476775|1.188111|1536/1536|768/768|8|24896726.9|159383754.9|13396|
|MA|Dev|2|1.581629|1.267660|384/384|192/192|2|26905564.0|161428672.0|14928|
|MA|Held|6|1.588484|1.292117|1152/1152|576/576|6|26905944.0|161429381.3|14928|
|MA|All|8|1.586770|1.286003|1536/1536|768/768|8|26905849.0|161429204.0|14928|
|DO|Dev|2|1.475190|1.141196|384/384|192/192|2|19618984.0|156947008.0|9396|
|DO|Held|6|1.484444|1.199864|1152/1152|576/576|6|26159253.3|156947717.3|9396|
|DO|All|8|1.482131|1.185197|1536/1536|768/768|8|24524186.0|156947540.0|9396|
|WO|Dev|2|1.487930|1.148682|384/384|192/192|2|38052136.0|304412224.0|13236|
|WO|Held|6|1.489587|1.193626|1152/1152|576/576|6|50736789.3|304412933.3|13236|
|WO|All|8|1.489173|1.182390|1536/1536|768/768|8|47565626.0|304412756.0|13236|
|TA|Dev|2|2.183150|2.177297|86/384|52/192|0|—|966649728.0|87104|
|TA|Held|6|2.150923|2.156610|279/1152|139/576|0|—|966649728.0|87104|
|TA|All|8|2.158980|2.161782|365/1536|191/768|0|—|966649728.0|87104|

### Paired differences on the six held-out mixture seeds

Positive differences mean MO used more work or had higher loss. The exact two-sided sign-flip calculation enumerates the 64 sign assignments of each paired mean under a symmetric zero-effect null. It is descriptive, without multiplicity adjustment. There are only six confirmations.

|Against|Δ64|Losses64|Tail64|Δ128|Losses128|Tail128|Full ops Δ|Peak ratio|
|---|---|---|---|---|---|---|---|---|
|MA|-0.1121240|0|2/64|-0.0949547|1|4/64|-1.27%|0.897|
|DO|-0.0080837|1|18/64|-0.0027021|3|56/64|1.55%|1.426|
|WO|-0.0132270|0|2/64|0.0035360|3|52/64|-47.64%|1.012|
|TA|-0.6745627|0|2/64|-0.9594478|0|2/64|-83.51%|0.154|

The held-out short CE improves against DO on five seeds. The long CE difference changes sign when the two development seeds are included. MO has larger total capacity, higher optimizer cost and higher peak than DO. WO spends more network work but achieves lower held-out long CE. These comparisons give weak evidence for an active-budget benefit and no universal capacity advantage.

### Single-seed mixture results

Hits are step / exact training operations. Goal means J on fixed IDs, perfect semantic answers on V=24 and CE plus recall on the mixture. CE hit uses the separate CE cutoff. A × marks failure of the goal at that endpoint, including final validation. Semantic recall columns give alias · homonym · older conflict. A conflict is a subset of homonyms.


|Case|Arm|Seed|Goal hit|CE hit|Full ops|Final val|CE64|CE128|Recall64|Recall128|
|---|---|---|---|---|---|---|---|---|---|---|
|mix flat|MO|17|16 / 13275789|16 / 13275789|159375427|1.47322200|1.48751926|1.13593734|192/192|96/96|
|mix flat|MO|1001|32 / 26554943|32 / 26554943|159385923|1.44301346|1.46851657|1.18597582|192/192|96/96|
|mix flat|MO|2027|32 / 26560303|32 / 26560303|159374439|1.52463511|1.50267810|1.19587233|192/192|96/96|
|mix flat|MO|4099|32 / 26564618|32 / 26564618|159397990|1.45195321|1.46706445|1.23189102|192/192|96/96|
|mix flat|MO|6007|32 / 26551204|32 / 26551204|159380888|1.48425911|1.45665305|1.27022129|192/192|96/96|
|mix flat|MO|8191|32 / 26554903|32 / 26554903|159377394|1.48039202|1.47545611|1.16148083|192/192|96/96|
|mix flat|MO|15013|32 / 26550891|32 / 26550891|159384303|1.47284290|1.47753301|1.14777476|192/192|96/96|
|mix flat|MO|17389|32 / 26561164|32 / 26561164|159393675|1.50255496|1.47877704|1.17573188|192/192|96/96|
|mix flat|MA|17|32 / 26905488|32 / 26905488|161430496|1.53517999|1.56225504|1.22720557|192/192|96/96|
|mix flat|MA|1001|32 / 26905640|32 / 26905640|161426848|1.59563412|1.60100213|1.30811406|192/192|96/96|
|mix flat|MA|2027|32 / 26904880|32 / 26904880|161425632|1.60718231|1.59105243|1.19447068|192/192|96/96|
|mix flat|MA|4099|48 / 40359600|48 / 40359600|161435056|1.57955999|1.55830804|1.40927221|192/192|96/96|
|mix flat|MA|6007|32 / 26908072|32 / 26908072|161429888|1.59179172|1.54579516|1.29919049|192/192|96/96|
|mix flat|MA|8191|32 / 26903968|32 / 26903968|161426088|1.62510887|1.63166553|1.30450148|192/192|96/96|
|mix flat|MA|15013|32 / 26906552|32 / 26906552|161430192|1.62145141|1.63340413|1.27629404|192/192|96/96|
|mix flat|MA|17389|16 / 13452592|16 / 13452592|161429432|1.57608263|1.57068055|1.26897166|192/192|96/96|
|mix flat|DO|17|16 / 13079272|16 / 13079272|156948832|1.46257032|1.47169424|1.11791212|192/192|96/96|
|mix flat|DO|1001|32 / 26158696|32 / 26158696|156945184|1.45592806|1.47868622|1.16447924|192/192|96/96|
|mix flat|DO|2027|32 / 26157936|32 / 26157936|156943968|1.50614209|1.48582258|1.26540385|192/192|96/96|
|mix flat|DO|4099|32 / 26160976|32 / 26160976|156953392|1.48429395|1.49806909|1.20115083|192/192|96/96|
|mix flat|DO|6007|32 / 26161128|32 / 26161128|156948224|1.47293769|1.46721612|1.20798346|192/192|96/96|
|mix flat|DO|8191|32 / 26157024|32 / 26157024|156944424|1.48497876|1.48332140|1.16128971|192/192|96/96|
|mix flat|DO|15013|32 / 26159608|32 / 26159608|156948528|1.46085957|1.48596316|1.15927999|192/192|96/96|
|mix flat|DO|17389|32 / 26158848|32 / 26158848|156947768|1.50538730|1.48627140|1.20407680|192/192|96/96|
|mix flat|WO|17|16 / 25368040|16 / 25368040|304414048|1.46389847|1.48528141|1.11797934|192/192|96/96|
|mix flat|WO|1001|32 / 50736232|32 / 50736232|304410400|1.46286703|1.49057859|1.17938563|192/192|96/96|
|mix flat|WO|2027|32 / 50735472|32 / 50735472|304409184|1.55497117|1.52869122|1.18606969|192/192|96/96|
|mix flat|WO|4099|32 / 50738512|32 / 50738512|304418608|1.48995029|1.49798845|1.23401252|192/192|96/96|
|mix flat|WO|6007|32 / 50738664|32 / 50738664|304413440|1.48394227|1.46732350|1.20897421|192/192|96/96|
|mix flat|WO|8191|32 / 50734560|32 / 50734560|304409640|1.48036383|1.47558647|1.15197424|192/192|96/96|
|mix flat|WO|15013|32 / 50737144|32 / 50737144|304413744|1.46666167|1.48266728|1.17528958|192/192|96/96|
|mix flat|WO|17389|32 / 50736384|32 / 50736384|304412984|1.51078975|1.48526712|1.20543568|192/192|96/96|
|mix flat|TA|17|miss|miss|966649728|2.12289446 ×|2.15381922 ×|2.16931321 ×|70/192|34/96|
|mix flat|TA|1001|miss|miss|966649728|2.18307351 ×|2.21247995 ×|2.18528130 ×|16/192|18/96|
|mix flat|TA|2027|miss|miss|966649728|2.13410188 ×|2.12242802 ×|1.97705532 ×|38/192|28/96|
|mix flat|TA|4099|miss|miss|966649728|2.08206983 ×|2.05296240 ×|2.01763287 ×|53/192|29/96|
|mix flat|TA|6007|miss|miss|966649728|2.21202899 ×|2.11607144 ×|2.18964471 ×|70/192|26/96|
|mix flat|TA|8191|miss|miss|966649728|2.16737732 ×|2.21091706 ×|2.25181109 ×|46/192|25/96|
|mix flat|TA|15013|miss|miss|966649728|2.18625908 ×|2.19487666 ×|2.20120441 ×|27/192|10/96|
|mix flat|TA|17389|miss|miss|966649728|2.26984236 ×|2.20828246 ×|2.30231030 ×|45/192|21/96|

## Preservation results

Hits count a pass on any sampled validation batch. End counts a pass on the final validation batch. Fresh goal counts score separate batches. Recall counts give successes / trials. On V=24 they correspond to alias · homonym · older conflict. CE columns are unweighted means over seeds.


|Case|Arm|Split|Fits|Hit|End|Goal64|Goal128|CE64|CE128|Recall64|Recall128|
|---|---|---|---|---|---|---|---|---|---|---|---|
|16 flat|MO|Dev|2|2|2|2|2|0.981807|0.801966|384/384|96/96|
|16 flat|MO|Held|6|6|6|6|6|0.981369|0.797089|1152/1152|288/288|
|16 flat|MA|Dev|2|2|2|2|1|0.999960|0.958283|384/384|96/96|
|16 flat|MA|Held|6|6|5|6|5|0.997267|0.845328|1152/1152|288/288|
|16 flat|DO|Dev|2|2|2|2|2|0.982122|0.793422|384/384|96/96|
|16 flat|DO|Held|6|6|6|6|6|0.979033|0.787705|1152/1152|288/288|
|16 flat|DA|Dev|2|2|2|2|0|0.991136|1.072455|384/384|96/96|
|16 flat|DA|Held|6|6|5|6|5|0.997336|0.887209|1152/1152|288/288|
|16 cos|MO|Dev|2|2|2|2|2|0.973191|0.820529|384/384|96/96|
|16 cos|MO|Held|6|6|6|6|6|0.976985|0.802246|1152/1152|288/288|
|16 cos|MA|Dev|2|2|2|2|2|0.976714|0.832174|384/384|96/96|
|16 cos|MA|Held|6|6|5|6|6|0.974412|0.833312|1152/1152|288/288|
|16 cos|DO|Dev|2|2|2|2|2|0.976047|0.790791|384/384|96/96|
|16 cos|DO|Held|6|6|5|6|6|0.974785|0.800782|1152/1152|288/288|
|16 cos|DA|Dev|2|2|2|2|2|0.973652|0.883324|384/384|96/96|
|16 cos|DA|Held|6|6|5|6|6|0.969242|0.863978|1152/1152|288/288|
|32 flat|MO|Dev|2|2|2|2|2|1.543253|1.558421|384/384|96/96|
|32 flat|MO|Held|6|6|6|6|6|1.594751|1.556916|1152/1152|288/288|
|32 flat|MA|Dev|2|2|2|2|2|1.643641|1.607055|384/384|96/96|
|32 flat|MA|Held|6|6|6|6|6|1.670486|1.691365|1152/1152|288/288|
|32 flat|DO|Dev|2|2|2|2|2|1.542446|1.563948|384/384|96/96|
|32 flat|DO|Held|6|6|6|6|6|1.593101|1.559900|1152/1152|288/288|
|32 flat|DA|Dev|2|2|2|2|2|1.623625|1.699893|384/384|96/96|
|32 flat|DA|Held|6|6|6|5|4|1.673188|1.704359|1152/1152|288/288|
|32 cos|MO|Dev|2|2|2|2|2|1.537174|1.554203|384/384|96/96|
|32 cos|MO|Held|6|6|5|6|6|1.583275|1.542033|1152/1152|288/288|
|32 cos|MA|Dev|2|2|2|2|2|1.541318|1.607027|384/384|96/96|
|32 cos|MA|Held|6|6|6|6|6|1.581861|1.572921|1152/1152|288/288|
|32 cos|DO|Dev|2|2|2|2|2|1.535277|1.553956|384/384|96/96|
|32 cos|DO|Held|6|6|6|6|6|1.585891|1.525429|1152/1152|288/288|
|32 cos|DA|Dev|2|2|2|2|2|1.530176|1.616978|384/384|96/96|
|32 cos|DA|Held|6|6|6|6|6|1.575213|1.583784|1152/1152|288/288|
|24 taper|MO|Dev|2|2|2|2|2|1.113145|0.999010|288/288 · 96/96 · 30/30|144/144 · 48/48 · 17/17|
|24 taper|MO|Held|6|6|6|6|6|1.120954|1.010793|864/864 · 288/288 · 112/112|432/432 · 144/144 · 61/61|
|24 taper|MA|Dev|2|2|2|2|2|1.123660|1.091021|288/288 · 96/96 · 30/30|144/144 · 48/48 · 17/17|
|24 taper|MA|Held|6|6|6|6|6|1.134334|1.170244|864/864 · 288/288 · 112/112|432/432 · 144/144 · 61/61|
|24 taper|DO|Dev|2|2|2|2|2|1.102832|1.007512|288/288 · 96/96 · 30/30|144/144 · 48/48 · 17/17|
|24 taper|DO|Held|6|6|6|6|6|1.123537|1.003013|864/864 · 288/288 · 112/112|432/432 · 144/144 · 61/61|
|24 taper|DA|Dev|2|2|2|2|2|1.119694|0.997185|288/288 · 96/96 · 30/30|144/144 · 48/48 · 17/17|
|24 taper|DA|Held|6|6|6|6|6|1.118470|1.068250|864/864 · 288/288 · 112/112|432/432 · 144/144 · 61/61|

### All failed fixed-ID endpoint gates


|Case|Arm|Seed|Batch|CE|Recall|Context|Theme|Failed|
|---|---|---|---|---|---|---|---|---|
|16 flat|MA|17|long|1.025375|1.000000|0.685764|0.869159|context|
|16 flat|MA|2027|long|0.892257|1.000000|0.657986|0.854369|context|
|16 flat|MA|4099|final|1.027447|1.000000|0.699219|0.840000|context|
|16 flat|DA|17|long|1.061117|1.000000|0.727431|0.869159|CE|
|16 flat|DA|1001|long|1.083792|1.000000|0.774306|0.869565|CE|
|16 flat|DA|4099|final|1.044365|1.000000|0.664062|0.840000|CE, context|
|16 flat|DA|15013|long|0.953435|1.000000|0.720486|0.660870|theme|
|16 cos|MA|8191|final|0.999504|1.000000|0.750000|0.714286|theme|
|16 cos|DO|8191|final|0.992056|1.000000|0.753906|0.734694|theme|
|16 cos|DA|8191|final|0.986184|1.000000|0.750000|0.714286|theme|
|32 flat|DA|6007|short|1.694527|1.000000|0.322917|0.693878|context|
|32 flat|DA|6007|long|1.688481|1.000000|0.326389|0.810345|context|
|32 flat|DA|17389|long|1.762399|1.000000|0.420139|0.487179|theme|
|32 cos|MO|4099|final|1.681580|1.000000|0.343750|0.600000|context|

### Semantic address recovery

Each entry counts the correctly addressed alias and homonym cells out of 6 and 2. This checks the address independently of whether the final argmax is right.

|Seed|MO|MA|DO|DA|
|---|---|---|---|---|
|17|6 + 2|6 + 2|6 + 2|6 + 2|
|1001|6 + 2|6 + 2|6 + 2|6 + 2|
|2027|6 + 2|6 + 2|6 + 2|6 + 2|
|4099|6 + 2|6 + 2|6 + 2|6 + 2|
|6007|6 + 2|6 + 2|6 + 2|6 + 2|
|8191|6 + 2|6 + 2|6 + 2|6 + 2|
|15013|6 + 2|6 + 2|6 + 2|6 + 2|
|17389|6 + 2|6 + 2|6 + 2|6 + 2|

### Single-seed preservation results

Hits are step / exact training operations. Goal means J on fixed IDs, perfect semantic answers on V=24 and CE plus recall on the mixture. CE hit uses the separate CE cutoff. A × marks failure of the goal at that endpoint, including final validation. Semantic recall columns give alias · homonym · older conflict. A conflict is a subset of homonyms.


|Case|Arm|Seed|Goal hit|CE hit|Full ops|Final val|CE64|CE128|Recall64|Recall128|
|---|---|---|---|---|---|---|---|---|---|---|
|16 flat|MO|17|80 / 62023073|16 / 12403806|148893000|0.99844361|0.98481805|0.80885890|192/192|48/48|
|16 flat|MO|1001|64 / 49614001|16 / 12402550|148893307|0.97025673|0.97879503|0.79507214|192/192|48/48|
|16 flat|MO|2027|112 / 86870294|32 / 24819650|148910906|0.98665846|0.97466460|0.79030598|192/192|48/48|
|16 flat|MO|4099|128 / 99205321|16 / 12399612|148833154|1.00027442|0.97450972|0.80210146|192/192|48/48|
|16 flat|MO|6007|80 / 62002552|16 / 12389094|148819519|0.97936804|0.98555374|0.78646767|192/192|48/48|
|16 flat|MO|8191|128 / 99248407|16 / 12409197|148865295|1.00634220|0.98630344|0.83011721|192/192|48/48|
|16 flat|MO|15013|32 / 24815911|16 / 12410068|148877816|0.99663545|0.99374224|0.78359808|192/192|48/48|
|16 flat|MO|17389|96 / 74453934|16 / 12404932|148909102|1.01029996|0.97343937|0.78994176|192/192|48/48|
|16 flat|MA|17|80 / 62804736|32 / 25122928|150740608|1.01393396|0.99819099|1.02537462 ×|192/192|48/48|
|16 flat|MA|1001|80 / 62807016|32 / 25120192|150743040|1.00625563|1.00172845|0.89119115|192/192|48/48|
|16 flat|MA|2027|64 / 50249808|32 / 25126576|150742432|0.99263611|0.98524460|0.89225698 ×|192/192|48/48|
|16 flat|MA|4099|128 / 100489584|32 / 25120192|150744104|1.02744668 ×|1.00254599|0.89216011|192/192|48/48|
|16 flat|MA|6007|80 / 62805040|32 / 25122624|150733920|0.99200974|1.00001316|0.79639760|192/192|48/48|
|16 flat|MA|8191|128 / 100488368|32 / 25125664|150729512|1.02496558|0.99808575|0.84281768|192/192|48/48|
|16 flat|MA|15013|64 / 50247832|16 / 12562528|150741064|0.98776694|0.99444298|0.91400785|192/192|48/48|
|16 flat|MA|17389|128 / 100495664|32 / 25125664|150742736|1.02493412|1.00326970|0.73432777|192/192|48/48|
|16 flat|DO|17|80 / 61021856|16 / 12204280|146461696|1.00161262|0.98703311|0.79362662|192/192|48/48|
|16 flat|DO|1001|64 / 48816968|16 / 12203976|146464128|0.96895087|0.97721170|0.79321821|192/192|48/48|
|16 flat|DO|2027|112 / 85443488|32 / 24413424|146463520|0.98544809|0.96860557|0.77808449|192/192|48/48|
|16 flat|DO|4099|96 / 73225680|16 / 12203520|146465192|0.99649816|0.97416271|0.79293097|192/192|48/48|
|16 flat|DO|6007|80 / 61022160|16 / 12202760|146455008|0.97705789|0.98456967|0.76927426|192/192|48/48|
|16 flat|DO|8191|128 / 97635760|16 / 12206560|146450600|1.00222932|0.98556457|0.81055485|192/192|48/48|
|16 flat|DO|15013|32 / 24413272|16 / 12205952|146462152|0.99751485|0.99437935|0.78919138|192/192|48/48|
|16 flat|DO|17389|96 / 73235256|16 / 12206256|146463824|0.99821716|0.96691815|0.78619492|192/192|48/48|
|16 flat|DA|17|80 / 61419776|32 / 24568944|147416704|1.00359364|0.98911909|1.06111747 ×|192/192|48/48|
|16 flat|DA|1001|80 / 61422056|32 / 24566208|147419136|0.99064245|0.99315218|1.08379183 ×|192/192|48/48|
|16 flat|DA|2027|144 / 110567848|32 / 24572592|147418528|1.00387121|0.99040374|0.89827338|192/192|48/48|
|16 flat|DA|4099|96 / 73703184|32 / 24566208|147420200|1.04436488 ×|1.00913844|0.90469527|192/192|48/48|
|16 flat|DA|6007|80 / 61420080|32 / 24568640|147410016|0.98126199|0.99966686|0.85101627|192/192|48/48|
|16 flat|DA|8191|176 / 135124176|32 / 24571680|147405608|1.01634956|0.99470923|0.86930951|192/192|48/48|
|16 flat|DA|15013|64 / 49139864|16 / 12285536|147417160|0.99590357|0.99464055|0.95343513 ×|192/192|48/48|
|16 flat|DA|17389|80 / 61428288|32 / 24571680|147418832|1.01536997|0.99545980|0.84652432|192/192|48/48|
|16 cos|MO|17|64 / 49626707|16 / 12403878|148899768|0.97006492|0.97482149|0.83504706|192/192|48/48|
|16 cos|MO|1001|64 / 49609183|16 / 12402618|148821005|0.97175268|0.97156053|0.80601030|192/192|48/48|
|16 cos|MO|2027|112 / 86871792|32 / 24819802|148915184|1.00142660|0.99740057|0.75810350|192/192|48/48|
|16 cos|MO|4099|80 / 62023498|16 / 12399674|148878261|0.98759239|0.96446031|0.85599004|192/192|48/48|
|16 cos|MO|6007|64 / 49603455|16 / 12389624|148875983|0.97836632|0.98536014|0.80515516|192/192|48/48|
|16 cos|MO|8191|112 / 86856281|16 / 12409271|148899825|0.99522866|0.97420802|0.78030137|192/192|48/48|
|16 cos|MO|15013|32 / 24816108|16 / 12410146|148899501|0.95956798|0.97580805|0.79093681|192/192|48/48|
|16 cos|MO|17389|96 / 74451424|16 / 12404996|148908024|0.99331609|0.96467068|0.82298829|192/192|48/48|
|16 cos|MA|17|80 / 62805136|32 / 25123088|150741568|0.97221031|0.97922479|0.85167079|192/192|48/48|
|16 cos|MA|1001|48 / 37682656|32 / 25120352|150744000|0.97168013|0.97420238|0.81267690|192/192|48/48|
|16 cos|MA|2027|64 / 50250128|32 / 25126736|150743392|0.98706114|0.98657957|0.76132555|192/192|48/48|
|16 cos|MA|4099|96 / 75365616|32 / 25120352|150745064|0.99491755|0.96723780|0.86248040|192/192|48/48|
|16 cos|MA|6007|64 / 50246480|32 / 25122784|150734880|0.97217844|0.98471944|0.83351826|192/192|48/48|
|16 cos|MA|8191|112 / 87927008|32 / 25125824|150730472|0.99950382 ×|0.98146259|0.78199316|192/192|48/48|
|16 cos|MA|15013|64 / 50248152|16 / 12562608|150742024|0.94738884|0.96711502|0.86750839|192/192|48/48|
|16 cos|MA|17389|96 / 75375192|32 / 25125824|150743696|0.97904321|0.95935772|0.89304792|192/192|48/48|
|16 cos|DO|17|64 / 48819872|16 / 12204360|146462656|0.98329845|0.98022868|0.77504922|192/192|48/48|
|16 cos|DO|1001|64 / 48817288|16 / 12204056|146465088|0.97434698|0.97186567|0.80653363|192/192|48/48|
|16 cos|DO|2027|64 / 48823824|32 / 24413584|146464480|0.99341247|0.98637393|0.77214762|192/192|48/48|
|16 cos|DO|4099|80 / 61021496|16 / 12203600|146466152|0.98354026|0.96204889|0.85027231|192/192|48/48|
|16 cos|DO|6007|64 / 48820176|16 / 12202840|146455968|0.96788958|0.98037925|0.80585273|192/192|48/48|
|16 cos|DO|8191|112 / 85430976|16 / 12206640|146451560|0.99205618 ×|0.97321186|0.78660627|192/192|48/48|
|16 cos|DO|15013|32 / 24413432|16 / 12206032|146463112|0.97133712|0.98460188|0.78102513|192/192|48/48|
|16 cos|DO|17389|96 / 73235736|16 / 12206336|146464784|0.98844203|0.96209599|0.80878926|192/192|48/48|
|16 cos|DA|17|80 / 61420176|32 / 24569104|147417664|0.97522922|0.97639563|0.89527535|192/192|48/48|
|16 cos|DA|1001|80 / 61422456|32 / 24566368|147420096|0.96879711|0.97090849|0.87137280|192/192|48/48|
|16 cos|DA|2027|112 / 86001136|32 / 24572752|147419488|0.98765339|0.98094185|0.81485831|192/192|48/48|
|16 cos|DA|4099|80 / 61419416|32 / 24566368|147421160|0.97964923|0.96104488|0.86733475|192/192|48/48|
|16 cos|DA|6007|64 / 49138512|32 / 24568800|147410976|0.96699759|0.98027719|0.90923640|192/192|48/48|
|16 cos|DA|8191|112 / 85988064|32 / 24571840|147406568|0.98618423 ×|0.97138539|0.82277636|192/192|48/48|
|16 cos|DA|15013|64 / 49140184|16 / 12285616|147418120|0.94805315|0.96723763|0.86627630|192/192|48/48|
|16 cos|DA|17389|96 / 73713240|32 / 24571840|147419792|0.97081400|0.95456494|0.90338627|192/192|48/48|
|32 flat|MO|17|16 / 13276377|32 / 26546199|159345429|1.58583787|1.53750357|1.57305887|192/192|48/48|
|32 flat|MO|1001|16 / 13270208|32 / 26539980|159268841|1.51758036|1.54900300|1.54378413|192/192|48/48|
|32 flat|MO|2027|32 / 26515741|80 / 66350161|159316674|1.66560805|1.59523340|1.56832044|192/192|48/48|
|32 flat|MO|4099|48 / 39774476|80 / 66321392|159289595|1.67884768|1.60389995|1.58400080|192/192|48/48|
|32 flat|MO|6007|16 / 13271301|32 / 26537636|159313656|1.54797925|1.57503533|1.58452128|192/192|48/48|
|32 flat|MO|8191|16 / 13277309|16 / 13277309|159361511|1.54224196|1.64802982|1.52097329|192/192|48/48|
|32 flat|MO|15013|32 / 26479737|32 / 26479737|158955427|1.56488081|1.56024810|1.53270642|192/192|48/48|
|32 flat|MO|17389|16 / 13272750|32 / 26546068|159283873|1.55945230|1.58606013|1.55097646|192/192|48/48|
|32 flat|MA|17|32 / 26906552|48 / 40357320|161429432|1.72164462|1.64496818|1.61343433|192/192|48/48|
|32 flat|MA|1001|16 / 13450920|32 / 26900928|161422136|1.62373872|1.64231382|1.60067574|192/192|48/48|
|32 flat|MA|2027|48 / 40361120|80 / 67264176|161438400|1.78528964|1.70136140|1.72341865|192/192|48/48|
|32 flat|MA|4099|48 / 40353672|96 / 80711752|161432928|1.74084549|1.68341094|1.76302485|192/192|48/48|
|32 flat|MA|6007|16 / 13455328|32 / 26905792|161424264|1.63446938|1.66454461|1.62840882|192/192|48/48|
|32 flat|MA|8191|16 / 13451680|32 / 26904120|161434600|1.61829861|1.72536386|1.63881461|192/192|48/48|
|32 flat|MA|15013|16 / 13450616|32 / 26900168|161435360|1.62674028|1.62213629|1.66679124|192/192|48/48|
|32 flat|MA|17389|32 / 26908376|32 / 26908376|161444784|1.61373419|1.62609869|1.72772931|192/192|48/48|
|32 flat|DO|17|16 / 13080336|32 / 26159608|156947768|1.58794269|1.53547722|1.57925384|192/192|48/48|
|32 flat|DO|1001|16 / 13077448|32 / 26153984|156940472|1.52075651|1.54941412|1.54864293|192/192|48/48|
|32 flat|DO|2027|32 / 26161280|80 / 65396816|156956736|1.67619389|1.59692566|1.52378459|192/192|48/48|
|32 flat|DO|4099|48 / 39233256|80 / 65389824|156951264|1.68294474|1.60735894|1.61210210|192/192|48/48|
|32 flat|DO|6007|16 / 13081856|32 / 26158848|156942600|1.54665034|1.57334598|1.60033380|192/192|48/48|
|32 flat|DO|8191|16 / 13078208|16 / 13078208|156952936|1.53509209|1.64003590|1.51932900|192/192|48/48|
|32 flat|DO|15013|32 / 26153224|32 / 26153224|156953696|1.55601666|1.55226095|1.57113395|192/192|48/48|
|32 flat|DO|17389|16 / 13078664|32 / 26161432|156963120|1.56331829|1.58868042|1.53271917|192/192|48/48|
|32 flat|DA|17|16 / 13176816|48 / 39526344|158105528|1.64494653|1.58571159|1.65796864|192/192|48/48|
|32 flat|DA|1001|16 / 13173928|32 / 26346944|158098232|1.64597929|1.66153933|1.74181648|192/192|48/48|
|32 flat|DA|2027|48 / 39530144|80 / 65879216|158114496|1.80054723|1.71612573|1.68599016|192/192|48/48|
|32 flat|DA|4099|48 / 39522696|80 / 65872224|158109024|1.75870411|1.67806258|1.72700690|192/192|48/48|
|32 flat|DA|6007|16 / 13178336|32 / 26351808|158100360|1.66454457|1.69452672 ×|1.68848061 ×|192/192|48/48|
|32 flat|DA|8191|16 / 13174688|32 / 26350136|158110696|1.61385083|1.73173792|1.65383946|192/192|48/48|
|32 flat|DA|15013|32 / 26346184|48 / 39520416|158111456|1.60912760|1.58562115|1.70843773|192/192|48/48|
|32 flat|DA|17389|32 / 26354392|32 / 26354392|158120880|1.61858637|1.63305185|1.76239905 ×|192/192|48/48|
|32 cos|MO|17|16 / 13277017|32 / 26550482|159377040|1.56859217|1.53663897|1.59129796|192/192|48/48|
|32 cos|MO|1001|16 / 13269729|32 / 26540507|159313256|1.50821801|1.53770904|1.51710793|192/192|48/48|
|32 cos|MO|2027|32 / 26521367|64 / 53057916|159315340|1.66858786|1.55535873|1.52890424|192/192|48/48|
|32 cos|MO|4099|48 / 39779300|80 / 66319131|159283664|1.68157973 ×|1.59225150|1.64424632|192/192|48/48|
|32 cos|MO|6007|16 / 13271355|32 / 26537748|159357839|1.52826051|1.57229585|1.56246290|192/192|48/48|
|32 cos|MO|8191|16 / 13277904|16 / 13277904|159369229|1.52722916|1.63004858|1.49110543|192/192|48/48|
|32 cos|MO|15013|32 / 26487978|32 / 26487978|158957541|1.55026933|1.56122326|1.50513205|192/192|48/48|
|32 cos|MO|17389|16 / 13275345|32 / 26544401|159319371|1.57712325|1.58847025|1.52034560|192/192|48/48|
|32 cos|MA|17|32 / 26906712|48 / 40357560|161430392|1.58046580|1.54815280|1.68202288|192/192|48/48|
|32 cos|MA|1001|16 / 13451000|32 / 26901088|161423096|1.49984916|1.53448340|1.53203165|192/192|48/48|
|32 cos|MA|2027|48 / 40361360|80 / 67264576|161439360|1.66600340|1.55308182|1.51158226|192/192|48/48|
|32 cos|MA|4099|48 / 40353912|80 / 67257584|161433888|1.69092127|1.60037949|1.61650542|192/192|48/48|
|32 cos|MA|6007|16 / 13455408|32 / 26905952|161425224|1.53107241|1.57243291|1.68132069|192/192|48/48|
|32 cos|MA|8191|16 / 13451760|32 / 26904280|161435560|1.52452315|1.63346971|1.49132314|192/192|48/48|
|32 cos|MA|15013|16 / 13450696|48 / 40351632|161436320|1.57278516|1.56811743|1.53552377|192/192|48/48|
|32 cos|MA|17389|32 / 26908536|32 / 26908536|161445744|1.55716703|1.56368620|1.60127091|192/192|48/48|
|32 cos|DO|17|16 / 13080416|32 / 26159768|156948728|1.56791059|1.53418892|1.59215013|192/192|48/48|
|32 cos|DO|1001|16 / 13077528|32 / 26154144|156941432|1.51248552|1.53636552|1.51576159|192/192|48/48|
|32 cos|DO|2027|32 / 26161440|64 / 52317864|156957696|1.68301472|1.56828227|1.47674282|192/192|48/48|
|32 cos|DO|4099|48 / 39233496|80 / 65390224|156952224|1.69300484|1.60328753|1.60848657|192/192|48/48|
|32 cos|DO|6007|16 / 13081936|32 / 26159008|156943560|1.53252496|1.57005153|1.55878003|192/192|48/48|
|32 cos|DO|8191|16 / 13078288|16 / 13078288|156953896|1.52385185|1.61735257|1.47445049|192/192|48/48|
|32 cos|DO|15013|32 / 26153384|32 / 26153384|156954656|1.55061647|1.56730517|1.51527751|192/192|48/48|
|32 cos|DO|17389|16 / 13078744|32 / 26161592|156964080|1.57652938|1.58906586|1.51883384|192/192|48/48|
|32 cos|DA|17|16 / 13176896|32 / 26352728|158106488|1.57266779|1.53414685|1.66030398|192/192|48/48|
|32 cos|DA|1001|16 / 13174008|32 / 26347104|158099192|1.49783117|1.52620559|1.57365259|192/192|48/48|
|32 cos|DA|2027|48 / 39530384|80 / 65879616|158115456|1.67276812|1.55817495|1.49706808|192/192|48/48|
|32 cos|DA|4099|48 / 39522936|80 / 65872624|158109984|1.66984312|1.59321160|1.61976287|192/192|48/48|
|32 cos|DA|6007|16 / 13178416|32 / 26351968|158101320|1.52600745|1.57297239|1.60480135|192/192|48/48|
|32 cos|DA|8191|16 / 13174768|32 / 26350296|158111656|1.51244763|1.61769591|1.54926730|192/192|48/48|
|32 cos|DA|15013|32 / 26346344|48 / 39520656|158112416|1.54708907|1.55170491|1.59683225|192/192|48/48|
|32 cos|DA|17389|32 / 26354552|32 / 26354552|158121840|1.54430713|1.55751713|1.63497509|192/192|48/48|
|24 taper|MO|17|32 / 26352547|48 / 39534686|105474271|1.15720851|1.10582389|0.98045156|144/144 · 48/48 · 13/13|72/72 · 24/24 · 5/5|
|24 taper|MO|1001|32 / 26343146|32 / 26343146|105436391|1.11854566|1.12046550|1.01756846|144/144 · 48/48 · 17/17|72/72 · 24/24 · 12/12|
|24 taper|MO|2027|16 / 13170560|48 / 39536789|105459088|1.15138638|1.12414039|0.96910130|144/144 · 48/48 · 20/20|72/72 · 24/24 · 8/8|
|24 taper|MO|4099|16 / 13182154|64 / 52715939|105455650|1.13721100|1.13742272|0.94620576|144/144 · 48/48 · 19/19|72/72 · 24/24 · 11/11|
|24 taper|MO|6007|16 / 13180085|48 / 39544078|105475906|1.11882423|1.12655873|1.04510041|144/144 · 48/48 · 16/16|72/72 · 24/24 · 12/12|
|24 taper|MO|8191|32 / 26345244|32 / 26345244|105452161|1.11494001|1.11216971|1.10995388|144/144 · 48/48 · 18/18|72/72 · 24/24 · 10/10|
|24 taper|MO|15013|16 / 13176000|48 / 39535934|105507556|1.11509680|1.11849044|1.00064552|144/144 · 48/48 · 19/19|72/72 · 24/24 · 15/15|
|24 taper|MO|17389|16 / 13168303|64 / 52727169|105470858|1.10832554|1.10694040|0.99374871|144/144 · 48/48 · 20/20|72/72 · 24/24 · 5/5|
|24 taper|MA|17|48 / 40044452|48 / 40044452|106796665|1.15889284|1.12607337|1.07739260|144/144 · 48/48 · 13/13|72/72 · 24/24 · 5/5|
|24 taper|MA|1001|32 / 26695213|32 / 26695213|106796261|1.11416001|1.12124733|1.10465027|144/144 · 48/48 · 17/17|72/72 · 24/24 · 12/12|
|24 taper|MA|2027|16 / 13347149|64 / 53407288|106807448|1.14188447|1.12667474|1.21170063|144/144 · 48/48 · 20/20|72/72 · 24/24 · 8/8|
|24 taper|MA|4099|16 / 13350745|48 / 40038910|106799720|1.14962087|1.14668422|1.17138984|144/144 · 48/48 · 19/19|72/72 · 24/24 · 11/11|
|24 taper|MA|6007|16 / 13353122|64 / 53399285|106829721|1.13909973|1.13453587|1.25080245|144/144 · 48/48 · 16/16|72/72 · 24/24 · 12/12|
|24 taper|MA|8191|32 / 26685048|48 / 40040273|106766895|1.14340135|1.15023692|1.08121816|144/144 · 48/48 · 18/18|72/72 · 24/24 · 10/10|
|24 taper|MA|15013|16 / 13350409|48 / 40045259|106829931|1.12897004|1.13675853|1.20951250|144/144 · 48/48 · 19/19|72/72 · 24/24 · 15/15|
|24 taper|MA|17389|32 / 26689391|64 / 53395564|106801770|1.14950709|1.11111177|1.09684114|144/144 · 48/48 · 20/20|72/72 · 24/24 · 5/5|
|24 taper|DO|17|32 / 25950169|48 / 38932010|103849520|1.14849916|1.10858848|0.98256404|144/144 · 48/48 · 13/13|72/72 · 24/24 · 5/5|
|24 taper|DO|1001|32 / 25951228|32 / 25951228|103847073|1.11005395|1.09707558|1.03246042|144/144 · 48/48 · 17/17|72/72 · 24/24 · 12/12|
|24 taper|DO|2027|16 / 12974582|32 / 25954709|103855109|1.15822444|1.12239635|1.00260602|144/144 · 48/48 · 20/20|72/72 · 24/24 · 8/8|
|24 taper|DO|4099|16 / 12980203|48 / 38928980|103848141|1.16456785|1.17174214|0.85626143|144/144 · 48/48 · 19/19|72/72 · 24/24 · 11/11|
|24 taper|DO|6007|16 / 12980657|32 / 25958208|103856172|1.11448623|1.12252158|1.02891120|144/144 · 48/48 · 16/16|72/72 · 24/24 · 12/12|
|24 taper|DO|8191|32 / 25945646|48 / 38932530|103826919|1.10687776|1.11050069|1.13052806|144/144 · 48/48 · 18/18|72/72 · 24/24 · 10/10|
|24 taper|DO|15013|16 / 12978625|48 / 38939476|103871915|1.10620896|1.11391225|0.97087149|144/144 · 48/48 · 19/19|72/72 · 24/24 · 15/15|
|24 taper|DO|17389|16 / 12968687|64 / 51917311|103837771|1.10269418|1.10015116|1.02890045|144/144 · 48/48 · 20/20|72/72 · 24/24 · 5/5|
|24 taper|DA|17|32 / 26134146|64 / 52279424|104583282|1.15634317|1.12215010|0.99937714|144/144 · 48/48 · 13/13|72/72 · 24/24 · 5/5|
|24 taper|DA|1001|32 / 26139482|32 / 26139482|104585784|1.11262710|1.11723873|0.99499319|144/144 · 48/48 · 17/17|72/72 · 24/24 · 12/12|
|24 taper|DA|2027|16 / 13068322|48 / 39224165|104591309|1.11530796|1.11060507|1.05469073|144/144 · 48/48 · 20/20|72/72 · 24/24 · 8/8|
|24 taper|DA|4099|16 / 13073614|48 / 39203731|104578914|1.13254847|1.14084644|1.07271104|144/144 · 48/48 · 19/19|72/72 · 24/24 · 11/11|
|24 taper|DA|6007|16 / 13074017|64 / 52287378|104597997|1.10693435|1.11767682|1.12765360|144/144 · 48/48 · 16/16|72/72 · 24/24 · 12/12|
|24 taper|DA|8191|32 / 26123826|64 / 52258761|104524439|1.12885211|1.11421251|0.96093594|144/144 · 48/48 · 18/18|72/72 · 24/24 · 10/10|
|24 taper|DA|15013|16 / 13072569|48 / 39221498|104627359|1.13664928|1.10861974|1.08886980|144/144 · 48/48 · 19/19|72/72 · 24/24 · 15/15|
|24 taper|DA|17389|32 / 26132103|48 / 39209955|104582460|1.10685441|1.11885841|1.10464181|144/144 · 48/48 · 20/20|72/72 · 24/24 · 5/5|

## Routing health

Entropy is mean per-layer Shannon entropy in bits, maximum 3 for eight experts. Imbalance is the worst per-layer ratio of maximum load to mean. Dead counts unused layer-expert pairs out of 32. Purity sums the majority domain count within each layer-expert bin, divides by assignments and averages layers. Fixed and semantic examples have no domain label. Purity is undefined there. Dense arms have no sparse router. Small batches bias raw majority purity upward. Compare the mixture domain baseline below.

Events counts distinct layer-expert visits summed over training. MO catches count actual idle materializations. MA and TA update every parameter even when the route count is zero. H / ratio / dead / purity uses each fresh evaluation set independently.


|Case|Arm|Seed|Visits|Catches|64 health|128 health|
|---|---|---|---|---|---|---|
|16 flat|MO|17|6097|19|2.8812 / 2.2396 / 0|2.6180 / 2.7396 / 0|
|16 flat|MO|1001|6092|29|2.8248 / 2.4115 / 0|2.5858 / 2.5677 / 0|
|16 flat|MO|2027|6128|14|2.9059 / 1.8229 / 0|2.7577 / 2.5521 / 0|
|16 flat|MO|4099|5971|79|2.8879 / 1.7969 / 0|2.6984 / 2.9427 / 0|
|16 flat|MO|6007|5969|32|2.9371 / 1.3802 / 0|2.8095 / 2.1458 / 1|
|16 flat|MO|8191|6062|55|2.8732 / 1.8672 / 0|2.6310 / 2.5260 / 0|
|16 flat|MO|15013|6065|43|2.8453 / 2.9375 / 0|2.6132 / 3.4688 / 0|
|16 flat|MO|17389|6124|14|2.9084 / 1.6589 / 0|2.6152 / 2.5521 / 0|
|16 flat|MA|17|5968|—|2.8414 / 2.0964 / 0|2.5922 / 3.0156 / 1|
|16 flat|MA|1001|6021|—|2.9227 / 1.6562 / 0|2.6901 / 2.8802 / 0|
|16 flat|MA|2027|6010|—|2.7867 / 2.0260 / 1|2.6135 / 2.6719 / 1|
|16 flat|MA|4099|5982|—|2.8358 / 2.2083 / 0|2.6277 / 2.6042 / 0|
|16 flat|MA|6007|5952|—|2.9260 / 1.6901 / 0|2.6445 / 2.4167 / 0|
|16 flat|MA|8191|5934|—|2.8559 / 1.9010 / 0|2.5907 / 2.9323 / 0|
|16 flat|MA|15013|6076|—|2.8892 / 2.2109 / 0|2.6694 / 2.6719 / 0|
|16 flat|MA|17389|5975|—|2.8626 / 2.0182 / 0|2.6330 / 2.4375 / 0|
|16 cos|MO|17|6108|20|2.9588 / 1.7526 / 0|2.7577 / 2.9323 / 0|
|16 cos|MO|1001|5953|30|2.8120 / 2.4818 / 1|2.5193 / 2.9896 / 1|
|16 cos|MO|2027|6135|7|2.9822 / 1.3542 / 0|2.7624 / 2.3177 / 0|
|16 cos|MO|4099|6056|69|2.9052 / 2.0833 / 0|2.6875 / 2.8229 / 0|
|16 cos|MO|6007|6075|26|2.9824 / 1.4141 / 0|2.8209 / 2.2396 / 0|
|16 cos|MO|8191|6130|11|2.9391 / 1.4948 / 0|2.7141 / 2.3333 / 0|
|16 cos|MO|15013|6107|16|2.8505 / 2.9375 / 0|2.6259 / 3.4688 / 0|
|16 cos|MO|17389|6120|16|2.9465 / 1.8177 / 0|2.7112 / 2.5208 / 0|
|16 cos|MA|17|5936|—|2.9008 / 1.6406 / 0|2.6088 / 2.8594 / 0|
|16 cos|MA|1001|6040|—|2.9016 / 2.7917 / 0|2.6498 / 3.3906 / 0|
|16 cos|MA|2027|6074|—|2.9482 / 1.9427 / 0|2.7933 / 2.2760 / 0|
|16 cos|MA|4099|5922|—|2.9207 / 2.1589 / 0|2.6276 / 3.0833 / 0|
|16 cos|MA|6007|5861|—|2.8925 / 1.8698 / 0|2.6208 / 2.5990 / 0|
|16 cos|MA|8191|5964|—|2.9583 / 1.7448 / 0|2.7349 / 2.4740 / 0|
|16 cos|MA|15013|6118|—|2.9666 / 1.6406 / 0|2.7890 / 2.3854 / 0|
|16 cos|MA|17389|6103|—|2.9494 / 1.6927 / 0|2.7327 / 2.2344 / 0|
|32 flat|MO|17|6029|62|2.8993 / 1.6927 / 0|2.6686 / 2.4219 / 0|
|32 flat|MO|1001|5895|88|2.8166 / 2.5599 / 0|2.6037 / 2.8490 / 0|
|32 flat|MO|2027|5955|87|2.9159 / 1.6875 / 0|2.8167 / 2.3646 / 0|
|32 flat|MO|4099|5914|87|2.8457 / 2.5339 / 0|2.6099 / 2.4792 / 0|
|32 flat|MO|6007|5979|57|2.8241 / 2.3620 / 0|2.6142 / 3.0417 / 0|
|32 flat|MO|8191|6050|59|2.9093 / 1.7943 / 0|2.7666 / 2.4323 / 0|
|32 flat|MO|15013|5263|214|2.5954 / 2.6094 / 2|2.2419 / 3.3594 / 2|
|32 flat|MO|17389|5882|73|2.7768 / 1.6953 / 1|2.5956 / 2.4323 / 0|
|32 flat|MA|17|5904|—|2.6540 / 2.9661 / 1|2.4346 / 3.4688 / 0|
|32 flat|MA|1001|5774|—|2.4157 / 2.5234 / 2|2.1438 / 3.1823 / 2|
|32 flat|MA|2027|5329|—|2.4773 / 2.0625 / 2|2.3704 / 3.0312 / 3|
|32 flat|MA|4099|5879|—|2.7378 / 2.8932 / 0|2.5721 / 3.4167 / 1|
|32 flat|MA|6007|5995|—|2.7475 / 2.1927 / 0|2.6683 / 2.4271 / 0|
|32 flat|MA|8191|5762|—|2.4880 / 3.2552 / 1|2.3763 / 3.0938 / 2|
|32 flat|MA|15013|5812|—|2.6629 / 2.2266 / 0|2.2532 / 3.1510 / 1|
|32 flat|MA|17389|6030|—|2.8336 / 2.0026 / 0|2.5447 / 2.9896 / 0|
|32 cos|MO|17|6090|34|2.9464 / 1.6484 / 0|2.7086 / 2.4219 / 0|
|32 cos|MO|1001|5979|75|2.9431 / 1.6016 / 0|2.7941 / 2.1823 / 0|
|32 cos|MO|2027|5952|76|2.9098 / 1.6927 / 0|2.7123 / 2.3385 / 0|
|32 cos|MO|4099|5898|122|2.8472 / 2.8776 / 0|2.6710 / 3.3490 / 0|
|32 cos|MO|6007|6063|38|2.9705 / 1.6615 / 0|2.7639 / 2.3802 / 0|
|32 cos|MO|8191|6065|38|2.9067 / 2.0156 / 0|2.6924 / 2.9427 / 0|
|32 cos|MO|15013|5270|171|2.5965 / 2.7318 / 0|2.3782 / 2.8021 / 1|
|32 cos|MO|17389|5948|71|2.8855 / 2.4661 / 0|2.7299 / 2.7292 / 0|
|32 cos|MA|17|6015|—|2.8761 / 2.5156 / 0|2.6374 / 2.8021 / 0|
|32 cos|MA|1001|5879|—|2.8128 / 2.0677 / 0|2.5577 / 3.0312 / 0|
|32 cos|MA|2027|5626|—|2.6682 / 3.2344 / 1|2.4571 / 3.2083 / 1|
|32 cos|MA|4099|5949|—|2.9421 / 1.6719 / 0|2.7982 / 2.2083 / 0|
|32 cos|MA|6007|6000|—|2.8481 / 2.0052 / 0|2.7487 / 2.5677 / 0|
|32 cos|MA|8191|5875|—|2.7092 / 2.0833 / 1|2.4690 / 2.9010 / 2|
|32 cos|MA|15013|5765|—|2.6387 / 2.6458 / 0|2.1282 / 3.3542 / 0|
|32 cos|MA|17389|6072|—|2.8452 / 1.7812 / 0|2.6482 / 2.3438 / 0|
|24 taper|MO|17|4073|11|2.8750 / 2.3255 / 0|2.4475 / 3.2578 / 0|
|24 taper|MO|1001|4016|25|2.8929 / 2.1432 / 0|2.5474 / 2.8073 / 0|
|24 taper|MO|2027|4051|22|2.9205 / 1.6927 / 0|2.5152 / 2.8073 / 0|
|24 taper|MO|4099|4057|21|2.9235 / 1.7917 / 0|2.7003 / 2.6823 / 0|
|24 taper|MO|6007|4065|20|2.8965 / 1.7188 / 0|2.5066 / 2.7604 / 0|
|24 taper|MO|8191|4059|18|2.8556 / 2.2188 / 0|2.6109 / 2.7240 / 0|
|24 taper|MO|15013|4062|20|2.9351 / 1.7005 / 0|2.5871 / 2.7214 / 0|
|24 taper|MO|17389|4077|11|2.9621 / 1.6797 / 0|2.5175 / 2.9375 / 0|
|24 taper|MA|17|4033|—|2.7936 / 2.3802 / 0|2.4111 / 3.3594 / 0|
|24 taper|MA|1001|3906|—|2.7266 / 2.1224 / 1|2.3229 / 3.1328 / 1|
|24 taper|MA|2027|3968|—|2.6543 / 2.1589 / 0|2.2785 / 3.0781 / 0|
|24 taper|MA|4099|3959|—|2.8423 / 2.1693 / 0|2.3294 / 3.1458 / 0|
|24 taper|MA|6007|3950|—|2.7452 / 2.2891 / 0|2.1728 / 3.1901 / 0|
|24 taper|MA|8191|4016|—|2.7674 / 2.2969 / 0|2.4944 / 2.8125 / 0|
|24 taper|MA|15013|4054|—|2.8954 / 1.5677 / 0|2.5414 / 2.9193 / 0|
|24 taper|MA|17389|4048|—|2.8324 / 2.2865 / 0|2.4159 / 3.1380 / 0|
|mix flat|MO|17|6087|30|2.9574 / 1.5052 / 0 / 0.2540|2.8460 / 1.8307 / 0 / 0.2601|
|mix flat|MO|1001|6115|18|2.9554 / 1.5964 / 0 / 0.2292|2.8554 / 2.0573 / 0 / 0.3341|
|mix flat|MO|2027|6093|44|2.8624 / 1.9870 / 0 / 0.3336|2.7414 / 2.5677 / 0 / 0.3337|
|mix flat|MO|4099|6123|11|2.9340 / 1.5807 / 0 / 0.2622|2.8493 / 1.8099 / 0 / 0.2747|
|mix flat|MO|6007|6099|25|2.8561 / 1.9609 / 0 / 0.2671|2.8345 / 2.2552 / 0 / 0.2508|
|mix flat|MO|8191|6099|31|2.9354 / 1.5755 / 0 / 0.2599|2.8305 / 1.7734 / 0 / 0.2643|
|mix flat|MO|15013|6105|24|2.9643 / 1.6354 / 0 / 0.2544|2.8761 / 1.7422 / 0 / 0.2502|
|mix flat|MO|17389|6125|16|2.9834 / 1.3724 / 0 / 0.2176|2.8189 / 2.1797 / 0 / 0.3340|
|mix flat|MA|17|5911|—|2.5152 / 2.5391 / 0 / 0.2522|2.5427 / 2.6901 / 0 / 0.2598|
|mix flat|MA|1001|5687|—|2.4839 / 2.7422 / 1 / 0.2270|2.4985 / 2.5026 / 1 / 0.3391|
|mix flat|MA|2027|6085|—|2.8848 / 1.6536 / 0 / 0.3397|2.7992 / 1.7865 / 0 / 0.3333|
|mix flat|MA|4099|6019|—|2.8132 / 1.8698 / 0 / 0.2638|2.7374 / 2.2396 / 0 / 0.2723|
|mix flat|MA|6007|5996|—|2.7959 / 2.0859 / 0 / 0.2594|2.6610 / 3.0286 / 0 / 0.2522|
|mix flat|MA|8191|5667|—|2.4973 / 3.3932 / 1 / 0.2530|2.4073 / 3.6875 / 1 / 0.2603|
|mix flat|MA|15013|5944|—|2.7400 / 2.3568 / 0 / 0.2591|2.6266 / 3.2161 / 0 / 0.2525|
|mix flat|MA|17389|6034|—|2.7655 / 2.1198 / 1 / 0.2153|2.6406 / 2.5208 / 1 / 0.3338|
|mix flat|TA|17|6016|—|2.8793 / 2.0651 / 0 / 0.2844|2.7404 / 2.2630 / 0 / 0.2821|
|mix flat|TA|1001|5755|—|2.9393 / 1.8958 / 0 / 0.2245|2.8506 / 1.9401 / 0 / 0.3368|
|mix flat|TA|2027|6048|—|2.9483 / 1.6615 / 0 / 0.3339|2.9033 / 1.8177 / 0 / 0.3345|
|mix flat|TA|4099|6085|—|2.9064 / 1.7917 / 0 / 0.2775|2.7759 / 2.3568 / 0 / 0.2843|
|mix flat|TA|6007|5772|—|2.8611 / 2.1615 / 0 / 0.2814|2.7071 / 2.0078 / 0 / 0.2524|
|mix flat|TA|8191|6025|—|2.9097 / 1.6615 / 0 / 0.2610|2.7990 / 2.1745 / 0 / 0.2735|
|mix flat|TA|15013|5984|—|2.9010 / 1.9427 / 0 / 0.2656|2.6981 / 2.3698 / 0 / 0.2617|
|mix flat|TA|17389|6037|—|2.9190 / 1.9193 / 0 / 0.2308|2.7970 / 1.9818 / 0 / 0.3346|

The mixture baseline predicts the most frequent evaluation domain for every bin. A positive difference can reflect sampling noise. The domain histograms below are obtained from the frozen generator after scoring.


|Seed|64 domain counts|Baseline|MO gain|128 domain counts|Baseline|MO gain|
|---|---|---|---|---|---|---|
|17|3,3,2,2,0,5,6,3|0.2500|0.0040|1,2,0,0,1,3,3,2|0.2500|0.0101|
|1001|2,3,1,2,5,5,2,4|0.2083|0.0209|0,3,4,1,0,2,2,0|0.3333|0.0007|
|2027|2,0,1,2,5,2,8,4|0.3333|0.0002|0,1,0,2,4,2,1,2|0.3333|0.0003|
|4099|6,6,2,0,3,2,4,1|0.2500|0.0122|3,3,2,3,0,0,1,0|0.2500|0.0247|
|6007|1,1,3,6,2,3,2,6|0.2500|0.0171|2,3,1,0,2,0,2,2|0.2500|0.0008|
|8191|3,5,0,2,6,1,5,2|0.2500|0.0099|0,2,3,3,1,2,1,0|0.2500|0.0143|
|15013|0,2,6,3,3,5,4,1|0.2500|0.0044|2,0,2,3,1,1,2,1|0.2500|0.0002|
|17389|5,5,1,4,1,2,3,3|0.2083|0.0093|1,0,1,2,4,3,1,0|0.3333|0.0007|

## Counting convention and checks

The overloaded binary64 scalar counts each addition, subtraction, multiplication, division, power, exponential, cosine, tanh, square root and logarithm once. Fused multiply-add costs two. A dot starts at zero. Unary sign, comparisons, hard selection, index arithmetic, interpreter work, data movement and scalar register assignments are excluded. These are arithmetic counts, not elapsed time. The arena accounts for allocated tensor slots including integer tables, with no charge for Python objects, references, scalar locals, code or instrumentation. It clears freed rows. The independent symbolic ledger runs on every update. The count audit additionally executes the actual scalar kernels with overloaded operators. All training cases use the same counts for direct and rematerialized work whenever the ID-based source plan agrees.

### Feed-forward and shared work

Let e be router width, k the number of contributing blocks besides shared, r the number physically stored and h the branch width. For TA set h to 16. Each block has $w=h(4+h/4)$ coefficients. G parameters per layer are $eh+(1+r)w$ and active parameters $eh+(1+k)w$. For the primary comparison those are 496 and 208, with the same 208 active in DO and DA. WO uses all 496. The ledger's per-token G arithmetic is

$$
F_G=e(2h+2)+4k+1+(k+1)(2w+h)+2kh+2h,
$$

$$
B_G=h+k(2h+4)+e(3+4h)+(k+1)(3h+4w)+kh .
$$

The terms in forward are tanh logits and bias or dense pooling, selected softmax, paired legs and tanh, weighted sums and the residual. Backward accounts for cotangent scaling, gate derivatives, a full router VJP including losing logits, all active paired legs and their output weighting. Each token pays $2F_G+B_G$, less $2h$ in TA because its feed-forward replay omits a second residual write. Scratch occupies $3e+3k+(2(k+1)+3)h$ slots. Equal network work follows from the same number of legs and a full router VJP. All fixed and mixture MO/DO network totals are asserted equal exactly. Semantic winners can differ, changing source work. Optimizer costs, especially the union of visited experts, make end-to-end step totals unequal.

For Chord let $p=\log_2 N$, $J=B(2N-2-p)$ and a be the total count of available successor slots. F forward costs

$$
2mw+2mh+s(p+8+m+2J)+a(4+s).
$$

Replace the last factor by $2s$ for semantic. F VJP costs $4mw+mh+s(2J+4m+2(m-B)+14)+a(4s+5)$ with $4s+1$ for semantic. One extra F forward and the block-end adjoint work are required for replay. For $z=\min(32,N)$, $j=N/z>1$ the latter costs

$$
B\{((j-1)z+1)(h+4h+8s)+2s(j-1)(z-1-\log_2 z)\}.
$$

It vanishes at $j=1$. These expressions count the explicit prefix tree. The factor $L$ applies to the body only. TA uses $T=B\cdot2\cdot N(N+1)/2$ causal entries per layer. Its non-FFN terms combine $6m(4d^2)$ for projections, $2m(8d+5)+5md$ for normalization and residual work, and $T(12d/2+12)+2m$ for attention and relative biases.

With $q=\min(16,m)$, $u=\lceil m/q\rceil$, vocabulary V, five ports and rank two, the shared Chord bank has $12V+4d$ parameters. The bank, final norm and loss cost $m(6V+10+8d)+2+m(30V+10+V+12(V+2d)+2)+2u(V+d)$. TA replaces the last two terms with $m(6Vd+d)+uVd$. Fixed boost adds $4a$. For semantic, let b be the number of double reads, f the number of live matching nodes and g the number of those in double cells. The controller adds $(10U+11)b+m+7a+1+m(7W+j_d+7)+f(3j_d+3)+g(14U+19)$ for $U=4,W=10,j_d=2$. An independent prefix census supplies a, b, f and g.

### Optimizer and peak slots

For P parameters AdamW has $2P$ state slots and costs $15P+8$. v5-Opt state uses P first moments plus one second moment per group. If S parameters are scalar, Q grouped coefficients update globally, R groups cover Q, and r′ is the number of globally updated non-shared G blocks per layer, the global step costs

$$
15+2L(2+r')+10+C+L+14S+9Q+5R,
$$

where $C=L+4$ on semantic and $2L+1$ otherwise. MO adds three global prefix operations and $15+9w+10h$ per visited pair of routed legs. An idle catch-up adds $w+3$ flat or $w+1$ scheduled operations. Load feedback adds $Le$ for sparse arms, and cosine/taper add 5/2 operations. Fixed-size clock metadata adds $3Le$ slots for MO. Sparse arms add $2Le$ for biases and current loads. Gradients remain fully allocated.

For Chord the head peaks at $2md+q(d+1+V+4)$. F peaks at $2md+(p+j+p-\log_2 z+1)s+z(h+I)+3\min(z,16)h$ for I=1 on fixed IDs and zero on semantic. G peaks at $2md$ plus its scratch. Let X be the maximum of these three. Add $m+\max(V,X)$ on fixed IDs or $\max(2V+4m,8V+W,6m+X)$ on semantic. In both cases also add $2m$ input/target slots, $2P$ parameter/gradient slots, state and metadata. TA replaces the Chord cache term with $L(m(6d+2)+T)+\max(2md+q(d+1+V),2md+\text{G scratch},4md+N-m)$. The expressions assume the evaluated tile and sequence shapes.

### Finite differences

Every physical model coordinate has a nonzero analytic derivative on its assigned witness. AdamW and v5-Opt share model coordinates. The V=32 fixed and mixture models also share a parameterization. For base token t the eight predictions come from $(a,u,t,a,v,t,t,t,u)$ with a, u, v the next three vocabulary IDs modulo V. Token rows and gate sources choose t to ensure coverage. For semantic tests a winning digit receives .35 on top of .01 times the initialized logits, targeting the next cell. Boosts are .35 and .55 when present. Test block length two exercises cross-block adjoints.

The assigned pair of experts gets +2.1 selection offsets, the others −2.1. Since the underlying logits lie in [−1,1], every tested expert and logit row gets an interior witness. Offsets change between witnesses only. Each call still reruns selection. The benchmark compares the actual selected sets for every token and layer and the digit winners at all four perturbations. This checks derivatives within smooth cells. It cannot establish smoothness across a switch.

$$
D_h=\frac{8(f(x+h)-f(x-h))-(f(x+2h)-f(x-2h))}{12h}.
$$

Spacing is .0005 above gradient magnitude $10^{-5}$ and .003 otherwise. If relative error exceeds $5\cdot10^{-7}$, select a refined spacing by agreement between two spacings plus a rounding penalty. Relative error uses the larger magnitude without a floor. A single Transformer coordinate required refinement. All extra probes also check the active sets.


|Witness|Arm|Checked|Skipped|Probe calls|Refined|Max relative|Max absolute|Worst coordinate|
|---|---|---|---|---|---|---|---|---|
|16|MO|2608|0|10432|0|2.78083e-07|3.19688e-12|3router 2 5|
|32|MO|2944|0|11776|0|2.34328e-07|2.92774e-12|0scan 0 0|
|24|MO|3044|0|12176|0|1.05092e-07|6.60272e-12|2G6b 5 1|
|mix|DO|1792|0|7168|0|2.50639e-07|2.75678e-12|0Fb 2 1|
|mix|WO|2944|0|11776|0|1.02205e-07|3.49684e-12|0router 4 7|
|mix|TA|10272|0|41128|1|6.18524e-08|3.18253e-10|1Gb 5 2|

### Operation and allocation witnesses

Three successive training steps per case. Each tuple gives total operations / visits / catches. Peak includes the model, optimizer, gradients, metadata and all tracked workspaces. Network is the third step excluding catch-up and optimizer. All exact equalities are executable assertions.

|Task|Arm|Rate|E|N|B|Step 1|Step 2|Step 3|P|Peak|Network|
|---|---|---|---|---|---|---|---|---|---|---|---|
|16|MO|flat|8|64|1|774377 / 30 / 0|775533 / 32 / 2|774519 / 32 / 0|2608|12060|744858|
|32|MO|cos|8|64|1|830484 / 32 / 0|830028 / 32 / 0|829876 / 32 / 0|2944|13396|796226|
|24|MO|taper|8|64|1|816137 / 32 / 0|824471 / 32 / 0|823000 / 32 / 0|3044|14060|787594|
|24|DO|taper|8|64|1|803350 / 0 / 0|811684 / 0 / 0|810213 / 0 / 0|1892|10060|787594|
|24|MA|taper|8|64|1|826433 / 32 / 0|834957 / 32 / 0|832916 / 31 / 0|3044|15520|787214|
|16|DA|cos|8|64|1|767623 / 0 / 0|767623 / 0 / 0|766711 / 0 / 0|1456|8776|744858|
|mix|WO|flat|8|64|1|1585588 / 0 / 0|1585740 / 0 / 0|1586044 / 0 / 0|2944|13236|1552850|
|mix|TA|flat|8|64|1|5034634 / 32 / 0|5034634 / 30 / 0|5034634 / 29 / 0|10272|87104|4880514|
|32|MO|flat|4|8|2|200375 / 16 / 0|200223 / 16 / 0|200375 / 16 / 0|2048|8564|176970|
|16|MO|cos|16|8|2|255670 / 38 / 0|255758 / 38 / 8|254606 / 36 / 6|4400|16564|218922|
|24|MO|taper|16|8|1|154116 / 35 / 0|154351 / 35 / 8|154879 / 36 / 5|4836|17764|113504|
|32|MO|flat|8|32|2|816463 / 32 / 0|817071 / 32 / 0|816767 / 32 / 0|2944|13396|783122|

### Event-clock oracles

Eight experts and two events per update with deliberately long gaps. Compare every weight and moment at every virtual step, including zeros and never-visited rows. “Changed” counts individual different binary64 weight encodings, even when the absolute difference is tiny. Moments agree bitwise with the eager event oracle. Deferred full replay has zero bit differences against ordinary global-time updates. The large dense discrepancies below compare ordinary dense to event semantics.

|Schedule|Visits|Idle|Catches|Longest gap|Catch ops|Compared|Changed event|Max event|Max product|Changed dense|Max dense|
|---|---|---|---|---|---|---|---|---|---|---|---|
|flat|384|1152|227|91|11577|73728|57321|2.66454e-15|4.44089e-16|72844|0.526844|
|cos|384|1152|227|91|11123|73728|59972|2.66454e-15|3.33067e-16|72909|0.515878|
|taper|256|768|133|91|6517|49152|37814|2.22045e-15|2.22045e-16|48268|0.526844|

Each idle expert incurred zero optimizer operations and zero optimizer writes on its idle step. A separate 40-step training test uses 16 experts, eight-token sequences and an eager twin. It compares loss, weights, moment arrays and selections, and checks packed bytes of every skipped expert including clocks before and after each step.

|Schedule|Steps|Skipped pairs|Catch-ups|Worst absolute difference|
|---|---|---|---|---|
|flat|40|1539|314|1.42109e-14|
|cos|40|1540|318|1.42109e-14|
|taper|40|1539|314|1.42109e-14|

### Identity probes

The E sweep trains 24 flat steps on V=32 with pilot seed 303. Each endpoint also passes 63 future-input interventions comparing unchanged prefix states and active sets. The large-E sweep exposes dead experts. Each E=8 Chord trial additionally gets a full-horizon probe. The exact integers are emitted in the trial and audit commands.

|E|CE64|Recall|H / ratio / dead|Max error|B_T|δ|Bit bound|
|---|---|---|---|---|---|---|---|
|4|1.665428|48/48|1.9749 / 1.3281 / 0|1.13186e-15|2.47586e-13|3.09482e-14|1.3818e-27|
|8|1.680523|48/48|2.6973 / 2.5208 / 0|1.01686e-15|2.32884e-13|2.91105e-14|1.22257e-27|
|16|1.715586|48/48|3.2957 / 3.7500 / 8|1.24582e-15|2.56049e-13|3.20061e-14|1.47789e-27|


|Case|Arm|Probes|Max error|Max B_T|Max δ|Max bit bound|
|---|---|---|---|---|---|---|
|16 flat|MO|8|1.29795e-15|2.27254e-13|2.84068e-14|1.16417e-27|
|16 flat|MA|8|1.42122e-15|2.71646e-13|3.39558e-14|1.66342e-27|
|16 flat|DO|8|1.08714e-15|2.65428e-13|3.31785e-14|1.58814e-27|
|16 flat|DA|8|1.44282e-15|2.81341e-13|3.51676e-14|1.78427e-27|
|16 cos|MO|8|1.86479e-15|2.80977e-13|3.51221e-14|1.77966e-27|
|16 cos|MA|8|1.1736e-15|2.46153e-13|3.07692e-14|1.36586e-27|
|16 cos|DO|8|1.58422e-15|2.96672e-13|3.7084e-14|1.98403e-27|
|16 cos|DA|8|1.31221e-15|2.60956e-13|3.26196e-14|1.53508e-27|
|32 flat|MO|8|1.09636e-15|2.55948e-13|3.19935e-14|1.47672e-27|
|32 flat|MA|8|5.98747e-15|6.80556e-13|8.50695e-14|1.04405e-26|
|32 flat|DO|8|1.75608e-15|2.93382e-13|3.66728e-14|1.94027e-27|
|32 flat|DA|8|5.35019e-15|5.82239e-13|7.27799e-14|7.64182e-27|
|32 cos|MO|8|1.6551e-15|3.03934e-13|3.79917e-14|2.08235e-27|
|32 cos|MA|8|2.5948e-15|4.66233e-13|5.82792e-14|4.90006e-27|
|32 cos|DO|8|1.52099e-15|3.01351e-13|3.76688e-14|2.0471e-27|
|32 cos|DA|8|3.84545e-15|4.89768e-13|6.1221e-14|5.40724e-27|
|24 taper|MO|8|1.05373e-15|2.04129e-13|2.55161e-14|9.39299e-28|
|24 taper|MA|8|3.40447e-15|5.03567e-13|6.29459e-14|5.71622e-27|
|24 taper|DO|8|1.27672e-15|2.3447e-13|2.93088e-14|1.23928e-27|
|24 taper|DA|8|2.21382e-15|3.93998e-13|4.92498e-14|3.49931e-27|
|mix flat|MO|8|1.9704e-15|3.77753e-13|4.72192e-14|3.2167e-27|
|mix flat|MA|8|1.22047e-14|9.02258e-13|1.12782e-13|1.83509e-26|
|mix flat|DO|8|2.63395e-15|4.47242e-13|5.59052e-14|4.50899e-27|
|mix flat|WO|8|2.55282e-15|4.37442e-13|5.46803e-14|4.31356e-27|

The following are the exact E-sweep outputs. In each certificate the last two fields are the integer mantissa and exponent of the dyadic bound.

```text
{"cert":[1.1318611570122643e-15,2.475855885437111e-13,3.0948198567963885e-14,1.3818003181205891e-27,"0x22d835fe7d7cf55d81444000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000851",-1071],"e":4,"prefixes":63,"result":{"ce":1.6654278575487933,"detail":[1.0,0.4635416666666667,0.2708333333333333,0.575],"health":[1.974861948763731,1.328125,0,null],"ok":true,"rec":[[48,48]]}}
{"cert":[1.0168587670590233e-15,2.32883989955133e-13,2.9110498744391624e-14,1.2225702721067895e-27,"0x20c687ae47d12d96a9ef400000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000085d",-1071],"e":8,"prefixes":63,"result":{"ce":1.680523430451139,"detail":[1.0,0.4739583333333333,0.2152777777777778,0.625],"health":[2.697349149123781,2.5208333333333335,0,null],"ok":true,"rec":[[48,48]]}}
{"cert":[1.245822228184685e-15,2.560490392607737e-13,3.200612990759671e-14,1.477885765667288e-27,"0x90248e31f3bd05f13a47b00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000217f",-1073],"e":16,"prefixes":63,"result":{"ce":1.7155862273122298,"detail":[1.0,0.4895833333333333,0.2222222222222222,0.625],"health":[3.2957201317545186,3.75,8,null],"ok":true,"rec":[[48,48]]}}
```

## Rig model and execution plan

The following is a capacity and service-demand calculation for the specified rig. The hardware numbers are scenario inputs supplied for this study. No installed devices, links, topology, instruction rates, kernel occupancy or sustained bandwidth were measured. The mixed-vendor placement takes inspiration from [Llaminar](https://github.com/Llaminar/llaminar), an inference runtime. The training protocol, optimizer traffic and timing model here are proposed extensions. No throughput figure is a demonstrated training rate.

|Resource|Baseline|Sensitivity or limit|
|---|---|---|
|Two RTX 3090|24 GB each, 936 GB/s GDDR6X each, 71 TFLOP/s each|142 tensor peak or 468 GB/s per card|
|Pair link|56 GB/s aggregate NVLink|24 GB/s PCIe|
|Four MI50|32 GB each, 1,024 GB/s HBM2 each, 26.8 FP16 TFLOP/s each|13.4 FP32 TFLOP/s or 512 GB/s per card|
|MI switch|Four equal peer links at 12 or 24 GB/s|Hold peer rate at 12 with 24 uplink|
|Cross-vendor|Zero direct P2P, two staged host legs|One shared service budget of 12 or 24 GB/s|
|Two CPU sockets combined|256 or 512 GB DDR, 160 GB/s, symmetric NUMA partition|80 GB/s aggregate|
|Delivered fraction of arithmetic rate|35% or 60% per island|Applied to executed MACs including replay|
|Storage|Two-byte weights, activations and rail cotangents, FP32 gradients, masters and moments|Eight-byte clock records per field|

Use decimal GB and TFLOP/s, lengths 4096, 32768, 131072. Treat two-byte storage as FP16 on MI50 and compatible FP16 or BF16 storage on CUDA with a fixed wire format. No native MI50 BF16 throughput assumption. A conversion or FP32 rail accumulation would change the model. RAM is total across sockets. Each socket services half the modeled payload. The aggregate resource rates assume favorable NUMA locality.

### Parameter budgets and dispatch

T denotes checkpointed Transformer MoE with AdamW, D all-active Chord with v5-Opt, M reversible Chord MoE with v5-Opt. The Transformer and M use matched abstract parameter budgets. These are exact sizes in a parametric cost model. Neither a layer-by-layer production tensor design nor a trained billion-parameter network has been constructed. In particular the same trunk budget need not implement a conventional full-rank Transformer at the specified width. Dense D uses the same **total** budget, a much harder memory comparison than active matching. D has no routed overflow path in this placement.

For total P, target active Q, layer count l, width d and e experts per layer set $w=256\lfloor(P-Q)/(256(e-2)l)\rfloor$, $C=P-elw$, $P_a=C+2lw$. The positive residual is assigned to the trunk including F, the bank, router and shared block. Rounding down w makes $P_a$ at least Q and less than $Q+256(e-2)l$. D sets $C=P_a=P$ and uses w only as the staging tile. Each M message carries half width $h=d/2$, T uses $h=d$. D uses $h=d/2$ for pair collectives. Equal routing is an explicit load assumption, with every expert visited once or more per update. A fixed set of four historically hot experts per layer runs on CUDA. Stable ties can use the first four IDs. B is the largest multiple of four of the remaining experts fitting the AMD allocation. Let H be the remainder. $P_A=C+4lw$, $P_B=Blw$, $P_H=Hlw$ for sparse models and $P_A=P$ for D.

1. Pin NUMA queues and double buffers, assign each layer-expert a fixed execution owner, and version weights, phase and selection offsets by update. Two CUDA persistent worker grids own the sharded rails, trunk and hot experts. They tile the prefix tree, finish F, then form a per-layer token permutation from the intact left rail. Overlap local shared and hot work with queued remote packets. No route tape persists into the next layer.
2. Use the ApportionedExperts placement for whole resident experts across the four AMD cards. Stage every inter-vendor packet through host RAM. Stripe ingress across the switch and hand off to the fixed owner by ROCm P2P. For TieredOverlay, keep cold two-byte weights in host memory, assign each a fixed AMD owner and prefetch once on forward and again on replay. Materialize any pending decay before first use. The base case has no idle expert. Drop the cold tile after use.
3. Run the reverse G on the same GPU with the same kernel, weights, tie rule, launch geometry and reduction order. Send inputs, return recomputed expert outputs, and exchange cotangents. Accumulate contributions in deterministic expert order before subtracting the increment. Recover F locally. Use explicit sequence numbers, bounded queues with completion fences, and separate host progress threads. A persistent grid must leave resources for transfers and avoid waiting for unscheduled blocks. Validate forward/replay route agreement on real low-precision kernels before relying on this plan.
4. Stream FP32 gradient tiles home after their last use. Perform CPU updates by owner, write cold weights in RAM and send resident two-byte refreshes. Fence before the next version is read. The roof assumes perfect pipelining wherever resources permit. Actual dependencies can serialize dispatch, recompute, synchronization and optimizer refresh. A single micro-batch is one update. Accumulation would need a different gradient-residency plan.

### Capacity formulas

Let M in formulas denote tokens per update, equal to N in the sweep. The 3090 allocation per card is $P_A+10^9+8w+M r$ bytes. Weight tensors are split evenly. Reserve 1 GB per used GPU for runtime and fixed scratch, and double-buffer one FP32 gradient tile. For Chord use $r=2d+12+2k(8+h)$, covering half the four-byte-per-coordinate rail pair, replicated ID/target/position words and two packet queues. For T use $r=(l+8)d+4(d/64)+2k(8+h)$, pricing layer checkpoints, adjoints and streamed workspace including attention statistics. Here k=2 for sparse and zero for D. The boundary alone for Chord totals $4Md$ bytes on the pair. The MI50 allocation per card is $P_B/2+10^9+12w$ with an additional double-buffered two-byte cold tile even if H=0. D leaves MI50 idle. Compute placement before considering host fit. Per-island totals are two and four times the per-card bytes respectively. Card limits are enforced individually.

Host state costs $S=12P$ for AdamW or $8P+4\lceil P/64\rceil$ for grouped v5-Opt. The latter optimistically assumes groups of 64 throughout. The scalar controller and small groups in the toy would increase this cost. Add $J=24le$ for M's clock, age and prefix snapshots, $2P_H$ for cold weights and 2 GB for pinned staging. No full gradient tensor resides on the CPU. The host holds all master weights and optimizer moments even for idle experts. The fit test is exact for these allocations. It omits allocator fragmentation and runtime growth beyond the specified reserves. No single number of pooled GPU gigabytes can substitute for all three tests.

### Work, communication and time

The forward/gradient matrix budget is $2P_a+4P_a=6P_a$ FLOPs per token. One replay adds $2P_a$, making $8P_a$ or **4/3** of that baseline. A **1.5×** multiplier instead costs $9P_a$. The sweep separately charges that stress case. Relative to the original $4P_a$ backward alone, adding a $2P_a$ replay does give 1.5×. Chord's exact toy accounting also contains scan endpoints, routing, nonlinearities and optimizer work. A production MAC count cannot price these exactly from P alone. T adds $16ld\,N(N+1)/(2N)=8ld(N+1)$ FLOPs per token for causal QK and PV with replay and two matrix gradients per product. The 9P sensitivity keeps this extra term fixed. T assumes streamed attention with no quadratic storage.

Write $R=Mkl(B+H)/e$ for off-island assignments, zero for D. A packet has $2h+8$ bytes, including a token and expert tag. Forward and reverse send x twice and return y twice in total. The VJP sends dy and returns dx. Thus dispatch and return each equal $3R(2h+8)$ before host staging. Let X be their sum. Cold prefetch costs $4P_H$ bytes. FP32 gradients cost $4P$ and refresh costs $2(P_A+P_B)$. The serialized common link budget is

$$
U=2X+4P_H+4P+2(P_A+P_B)=2X+6P+2P_H.
$$

Both cross-vendor legs consume service in this conservative single-queue abstraction. A system with independent simultaneous legs may have a lower critical time. Counting just one transfer and assuming free direct peer access would miss host traffic. The peer switch carries $3X/4$ under uniform striping, shared across four links. The pair budget is six two-rank full reductions, each with aggregate $4Mhl$ bytes across layers. These are declared collective costs, without a claim of measured implementation efficiency.

The memory service budgets in bytes are

* CUDA $16P_A+12dlM+X+24Mhl$.
* AMD $16P_B+18P_H+X+3X/4$.
* DDR $2(S+J)+12P+2P_H+2X$.

The GPU coefficients charge three parameter reads, gradient write and read, and refresh. Cold weights have an extra load. CUDA adds a rail-stream allowance. DDR charges state read/write, gradient landing and consumption, refreshed weight production and transfer, cold replacement and two reads, and host staging. Repeated tile misses, attention IO beyond the allowance, packet padding, metadata, NUMA interconnects, dispatch latency and CPU arithmetic have no independently measured price. The modeled ceilings can be optimistic.

Price AMD arithmetic on $Rw/M$ active parameters and CUDA on the rest plus attention. Use the slower arithmetic time as $T_{comp}=cM$. For bandwidth b, $T_{comm}=U/b$ and $\rho=T_{comm}/T_{comp}$. At fixed N put $u=2X/M$ and $F=6P+2P_H$. If $bc\le u$ no finite batch hides the traffic. Otherwise

$$
M^*=\left\lceil F/(bc-u)\right\rceil .
$$

The executable checks both neighboring integer inequalities, rounds up to whole N-token sequences, and tests memory again. The threshold concerns the common PCIe queue alone. It is necessary for full bandwidth overlap in this abstraction and insufficient to guarantee scheduling overlap. The fastest service estimate takes the maximum of eight time demands, CUDA and ROCm compute, GDDR, HBM, DDR, PCIe, NV pair and MI peers. A serialized scenario adds them all. Both ignore unpriced stalls. Neither is a guaranteed achieved rate. For service time T, throughput is $M/T$ and days for Z tokens are $ZT/(86400M)$. The command emits exact rational seconds, ratios, rates and days. Values for OOM rows describe counterfactual service demand only.
### Worked example at 30B

At 32,768 tokens, M needs **10,768,505,856 bytes on the 3090 pair, 56,910,641,152 bytes on the MI50 clique and 243,875,049,152 bytes on the host**. A 256 GB host has just 12,124,950,848 modeled bytes left. Unmodeled allocations can consume that margin. Moving cold weights elsewhere would not change the dominant 241,875,000,000 bytes for masters and moments.

There are 1,966,080 off-island assignments. Each of the six vectors costs 3,080 bytes including its tag. Two host legs cost 72,666,316,800 bytes plus 120,000,000,000 gradient and 60,000,000,000 refresh bytes. The common link must carry **252,666,316,800 bytes per update**, even though only 3,000,331,264 coefficients are active per token. The 24 GB/s service time is exactly 10.5277632 seconds. At 35% utilization CUDA takes 11.5185600 seconds, ROCm 5.7048616, DDR 5.7276026, the NV pair .6902626, the MI peers .2838528, GDDR .0937944 and HBM .1175885. The largest demand sets the ideal ceiling. Summing all eight instead gives roughly 34.66 seconds.

The first bottleneck to test is host refresh. Holding the dispatch stream fixed, even eliminating the entire optimizer transfer would save at most 7.5 seconds of PCIe service on Gen4. With perfect overlap the peak rate at 35% would not change because CUDA already takes longer. The same optimization could matter greatly for serialized or Gen3 execution. Hardware measurements need both utilization and overlap.


### Exact shapes and placement

A/B/H gives CUDA, resident AMD and host experts per layer. The listed lower-bound and replay FLOPs per token are matrix work for M and the non-attention part of T. For D the two columns are 6 and 8 times nominal parameters.

|Billion|d|l|A/B/H|w|C|Active|6 active|8 active|MI active|
|---|---|---|---|---|---|---|---|---|---|
|1|1024|16|4/12/0|3124992|200002048|300001792|1800010752|2400014336|74999808|
|7|2048|24|4/28/0|7985920|866813440|1250137600|7500825600|10001100800|335408640|
|30|3072|32|4/60/0|13608704|2129374208|3000331264|18001987584|24002650112|816522240|
|80|4096|40|4/48/12|30241792|2581012480|5000355840|30002135040|40002846720|2268134400|
|120|5120|48|4/68/56|18518272|6223736832|8001490944|48008945664|64011927552|1722199296|
|235|6144|64|4/32/92|27653632|8461446656|12001111552|72006669312|96008892416|3429050368|

### Residency and traffic by configuration

All entries except size, length, FLOPs/token and fit codes are integer bytes. NV and MI give **one card** of the corresponding island. RAM is combined. The final columns give the over-capacity resource or OK with 256 and 512 GB of RAM. Values are exact under the declared reserves.

|Model|Billion|N|FLOPs/token|NV/card|MI/card|RAM|Chord rails|Uplink|256|512|
|---|---|---|---|---|---|---|---|---|---|---|
|T|1|4096|2937016320|1542835200|1337499136|14000000000|0|8425356288|OK|OK|
|D|1|4096|8000000000|2033437696|0|10062500000|16777216|6000000000|OK|OK|
|M|1|4096|2400014336|1441958912|1337499136|10062506144|16777216|7217396736|OK|OK|
|T|1|32768|6695112704|2367671296|1337499136|14000000000|0|25402850304|OK|OK|
|D|1|32768|8000000000|2092502016|0|10062500000|134217728|6000000000|OK|OK|
|M|1|32768|2400014336|1560660992|1337499136|10062506144|134217728|15739173888|OK|OK|
|T|1|131072|19580014592|5195680768|1337499136|14000000000|0|83611401216|OK|OK|
|D|1|131072|8000000000|2295008256|0|10062500000|536870912|6000000000|OK|OK|
|M|1|131072|2400014336|1967639552|1337499136|10062506144|536870912|44956695552|OK|OK|
|T|7|4096|11612106752|2999994368|3779100160|86000000000|0|50472231936|OK|OK|
|D|7|4096|56000000000|8080713728|0|58437500000|33554432|42000000000|OK|OK|
|M|7|4096|10001100800|2731083776|3779100160|58437518432|33554432|46244373504|OK|OK|
|T|7|32768|22886395904|5118511104|3779100160|86000000000|0|109777855488|OK|OK|
|D|7|32768|56000000000|8198498304|0|58437500000|268435456|42000000000|OK|OK|
|M|7|32768|10001100800|2967226368|3779100160|58437518432|268435456|75954988032|OK|OK|
|T|7|131072|61541101568|12381997056|3779100160|86000000000|0|313111421952|OK|OK|
|D|7|131072|56000000000|8602331136|0|58437500000|1073741824|42000000000|OK|OK|
|M|7|131072|10001100800|3776858112|3779100160|58437518432|1073741824|177819952128|OK|OK|
|T|30|4096|27224662016|5534723584|14227660288|362000000000|0|198142986240|RAM|OK|
|D|30|4096|240000000000|31134084608|0|243875000000|50331648|180000000000|NV|NV|
|M|30|4096|24002650112|5030669824|14227660288|243875049152|50331648|189083289600|OK|OK|
|T|30|32768|49773240320|9416683008|14227660288|362000000000|0|325143889920|RAM|OK|
|D|30|32768|240000000000|31310589440|0|243875000000|402653184|180000000000|NV|NV|
|M|30|32768|24002650112|5384252928|14227660288|243875049152|402653184|252666316800|OK|OK|
|T|30|131072|127082651648|22726258176|14227660288|362000000000|0|760575559680|RAM|OK|
|D|30|131072|240000000000|31915748864|0|243875000000|1610612736|180000000000|NV|NV|
|M|30|131072|24002650112|6596537856|14227660288|243875049152|1610612736|470665267200|OK|OK|
|T|80|4096|45372866560|9535228416|30395021824|991032120320|0|539260600320|RAM|RAM|
|D|80|4096|640000000000|81275537920|0|647000000000|67108864|480000000000|NV+RAM|NV+RAM|
|M|80|4096|40002846720|8728922624|30395021824|676032181760|67108864|524161105920|RAM|RAM|
|T|80|32768|82953830400|15650392576|30395021824|991032120320|0|750859960320|RAM|RAM|
|D|80|32768|640000000000|81510763008|0|647000000000|536870912|480000000000|NV+RAM|NV+RAM|
|M|80|32768|40002846720|9199946240|30395021824|676032181760|536870912|630064005120|RAM|RAM|
|T|80|131072|211802849280|36616669696|30395021824|991032120320|0|1476343480320|NV+RAM|NV+RAM|
|D|80|131072|640000000000|82317249024|0|647000000000|2147483648|480000000000|NV+RAM|NV+RAM|
|M|80|131072|40002846720|10814884352|30395021824|676032181760|2147483648|993159659520|RAM|RAM|
|T|120|4096|72066957312|12187124224|31444039168|1541554230272|0|866399232000|RAM|RAM|
|D|120|4096|960000000000|121190138368|0|969500000000|83886080|720000000000|NV+RAM|NV+RAM|
|M|120|4096|64011927552|11011457536|31444039168|1069054377728|83886080|842995015680|RAM|RAM|
|T|120|32768|128438403072|21005255168|31444039168|1541554230272|0|1194314244096|RAM|RAM|
|D|120|32768|960000000000|121484083712|0|969500000000|671088640|720000000000|NV+RAM|NV+RAM|
|M|120|32768|64011927552|11599921664|31444039168|1069054377728|671088640|1007080513536|RAM|RAM|
|T|120|131072|321711931392|51238846976|31444039168|1541554230272|0|2318594285568|NV+RAM|NV+RAM|
|D|120|131072|960000000000|122491896320|0|969500000000|2684354560|720000000000|NV+RAM|NV+RAM|
|M|120|131072|64011927552|13617512960|31444039168|1069054377728|2684354560|1569659363328|RAM|RAM|
|T|235|4096|108896940032|18676312064|29649162752|3147649170432|0|1810591421440|RAM|RAM|
|D|235|4096|1880000000000|236271609856|0|1896687500000|100663296|1410000000000|NV+RAM|NV+RAM|
|M|235|4096|96008892416|16862849024|29649162752|2222336867040|100663296|1773144675328|RAM|RAM|
|T|235|32768|199091253248|32076457984|29649162752|3147649170432|0|2335187178496|NV+RAM|NV+RAM|
|D|235|32768|1880000000000|236624275456|0|1896687500000|805306368|1410000000000|NV+RAM|NV+RAM|
|M|235|32768|96008892416|17568753664|29649162752|2222336867040|805306368|2035613209600|RAM|RAM|
|T|235|131072|508328898560|78019815424|29649162752|3147649170432|0|4133801202688|NV+RAM|NV+RAM|
|D|235|131072|1880000000000|237833414656|0|1896687500000|3221225472|1410000000000|NV+RAM|NV+RAM|
|M|235|131072|96008892416|19988998144|29649162752|2222336867040|3221225472|2935505327104|RAM|RAM|

### PCIe decomposition

One-leg dispatch and one-leg return are equal. Each crosses the host twice in the uplink total. Prefetch covers forward plus replay. Gradients and refresh in this table apply to both T and M. D has zero dispatch and prefetch, 4P gradient bytes and 2P refresh bytes. The final two columns vary the mixture working set without freeing any resident state. The middle case visits the largest power of two ≤4+B/2 with four hot experts and the rest resident on AMD. The hot-only case visits four on CUDA. Only visited experts synchronize. The rig command also charges an extra two-byte upload per returning resident expert coefficient in a cold-start variant. These are routing sensitivities, without a quality claim.

|Billion|N|T one way|M one way|Prefetch|Grad|Refresh|Middle E|Middle U|Hot-only U|
|---|---|---|---|---|---|---|---|---|---|
|1|4096|606339072|304349184|0|4000000000|2000000000|8|4411603968|2400009216|
|1|32768|4850712576|2434793472|0|4000000000|2000000000|8|10092788736|2400009216|
|1|131072|19402850304|9739173888|0|4000000000|2000000000|8|29571136512|2400009216|
|7|4096|2118057984|1061093376|0|28000000000|14000000000|16|27238474752|9800770560|
|7|32768|16944463872|8488747008|0|28000000000|14000000000|16|52704715776|9800770560|
|7|131072|67777855488|33954988032|0|28000000000|14000000000|16|140017542144|9800770560|
|30|4096|4535746560|2270822400|0|120000000000|60000000000|32|104865859584|23227729920|
|30|32768|36285972480|18166579200|0|120000000000|60000000000|32|164210018304|23227729920|
|30|131072|145143889920|72666316800|0|120000000000|60000000000|32|367675705344|23227729920|
|80|4096|7557120000|3782246400|58064240640|320000000000|130967879680|16|143717744640|44518195200|
|80|32768|60456960000|30257971200|58064240640|320000000000|130967879680|16|228440064000|44518195200|
|80|131072|241827840000|121031884800|58064240640|320000000000|130967879680|16|518916587520|44518195200|
|120|4096|11711250432|5860196352|199108460544|480000000000|140445769728|32|229179138048|58675470336|
|120|32768|93690003456|46881570816|199108460544|480000000000|140445769728|32|377385394176|58675470336|
|120|131072|374760013824|187526283264|199108460544|480000000000|140445769728|32|885521129472|58675470336|
|235|4096|18735562752|9373876224|651298340864|940000000000|144350829568|16|249701372928|93244658688|
|235|32768|149884502016|74991009792|651298340864|940000000000|144350829568|16|452902818816|93244658688|
|235|131072|599538008064|299964039168|651298340864|940000000000|144350829568|16|1149593490432|93244658688|

### Overlap and rate grid

Each cell gives **dominant service · ρ · minimum tokens · roof tokens/s**. P is PCIe, C CUDA and R ROCm. ∞ means no finite M works. A dagger means overlap cannot fit with whole sequences and 512 GB RAM. OOM overrides every computed service regime. Rates in OOM rows are counterfactual. The columns identify GB/s and utilization percent. The separate fit table identifies any additional failures at 256 GB.

|Model|Billion|N|512|12 / 35|12 / 60|24 / 35|24 / 60|
|---|---|---|---|---|---|---|---|
|T|1|4096|OK|P · 3.65 · ∞† · 5833.82|P · 6.25 · ∞† · 5833.82|P · 1.82 · 11186 · 11667.64|P · 3.12 · 90653 · 11667.64|
|D|1|4096|OK|C · 0.76 · 3107 · 6212.50|P · 1.30 · 5325 · 8192.00|C · 0.38 · 1554 · 6212.50|C · 0.65 · 2663 · 10650.00|
|M|1|4096|OK|P · 4.05 · 43670 · 6810.21|P · 6.95 · ∞† · 6810.21|P · 2.03 · 10490 · 13620.42|P · 3.48 · 28595 · 13620.42|
|T|1|32768|OK|C · 0.53 · 6822 · 8154.07|C · 0.90 · 22528 · 13978.41|C · 0.26 · 2552 · 8154.07|C · 0.45 · 5335 · 13978.41|
|D|1|32768|OK|C · 0.09 · 3107 · 6212.50|C · 0.16 · 5325 · 10650.00|C · 0.05 · 1554 · 6212.50|C · 0.08 · 2663 · 10650.00|
|M|1|32768|OK|P · 1.11 · 43670 · 24983.27|P · 1.89 · ∞† · 24983.27|C · 0.55 · 10490 · 27610.87|C · 0.95 · 28595 · 47332.92|
|T|1|131072|OK|C · 0.14 · 1504 · 2618.54|C · 0.24 · 2884 · 4488.93|C · 0.07 · 700 · 2618.54|C · 0.12 · 1263 · 4488.93|
|D|1|131072|OK|C · 0.02 · 3107 · 6212.50|C · 0.04 · 5325 · 10650.00|C · 0.01 · 1554 · 6212.50|C · 0.02 · 2663 · 10650.00|
|M|1|131072|OK|C · 0.79 · 43670 · 27610.87|P · 1.35 · ∞† · 34986.20|C · 0.39 · 10490 · 27610.87|C · 0.68 · 28595 · 47332.92|
|T|7|4096|OK|P · 5.72 · 480329† · 973.84|P · 9.80 · ∞† · 973.84|P · 2.86 · 18723 · 1947.68|P · 4.90 · 94013 · 1947.68|
|D|7|4096|OK|C · 0.76 · 3107 · 887.50|P · 1.30 · 5325 · 1170.29|C · 0.38 · 1554 · 887.50|C · 0.65 · 2663 · 1521.43|
|M|7|4096|OK|P · 6.39 · 57483 · 1062.88|P · 10.95 · ∞† · 1062.88|P · 3.19 · 16817 · 2125.75|P · 5.48 · 40971 · 2125.75|
|T|7|32768|OK|C · 0.69 · 14949 · 2460.02|P · 1.18 · 54048 · 3581.92|C · 0.34 · 5464 · 2460.02|C · 0.59 · 11594 · 4217.17|
|D|7|32768|OK|C · 0.09 · 3107 · 887.50|C · 0.16 · 5325 · 1521.43|C · 0.05 · 1554 · 887.50|C · 0.08 · 2663 · 1521.43|
|M|7|32768|OK|P · 1.31 · 57483 · 5176.96|P · 2.25 · ∞† · 5176.96|C · 0.66 · 16817 · 6791.63|P · 1.12 · 40971 · 10353.92|
|T|7|131072|OK|C · 0.17 · 3459 · 844.41|C · 0.29 · 6751 · 1447.56|C · 0.08 · 1594 · 844.41|C · 0.14 · 2895 · 1447.56|
|D|7|131072|OK|C · 0.02 · 3107 · 887.50|C · 0.04 · 5325 · 1521.43|C · 0.01 · 1554 · 887.50|C · 0.02 · 2663 · 1521.43|
|M|7|131072|OK|C · 0.77 · 57483 · 6791.63|P · 1.32 · ∞† · 8845.26|C · 0.38 · 16817 · 6791.63|C · 0.66 · 40971 · 11642.79|
|T|30|4096|OK|P · 9.68 · 317610† · 248.06|P · 16.60 · ∞† · 248.06|P · 4.84 · 32358 · 496.13|P · 8.30 · 128624 · 496.13|
|D|30|4096|NV|C · 0.76 · 3107† · 207.08|P · 1.30 · 5325† · 273.07|C · 0.38 · 1554† · 207.08|C · 0.65 · 2663† · 355.00|
|M|30|4096|OK|P · 10.94 · 89972 · 259.95|P · 18.76 · 740650 · 259.95|P · 5.47 · 28945 · 519.90|P · 9.38 · 66577 · 519.90|
|T|30|32768|OK|C · 0.95 · 29945 · 1149.37|P · 1.63 · 108379 · 1209.36|C · 0.48 · 10942 · 1149.37|C · 0.81 · 23223 · 1970.35|
|D|30|32768|NV|C · 0.09 · 3107† · 207.08|C · 0.16 · 5325† · 355.00|C · 0.05 · 1554† · 207.08|C · 0.08 · 2663† · 355.00|
|M|30|32768|OK|P · 1.83 · 89972 · 1556.27|P · 3.13 · 740650 · 1556.27|C · 0.91 · 28945 · 2844.80|P · 1.57 · 66577 · 3112.53|
|T|30|131072|OK|C · 0.20 · 7295 · 412.28|C · 0.34 · 14344 · 706.76|C · 0.10 · 3347 · 412.28|C · 0.17 · 6096 · 706.76|
|D|30|131072|NV|C · 0.02 · 3107† · 207.08|C · 0.04 · 5325† · 355.00|C · 0.01 · 1554† · 207.08|C · 0.02 · 2663† · 355.00|
|M|30|131072|OK|C · 0.85 · 89972 · 2844.80|P · 1.46 · 740650 · 3341.79|C · 0.43 · 28945 · 2844.80|C · 0.73 · 66577 · 4876.80|
|T|80|4096|RAM|P · 20.03 · ∞† · 91.15|P · 34.33 · ∞† · 91.15|P · 10.01 · 88248† · 182.29|P · 17.17 · 1756493† · 182.29|
|D|80|4096|NV+RAM|C · 0.76 · 3107† · 77.66|P · 1.30 · 5325† · 102.40|C · 0.38 · 1554† · 77.66|C · 0.65 · 2663† · 133.12|
|M|80|4096|RAM|P · 22.05 · 241279† · 93.77|P · 37.80 · ∞† · 93.77|P · 11.03 · 64329† · 187.55|P · 18.90 · 165434† · 187.55|
|T|80|32768|RAM|P · 1.46 · 61567† · 523.69|P · 2.51 · 291210† · 523.69|C · 0.73 · 21285† · 766.87|P · 1.26 · 46804† · 1047.38|
|D|80|32768|NV+RAM|C · 0.09 · 3107† · 77.66|C · 0.16 · 5325† · 133.12|C · 0.05 · 1554† · 77.66|C · 0.08 · 2663† · 133.12|
|M|80|32768|RAM|P · 3.31 · 241279† · 624.09|P · 5.68 · ∞† · 624.09|P · 1.66 · 64329† · 1248.18|P · 2.84 · 165434† · 1248.18|
|T|80|131072|NV+RAM|C · 0.24 · 12927† · 256.64|C · 0.41 · 25585† · 439.95|C · 0.12 · 5910† · 256.64|C · 0.21 · 10792† · 439.95|
|D|80|131072|NV+RAM|C · 0.02 · 3107† · 77.66|C · 0.04 · 5325† · 133.12|C · 0.01 · 1554† · 77.66|C · 0.02 · 2663† · 133.12|
|M|80|131072|RAM|P · 1.31 · 241279† · 1583.70|P · 2.24 · ∞† · 1583.70|R · 0.65 · 64329† · 2067.78|P · 1.12 · 165434† · 3167.39|
|T|120|4096|RAM|P · 15.03 · 310776† · 56.73|P · 25.76 · ∞† · 56.73|P · 7.51 · 49043† · 113.46|P · 12.88 · 164478† · 113.46|
|D|120|4096|NV+RAM|C · 0.76 · 3107† · 51.77|P · 1.30 · 5325† · 68.27|C · 0.38 · 1554† · 51.77|C · 0.65 · 2663† · 88.75|
|M|120|4096|RAM|P · 16.97 · 127933† · 58.31|P · 29.09 · 605996† · 58.31|P · 8.48 · 44217† · 116.61|P · 14.54 · 97246† · 116.61|
|T|120|32768|RAM|P · 1.32 · 50441† · 329.24|P · 2.26 · 173906† · 329.24|C · 0.66 · 18655† · 433.45|P · 1.13 · 39285† · 658.48|
|D|120|32768|NV+RAM|C · 0.09 · 3107† · 51.77|C · 0.16 · 5325† · 88.75|C · 0.05 · 1554† · 51.77|C · 0.08 · 2663† · 88.75|
|M|120|32768|RAM|P · 2.53 · 127933† · 390.45|P · 4.34 · 605996† · 390.45|P · 1.27 · 44217† · 780.90|P · 2.17 · 97246† · 780.90|
|T|120|131072|NV+RAM|C · 0.24 · 13027† · 161.40|C · 0.41 · 25664† · 276.68|C · 0.12 · 5971† · 161.40|C · 0.20 · 10884† · 276.68|
|D|120|131072|NV+RAM|C · 0.02 · 3107† · 51.77|C · 0.04 · 5325† · 88.75|C · 0.01 · 1554† · 51.77|C · 0.02 · 2663† · 88.75|
|M|120|131072|RAM|C · 0.99 · 127933† · 989.36|P · 1.69 · 605996† · 1002.04|C · 0.49 · 44217† · 989.36|C · 0.85 · 97246† · 1696.05|
|T|235|4096|RAM|P · 22.47 · 1264076† · 27.15|P · 38.53 · ∞† · 27.15|P · 11.24 · 82483† · 54.29|P · 19.26 · 373153† · 54.29|
|D|235|4096|NV+RAM|C · 0.76 · 3107† · 26.44|P · 1.30 · 5325† · 34.86|C · 0.38 · 1554† · 26.44|C · 0.65 · 2663† · 45.32|
|M|235|4096|RAM|P · 26.14 · 234436† · 27.72|P · 44.82 · 3440442† · 27.72|P · 13.07 · 72436† · 55.44|P · 22.41 · 170779† · 55.44|
|T|235|32768|NV+RAM|P · 1.72 · 74973† · 168.39|P · 2.95 · 295136† · 168.39|C · 0.86 · 26869† · 289.53|P · 1.47 · 57744† · 336.77|
|D|235|32768|NV+RAM|C · 0.09 · 3107† · 26.44|C · 0.16 · 5325† · 45.32|C · 0.05 · 1554† · 26.44|C · 0.08 · 2663† · 45.32|
|M|235|32768|RAM|P · 3.75 · 234436† · 193.17|P · 6.43 · 3440442† · 193.17|P · 1.88 · 72436† · 386.34|P · 3.22 · 170779† · 386.34|
|T|235|131072|NV+RAM|C · 0.27 · 17745† · 103.35|C · 0.47 · 35110† · 177.17|C · 0.14 · 8114† · 103.35|C · 0.23 · 14814† · 177.17|
|D|235|131072|NV+RAM|C · 0.02 · 3107† · 26.44|C · 0.04 · 5325† · 45.32|C · 0.01 · 1554† · 26.44|C · 0.02 · 2663† · 45.32|
|M|235|131072|RAM|P · 1.35 · 234436† · 535.81|P · 2.32 · 3440442† · 535.81|C · 0.68 · 72436† · 724.74|P · 1.16 · 170779† · 1071.61|

### Days and serialized service on fitting cases

Only 512 GB fits are shown. The 256 GB scenario additionally excludes T at 30B. Seconds and days below are rounded. Times exclude downtime and evaluation. “Serial” sums service demands. “Roof” uses their maximum. A real schedule can be slower than both. The rig command also emits the eight rational component times and counterfactual time demands for every OOM row.

|Model|Billion|N|GB/s|%|Roof s|Serial s|Roof tok/s|Serial tok/s|Roof 100B d|Roof 1T d|Serial 100B d|Serial 1T d|
|---|---|---|---|---|---|---|---|---|---|---|---|---|
|T|1|4096|12|35|0.7021|1.2563|5833.82|3260.36|198.4|1984.0|355.0|3549.9|
|T|1|4096|12|60|0.7021|1.1488|5833.82|3565.58|198.4|1984.0|324.6|3246.1|
|T|1|4096|24|35|0.3511|0.8958|11667.64|4572.58|99.2|992.0|253.1|2531.2|
|T|1|4096|24|60|0.3511|0.7882|11667.64|5196.45|99.2|992.0|222.7|2227.3|
|D|1|4096|12|35|0.6593|1.3589|6212.50|3014.24|186.3|1863.0|384.0|3839.8|
|D|1|4096|12|60|0.5000|1.0842|8192.00|3778.01|141.3|1412.9|306.4|3063.5|
|D|1|4096|24|35|0.6593|1.1089|6212.50|3693.80|186.3|1863.0|313.3|3133.4|
|D|1|4096|24|60|0.3846|0.8342|10650.00|4910.27|108.7|1086.8|235.7|2357.1|
|M|1|4096|12|35|0.6014|1.0298|6810.21|3977.52|170.0|1699.5|291.0|2909.9|
|M|1|4096|12|60|0.6014|0.9407|6810.21|4354.28|170.0|1699.5|265.8|2658.1|
|M|1|4096|24|35|0.3007|0.7243|13620.42|5655.06|85.0|849.8|204.7|2046.7|
|M|1|4096|24|60|0.3007|0.6352|13620.42|6448.32|85.0|849.8|179.5|1794.9|
|T|1|32768|12|35|4.0186|7.4129|8154.07|4420.42|141.9|1419.4|261.8|2618.3|
|T|1|32768|12|60|2.3442|5.5201|13978.41|5936.11|82.8|828.0|195.0|1949.8|
|T|1|32768|24|35|4.0186|6.2786|8154.07|5218.98|141.9|1419.4|221.8|2217.7|
|T|1|32768|24|60|2.3442|4.3859|13978.41|7471.26|82.8|828.0|154.9|1549.1|
|D|1|32768|12|35|5.2745|6.0808|6212.50|5388.78|186.3|1863.0|214.8|2147.8|
|D|1|32768|12|60|3.0768|3.8831|10650.00|8438.70|108.7|1086.8|137.2|1371.5|
|D|1|32768|24|35|5.2745|5.8308|6212.50|5619.83|186.3|1863.0|206.0|2059.5|
|D|1|32768|24|60|3.0768|3.6331|10650.00|9019.39|108.7|1086.8|128.3|1283.2|
|M|1|32768|12|35|1.3116|3.4675|24983.27|9450.05|46.3|463.3|122.5|1224.8|
|M|1|32768|12|60|1.3116|2.7547|24983.27|11895.45|46.3|463.3|97.3|973.0|
|M|1|32768|24|35|1.1868|2.7737|27610.87|11814.03|41.9|419.2|98.0|979.7|
|M|1|32768|24|60|0.6923|2.0608|47332.92|15900.44|24.5|244.5|72.8|727.9|
|T|1|131072|12|35|50.0553|61.4401|2618.54|2133.33|442.0|4420.0|542.5|5425.4|
|T|1|131072|12|60|29.1989|39.7104|4488.93|3300.70|257.8|2578.4|350.7|3506.6|
|T|1|131072|24|35|50.0553|57.6531|2618.54|2273.46|442.0|4420.0|509.1|5091.0|
|T|1|131072|24|60|29.1989|35.9234|4488.93|3648.65|257.8|2578.4|317.2|3172.1|
|D|1|131072|12|35|21.0981|22.2701|6212.50|5885.55|186.3|1863.0|196.7|1966.5|
|D|1|131072|12|60|12.3072|13.4793|10650.00|9723.97|108.7|1086.8|119.0|1190.3|
|D|1|131072|24|35|21.0981|22.0201|6212.50|5952.37|186.3|1863.0|194.4|1944.4|
|D|1|131072|24|60|12.3072|13.2293|10650.00|9907.73|108.7|1086.8|116.8|1168.2|
|M|1|131072|12|35|4.7471|11.8253|27610.87|11083.99|41.9|419.2|104.4|1044.2|
|M|1|131072|12|60|3.7464|8.9740|34986.20|14605.70|33.1|330.8|79.2|792.4|
|M|1|131072|24|35|4.7471|9.8000|27610.87|13374.73|41.9|419.2|86.5|865.4|
|M|1|131072|24|60|2.7692|6.9487|47332.92|18862.91|24.5|244.5|61.4|613.6|
|T|7|4096|12|35|4.2060|7.0581|973.84|580.33|1188.5|11885.0|1994.4|19944.1|
|T|7|4096|12|60|4.2060|6.6294|973.84|617.85|1188.5|11885.0|1873.3|18732.8|
|T|7|4096|24|35|2.1030|4.9220|1947.68|832.18|594.2|5942.5|1390.8|13908.1|
|T|7|4096|24|60|2.1030|4.4933|1947.68|911.57|594.2|5942.5|1269.7|12696.8|
|D|7|4096|12|35|4.6152|9.4512|887.50|433.38|1304.1|13041.2|2670.6|26706.4|
|D|7|4096|12|60|3.5000|7.5282|1170.29|544.09|989.0|9890.0|2127.3|21272.5|
|D|7|4096|24|35|4.6152|7.7012|887.50|531.86|1304.1|13041.2|2176.1|21761.4|
|D|7|4096|24|60|2.6922|5.7782|1521.43|708.87|760.7|7607.4|1632.8|16327.5|
|M|7|4096|12|35|3.8537|6.1226|1062.88|669.00|1088.9|10889.4|1730.1|17300.5|
|M|7|4096|12|60|3.8537|5.7492|1062.88|712.44|1088.9|10889.4|1624.6|16245.6|
|M|7|4096|24|35|1.9268|4.1791|2125.75|980.11|544.5|5444.7|1180.9|11809.0|
|M|7|4096|24|60|1.9268|3.8058|2125.75|1076.25|544.5|5444.7|1075.4|10754.0|
|T|7|32768|12|35|13.3202|28.1287|2460.02|1164.93|470.5|4704.9|993.5|9935.4|
|T|7|32768|12|60|9.1482|21.6022|3581.92|1516.89|323.1|3231.2|763.0|7630.2|
|T|7|32768|24|35|13.3202|23.2899|2460.02|1406.96|470.5|4704.9|822.6|8226.3|
|T|7|32768|24|60|7.7701|16.7633|4217.17|1954.74|274.5|2744.5|592.1|5921.0|
|D|7|32768|12|35|36.9217|42.0778|887.50|778.75|1304.1|13041.2|1486.2|14862.4|
|D|7|32768|12|60|21.5377|26.6937|1521.43|1227.55|760.7|7607.4|942.9|9428.6|
|D|7|32768|24|35|36.9217|40.3278|887.50|812.54|1304.1|13041.2|1424.4|14244.3|
|D|7|32768|24|60|21.5377|24.9437|1521.43|1313.68|760.7|7607.4|881.0|8810.4|
|M|7|32768|12|35|6.3296|15.6228|5176.96|2097.45|223.6|2235.7|551.8|5518.2|
|M|7|32768|12|60|6.3296|12.6360|5176.96|2593.22|223.6|2235.7|446.3|4463.2|
|M|7|32768|24|35|4.8248|12.3253|6791.63|2658.59|170.4|1704.2|435.3|4353.5|
|M|7|32768|24|60|3.1648|9.3386|10353.92|3508.88|111.8|1117.8|329.9|3298.5|
|T|7|131072|12|35|155.2236|199.1276|844.41|658.23|1370.7|13706.7|1758.4|17583.6|
|T|7|131072|12|60|90.5471|130.5454|1447.56|1004.03|799.6|7995.6|1152.8|11527.6|
|T|7|131072|24|35|155.2236|185.0223|844.41|708.41|1370.7|13706.7|1633.8|16338.1|
|T|7|131072|24|60|90.5471|116.4401|1447.56|1125.66|799.6|7995.6|1028.2|10282.0|
|D|7|131072|12|35|147.6868|153.9402|887.50|851.45|1304.1|13041.2|1359.3|13593.4|
|D|7|131072|12|60|86.1506|92.4040|1521.43|1418.47|760.7|7607.4|816.0|8159.6|
|D|7|131072|24|35|147.6868|152.1902|887.50|861.24|1304.1|13041.2|1343.9|13438.9|
|D|7|131072|24|60|86.1506|90.6540|1521.43|1445.85|760.7|7607.4|800.5|8005.0|
|M|7|131072|12|35|19.2991|48.1949|6791.63|2719.63|170.4|1704.2|425.6|4255.8|
|M|7|131072|12|60|14.8183|36.2479|8845.26|3615.99|130.9|1308.5|320.1|3200.8|
|M|7|131072|24|35|19.2991|40.2551|6791.63|3256.03|170.4|1704.2|355.5|3554.7|
|M|7|131072|24|60|11.2578|28.3082|11642.79|4630.18|99.4|994.1|250.0|2499.7|
|T|30|4096|12|35|16.5119|26.2597|248.06|155.98|4665.8|46657.7|7420.2|74202.1|
|T|30|4096|12|60|16.5119|25.2520|248.06|162.20|4665.8|46657.7|7135.5|71354.6|
|T|30|4096|24|35|8.2560|17.9329|496.13|228.41|2332.9|23328.9|5067.3|50673.0|
|T|30|4096|24|60|8.2560|16.9252|496.13|242.01|2332.9|23328.9|4782.6|47825.5|
|M|30|4096|12|35|15.7569|23.5420|259.95|173.99|4452.4|44524.4|6652.3|66522.7|
|M|30|4096|12|60|15.7569|22.6450|259.95|180.88|4452.4|44524.4|6398.8|63987.9|
|M|30|4096|24|35|7.8785|15.6281|519.90|262.09|2226.2|22262.2|4416.0|44160.2|
|M|30|4096|24|60|7.8785|14.7310|519.90|278.05|2226.2|22262.2|4162.5|41625.4|
|T|30|32768|12|35|28.5095|71.7482|1149.37|456.71|1007.0|10069.9|2534.2|25342.4|
|T|30|32768|12|60|27.0953|57.4922|1209.36|569.96|957.0|9570.4|2030.7|20307.0|
|T|30|32768|24|35|28.5095|57.6336|1149.37|568.56|1007.0|10069.9|2035.7|20356.9|
|T|30|32768|24|60|16.6306|43.3776|1970.35|755.41|587.4|5874.1|1532.2|15321.5|
|M|30|32768|12|35|21.0555|45.4759|1556.27|720.56|743.7|7437.1|1606.3|16062.7|
|M|30|32768|12|60|21.0555|38.2995|1556.27|855.57|743.7|7437.1|1352.8|13527.9|
|M|30|32768|24|35|11.5186|34.6643|2844.80|945.30|406.9|4068.5|1224.4|12243.9|
|M|30|32768|24|60|10.5278|27.4879|3112.53|1192.09|371.9|3718.5|970.9|9709.1|
|T|30|131072|12|35|317.9234|425.2226|412.28|308.24|2807.4|28073.6|3754.9|37548.5|
|T|30|131072|12|60|185.4553|283.2464|706.76|462.75|1637.6|16376.3|2501.2|25011.6|
|T|30|131072|24|35|317.9234|391.2641|412.28|335.00|2807.4|28073.6|3455.0|34549.9|
|T|30|131072|24|60|185.4553|249.2879|706.76|525.79|1637.6|16376.3|2201.3|22012.9|
|M|30|131072|12|35|46.0742|120.6778|2844.80|1086.13|406.9|4068.5|1065.6|10656.2|
|M|30|131072|12|60|39.2221|91.9721|3341.79|1425.13|346.3|3463.4|812.1|8121.4|
|M|30|131072|24|35|46.0742|99.9314|2844.80|1311.62|406.9|4068.5|882.4|8824.3|
|M|30|131072|24|60|26.8766|71.2257|4876.80|1840.24|237.3|2373.3|628.9|6289.5|

### Sensitivities

Change a single assumption from Gen4 at 35%. The cells give ideal tokens/s. All M sizes up to 30B are shown. “9P” is the 1.5× stress. DDR, GDDR and HBM stress halve the corresponding bandwidths separately. A stable ceiling indicates another limiting resource. Serialized time can still change. The executable applies all eight changes to all 54 shapes, including OOM cases.

|Billion|N|Base|142 TF|MI FP32|Pair 24|Peer 12|9P|DDR 80|GDDR 468|HBM 512|
|---|---|---|---|---|---|---|---|---|---|---|
|1|4096|13620.42|13620.42|13620.42|13620.42|13620.42|13620.42|11167.45|13620.42|13620.42|
|1|32768|27610.87|49966.54|27610.87|27610.87|27610.87|24542.99|27610.87|27610.87|27610.87|
|1|131072|27610.87|55221.74|27610.87|27610.87|27610.87|24542.99|27610.87|27610.87|27610.87|
|7|4096|2125.75|2125.75|2125.75|2125.75|2125.75|2125.75|1629.28|2125.75|2125.75|
|7|32768|6791.63|10353.92|6791.63|6791.63|6791.63|6037.00|6791.63|6791.63|6791.63|
|7|131072|6791.63|13583.26|6791.63|6791.63|6791.63|6037.00|6791.63|6791.63|6791.63|
|30|4096|519.90|519.90|519.90|519.90|519.90|519.90|384.23|519.90|519.90|
|30|32768|2844.80|3112.53|2844.80|2844.80|2844.80|2528.71|2844.80|2844.80|2844.80|
|30|131072|2844.80|5689.60|2844.80|2844.80|2844.80|2528.71|2844.80|2844.80|2844.80|

At 30B and 32K, the budget allows 32,768 tokens to cover the Gen4 35% threshold of 28,945. The 60% case needs 66,577, which rounds to three sequences or 98,304 tokens. With Gen3 and 60% it needs 740,650, or 23 sequences at 32K. Increasing utilization alone cannot accelerate a saturated link. The simplest experiment on the actual rig would measure simultaneous host staging and gradient refresh while tracing owner IDs and checking bitwise replay, then replace the service rates with measured values.

## Pilot decisions

Each candidate is base rate / mean validation CE. The final column records the selected rate. Three candidates per case give no guarantee that a boundary choice is optimal. The pilot output includes endpoint routing health for every sparse candidate.

|Language|Rate law|Arm|Candidate 1|Candidate 2|Candidate 3|Choice|
|---|---|---|---|---|---|---|
|16|flat|MO|0.062 / 1.29283481|0.09 / 1.26603557|0.125 / 1.23734589|0.125|
|16|flat|MA|0.062 / 1.31225758|0.09 / 1.31289343|0.125 / 1.32630590|0.062|
|16|flat|DO|0.062 / 1.28847572|0.09 / 1.25488015|0.125 / 1.22938612|0.125|
|16|flat|DA|0.062 / 1.34287408|0.09 / 1.34755340|0.125 / 1.36969794|0.062|
|16|cos|MO|0.062 / 1.29334959|0.09 / 1.26632272|0.125 / 1.23489452|0.125|
|16|cos|MA|0.062 / 1.31197405|0.09 / 1.31250780|0.125 / 1.32531771|0.062|
|16|cos|DO|0.062 / 1.28938772|0.09 / 1.25534348|0.125 / 1.22933714|0.125|
|16|cos|DA|0.062 / 1.34345851|0.09 / 1.34724669|0.125 / 1.36850012|0.062|
|32|flat|MO|0.062 / 1.97029350|0.09 / 1.88413809|0.125 / 1.87878859|0.125|
|32|flat|MA|0.062 / 2.09600022|0.09 / 2.02082817|0.125 / 1.95015501|0.125|
|32|flat|DO|0.062 / 1.95898411|0.09 / 1.87437510|0.125 / 1.86431946|0.125|
|32|flat|DA|0.062 / 2.06447352|0.09 / 2.01273275|0.125 / 1.95598006|0.125|
|32|cos|MO|0.062 / 1.97137749|0.09 / 1.88414206|0.125 / 1.87736337|0.125|
|32|cos|MA|0.062 / 2.09768190|0.09 / 2.02204433|0.125 / 1.95058993|0.125|
|32|cos|DO|0.062 / 1.96067499|0.09 / 1.87507585|0.125 / 1.86346498|0.125|
|32|cos|DA|0.062 / 2.06654920|0.09 / 2.01445143|0.125 / 1.95650725|0.125|
|24|taper|MO|0.062 / 1.55689162|0.115 / 1.44407320|0.16 / 1.45266514|0.115|
|24|taper|MA|0.062 / 1.70068929|0.115 / 1.62934423|0.16 / 1.62805552|0.16|
|24|taper|DO|0.062 / 1.56237112|0.115 / 1.43576084|0.16 / 1.45370676|0.115|
|24|taper|DA|0.062 / 1.71049715|0.115 / 1.61211249|0.16 / 1.61675761|0.115|
|mix|flat|MO|0.04 / 2.18476849|0.08 / 1.99640757|0.12 / 1.96676861|0.12|
|mix|flat|MA|0.04 / 2.33841064|0.08 / 2.09506665|0.12 / 2.08923494|0.12|
|mix|flat|DO|0.04 / 2.18535665|0.08 / 2.00231010|0.12 / 1.95767158|0.12|
|mix|flat|WO|0.04 / 2.17706186|0.08 / 1.99758013|0.12 / 1.98378716|0.12|
|mix|flat|TA|0.004 / 3.40197474|0.009 / 3.11084350|0.018 / 2.98904187|0.018|

Pilot routing diagnostics below give entropy / peak imbalance / dead pairs and mixture purity at the final pilot evaluation.

|Language|Rate law|Arm|Base|Health|
|---|---|---|---|---|
|16|flat|MO|0.062|2.6997 / 2.3021 / 0|
|16|flat|MO|0.09|2.6230 / 2.5938 / 1|
|16|flat|MO|0.125|2.6668 / 2.6979 / 1|
|16|flat|MA|0.062|2.7049 / 2.3542 / 0|
|16|flat|MA|0.09|2.6851 / 2.4271 / 0|
|16|flat|MA|0.125|2.7125 / 2.4583 / 1|
|16|cos|MO|0.062|2.7034 / 2.2812 / 0|
|16|cos|MO|0.09|2.6163 / 2.5938 / 1|
|16|cos|MO|0.125|2.6622 / 2.6562 / 1|
|16|cos|MA|0.062|2.6963 / 2.3542 / 0|
|16|cos|MA|0.09|2.6794 / 2.4167 / 0|
|16|cos|MA|0.125|2.7071 / 2.4688 / 0|
|32|flat|MO|0.062|2.6453 / 2.5521 / 1|
|32|flat|MO|0.09|2.7048 / 2.0000 / 0|
|32|flat|MO|0.125|2.6973 / 2.5208 / 0|
|32|flat|MA|0.062|2.7153 / 2.6771 / 0|
|32|flat|MA|0.09|2.6150 / 2.5521 / 0|
|32|flat|MA|0.125|2.7058 / 2.5938 / 0|
|32|cos|MO|0.062|2.6775 / 2.4167 / 0|
|32|cos|MO|0.09|2.7124 / 2.0417 / 0|
|32|cos|MO|0.125|2.6807 / 2.5000 / 0|
|32|cos|MA|0.062|2.7237 / 2.6667 / 0|
|32|cos|MA|0.09|2.5958 / 2.5000 / 0|
|32|cos|MA|0.125|2.7174 / 2.6146 / 0|
|24|taper|MO|0.062|2.8406 / 2.3906 / 0|
|24|taper|MO|0.115|2.8061 / 1.8906 / 1|
|24|taper|MO|0.16|2.7906 / 2.1094 / 0|
|24|taper|MA|0.062|2.7427 / 1.9375 / 0|
|24|taper|MA|0.115|2.7762 / 2.3125 / 0|
|24|taper|MA|0.16|2.7801 / 1.9375 / 1|
|mix|flat|MO|0.04|2.8318 / 2.0000 / 0 / 0.3529|
|mix|flat|MO|0.08|2.7354 / 2.2604 / 0 / 0.3571|
|mix|flat|MO|0.12|2.6582 / 2.0729 / 1 / 0.3551|
|mix|flat|MA|0.04|2.8917 / 1.7500 / 0 / 0.3490|
|mix|flat|MA|0.08|2.6565 / 2.6979 / 1 / 0.3545|
|mix|flat|MA|0.12|2.7865 / 2.1875 / 0 / 0.3584|
|mix|flat|TA|0.004|2.8512 / 1.7604 / 0 / 0.3854|
|mix|flat|TA|0.009|2.8894 / 1.8646 / 0 / 0.3883|
|mix|flat|TA|0.018|2.8228 / 1.6875 / 0 / 0.3835|

## Verification transcript

CPython 3.10.12 on Linux, assertions on, stdlib only. Run from `benchmarks/v5_moe/` in Bash with `mkdir -p /tmp/chord_moe/{1,2}`. Each printed command line below was echoed by the verification driver. It ran a fresh interpreter per pass, hashed raw stdout with `sha256sum` and ran `cmp` before emitting PASS. Logs for independent commands are grouped by command. The combined digest hashes concatenated raw stdout including each final newline in lock, pilot, fixed, mix, fd, audit, rig order. It does not hash the text of a digest list. The timed driver for both pilot and confirmation passes took 16 min 1.287 s wall time, with FD, audit and rig running concurrently during portions of that interval. The scratch files are disposable. Reproduction across different CPython and libm builds may be affected by rounding.

The source prefix terminates immediately before the newline preceding `# END OF EXPERIMENT`. It includes trial generation, rates, training, sampling and scoring. The lock hashes the sorted compact JSON record without its newline, including that prefix digest. The stamp was checked twice before launching confirmation. Independent audit and simulator functions after the marker were completed separately while long runs proceeded. The full script hash covers them as well. Reordering worker completion has no effect on ordered output.

### Reproduction in Bash
The following recreates the raw files in command order. Run with a fresh scratch directory. The hash transcript below used the same independent commands with some groups running concurrently. Both lock executions finished before confirmation. The final combined commands use the scratch directory as their working directory.

```bash
set -euo pipefail
mkdir -p /tmp/chord_moe/{1,2}
for mode in lock pilot fixed mix fd audit rig; do
  for pass in 1 2; do
    python3 -B -Werror chord_v5_moe_benchmark.py "$mode" --workers 8 > "/tmp/chord_moe/$pass/$mode"
    sha256sum "/tmp/chord_moe/$pass/$mode"
  done
  cmp "/tmp/chord_moe/1/$mode" "/tmp/chord_moe/2/$mode"
done
sha256sum chord_v5_moe_benchmark.py
cd /tmp/chord_moe
for pass in 1 2; do
  cat "$pass"/{lock,pilot,fixed,mix,fd,audit,rig} > "$pass/combined"
  sha256sum "$pass/combined"
done
cmp 1/combined 2/combined
```

### Locked record

```text
{"plan":[["16","flat","MO",0.125],["16","flat","MA",0.062],["16","flat","DO",0.125],["16","flat","DA",0.062],["16","cos","MO",0.125],["16","cos","MA",0.062],["16","cos","DO",0.125],["16","cos","DA",0.062],["32","flat","MO",0.125],["32","flat","MA",0.125],["32","flat","DO",0.125],["32","flat","DA",0.125],["32","cos","MO",0.125],["32","cos","MA",0.125],["32","cos","DO",0.125],["32","cos","DA",0.125],["24","taper","MO",0.115],["24","taper","MA",0.16],["24","taper","DO",0.115],["24","taper","DA",0.115],["mix","flat","MO",0.12],["mix","flat","MA",0.12],["mix","flat","DO",0.12],["mix","flat","WO",0.12],["mix","flat","TA",0.018]],"prefix":"3e7c4c66c10979b81bbbf1e82600a3e0127f65bbaff057dff6c31193f3437bbe","samples":{"16":1870,"24":1396,"32":1870,"mix":1926},"seeds":[[17,10000],[1001,40000],[2027,70000],[4099,100000],[6007,130000],[8191,160000],[15013,250000],[17389,280000]]}
{"sha256":"1c3b9fccec397569ee2f10927c26bb4ad12fd9faf56256a4ac1bffc3794edb47"}
```

### Two-pass hashes and comparisons

```text
python3 -B -Werror chord_v5_moe_benchmark.py lock --workers 8 > /tmp/chord_moe/1/lock
ce7923d968ff7ffcb8ca8483ea5d8647c2b87806fee43225728e36701d084596  /tmp/chord_moe/1/lock
python3 -B -Werror chord_v5_moe_benchmark.py lock --workers 8 > /tmp/chord_moe/2/lock
ce7923d968ff7ffcb8ca8483ea5d8647c2b87806fee43225728e36701d084596  /tmp/chord_moe/2/lock
cmp /tmp/chord_moe/1/lock /tmp/chord_moe/2/lock
cmp lock PASS
python3 -B -Werror chord_v5_moe_benchmark.py pilot --workers 8 > /tmp/chord_moe/1/pilot
0c3d1b90955ecc04836ce2aa7c7a9af3600d121fdeba8b21a48a15367b2bd57e  /tmp/chord_moe/1/pilot
python3 -B -Werror chord_v5_moe_benchmark.py pilot --workers 8 > /tmp/chord_moe/2/pilot
0c3d1b90955ecc04836ce2aa7c7a9af3600d121fdeba8b21a48a15367b2bd57e  /tmp/chord_moe/2/pilot
cmp /tmp/chord_moe/1/pilot /tmp/chord_moe/2/pilot
cmp pilot PASS
python3 -B -Werror chord_v5_moe_benchmark.py mix --workers 8 > /tmp/chord_moe/1/mix
43750b4d81023ce6445e861332e4700f87991f0bd3992d6206082f03fe7f9335  /tmp/chord_moe/1/mix
python3 -B -Werror chord_v5_moe_benchmark.py mix --workers 8 > /tmp/chord_moe/2/mix
43750b4d81023ce6445e861332e4700f87991f0bd3992d6206082f03fe7f9335  /tmp/chord_moe/2/mix
cmp /tmp/chord_moe/1/mix /tmp/chord_moe/2/mix
cmp mix PASS
python3 -B -Werror chord_v5_moe_benchmark.py fixed --workers 8 > /tmp/chord_moe/1/fixed
77141f13866db6db7737755ab439a927a7097206fb94bc0fab275e32e5b87bff  /tmp/chord_moe/1/fixed
python3 -B -Werror chord_v5_moe_benchmark.py fixed --workers 8 > /tmp/chord_moe/2/fixed
77141f13866db6db7737755ab439a927a7097206fb94bc0fab275e32e5b87bff  /tmp/chord_moe/2/fixed
cmp /tmp/chord_moe/1/fixed /tmp/chord_moe/2/fixed
cmp fixed PASS
python3 -B -Werror chord_v5_moe_benchmark.py fd --workers 8 > /tmp/chord_moe/1/fd
b9a712257c80174cde35fd9ccff7a831bc89888f0bd672979013b79769d99484  /tmp/chord_moe/1/fd
python3 -B -Werror chord_v5_moe_benchmark.py fd --workers 8 > /tmp/chord_moe/2/fd
b9a712257c80174cde35fd9ccff7a831bc89888f0bd672979013b79769d99484  /tmp/chord_moe/2/fd
cmp /tmp/chord_moe/1/fd /tmp/chord_moe/2/fd
cmp fd PASS
python3 -B -Werror chord_v5_moe_benchmark.py audit --workers 8 > /tmp/chord_moe/1/audit
103c4f4744e051259d94603d057f62a2248f22aca86daeeb4c04575203f43886  /tmp/chord_moe/1/audit
python3 -B -Werror chord_v5_moe_benchmark.py audit --workers 8 > /tmp/chord_moe/2/audit
103c4f4744e051259d94603d057f62a2248f22aca86daeeb4c04575203f43886  /tmp/chord_moe/2/audit
cmp /tmp/chord_moe/1/audit /tmp/chord_moe/2/audit
cmp audit PASS
python3 -B -Werror chord_v5_moe_benchmark.py rig --workers 8 > /tmp/chord_moe/1/rig
e4f18cf3d564515e4c2f8bc7eece7c6c712615aa5e68b38818b1003fd244bf07  /tmp/chord_moe/1/rig
python3 -B -Werror chord_v5_moe_benchmark.py rig --workers 8 > /tmp/chord_moe/2/rig
e4f18cf3d564515e4c2f8bc7eece7c6c712615aa5e68b38818b1003fd244bf07  /tmp/chord_moe/2/rig
cmp /tmp/chord_moe/1/rig /tmp/chord_moe/2/rig
cmp rig PASS
cat 1/{lock,pilot,fixed,mix,fd,audit,rig} > 1/combined
83fe425ec46969fe4cfcc241d026673cd0d3359bfcd6304f3519b96a55180f68  1/combined
cat 2/{lock,pilot,fixed,mix,fd,audit,rig} > 2/combined
83fe425ec46969fe4cfcc241d026673cd0d3359bfcd6304f3519b96a55180f68  2/combined
cmp 1/combined 2/combined
cmp combined PASS
d61f0ec414a13837d6bc0fb88ab406a9a8b23547257558b677a6178bd673257e  chord_v5_moe_benchmark.py
```


|Stdout|Lines|Bytes per pass|SHA-256 on both passes|
|---|---|---|---|
|lock|2|958|`ce7923d968ff7ffcb8ca8483ea5d8647c2b87806fee43225728e36701d084596`|
|pilot|76|5421|`0c3d1b90955ecc04836ce2aa7c7a9af3600d121fdeba8b21a48a15367b2bd57e`|
|fixed|160|178390|`77141f13866db6db7737755ab439a927a7097206fb94bc0fab275e32e5b87bff`|
|mix|40|44007|`43750b4d81023ce6445e861332e4700f87991f0bd3992d6206082f03fe7f9335`|
|fd|6|6670|`b9a712257c80174cde35fd9ccff7a831bc89888f0bd672979013b79769d99484`|
|audit|21|4233|`103c4f4744e051259d94603d057f62a2248f22aca86daeeb4c04575203f43886`|
|rig|720|489740|`e4f18cf3d564515e4c2f8bc7eece7c6c712615aa5e68b38818b1003fd244bf07`|
|combined|1025|729419|`83fe425ec46969fe4cfcc241d026673cd0d3359bfcd6304f3519b96a55180f68`|

The standalone script is the complete regeneration path. Numeric tables in this report round only for display. Exact integer counts, dyadic bounds and rational rig service demands remain available from the corresponding commands.
