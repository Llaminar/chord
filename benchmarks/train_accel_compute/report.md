# Track C2 · What actually saves training work?

**Growth saves work when the half-depth model can meet the goal.** Across 60 held-out comparisons, it reached every primary target with perfect recall and beat the paired baseline 53 times. It used **36.47% fewer FLOPs** in total. In 50 runs the first hit preceded growth. Requiring the delivered full-size model to pass instead costs **9.36% more** overall. Hetero alone still saves 15.40% under that stricter test.

**No C2 multiplier qualified for rig14.** At 30B total / 3B active, 100B tokens, the model gives 214.8 days for reversible FP16 ping-pong, 228.6 days for the FP16 pipeline and 152.7 days for the mixed-precision pipeline. Mixed ping-pong is faster here at 131.3 days. Those are hardware scenarios. Actual accelerator speedup remains unmeasured.

|Held-out comparison|Certified FLOPs to first hit|Hetero FLOPs to first hit|Main finding|
|---|---:|---:|---|
|Base|903,821,124|1,643,332,130|All 36 certified and 24 Hetero goals reached|
|Loss-only SEL 35%|1,020,247,305|1,474,152,737|+12.88% certified despite lower per-token work|
|Protected SEL 35%|1,050,756,433 on 35 hits|1,543,923,689|One certified miss, six Hetero cost regressions|
|REV-MoD|662,693,985|1,308,826,879|Suffix leakage invalidates causal comparison|
|GROW|588,422,119|1,029,773,758|Lowest aggregate cost among causal arms with 60/60 hits and perfect endpoint recall|
|COMBO|661,539,694 on 35 hits|893,720,191|One certified miss and two fresh recall errors|

Sums weight expensive runs more heavily. Both 35-hit rows have the same matched certified baseline of 886,668,724 FLOPs. Each of six seeds contributes multiple paired fits.

## Failures first

* **Targets and transfer.** Among 480 fits including development, 2 never met the primary target and 16 met it and lost it on final validation. At 64 and 128, 5 and 197 failed their fresh joint gates. The interventions cost more to first hit in 65/398 jointly successful pairs. Fresh CE rose against the paired base in 271/400 and 208/400. Both misses were dense V16 seed 8191, P35 and S35G. All 192 V48 fits missed the fresh 128 CE threshold, including every baseline.
* **Recall.** 2 wrong out of 125,952 queries across final validation and both fresh lengths. Endpoint errors affected 1/480 fits. Recall fell below the paired base on at least one endpoint in 1/400 interventions. Another check found 4 fits that lost perfect validation recall after attaining it. Across all samples, 45 checkpoints had more recall errors than their paired base, including early training. The validation set is reused. Older-conflict queries count only once.
* **SEL.** A fixed set of kept rows through all layers would silently truncate prefix credit. Keeping 42/64 losses still executed 90–93% of F and G row VJPs on held-out Hetero S35. Staging all logits raises peak slots. P50, P65 and S65 missed the 1.05 pilot target on both architectures.
* **REV-MoD is noncausal here.** Replacing the unseen suffix changed 3,093/5,120 prefix logit rows in 78/80 fits. Largest absolute change 2.34737. Every non-MoD control was invariant. Exclude sequence-wide top-C from next-token speed claims regardless of CE, recall or invertibility.
* **Growth.** All 160 trained lifts had exactly equal logits and CE in the boundary test. Freeing sibling competition 16 updates later changed CE in 80/80 frozen-weight checks, range -0.0180952 to +0.022048. Raw sibling ranking failed exact set replay in 11 identity tests (127 row-layer mismatches). The final deadband passed. The first locked run stopped on this defect at V16 MoE COMBO, seed 17. V16 seeds were exposed before the repair.
* **Wall time.** The four-island schedule can lose to ping-pong even while moving fewer activations. FP32 host state rules out 120B and 180B. Compressed weights alone fitting on GPU does not make gradients fit. At 120B and 180B the reference 4K reversible pipeline streams gradients on every microbatch. PCIe dominates and INT8 alone saves zero days there. No 14-GPU timing or quantized training was performed.

**The sole endpoint recall regression was V32 MoE COMBO, seed 8191.** It made zero errors on final validation and fresh 64, then missed 2 of 48 queries on fresh 128. The paired base answered all 48 correctly.

All nonperfect validation checkpoints for fits that lost perfect recall follow. Each entry gives step and number wrong.

* 24D4 S35 6007 64×1
* 24D4 S35G 6007 48×1
* 24M4 S35G 17 32×4
* 24M4 S35G 6007 32×4

**Reading the tables.** 16D4 means V16, dense, four layers. M between numbers means MoE. B is the certified v5-Opt control for that backbone. S and P select by loss and by copy priority respectively, with the number giving percent skipped. M50 and M65 execute G on 50% and 65%. G grows, S35G is COMBO.


<details>
<summary>Every seed-level miss, regression, length drift and raw routing failure</summary>

Each two hex digits form a seed mask. Add `01` for 17, `02` for 1001, `04` for 2027, `08` for 4099, `10` for 6007, `20` for 8191, `40` for 15013, `80` for 17389. Thus `FC` covers all held-out seeds and `00` means none. Read adjacent pairs left to right.

* Miss and slower use primary then secondary targets in the order below. Slower compares cumulative work only on paired hits.
* Gate, wrong and CE+ each give final validation, fresh 64, fresh 128. CE+ means strictly higher than the paired B. Forget means loss of perfect validation recall after an earlier perfect checkpoint.
* Cost+ gives higher horizon FLOPs then higher peak slots. Drift means 128 CE exceeds 64 CE in that fit. Raw marks replay mismatches with the sibling guard disabled. Every M50/M65 run uses a noncausal rule. Suffix+ identifies measured prefix changes on a two-sequence validation witness.

|Case|Miss|Gate|Wrong|Forget|CE+|Slower|Cost+|Drift|Raw|Suffix+|
|---|---|---|---|---|---|---|---|---|---|---|
|16D4 B|00 0000|000000|000000|00|000000|000000|0000|00|00|00|
|16D4 S35|00 0000|410000|000000|00|7FFFFF|B900B9|00FF|00|00|00|
|16D4 P35|20 0020|240604|000000|00|FFFFFF|990299|00FF|00|00|00|
|16D4 M65|00 0000|000000|000000|00|BCEE3A|200020|00FF|00|00|FD|
|16D4 G|00 0000|000000|000000|00|DDEF3A|305830|0000|00|00|00|
|16D4 S35G|20 0020|604000|000000|00|FFFFFF|901898|00FF|00|00|00|
|16M4 B|00 0000|000000|000000|00|000000|000000|0000|00|00|00|
|16M4 S35|00 0000|640000|000000|00|FFFFFF|E890E8|00FF|00|00|00|
|16M4 P35|00 0000|A60206|000000|00|FFFFFF|F892F8|00FF|00|00|00|
|16M4 M50|00 0000|000000|000000|00|201002|008000|00FF|00|00|FB|
|16M4 G|00 0000|000000|000000|00|5DDF12|00C200|0000|00|00|00|
|16M4 S35G|00 0000|410000|000000|00|FFFFFF|400040|00FF|00|43|00|
|32D4 B|00 0000|000000|000000|00|000000|000000|0000|45|00|00|
|32D4 S35|00 0000|000000|000000|00|FBFFFF|4B43C1|00FF|DB|00|00|
|32D4 P35|00 0000|080000|000000|00|FFFFFF|4B4342|00FF|17|00|00|
|32D4 M65|00 0000|000000|000000|00|68AA05|000000|00FF|45|00|FF|
|32D4 G|00 0000|000000|000000|00|82C07D|000000|0000|15|00|00|
|32D4 S35G|00 0000|000000|000000|00|FBFFFF|636300|00FF|7F|00|00|
|32M4 B|00 0000|000000|000000|00|000000|000000|0000|11|00|00|
|32M4 S35|00 0000|020202|000000|00|FBFBFF|0C04C1|00FF|97|00|00|
|32M4 P35|00 0000|080000|000000|00|FFFFFF|0D0DE2|00FF|8B|00|00|
|32M4 M50|00 0000|000000|000000|00|1D1968|040400|00FF|01|00|FF|
|32M4 G|00 0000|000000|000000|00|0B1BE3|000020|0000|43|10|00|
|32M4 S35G|00 0000|000020|000020|00|FFFFFF|080000|00FF|7B|41|00|
|24D4 B|00 0000|000000|000000|00|000000|000000|0000|00|00|00|
|24D4 S35|00 0000|000000|000000|10|FFFFFB|001637|00FF|20|00|00|
|24D4 P35|00 0000|000000|000000|00|F5F79B|007737|00FF|00|00|00|
|24D4 M65|00 0000|000000|000000|00|484C43|000040|00FF|00|00|FF|
|24D4 G|00 0000|000000|000000|00|357001|441030|0000|00|00|00|
|24D4 S35G|00 0000|000000|000000|10|FFFFFB|861233|00FF|61|00|00|
|24M4 B|00 0000|000000|000000|00|000000|000000|0000|00|00|00|
|24M4 S35|00 0000|000000|000000|00|FFFFFB|00163A|00FF|01|00|00|
|24M4 P35|00 0000|000000|000000|00|F9FFCF|006763|00FF|00|00|00|
|24M4 M50|00 0000|000000|000000|00|50C144|002000|00FF|00|00|FF|
|24M4 G|00 0000|000000|000000|00|000045|440000|0000|00|00|00|
|24M4 S35G|00 0000|000000|000000|11|FFFFCF|02022A|00FF|81|0C|00|
|48D4 B|00 000000|0000FF|000000|00|000000|00000000|0000|FF|00|00|
|48D4 S35|00 000000|0000FF|000000|00|4B6F00|02000202|00FF|FF|00|00|
|48D4 P35|00 000000|0000FF|000000|00|4C6F08|20002000|00FF|FF|00|00|
|48D4 M65|00 000000|0000FF|000000|00|010535|00000000|00FF|FF|00|FF|
|48D4 G|00 000000|0000FF|000000|00|0E4EC4|00000002|0000|FF|00|00|
|48D4 S35G|00 000000|0000FF|000000|00|4E6F04|00000002|00FF|FF|00|00|
|48D6 B|00 000000|0000FF|000000|00|000000|00000000|0000|FF|00|00|
|48D6 S35|00 000000|0000FF|000000|00|CEEE82|02000202|00FF|FF|00|00|
|48D6 P35|00 000000|0000FF|000000|00|BCB600|20202000|00FF|FF|00|00|
|48D6 M65|00 000000|0000FF|000000|00|C4C280|00000000|00FF|FF|00|FF|
|48D6 G|00 000000|0000FF|000000|00|A9689A|00000000|0000|FF|00|00|
|48D6 S35G|00 000000|0000FF|000000|00|086080|00000000|00FF|FF|00|00|
|48M4 B|00 000000|0000FF|000000|00|000000|00000000|0000|FF|00|00|
|48M4 S35|00 000000|0000FF|000000|00|86BF80|02000282|00FF|FF|00|00|
|48M4 P35|00 000000|0000FF|000000|00|9E9E08|32103202|00FF|FF|00|00|
|48M4 M50|00 000000|0000FF|000000|00|09ABB1|01000100|00FF|FF|00|FF|
|48M4 G|00 000000|0000FF|000000|00|0A0B83|20002002|0000|FF|60|00|
|48M4 S35G|00 000000|0000FF|000000|00|0A8A80|20002002|00FF|FF|00|00|
|48M6 B|00 000000|0000FF|000000|00|000000|00000000|0000|FF|00|00|
|48M6 S35|00 000000|0000FF|000000|00|C24680|20012000|00FF|FF|00|00|
|48M6 P35|00 000000|0000FF|000000|00|1A3680|30013000|00FF|FF|00|00|
|48M6 M50|00 000000|0000FF|000000|00|27A714|00010000|00FF|FF|00|FF|
|48M6 G|00 000000|0000FF|000000|00|9071F2|00000000|0000|FF|40|00|
|48M6 S35G|00 000000|0000FF|000000|00|127282|00000000|00FF|FF|00|00|

</details>


<details>
<summary>Every sampled validation recall error, including warm-up</summary>

Each item gives the initialization seed, step, number wrong and corresponding baseline count. Rows with perfect recall throughout are omitted. Zero errors in the baseline and a positive count for the intervention indicate regression. The list also includes regressions where both arms made errors. The first checkpoint is step 16.

|Case|Seed / step / wrong / B wrong|
|---|---|
|32D4 S35|17/16/3/0, 1001/16/1/0|
|32D4 S35G|17/16/1/0, 1001/16/1/0, 17389/16/1/0|
|32M4 S35|2027/16/2/0, 4099/16/1/0|
|24D4 B|17/16/3/3, 1001/16/10/10, 8191/16/9/9|
|24D4 S35|17/16/6/3, 1001/16/10/10, 6007/64/1/0, 8191/16/8/9|
|24D4 P35|17/16/8/3, 1001/16/10/10, 8191/16/9/9|
|24D4 M65|17/16/6/3, 1001/16/11/10, 8191/16/12/9|
|24D4 G|1001/16/9/10, 1001/32/10/0, 2027/16/5/0, 15013/16/3/0|
|24D4 S35G|1001/16/10/10, 1001/32/11/0, 1001/48/6/0, 2027/16/7/0, 2027/32/1/0, 6007/48/1/0, 17389/16/1/0|
|24M4 B|17/16/8/8, 1001/16/10/10, 8191/16/11/11|
|24M4 S35|17/16/4/8, 1001/16/11/10, 8191/16/10/11|
|24M4 P35|17/16/6/8, 1001/16/10/10, 8191/16/8/11|
|24M4 M50|17/16/7/8, 1001/16/10/10, 8191/16/13/11|
|24M4 G|1001/16/10/10, 1001/32/8/0, 2027/16/5/0, 15013/16/4/0|
|24M4 S35G|17/32/4/0, 1001/16/11/10, 1001/32/11/0, 1001/48/4/0, 1001/64/7/0, 1001/80/7/0, 2027/16/6/0, 6007/32/4/0, 15013/16/5/0, 17389/16/1/0|
|48D4 S35|17389/16/2/0|
|48D4 S35G|17389/16/1/0|
|48D6 S35|17389/16/2/0|
|48D6 S35G|17389/16/2/0|
|48M4 S35|17389/16/1/0|
|48M4 S35G|17389/16/1/0|
|48M6 S35|17389/16/1/0|
|48M6 S35G|17389/16/2/0|

65 sampled checkpoints had errors. 45 had more errors than their paired baseline.

</details>


<details>
<summary>Every MoE release jump and unguarded sibling mismatch</summary>

Each row follows the eight-seed order above. Values are signed release CE changes at fixed weights, rounded to six significant digits. The final column gives raw replay mismatch counts.

|Case|ΔCE after constraint removal|Raw disagreements|
|---|---|---|
|16M4 G|-0.00527811 -0.0121746 -0.00310165 -0.00163426 +0.00670938 +0.00434831 -0.00302495 +0.00265793|0 0 0 0 0 0 0 0|
|16M4 S35G|-0.00429143 -0.0038194 +0.00756023 +0.00654873 +0.015357 +0.00124262 -0.00453842 +0.0119306|21 22 0 0 0 0 13 0|
|32M4 G|+0.000637299 +0.00791958 -0.00686366 +0.0119317 +0.0156115 -0.0101588 -0.00481049 +0.0013081|0 0 0 0 10 0 0 0|
|32M4 S35G|+0.017498 +0.0046917 +0.00383922 -0.010052 +0.00268826 -0.0130971 +0.00888654 -0.0112138|4 0 0 0 0 0 1 0|
|24M4 G|+0.0114393 +0.00336954 +0.022048 -0.0103346 -0.00501343 +0.00449063 +0.00536317 +0.00263515|0 0 0 0 0 0 0 0|
|24M4 S35G|+0.00109941 +0.00597367 -0.00489069 +0.0155172 -0.00244191 -0.00113779 +0.00531353 -0.00300282|0 0 3 30 0 0 0 0|
|48M4 G|+0.0208894 +0.000982802 +0.00714621 +0.0161197 +0.00254418 +0.00533682 +0.00798162 -0.0013816|0 0 0 0 0 8 6 0|
|48M4 S35G|+0.0172038 +0.00861815 +0.00249946 -0.0118483 +0.00697821 -0.00422879 -0.00463857 -0.0100111|0 0 0 0 0 0 0 0|
|48M6 G|-0.0180952 -0.0162736 -0.00509319 +0.00135079 -0.00985975 -0.00444372 -0.012356 +0.00810779|0 0 0 0 0 0 9 0|
|48M6 S35G|+0.00673497 +0.0154575 +0.0114318 -0.00150426 -0.00182801 -0.00395633 +0.00387811 +0.00843639|0 0 0 0 0 0 0 0|

</details>

## Design and scoring

This [stdlib benchmark](train_accel_compute_benchmark.py) embeds the reference kernels from [v5-Arch v3](../v5_arch/chord_v5_arch_benchmark.py) and [v5-MoE](../v5_moe/chord_v5_moe_benchmark.py). D uses the original single G. M uses a shared G plus softmax-weighted top-2 of 8, selection-only load bias and local event ages. Their budgets differ. Each intervention is compared to its own B. Arithmetic uses binary64 on CPU. No production throughput or real-text quality is measured.

* Width 16, no lag, L1-bounded prefix scan with impulse sum ≤2 per lane, phases 0, +.4, −.4 on steps 1, 2, 3, then repeat. Evaluation uses 0. The hybrid bank has 3 common and 2 rotating coordinates plus rank 2. v5-Opt keeps first moments per weight, second moments per path group or scalar. Idle routed experts freeze their moments and catch up weight decay before reuse. Every forward-selected expert gets an event even if its cotangent vanishes.
* One 64-prediction sequence per step. Fixed V16 and V32 use the certified writes, fillers and eight queries. Flat rates are .125 except .09 on dense V32. Semantic V24 uses layout 3, six aliases and two contextual homonyms, .115 tapering over the last 32 of 128 steps. The others run 192 steps. Hetero uses .09 flat. Same learning rate across variants. Only the flat branch of the fixed-ID reference schedules is replicated.
* Hetero-V48 draws four of eight keys without replacement, with independent values 8–23 weighted by rank⁻¹·². After eight write symbols, runs of tokens 40–47 follow a noisy order-one transition. The last state mod 4 chooses a fixed run starting at 24, 28, 32 or 36. Four-token spans and a shuffled remainder give 38/64 or 77/128 template targets. Four reshuffled queries finish the sequence. Raw IDs alone enter the model. “Hard” denotes the remaining generator positions, including predictable recall. This is synthetic. The longer generator also changes transition clustering and the fraction devoted to records.
* Seed 303 tunes only on Hetero L4, with training offset 20000 and validation/short/long seeds 30000/31000/32000. The two development seeds and six held-out initializations use disjoint data offsets 10000, 40000, 70000, 100000, 130000, 160000, 250000, 280000. The lock tests 1,840/1,840/1,376/2,102 distinct 64-ID prefixes in 16/32/24/48. Reusing the same examples across arms makes comparisons paired. These seed numbers also appear in older studies. No claim of virgin data across the repository.
* Validate on eight examples every 16 steps at offset +5000. Report fresh 64 on 24 examples and 128 on 6 fixed or 12 semantic/heterogeneous, using +6000/+7000 or +160000/+180000 for semantic. A missed target is right-censored at the horizon. A hit before growth measures a smaller model. No interpolation or replacement of misses with horizon costs.
* Primary goals always require perfect recall. V16 requires CE ≤1.03 and context/theme accuracy ≥.70/.75. V32 requires ≤2 and ≥.35/.50. V24 requires perfect alias, homonym and older-conflict recall. V48 requires CE ≤1.05. Secondary goals require perfect recall with CE ≤(1.22,1.03), (2,1.8), (1.3,1.2), (1.2,1.05,1) respectively. CE is in nats. The duplicated V48 threshold is intentional.

### Seed 303 and the freeze

After inspecting a .09 baseline learning curve, I used the lowest cumulative work to 1.05 with perfect validation recall in each family. S35 won both selective searches, M65 won dense and M50 won MoE. Growth improved the pilot primary cost on both backbones. COMBO combines S35 and G. MoD was ineligible for COMBO because it can see the suffix. P35 remains an independent confirmation arm. The pilot has one seed, an eight-example validation set and fresh 8/6 examples. This is limited tuning.


<details>
<summary>All 20 pilot runs and secondary milestones</summary>

|Pilot|Primary step|FLOPs to primary|FLOPs to 1.20 / 1.00|Horizon|64 CE|128 CE|Wrong 64/128|Peak|
|---|---|---|---|---|---|---|---|---|
|48D4 B|112|52171784|22359792 / 74534768|89435216|.9628|1.4266|0/0|8548|
|48D4 S35|80|33564353|20144741 / 60407535|80534593|.9716|1.3904|0/0|12020|
|48D4 S50|96|38320453|19159433 / 70256776|76640412|.9768|1.2684|0/0|12018|
|48D4 S65|—|miss|miss / miss|73107241|1.3316|1.4619|0/0|12014|
|48D4 P35|80|33601532|20175091 / 73872238|80581210|.9652|1.3849|0/0|12020|
|48D4 P50|—|miss|31986177 / miss|76726879|1.1004|1.3312|0/0|12018|
|48D4 P65|—|miss|miss / miss|72993090|1.3641|1.4990|0/0|12012|
|48D4 M50|96|40584296|20292528 / 60876216|81166160|.9689|1.4077|0/0|8676|
|48D4 M65|80|35484424|21290928 / 63871416|85159760|.9694|1.4452|0/0|8676|
|48D4 G|80|26335306|15801324 / 61418202|76318650|.9609|1.4531|0/0|8548|
|48M4 B|112|93000544|39857288 / 119571924|159427580|.9607|1.4214|0/0|14852|
|48M4 S35|80|61609115|36966834 / 110891416|147848035|.9685|1.3270|0/0|18324|
|48M4 S50|96|71431020|35708989 / 130966239|142874107|.9895|1.3198|0/0|18322|
|48M4 S65|—|miss|miss / miss|138280244|1.3303|1.4162|0/0|18316|
|48M4 P35|80|61678317|37025828 / 110966482|147930799|.9463|1.3986|0/0|18324|
|48M4 P50|—|miss|71490543 / miss|142971671|1.1022|1.3721|0/0|18322|
|48M4 P65|—|miss|miss / miss|137914269|1.3715|1.4860|0/0|18316|
|48M4 M50|80|49154862|29493371 / 88487092|117995457|.9620|1.3890|0/0|14980|
|48M4 M65|80|55158269|44126481 / 99291579|132393597|.9650|1.3552|0/0|14980|
|48M4 G|96|45709362|22854876 / 98858895|125424975|.9570|1.4532|0/0|14852|

</details>


## Held-out results

Six seeds per row. Goal and endpoints give joint successes out of six. The cost ratio sums FLOPs over paired primary hits only, intervention divided by base. The bracket gives pair count. Horizon FLOPs and peak slots give exact sums and maxima over all six. FLOPs per token and fresh CE are means, rounded. D and M have different denominators.


<details>
<summary>All 60 held-out task, backbone, depth and arm combinations</summary>

|Case|Goal|Final/64/128|Cost ratio [n]|Horizon sum|FLOPs/token|Peak|CE 64|CE 128|
|---|---|---|---|---|---|---|---|---|
|16D4 B|6|6/6/6|1.000 [6]|411596648|5582.6|5756|.9797|.7903|
|16D4 S35|6|5/6/6|1.222 [6]|380722567|5163.9|7572|1.0126|.8657|
|16D4 P35|5|4/5/5|1.296 [5]|381040135|5168.2|7572|1.0073|.8293|
|16D4 M65|6|6/6/6|0.938 [6]|385943912|5234.7|5884|.9821|.7861|
|16D4 G|6|6/6/6|0.846 [6]|333914940|4529.0|5756|.9849|.7954|
|16D4 S35G|5|4/5/6|0.905 [5]|303538435|4117.0|7572|1.0140|.8610|
|16M4 B|6|6/6/6|1.000 [6]|831284272|11275.0|12060|.9814|.7971|
|16M4 S35|6|3/6/6|1.153 [6]|784108459|10635.2|13876|1.0150|.8641|
|16M4 P35|6|3/6/5|1.206 [6]|784797060|10644.5|13876|1.0071|.8301|
|16M4 M50|6|6/6/6|0.602 [6]|580573980|7874.5|12188|.9793|.7704|
|16M4 G|6|6/6/6|0.594 [6]|628282777|8521.6|12060|.9840|.7853|
|16M4 S35G|6|5/6/6|0.733 [6]|582401845|7899.3|13876|1.0129|.8688|
|32D4 B|6|6/6/6|1.000 [6]|474556704|6436.6|7092|1.5890|1.5552|
|32D4 S35|6|6/6/6|0.994 [6]|432391484|5864.7|9796|1.6473|1.6566|
|32D4 P35|6|5/6/6|1.243 [6]|432622445|5867.8|9796|1.6533|1.6296|
|32D4 M65|6|6/6/6|0.946 [6]|448903968|6088.6|7220|1.5905|1.5497|
|32D4 G|6|6/6/6|0.609 [6]|396263958|5374.7|7092|1.5832|1.5658|
|32D4 S35G|6|6/6/6|0.690 [6]|354631205|4810.0|9796|1.6366|1.6841|
|32M4 B|6|6/6/6|1.000 [6]|893589216|12120.1|13396|1.5948|1.5569|
|32M4 S35|6|6/6/6|1.213 [6]|834444938|11317.9|16100|1.6458|1.6402|
|32M4 P35|6|5/6/6|1.214 [6]|834541957|11319.2|16100|1.6534|1.6337|
|32M4 M50|6|6/6/6|0.719 [6]|643128059|8723.0|13524|1.5939|1.5599|
|32M4 G|6|6/6/6|0.600 [6]|690235083|9361.9|13396|1.5858|1.5629|
|32M4 S35G|6|6/6/5|0.721 [6]|633111768|8587.1|16100|1.6392|1.6650|
|24D4 B|6|6/6/6|1.000 [6]|311641351|6340.4|7756|1.1200|1.0315|
|24D4 S35|6|6/6/6|0.922 [6]|286983008|5838.7|10076|1.1546|1.0997|
|24D4 P35|6|6/6/6|0.926 [6]|287603793|5851.3|10076|1.1471|1.0360|
|24D4 M65|6|6/6/6|0.945 [6]|294617227|5994.0|7884|1.1194|.9777|
|24D4 G|6|6/6/6|0.758 [6]|259207667|5273.6|7756|1.1308|.9630|
|24D4 S35G|6|6/6/6|0.755 [6]|234873341|4778.5|10076|1.1548|1.1237|
|24M4 B|6|6/6/6|1.000 [6]|591571592|12035.6|14060|1.1210|1.0108|
|24M4 S35|6|6/6/6|0.941 [6]|555990426|11311.7|16380|1.1547|1.0848|
|24M4 P35|6|6/6/6|0.944 [6]|556819143|11328.5|16380|1.1384|1.0238|
|24M4 M50|6|6/6/6|0.718 [6]|424936132|8645.3|14188|1.1137|.9834|
|24M4 G|6|6/6/6|0.618 [6]|455609920|9269.4|14060|1.1088|.9758|
|24M4 S35G|6|6/6/6|0.622 [6]|420745354|8560.1|16380|1.1520|1.0711|
|48D4 B|6|6/6/0|1.000 [6]|536625736|7278.5|8548|.9562|1.3952|
|48D4 S35|6|6/6/0|0.849 [6]|483140495|6553.0|12020|.9580|1.3585|
|48D4 P35|6|6/6/0|0.850 [6]|483467047|6557.4|12020|.9586|1.3594|
|48D4 M65|6|6/6/0|0.952 [6]|510973000|6930.5|8676|.9516|1.3910|
|48D4 G|6|6/6/0|0.703 [6]|457928264|6211.0|8548|.9538|1.4066|
|48D4 S35G|6|6/6/0|0.582 [6]|404926224|5492.2|12020|.9576|1.3564|
|48D6 B|6|6/6/0|1.000 [6]|694024454|9413.3|10020|.9579|1.4040|
|48D6 S35|6|6/6/0|0.895 [6]|639392451|8672.3|13492|.9617|1.3706|
|48D6 P35|6|6/6/0|0.922 [6]|639824157|8678.2|13492|.9635|1.3651|
|48D6 M65|6|6/6/0|0.864 [6]|655545350|8891.4|10212|.9575|1.3947|
|48D6 G|6|6/6/0|0.660 [6]|575978246|7812.2|10020|.9577|1.4064|
|48D6 S35G|6|6/6/0|0.536 [6]|522104994|7081.5|13492|.9537|1.3752|
|48M4 B|6|6/6/0|1.000 [6]|956510050|12973.5|14852|.9567|1.3928|
|48M4 S35|6|6/6/0|0.899 [6]|887044231|12031.3|18324|.9608|1.3574|
|48M4 P35|6|6/6/0|0.957 [6]|887543025|12038.1|18324|.9636|1.3531|
|48M4 M50|6|6/6/0|0.762 [6]|707737282|9599.3|14980|.9588|1.3967|
|48M4 G|6|6/6/0|0.617 [6]|752573082|10207.4|14852|.9501|1.3730|
|48M4 S35G|6|6/6/0|0.529 [6]|684072550|9278.3|18324|.9529|1.3377|
|48M6 B|6|6/6/0|1.000 [6]|1323850047|17955.9|19476|.9569|1.3895|
|48M6 S35|6|6/6/0|0.917 [6]|1252009281|16981.5|22948|.9541|1.3577|
|48M6 P35|6|6/6/0|0.975 [6]|1252609436|16989.6|22948|.9555|1.3599|
|48M6 M50|6|6/6/0|0.717 [6]|950038911|12885.7|19668|.9542|1.3833|
|48M6 G|6|6/6/0|0.582 [6]|1017950205|13806.8|19476|.9544|1.3904|
|48M6 S35G|6|6/6/0|0.543 [6]|947667772|12853.6|22948|.9578|1.3590|

</details>

Held-out semantic endpoints gave 19008/19008 alias, 6336/6336 homonym, 2568/2568 older-conflict. All eight addresses recovered in 72/72 fits.


<details>
<summary>Exact cumulative FLOPs per first sampled hit, by seed</summary>

Rows list the eight primary costs in seed order. Secondary cells give exact sums across successful fits followed by the count in brackets. Miss masks above identify the censored seeds. Per-seed secondary costs, steps and every sampled CE and cumulative count are in `hits` and `curve` in the two training outputs.

|Case|Primary costs by seed|Secondary 1|Secondary 2|Secondary 3|
|---|---|---|---|---|
|16D4 B|22866016 22863432 40024800 45729904 11432704 17152400 11436504 34304952|62886712 [8]|200094056 [8]||
|16D4 S35|26437152 21150544 21154985 63458841 31723380 31726895 10574859 37020361|58182824 [8]|243247017 [8]||
|16D4 P35|37043253 21165936 37056878 52926716 37046359 — 10592953 47629907|63569491 [8]|222287293 [7]||
|16D4 M65|21440864 21438280 21444816 32157648 10720128 42878384 10723928 32167224|58967544 [8]|182251448 [8]||
|16D4 G|14235192 14233866 27073088 32785444 14235348 32783784 7119390 21355830|46267806 [8]|163821942 [8]||
|16D4 S35G|12585147 12583541 24155035 40019623 24151090 — 6289262 34730449|34600845 [8]|154514147 [7]||
|16M4 B|57722273 46173361 80849174 92324041 57701752 92367127 23095591 69292974|103897469 [8]|484889839 [8]||
|16M4 S35|54460218 43572648 43577944 130666165 54388026 119825618 54350880 76271248|119802769 [8]|577112747 [8]||
|16M4 P35|54505028 43593693 76298447 109000015 76317997 119911957 43600798 76286465|130898541 [8]|599514400 [8]||
|16M4 M50|32280090 32276384 32331727 48296178 40232564 64553657 16103625 48539538|80735422 [8]|282299172 [8]||
|16M4 G|23639928 23638602 58521546 35458020 46997381 58553286 11821758 35462934|70922202 [8]|247640346 [8]||
|16M4 S35G|31751735 21167721 64351825 75277912 42623238 31754909 26461844 64384169|63506568 [8]|357773353 [8]||
|32D4 B|6591952 6589064 19775552 19768104 6593472 6589824 6588760 13184664|79090960 [8]|144986464 [8]||
|32D4 S35|12012457 12003563 18019698 24016266 6006749 6009408 12006893 5999713|84065784 [8]|132104968 [8]||
|32D4 P35|12020648 12027290 18033674 30035593 6022791 6023674 18017710 12020492|96191986 [8]|144216932 [8]||
|32D4 M65|6235664 6232776 18706688 18699240 6237184 6233536 6232472 12472088|74815504 [8]|118446304 [8]||
|32D4 G|4416580 4415098 8833472 13245762 4417360 4415488 4414942 8833550|48576452 [8]|83898952 [8]||
|32D4 S35G|7696697 7689644 7691236 15383522 3848388 7691409 7691111 7694433|57692845 [8]|84621768 [8]||
|32M4 B|12416217 12410048 24795421 37193996 12411141 12417149 24759417 12412590|136413522 [8]|260535122 [8]||
|32M4 S35|11622139 11603393 46244463 46396885 11598518 11603917 22994405 11603792|150450591 [8]|266402144 [8]||
|32M4 P35|23201587 11599789 46202826 46438967 11615988 11631552 22987215 11601905|173671293 [8]|289520568 [8]||
|32M4 M50|8931998 8937950 26749909 26689251 8943582 8929343 8907012 8955265|98148580 [8]|187429185 [8]||
|32M4 G|6767764 6766282 20303136 20299314 6768544 6766672 13531706 6766906|81203340 [8]|135337574 [8]||
|32M4 S35G|5994914 11978635 11983582 47517818 5994695 5988519 11979558 5992635|71897413 [8]|131822470 [8]||
|24D4 B|12974675 12972167 6486697 6491079 6493229 12968329 6492005 6481122|136272318 [8]|220728641 [8]||
|24D4 S35|11961260 11955786 5976318 5987028 5989738 11948705 5978842 5978338|131536646 [8]|245145240 [8]||
|24D4 P35|11997973 11996443 6010998 6007331 6011668 11992834 6010687 6001262|143925022 [8]|281661665 [8]||
|24D4 M65|12262429 12260111 6133379 6136111 6136801 12256553 6135717 6125354|122663695 [8]|214781468 [8]||
|24D4 G|4297236 12927208 8603981 4300373 4309369 4298646 8611453 4298472|107639505 [8]|172458973 [8]||
|24D4 S35G|3802311 15261284 11432643 3804633 3813850 3804859 3812644 7617119|102862051 [8]|181666120 [8]||
|24M4 B|24633793 24624345 12311178 12322764 12320690 24626493 12316613 12308912|295658000 [8]|443580452 [8]||
|24M4 S35|23184710 23162593 11580785 11598754 11605003 23176702 11591720 11595463|278054624 [8]|498102228 [8]||
|24M4 P35|23243277 23201878 11638254 11646007 11640590 23232709 11634431 11628783|325011838 [8]|464182409 [8]||
|24M4 M50|17683914 17683343 8833982 8824443 8834473 17681865 8851441 8838879|194503947 [8]|283061710 [8]||
|24M4 G|6647848 19982196 13307613 6651483 6661099 6650822 13313551 6650596|153118406 [8]|231064718 [8]||
|24M4 S35G|5951478 47029823 11903681 5947943 5961451 5954319 11916553 11913737|172088833 [8]|375744370 [8]||
|48D4 B|44722624 37266624 59625808 37266016 52171480 22364200 37264800 52168136|171427808 [8]|342849688 [8]|499360936 [8]|
|48D4 S35|40261362 40267232 53685332 26840123 40255759 20144309 33551905 46964799|140960334 [8]|301970821 [8]|442875141 [8]|
|48D4 P35|40303217 33589172 53728793 26881011 40293420 26883551 33599305 40310294|154657877 [8]|295588763 [8]|429818730 [8]|
|48D4 M65|42584896 35485184 56775504 35484576 49677464 21295336 35483360 49674120|156135296 [8]|326460440 [8]|447106904 [8]|
|48D4 G|31604208 31603584 46508280 26335384 31600932 21070772 26334760 31600464|115877312 [8]|246658384 [8]|401885808 [8]|
|48D4 S35G|27233798 27238955 40641825 13619326 27233429 13622637 22695883 33932201|90793765 [8]|206218054 [8]|316119184 [8]|
|48D6 B|57841040 48197552 77114908 57837424 67473906 28924814 48194840 57830192|212069952 [8]|443414676 [8]|674757140 [8]|
|48D6 S35|53283129 53291682 71053824 44412938 62157746 26661345 44403295 53272273|177691412 [8]|408536232 [8]|586123693 [8]|
|48D6 P35|53340262 44465068 71101623 44466370 62213012 35581003 44467694 53346196|195821205 [8]|408981228 [8]|577723940 [8]|
|48D6 M65|54634448 45525392 72839452 45524488 54624956 27321518 45522680 45521324|191210850 [8]|391514258 [8]|610028546 [8]|
|48D6 G|38163416 31801160 57438616 31800700 38158586 25444194 31799780 38157896|139925472 [8]|292764348 [8]|469151336 [8]|
|48D6 S35G|33744965 33752995 51502581 22499350 33744154 16883649 28121195 28121203|112520511 [8]|248370092 [8]|374130852 [8]|
|48M4 B|79695856 53141403 106279411 66421273 79709651 39850714 66415671 79695751|292243747 [8]|571209730 [8]|850202052 [8]|
|48M4 S35|73911545 73939673 98572902 49284198 73906777 36972048 61598409 73908746|246492574 [8]|542094298 [8]|813130824 [8]|
|48M4 P35|73974367 61642885 98651211 49343559 86300292 49346117 61667670 73994469|283866797 [8]|554920570 [8]|801360078 [8]|
|48M4 M50|88480679 39273003 78604117 49124635 58928080 39231044 49151214 58895871|206181757 [8]|461688643 [8]|619033492 [8]|
|48M4 G|45711312 38091616 72285296 30472076 45708036 45710220 38090680 38090212|167603360 [8]|354159448 [8]|618147064 [8]|
|48M4 S35G|40113168 40123537 64732614 26745406 40109472 40117048 26738511 33427619|153788588 [8]|312107375 [8]|517925237 [8]|
|48M6 B|110291037 91918477 147093616 91928708 110318605 55162537 91924095 110295574|386065275 [8]|808932649 [8]|1213462664 [8]|
|48M6 S35|104299343 86975204 139131899 69569034 104336205 69566845 86946947 86955079|365323200 [8]|747780556 [8]|1078127603 [8]|
|48M6 P35|104399233 87027766 139159705 69640549 121809932 87037118 87042711 87058084|365893059 [8]|783175098 [8]|1113592397 [8]|
|48M6 M50|92297489 65948666 105465245 65931561 79060101 52721141 66008667 65960425|290068321 [8]|593393295 [8]|831016259 [8]|
|48M6 G|59323928 49434920 96110051 49434460 59319098 49435955 39548902 59318408|217514016 [8]|461925722 [8]|823998773 [8]|
|48M6 S35G|53634062 88398888 88392309 35761974 71000095 35763104 44687643 53626963|196695506 [8]|471265038 [8]|758852048 [8]|

</details>

### Does growth still win after the lift?

As a post hoc sensitivity check, require the first successful checkpoint **strictly after** the lift for the growing arm. The first such checkpoint is 16 updates later, when MoE sibling competition has opened. The full-size base can qualify from step 16. This asks how much work buys a passing full-depth endpoint. The script emits every required point in `curve`.

|Held out|Arm|Early first hits|Post-lift hits|Post-lift FLOPs|Paired B FLOPs|Lower cost|Change|
|---|---|---|---|---|---|---|---|
|Certified|G|30|36/36|1,395,474,293|903,821,124|8|+54.40%|
|Certified|S35G|26|35/36|1,330,977,059|886,668,724|7|+50.11%|
|V48|G|20|24/24|1,390,184,646|1,643,332,130|18|-15.40%|
|V48|S35G|18|24/24|1,245,122,469|1,643,332,130|20|-24.23%|
|All|G|50|60/60|2,785,658,939|2,547,153,254|26|+9.36%|
|All|S35G|44|59/60|2,576,099,528|2,530,000,854|27|+1.82%|

The difference is largest on the certified tasks, where an already full-size baseline often passes well before the planned lift. GROW reduced full-horizon training work from 7,025,250,070 to 5,567,944,142 FLOPs across both held-out suites. COMBO had lower horizon work at 5,088,073,488 but failed the strict recall requirement.

All 192 Hetero runs including development missed the 1.05 gate on fresh 128 despite perfect recall. Held-out baseline mean CE went from .9569 to 1.3954, compared with .9540 to 1.3941 for GROW. Loss-only selection improved long CE in 21/24 Hetero pairs but lost 34/36 certified long pairs. Short-term savings and length transfer do not reliably coincide.

### Hetero breakdown

Held-out seeds only. Phase cost is the exact sum over six complete runs. The middle lift costs zero tensor FLOPs. Early hits are primary hits at or before step 96. Hard and template CE partition fresh 64 predictions. Validation CE weights each token equally.


<details>
<summary>Exact phase costs, template CE and measured backward support</summary>

|Case|Before or unsplit|After|Early hits|Hard|Template|F VJP %|G VJP %|
|---|---|---|---|---|---|---|---|
|48D4 B|536625736|0|3|2.2532|.0687|100.00%|100.00%|
|48D4 S35|483140495|0|4|2.2529|.0721|90.30%|90.30%|
|48D4 P35|483467047|0|5|2.2516|.0739|90.39%|90.39%|
|48D4 M65|510973000|0|3|2.2447|.0669|100.00%|100.00%|
|48D4 G|189611520|268316744|5|2.2475|.0687|100.00%|100.00%|
|48D4 S35G|163416797|241509427|4|2.2488|.0742|87.48%|87.48%|
|48D6 B|694024454|0|4|2.2569|.0691|100.00%|100.00%|
|48D6 S35|639392451|0|4|2.2625|.0717|93.03%|93.03%|
|48D6 P35|639824157|0|4|2.2602|.0763|93.13%|93.13%|
|48D6 M65|655545350|0|5|2.2574|.0682|100.00%|100.00%|
|48D6 G|228960256|347017990|5|2.2581|.0679|100.00%|100.00%|
|48D6 S35G|202493882|319611112|5|2.2443|.0707|91.15%|91.15%|
|48M4 B|956510050|0|5|2.2574|.0668|100.00%|100.00%|
|48M4 S35|887044231|0|5|2.2617|.0707|90.30%|90.30%|
|48M4 P35|887543025|0|4|2.2612|.0757|90.38%|90.38%|
|48M4 M50|707737282|0|5|2.2606|.0681|100.00%|100.00%|
|48M4 G|274254144|478318938|5|2.2370|.0696|100.00%|100.00%|
|48M4 S35G|240679249|443393301|5|2.2444|.0693|87.47%|87.47%|
|48M6 B|1323850047|0|5|2.2587|.0662|100.00%|100.00%|
|48M6 S35|1252009281|0|5|2.2481|.0688|93.03%|93.03%|
|48M6 P35|1252609436|0|4|2.2458|.0727|93.13%|93.13%|
|48M6 M50|950038911|0|5|2.2504|.0674|100.00%|100.00%|
|48M6 G|355923328|662026877|5|2.2523|.0663|100.00%|100.00%|
|48M6 S35G|321776826|625890946|4|2.2576|.0686|91.15%|91.15%|

</details>


VJP percentages are relative to executed rows at actual depths. On Hetero, S35 and P35 retain 42/64 head rows. Their unprotected/protected counts of skipped matching copies follow.

* S35 skipped 62781 confident and 20697 borderline matching copies across 24 fits.
* P35 skipped 69487 confident and 0 borderline matching copies across 24 fits.

## What the math and audits establish

**SEL-BWD.** Compute every CE, select `ceil(m(100−p)/100)` and retain the original 1/m scale. S sorts by descending CE. P puts correct proposed copies with posterior ≤.99 first, nonmatching rows next and correct copies above .99 last, with CE and then row order breaking ties. The posterior is the final softmax mass on the reader's proposed ID, using the higher-mass slot on semantic inputs. This is a loss-threshold proxy, without a second reference model. A fixed quota can drop even protected rows. Semantic address auxiliary gradients stay dense.

The head gathers surviving row references. At deeper shears the **actual nonzero support** controls both dX and dW, preserving order. G reads the second rail cotangent. F's two legs read the updated first. The transposed prefix tree still visits all tokens, and the successor path scatters credit to previous rows. Therefore a later active token can give a skipped source a nonzero cotangent. Reusing the original selector for all legs violates the requested differential equivalence. Reconstruction still runs the entire active forward shear. The simple 2P forward plus a proportionally thinned 6P backward estimate would overstate savings.


All 30 comparisons, 69,848 parameter gradients, matched masked full backward bit for bit. Largest absolute difference 0. The F-leg count exceeded the naive quota in every comparison by at least 63 rows. For example a dense L6 witness at 65% depth capacity retained 23 rows but required 321/384 F VJPs.

**REV-MoD.** For each sequence score `sᵢ = tanh(w·u′ᵢ)`. Select the highest `ceil(cN)`, ties by lower index. Treat magnitudes ≤10⁻¹² as zero in ranking only. On a winner use `α(1+sᵢ)G(u′ᵢ)`, with a trainable continuous gate. Bypasses perform no G arithmetic. Since u′ remains intact, reconstruct the same mask, subtract the selected second-rail increments and then subtract F on recovered v. This is an algebraic inverse, including deterministic ties. The two shear Jacobians have determinant one inside a smooth routing cell. The measured two-sided output jump near a tie was 0.09188853. The discontinuity precludes a derivative there. The ranking deadband moves some switching surfaces, with no universal floating-point guarantee.

**GROW.** Steps 1–96 (1–64 semantic) use half depth and, for M, two experts. The interleaved lift replaces each layer by an F-only then a G-only layer. The old branches keep their old effective scale, equivalent to doubling their functions at the new nominal scale. New complementary branches copy the first leg and use a zero last leg with fresh moments. This matters because tanh prevents arbitrary rescaling of G inside its last weight. A second audited lift keeps the old pair together and appends an identity pair. Both copy all retained first and grouped second moments exactly. New common paths use global optimizer age, new routed paths start at zero visits. No new gradient history is fabricated.

Each old expert has four children with copied logits, weights, bias, moments, event ages and decay snapshots. A 2⁻³⁰ priority offset derived from two signs picks a preferred sibling. The softmax sees the original logits. For 16 updates one child per parent is mandatory. With identical children, the two parent contributions and their order are preserved. Simply cloning and taking unrestricted top-2 can select two siblings. At the lift we check every logit and CE on one fixed validation sequence and charge zero arithmetic for copying, zeroing and scale metadata, while counting simultaneous old/new slots. Release is measured on the same sequence by toggling the constraint on unchanged weights. Equal inherited states need not yield equal future optimizer trajectories.

The 20 additional trained growth checks span both lifts, dense and MoE, L4 and L6, plus a depth gate and selection together. Two 128-token examples per check gave maximum logit or loss change 0. Immediate unrestricted mitosis gave |ΔCE| from 0.00481586 to 0.073566.

**Work and slots.** One operation per scalar add, subtract, multiply, divide, power, exp, log, tanh or square root, including additions to zero. A MAC costs two. Sign flips, comparisons, integer indexing, RNG, copies, sorting, reads, allocation, initialization, probes and validation are outside the count. `ledger` evaluates integer shape formulas plus actual route hits, nonempty chunks, nonzero cotangents, expert visits and delayed decays. A two-leg block has 48 weights, 96 product FLOPs forward and 192 for its two matrix adjoints per active row. A step adds embedding, readout, semantic auxiliary, reconstruction, scan and optimizer work. Sorting and gathering rows can take time at zero counted FLOPs. Overloaded arithmetic checked the model and update subtotals on 64 regular and four growth steps, including two zero-operation lifts. All 89,856 training steps per pass check their parameter, state and peak counts.

With `t = BNd`, forward carries t and reverse exactly 2t at every layer boundary, including the output transition. No MoD or top-K tape persists between layers. Peak tensor slots include parameters, first/second moments, gradients, biases, event and load arrays, input IDs, labels, read plans, chunk/tile workspace and selector staging. Arena counts explicit tensor elements only. Scalar registers, schedule and scale metadata, Python objects, index/reference views, sort temporaries, diagnostic copies and evaluation snapshots are outside the slot definition. Python memory usage will differ. An audit can retain full traces separately.

**Identity.** Run each basis vector of the 4×16 input with fixed IDs 0,1,0,1. Check forward and inverse route sets. For each actual coordinate write with increments a,b and post-write coordinates x,y add `|a−b| + ulp(x) + ulp(y)` in exact units of 2⁻¹⁰⁷⁴. This triangle bound B_T dominates the sum of absolute reconstruction errors and therefore the Frobenius norm at each boundary. The script compares integer squares, emits the exact dyadic mantissa and exponent and rounds B_T upward before dividing by eight. A normalized error below 1/8 excludes a rank-deficient recovered identity. This probe does not imply exact binary64 reconstruction of arbitrary data, FP16 or INT8 stability, or causal prediction.

Across 540 corrected pilot, confirmation and pre/post-growth probes, maximum δ was 4.45646689e-14 against 10⁻¹². Maximum actual Frobenius error was 2.33140492e-15.

**Five-point derivatives.** All 23,400/23,400 physical trainable coefficients passed the relative threshold 10⁻⁵. Worst relative error 6.77479e-08, worst absolute 1.07244e-10. The stencil uses ±h and ±2h on the masked 1/m objective plus semantic auxiliary. The same selected head rows, MoD rows, expert sets and address digits must hold at all four points. Among 93,892 evaluations, 73 candidate stencils crossed a cell and required smaller steps. There were 683 weak-gradient retries. None of the coordinates were omitted. Eight-token witnesses rotate fillers, use two-row scan blocks and force expert pairs with large selection-only biases. Coverage spans the ten target shapes with the two selectors and depth capacities distributed across coordinates, without testing every parameter in every combination or differentiating the optimizer.

## rig14 · rational wall time scenarios

Hardware is the supplied specification. Two 24 GB RTX 3090s provide 936 GB/s each, 71 or 142 TF FP16 each, 284 TOPS INT8 each, 56 GB/s NVLink and 24 GB/s aggregate Gen3 host service. Twelve 32 GB MI50s provide 384 GB HBM2, 1,024 GB/s each, 321.6 TF FP16 and 643.2 TOPS INT8 total. Each four-card clique has four 12 GB/s local links and one 12 GB/s host link. Three cliques give 36 GB/s to host. Two Xeon Gold 6238Rs have 2×384 GB DDR4-2933, 220 GB/s modeled and 281.6 GB/s nominal peak. Decimal units. Combined native INT8 peak is 1,211.2 TOPS.

Main table shows days per **100B tokens**. Use ×0.1, ×2 or ×10 for 10B, 200B or 1T. The executable emits exact fractions for all four. These are steady-state scenarios, ignoring last partial steps. The main case is 32 microbatches of 4,096 tokens at 35% of conservative math rates, full specified link rates. The two FP32 columns use master/first moment state. All other columns use stochastic BF16 weights, INT8 first moments and group metadata. Ping and pipe use FP16 reversible 8P. Other columns use the pipeline. Mixed+C2 applies the evidence rule below. Total gain divides compressed reversible FP16 ping time by mixed pipeline time with that rule.

|B total/active|FP32 ping|FP32 pipe|Ping|Pipe|Ping ÷ pipe|6P|Mixed|INT8|Progressive|Mixed+C2|Total gain|
|---|---|---|---|---|---|---|---|---|---|---|---|
|30/0.8|86.2|83.0|86.2|80.1|1.076×|66.7|59.9|55.3|62.7|59.9|1.439×|
|30/3|215.3|231.5|214.8|228.6|0.939×|178.0|152.7|127.4|159.0|152.7|1.407×|
|80/1.5|192.0|178.7|192.0|171.0|1.123×|1,260.2|133.0|128.1|140.1|133.0|1.443×|
|80/5|388.0|414.8|387.4|407.2|0.951×|1,260.2|280.6|238.5|291.2|280.6|1.380×|
|90/3|273.6|289.6|273.6|280.9|0.974×|1,417.3|205.0|179.7|211.3|205.0|1.335×|
|90/6|459.7|492.0|458.9|483.4|0.949×|1,417.3|331.5|280.9|344.2|331.5|1.384×|
|120/4|OOM|OOM|2,047.7|1,891.6|1.083×|1,889.5|1,891.6|1,891.6|1,891.6|1,891.6|1.083×|
|120/8|OOM|OOM|2,026.1|1,891.6|1.071×|1,889.5|1,891.6|1,891.6|1,891.6|1,891.6|1.071×|
|180/6|OOM|OOM|3,071.5|2,835.5|1.083×|OOM|2,835.5|2,835.5|2,835.5|2,835.5|1.083×|


<details>
<summary>Like-for-like schedules at each precision</summary>

Each cell gives ping / pipe days for 100B tokens, compressed state, 4K and 32 microbatches. 6P stores activations. At 80B the 6P pipeline needs host gradient streaming while 8P retains gradients locally. This makes removing recomputation much slower in that placement.

|B total/active|FP16 8P|FP16 6P|Mixed|INT8|Progressive|
|---|---|---|---|---|---|
|30/0.8|86.2 / 80.1|67.2 / 66.7|86.2 / 59.9|86.2 / 55.3|86.2 / 62.7|
|30/3|214.8 / 228.6|168.2 / 178.0|131.3 / 152.7|110.7 / 127.4|141.9 / 159.0|
|80/1.5|192.0 / 171.0|154.0 / 1,260.2|192.0 / 133.0|192.0 / 128.1|192.0 / 140.1|
|80/5|387.4 / 407.2|309.7 / 1,260.2|248.2 / 280.6|214.0 / 238.5|265.9 / 291.2|
|90/3|273.6 / 280.9|1,491.5 / 1,417.3|201.3 / 205.0|201.3 / 179.7|219.4 / 211.3|
|90/6|458.9 / 483.4|1,475.3 / 1,417.3|292.0 / 331.5|250.9 / 280.9|313.2 / 344.2|
|120/4|2,047.7 / 1,891.6|2,005.5 / 1,889.5|2,047.7 / 1,891.6|2,047.7 / 1,891.6|2,047.7 / 1,891.6|
|120/8|2,026.1 / 1,891.6|1,983.9 / 1,889.5|2,026.1 / 1,891.6|2,026.1 / 1,891.6|2,026.1 / 1,891.6|
|180/6|3,071.5 / 2,835.5|OOM / OOM|3,071.5 / 2,835.5|3,071.5 / 2,835.5|3,071.5 / 2,835.5|

For 30B/3B, reversible FP16 pipeline time is 46,832/1,809 s per update. The mixed pipeline takes 31,280/1,809 s. Mixed ping-pong is faster at 62,753/4,221 s. With 0.8B active instead, the NV uplink dominates ping-pong and the pipeline wins.

</details>

The admissible C2 multiplier on compute time was **1** (none). I chose a conservative transfer rule before the V48 confirmation runs. It considers each MoE intervention alone. For example, V48 MoE L4 GROW spent 45,710,220 FLOPs to goal on seed 8191 versus 39,850,714 for B. This single higher cost disqualified it despite lower aggregate cost. It excludes any suffix dependence or endpoint recall error across the five held-out task/depth combinations, any missed or slower paired V48 primary target, a V48 depth-specific mean CE increase above .01 at either length, or no horizon saving at either depth. If eligible, take the larger of the two V48 fixed-token work ratios and scale matrix service only. Never multiply variants or assume fewer optimizer bytes. This would still be an extrapolation. The rule evaluates V48 CE only against its own baseline. It does not require absolute N128 target attainment or CE parity on the certified tasks. The rig command validates paired case order and records input hashes. Without evidence it defaults to hardware only.

|Candidate|Leaks|Recall endpoints|Miss/slower pairs|CE gates|L4 / L6 work ratios|
|---|---|---|---|---|---|
|G|0|0|1|0|0.7868 / 0.7689|
|M50|29|0|0|0|0.7399 / 0.7176|
|P35|0|0|4|0|0.9279 / 0.9462|
|S35|0|0|1|0|0.9274 / 0.9457|
|S35G|0|1|1|0|0.7152 / 0.7158|

### Placement, traffic and capacity assumptions

* The (width, layers) proxies for 30/80/90/120/180B are (3072,32), (4096,48), (4096,48), (5120,64), (6144,80). Ping keeps A/3 active parameters of trunk on the NV pair and distributes the remaining P−A/3 weights and 2A/3 active work uniformly on the three cliques. All routed traffic crosses vendors. Pipe has four equal-depth, equal-active stages. Stage 0 holds P/9 and each PEX stage 8P/27 to reflect unequal capacity. Ideal fractional sharding and more cold experts on MI50 are assumptions. Local routing stays within each island.
* Let T = microbatch count × context. Ping crosses 2TL packets per vector, d+8 bytes each for a half-width BF16 vector with tag. Use six vectors including reconstruction and adjoints, or four at 6P. Pipe has three cuts, each 2Td bytes forward and 4Td backward for primal plus cotangent. The 6P reverse transfers only the cotangent. Endpoints see one cut, middle stages two. Each host crossing consumes both uplinks and RAM write/read. Local route fractions are 1/2 NV and 3/4 PEX, with 3/4 on-switch ingress in ping. Include v ring collectives per trunk layer, each `2(c−1)Td` bytes across c cards for v=6 or 4. No cross-vendor device P2P.
* A stage with W weights reserves 2 GB/card, a 16-element workspace per token-coordinate and two elements per in-flight boundary, or six elements per layer at 6P. 1F1B flight counts are 4/3/2/1. The model tries 2W device weight bytes plus 2W accumulated gradient bytes. On any overflow it streams 2W gradients per microbatch from every stage to a 1.02P-byte host accumulator. Either way refresh 2W bytes once per update. It assumes all experts touched and no extra replicas. Device BW includes weight reads, gradients, activations, peer and host traffic. `region` gives the byte equations. Gradient compression and stochastic rounding are assumptions without quality tests.
* FP32 state uses 8.06 B/parameter, compressed 3.06. State alone fits 95B or 250B, dropping to 93B or 245B after a 16 GB reserve. At 180B, 360 GB weights fit with 4K reversible buffers. Compressed host state, reserve and accumulator total 750.4 GB. At 235B, 719.1 GB state alone fits, but 470 GB weights exceed VRAM. A 180B hot tier leaves 55B cold. The same accumulator would exceed host capacity. No 235B training-rate claim follows from a cold overlay.
* Per-stage math seconds are `TA_stage(f/FP+i/INT)/utilization`. The FP16 and INT8 op multipliers are (8,0), (6,0), (2,6), (0,8). Mixed puts forward, replay and dX on INT8, dW on FP16. Its 1.6× ideal assumes a 2× integer rate. Progressive uses half the tokens at full INT8, then one quarter mixed and one quarter reversible FP16. Durations add. The MI50 INT8 scenario assumes native v_dot4_i32_i8 throughput, the 3090 scenario native tensor operations. Activation storage stays 16-bit. Integer compute provides no guarantee of bit-exact inversion.
* Price each main resource independently, take the slowest, divide by pipeline efficiency `M/(M+3)` and add the slowest refresh/update service as a barrier. Bubble fractions are 3/35 or 3/11 for M=32 or 8, zero for ping. The model also emits ideal overlap and serialized service. The bubble expression assumes balanced scheduling. Contention within a link is summed. Correlated stalls, CPU optimizer compute, kernel launches, conversion, thermals, poor load balance and software compatibility are unpriced. Neither the quoted days nor the serialized estimate guarantee measured performance.


<details>
<summary>Bottlenecks, OOM cases and budget sensitivity</summary>

For compressed FP16 8P, each pair gives the slowest main resource then update resource. Compute0 denotes NV, compute1 a tied MI stage. Host means PCIe. Times are days for 100B except the last column, which gives 10B/100B/200B/1T for the mixed 4K pipeline.

|B total/active|Ping|Pipe|Pipe 8K|Pipe M8|Peak 4K|Mixed days at four budgets|
|---|---|---|---|---|---|---|
|30/0.8|NV.host / PEX1.host|compute1 / PEX1.host|67.1|172.5|55.3|6.0 / 59.9 / 119.8 / 599.0|
|30/3|compute0 / PEX1.host|compute1 / PEX1.host|215.5|359.1|97.0|15.3 / 152.7 / 305.4 / 1,526.9|
|80/1.5|NV.host / PEX1.host|compute1 / PEX1.host|136.1|406.3|128.1|13.3 / 133.0 / 266.1 / 1,330.3|
|80/5|compute0 / PEX1.host|compute1 / PEX1.host|372.3|703.2|187.9|28.1 / 280.6 / 561.3 / 2,806.4|
|90/3|compute0 / PEX1.host|compute1 / PEX1.host|241.7|568.5|149.3|20.5 / 205.0 / 410.0 / 2,050.2|
|90/6|compute0 / PEX1.host|compute1 / PEX1.host|444.1|823.0|220.2|33.2 / 331.5 / 663.1 / 3,315.4|
|120/4|PEX1.host / PEX1.host|PEX1.host / DDR|949.0|2,525.2|1,891.6|189.2 / 1,891.6 / 3,783.2 / 18,916.1|
|120/8|PEX1.host / PEX1.host|PEX1.host / DDR|949.0|2,525.2|1,891.6|189.2 / 1,891.6 / 3,783.2 / 18,916.1|
|180/6|PEX1.host / PEX1.host|PEX1.host / DDR|1,421.6|3,785.4|2,835.5|283.5 / 2,835.5 / 5,670.9 / 28,354.7|

Peak uses full nominal rates including 142 TF per 3090. In the 1,080 scenarios, progressive rows inherit the reversible footprint. The following counts cover all fits by schedule, with OOM excluded from bottleneck counts.

|Schedule|Mode|OOM / total|Main critical resource counts|Barrier critical resource counts|
|---|---|---|---|---|
|ping|fp8P|20/108|NV.host 36, compute0 24, compute1 12, PEX1.host 16|PEX1.host 70, DDR 18|
|ping|fp6P|36/108|NV.host 24, compute0 10, compute1 6, PEX1.host 32|PEX1.host 58, DDR 14|
|ping|mix8P|20/108|NV.host 54, compute1 18, PEX1.host 16|PEX1.host 70, DDR 18|
|ping|int8P|20/108|NV.host 54, compute1 18, PEX1.host 16|PEX1.host 70, DDR 18|
|ping|progressive|20/108|phase-dependent|phase-dependent|
|pipe|fp8P|18/108|compute1 60, PEX1.peer 12, PEX1.host 18|DDR 54, PEX1.host 36|
|pipe|fp6P|40/108|compute1 18, PEX1.peer 6, PEX1.host 44|DDR 56, PEX1.host 12|
|pipe|mix8P|18/108|compute1 54, PEX1.peer 18, PEX1.host 18|DDR 54, PEX1.host 36|
|pipe|int8P|18/108|PEX1.peer 30, compute1 42, PEX1.host 18|DDR 54, PEX1.host 36|
|pipe|progressive|18/108|phase-dependent|phase-dependent|

All OOM patterns are listed below. The two utilization settings give identical fit decisions. A size code gives total/active B. Each group combines cases only when the same resources overflow.

|State|N×M|Schedule|Exceeded|Sizes|Regimes|
|---|---|---|---|---|---|
|master32|4096×32|ping|host|90/3 90/6 120/4 120/8|fp6P|
|master32|4096×32|pipe|host|90/3 90/6 120/4 120/8|fp6P|
|master32|8192×32|ping|host|90/3 90/6 120/4 120/8|fp6P|
|master32|8192×32|pipe|host|90/3 90/6|fp6P|
|master32|4096×8|ping|host|90/3 90/6 120/4 120/8|fp6P|
|master32|4096×8|pipe|host|90/3 90/6 120/4 120/8|fp6P|
|master32|4096×32|ping|host|120/4 120/8 180/6|fp8P, mix8P, int8P, progressive|
|master32|4096×32|pipe|host|120/4 120/8 180/6|fp8P, mix8P, int8P, progressive|
|master32|8192×32|ping|host|120/4 120/8|fp8P, mix8P, int8P, progressive|
|master32|8192×32|pipe|host|120/4 120/8 180/6|fp8P, mix8P, int8P, progressive|
|master32|8192×32|pipe|stage0,host|120/4 120/8|fp6P|
|master32|4096×8|ping|host|120/4 120/8 180/6|fp8P, mix8P, int8P, progressive|
|master32|4096×8|pipe|host|120/4 120/8 180/6|fp8P, mix8P, int8P, progressive|
|sr8|8192×32|pipe|stage0|120/4 120/8|fp6P|
|master32|4096×32|ping|stage1,stage2,stage3,host|180/6|fp6P|
|master32|4096×32|pipe|stage0,stage1,host|180/6|fp6P|
|master32|8192×32|ping|stage1,stage2,stage3,host|180/6|fp8P, mix8P, int8P, progressive|
|master32|8192×32|ping|stage0,stage1,stage2,stage3,host|180/6|fp6P|
|master32|8192×32|pipe|stage0,stage1,stage2,stage3,host|180/6|fp6P|
|master32|4096×8|ping|stage1,stage2,stage3,host|180/6|fp6P|
|master32|4096×8|pipe|stage0,stage1,host|180/6|fp6P|
|sr8|4096×32|ping|stage1,stage2,stage3|180/6|fp6P|
|sr8|4096×32|pipe|stage0,stage1|180/6|fp6P|
|sr8|8192×32|ping|stage1,stage2,stage3|180/6|fp8P, mix8P, int8P, progressive|
|sr8|8192×32|ping|stage0,stage1,stage2,stage3|180/6|fp6P|
|sr8|8192×32|pipe|stage0,stage1,stage2,stage3|180/6|fp6P|
|sr8|4096×8|ping|stage1,stage2,stage3|180/6|fp6P|
|sr8|4096×8|pipe|stage0,stage1|180/6|fp6P|

</details>

## Lock history and reproduction

The first plan hash was `8400844442da58890245cc6ef1271131f2772ae93c87181a1006b539f5d5b0cc`, prefix `af27afe219ac220f63cf8057d7f919dfce2e0c482a4e7ce44a45d4c681cd45ba`. Both original lock outputs hashed to `79fe6e50c5e717b21335b2bc5445c636da8eb8a4bda179c3a13a8aae25765682`. The initial MoD identity test during development had already exposed near-zero ranking instability, resolved with the local deadband. Under the first lock, the V16 MoE COMBO probe then failed on equal sibling biases. The run stopped after 88 emitted fits. Treat the V16 split as previously seen. No arm, target, seed, rate or horizon changed. The repair applies the same near-zero ranking convention to cloned expert logits before adding bias. It leaves the softmax logits untouched. The corrected run also rechecks the unguarded probe using the trained weights. All 88 earlier training loss digests, cumulative costs, hits and endpoint scores were reproduced. V32, V24 and Hetero confirmation ran under the corrected lock. The architecture and MoE studies previously used these seed numbers.

The final prefix SHA-256 is `dc6778ffd4be641499f08d7cbea6c473bc6c21e77ac9adc8f5a408802fbdec6e`. It ends just before the newline preceding `# END OF EXPERIMENT`. The sorted compact JSON of the plan, seeds, pilot, sample counts and prefix hash, without a newline or its own digest, hashes to `19c7f9b63409b40c98e7b0f6762c0b95e7d9c13cbac84b894fdd7b5df5f7bfb1`. The executable asserts this value. The full script digest below also covers FD, audits, evidence checks and the hardware calculator after the marker.

CPython 3.10.12, Linux, assertions on. Two fresh processes per mode, eight workers requested, byte comparisons on raw stdout. Both final lock passes completed before confirmation. Final two-pass wall time was 44 min 13.732 s on a CPU shared with parallel work, above the requested 12–25 min. The driver recorded 154 min 34.417 s user CPU and 19.533 s system CPU. These times exclude development and the aborted run. Reproducibility across Python and libm versions is untested. Combined hashes use raw bytes including final newlines, in the order shown, with no filenames or separators. The script and this report are the durable files.

During development, the first peak formula overcounted the largest gathered projection tile and the optimizer subtotal omitted one rate calculation per MoE router. The symbolic checks caught both errors before the original lock. The first semantic FD sequence also gave no useful derivative for one singleton boost. Rotating the witness fillers produced nonflat tests without excluding that coordinate. The accepted sweeps use the same error criterion everywhere.

### Reproduce from the benchmark directory

```bash
set -euo pipefail
S=/tmp/chord_c2
mkdir -p "$S"/{1,2}
for mode in lock pilot certified hetero rig14 fd audit; do
  for pass in 1 2; do
    opts=()
    if [[ "$mode" == rig14 ]]; then opts=(--evidence "$S/$pass"); fi
    python3 -B -Werror train_accel_compute_benchmark.py "$mode" --workers 8 "${opts[@]}" > "$S/$pass/$mode"
    sha256sum "$S/$pass/$mode"
  done
  cmp "$S/1/$mode" "$S/2/$mode"
done
sha256sum train_accel_compute_benchmark.py
cd "$S"
for pass in 1 2; do
  cat "$pass"/{lock,pilot,certified,hetero,fd,audit,rig14} > "$pass/combined"
  sha256sum "$pass/combined"
done
cmp 1/combined 2/combined
```

### Verbatim verification transcript

```text
$ python3 -B -Werror train_accel_compute_benchmark.py lock --workers 8 > /tmp/chord_c2/1/lock
$ sha256sum /tmp/chord_c2/1/lock
1b6a5aedfca7a53f3db4157eb338d66e990ac7de9f3a182be7b75adb8bdaf8d9  /tmp/chord_c2/1/lock
$ python3 -B -Werror train_accel_compute_benchmark.py lock --workers 8 > /tmp/chord_c2/2/lock
$ sha256sum /tmp/chord_c2/2/lock
1b6a5aedfca7a53f3db4157eb338d66e990ac7de9f3a182be7b75adb8bdaf8d9  /tmp/chord_c2/2/lock
$ cmp /tmp/chord_c2/1/lock /tmp/chord_c2/2/lock && echo PASS
PASS
$ python3 -B -Werror train_accel_compute_benchmark.py pilot --workers 8 > /tmp/chord_c2/1/pilot
$ sha256sum /tmp/chord_c2/1/pilot
fd7d1c4f56ea5073d5dc71a4ba3b373f2c937100a43205d29508ffa01e3da3fa  /tmp/chord_c2/1/pilot
$ python3 -B -Werror train_accel_compute_benchmark.py pilot --workers 8 > /tmp/chord_c2/2/pilot
$ sha256sum /tmp/chord_c2/2/pilot
fd7d1c4f56ea5073d5dc71a4ba3b373f2c937100a43205d29508ffa01e3da3fa  /tmp/chord_c2/2/pilot
$ cmp /tmp/chord_c2/1/pilot /tmp/chord_c2/2/pilot && echo PASS
PASS
$ python3 -B -Werror train_accel_compute_benchmark.py certified --workers 8 > /tmp/chord_c2/1/certified
$ sha256sum /tmp/chord_c2/1/certified
f0bdd07639674184daf73177f505a72475b7e647921d3b000ec39effcad573e6  /tmp/chord_c2/1/certified
$ python3 -B -Werror train_accel_compute_benchmark.py certified --workers 8 > /tmp/chord_c2/2/certified
$ sha256sum /tmp/chord_c2/2/certified
f0bdd07639674184daf73177f505a72475b7e647921d3b000ec39effcad573e6  /tmp/chord_c2/2/certified
$ cmp /tmp/chord_c2/1/certified /tmp/chord_c2/2/certified && echo PASS
PASS
$ python3 -B -Werror train_accel_compute_benchmark.py hetero --workers 8 > /tmp/chord_c2/1/hetero
$ sha256sum /tmp/chord_c2/1/hetero
16612bb71024f3dd38d1bd77e081791ab2d856deac29b8c8b14a43c7a83ef72f  /tmp/chord_c2/1/hetero
$ python3 -B -Werror train_accel_compute_benchmark.py hetero --workers 8 > /tmp/chord_c2/2/hetero
$ sha256sum /tmp/chord_c2/2/hetero
16612bb71024f3dd38d1bd77e081791ab2d856deac29b8c8b14a43c7a83ef72f  /tmp/chord_c2/2/hetero
$ cmp /tmp/chord_c2/1/hetero /tmp/chord_c2/2/hetero && echo PASS
PASS
$ python3 -B -Werror train_accel_compute_benchmark.py rig14 --workers 8 --evidence /tmp/chord_c2/1 > /tmp/chord_c2/1/rig14
$ sha256sum /tmp/chord_c2/1/rig14
139459f703f432fef2cb06453da07ee9f2daf3b457aaccafe653e7e001cb1108  /tmp/chord_c2/1/rig14
$ python3 -B -Werror train_accel_compute_benchmark.py rig14 --workers 8 --evidence /tmp/chord_c2/2 > /tmp/chord_c2/2/rig14
$ sha256sum /tmp/chord_c2/2/rig14
139459f703f432fef2cb06453da07ee9f2daf3b457aaccafe653e7e001cb1108  /tmp/chord_c2/2/rig14
$ cmp /tmp/chord_c2/1/rig14 /tmp/chord_c2/2/rig14 && echo PASS
PASS
$ python3 -B -Werror train_accel_compute_benchmark.py fd --workers 8 > /tmp/chord_c2/1/fd
$ sha256sum /tmp/chord_c2/1/fd
008be446d1e7407221c83c255113ba7d1c0b27c10670c40722ce7b2a34a42214  /tmp/chord_c2/1/fd
$ python3 -B -Werror train_accel_compute_benchmark.py fd --workers 8 > /tmp/chord_c2/2/fd
$ sha256sum /tmp/chord_c2/2/fd
008be446d1e7407221c83c255113ba7d1c0b27c10670c40722ce7b2a34a42214  /tmp/chord_c2/2/fd
$ cmp /tmp/chord_c2/1/fd /tmp/chord_c2/2/fd && echo PASS
PASS
$ python3 -B -Werror train_accel_compute_benchmark.py audit --workers 8 > /tmp/chord_c2/1/audit
$ sha256sum /tmp/chord_c2/1/audit
b56c62b547791725392d6d5ebe50696a4795e01cccefb32b7d9d05fcc846cbb4  /tmp/chord_c2/1/audit
$ python3 -B -Werror train_accel_compute_benchmark.py audit --workers 8 > /tmp/chord_c2/2/audit
$ sha256sum /tmp/chord_c2/2/audit
b56c62b547791725392d6d5ebe50696a4795e01cccefb32b7d9d05fcc846cbb4  /tmp/chord_c2/2/audit
$ cmp /tmp/chord_c2/1/audit /tmp/chord_c2/2/audit && echo PASS
PASS
$ sha256sum train_accel_compute_benchmark.py
441b9f24496083b0444fe6609df51dddc124531a55cca79a770717888d0fb3ad  train_accel_compute_benchmark.py
$ cd /tmp/chord_c2
$ cat 1/{lock,pilot,certified,hetero,fd,audit,rig14} > 1/combined
$ sha256sum 1/combined
916cc7bb1bb0e099f115fcaebaa77269a5a32363e3c91d3063eb4971e29cb4db  1/combined
$ cat 2/{lock,pilot,certified,hetero,fd,audit,rig14} > 2/combined
$ sha256sum 2/combined
916cc7bb1bb0e099f115fcaebaa77269a5a32363e3c91d3063eb4971e29cb4db  2/combined
$ cmp 1/combined 2/combined && echo PASS
PASS
```
