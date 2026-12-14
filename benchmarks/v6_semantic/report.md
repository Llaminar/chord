# Track D · Chord v6 Option 2 reality check

**Reject promotion to a dense substitute.** On four held-out seeds v6 copied perfectly on T1 and beat Dense on mean technical-prose cross-entropy (CE). It failed directional retrieval, erasure and the intended two-hop mechanism. No single configuration won across workloads.

* **T3 failed everywhere.** Distant accuracy was 50% for v6, v5, Opt4, LSH and Dense, a gap of **0 percentage points (pp)** to each. All scored zero on both directions together. Near accuracy also tied at 50%. On development seeds v6 trailed Dense near by 1.5625 pp.
* **Real-prose losses and exceptions.** V6 minus Dense was −0.00902 nats/byte at 128 and −0.09591 at 512. At 128 it lost on confirmation seed 10007 by 0.025315 and on the development mean by 0.00837. The short-context paired upper limit exceeds the +0.02 gate. At 512 it trailed v5 by 0.00020. Removing the pointer won CE at both lengths but lost most copy capability.
* **Fact edits barely registered.** V6 got 1/48 pairs right, Dense 0/48. V6 trailed Dense on individual answers (48.96% vs 50%) and mean signed log-odds shift (−0.06224 vs +0.00839). Both got 0/24 long pairs right. This cannot resolve a −3 pp noninferiority margin.
* **T2 accuracy hid a shortcut.** V6 got 100% even after cutting the first query transfer. Swapping the first B answer flipped 0/128 predictions. Swapping earlier reads at the B positions flipped 128/128.
* **T4 failed reliable counting.** Only 10.42% of duplicate pairs had both counts right. On preserving both zero means v6 lost to Dense on seeds 6007 and 10007 and on the development mean. **T5 failed erasure.** Old payloads changed reset logits more than in Dense (3.473 vs 0.651).
* **Floating inversion failed bitwise.** All 36 v6 basis certificates missed δ < 1/8. Actual relative basis error reached 0.1441. The lattice recovered all 1,051,392 tested rail words across v6 and LSH. The trained LSH branch missed the 95% oldest-source gate by a wide margin.
* **T0 and T7 expose operator gaps.** Omitting a remote key removes its direct softmax credit. Monarch missed an identity slice by 1 versus 0 for a dense map. Dense Q/K also beat Monarch v6 on prose at both lengths.

## Frozen comparison

One fresh fit per arm, task and seed. Seed 303 compared Adam rates 0.004 and 0.014 using 16 synthetic steps or 40 language-model steps, then 12 validation examples per candidate. All 66 choices favored 0.014. The C++ source and pilot transcript were hashed before confirmation. Development seeds were 1001 and 2027. Confirmation seeds were 4099, 6007, 10007 and 12289. Evaluation prompts were fixed across seeds and arms. Only the pilot chose rates. Final steps alone were scored.

All primary arms use width 32, four layers, 6,466 parameters for synthetic tasks and 19,778 for bytes. Adam uses (0.9, 0.999), ε = 1e−8, no decay and half rate for the last quarter. Synthetic fits use 128 updates of four resampled episodes, full 48-way final-token CE. The byte LM uses 256 updates of one 128-byte block. This is a small optimization budget. Dense is a matched reversible causal Transformer with a single 16-wide attention head on the intact half, dense Q/K, RMS-normalized values, Monarch output and tanh FFN. Conclusions apply to this baseline.

* Each shear adds ¼ of F(v), then ¼ of G(updated u). F applies two shuffled 4×4 block legs to summed reads. G adds a budget-matched pointwise map to another pair of legs before tanh. Surplus weights address cyclic input/output pairs over u, then squared u, then tanh(u). Equalizing parameter counts therefore changes FFN capacity. All arms share the full embedding/head design and final RMS normalization.
* **v6** (the MonarchQK arm) uses Monarch Q/K at all depths. Exact W = 16 includes self, rotary scores and a learned null key with zero value. The parallel 8×16 delta reads the previous state with unit Q. Unit K, tanh values and separate sigmoid gates implement `S ← aS + β(value − aSK)Kᵀ` with a ≤ .995. The squared Frobenius bound is 8/(1−.995²) from zero. Replay rebuilds each 16-token chunk from its boundary. No inversion of a forget gate is required.
* One exact ID cell holds up to two strictly past successors. Each depth mixes them using four predecessor features and a two-way softmax. The first read also supplies learned occupancy-specific logit boosts at scale 4. `noBoost` retrains with only the internal route. `noPtr` removes both routes. `noWin` and `noDelta` remove the named branch. `DenseQK` changes projections and rebalances G. `MonoRaw` uses the same G size as DenseQK, with 1,024 fewer coefficients overall.
* **v5** is the requested layer-zero fixed-reader variant. It uses the reference static L1-BIBO timescales, signed gain, rotating training shifts 0, +.4, −.4, no pre-normalization, a gated latest successor and scale-6 learned boost. Eight scan lanes are reused across both halves of the mixer after layer zero. The common head, scalar gates, FFN budget and Adam differ from the historical v5 bank and optimizer. No alias auxiliary is used.
* **Opt4** replaces delta with four soft prototypes. Only expired items enter positive weighted sums. Log mass plus rotated centroid score joins the local/null partition. **LSH** instead takes a three-sign hash of unrotated contextual Q/K, radius-one probes and 16 FIFO slots per bucket. The union excludes local duplicates. No gold admission or teacher is used.

## Learning results

Entries are development / confirmation percentages. Each seed sees the same evaluation set. Distances on remote probes exceed the 60-position span of four local layers. Other branches may bypass that limit.

| Arm | T1 16 | 24 | 32 | 512 tokens | T2 | T3 near | far | far pair |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| Dense | 48.4 / 57.0 | 43.8 / 53.9 | 40.6 / 53.1 | 62.5 / 46.9 | 50.0 / 50.0 | 51.6 / 50.0 | 50.0 / 50.0 | 12.5 / 0.0 |
| v5 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 50.0 / 50.0 | 50.0 / 50.0 | 50.0 / 50.0 | 12.5 / 0.0 |
| v6 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 50.0 / 50.0 | 51.6 / 50.0 | 34.4 / 0.0 |
| noWin | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 50.0 / 50.0 | 48.4 / 50.0 | 18.8 / 0.0 |
| noDelta | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 50.0 / 50.0 | 53.1 / 50.0 | 31.2 / 0.0 |
| noPtr | 45.3 / 53.1 | 46.9 / 54.7 | 40.6 / 48.4 | 62.5 / 46.9 | 50.0 / 50.0 | 48.4 / 50.0 | 53.1 / 50.0 | 12.5 / 0.0 |
| DenseQK | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 50.0 / 50.0 | 43.8 / 50.0 | 9.4 / 0.0 |
| Opt4 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 50.0 / 50.0 | 45.3 / 50.0 | 15.6 / 0.0 |
| LSH | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 50.0 / 50.0 | 45.3 / 50.0 | 15.6 / 0.0 |
| noBoost | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 50.0 / 50.0 | 51.6 / 50.0 | 3.1 / 0.0 |
| MonoRaw | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 48.4 / 50.0 | 50.0 / 50.0 | 3.1 / 0.0 |

**T1.** Independent bits, distinct shuffled keys, 64 intervening filler tokens after the table. Each load has 16 oldest and 16 random queries. Training uses 16 or 24 keys. The 512-token column adds eight oldest queries at load 24. V5 already saturated this test. With 16, 24 and 32 keys, LSH hash inclusion before eviction was 44.92%, 40.23% and 50.78%. Survival alone was 35.55%, 34.38% and 19.53%. Joint admission was **18.36%, 16.02%, 11.33%** per depth. Perfect hybrid copy masks a poor standalone index.

**T2.** B[i] → C[i ⊕ r] precedes (context[j], A) → B[j ⊕ p]. All eight bit triples and four row orders are tested. Both p forks were correct in every case for v6 and in zero cases for Dense or v5. Reordering the tables reduced v6 to 50%. B tokens in the later table can already read earlier C successors before A retrieves those contextualized tokens.

At the final query, replacing layer 1’s G(u′) with G(u) removed a mean 0.28846 L2 contribution to v. Independently, swapping its two B payloads at fixed gates moved the second unrotated Q by 0.64557 and the signed margin between the two C write coefficients by 0.000759 on average. Coefficients propagate the second query backwards through subsequent delta transitions at fixed keys and gates, indexed by B row. The ordering flipped on 4.69% of patches. The higher coefficient picked the correct B row 50.78% of the time. It switched on 7.81% of p flips and stayed fixed on 14.06% of r flips (ties fail). The transfer is active. Neither intervention establishes that the final prediction needs this hop.

An exploratory intervention at the two earlier B positions swapped only their first pointer reads of C. V6 then gave the opposite answer on 100.00% of trials. Cutting that first transfer at those positions gave 100.00% accuracy. The model is sensitive to contradictory earlier reads, and later layers can still recover when the first transfer is absent.

**T3.** The two records “physician telephoned mariner · F7” and “mariner telephoned physician · J2” answer “sailor received call from doctor” with F7. Atomic word IDs have zero record/query overlap. Four role pairs use physician/doctor, mariner/sailor, attorney/lawyer and chef/cook. Train on adjacent unordered pairs around that cycle, test only {0,2} and {1,3}. Exhaust both relations (call and gratitude), code assignments, directions and record orders, 32 queries at each length 15 and 80. A pair requires both role directions correct with the same records. All held-out near pair rates were also zero. LSH admitted the far code at 16.41% of depths, 45.31% of queries at any depth. Mean per-seed accuracy given any hit was 56.67%. Neither dense access nor centroids solved the reversal.

| Arm | T4 count | mean | empty FP ↓ | 2 & 4 | both zero | T5 inner | resume | reset | commit |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| Dense | 28.6 / 29.5 | 41.7 / 37.2 | 100.0 / 93.8 | 0.0 / 0.0 | 100.0 / 75.0 | 40.6 / 29.7 | 51.6 / 27.3 | 100.0 / 91.4 | 54.7 / 29.7 |
| v5 | 29.8 / 28.6 | 38.9 / 38.9 | 100.0 / 100.0 | 0.0 / 0.0 | 66.7 / 85.4 | 100.0 / 100.0 | 50.0 / 50.0 | 100.0 / 100.0 | 100.0 / 100.0 |
| v6 | 42.9 / 48.8 | 48.6 / 48.6 | 0.0 / 0.0 | 0.0 / 10.4 | 91.7 / 87.5 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 |
| noWin | 42.9 / 47.9 | 43.8 / 47.6 | 0.0 / 0.0 | 0.0 / 4.2 | 58.3 / 77.1 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 |
| noDelta | 42.9 / 48.2 | 44.4 / 47.9 | 0.0 / 0.0 | 0.0 / 2.1 | 58.3 / 68.8 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 |
| noPtr | 28.6 / 28.6 | 41.0 / 40.3 | 100.0 / 100.0 | 0.0 / 0.0 | 100.0 / 93.8 | 25.0 / 25.0 | 21.9 / 25.8 | 100.0 / 100.0 | 23.4 / 24.2 |
| DenseQK | 43.5 / 46.4 | 44.4 / 46.9 | 0.0 / 0.0 | 0.0 / 0.0 | 54.2 / 85.4 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 |
| Opt4 | 42.9 / 47.6 | 43.8 / 50.0 | 0.0 / 0.0 | 0.0 / 2.1 | 50.0 / 77.1 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 99.2 |
| LSH | 42.9 / 49.7 | 45.1 / 48.3 | 0.0 / 0.0 | 0.0 / 2.1 | 50.0 / 64.6 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 |
| noBoost | 42.9 / 46.7 | 43.8 / 47.2 | 0.0 / 0.0 | 0.0 / 2.1 | 50.0 / 70.8 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 |
| MonoRaw | 42.9 / 47.6 | 41.7 / 43.8 | 0.0 / 0.0 | 0.0 / 4.2 | 66.7 / 77.1 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 |

**T4.** Six shuffled color/sign records, separate count and mean questions sharing the output bank. Each seed has 84 count, 72 nonempty mean and 12 empty mean queries. Empty FP is the fraction missing the empty symbol. “2 & 4” and “both zero” require success before and after duplicating a balanced red or blue subset. The mean grid also includes ±⅓. Conditional mean MAE after renormalizing over numeric answers was 0.352 Dense, 0.346 v5, 0.259 v6, 0.264 DenseQK, 0.257 Opt4 and 0.251 LSH. Opt4 gained 1.39 pp over v6 in exact mean, losing 1.19 pp in count. Pointerless v6 failed every empty query despite the null slot.

**T5.** Sixteen matched histories write A=x, B=y and nested A=z≠x with an unrelated write. Query nested A or fork on RESUME (x,y), RESET (empty,empty), COMMIT (z,y). Fork columns average separate A/B queries. V5 missed every resumed A and kept every B. V6 answered all forks correctly. Varying all three payloads with identical suffixes left a changed latest successor reachable on 100% of reset probes in both models. Mean maximum absolute logit changes were 2.909 v5, 3.473 v6, 0.651 Dense and 0.027 noPtr. Predicting empty only shows suppression.

## Real prose and directional edits

The `corpus` command lists an explicit 8/2/6 document manifest from `/home/dbsanfte/ml-research/docs/` and fingerprints every cleaned file. The byte tokenizer is fixed. Filters exclude fences, tables, links, formulae, hash-like runs and short or symbol-heavy lines, and normalize to ASCII. Eleven test paragraphs were removed. All document names are unique and **no exact 64-byte substring crosses splits**, including paragraph joins. Clean totals are 100,044 / 10,029 / 58,955 bytes. Same-topic writing and shorter shared phrases remain. Authors were not independently separated.

Every fit draws the same 32,768 training targets as other arms on its seed, sampling documents uniformly with replacement. Score the first 1,024 next bytes of each test document twice, resetting every 128 or 512 tokens. This gives 6,144 identical targets at each length. The dev and test columns refer to seed groups on those same test documents. Validation documents were used only for the pilot. CE is nats/byte, ± is sample SD across confirmation seeds and bpb divides CE by ln 2.

| Arm | Dev 128 | Test 128 | bpb | Dev 512 | Test 512 | bpb | Both 96 / 256 | ΔD |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| Dense | 2.43738 | 2.46253 ± 0.02683 | 3.55267 | 2.58429 | 2.54946 ± 0.04923 | 3.67809 | 0.0 / 0.0 | +0.00839 |
| v5 | 2.46759 | 2.45454 ± 0.01154 | 3.54115 | 2.46680 | 2.45335 ± 0.01198 | 3.53944 | 0.0 / 0.0 | -2.79e-06 |
| v6 | 2.44575 | 2.45350 ± 0.00747 | 3.53966 | 2.44650 | 2.45355 ± 0.00494 | 3.53973 | 4.2 / 0.0 | -0.0622 |
| noWin | 2.45788 | 2.45975 ± 0.01295 | 3.54867 | 2.45986 | 2.46203 ± 0.01262 | 3.55196 | 0.0 / 0.0 | -0.0642 |
| noDelta | 2.47246 | 2.47176 ± 0.01937 | 3.56600 | 2.47184 | 2.47153 ± 0.02054 | 3.56567 | 0.0 / 0.0 | -0.111 |
| noPtr | 2.40025 | 2.41361 ± 0.02279 | 3.48210 | 2.39836 | 2.41125 ± 0.02353 | 3.47869 | 0.0 / 0.0 | +8.32e-07 |
| DenseQK | 2.44301 | 2.43202 ± 0.02876 | 3.50866 | 2.44450 | 2.43149 ± 0.02962 | 3.50790 | 0.0 / 0.0 | -0.0677 |
| Opt4 | 2.50462 | 2.48952 ± 0.01324 | 3.59162 | 2.50455 | 2.48915 ± 0.01450 | 3.59109 | 0.0 / 0.0 | -0.0663 |
| LSH | 2.50826 | 2.50038 ± 0.01646 | 3.60728 | 2.50840 | 2.50659 ± 0.02096 | 3.61625 | 0.0 / 0.0 | -0.109 |
| noBoost | 2.46195 | 2.47061 ± 0.01580 | 3.56433 | 2.46228 | 2.47192 ± 0.01539 | 3.56623 | 0.0 / 0.0 | -0.157 |
| MonoRaw | 2.43158 | 2.44834 ± 0.00770 | 3.53221 | 2.42981 | 2.44688 ± 0.00899 | 3.53010 | 4.2 / 0.0 | -0.0252 |

**Uncertainty.** Paired v6 excess CE, two-sided 95% Student intervals over four seeds, was −0.00902 [−0.04692, +0.02888] at 128 and −0.09591 [−0.16884, −0.02298] at 512. Averaging over seeds first and pairing the six documents gives upper endpoints −0.00215 and −0.08723. These small-sample checks condition on different sources of variability. Dense degraded by 0.08693 with length. This helps explain the long comparison.

**Projection trade-off.** DenseQK lowered CE against parameter-matched Monarch v6 by 0.02149 and 0.02206, and against the smaller same-G MonoRaw by 0.01633 and 0.01539. Its count and mean accuracies trailed v6 by 2.38 and 1.74 pp. No routing advantage appeared on T3. Dropping the boost increased short CE by 0.01710. Dropping the entire pointer reduced it by 0.03990. These retrained ablations change the allocation of pointwise capacity.

**Counterfactual.** Each test document supplies two new intervening spans of 96 and 256 bytes. Swap the two five-byte names in “Alice sent a letter to David.” or a matched name variant. Hold the entire remaining prompt fixed through “Who sent the letter? The sender was ”. D sums six next-byte log probabilities for the first name with its period and subtracts the second continuation's sum. “Both” is the percentage with D(original) > 0 and D(edit) < 0. ΔD averages their difference. No fine-tuning, forced answers or overlap credit. All dev seeds scored zero both-correct at both gaps. The lone v6 confirmation success occurred at 96 bytes on seed 4099. All facts use the same grammatical template. Twelve templated pairs repeated across seeds cannot stand in for 200 independently reviewed passages, mixed genres or authentic corrections. These results give no evidence of robust directional understanding.

## Operator and numerical audits

* **T0.** Four orthogonal keys with zero scores and a single unit payload gave score gradients (−3,1,1,1)/16 and payload gradients −¼ for loss −y. A zero query killed key gradients. A unit orthogonal query exposed the score coefficients on its axis. Omitting the source zeroed its gradients and the retained negative score signal. With a zero-value null, adding a genuine equal-score zero changed ½ to ⅓. Duplicate references share one slot in the union.
* **T1.** A hot FIFO kept its oldest item after 15 newer writes and lost it at 16 and 17. The isolated exact selector hit every tested address for loads 2 (all four bit tables), 16, 17, 128 and 1,024 at gaps 0, 512, 8,192 and 131,072. Only the selector was tested at those extreme lengths.
* **T4 and Opt4.** Reference mass 1/(m+1) recovered m = 0, 2, 3, 4, 15, 16, 17 and 64. At 64, FIFO-16 omits 48/65 with a null. Four centroids reproduced a 1/18 exception with identical keys. Increasing the exception score by 3 gave 0.058475 versus exact 0.541600.
* **T7.** An isolated rotary pair tuned to lag 1 or 3 gave target mass 0.999653 with a null and zero measured shift drift through offset 512. Position-free scores tied. In a fixed i,k slice the shuffled product is an outer product. The attained optimal identity-slice Frobenius residuals were 1 for Monarch and 0 for dense. This constraint applies to one projection.

**T6.** Normalized squared error Σ‖ŷ−Aq‖² / Σ‖Aq‖² on 4,096 fresh uniform 2×2 matrices per condition. Each had a signed difference query and a random unit query. Reversing the writes leaves the query distribution fixed. The two raw scan baselines use payload lanes without a learned decoder. V5 uses timescales 1.25 and 20. Fix A replaces carry with σ(2kⱼ). Both use gain 2 tanh(1). Dense uses scaled raw keys and a null. Delta uses unit writes at the stated cap. Revisit tests the first key after the second write.

| Angle and order | v5 | Fix A | Delta .995 | Delta 1 | Dense | Revisit .995 |
|:--|--:|--:|--:|--:|--:|--:|
| 90° forward | 1.59452 | 1.61109 | .00001234 | 0 | .90503 | .000025 |
| 90° reverse | 1.26180 | 1.47972 | .00001259 | 0 | .90503 | .000025 |
| 45° forward | 1.49209 | 1.18909 | .377787 | .377767 | 1.00884 | .25413 |
| 45° reverse | 1.32831 | 1.13989 | .249970 | .249944 | 1.00884 | .25076 |
| 10° forward | 1.31950 | 1.19398 | .572066 | .572064 | .94375 | .02973 |
| 10° reverse | 1.28905 | 1.17043 | .488145 | .488143 | .94375 | .02973 |

The exact orthogonal revisit penalty is (1−.995)². At 10° the second example nearly repeats the first. Small revisit error coexists with a poor estimate in the missing direction.

## Gradients, reversible rails and cost

Five-point CE derivatives use [8(f₊ₕ−f₋ₕ)−(f₊₂ₕ−f₋₂ₕ)]/(12h). The 25-token witnesses rotate six IDs through **both full vocabulary banks**, retaining the entire softmax, all depths, nonzero boosts and expired items. Each coordinate needs a nonzero analytic witness (|g| ≥ 4×10⁻⁶). The relative denominator is max(|g|, |FD|) with no floor. All four perturbed forwards must match ordered pointer slots, bucket codes and support lists. Initial h is .001 or .00025, reduced fourfold on a retry. No derivative through a switch or a lattice rounding step is claimed.

**286,636 coordinates, zero skips.** Worst relative error 7.32384e-07. LSH required 314 boundary retries (60 / 254 respectively). No smooth retry. Each row covers 6,466 / 19,778 coordinates except MonoRaw with 5,442 / 18,754.

| Arm | Max relative, V=48 | Max relative, V=256 |
|:--|--:|--:|
| Dense | 1.3189e-07 | 1.44e-07 |
| v5 | 1.6254e-07 | 1.5528e-07 |
| v6 | 1.6272e-07 | 1.3519e-07 |
| noWin | 8.0817e-08 | 2.5368e-07 |
| noDelta | 7.3238e-07 | 1.6344e-07 |
| noPtr | 1.3771e-07 | 4.0525e-07 |
| DenseQK | 2.831e-07 | 1.7085e-07 |
| Opt4 | 2.106e-07 | 3.8462e-07 |
| LSH | 8.1272e-08 | 1.9821e-07 |
| noBoost | 1.3451e-07 | 1.989e-07 |
| MonoRaw | 1.101e-07 | 3.0343e-07 |

**T8.** Changing all inputs after the 64-token prefix and changing targets left prefix logits bit-identical in all arms. For x one ULP above 1, (x+1)−1 rounds to 1. Re-evaluating a strict threshold shifted the other rail by 2. The unsigned test recovered both sides and the tie, including modular wrap. At trained endpoints, use a 2⁻⁴⁰ lattice with range checks and unsigned modular addition/subtraction. Each recovered word and increment is checked against its stored counterpart. Replay VJPs use a fixed nonzero body cotangent and straight-through rounding on the lattice.

| Arm and inputs | Rail | Words | Different words | Flipped bits | Increment mismatches | Max VJP relative error |
|:--|:--|--:|--:|--:|--:|--:|
| v6 prompt | float | 363,264 | 228,425 | 559,822 | 207,354 | 8.33e-16 |
| v6 prompt | lattice | 363,264 | 0 | 0 | 0 | 0 |
| v6 basis | float | 589,824 | 320,592 | 2,841,722 | 274,461 | — |
| v6 basis | lattice | 589,824 | 0 | 0 | 0 | 0 |
| LSH prompt | float | 98,304 | 59,914 | 142,803 | 54,766 | 1.14e-15 |
| LSH prompt | lattice | 98,304 | 0 | 0 | 0 | 0 |

For floating rails the code sums |forward increment − replay increment| plus the forward and inverse write ULPs as integers in 2⁻¹⁰⁷⁴ units. It compares accumulated squared errors at all recovered layers to the exact B_T². The 36 trained v6 prompt checks had worst B_T = `0xc7643870000p-82` (2.834×10⁻¹²) and zero route changes. The largest actual prompt input Frobenius error was 1.0030×10⁻¹⁴. The 64×64 identity tests use two tokens at width 32. Upward B_T/8 gives δ from 0.69966 to 2.18350, with 25/36 above 1. Actual relative input Frobenius errors ranged from 0.0437925 to 0.144102 (4/36 at least ⅛). Zero or near-zero Q/K norms make unit normalization particularly fragile there. Exact integers for each endpoint are emitted by `confirm`.

Floating training reverses depth, keeping extra original v rails for hard LSH supports. The main v6 loop uses two width-16 activation rails and two matching adjoint rails (2t doubles for t = 32N) plus attention, projection, chunk, router and audit workspaces. A literal total 2t memory limit and a GPU replay guarantee remain unverified.

**Prose FLOPs and seconds.** Counts sum all six seeds, including development, for one pass. Evaluation F covers 36,864 targets per length. Training F and B cover 196,608 targets. B includes recomputation, inverse shears and chunk replay. Each multiply and add costs one (two per MAC), as do division, square root, exp, log and tanh. Scalar counts follow the source expressions, including dynamic edge counts, before compiler optimization. Comparisons, sign changes, indexing, data movement, precomputed rotary tables, diagnostics, edits and Adam are excluded. Seconds are mean elapsed training time per fit over both passes, including Adam and batch generation on a shared Ryzen 7 4700U. Timing is noisy and is written only to stderr.

| Arm | Params | Eval 128 F | Eval 512 F | 6 fits F | 6 fits B | s / fit |
|:--|--:|--:|--:|--:|--:|--:|
| Dense | 19778 | 1,586,331,936 | 3,539,828,808 | 8,460,436,992 | 21,407,465,472 | 1.49 |
| v5 | 19778 | 958,552,398 | 958,524,858 | 5,112,305,586 | 12,184,906,926 | 1.39 |
| v6 | 19778 | 1,249,841,670 | 1,259,634,594 | 6,666,453,738 | 17,502,062,182 | 1.26 |
| noWin | 19778 | 1,084,055,046 | 1,086,694,050 | 5,782,258,410 | 14,950,483,558 | 1.10 |
| noDelta | 19778 | 1,101,353,478 | 1,111,146,402 | 5,874,516,714 | 14,315,439,718 | 1.07 |
| noPtr | 19778 | 1,241,330,976 | 1,248,484,680 | 6,620,431,872 | 17,373,069,312 | 1.26 |
| DenseQK | 19778 | 1,245,417,990 | 1,255,210,914 | 6,642,860,778 | 17,028,630,118 | 1.22 |
| Opt4 | 19778 | 1,179,873,798 | 1,201,112,994 | 6,293,291,754 | 15,400,322,662 | 1.16 |
| LSH | 19778 | 1,249,791,867 | 1,406,930,496 | 6,652,574,031 | 16,570,678,318 | 1.23 |
| noBoost | 19778 | 1,249,888,200 | 1,259,630,496 | 6,666,689,316 | 17,504,627,656 | 1.27 |
| MonoRaw | 18754 | 1,169,920,518 | 1,179,713,442 | 6,240,207,594 | 16,021,997,158 | 1.14 |

V6 used 64.4% fewer counted forward operations than Dense at 512. The CPU comparison is equal-token. No equal-wall-time quality result or device speedup has been established.

## Reproduction and SHA-256

From this directory, with the source documents at the paths in `corpus`, use GCC 11.4.0 and a private disposable working directory under `/tmp/chord_v6`. The commands below assume a fresh directory. The engine uses at most four workers and prints fits in job order. The FD command can also be split by arm numbers 0 through 10 with at most four concurrent processes and concatenated in numeric order.

```bash
set -eu
export TMPDIR=/tmp/chord_v6
mkdir -p "$TMPDIR"
export PYTHONPYCACHEPREFIX="$TMPDIR/cache"
python3 -B -Werror -m py_compile chord_v6_gpu_pilot.py
bin="$TMPDIR/chord_v6_semantic"
g++ -O3 -std=c++17 -fno-fast-math -Wall -Wextra -Werror chord_v6_semantic.cpp -o "$bin"
for pass in one two
do
    dir="$TMPDIR/$pass"
    mkdir "$dir"
    "$bin" corpus >"$dir/corpus"
    "$bin" audit >"$dir/audit"
    "$bin" pilot >"$dir/pilot"
    sha256sum chord_v6_semantic.cpp "$dir/pilot"
    "$bin" confirm "$dir/pilot" >"$dir/confirm" 2>"$dir/times"
    "$bin" fd >"$dir/fd"
    (cd "$dir" && cat corpus audit pilot confirm fd | sha256sum)
done
for f in corpus audit pilot confirm fd
do
    cmp "$TMPDIR/one/$f" "$TMPDIR/two/$f"
done
```

**Both final passes matched byte for byte** on all five stdout files, including 396 fits per pass. Measured workload was about 214 and 191 seconds on four workers. The first includes its 107.7-second FD sweep, which ran before the other commands. A comment-only edit between that sweep and the final lock produced a byte-identical executable, checked with `cmp`.

An earlier pair of runs used a six-ID derivative witness. After seeing the scores I extended FD to both deployed vocabularies, added exploratory T2 source interventions and lattice basis tests, recorded actual reconstruction error and corrected the boost VJP count from 11 to 9 operations per occupied position. The frozen rates, prompts, training and model computations were unchanged. Every original learning metric matched across all 396 fits. The final hashes below include the expanded audits. The pilot stdout is the frozen rate plan.

```text
54990e3209bc762f4900642d96a0c7a9cd1473dce65dbaf2fc20c3cf40f762f9  chord_v6_semantic.cpp
a6084a5d5be5e7f1e044e6f89ea8b7959ef35a40488e32f8d60885a1559ebabc  chord_v6_gpu_pilot.py
0add612b92b16849e75c9a64a2a56321be53fbc46c71d2e5c1e182d630baa409  corpus
31a657db46e783add49e1237435b62fe3b68f6f7924c02607c5e07341ae10f71  audit
731541189e224e918f9236eb2288e7d8c63f98111b75ea7376cb4f2a151482bd  pilot
b3d159a4a00bd6788ba2acb0095631ee74d439d971bea10ebd7c7d682f03b771  confirm
5fa1297104dd2c2608133a5c020837ad760572da1231ffa0061a7d6f2323f0d0  fd
184e724dfbf02a865f7a310b197ebd81ca5ceef54d0de61f5eedaf39ef6ada4b  stdout concatenated in the order above
5fd2d98f38c5a912193825028e78b1de551fb651f5c39b1e78c055ec5076731d  both sources followed by combined stdout
e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855  clean compile / py_compile / cmp stdout (empty)
a3aa5d58be1b9f87e7e7b024fa109d48592cffea07f61d68671180c4b8bcfa0c  fd 0 (Dense)
a49b47e66eb3dc91e362f2b652f3753a10ea9b2eeafb06c5ce27a6d78af9910c  fd 1 (v5)
84e0f8e48ab45f35b9c332a2576170bdbf9f048bae03f6b87df91aa9037bb230  fd 2 (v6)
7d5da45cedb1b171a29e2f31f5338fd6476c3ad28c7169d8d0112320b29b8caf  fd 3 (noWin)
fd151dc614895770aae7ab05f411cbfc52c70617d60892a9e7e25e650f133aa3  fd 4 (noDelta)
20abcec1826dfc01922de3f9df6da8a9dfea7931d082f6fda6ca8522d8a9a291  fd 5 (noPtr)
80c60b4561eaae72b3a64dd9543bd3d599161b2632e492de49007a0e4e807382  fd 6 (DenseQK)
19557352450bad4f96726c219413aaf3373551a7bd362d94bde91b01b3d299fa  fd 7 (Opt4)
0b8cdb52fffa97006415aedd0c2a40d537b12a0f6f7926bc967f2032b1193232  fd 8 (LSH)
9e3fc0cfb951f22b7fc93a742497b8eafde517d1bc481b48513f86bb1db2427a  fd 9 (noBoost)
55310aa9d9686f152f5f51d09c2b6ffbd8d03c68b5f16292179a5f90f0621e78  fd 10 (MonoRaw)
```

The PyTorch pilot implements the same forward architecture and matched Dense control. Defaults include v6, DenseQK and the best CE ablation noPtr. It runs one paired seed per device with standard autograd, optional delta chunk checkpointing and FP32 by default (`--fp64` available). GPU arithmetic, RNG and reduction order may differ. It reads disjoint byte files and checks for shared 64-byte passages. Use precleaned inputs for comparable data. Example launches for separate compatible CUDA and ROCm environments follow. The pilot passed syntax compilation only. PyTorch was never run locally. The GPU LSH diagnostic materializes a quadratic mask.

```bash
torchrun --standalone --nproc-per-node=2 chord_v6_gpu_pilot.py --train train/*.txt --test test/*.txt --seed 4099
torchrun --standalone --nproc-per-node=12 chord_v6_gpu_pilot.py --train train/*.txt --test test/*.txt --seed 6007
```
