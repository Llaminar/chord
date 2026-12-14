# Track C1 · Training acceleration on Chord v5-Arch v3

## Executive verdict

**Keep v5-Opt (O) as the default. No accelerator passed the dev rule. COMBO is O.** On confirmation, O beat each accelerator in at least 210 of 240 comparisons across seeds, schedules and targets. All dev and confirmation endpoints had 100% recall at both lengths. Every accelerator worsened mean Hard-V64 transfer CE.

* **BKFAC and BSHAMP** cut Hard steps to CE 2.55 from 448 to 416 summed over six runs, but increased cost from 488,297,464 to 535,392,864 and 691,409,504 FLOPs. Middle J coverage fell from 5/6 to 3/6 and 4/6. BKFAC did save work on V32 tight targets. On MoE it added 14.27% for middle J at unchanged coverage and summed steps, with one extra tight-J hit.
* **BPOLAR** won Hard middle CE by 5.55% (400 steps, 461,210,712 FLOPs), lost 3.14% on middle J and missed one more tight-CE seed. **MTP** increased Hard middle CE work to 559,983,568 FLOPs and hurt N128 CE on five of six schedules. **AdamW** had the best Hard endpoints, 2.30362 / 2.64861 versus O's 2.35058 / 2.67933. It reached tight J on 3/6 versus 1/6.
* **ALS** saved 0.50% across the 230 targets both it and O hit, but lost 220 individual comparisons. V24 middle J dropped from 368 steps and 149,294,917 FLOPs to 320 and 131,946,944, while N128 CE rose from 1.03155 to 1.03823. Charging the ten misses their full budgets erases the pooled saving. Adding ALS to Shampoo did not rescue it.
* **Production overhead can exceed 2%.** At d=8192 and N=4096, T=4 adds 5.39% for BKFAC and 13.33% for BSHAMP. Even T=16 costs 3.78% for BSHAMP. Per-step FLOPs cannot establish hardware speedups.

As a sensitivity check, the table charges each miss the full training horizon. It sums independent stopping budgets across targets. Several targets reuse the same training trace, so adding them counts some updates multiple times. Dev selection used the separate rule below. Coverage and paired outcomes exclude the separate MoE transfer. With six seeds per schedule and 16-step resolution, small differences are weak evidence.

| Arm | Hits / 240 | FLOP wins / ties / losses | Budgeted steps | Budgeted FLOPs | vs O |
|---|---:|---:|---:|---:|---:|
| O and COMBO | 230 | 0 / 240 / 0 | 11,904 | 8,150,038,163 | — |
| AdamW | 234 | 16 / 4 / 220 | 12,912 | 8,352,370,186 | +2.48% |
| BKFAC | 229 | 21 / 9 / 210 | 11,504 | 9,248,820,990 | +13.48% |
| BSHAMP | 228 | 7 / 9 / 224 | 11,856 | 11,871,527,004 | +45.66% |
| BPOLAR | 226 | 12 / 9 / 219 | 11,856 | 8,502,745,151 | +4.33% |
| ALS | 230 | 10 / 10 / 220 | 11,696 | 8,183,980,382 | +0.42% |
| MTP | 227 | 20 / 9 / 211 | 12,016 | 9,225,957,212 | +13.20% |
| BSHAMP + ALS | 228 | 7 / 9 / 224 | 11,872 | 11,881,495,660 | +45.79% |

The six schedules without MoE give 36 paired runs per method. Each J or CE cell below gives **hits, wins / ties / losses against O, and paired FLOP ratio** (candidate divided by O). The middle target uses J2 and the central CE-only threshold, including CE3 for V32. A hit beats a miss. Ties include double misses. The ratios use sums over pairs where both hit, so a ratio below one with lower coverage is inconclusive. The last two columns count individual CE / recall / context / theme regressions against O, with no tolerance.

| Method | Middle J | Middle CE | Worse N64 | Worse N128 |
|---|---|---|---|---|
| O | 35, 0/36/0, 1.0000× | 36, 0/36/0, 1.0000× | 0/0/0/0 | 0/0/0/0 |
| A | 36, 4/0/32, 1.1647× | 36, 1/0/35, 1.1228× | 20/0/21/8 | 29/0/21/15 |
| BKFAC | 33, 2/1/33, 1.0557× | 36, 3/0/33, 1.1104× | 14/0/11/7 | 22/0/11/7 |
| BSHAMP | 34, 1/1/34, 1.6185× | 36, 1/0/35, 1.4024× | 14/0/11/8 | 20/0/14/5 |
| BPOLAR | 35, 3/1/32, 1.0578× | 36, 4/0/32, 1.0014× | 16/0/10/5 | 19/0/10/6 |
| ALS | 35, 2/1/33, 0.9990× | 36, 2/0/34, 0.9925× | 8/0/6/1 | 21/0/6/3 |
| MTP | 34, 2/1/33, 1.2463× | 36, 3/0/33, 1.1206× | 17/0/11/8 | 26/0/17/10 |
| SH+ALS | 34, 1/1/34, 1.6208× | 36, 1/0/35, 1.4044× | 14/0/9/6 | 20/0/12/5 |

## What was measured

Each fit uses one fresh sequence of 64 next-token predictions per update, four reversible F/G pairs, zero lag, the L1-bounded dyadic scan, training shifts cycling through 0, +0.4, −0.4, and the tied rank-two hybrid vocabulary. A is AdamW. O is the certified per-path optimizer with progressive damping. Dense means the separate Transformer accounting control. The benchmark never trains that control.

* **K** (BKFAC) streams both triangular sums from the actual replayed leg inputs and pre-permutation output cotangents. It updates each uncentered covariance as 0.9 times its previous value plus 0.1 times the batch mean outer product. It solves left and right with Cholesky. **S** (BSHAMP) uses the same statistics and two symmetric inverse square roots. Each shift is damping times mean diagonal plus 1e−18. Solves use binary64 arithmetic. The two Kronecker factors approximate network curvature.
* **P** (BPOLAR) uses only the current gradient's right Gram on a refresh. It applies the cached damped inverse root to fresh gradients between refreshes. The undamped full-rank polar factor is orthogonal. With damping the audited identity is UᵀU + shift × (GᵀG + shift I)⁻¹ = I. All three transform G before O's moments and restore its block Frobenius norm with a 1e−60 denominator floor. Refresh starts on step 1. Reuse is stale, especially for P.
* **R** (ALS) adds a periodic local ridge step on every Fb. For current output Y and its loss cotangent D, the local target is Y − mD. The normal equations for the correction Z are Z(XᵀX/m + λI) = G, reusing G = DᵀX. Apply −ηZ alongside O, or alongside S in the separate S+R ablation. The right-hand side is computed before preconditioning. This solves a linearized surrogate. Downstream nonlinear drift remains possible.
* **M** (MTP) adds a separate rank-two P₂ and reuses U on normalized trunk states for positions 0 through 62. This predicts the token two positions ahead, with its own mean CE. All gradients, normalization, extra code, softmax, shared U gradient and optimizer work are charged. Validation, transfer and the identity probe always omit that head and the semantic auxiliary loss.
* **Hard-V64** uses d=32, h=16, 4×4 blocks, 8 common and 2 cyclic ports. Eight shuffled keys bind to 16 possible Zipf(1.4) values. A four-state process emits regime markers and 3–6 words between markers. The 36-word mixture is 48% Zipf(1.4), 30% first-order and 22% second-order within the regime. Regimes can persist, reset or transition based on the previous words. The suffix permutes all eight queries. The model gets only token IDs. The MoE variant keeps a shared G and routes to 2 of 8 experts. Only active expert legs get curvature, with per-expert sample counts, first-use refresh, visit clocks and lazy decay. The shared trunk keeps O.

## Selection and targets

The pilot uses initialization 303 and streams 20001 onward. Its score is mean validation CE halfway through and at the end of 24 updates for V16/V32, 16 for V24 and 32 for V64. A and O each search five rates. At the selected O rate, K/S/P cross damping 0.05 and 0.5 with periods 1 and 4. R crosses 0.03 and 0.30 with the same periods. M tries weights 0.10 and 0.30. Each winning setting then searches the centered three-rate neighborhood, clamped to the grid. This staged search can miss interactions. S+R inherits S's rate and both selected settings.

Seeds 17 and 1001 select components. Rank first by number of milestones reached across both seeds, then by summed FLOPs on hits, then lower N128 CE and higher recall. C takes the top curvature only if its first two criteria beat O lexicographically and neither transfer metric worsens. R and M must each pass the same test. Combinations inherit the first qualifying rate in curvature, R, M order. Identical C records are aliases. MoE transfers the best Hard curvature even if it loses to O, using the separately piloted MoE O rate for both. No confirmation result participates in selection.

Confirmation uses 2027, 4099, 6007, 8191, 15013 and 17389 in that order. The reference stream offsets are 70000, 100000, 130000, 160000, 250000 and 280000. These are held out for C1, though the reference work already used these seeds. Every 16 steps, eight fixed validation sequences determine the first hit. No interpolation. Independent endpoints use 24 sequences at N64 and six at N128, or twelve at N128 for V24. N128 has no further training. Reported FLOPs count training only. Evaluation, probes, data generation, search and audits are excluded from time-to-target.

| Task | Updates | J CE gates | Context / theme minima | CE alone |
|---|---:|---|---|---|
| 16 flat, cos | 192 | 1.20 / 1.10 / 1.03 | .70 / .75 | 1.36 / 1.28 / 1.22 |
| 32 flat, cos | 192 | 2.4 / 2.2 / 2.0 | .35 / .50 | 2.6 / 2.4 / 2.2 / 2.0 / 1.8 |
| 24 taper, layout 3 | 128 | 1.45 / 1.25 / 1.15 | .65 / .50 | 1.45 / 1.25 / 1.15 |
| Hard and MoE, cos | 256 | 2.80 / 2.55 / 2.35 | .10 / .05, .14 / .12, .16 / .20 | 2.80 / 2.55 / 2.35 |

Every J also requires perfect recall. Semantic recall weights six alias and two context queries per sequence. V16 and V32 retain the reference gates. Prefix disjointness checks covered 1,870 examples per V16/V32 task, 1,396 semantic and 2,390 Hard examples across splits. V24 adds C1 milestones. Hard gates were set after the seed-303 O pilot. Early copying alone was easy, while next-token loss continued to fall.

### Locked settings

Rates below are followed by damping and period for K/S/P, ridge and period for R, or auxiliary weight for M. The semantic 0.17 curvature rates hit the grid boundary. S+R adds R's sub-solve to S. **C = O in every case**, so all O results are also the exact C results. The MoE experiment uses O versus K. All 263 pilot fits and the two-seed trajectories are in `freeze`.

| Task | O | A | K | S | P | R | M |
|---|---|---|---|---|---|---|---|
| 16f | 0.125 | 0.09 | 0.125/0.5/1 | 0.125/0.05/1 | 0.125/0.5/1 | 0.125/0.3/4 | 0.125/0.1 |
| 16c | 0.125 | 0.09 | 0.125/0.5/1 | 0.125/0.05/1 | 0.125/0.5/1 | 0.125/0.3/4 | 0.125/0.1 |
| 32f | 0.09 | 0.125 | 0.09/0.5/4 | 0.09/0.5/4 | 0.09/0.5/4 | 0.09/0.03/4 | 0.09/0.1 |
| 32c | 0.09 | 0.125 | 0.09/0.5/4 | 0.09/0.5/4 | 0.09/0.5/4 | 0.09/0.03/4 | 0.09/0.1 |
| 24t | 0.115 | 0.115 | 0.17/0.5/1 | 0.17/0.5/1 | 0.17/0.5/4 | 0.115/0.03/1 | 0.115/0.1 |
| 64c | 0.062 | 0.062 | 0.062/0.5/1 | 0.062/0.05/1 | 0.062/0.05/4 | 0.062/0.03/1 | 0.062/0.3 |
| MoE | 0.062 | — | 0.062/0.5/1 | — | — | — | — |

Dev selection totals below give hit count / exact sum of FLOPs at all achieved milestones across 17 and 1001. Work at different coverage cannot be compared directly. V24 P reduced work at equal coverage but increased N128 CE. Hard K was closest among curvature methods and cost 2,580,352 more FLOPs at equal coverage.

```text
task             O             A              K             S             P             R             M           S+R
16f   12/120035336  12/132593952   12/145974536  12/178789640  12/139206152  12/120597128  12/133643672  12/178835336
16c   12/114321040  12/126832608   12/145976216  12/178791320  12/139207832  12/114856080  12/133645352  12/178837016
32f   16/118627168  16/153094000   16/125737312  16/132769120  16/123733984  16/119108704  16/135553792  16/132808288
32c   16/118628608  16/153095840   16/125738752  16/132770560  16/123735424  16/119110144  16/135555232  16/132809728
24t   12/337490494  10/255548879   12/370871514  10/315822662  12/311675308  10/224264696  10/225777725  10/316133628
64c   10/697547328   9/794594376   10/700127680   9/824364648   9/571896680  10/712743488   9/772353800   9/825983592
MoE   9/1242190497             —  10/1567296771             —             —             —             —             —
```

Dev mean endpoint CE at N64 / N128. Recall was exactly 100% throughout.

```text
task                O                A                K                S                P                R                M              S+R
16f   0.98158/0.77841  1.00138/0.89891  0.98264/0.79228  0.98241/0.79015  0.98058/0.78081  0.98157/0.77836  0.98473/0.78726  0.98258/0.79070
16c   0.97348/0.78900  0.97141/0.88086  0.97316/0.80555  0.97290/0.80320  0.97221/0.79067  0.97351/0.78903  0.97353/0.79966  0.97288/0.80240
32f   1.54104/1.54937  1.62129/1.62309  1.53772/1.54869  1.53746/1.55522  1.54045/1.54771  1.54094/1.55010  1.54768/1.53997  1.53745/1.55459
32c   1.54560/1.52508  1.53249/1.64070  1.54602/1.53153  1.54167/1.53269  1.54489/1.52628  1.54544/1.52480  1.54766/1.54010  1.54194/1.53121
24t   1.12541/1.00458  1.12444/1.08469  1.11293/1.07198  1.11673/1.04967  1.11544/1.08524  1.11669/1.01136  1.11717/1.03335  1.11550/1.06030
64c   2.36037/2.72407  2.34434/2.70753  2.35378/2.71449  2.35639/2.72068  2.35730/2.72749  2.35941/2.72556  2.37359/2.74317  2.35544/2.72238
MoE   2.35552/2.71285                —  2.35599/2.70822                —                —                —                —                —
```

## Confirmation measurements

f, c and t indicate flat, cosine and taper schedules. Each target entry is **number of hits out of six / exact sum of steps / exact sum of training FLOPs** at first hit. A lone zero denotes no hits. Divide by the hit count for the conditional mean. Treat every missing seed as censored at the full horizon. J entries precede CE entries, in threshold order. All data are paired by seed. The `confirm` JSON gives every seed's exact pairs, null misses, validation histories, endpoints, training parts and trace hash.

```text
16f              J1               J2               J3             CE1             CE2             CE3
O    6/160/57174160   6/208/74326560  6/448/160081264   6/96/34302672   6/96/34302672  6/144/51455224
A    6/176/63429712  6/304/109554304  6/720/259467208  6/112/40364072  6/144/51898336  6/176/63429712
K    6/160/69526160   6/208/90384160  6/448/194655920   6/96/41713872   6/96/41713872  6/144/62572024
S    6/160/85152400  6/208/110698272  6/496/263955568   6/96/51089616   6/96/51089616  6/144/76635640
P    6/160/66303120   6/208/86194208  6/496/205524928   6/96/39780048   6/96/39780048  6/144/59671288
R    6/160/57441680   6/208/74674336  6/448/160830320   6/96/34463184   6/96/34463184  6/144/51695992
M    6/176/70020664   6/208/82750768  6/512/203666160   6/96/38190768   6/96/38190768  6/144/57287368
S+R  6/160/85174160  6/208/110726560  6/496/264023024   6/96/51102672   6/96/51102672  6/144/76655224

16c              J1               J2               J3             CE1             CE2             CE3
O    6/160/57174960   6/208/74327600  6/400/142932536   6/96/34303152   6/96/34303152  6/144/51455944
A    6/176/63430592   6/256/92262776  6/560/201811152  6/112/40364632  6/160/57666192  6/176/63430592
K    6/160/69526960   6/208/90385200  6/352/152951864   6/96/41714352   6/96/41714352  6/144/62572744
S    6/160/85153200  6/208/110699312  6/368/195843696   6/96/51090096   6/96/51090096  6/144/76636360
P    6/160/66303920   6/208/86195248  6/464/192266168   6/96/39780528   6/96/39780528  6/144/59672008
R    6/160/57442480   6/208/74675376  6/400/143601336   6/96/34463664   6/96/34463664  6/144/51696712
M    6/176/70021544   6/208/82751808  6/464/184577352   6/96/38191248   6/96/38191248  6/144/57288088
S+R  6/160/85174960  6/208/110727600  6/368/195893744   6/96/51103152   6/96/51103152  6/144/76655944

32f              J1              J2              J3            CE1             CE2             CE3             CE4              CE5
O     6/96/39543656  6/112/46136520  6/176/72500376  6/96/39543656   6/96/39543656  6/112/46136520  6/160/65909944  6/288/118626408
A    6/112/46599080  6/144/59909672  6/192/79881032  6/96/39940136  6/112/46599080  6/128/53253160  6/192/79881032  6/320/133130088
K     6/96/41913704  6/112/48901576  6/144/62870632  6/96/41913704   6/96/41913704  6/112/48901576  6/144/62870632  6/256/111766736
S     6/96/44257640  6/112/51636168  6/176/81142680  6/96/44257640   6/96/44257640  6/112/51636168  6/160/73766584  6/288/132768360
P     6/96/41245928  6/112/48122504  6/176/75621208  6/96/41245928   6/96/41245928  6/112/48122504  6/160/68747064  6/288/123733224
R     6/96/39704168  6/112/46323784  6/176/72794648  6/96/39704168   6/96/39704168  6/112/46323784  6/160/66177464  6/288/119107944
M     6/96/45185864  6/112/52719096  6/160/75309672  6/96/45185864   6/96/45185864  6/112/52719096  6/144/67778872  6/288/135553032
S+R   6/96/44270696  6/112/51651400  6/176/81166616  6/96/44270696   6/96/44270696  6/112/51651400  6/160/73788344  6/288/132807528

32c              J1              J2              J3            CE1             CE2             CE3             CE4              CE5
O     6/96/39544136  6/112/46137080  6/160/65910744  6/96/39544136   6/96/39544136  6/112/46137080  6/160/65910744  6/288/118627848
A    6/112/46599640  6/144/59910392  6/192/79881992  6/96/39940616  6/112/46599640  6/128/53253800  6/192/79881992  6/320/133131688
K     6/96/41914184  6/112/48902136  6/144/62871352  6/96/41914184   6/96/41914184  6/112/48902136  6/144/62871352  6/256/111768016
S     6/96/44258120  6/112/51636728  6/160/73767384  6/96/44258120   6/96/44258120  6/112/51636728  6/160/73767384  6/256/118018512
P     6/96/41246408  6/112/48123064  6/144/61869688  6/96/41246408   6/96/41246408  6/112/48123064  6/144/61869688  6/256/109987280
R     6/96/39704648  6/112/46324344  6/176/72795528  6/96/39704648   6/96/39704648  6/112/46324344  6/160/66178264  6/288/119109384
M     6/96/45186344  6/112/52719656  6/160/75310472  6/96/45186344   6/96/45186344  6/112/52719656  6/144/67779592  6/288/135554472
S+R   6/96/44271176  6/112/51651960  6/160/73789144  6/96/44271176   6/96/44271176  6/112/51651960  6/160/73789144  6/256/118053328

24t              J1               J2               J3             CE1              CE2              CE3
O    6/192/77857570  6/368/149294917  6/656/266157799  6/160/64870713  6/368/149294917  6/656/266157799
A    6/240/98273854  6/368/150723986  5/608/249092023  6/192/78592788  6/368/150723986  5/608/249092023
K    6/160/77230632  6/352/169962244  6/656/316806879  6/160/77230632  6/352/169962244  6/656/316806879
S    6/160/92864847  6/384/222943259  5/528/306578286  6/160/92864847  6/384/222943259  5/528/306578286
P    6/208/88052503  6/384/162587620  4/432/182941268  6/160/67716308  6/384/162587620  4/432/182941268
R    6/192/79144020  6/320/131946944  6/608/250770245  6/160/65941400  6/320/131946944  6/608/250770245
M    6/208/94671388  6/336/152988022  5/480/218595068  6/160/72809746  6/336/152988022  5/480/218595068
S+R  6/160/92950914  6/384/223137211  5/544/316145331  6/160/92950914  6/384/223137211  5/544/316145331

64c               J1               J2               J3              CE1              CE2               CE3
O    5/416/453402936  5/640/697560968  1/160/174378648  6/208/226706304  6/448/488297464   3/560/610350192
A    6/464/512079768  6/864/953540680  3/592/653327152  6/256/282529736  6/480/529748680  5/928/1024176400
K    6/384/494202216  3/272/350072520  1/208/267674112  6/192/247095280  6/416/535392864   3/560/720691632
S    6/448/744595976  4/560/930752224  1/208/345682432  6/192/319102960  6/416/691409504   3/576/957307144
P    6/496/571903376  5/624/719461768  1/176/202917992  6/208/239828608  6/400/461210712   2/320/368944712
R    5/400/445466416  5/640/712757128  1/160/178177688  6/208/231645056  6/448/498934776   3/544/605825616
M    6/512/617904368  4/592/714460528  1/192/231695104  6/208/251021712  6/464/559983568   2/352/424777664
S+R  6/448/746058248  4/560/932580064  1/208/346361344  6/192/319729648  6/416/692767328   3/560/932541872

MoE                J1               J2               J3              CE1               CE2              CE3
O     6/480/980655195  4/400/817174714  1/160/326540963  6/224/457537563   6/448/915058466  2/304/620938017
K    6/528/1232137132  4/400/933746170  2/320/747289688  6/224/522386788  6/448/1044554950  2/320/747289688
```

**Endpoints** are six-seed arithmetic means. Both length groups give one-token CE, recall %, context accuracy % and theme accuracy %. The last columns give exact FLOPs summed over six complete fits and the largest per-step peak slots. Compare recall before rounding in the JSON.

```text
task  arm     CE64      R64   C64   T64    CE128     R128  C128  T128       FLOPs   peak
16f   O    0.97974  100.000  77.0  82.9  0.79032  100.000  77.7  87.5   411596648   5756
16f   A    1.01721  100.000  74.6  83.1  0.84831  100.000  74.6  84.2   415137896   6216
16f   K    0.97975  100.000  77.1  82.9  0.78733  100.000  77.7  87.5   500531048   8060
16f   S    0.97985  100.000  77.1  82.9  0.78718  100.000  77.7  87.5   613039976   8060
16f   P    0.97969  100.000  77.1  82.9  0.79068  100.000  77.7  87.5   477325160   6140
16f   R    0.97968  100.000  77.0  82.9  0.79012  100.000  77.7  87.5   413522792   5820
16f   M    0.98134  100.000  77.3  82.9  0.78684  100.000  77.8  87.5   458253800   5990
16f   S+R  0.97984  100.000  77.1  82.9  0.78692  100.000  77.7  87.5   613196648   8060
16c   O    0.97601  100.000  77.3  83.3  0.79249  100.000  77.7  87.4   411602408   5756
16c   A    0.97158  100.000  76.5  82.9  0.85694  100.000  78.0  87.7   415143656   6216
16c   K    0.97500  100.000  77.3  83.2  0.79195  100.000  77.8  87.7   500536808   8060
16c   S    0.97532  100.000  77.4  83.4  0.79283  100.000  77.8  87.7   613045736   8060
16c   P    0.97506  100.000  77.3  83.3  0.79404  100.000  77.7  87.4   477330920   6140
16c   R    0.97586  100.000  77.3  83.3  0.79279  100.000  77.7  87.4   413528552   5820
16c   M    0.97309  100.000  77.5  84.3  0.80740  100.000  78.0  87.4   458259560   5990
16c   S+R  0.97520  100.000  77.4  83.4  0.79300  100.000  77.8  87.6   613202408   8060
32f   O    1.58899  100.000  46.4  68.6  1.55519  100.000  49.0  75.0   474556704   7092
32f   A    1.65887  100.000  45.0  68.1  1.68936  100.000  44.5  74.6   479314464   7696
32f   K    1.58821  100.000  46.6  68.9  1.55857  100.000  49.1  74.6   502997280   9396
32f   S    1.58589  100.000  46.3  68.7  1.55795  100.000  49.1  74.6   531124512   9396
32f   P    1.58981  100.000  46.5  68.8  1.55483  100.000  49.3  74.7   494983968   7476
32f   R    1.58872  100.000  46.4  68.6  1.55585  100.000  49.1  75.0   476482848   7156
32f   M    1.58678  100.000  46.5  68.4  1.56144  100.000  48.9  74.3   542263200   7446
32f   S+R  1.58576  100.000  46.4  68.7  1.55806  100.000  49.1  74.6   531281184   9396
32c   O    1.59060  100.000  47.4  68.7  1.52155  100.000  48.6  75.2   474562464   7092
32c   A    1.57002  100.000  47.7  68.7  1.60272  100.000  49.4  75.3   479320224   7696
32c   K    1.58942  100.000  47.2  68.0  1.52449  100.000  48.9  74.7   503003040   9396
32c   S    1.58873  100.000  47.0  68.8  1.52327  100.000  48.5  74.9   531130272   9396
32c   P    1.59063  100.000  46.8  68.2  1.52086  100.000  48.8  75.0   494989728   7476
32c   R    1.59039  100.000  47.4  68.7  1.52139  100.000  48.6  75.2   476488608   7156
32c   M    1.59194  100.000  47.0  69.1  1.52943  100.000  48.6  75.0   542268960   7446
32c   S+R  1.58878  100.000  47.0  68.8  1.52307  100.000  48.4  74.9   531286944   9396
24t   O    1.12001  100.000  72.5  63.2  1.03155  100.000  75.5  76.5   311603335   7756
24t   A    1.12253  100.000  72.3  64.1  1.17240  100.000  68.8  63.5   314614507   8288
24t   K    1.12105  100.000  72.8  64.6  1.03107  100.000  75.6  76.8   370914855  10060
24t   S    1.12287  100.000  72.5  62.8  1.01290  100.000  75.0  76.8   445936603  10060
24t   P    1.12686  100.000  72.9  64.1  1.03264  100.000  75.0  73.7   325265127   8140
24t   R    1.11856  100.000  72.6  63.6  1.03823  100.000  75.4  76.1   316758016   7820
24t   M    1.11537  100.000  72.6  63.8  1.05061  100.000  75.0  74.3   349770795   8110
24t   S+R  1.12794  100.000  72.7  63.7  1.02230  100.000  75.8  77.5   446329961  10060
64c   O    2.35058  100.000  18.2  14.1  2.67933  100.000  17.9  15.3  1674120432  16596
64c   A    2.30362  100.000  18.4  17.8  2.64861  100.000  18.1  18.7  1695160560  18704
64c   K    2.33863  100.000  18.2  15.8  2.67986  100.000  17.7  18.2  1976798448  22740
64c   S    2.34117  100.000  18.3  15.9  2.68032  100.000  17.6  17.8  2552859888  22740
64c   P    2.34337  100.000  18.5  16.1  2.68144  100.000  17.9  17.1  1771023600  17620
64c   R    2.35002  100.000  18.2  14.2  2.67990  100.000  18.0  15.6  1710591216  16852
64c   M    2.35865  100.000  17.6  12.9  2.70545  100.000  16.8  15.1  1853680368  17302
64c   S+R  2.34107  100.000  18.3  15.8  2.68093  100.000  17.5  17.3  2557873392  22740
MoE   O    2.34552  100.000  18.4  15.8  2.65198  100.000  18.0  14.8  3139034111  32116
MoE   K    2.34542  100.000  18.4  16.2  2.65135  100.000  18.2  16.1  3589160759  56692
```

### Toy cost of curvature

Each entry gives **exact extra FLOPs over six complete fits / extra peak slots per fit / percentage of O training FLOPs**. It includes changed routing and optimizer work. Negative traffic deltas can offset arithmetic. K and S accumulate both full stored covariances but compute only the lower triangles. On the first 16f pilot batch O uses 357,120 FLOPs and 5,756 slots. Refresh adds 77,200 / 2,304 for K, 174,864 / 2,304 for S and 57,056 / 384 for P. Between refreshes the applications still add 7,184, 7,184 and 4,624 FLOPs respectively.

```text
task                        K                       S                     P                    R                      M                     S+R
16f     88934400/2304/21.607%  201443328/2304/48.942%  65728512/384/15.969%    1926144/64/0.468%   46657152/234/11.336%  201600000/2304/48.980%
16c     88934400/2304/21.607%  201443328/2304/48.941%  65728512/384/15.969%    1926144/64/0.468%   46657152/234/11.335%  201600000/2304/48.979%
32f      28440576/2304/5.993%   56567808/2304/11.920%   20427264/384/4.304%    1926144/64/0.406%   67706496/354/14.267%   56724480/2304/11.953%
32c      28440576/2304/5.993%   56567808/2304/11.920%   20427264/384/4.304%    1926144/64/0.406%   67706496/354/14.267%   56724480/2304/11.953%
24t     59311520/2304/19.034%  134333268/2304/43.110%   13661792/384/4.384%    5154681/64/1.654%   38167460/354/12.249%  134726626/2304/43.237%
64c    302678016/6144/18.080%  878739456/6144/52.490%  96903168/1024/5.788%  36470784/256/2.179%  179559936/706/10.726%  883752960/6144/52.789%
MoE   450126648/24576/14.340%                       —                     —                    —                      —                       —
```

## Production accounting

These are integer operation models for one sequence with V=32768 and flat rates. Chord uses the reference production bank with rank d/16, chunk and tile 128, scan block 1024 and N − min(V,N/2) hits. Width, depth and block sides are (768,12,16×24), (2048,24,32×32), (4096,48,32×64), (8192,80,64×64). The dense reference uses the same depth and width, AdamW, causal checkpointed streaming attention, 64-wide heads, FF width 4d and a full vocabulary bank. Dense K/S/P condition Q,K,V,O and both rectangular FF projections. Dense Jacobi is an expensive direct extrapolation of this implementation, with no claim of convergence on arbitrary large dense matrices.

For each row below, baseline step FLOPs are F and peak slots are B. The next table gives integer coefficients. Exact cycle FLOPs at period T are **T(F + D) + N×G + R**. D is application and trust every step, G is both Grams per token, R covers EMA, damping and factorization, including the gradient Gram for P. Peak slots are **B + Δ**, independent of T. The slots added by K and S include both moving matrices, both cached factors and both fresh sums. P keeps one right factor. The percentage increase is 100 × (TD + NG + R)/(TF). Slots are scalar tensor payloads, including IDs, clocks, labels and temporary matrices. Python object headers, scalar registers, control logic, sign flips, comparisons, indexing and data movement are outside this FLOP and memory model. A multiply-add is two, scalar pow, sqrt, exp, log, atan2, sin, cos and tanh each count one.

```text
d          N          Chord-F     Chord-B             Dense-F       Dense-B
768     4096      62973548100    22032608       4826870831114     626188288
768    32768     505449357892    66158816     118084500273162    1221533696
768   131072    2022967581252   217448672    1562394613004298    3262717952
2048    4096     246473967020    55521664      48836650868746    5696536576
2048   32768    1988294837676   173048192     814465540128778    7988576256
2048  131072    7962678789548   575996288    9071469489979402   15846998016
4096    4096     960037047100   147894912     350439328489482   40787525632
4096   32768    7769460869948   382861952    4498124803342346   48190062592
4096  131072   31125742717756  1188463232   41246723178102794   73570189312
8192    4096    3665578677756   439635968    2219734213238794  263039500288
8192   32768   29772066362876   909553664   23403229584883722  285360652288
8192  131072  119312276035068  2520666112  171125564776644618  361890316288

backbone     d  method                 D             G                    R             Δ
Chord      768       K          32516928        774144              7779840       2211840
Chord      768       S          32516928        774144           1461462528       2211840
Chord      768       P          17181504             0            744959808        368640
dense      768       K      522263199960     297437184         251088436800     891813888
dense      768       S      522263199960     297437184      122014910767680     891813888
dense      768       P      261343936728             0       61267928740056     148635648
Chord     2048       K         418391040       6488064             89579520      18874368
Chord     2048       S         418391040       6488064          19938238464      18874368
Chord     2048       P         217064448             0          10161005568       3145728
dense     2048       K    19797249098160    4228743168        9498087212160   12683575296
dense     2048       S    19797249098160    4228743168     4884264816575616   12683575296
dense     2048       P     9901644448176             0     2452021671150000    2113929216
Chord     4096       K        4120931328      38535168            804986880     113246208
Chord     4096       S        4120931328      38535168         215320043520     113246208
Chord     4096       P        2107665408             0         109616655360      18874368
dense     4096       K   316707667182432   33826406400      151850992339200  101468602368
dense     4096       S   316707667182432   33826406400    82248438848424192  101468602368
dense     4096       P   158377992782688             0    41282498364310368   16911433728
Chord     8192       K       21894328320     170393600           4172185600     503316480
Chord     8192       S       21894328320     170393600        1169623777280     503316480
Chord     8192       P       11156910080             0         595297628160      83886080
dense     8192       K  4222446773208480  225497579520     2023890620911360  676457349120
dense     8192       S  4222446773208480  225497579520  1151293749999701760  676457349120
dense     8192       P  2111384447878560             0   577757599096505760  112742891520
```

**Overhead percentages** in T=1 / 4 / 16 order. B ratios compare K or S, then P, to the given backbone. Both raw integers and ratios for every cell are emitted by `grid`.

```text
model     d       N                        K                             S                            P  B-K/S    B-P
Chord   768    4096        5.099/1.314/0.367             7.408/1.891/0.511            1.210/0.323/0.101  1.100  1.017
dense   768    4096     41.262/18.430/12.723      2563.886/649.086/170.387      1274.724/322.742/84.746  2.424  1.237
Chord   768   32768        5.027/1.262/0.320             5.314/1.333/0.338            0.151/0.040/0.013  1.033  1.006
dense   768   32768        8.909/2.559/0.971          112.025/28.338/7.416          52.106/13.193/3.464  1.730  1.122
Chord   768  131072        5.018/1.256/0.315             5.090/1.274/0.320            0.038/0.010/0.003  1.010  1.002
dense   768  131072        2.545/0.661/0.190            10.338/2.610/0.677            3.938/0.997/0.262  1.273  1.046
Chord  2048    4096       10.988/2.874/0.846            19.041/4.888/1.349            4.211/1.119/0.346  1.340  1.057
dense  2048    4096     95.453/54.267/43.970    10077.233/2549.711/667.831    5041.139/1275.491/334.079  3.227  1.371
Chord  2048   32768       10.718/2.695/0.690            11.716/2.945/0.752            0.522/0.139/0.043  1.109  1.018
dense  2048   32768       20.610/6.976/3.567        619.134/156.606/40.975        302.275/76.480/20.032  2.588  1.265
Chord  2048  131072       10.686/2.676/0.673            10.936/2.738/0.688            0.130/0.035/0.011  1.033  1.005
dense  2048  131072        6.433/1.772/0.607           60.170/15.206/3.965           27.139/6.867/1.799  1.800  1.133
Chord  4096    4096       16.954/4.560/1.462           39.299/10.147/2.859           11.638/3.074/0.933  1.766  1.128
dense  4096    4096   173.243/111.092/95.554   23600.005/5967.782/1559.726   11825.407/2990.247/781.457  3.488  1.415
Chord  4096   32768       16.316/4.119/1.069            19.077/4.809/1.242            1.438/0.380/0.115  1.296  1.049
dense  4096   32768      35.059/14.045/8.792      1860.188/470.328/122.863       921.292/232.964/60.882  3.106  1.351
Chord  4096  131072       16.243/4.071/1.028            16.932/4.243/1.071            0.359/0.095/0.029  1.095  1.016
dense  4096  131072       11.885/3.547/1.463         210.923/53.307/13.903         100.471/25.406/6.639  2.379  1.230
Chord  8192    4096       19.751/5.386/1.794           51.546/13.334/3.782           16.545/4.364/1.319  2.145  1.191
dense  8192    4096  323.011/223.420/198.522  52098.122/13167.198/3434.467  26123.352/6602.177/1721.883  3.572  1.429
Chord  8192   32768       18.842/4.766/1.247            22.756/5.744/1.491            2.037/0.537/0.162  1.553  1.092
dense  8192   32768     58.263/28.097/20.556     4968.995/1255.780/327.477     2477.731/626.199/163.316  3.371  1.395
Chord  8192  131072       18.741/4.699/1.188            19.717/4.943/1.250            0.508/0.134/0.041  1.200  1.033
dense  8192  131072       20.922/7.081/3.621        692.516/174.980/45.596        338.856/85.639/22.335  2.869  1.312
```

**Modeled time multipliers.** On paired Hard middle J and middle CE hits, assume the observed step ratio transfers unchanged across widths and cadences, and that both methods sustain the same FLOPs/s. Divide the O/candidate step ratio by 1 + overhead/100 to get projected speedup. This excludes bandwidth, kernel launches, communication and solver latency. No hardware speedup was measured. Altering cadence can change convergence. Dense has no measured step reduction, so its only supported projection uses equal steps.

* BKFAC J 336/272 steps on 3 pairs, CE 448/416 steps on 6 pairs
* BPOLAR J 640/624 steps on 5 pairs, CE 448/400 steps on 6 pairs
* BSHAMP J 480/560 steps on 4 pairs, CE 448/416 steps on 6 pairs

The ranges span all 12 Chord shapes for each T. Full shape-specific values accompany the integer grid. The BKFAC J projection omits three seeds, including two additional misses versus O. It is an optimistic survivor estimate.

* BKFAC J 1.032–1.176× 1.172–1.220× 1.214–1.231× CE 0.899–1.025× 1.022–1.064× 1.058–1.074×
* BPOLAR J 0.880–1.025× 0.983–1.026× 1.012–1.026× CE 0.961–1.120× 1.073–1.120× 1.105–1.120×
* BSHAMP J 0.566–0.816× 0.756–0.846× 0.826–0.854× CE 0.711–1.025× 0.950–1.063× 1.038–1.073×

## Numerical evidence

* Ten reference replays matched the step-three binary64 loss, parameters, optimizer buffers, FLOPs and peak slots of v5-Arch v3 at rate .09 and seed 303 across A/O and all five original schedules. Separate reference comparisons matched the production O and checkpointed dense ledgers at all twelve shapes.
* The five-point check used every physical coordinate on non-flat length-eight witnesses, scan block two, separated semantic winners and forced pairs spanning all eight experts. It asserted identical discrete choices for every perturbation. There were 27,388 coordinates and 109,592 loss evaluations. One coordinate required a retry selected by numerical self-consistency. Max absolute error was 7.480e−12, max relative 4.345e−7. Optimizers share the same model derivative. Here are coordinate counts and worst absolute / relative errors.

```text
V   objective  coordinates    absolute    relative
64  main              3200  3.2123e-12  4.3449e-07
64  MTP0.1            3264  3.3754e-12  1.3782e-07
64  MTP0.3            3264  3.9630e-12  1.8573e-07
24  main              1252  6.9559e-12  5.1899e-08
24  MTP0.1            1284  6.0454e-12  7.1420e-08
24  MTP0.3            1284  5.2606e-12  2.3379e-08
32  main              1152  7.2049e-12  1.5378e-07
32  MTP0.1            1184  7.4791e-12  7.6225e-08
32  MTP0.3            1184  6.6955e-12  2.4712e-08
16  main               816  2.4935e-12  4.6197e-08
16  MTP0.1             848  2.7861e-12  5.0222e-08
16  MTP0.3             848  3.7144e-12  3.9051e-08
64  MoE               7808  3.4482e-12  2.5508e-07
```

* Independent fsum products checked sizes 2, 4, 16, 24, 32 and 64. Worst residuals were 3.56e−14 for LLᵀ, 1.56e−15 for Cholesky inversion, 1.43e−13 for the two-sided BKFAC solve, 4.45e−15 for inverse-root whitening, 4.00e−15 for UᵀU, 4.11e−15 for damped polar and 9.03e−17 for ridge. Separate lower-triangle and EMA checks gave 1.43e−14 and 1.12e−16. These are solver fixtures. Full training uses fixed cyclic Jacobi sweeps, one at k=2, six at k=4, otherwise 6 + ceil(log₂ k).
* For Hard initialization 303, first batch at zero phase shift, 62/64 X Grams had strictly positive computed minimum eigenvalue. Positive condition numbers ranged from 4.57 to 20,698 with upper median 19.20. For dY it was 64/64, 4.33 to 605.1 with upper median 37.90. This is a local conditioning diagnostic, with no direct estimate of the full Hessian.
* An overloaded scalar counter checked all training arithmetic against symbolic costs on 104 steps in 44 cases. These cover refresh, reuse, combined solves, MTP and sparse clocks. Live storage, parameter, state, resident and peak assertions run on every training step. The production Chord shapes also have an independent lifetime replay.
* All 400 distinct dev and confirmation endpoints underwent the reference four-position identity probe. The full 4d×4d input was the identity. The reverse model recomputed its routes. Each layer's squared residual was summed as an integer in units of 2⁻²¹⁴⁸ and checked against the realized increment and ulp envelope. Maximum relative Frobenius error was 3.62694e-16. Even the looser envelope divided by √(4d) was at most 5.61309e-14. The 10⁻¹² test on the actual residual is an integer inequality. This certifies the tested binary64 identity probes only.

## Replay

**Runtime exceeded the 12–25 minute goal.** Summed command wall times on this shared eight-core host were 2787.412 seconds (46.46 minutes) for both passes. The first pass alone took 1,383.160 seconds. These measurements include the audits and selection. They are separate from the analytical production speed projections.

| Pass | freeze seconds | audit | confirm | grid |
|---|---:|---:|---:|---:|
| 1 | 473.426 | 64.463 | 845.128 | 0.143 |
| 2 | 412.411 | 111.312 | 880.280 | 0.249 |

The source prefix ends immediately before the marker `# END OF FROZEN PROTOCOL`. This covers all training, pilot, selection and confirmation logic. The lock also contains all pilot scores and the whole dev trace. The first lock was written at 12:07:06 UTC on December 14, 2026 and inspected before confirmation began at 12:08:12 UTC. Pass two regenerated its own lock in a fresh process. Assertion failures abort. Digests below are from CPython 3.10.12 on Linux x86-64. Math-library or interpreter changes can alter the last bits.

```text
source prefix   bfb84238f6b59cb981947c4aa938f434fb3fe1a2570b90e86f2440a98dc81483
frozen plan     a18dcd1337873920e5e7f9bf1affd0e5f9a38cda63d4b05d8977a65094722836
```

Run from `benchmarks/train_accel_opt/` using a fresh temporary directory. These are the commands for each fresh pass. The grid uses the matching confirmation file for the measured step ratios.

```bash
set -eu
P=train_accel_opt_benchmark.py
T=/tmp/chord_c1
mkdir -p "$T/1" "$T/2"
for i in 1 2; do
  python3 -B -Werror "$P" freeze --workers 8 >"$T/$i/freeze"
  python3 -B -Werror "$P" audit --workers 8 >"$T/$i/audit"
  python3 -B -Werror "$P" confirm --workers 8 --lock "$T/$i/freeze" >"$T/$i/confirm"
  python3 -B -Werror "$P" grid --workers 8 --lock "$T/$i/freeze" --results "$T/$i/confirm" >"$T/$i/grid"
done
```

The second audit ran after the second grid. It is independent of the races. Combined hashes use raw stdout concatenated in freeze, audit, confirm, grid order. Verbatim verification commands and output follow.

```bash
set -eu
cd /tmp/chord_c1
for x in freeze audit confirm grid; do cmp "1/$x" "2/$x" && echo "cmp 1/$x 2/$x OK"; done
for i in 1 2; do
  sha256sum "$i/freeze" "$i/audit" "$i/confirm" "$i/grid"
  cat "$i/freeze" "$i/audit" "$i/confirm" "$i/grid" | sha256sum
done
sha256sum /home/dbsanfte/chord/benchmarks/train_accel_opt/train_accel_opt_benchmark.py
```

```text
cmp 1/freeze 2/freeze OK
cmp 1/audit 2/audit OK
cmp 1/confirm 2/confirm OK
cmp 1/grid 2/grid OK
314108b1ef9d32137e105dc80cfd4eaf8529af0bbfaac82bd2c1cdf83c5a641d  1/freeze
2d11ca871b85b16d887ba4ce4e1edb6a653d03b98111bcb8f6c6d198afbcc0b2  1/audit
08c0eff80f8101826b4ca2afc37860b896c919b575fdeb1deae1c262bd91b125  1/confirm
5bd77f30d7741b6c069e815ab2ee69ceee5b2591b11dc04f3d2ef86d7a1f38d2  1/grid
b3cdce89b0c21a9daac0b131b151bdc25dcd6ac97f0f207bd79fad3793649fd6  -
314108b1ef9d32137e105dc80cfd4eaf8529af0bbfaac82bd2c1cdf83c5a641d  2/freeze
2d11ca871b85b16d887ba4ce4e1edb6a653d03b98111bcb8f6c6d198afbcc0b2  2/audit
08c0eff80f8101826b4ca2afc37860b896c919b575fdeb1deae1c262bd91b125  2/confirm
5bd77f30d7741b6c069e815ab2ee69ceee5b2591b11dc04f3d2ef86d7a1f38d2  2/grid
b3cdce89b0c21a9daac0b131b151bdc25dcd6ac97f0f207bd79fad3793649fd6  -
df722fe0b1ea77569c495f1ec936785c31584055a6fc4240c295c019e45b12b7  /home/dbsanfte/chord/benchmarks/train_accel_opt/train_accel_opt_benchmark.py
```
