# Supervisor meeting, 27 Nov 2026: Semantic TEMN progress (Group 22)

Prepared from `reports/STATUS_AND_NEXT_STEPS.md`, `results/runs.jsonl`, `reports/eda/nyc/eda_summary.md`
and `UC_proposal_revised.pdf`. Code state: branch `base-temn`, commit `2566f2d`.

**How to read the numbers.** Every model number below is a **development number**: NYC
validation, seed 42, warm POIs only, each held-out POI ranked against **100 sampled negatives**. This is
the TEMN paper's own protocol (Appendix A.2).
The proposal's final protocol (new split + full ranking, §5.1–5.2) is not built yet. Numbers marked
*(scratch)* came from exploratory scripts and are not yet reproducible from `src/`.

---

## 1. Opening summary

1. **Base TEMN runs end to end on Foursquare NYC and beats popularity** (NDCG@10 0.358 vs 0.303,
   +0.055, 95 % CI [+0.048, +0.063]). That passes the proposal's check for the TEMN reference
   milestone ("TEMN beats POI popularity on warm validation").
2. **We found and fixed real bugs in the authors' code.** The most important: geography was trained
   but **never used in the ranking score**, and the embedding clip squashed history vectors about
   10×. On top of the fixed code, our tuning (lr 0.01, popularity-weighted training negatives)
   improved TEMN from 0.342 with the paper's hyperparameters to 0.358 (+0.016, CI [+0.011, +0.020]).
3. **The semantic layer is built:**
   - frozen MiniLM embeddings of the category paths (leaf + parent);
   - k-means with K = 50, quality checked;
   - per-POI tables;
   - TLDA on clusters.
4. **Semantic TEMN is implemented** (change 1, POI vector + ID masking; change 2, cluster topic
   words). On warm validation it **beats base TEMN: 0.3735 vs 0.3581**. The gain is concentrated
   exactly where TEMN is weakest: POIs with 1 training user go from 0.046 to 0.096.
5. **A design issue was found and fixed along the way.** Without a limit, the semantic part takes
   over the POI vector, and warm accuracy collapses to 0.24. Fix: give the semantic part a **fixed
   length**. This deviates from the proposal's Eq. 6 and must be reported.
6. **What's left is mainly the proposal's evaluation protocol:**
   - the cold / warm / mixed split (leave-last-out targets, 10 % cold POIs, held-out leaves);
   - full ranking;
   - change 3 (geography fallback);
   - the one-hot variant;
   - 3 reference models;
   - the experiments (δ, μ sweep, ladder with 3 seeds).

   Estimated compute: about 25–30 CPU hours for NYC + Tokyo, from measured run times.

---

## 2. Progress against the proposal's work plan (Table 5)

| Proposal milestone | Owner | Status | Evidence / what is missing |
|---|---|---|---|
| **M1 Data and splits:** preprocessing, category paths, split generator (§5.1), evaluation code with bootstrap | Leo | ⏳ partly | ✅ preprocessing, ✅ category paths (99.975 % of check-ins matched). ❌ **split generator per §5.1**: our current split is a per-user 70/15/15 development split. ❌ full-ranking evaluation. ⏳ bootstrap done ad hoc, not yet a script. |
| **M2 TEMN reference:** data format, negative sampling, geography in the prediction, full ranking, tuning on NY warm val | Ruben | ⏳ mostly done | ✅ data format, ✅ negative sampling (fresh per epoch), ✅ geography in the score (C5), ✅ tuning (frozen as tag `base-temn-v1`). ✅ **Check passed:** TEMN beats popularity on warm val. ❌ full ranking. |
| **M3 Semantic TEMN:** semantic layer, three changes, one-hot variant (Ruben); reference models (Leo) | Ruben, Leo | ⏳ about half | ✅ semantic layer, ✅ change 1 (+ fixed-length fix), ✅ change 2. ❌ change 3 (needs the split). ⚠ one-hot table exists but is leaf-only; the proposal wants tree nodes (§7). ❌ 3 of 4 reference models (category popularity, category preference + distance, content kNN). Check "cold val above category popularity": not testable before the split. |
| **M4 Experiments:** μ sweep, ladder, RQ3 breakdown, Tokyo | both | ❌ | Needs the split and full ranking. |
| **M5 Report** | both | ❌ | The status document records every decision, result and finding as the basis. |

### Status per research question

| RQ | What we have | What is missing |
|---|---|---|
| **RQ1** cold accuracy of (e) vs (a) and the reference models | Semantic TEMN implemented (changes 1–2); base TEMN reference ready | Everything measured: the split with cold targets, the cold test-time rules (m_v = 0; mean vector for (a); geography fallback), full ranking, 3 reference models, the ladder × 3 seeds |
| **RQ2** warm preserved within δ; the μ trade-off | Early signal: model (b) at μ = 0 beats base on dev warm val (+0.015, one seed); the gain sits on rarely visited POIs. This supports the first half of H2. | δ (base × 5 seeds); the μ sweep, which needs cold-val for every point; (e) vs (a) on warm test with CI; the mixed setting; the least-visited-third warm subset. All on the new split with full ranking. Before the sweep: per-occurrence masking (P4) and the late-collapse diagnosis. |
| **RQ3** encoder vs one-hot, by category frequency | Embedding and cluster analysis done (leaf vs leaf + parent vs full path; cluster inspection) | One-hot over tree nodes (P5) and the taxonomy-cut groups (P6); held-out leaves in the split; the cold breakdown frequent / rare / unseen |

---

## 3. Data: the facts behind the design (NYC, `eda_summary.md`)

### 3.1 Dataset

| | NYC |
|---|---|
| Check-ins | 227,428 (Apr 2012 – Feb 2013) |
| Users / venues | 1,083 / 38,333 |
| Distinct user–venue pairs | 91,024 (density 0.22 %) |
| Repeat check-ins | 60 % of check-ins |
| Category IDs / names | 400 / 251 (IDs are finer than names, so text is built from each ID's **path**) |
| Check-ins whose category has a taxonomy path | **99.975 %** (only "Ferry", 56 check-ins / 10 venues, is missing → mapped to "Boat or Ferry", D19) |
| Per user | median 153 check-ins, 76 distinct POIs (min 9; 1 user < 10 is dropped → 1,082 users) |

### 3.2 Sparsity: why cold start is the normal case (motivation, RQ1)

| Venue popularity | Value |
|---|---|
| Venues with **1 check-in** | **43.3 %** |
| Venues with **1 user** | **63.5 %** |
| Venues with ≥ 5 users | 10.2 % |
| Check-ins at the top 1 % / top 10 % of venues | 19.1 % / 58.8 % |
| Gini of check-ins per venue | 0.675 |

In the current development split, **32.5 % of val pairs and 33.7 % of test pairs are at POIs with no
training check-in**. TEMN cannot score those (they are dropped today), which is the gap Semantic TEMN
targets.

### 3.3 Is category information useful at all? (motivation for change 1)

"Is the test POI's category already in the user's training history?", compared with a random
unvisited POI:

| Path level | Test POI's category in history | Random unvisited POI | Lift |
|---|---|---|---|
| Level 1 (10 nodes) | 97.3 % | 93.9 % | 1.04 |
| Level 2 (175) | 74.8 % | 57.9 % | 1.29 |
| Level 3 (328) | 54.1 % | 34.1 % | 1.59 |
| Leaf (397) | 50.2 % | 30.4 % | **1.65** |

Finer categories carry more signal about where a user goes next. Users are also diverse: a median of
**46 distinct leaf categories** per user, normalised category entropy 0.81. So category preference
helps, but it does not reduce to "the user's favourite category".

### 3.4 Why we must hold out leaf categories for RQ3

| | Value |
|---|---|
| Test pairs whose leaf category has **no** training POI | **0.07 %** (5 categories) |

Naturally unseen categories almost never occur. The "unseen" bucket of RQ3 therefore has to be
created by holding out whole leaf categories (proposal §5.1, step 1).

### 3.5 Category structure (why K = 50, why leaf + parent)

| Depth | Taxonomy nodes | Used in NYC | Share of check-ins |
|---|---|---|---|
| 1 | 11 | 7 | 0.3 % |
| 2 | 457 | 141 | 34.6 % |
| 3 | 474 | 173 | 56.3 % |
| 4 | 241 | 71 | 8.4 % |
| 5–6 | 96 | 5 | 0.5 % |

- Root → level 2 has **41.5 children per parent** on average. So 11 clusters (the roots) is too
  coarse, and ~450 just repeats the categories. K = 50 lies in between.
- Category frequency buckets (by venues per category):

  | Bucket | Categories | Share of check-ins |
  |---|---|---|
  | rare (< 10 venues) | 93 | 1.3 % |
  | medium (10–99) | 200 | 20.0 % |
  | frequent (≥ 100) | 104 | 78.7 % |

- Top categories: Home (private) 6.7 %, Office 4.2 %, Metro Station 4.2 %, Coffee Shop 3.3 %,
  Bar 2.7 %.

### 3.6 Time

48 TLDA time slots (24 h × weekday/weekend): at least 636 check-ins per slot, median 3,862;
weekends are 27.6 % of check-ins. The proposal says T = 16; we use 48 (open point, §8).

---

## 4. Results so far (development numbers)

### 4.1 Base TEMN vs popularity (NYC val, 9,238 pairs, 1,071 users)

| Model / configuration | lr | Training negatives | Best epoch | HR@10 | NDCG@10 |
|---|---|---|---|---|---|
| Global popularity (ties random) | | | | 0.491 | 0.303 |
| TEMN, paper hyperparameters (bug fixes already in) | 0.005 | uniform | 100 (cap) | 0.558 | 0.342 |
| TEMN | 0.01 | uniform | 100 (cap) | 0.571 | 0.354 |
| TEMN | 0.005 | ∝ popularity^0.5 | 100 (cap) | 0.569 | 0.356 |
| **TEMN frozen (`base-temn-v1`)** | **0.01** | **∝ popularity^0.5** | **65** | **0.574** | **0.358** |

Paired bootstrap over users (2,000 resamples; ad hoc script, to be moved into `src/`):

| Difference (NDCG@10) | Value | 95 % CI |
|---|---|---|
| Frozen TEMN − popularity | +0.055 | [+0.048, +0.063] |
| Frozen TEMN − TEMN with paper hyperparameters | +0.016 | [+0.011, +0.020] |

These CIs cover the sampling of users only, not retraining noise. That is what δ (5 seeds) will
measure.

### 4.2 Where TEMN beats popularity (by training users of the held-out POI)

Reproducible with `python src/breakdown_by_popularity.py temn_20261126-173735 popularity_20261124-145904`.

| Training users of POI | Pairs | TEMN | Popularity | Difference |
|---|---|---|---|---|
| 1 | 2,036 (22 %) | 0.046 | 0.000 | +0.046 |
| 2–4 | 3,054 (33 %) | 0.152 | 0.049 | **+0.103** |
| 5–19 | 2,975 (32 %) | 0.568 | 0.518 | +0.051 |
| 20+ | 1,173 (13 %) | 0.901 | 0.943 | **−0.042** |

TEMN's value is in the long tail of moderately visited POIs. On POIs with a single training user,
both are near zero. Those are exactly the POIs a category vector should help (next table).

### 4.3 Semantic TEMN, model (b) (semantic POI vector, μ = 0, base TLDA)

| Run | Semantic part | Best epoch | NDCG@10 | HR@10 | vs base |
|---|---|---|---|---|---|
| `temn_20261126-173735` (base, rank-identical to `base-temn-v1`) | — | 65 | 0.3581 | 0.5735 | — |
| first semantic run (also μ 0.25 + cluster topics; stopped by hand, not logged) | W e_v, unlimited | 15 | 0.244 | — | **−0.11** |
| `temn_20261126-184442` | 0.1 · W e_v (still grows) | 15 | 0.3296 | 0.5237 | −0.029 |
| **`temn_20261126-191602`** | **0.3 · W e_v / ‖W e_v‖ (fixed length)** | **45** | **0.3735** | **0.6050** | **+0.015** |

Validation curves (NDCG@10):

| Epoch | 5 | 15 | 25 | 35 | 45 | 55 | 60 |
|---|---|---|---|---|---|---|---|
| Base | 0.239 | 0.320 | 0.339 | 0.348 | 0.349 | 0.355 | 0.355 |
| Fixed length 0.3 | 0.281 | 0.346 | 0.362 | 0.369 | **0.374** | 0.302 | 0.266 |

**Where the semantic gain comes from**
(`python src/breakdown_by_popularity.py temn_20261126-173735 temn_20261126-191602`):

| Training users of POI | Base | Semantic | Difference | Semantic ranks the POI higher / lower |
|---|---|---|---|---|
| 1 | 0.046 | **0.096** | **+0.050** | 68 % / 28 % |
| 2–4 | 0.152 | 0.193 | **+0.040** | 55 % / 37 % |
| 5–19 | 0.568 | 0.552 | −0.017 | 31 % / 36 % |
| 20+ | 0.901 | 0.873 | −0.028 | 10 % / 17 % |
| all | 0.358 | 0.374 | +0.015 | 44.5 % / 32.3 % |

This is already the RQ2 trade-off in miniature: meaning helps rarely visited POIs and costs a little
on popular ones. One seed only, so it is not yet compared with δ.

### 4.4 Reproducibility

- Training is **fully deterministic** for a fixed seed: two runs of base TEMN gave identical ranks
  for all 9,238 pairs.
- The semantic code with its flags off reproduces `base-temn-v1` **rank for rank**. So the semantic
  changes leave model (a) untouched.
- Every run is logged (`results/runs.jsonl`: settings, git commit, loss per epoch, validation curve,
  per-pair ranks).

---

## 5. Key findings (each with its evidence)

1. **POIs with one training user are mostly noise for TEMN.** NDCG@10 0.046; 22 % of val pairs.
   This is the core motivation.
2. **TEMN's advantage over popularity lies in the long tail** (+0.10 on 2–4-user POIs). It loses on
   the most popular (−0.04).
3. **Sampled negatives favour popularity.** Most of the 100 random negatives are obscure POIs. Full
   ranking (proposal §5.2) is needed for the final numbers.
4. **Popularity-weighted training negatives help** (+0.014 at equal lr), even under uniform test
   negatives. Lesson: compare runs only at convergence. At epoch 5 they looked worse (0.174 vs
   0.203).
5. **TEMN has no query time.** Time enters only through TLDA, as a training target. The same user
   gets the same ranking at any hour. Call it "topic-regularised", not "time-aware".
6. **TLDA's user topic mixtures are almost one-hot** (mean top-topic share 0.99), for both the
   POI-word and the cluster-word versions. The topic loss therefore acts like a hard assignment of
   users to 10 groups. Open: more Gibbs sweeps / prior settings.
7. **Embedding the full category path mostly rediscovers the taxonomy** (39/50 clusters inside one
   root). Embedding the leaf only groups by shared words ("Station", "Hall"). Leaf + parent gives
   meaningful cross-branch clusters (emergency services from 3 roots, markets, cafés).
   *(scratch, robust across 4 k-means seeds)*
8. **Individual k-means memberships depend on the seed** (ARI 0.53–0.65); the aggregate picture
   does not. Clusters are saved once and reused.
9. **Without a limit, the semantic part takes over** (finding 12 in the status document):
   - the category part's length is 1.53 vs the ID part's 0.40;
   - POIs of the same category have cosine 0.94;
   - so the model ranks by category only.

   Cause: the hinge loss is satisfied by category alone, so the ID vectors stop learning, and the
   shared W learns much faster than per-POI vectors. *(diagnostic: scratch)*
10. **The fixed-length fix works, but a late collapse remains** (after epoch 50), caught by early
    stopping. Leading hypothesis: a shortcut in TEMN's memory module. In training, the negative
    reuses the **positive's** relation vector (authors' design), and with clean category
    directions the memory can learn to point at the positive's category. Not yet tested.
11. **The semantic gain is exactly where IDs are weakest** (§4.3 table).

---

## 6. Decisions and the evidence behind them (for "why did you…?")

| Decision | Why | Evidence |
|---|---|---|
| One code base, semantic parts behind flags; base frozen by a git tag | Fair comparison: same data, negatives, evaluation; ablations are flag settings | Flags off = base, rank for rank |
| Fix the authors' bugs in the shared code (N1 clip, N2 positive lookup) and put geography into the score (C5) | They are bugs; they would also affect W·e_v; the paper's Eq. 19 includes geography | History vectors were ~10× too small; positives unclipped vs negatives clipped |
| Early stopping on val NDCG@10 (every 5 epochs, patience 3, min_delta 0.001) | The authors trained a fixed 10 epochs; our loss was still falling at 30 | Best epochs 45–100 depending on the setting |
| lr 0.01 (paper: 0.005) | Converges faster, same or better result | Best at epoch 65 vs still improving at 100 |
| Training negatives ∝ popularity^0.5 (paper: uniform) | Uniform negatives are mostly 1-user POIs, which are trivially easy | +0.014 NDCG@10 at equal lr |
| Seed 42 for all models; test negatives fixed by the seed | Paired comparisons | Earlier runs with another seed were not paired |
| Bootstrap over **users**, not pairs | A user's pairs share the same 100 negatives | — |
| Embed **leaf + parent** (0.7 / 0.3) instead of the full path (proposal Eq. 5) | The full path feeds the taxonomy into e_v, so cluster structure cannot be credited to the encoder | Clusters inside one root: full path 39–42, leaf + parent 26–28, leaf only 7–11 (4 seeds) |
| k-means over categories (not POIs), K = 50 | Frequent categories (Home: 1,270 POIs) would otherwise pull centroids; 11 roots too coarse, 457 level-2 nodes too fine | Median 268 NYC training POIs per cluster; within-cluster cosine 0.62 vs 0.29 between; 27/50 clusters inside one root, the 5 mixed ones meaningful |
| "Ferry" (10 POIs) → existing "Boat or Ferry" category | The category exists; −1 as a cluster id is a silent numpy bug; 10 POIs are too few for a cluster | — |
| Semantic part with **fixed length** s = 0.3 (deviation from Eq. 6) | Unlimited W e_v takes over the POI vector and warm accuracy collapses; a scale alone only delays it | 0.244 (unlimited) / 0.330 (scaled) / **0.374** (fixed length); s = 0.3 = the length measured at the best epoch of the scaled run |
| After the split, early stopping on **warm** val for every model | Same rule as base; nothing tuned twice on cold data | Proposal §5.2: TEMN tuned on NY warm validation targets |
| Unseen leaves drawn at random from the **middle third** of categories by POI count (16–67 POIs) | Same thirds as RQ3's frequent / rare; avoids tiny and huge categories; no cherry-picking | 132 candidate categories, ≈ 39 POIs each |

---

## 7. Where we deviate from the proposal (be upfront about these)

| Proposal | Now | Plan |
|---|---|---|
| Eq. 5: level-weighted mean over the full path | Leaf + parent 0.7 / 0.3 | Report as an evidence-based change (§6). The proposal allows it: "initial choices … may change after validation". |
| Eq. 6: q̃ = m·q + W e | Fixed-length semantic part s·We/‖We‖ | Report, with the collapse evidence. |
| m_v drawn per occurrence (target, negative, each history item) | One draw per POI per batch | Small change in `TEMN.py`, or report. |
| One-hot variant over **tree nodes** (an unseen leaf still gets its parent's vector) | Leaf-only one-hot | Rebuild as a weighted multi-hot over leaf + parent. Without it, RQ3 is unfair to (f). |
| One-hot variant uses a taxonomy cut instead of k-means clusters | Not built | Build a second POI → group table. |
| k-means on **training** POIs' paths; held-out ones assigned to the nearest centroid | k-means on all 1,279 categories | Refit after the split. |
| T = 16 time slots | 48 | Decide, or report. |
| TEMN's training negatives (uniform) | ∝ popularity^0.5 | Report (evidence §6). |
| Full ranking | 100 sampled negatives, which is **the TEMN paper's own protocol** (Appendix A.2: 70/15/15 per user, "randomly sample 100 POIs that are not visited by the user"); the authors' released code used only 10 | **To build** (with the split). Full ranking is our proposal's choice (Krichene & Rendle 2020). |
| Leave-last-out warm targets; one cold target per user and pool | Per-user 70/15/15 development split | **To build** (split generator). |

---

## 8. What is left, and feasibility

### 8.1 Remaining work, in order

1. **Split generator (proposal §5.1)**:
   - 10 % random cold POIs, split into cold-val and cold-test pools;
   - about 20 held-out leaves (their parent stays in training) added to cold-test;
   - all cold check-ins removed from training;
   - leave-last-out warm val / test targets;
   - one cold target per user and pool.

   Retrain TLDA (both versions) on the new training check-ins.
2. **Full-ranking evaluation + bootstrap script**:
   - warm: all warm POIs outside H_u;
   - cold: all cold-test POIs;
   - mixed: the union.

   About 4 × 10⁷ scores per evaluation. Batch per user, and compute the POI table once per
   evaluation, not once per group as now. This also removes the 2.5× slowdown of semantic runs.
3. **Test-time rules**:
   - m_v = 0 for cold POIs (semantic models);
   - mean ID vector and mean ρ for cold POIs in model (a);
   - geography fallback (change 3): cold ρ_v = the mean of its cluster's warm POIs.
4. **One-hot variant (f)**: tree-node table, taxonomy-cut groups.
5. **Reference models**: category popularity, category preference + distance, content kNN on e_v.
6. **Experiments (M4)**:
   - δ (base, 5 seeds);
   - μ sweep {0, 0.1, 0.25, 0.5, 0.75, 1};
   - ladder (a)–(g) × 3 seeds;
   - RQ3 breakdown;
   - Tokyo rerun.
7. **Report.**

### 8.2 Compute estimate (from logged run times; NYC, CPU)

| | Measured |
|---|---|
| Base TEMN | ≈ 0.3 min per epoch → ≈ 25 min per run (early stopping at 60–80 epochs) |
| Semantic TEMN | ≈ 0.75 min per epoch → ≈ 46 min per run (the slowdown is mostly evaluation, see 8.1 step 2) |

| Experiment block | Runs | Rough CPU time |
|---|---|---|
| δ: base × 5 seeds (3 reused as model (a)) | 5 | ≈ 2 h |
| μ sweep (model (e), 1 seed) | 6 | ≈ 4–5 h |
| Ladder (b)–(f) × 3 seeds (+ (g) = μ 1 from the sweep) | ≈ 15 | ≈ 10–12 h |
| Tokyo (final models, 2.5× more check-ins) | ≈ 6–9 | ≈ 8–12 h |
| **Total** | | **≈ 25–30 h** of CPU, runnable overnight and on two machines |

Full ranking adds evaluation cost per run. It is estimated to be small once batched per user, but
this is not measured yet. The proposal's fallback if time runs short: shrink the μ grid to
{0, 0.25, 0.5, 1} before cutting seeds.

### 8.3 Risks

| Risk | Status / mitigation |
|---|---|
| TEMN does not beat popularity | Resolved on dev data (+0.055, CI excludes 0). Re-check on the new split. |
| The semantic part hurts warm accuracy (RQ2) | Seen and fixed (fixed length). The μ sweep will show the trade-off; warm gains so far. |
| Late training collapse of semantic runs | Caught by early stopping; diagnosis planned (one deterministic re-run). |
| Full-ranking cost | Batch per user; compute the POI table once per evaluation. |
| TLDA topics nearly one-hot | Limits change 2's effect; check more Gibbs sweeps. |
| Split generator and evaluation are on Leo's milestone | Align today on who builds what. |

---

## 9. Questions to ask the supervisor

1. **Fixed-length semantic part** (deviation from Eq. 6, justified by the collapse): acceptable as a
   reported design change?
2. **Late collapse / memory shortcut:** is relying on early stopping acceptable, or should we
   investigate or fix the authors' "negative reuses the positive's relation vector"? Fixing it would
   change TEMN itself.
3. **Evaluation protocol:** the TEMN paper ranks against 100 sampled negatives; our proposal promises
   full ranking. Our proposal: report **both** on the same split.
   - **Full ranking (main):** decides μ\*, the ladder and the RQ answers.
   - **Sampled-100 (secondary):** gives continuity with the paper's protocol and our development
     numbers, and shows whether the model order changes between protocols.

   Arguments for full ranking as the main protocol:
   - the paper's numbers are not comparable anyway (private data);
   - random negatives are mostly obscure POIs, which biases against the semantic model's effect on
     unpopular POIs;
   - sampling can change the model order (Krichene & Rendle 2020);
   - the cold setting is a full list of the cold pool anyway.

   Cost: lower, noisier absolute numbers, and a batched evaluation per user (~4 × 10⁷ scores).
   OK with the supervisor?
4. **Held-out leaves:** about 20 (proposal) or 10? Is the middle-third rule fine?
5. **Time slots:** keep 48, or move to the proposal's 16 (requires re-preprocessing and retraining
   TLDA)?
6. **Popularity-weighted training negatives:** keep (better, documented) or revert to the paper's
   uniform?
7. **Scope under time pressure:** is Tokyo optional? Is 3 seeds × full ladder the priority over the
   finer μ grid?

---

## 10. Likely questions: short answers

- **"Is your TEMN implementation correct?"** We ported it to TF2 with the graph unchanged, fixed 2
  bugs (clip axis, duplicate lookup) and added the paper's geography term that the released code
  left out of the score. Training is deterministic, and every change is a flag that reproduces the
  base rank for rank.
- **"Why only +0.055 over popularity?"** NYC is very sparse (63.5 % of venues have 1 user). TEMN
  wins clearly on 2–4-user POIs (+0.10) and loses on the 13 % most popular. The 100 sampled
  negatives also favour popularity, which full ranking will address.
- **"Is the semantic gain real?"** +0.015 on one seed, with a mechanism visible in the breakdown
  (doubles NDCG on 1-user POIs). It is claimed only after the δ / seeds step and full ranking.
- **"Why not just one-hot categories?"** That is RQ3, model (f). Embeddings should matter most for
  rare and unseen categories. The data shows that natural unseen categories are almost absent
  (0.07 %), so we hold out leaves on purpose.
- **"Why K = 50?"** It sits between 11 roots (too coarse) and 457 level-2 nodes (too fine). It
  gives median 268 POIs per cluster, tight clusters (cosine 0.62 within vs 0.29 between) that read
  as kinds of places. W·e_v (the main mechanism) does not use clusters, so K matters less than the
  embedding.
- **"Why leaf + parent and not the full path?"** With the full path, 39/50 clusters stay inside
  one taxonomy root, so the encoder would get credit for the taxonomy. Leaf only clusters by shared
  words. Leaf + parent gives meaningful cross-branch groups. The result is robust across k-means
  seeds.
- **"Does the TEMN paper use full ranking?"** No. It holds out the latest 15 % per user and ranks
  each test POI against 100 randomly sampled unvisited POIs (Appendix A.2), which is exactly our
  development protocol. Full ranking is our proposal's choice: sampled metrics can change the order
  of models (Krichene & Rendle 2020), and random negatives are mostly obscure POIs, which favours
  popularity. Under full ranking the held-out POI must make the top 10 of all ~30,000 candidates
  instead of beating 100 random ones, so absolute numbers will be much lower.
- **"With full ranking, don't users get candidate lists of different sizes?"** Hardly, within a
  setting. All users share one pool, and only their own visited POIs are removed. Scratch estimate
  with a 10 % cold draw:
  - warm lists 33,855–34,491 POIs (spread 1.8 %);
  - cold lists 1,883–1,916 (spread 1.7 %).

  Between settings the difference is large (warm ≈ 18× cold), so absolute values are compared only
  within a setting (proposal §5.2), and every model ranks the same list for the same user (paired
  comparison). Sampled-100 gives equal size but not equal difficulty: the 100 random negatives
  differ per user. Optional size-free extra: percentile rank.
- **"What was the clip bug?"** Per user, the history is 200 POIs × 50 dimensions. The authors'
  clip (`axes=1`) limited each *dimension across the 200 history POIs* to length 1, instead of each
  *POI's vector*. History vectors, and so the user vector, became ~10× smaller than the candidate
  vectors. Fixed with `axes=-1` (per POI).
- **"How long will the experiments take?"** About 25–30 CPU hours for the full NYC + Tokyo
  programme, from measured run times.
