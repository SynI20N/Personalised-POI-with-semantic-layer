# Project presentation: outline (Group 22, Semantic TEMN)

Talk of about 13 minutes, 12 slides, then questions, code walk-through and a terminal demo.

Every number comes from `reports/STATUS_AND_NEXT_STEPS.md` (finding / section given in brackets).
Numbers marked *prelim.* are one seed, or come from a scratch script: say so if you show them.

**Story in one sentence:** TEMN cannot score a POI nobody has visited; we give every POI a vector
built from what kind of place it is. On the way we found three things in TEMN, each with evidence:
the authors' bugs, a takeover problem and a training shortcut.

Suggested speakers (adjust): Leo on slides 2–3 and 9 (data, split, evaluation: his milestone M1);
Ruben on 4–8 and 10. Either can take 1, 11 and 12.

---

## Slides

### 1. Title (15 s)
Semantic TEMN: recommending places nobody has visited yet. Group 22, names, course.

### 2. The problem (75 s)
- On screen:
  - NYC Foursquare: 227k check-ins, 1,083 users, 38,333 POIs (EDA §3.1);
  - **63.5 % of POIs have a single user; 43.3 % a single check-in** (EDA §3.2).
- Say: TEMN learns **one vector per POI id**. A POI without training check-ins keeps its random
  vector, so its score is noise plus distance. New places are the normal case, not an edge case.
- Visual: a long-tail histogram (check-ins per POI, log scale), or just the two big numbers.

### 3. Goal and research questions (45 s)
- Goal (proposal Eq. 4): maximise cold accuracy, subject to warm accuracy ≥ TEMN − δ.
- **RQ1:** how well can Semantic TEMN rank POIs with no training check-ins, against TEMN and simpler
  category models?
- **RQ2:** does it match TEMN on known POIs? What does cold accuracy cost in warm accuracy (μ)?
- **RQ3:** do pretrained name embeddings help beyond a one-hot of the same category tree, especially
  for rare and unseen categories?

### 4. TEMN in one slide (75 s)
- Diagram: user vector p_u (mean of history POI vectors) → key p_u ⊙ q_v → attention over 10
  memory slots → relation r_uv → score −‖q_v − (p_u + r_uv)‖.
- Two side modules:
  - TLDA topics regularise p_u;
  - geography: ρ · distance.
- Final score s_mem + η·s_geo, trained with a hinge loss (one positive, one negative).
- Say: keep it intuitive. "Where does user + relation land? Close to the POI = good."
  Slide 8 needs this picture.

### 5. Semantic TEMN (90 s)
- Visual: proposal Figure 1.
- On screen:
  - category path (e.g. Food → Mexican → Taco) → frozen MiniLM, **leaf + parent** (0.7 / 0.3)
    → e_v;
  - **q̃_v = m_v·q_v + s·W e_v / ‖W e_v‖**: ID vector plus a meaning vector of fixed length;
  - **ID masking μ:** drop q_v in training, so the model learns to rank from meaning alone, as for a
    cold POI;
  - **semantic TLDA:** topic words = 50 k-means clusters of categories, not POI ids;
  - geography fallback for cold POIs (planned).
- Say: same code base; every change is a flag; all flags off reproduces base TEMN rank for rank.

### 6. Reproducing TEMN: what we had to fix (75 s)
- On screen (§8, D2, C5):

  | Issue in the authors' code | Effect |
  |---|---|
  | Geography trained but **never used in the score** | Paper's Eq. 19 not implemented |
  | Clip on the wrong axis (`axes=1`) | History vectors ~10× too small |
  | Positive looked up again, unclipped | Positives and negatives treated differently |
  | Fixed 10 epochs | Loss still falling at 30 → early stopping |

- Result on the development split (sampled-100, the paper's protocol):
  - popularity 0.303;
  - TEMN with the paper's hyperparameters 0.342;
  - our frozen TEMN **0.358** (CI vs popularity [+0.048, +0.063]).
- Training is deterministic: two runs give identical ranks.

### 7. Finding: the meaning vector takes over (75 s)
- On screen (finding 12, D20):

  | Semantic part | NDCG@10 (dev val) |
  |---|---|
  | W e_v, unlimited | 0.244 |
  | 0.1 · W e_v (still grows) | 0.330 |
  | **0.3 · W e_v / ‖W e_v‖ (fixed length)** | **0.374** (base 0.358) |

- Evidence:
  - meaning part length 1.53 vs ID part 0.40;
  - POIs of the same category had cosine 0.94, so the model ranked by category only.
- Say: the shared W learns faster than thousands of per-POI vectors, and the hinge is satisfied by
  category alone. Fixed length = a deviation from proposal Eq. 6, reported.

### 8. Finding: a training shortcut in TEMN's memory (105 s)
- Two boxes:
  - **Training:** target = p_u + r(**positive**); both positive and negative are measured from it.
  - **Test:** each candidate builds its own target p_u + r(candidate).
- Say: r is computed from the positive, so in training the target "knows" the answer. The model
  can learn to echo: put the target onto whatever POI built it. That wins every training pair
  without using the user. At test every candidate is pushed onto itself, so the ranking breaks.
- Fix (C26, `--neg_own_memory 1`): the negative builds its own target, as at test.
- Evidence (finding 15, same split, same seed). **Figure: the two validation curves:**

  | Epoch | 45 | 50 | 55 | 60 |
  |---|---|---|---|---|
  | authors' design | **0.4073** | 0.3983 | 0.3713 | 0.3112 |
  | own memory read | **0.4061** | 0.4001 | 0.4041 | 0.4050 |

- Say: same peak, no collapse. The curves are identical until attention becomes selective, which is
  when the shortcut appears. *One seed; adoption for all models is still open.*

### 9. Evaluation design (75 s)
- On screen: the split (proposal §5.1, `src/make_split.py`, §15):

  | | |
  |---|---|
  | Cold POIs | 10 % at random → cold-val 1,877 / cold-test 2,742 |
  | Unseen categories (RQ3) | 20 whole leaf categories held out (868 POIs), e.g. Taco Restaurant, Jazz and Blues Venue, Beach |
  | Warm targets | leave-last-out: last POI shared with another user = test, previous = val |
  | Training | all check-ins at cold POIs removed (198k of 226k check-ins kept) |
  | Settings | warm, cold, mixed; ~1,050–1,080 users each |

- Protocol:
  - **full ranking** (all ~33,600 warm POIs) as the main protocol;
  - **sampled-100** (the TEMN paper's protocol) for continuity;
  - early stopping on sampled warm-val.
- Say: full ranking is much harder, so its absolute numbers are small (random HR@10 = 0.0003).

### 10. First results on the new split (90 s)
- Main table (finding 15, one seed):

  | NDCG@10 | base TEMN | Semantic TEMN (b) |
  |---|---|---|
  | warm-val, sampled-100 | 0.386 | **0.407** |
  | warm-test, sampled-100 | 0.375 | **0.398** |
  | warm-test, full ranking | 0.028 | 0.029 |
  | cold-test, full ranking *(prelim., no cold rules yet)* | 0.015 | 0.018 |

- **Figure: gain by POI popularity** (warm-test, sampled-100):

  | Training users of the POI | 1 | 2–4 | 5–19 | 20+ |
  |---|---|---|---|---|
  | base | 0.119 | 0.147 | 0.479 | 0.907 |
  | semantic | **0.177** | **0.192** | 0.476 | 0.900 |

- Say: the gain sits exactly on rarely visited POIs, where ID vectors are weakest, at almost no cost
  on popular ones. Same pattern as on the development split. Under full ranking, only very popular
  POIs reach the top 10 for either model; that is the open challenge.

### 11. What is left (45 s)
1. Cold test-time rules (m_v = 0, mean ID vector for TEMN) and the geography fallback → RQ1.
2. Decide on the shortcut fix for all models.
3. Noise level δ from 5 base seeds; μ sweep → RQ2 trade-off.
4. One-hot variant and reference models (category popularity, category preference + distance,
   content kNN) → RQ1, RQ3.
5. Ladder (a)–(f) × 3 seeds, bootstrap CIs, RQ3 breakdown frequent / rare / unseen; Tokyo if time.

Compute: ~25–30 CPU hours, measured.

### 12. Take-aways (15 s)
- A meaning vector helps exactly on rarely visited POIs (+0.06 on 1-user POIs).
- Two problems found and fixed: takeover (fixed length) and the training shortcut (own memory read).
- The evaluation pipeline for cold / warm / mixed is in place; the RQ experiments are next.

---

## Demo (terminal)

Test every command once beforehand, and time it.

1. **Logged results, instant:**
   `python src/breakdown_by_popularity.py temn_20261128-134529 temn_20261128-141722 sampled:warm_test`
2. **Short training run, base:**
   `python src/main_TEMN.py --data_dir data/processed/nyc/cold_split --data_file data_nyc_warm_val --max_epochs 2 --eval_every 1`
3. **The same, semantic:** add `--sem_file ../poi_semantic.npy --scaling_sem 0.3` (and
   `--neg_own_memory 1` to show the fix).
   - **The default `scaling_sem` is still 0.1**: without the flag, the run differs from the
     reported ones.
4. **Demo runs are appended to `results/runs.jsonl`.** Delete those lines afterwards, or keep them
   and say they are demo runs.

**Code walk-through: where to point:**
- `src/make_split.py`: steps 1–7 (load, held-out leaves, cold pools, targets, final pass, write,
  k-means refit).
- `src/process_TEMN_data.py` `process_fun`:
  - col1 → training examples and user histories;
  - col2 → targets;
  - col4 → excluded.
- `src/TEMN.py`:
  - the "[CHANGED C23]" block (meaning vector, ID masking);
  - "Key-value memory read" and "[CHANGED C26]" (the shortcut fix);
  - `predict_op` (score = memory + η · geography).
- `src/full_ranking.py` `rank_targets`: one history per user, scored against the whole candidate
  pool.

## Likely questions: short answers

- **"Is +0.02 real?"** One seed. The noise level δ (5 seeds) is the next experiment. The mechanism
  is consistent: the same per-popularity pattern appears on two different splits.
- **"Where are the cold results?"** The pipeline scores cold targets already. The cold test-time
  rules are not in yet, so today's cold numbers still use untrained random ID vectors. RQ1 numbers
  come next.
- **"Why are full-ranking numbers so low?"** The target must beat ~33,600 POIs, not 100. Random gives
  HR@10 0.0003. Popularity, base and semantic are all around NDCG@10 0.027–0.029 on warm-test
  (popularity from a scratch script).
- **"Does the paper use full ranking?"** No: 100 sampled unvisited POIs per test POI (Appendix A.2).
  We report both. Sampled metrics can change the order of models (Krichene & Rendle 2020).
- **"Isn't fixed length just another hyperparameter?"** Yes, s = 0.3. It is the length the scaled
  run reached at its best epoch, not a grid search. It is reported as a deviation.
- **"Why not fix the shortcut in base TEMN too?"** If we adopt it, it applies to every model. One
  base run with it comes first. Base never collapsed, so it should be unaffected.
- **"Why leaf + parent, not the full path?"** With the full path, 39 of 50 clusters stay inside one
  taxonomy root: the encoder would get credit for the taxonomy.
- **"Why K = 50?"** Between 11 roots (too coarse) and ~450 level-2 nodes (too fine). Clusters read
  as kinds of places; the main mechanism, W e_v, does not use clusters.
- **"Why hold out whole categories?"** Naturally unseen categories are 0.07 % of test pairs, so
  RQ3's "unseen" bucket has to be created on purpose.
- **"Is TEMN time-aware?"** Only through the TLDA topic loss in training. The score has no query
  time.

## Before the presentation (checklist)

- [ ] Commit and tag the presented code (`make_split.py`, `full_ranking.py`, C25, C26 are
      uncommitted).
- [ ] Decide: set the `scaling_sem` default to 0.3 (one value), or always pass the flag.
- [ ] Figures:
  - the shortcut curves (slide 8);
  - gain by popularity (slide 10);
  - the long tail (slide 2);
  - proposal Figure 1 (slide 5).
- [ ] Time each demo command.
- [ ] Rehearse once with a timer (target 13 min).
