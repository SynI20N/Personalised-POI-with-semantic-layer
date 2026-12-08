data/raw (TSMC2014 check-ins + Foursquare category table)
  │  preprocess.ipynb ............ users ≥ 10 POIs, ids, 48 time slots, per-user data files
  │  construct_category_path.py .. attach the category path to each check-in
  │  eda.py ...................... the data numbers on slides 2–3
  ▼
semantic layer
  │  path_to_embedding.py ........ MiniLM embeddings (0.7 leaf + 0.3 parent), k-means K=50, per-POI tables
  │  cluster_quality.py, k_means.py  cluster checks / taxonomy analysis
  ▼
split
  │  make_split.py ............... cold / warm / mixed split, held-out leaves, refit k-means
  ▼
topics
  │  main_tlda.py + TLDA.py ...... user topic mixtures θ (POI words, or cluster words with --word_map)
  ▼
training + evaluation
  │  main_TEMN.py ................ args, training loop, early stopping, evaluation, logging
  │    process_TEMN_data.py ...... data file → training tuples + sampled test groups; NegativeSampler
  │    TEMN.py (+ basemodel.py) .. the model graph: memory, TLDA link, geography, semantic part, loss
  │    full_ranking.py ........... rank each target against the whole candidate pool
  │    run_log.py ................ metrics + one line per run in results/runs.jsonl
  │  popularity_based.py ......... the popularity baseline on the same groups
  ▼
analysis
     breakdown_by_popularity.py .. compare two logged runs by POI popularity (slide numbers)



  TEMN.py:207: the method in one line (meaning vector, fixed length, masking).
TEMN.py:271–278: the shortcut and its fix. That's your key finding, and it's visible in 8 lines.
make_split.py:54–122: how cold and unseen places are created.
process_TEMN_data.py:154: popularity-weighted negatives.
path_to_embedding.py:79: category → vector.
main_TEMN.py:214–256: training loop, early stopping on validation. That answers "how are experiments run and checked".
