"""
Compare two logged runs pair by pair, broken down by how popular the held-out POI is
(read-only; prints numbers for the report).

    python src/breakdown_by_popularity.py <reference_run_id> <compared_run_id> [ranks]
    e.g. python src/breakdown_by_popularity.py temn_20261126-173735 temn_20261126-191602

ranks (optional) chooses which ranks of the two runs are compared:
    metrics (default)     the run's main ranks: sampled-100 on its --data_file (e.g. warm-val)
    full:<setting>        full ranking (--eval full runs), setting = warm_test, cold_val, cold_test, mixed_test
    sampled:warm_test     sampled-100 on warm-test (--eval full runs)

Popularity of a POI = number of distinct users who visited it in training (column 1 of the data file).
Per bucket: number of pairs, NDCG@10 of both runs, the difference, and the share of pairs where the
compared run ranks the held-out POI higher / lower than the reference run.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

BASE_PATH = Path(__file__).resolve().parent.parent
POPULARITY_BUCKETS = [(0, 0, "0 (cold)"), (1, 1, "1"), (2, 4, "2-4"), (5, 19, "5-19"), (20, 10**9, "20+")]

parser = argparse.ArgumentParser()
parser.add_argument("reference_id")
parser.add_argument("compared_id")
parser.add_argument("ranks", nargs="?", default="metrics")   # metrics | full:<setting> | sampled:warm_test
parser.add_argument("--data_file", default=None,             # e.g. data_nyc_cold_test; overrides `ranks`
                    help="pick the setting by its data file instead of `ranks` (full ranking; warm_val = metrics)")
cli = parser.parse_args()
reference_id, compared_id, which_ranks = cli.reference_id, cli.compared_id, cli.ranks
sys.path.insert(0, str(BASE_PATH))
from src.full_ranking import SETTINGS  # noqa: E402  (setting -> data file of the split folder)
if cli.data_file is not None:
    # reverse lookup data file -> setting; warm_val is the run's main (sampled-100) ranks, the others are full ranking
    setting_by_data_file = {data_file: setting for setting, (data_file, _) in SETTINGS.items()}
    assert cli.data_file in setting_by_data_file, f"unknown data file, choose from {list(setting_by_data_file)}"
    setting = setting_by_data_file[cli.data_file]
    which_ranks = "metrics" if setting == "warm_val" else f"full:{setting}"
runs = {json.loads(line)["run_id"]: json.loads(line)
        for line in open(BASE_PATH / "results" / "runs.jsonl", encoding="utf-8") if line.strip()}
reference_run, compared_run = runs[reference_id], runs[compared_id]

# both runs must score the same groups (same data file and seed = same test negatives), or they are not paired
for setting in ("data_dir", "data_file", "seed"):
    assert reference_run["settings"][setting] == compared_run["settings"][setting], f"runs differ in {setting}"
data_dir = BASE_PATH / reference_run["settings"]["data_dir"]
if which_ranks == "metrics":
    data_file = reference_run["settings"]["data_file"]
    ranks_files = [run["ranks_file"] for run in (reference_run, compared_run)]
else:
    protocol, setting = which_ranks.split(":")   # e.g. "full:warm_test"
    data_file = SETTINGS[setting][0]
    ranks_files = [run["full_ranking" if protocol == "full" else "sampled"][setting]["ranks_file"]
                   for run in (reference_run, compared_run)]
data_lines = open(data_dir / data_file).read().splitlines()

# training popularity: column 1 holds each user's training check-ins; count each user once per POI
training_users_per_poi = Counter()
for line in data_lines:
    training_users_per_poi.update({checkin[0] for checkin in json.loads(line.split("\t")[1])})

# held-out targets in the order the ranks were written: file order, col2 order. Sampled-100 (process_fun) only
# evaluates POIs in poi2_xy (N7); full ranking (src/full_ranking.py) evaluates every target, cold ones included.
evaluated_pois = {int(line.split("\t")[0]) for line in open(data_dir / "poi2_xy")}
keep_all = which_ranks.startswith("full:")
held_out_pois = [checkin[0] for line in data_lines for checkin in json.loads(line.split("\t")[2])
                 if keep_all or checkin[0] in evaluated_pois]

reference_ranks, compared_ranks = (np.loadtxt(BASE_PATH / f.replace("\\", "/")) for f in ranks_files)
assert len(held_out_pois) == len(reference_ranks) == len(compared_ranks), "pairs do not line up"
poi_popularity = np.array([training_users_per_poi[poi] for poi in held_out_pois])


def ndcg_at_10(ranks):
    # one positive per group: 1 / log2(rank + 2) if it is in the top 10, else 0 (rank is 0-based)
    return np.where(ranks < 10, 1.0 / np.log2(ranks + 2), 0.0)


print(f"ranks: {which_ranks} ({data_file}); reference: {reference_id}, compared: {compared_id}")
print(f"{'training users':>14s} {'pairs':>6s} {'share':>6s} {'ref':>6s} {'comp':>6s} {'diff':>7s} "
      f"{'comp better':>11s} {'comp worse':>10s}")
for low, high, label in POPULARITY_BUCKETS + [(0, 10**9, "all")]:
    in_bucket = (poi_popularity >= low) & (poi_popularity <= high)
    if not in_bucket.any():
        continue   # e.g. no cold targets in a warm setting
    reference_ndcg = ndcg_at_10(reference_ranks[in_bucket]).mean()
    compared_ndcg = ndcg_at_10(compared_ranks[in_bucket]).mean()
    better = (compared_ranks[in_bucket] < reference_ranks[in_bucket]).mean()  # lower rank = held-out POI higher up
    worse = (compared_ranks[in_bucket] > reference_ranks[in_bucket]).mean()
    print(f"{label:>14s} {in_bucket.sum():6d} {in_bucket.mean():6.1%} {reference_ndcg:6.3f} {compared_ndcg:6.3f} "
          f"{compared_ndcg - reference_ndcg:+7.3f} {better:11.1%} {worse:10.1%}")
