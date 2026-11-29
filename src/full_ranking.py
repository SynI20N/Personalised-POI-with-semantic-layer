"""
Full ranking (proposal Section 5.2): every target is ranked against ALL candidates of its setting,
not against 100 sampled negatives.

Works on the split folder written by src/make_split.py. All its data files share col1 (the training
check-ins), so ONE trained model is scored on every setting. A setting is only a choice of
  - targets:    col2 of one data file, and
  - candidates: the POIs whose role in poi_roles.csv belongs to the setting,
minus every POI the user is known to have visited (col1 and col4, and the user's other targets).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

import src.process_TEMN_data as process_TEMN_data

# setting -> (data file with the targets in col2, POI roles that form the candidate pool)
SETTINGS = {
    "warm_val":   ("data_nyc_warm_val",   ["warm"]),
    "warm_test":  ("data_nyc_warm_test",  ["warm"]),
    "cold_val":   ("data_nyc_cold_val",   ["cold_val"]),
    "cold_test":  ("data_nyc_cold_test",  ["cold_test"]),
    "mixed_test": ("data_nyc_mixed_test", ["warm", "cold_test"]),   # warm and cold target each ranked in turn
}


def load_targets(split_dir, data_file):
    """user -> (target POIs from col2, POIs the user visited: col1 and col4). Users without a target are left out."""
    targets = {}
    for line in open(Path(split_dir) / data_file):
        columns = line.rstrip("\n").split("\t")
        target_pois = [item[0] for item in json.loads(columns[2])]
        if target_pois:
            visited = {item[0] for item in json.loads(columns[1])} | set(json.loads(columns[3]))
            targets[int(columns[0])] = (target_pois, visited)
    return targets


def candidate_pool(split_dir, roles):
    """All POIs whose role is one of `roles` (e.g. every warm POI)."""
    poi_roles = pd.read_csv(Path(split_dir) / "poi_roles.csv")
    return poi_roles.loc[poi_roles["role"].isin(roles), "poi_id"].to_numpy()


def rank_targets(sess, model, split_dir, setting, sampler, poi_xy, max_p_num):
    """
    0-based rank of every target of `setting` (0 = scored highest), in user order.

    One sess.run per user: the user's history is fed ONCE and all candidates at the same time; the
    graph broadcasts the single user vector p_u against every candidate (key, memory read, distance).
    sampler gives the history (user_visited) and the user centre; poi_xy = coordinates of ALL POIs.
    """
    data_file, roles = SETTINGS[setting]
    pool = candidate_pool(split_dir, roles)
    ranks = []
    for user, (target_pois, visited) in sorted(load_targets(split_dir, data_file).items()):
        # candidates: the pool minus everything the user is known to have visited, including all targets;
        # the targets are appended once, and each one competes against the same candidate list
        others = pool[~np.isin(pool, list(visited | set(target_pois)))]
        scored = np.concatenate([others, target_pois])
        history = list(sampler.user_visited[user])[:max_p_num]          # same history as in process_fun
        centre = sampler.user_center[user]
        distances = process_TEMN_data.get_dis(centre, [poi_xy[scored, 0], poi_xy[scored, 1]])
        scores = sess.run(model.predict_op, {
            model.user_input: [user],
            model.item_input: scored,
            model.L: [len(history)],
            model.all_items: [history + [0] * (max_p_num - len(history))],   # padded like process_all_items
            model.DIST: distances,
        })
        other_scores = scores[:len(others)]
        for target_score in scores[len(others):]:
            ranks.append(int((other_scores > target_score).sum()))   # candidates scored above the target
    return np.array(ranks)


def load_all_coordinates(split_dir):
    """Array with row = poi_id and columns (lon, lat), for every POI (poi2_xy_all)."""
    rows = [line.split("\t") for line in open(Path(split_dir) / "poi2_xy_all")]
    poi_xy = np.zeros((max(int(r[0]) for r in rows) + 1, 2))
    for poi, lon, lat in rows:
        poi_xy[int(poi)] = [float(lon), float(lat)]
    return poi_xy
