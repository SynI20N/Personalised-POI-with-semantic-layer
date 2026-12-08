"""
Build the proposal's evaluation split (UC_proposal_revised.pdf, Section 5.1) for NYC, once.

    python src/make_split.py

Part 1: load the check-ins and choose the cold POIs (POIs that will never appear in training).
  - held-out leaves (RQ3 "unseen"): 20 leaf categories from the middle third by POI count whose
    parent keeps other POIs in training; ALL their POIs go to the cold-test pool (D22);
  - random cold POIs: 10 % of all POIs, half to cold-val and half to cold-test.
Part 2: the targets of each user, and the output files in data/processed/<city>/cold_split/.
"""


# The resulting split is a cold_pool: with val and test. 

# cold_pool_test contains the cold POIs but also 20 heald out leaves
# cold_pool_val contains the cold POIs but with all categories: 


# 1. load checkins
# 2. Choose 20 held out leaves: middle third by number of places (16-67), have a parent and be a leaf
# 3. Randomly sample 10% and make them cold: 5% val and 5% test
# Part 2: what to hide for each user

# 4. Targets per user: 
#   - cold val target: last cold-val poi visited
#   - cold test target: last cold-test poi visited
# 5. Warm targets: Remove all cold places from the history/training for a user. 
# 6. warm targets: poi also visited by another user-> take last POI visted
# 7. History = remaining warm places. 

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE_PATH = Path(__file__).resolve().parent.parent
if str(BASE_PATH) not in sys.path:
    sys.path.insert(0, str(BASE_PATH))
from src.construct_category_path import PROCESSED_DIR, load_category_taxonomy, load_checkins  # noqa: E402

CITY = "NYC"
SEED = 42
COLD_SHARE = 0.10        # proposal 5.1: 10 % of all POIs become cold
N_HELD_OUT_LEAVES = 20   # proposal 5.1: "about 20 leaf categories" (D22)
FERRY_FIX = {"4e51a0c0bd41d3446defbb2e": "4bf58dd8d48988d12d951735"}  # D19: old "Ferry" id -> "Boat or Ferry"

city_dir = PROCESSED_DIR / CITY.lower()
rng = np.random.default_rng(SEED)

# [SHOW_3]

# ---- 1. Check-ins, with the user and POI ids of preprocessing, so poi_semantic.npy etc. stay valid

checkins = load_checkins(CITY) 
print(f"raw check-ins: {len(checkins)}")
checkins = checkins.drop_duplicates(subset=["userId", "venueId", "utc_time"])  # same rule as preprocess.ipynb
user_map = pd.read_csv(city_dir / "user_map.csv")   # user_id <-> raw userId (users with >= 10 POIs)
poi_map = pd.read_csv(city_dir / "poi_map.csv")     # poi_id <-> venueId, categoryId, lat, lon
poi_map["categoryId"] = poi_map["categoryId"].replace(FERRY_FIX)
checkins = checkins.merge(user_map, on="userId", how="inner")          # inner: drops the 1 user with < 10 POIs
checkins = checkins.merge(poi_map[["venueId", "poi_id"]], on="venueId", how="inner")
print(f"after removing duplicates and short users: {len(checkins)} check-ins, "
      f"{checkins['user_id'].nunique()} users, {checkins['poi_id'].nunique()} POIs")

# ---- 2. Held-out leaves: whole categories that will never be seen in training (RQ3 "unseen")
category_path = load_category_taxonomy().set_index("category_id")["full_category_path"]
poi_path = poi_map["categoryId"].map(category_path)   # e.g. "Dining and Drinking > Bar > Sake Bar"
pois_per_category = poi_map.groupby("categoryId").size()
low, high = np.quantile(pois_per_category, [1 / 3, 2 / 3])   # NYC: bottom third <= 15 POIs, top third > 67


def is_under(path, node):
    # True for POIs whose category is `node` itself or lies below it in the tree
    return path.eq(node) | path.str.startswith(node + " > ")



# Parent must be on traiing set: RQ3 asks weher an unseen lead in a KNOWN part of the taxonomy.

def parent_keeps_pois(category, held_out_categories):
    # the parent must stay in training: some POI under the parent is NOT in a held-out category
    parent = category_path[category].rsplit(" > ", 1)[0]
    return (is_under(poi_path, parent) & ~poi_map["categoryId"].isin(held_out_categories)).any()


# candidates: middle third by POI count, has a parent (not a root), and is a leaf in NYC (no NYC POI
# below it), so that in the one-hot variant its own node is never trained through a child either

candidates = [c for c in pois_per_category.index
              if low < pois_per_category[c] <= high and " > " in category_path[c]
              and not poi_path.str.startswith(category_path[c] + " > ").any()]

held_out_leaves = []
for category in rng.permutation(candidates):   # random order, fixed by the seed
    trial = held_out_leaves + [category]
    if all(parent_keeps_pois(c, trial) for c in trial):   # re-check all: siblings can share a parent
        held_out_leaves = trial
    if len(held_out_leaves) == N_HELD_OUT_LEAVES:
        break
held_out_pois = set(poi_map.loc[poi_map["categoryId"].isin(held_out_leaves), "poi_id"])
print(f"\nheld-out leaves: {len(held_out_leaves)} of {len(candidates)} candidates "
      f"({low:.0f} < POIs per category <= {high:.0f}), {len(held_out_pois)} POIs:")
for category in held_out_leaves:
    print(f"  {pois_per_category[category]:3d} POIs  {category_path[category]}")

# We remove ALL POIs from training with the removed categoryID, must be leave, so parent does not get leak via child

# ---- 3. Random cold POIs: 10 % of ALL POIs, the first half cold-val, the second half cold-test
random_cold = rng.choice(poi_map["poi_id"].to_numpy(), size=round(COLD_SHARE * len(poi_map)), replace=False)
half = len(random_cold) // 2
cold_val_pool = set(random_cold[:half]) - held_out_pois    # a held-out leaf's POIs all go to cold-test
cold_test_pool = set(random_cold[half:]) | held_out_pois
print(f"\nrandom cold POIs: {len(random_cold)} ({COLD_SHARE:.0%} of {len(poi_map)}), "
      f"of which {len(set(random_cold) & held_out_pois)} fall in held-out leaves")
print(f"cold-val pool: {len(cold_val_pool)} POIs, cold-test pool: {len(cold_test_pool)} POIs "
      f"(incl. {len(held_out_pois)} held-out-leaf POIs), warm POIs: "
      f"{len(poi_map) - len(cold_val_pool) - len(cold_test_pool)}")

# ---- 4. Targets of each user (proposal 5.1, steps 2-4)
# each user's distinct POIs in order of first visit (same ordering as preprocess.ipynb)
first_visits = checkins.sort_values(["user_id", "utc_time", "poi_id"]).drop_duplicates(["user_id", "poi_id"])
sequences = first_visits.groupby("user_id")["poi_id"].apply(list)
cold_pois = cold_val_pool | cold_test_pool
# "visited by another user": distinct users per POI over the warm visits (cold visits are removed anyway)
users_per_poi = first_visits[~first_visits["poi_id"].isin(cold_pois)].groupby("poi_id")["user_id"].nunique()

targets = {}   # user -> {"warm_val", "warm_test", "cold_val", "cold_test"}: a poi_id or None
history = {}   # user -> H_u, the set of training POIs
for user, sequence in sequences.items():
    cold_val_visits = [p for p in sequence if p in cold_val_pool]
    cold_test_visits = [p for p in sequence if p in cold_test_pool]
    warm_sequence = [p for p in sequence if p not in cold_pois]       # step 2: cold POIs leave the sequence
    shared = [p for p in warm_sequence if users_per_poi[p] >= 2]       # POIs at least one other user visited
    targets[user] = {"warm_val": shared[-2] if len(shared) >= 2 else None,   # the shared POI before the test one
                     "warm_test": shared[-1] if shared else None,            # the last shared POI
                     "cold_val": cold_val_visits[-1] if cold_val_visits else None,   # step 4: last visit per pool
                     "cold_test": cold_test_visits[-1] if cold_test_visits else None}
    history[user] = set(warm_sequence) - {targets[user]["warm_val"], targets[user]["warm_test"]}

# ---- 5. Final pass: a warm target must keep n(v) >= 1 training users; other users' targets can take them all
n_train_users = pd.Series([p for pois in history.values() for p in pois]).value_counts()   # n(v), warm POIs only
for kind in ("warm_val", "warm_test"):
    dropped = [u for u in targets if targets[u][kind] is not None and n_train_users.get(targets[u][kind], 0) == 0]
    for user in dropped:
        targets[user][kind] = None
    print(f"{kind}: dropped {len(dropped)} targets whose POI has no training user left")
target_table = pd.DataFrame.from_dict(targets, orient="index").astype("Int64")
target_table.index.name = "user_id"
target_table["n_history"] = [len(history[u]) for u in target_table.index]
print(f"\nusers with a target: {target_table.drop(columns='n_history').notna().sum().to_dict()} of {len(targets)}")
print(f"training history per user: min {target_table['n_history'].min()}, median {target_table['n_history'].median():.0f}")
assert target_table["n_history"].min() >= 1, "a user without training POIs cannot be trained or ranked"

# ---- 6. Output files, in the format process_TEMN_data.py already reads (one line per user)
out_dir = city_dir / "cold_split"
out_dir.mkdir(exist_ok=True)
history_pairs = pd.DataFrame([(u, p) for u, pois in history.items() for p in pois], columns=["user_id", "poi_id"])
train_checkins = checkins.merge(history_pairs, on=["user_id", "poi_id"]).sort_values(["user_id", "utc_time"])
print(f"\ntraining check-ins: {len(train_checkins)} of {len(checkins)} (repeats included), "
      f"training POIs: {len(n_train_users)}")
col1 = train_checkins.groupby("user_id")[["poi_id", "slot"]].apply(
    lambda rows: [[int(p), int(s), 0] for p, s in zip(rows["poi_id"], rows["slot"])])   # TLDA reads this column
first_slot = first_visits.set_index(["user_id", "poi_id"])["slot"]   # slot of the first visit, as in the old col2
visited = sequences.apply(set)
for name, kinds in [("warm_val", ["warm_val"]), ("warm_test", ["warm_test"]), ("cold_val", ["cold_val"]),
                    ("cold_test", ["cold_test"]), ("mixed_test", ["warm_test", "cold_test"])]:
    with open(out_dir / f"data_{CITY.lower()}_{name}", "w") as f:
        for user in sequences.index:
            target_pois = [targets[user][k] for k in kinds if targets[user][k] is not None]
            col2 = [[int(p), int(first_slot[(user, p)]), 0] for p in target_pois]
            col4 = sorted(int(p) for p in visited[user] - history[user] - set(target_pois))  # visited: never a candidate
            f.write(f"{user}\t{json.dumps(col1[user])}\t{json.dumps(col2)}\t{json.dumps(col4)}\n")

coords = poi_map.set_index("poi_id")[["lon", "lat"]]
for file_name, poi_ids in [("poi2_xy", n_train_users.index), ("poi2_xy_all", poi_map["poi_id"])]:
    # poi2_xy = warm POIs only, so training negatives stay warm without a code change;
    # poi2_xy_all = every POI, because cold POIs also need a distance to the user
    with open(out_dir / file_name, "w") as f:
        for p in sorted(poi_ids):
            f.write(f"{p}\t{coords.at[p, 'lon']}\t{coords.at[p, 'lat']}\n")

roles = poi_map[["poi_id", "categoryId"]].copy()
roles["role"] = "unused"   # neither cold nor in any history (e.g. only visited by the dropped short user)
roles.loc[roles["poi_id"].isin(n_train_users.index), "role"] = "warm"
roles.loc[roles["poi_id"].isin(cold_val_pool), "role"] = "cold_val"
roles.loc[roles["poi_id"].isin(cold_test_pool), "role"] = "cold_test"
roles["held_out_leaf"] = roles["categoryId"].isin(held_out_leaves)
roles["n_train_users"] = roles["poi_id"].map(n_train_users).fillna(0).astype(int)
roles.to_csv(out_dir / "poi_roles.csv", index=False)
target_table.to_csv(out_dir / "targets.csv")
print(f"POI roles: {roles['role'].value_counts().to_dict()}")
print(f"saved to {out_dir}")

# ---- 7. Clusters for this split (proposal 4.1): k-means is fitted on the categories of TRAINING POIs only,
# so the held-out leaves cannot shape the clusters; every other category goes to its nearest centroid.
# Same settings as cluster_embeddings in path_to_embedding.py (D10, D11): unit-length vectors, K = 50,
# k-means++ with 20 restarts, seed 42.
from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize

categories = pd.read_parquet(PROCESSED_DIR / "category_embeddings.parquet")   # all 1,279 taxonomy categories
category_vectors = normalize(np.vstack(categories["embedding"].to_numpy()), norm="l2")
training_categories = set(roles.loc[roles["role"] == "warm", "categoryId"])
in_training = categories["category_id"].isin(training_categories).to_numpy()
kmeans = KMeans(n_clusters=50, init="k-means++", n_init=20, max_iter=300, tol=1e-4, random_state=SEED,
                algorithm="lloyd").fit(category_vectors[in_training])
categories["cluster"] = kmeans.predict(category_vectors)   # nearest centroid for every category
categories["in_training"] = in_training
categories.drop(columns="embedding").to_parquet(out_dir / "category_clusters_K50.parquet", index=False)

cluster_of_category = categories.set_index("category_id")["cluster"]
poi_cluster = np.zeros(poi_map["poi_id"].max() + 2, dtype=np.int64)   # same row count as the other POI tables
poi_cluster[poi_map["poi_id"]] = poi_map["categoryId"].map(cluster_of_category).to_numpy()
np.save(out_dir / "poi_cluster_K50.npy", poi_cluster)

train_pois_per_cluster = roles[roles["role"] == "warm"]["categoryId"].map(cluster_of_category).value_counts()
train_pois_per_cluster = train_pois_per_cluster.reindex(range(50), fill_value=0)
print(f"\nk-means fitted on {in_training.sum()} training categories (of {len(categories)}); "
      f"training POIs per cluster: min {train_pois_per_cluster.min()}, median {train_pois_per_cluster.median():.0f}, "
      f"max {train_pois_per_cluster.max()}, clusters with < 20: {(train_pois_per_cluster < 20).sum()}")
print("held-out leaves -> cluster: " + "; ".join(
    f"{category_path[c].rsplit(' > ', 1)[-1]} {cluster_of_category[c]}" for c in held_out_leaves))
with open(BASE_PATH / "reports" / "clusters_K50_cold_split.txt", "w", encoding="utf-8") as listing_file:
    for cluster_id, members in categories[categories["in_training"]].groupby("cluster"):
        listing_file.write(f"cluster {cluster_id} ({len(members)} training categories): "
                           + "; ".join(members["category_name"]) + "\n\n")
