# There are 1279 category embeddings, each represents a foursqaure category path. Since its a cetegory tree
# We cna shoose k based on the number of nodes in layer n, st, n controls the
# granularity of the clusters
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

BASE_PATH = Path(__file__).resolve().parent.parent
PARQUET_PATH = BASE_PATH / "data" / "raw" / "categories_000000.parquet"
# PARQUET_PATH = BASE_PATH / "data" / "category_embeddings.parquet"
OUTPUT_HTML_PATH = BASE_PATH / "foursquare_taxonomy.html"

pd.set_option("display.max_columns", None)
pd.set_option("display.max_rows", None)
pd.set_option("display.width", None)
# Optional: Prevent long strings inside individual cells from being cut off
pd.set_option("display.max_colwidth", None)

df = pd.read_parquet(PARQUET_PATH)
print(df.head())

# Store the hierarchy
nodes = {}
children = defaultdict(set)

for _, row in df.iterrows():
    parent_id = ""

    for level in range(1, 7):
        category_id = row.get(f"level{level}_category_id")
        category_name = row.get(f"level{level}_category_name")

        if pd.isna(category_id) or pd.isna(category_name):
            break

        category_id = str(category_id)

        nodes[category_id] = {
            "id": category_id,
            "label": str(category_name),
            "depth": level,
            "parent": parent_id,
        }

        children[parent_id].add(category_id)
        parent_id = category_id

# Find terminal categories
leaves = {node_id for node_id in nodes if not children[node_id]}


# Count descendant leaves for each node
def count_leaves(node_id):
    if node_id in leaves:
        return 1

    return sum(count_leaves(child) for child in children[node_id])


for node_id, node in nodes.items():
    node["leaf_count"] = count_leaves(node_id)

# Count nodes per layer
layer_counts = pd.DataFrame(nodes.values()).groupby("depth").size()

print("Nodes per layer:")
print(layer_counts)

print(f"\nTotal categories: {len(nodes)}")
print(f"Terminal categories: {len(leaves)}")

for depth in range(1, 6):
    parents = defaultdict(set)

    for node_id, node in nodes.items():
        if node["depth"] == depth + 1:
            parents[node["parent"]].add(node_id)

    counts = [len(v) for v in parents.values()]

    if counts:
        print(f"\nDepth {depth} -> {depth + 1}")
        print(f"Parents: {len(counts)}")
        print(f"Mean children: {np.mean(counts):.1f}")
        print(f"Median children: {np.median(counts):.1f}")
        print(f"Max children: {max(counts)}")

plot_data = pd.DataFrame(nodes.values())

fig = go.Figure(
    go.Icicle(
        ids=plot_data["id"],
        labels=plot_data["label"],
        parents=plot_data["parent"],
        values=plot_data["leaf_count"],
        branchvalues="total",
        customdata=plot_data[["depth", "leaf_count"]],
        hovertemplate=(
            "<b>%{label}</b><br>"
            "Depth: %{customdata[0]}<br>"
            "Descendant leaves: %{customdata[1]}"
            "<extra></extra>"
        ),
        tiling=dict(orientation="v"),
        maxdepth=3,
    )
)

fig.update_layout(
    title="Foursquare Category Taxonomy",
    margin=dict(t=60, l=10, r=10, b=10),
    height=850,
)

fig.show()

# Save as standalone interactive HTML
fig.write_html(str(OUTPUT_HTML_PATH))