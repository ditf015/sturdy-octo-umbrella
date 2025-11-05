import itertools
from collections import defaultdict, Counter
import numpy as np
import networkx as nx


def is_path_tree(G):
    n = G.number_of_nodes()
    degs = [d for _, d in G.degree()]
    if n == 1:
        return True
    if max(degs) > 2:
        return False
    leaves = sum(1 for d in degs if d == 1)
    return leaves == 2


def is_star_tree(G):
    n = G.number_of_nodes()
    degs = [d for _, d in G.degree()]
    return max(degs) == n - 1


def is_double_star_tree(G):
    # Two non-leaf nodes that are adjacent; all others are leaves
    degs = dict(G.degree())
    non_leaves = [v for v, d in degs.items() if d > 1]
    if len(non_leaves) != 2:
        return False
    u, v = non_leaves
    if not G.has_edge(u, v):
        return False
    # All others leaves
    for w, d in degs.items():
        if w not in (u, v) and d != 1:
            return False
    # Optionally enforce both centers degree >= 3 (classic double-star)
    # return degs[u] >= 3 and degs[v] >= 3
    return True


def is_spider_tree(G):
    # Exactly one vertex has degree >= 3
    degs = [d for _, d in G.degree()]
    return sum(1 for d in degs if d >= 3) == 1


def is_caterpillar_tree(G):
    # Remove leaves; remaining should be a path (possibly empty/single node)
    H = G.copy()
    changed = True
    while changed:
        changed = False
        to_remove = [v for v in H.nodes() if H.degree(v) == 1]
        if to_remove:
            H.remove_nodes_from(to_remove)
            changed = True
    if H.number_of_nodes() <= 2:
        return True
    # Check if H is a simple path
    degs = [d for _, d in H.degree()]
    if max(degs) > 2:
        return False
    leaves = sum(1 for d in degs if d == 1)
    return leaves == 2


def is_broom_tree(G):
    # There is a diameter path; all off-path leaves attach to one end only
    n = G.number_of_nodes()
    if n <= 2:
        return False
    lengths = dict(nx.all_pairs_shortest_path_length(G))
    u, v, dmax = None, None, -1
    nodes = list(G.nodes())
    for a in nodes:
        for b, d in lengths[a].items():
            if d > dmax:
                u, v, dmax = a, b, d
    if u is None:
        return False
    path = nx.shortest_path(G, u, v)
    path_set = set(path)
    off = [x for x in G.nodes() if x not in path_set]
    if not off:
        return False
    attach_to_u = all((G.has_edge(x, u) and G.degree(x) == 1) for x in off)
    attach_to_v = all((G.has_edge(x, v) and G.degree(x) == 1) for x in off)
    return attach_to_u or attach_to_v


def classify_tree(G):
    if is_star_tree(G):
        family = "star"
    elif is_path_tree(G):
        family = "path"
    elif is_double_star_tree(G):
        family = "double_star"
    elif is_spider_tree(G):
        family = "spider"
    elif is_broom_tree(G):
        family = "broom"
    elif is_caterpillar_tree(G):
        family = "caterpillar"
    else:
        family = "other"

    degs = [d for _, d in G.degree()]
    deg_counter = Counter(degs)
    num_leaves = deg_counter[1]
    diameter = nx.diameter(G)
    delta = max(degs)
    branching_nodes = sum(1 for d in degs if d >= 3)

    summary = {
        "family": family,
        "n": G.number_of_nodes(),
        "leaves": num_leaves,
        "diameter": diameter,
        "Delta": delta,
        "branching_nodes": branching_nodes,
        "degree_sequence": tuple(sorted(degs, reverse=True)),
    }
    return summary


def count_main_eigenvalues(G, tol=1e-9):
    # Adjacency matrix spectrum; lambda is main iff eigenspace not orthogonal to 1
    A = nx.to_numpy_array(G, dtype=float)
    w, Q = np.linalg.eigh(A)
    clusters = []
    for i, lam in enumerate(w):
        placed = False
        for c in clusters:
            if abs(lam - c["lambda"]) <= 1e-8:
                c["indices"].append(i)
                c["lambda"] = (c["lambda"] * c["count"] + lam) / (c["count"] + 1)
                c["count"] += 1
                placed = True
                break
        if not placed:
            clusters.append({"lambda": lam, "indices": [i], "count": 1})

    ones = np.ones(A.shape[0])
    main_count = 0
    for c in clusters:
        inds = c["indices"]
        overlap = np.sum((Q[:, inds].T @ ones) ** 2)
        if overlap > tol:
            main_count += 1
    return main_count


def generate_nonisomorphic_trees_upto(n_max=7):
    trees = []
    for n in range(1, n_max + 1):
        if n == 1:
            # Special case for n=1: create a single node graph
            G = nx.Graph()
            G.add_node(0)
            trees.append(G)
        else:
            for G in nx.generators.nonisomorphic_trees(n):
                G = nx.convert_node_labels_to_integers(G, label_attribute=None)
                trees.append(G)
    return trees


def main():
    trees = generate_nonisomorphic_trees_upto(7)
    buckets = defaultdict(list)

    for G in trees:
        info = classify_tree(G)
        key = (info["family"], info["n"])
        m = count_main_eigenvalues(G)
        record = {
            "n": info["n"],
            "family": info["family"],
            "leaves": info["leaves"],
            "diameter": info["diameter"],
            "Delta": info["Delta"],
            "branching_nodes": info["branching_nodes"],
            "degree_sequence": info["degree_sequence"],
            "main_eigs": m,
            "graph": G,
        }
        buckets[key].append(record)

    families_order = ["path", "star", "double_star", "spider", "broom", "caterpillar", "other"]
    for fam in families_order:
        for n in range(1, 8):
            key = (fam, n)
            if key not in buckets:
                continue
            arr = buckets[key]
            counts = Counter(r["main_eigs"] for r in arr)
            print(f"Family={fam:12s} n={n}  trees={len(arr)}  main-eigs distribution={dict(sorted(counts.items()))}")
            sample = arr[0]
            print(f"  sample: degseq={sample['degree_sequence']} leaves={sample['leaves']} diam={sample['diameter']} "
                  f"Delta={sample['Delta']} branching={sample['branching_nodes']} main_eigs={sample['main_eigs']}")

    interesting = [r for v in buckets.values() for r in v if r["main_eigs"] != 1]
    if interesting:
        print("\nInteresting examples (main_eigs != 1):")
        for r in interesting[:20]:
            print(f"  fam={r['family']}, n={r['n']}, degseq={r['degree_sequence']}, main_eigs={r['main_eigs']}")


if __name__ == "__main__":
    main()