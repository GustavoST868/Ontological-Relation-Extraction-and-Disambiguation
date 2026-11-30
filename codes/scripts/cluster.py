# used libraries
import gc
import sys
from collections import defaultdict
from pathlib import Path

import numpy

# lets the stage run alone and still find the other scripts
sys.path.insert(0, str(Path(__file__).resolve().parent))

import config
import console
import embeddings
import local_models
import store
import tree


# finds the root of a set in the union-find, halving
# the path on the way so the next searches are faster
def find_root(parents, index):
    while parents[index] != index:
        parents[index] = parents[parents[index]]
        index = parents[index]
    return index


# joins the relations whose similarity reaches the threshold
# and returns the number of the group of each relation
def find_connected_components(similarities, threshold):
    matrix = numpy.asarray(similarities, dtype=numpy.float32)
    size = matrix.shape[0]
    parents = list(range(size))

    # joins each pair above the threshold, I only look at
    # the upper triangle because the matrix is symmetric
    rows, columns = numpy.nonzero(numpy.triu(matrix >= threshold, k=1))
    for left, right in zip(rows.tolist(), columns.tolist()):
        left_root = find_root(parents, left)
        right_root = find_root(parents, right)
        if left_root != right_root:
            parents[right_root] = left_root

    # numbers the groups in the order they appear
    numbers = {}
    result = []
    for index in range(size):
        root = find_root(parents, index)
        if root not in numbers:
            numbers[root] = len(numbers)
        result.append(numbers[root])
    return result


# groups the relations by semantic similarity and splits
# the groups with two or more from the isolated ones
def group_relations(found):
    local_models.free_gpu_for_embeddings()
    if not found:
        return {}, []

    # builds the similarity matrix with the embeddings
    embeddings.load_encoder()
    console.show_detail(f"Embedding {len(found)} relations with '{config.EMBEDDING_MODEL}' "
                        f"(fields: {', '.join(embeddings.COMPARED_FIELDS)}).")
    similarities = embeddings.build_similarity_matrix(found)

    # puts each relation in its group
    grouped = defaultdict(list)
    numbers = find_connected_components(similarities, config.SIMILARITY_THRESHOLD)
    for relation, cluster_id in zip(found, numbers):
        relation["cluster_id"] = cluster_id
        grouped[cluster_id].append(relation)

    # splits the real clusters from the isolated relations
    clusters = {}
    isolated = []
    for cluster_id, members in sorted(grouped.items()):
        if len(members) > 1:
            clusters[cluster_id] = members
        else:
            isolated.extend(members)

    # releases the encoder and the matrix
    embeddings.unload_encoder()
    del similarities
    gc.collect()
    local_models.free_gpu_for_embeddings()

    return clusters, isolated


# returns the names of the relations that have one
def names_of(members):
    names = []
    for relation in members:
        if "name" in relation:
            names.append(relation.get("name"))
    return names


# returns the size of the largest cluster
def largest_cluster_size(clusters):
    largest = 0
    for members in clusters.values():
        if len(members) > largest:
            largest = len(members)
    return largest


# runs the cluster stage and returns True or False
def run(options=None):
    # checks if the merge stage already ran
    if not config.MERGED_FILE.exists():
        console.show_error(f"{config.MERGED_FILE.name} not found — run the 'merge' stage first.")
        return False

    # loads the merged relations
    found = store.load_json(config.MERGED_FILE, [])
    if not found:
        console.show_error(f"{config.MERGED_FILE.name} is empty; there is nothing to group.")
        return False

    # removes the clusters and the progress of an older run
    store.clear_clusters()
    config.DISAMBIGUATE_PROGRESS_FILE.unlink(missing_ok=True)

    # groups the relations
    console.show_info(f"Grouping {len(found)} relation(s) by semantic similarity…")
    clusters, isolated = group_relations(found)

    tree.begin("cluster")
    tree.mark_clusters(found)

    # saves each cluster and the isolated relations
    for cluster_id, members in clusters.items():
        store.save_cluster(cluster_id, members)
    store.save_isolated(isolated)

    # saves only the names, to read the groups quickly
    names = {}
    for cluster_id, members in clusters.items():
        names[f"cluster_{cluster_id}"] = names_of(members)
    names["isolated"] = names_of(isolated)
    store.save_json(names, config.CLUSTER_NAMES_FILE)
    tree.record_layer(found, clusters=clusters, isolated=isolated)
    tree.finish()

    # shows the summary
    console.show_success("Clustering finished.")
    console.show_summary([
        ("Relations in", len(found)),
        ("Similarity threshold", f"{config.SIMILARITY_THRESHOLD:.0%}"),
        ("Clusters (2+ relations)", len(clusters)),
        ("Largest cluster", largest_cluster_size(clusters)),
        ("Isolated relations", len(isolated)),
        ("Saved to", f"{config.CLUSTERS_DIR.name}/ and {config.CLUSTER_NAMES_FILE.name}"),
    ])
    return True


if __name__ == "__main__":
    sys.exit(config.run_single_stage(run, "cluster"))
