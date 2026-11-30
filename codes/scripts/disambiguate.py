# used libraries
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy

# lets the stage run alone and still find the other scripts
sys.path.insert(0, str(Path(__file__).resolve().parent))

import config
import console
import embeddings
import local_models
import prompts
import relations
import store
import tree


# how many relations of one type in a cluster are numbered in
# one request, more of them are read in batches of neighbours
# and the survivors are put in batches again
BATCH_SIZE = 10


# turns the number written in the prompt, which starts at 1,
# into a position of the batch, and returns None for anything
# that is not one of the numbers shown
def read_number(value, size):
    if isinstance(value, bool):
        return None
    try:
        position = int(str(value).strip()) - 1
    except (TypeError, ValueError):
        return None
    if 0 <= position < size:
        return position
    return None


# returns the positions the model listed as different relations,
# in order, or None when the answer is not a list or has none
# of the numbers shown, at least one relation of a batch always
# stays, so an empty list is no answer and the batch is kept
def read_selection(answer, size):
    if not isinstance(answer, list):
        return None

    kept = set()
    for value in answer:
        position = read_number(value, size)
        if position is not None:
            kept.add(position)

    if not kept:
        return None
    return sorted(kept)


# returns the candidate most similar to the place, and the
# smallest position when two of them are equally similar
def find_closest_place(place, candidates, similarities):
    closest = None
    for other in candidates:
        if closest is None:
            closest = other
            continue
        if (similarities[place, other], -other) > (similarities[place, closest], -closest):
            closest = other
    return closest


# asks the model which relations of the batch are different, those
# stay, every other one is discarded and folded in the tree under
# the kept relation closest to it, so it is still there
# returns the positions kept and the positions discarded
def select_in_batch(batch, similarities):
    answer = relations.ask_for_list(prompts.build_disambiguation_prompt(batch),
                                    kind="disambiguation")
    kept = read_selection(answer, len(batch))

    # an answer that cannot be read keeps the whole batch
    if kept is None:
        console.show_detail(f"The disambiguation answer for {len(batch)} relations could not "
                            "be read; keeping them all.")
        return list(range(len(batch))), []

    # folds each discarded relation under the closest kept one
    discarded = []
    for place in range(len(batch)):
        if place not in kept:
            discarded.append(place)

    for place in discarded:
        closest = find_closest_place(place, kept, similarities)
        tree.fold(batch[closest], batch[place])
        console.show_detail(f"Discarded '{batch[place].get('name')}' as the same as "
                            f"'{batch[closest].get('name')}'.")

    if discarded:
        tree.save()
    return kept, discarded


# puts the members of a group in a chain where each one is
# followed by the closest one not placed yet, so a batch cut
# from the chain has relations that look like each other
def order_by_neighbours(similarities):
    size = len(similarities)
    order = [0]
    left = set(range(1, size))
    while left:
        following = find_closest_place(order[-1], left, similarities)
        order.append(following)
        left.remove(following)
    return order


# cuts the chain in batches of at most BATCH_SIZE, as even as
# possible, so no relation is left alone in a batch when the
# chain is only a little longer than one batch
def cut_into_batches(places):
    count = math.ceil(len(places) / BATCH_SIZE)
    size = math.ceil(len(places) / count)

    batches = []
    for start in range(0, len(places), size):
        batches.append(places[start:start + size])
    return batches


# reduces the relations of one type in a cluster and returns
# the positions kept, the positions discarded and the requests
# a group that fits in one batch is one request, a larger one is
# chained by similarity, cut in batches of neighbours and read
# again until a round discards nothing, I did it this way because
# a round that discards something changes which relations end up
# side by side
def reduce_group(members, similarities):
    if len(members) > BATCH_SIZE:
        current = order_by_neighbours(similarities)
    else:
        current = list(range(len(members)))
    discarded = []
    requests = 0

    # loop over the rounds
    while len(current) > 1:
        survivors = []
        discarded_round = 0
        for places in cut_into_batches(current):
            # a batch with one relation has nothing to compare
            if len(places) == 1:
                survivors.extend(places)
                continue

            batch = []
            for place in places:
                batch.append(members[place])

            kept, dropped = select_in_batch(batch, similarities[numpy.ix_(places, places)])
            requests += 1

            # turns the positions of the batch into positions of the group
            for position in kept:
                survivors.append(places[position])
            for position in dropped:
                discarded.append(places[position])
            discarded_round += len(dropped)

        # stops after one batch or after a round that discarded nothing
        single_batch = len(current) <= BATCH_SIZE
        current = survivors
        if single_batch or not discarded_round:
            break

    return sorted(current), sorted(discarded), requests


# gathers the positions of the members by relation type,
# only relations of the same type are compared
def group_by_type(members):
    groups = defaultdict(list)
    for place, relation in enumerate(members):
        groups[relation.get("relation_type") or ""].append(place)
    return list(groups.values())


# checks if some type of the cluster has two relations or more
def needs_the_model(members):
    for places in group_by_type(members):
        if len(places) > 1:
            return True
    return False


# reduces each type of the cluster on its own and returns the
# positions kept, the positions discarded and the requests
# a type with only one relation keeps it
def reduce_cluster(members, similarities):
    kept = []
    discarded = []
    requests = 0

    for places in group_by_type(members):
        if len(places) == 1:
            kept.extend(places)
            continue

        group = []
        for place in places:
            group.append(members[place])

        group_kept, group_discarded, group_requests = reduce_group(
            group, similarities[numpy.ix_(places, places)])

        # turns the positions of the group into positions of the cluster
        for position in group_kept:
            kept.append(places[position])
        for position in group_discarded:
            discarded.append(places[position])
        requests += group_requests

    return sorted(kept), sorted(discarded), requests


# returns the size of each cluster, used to check the checkpoint
def count_cluster_sizes(clusters):
    sizes = {}
    for cluster_id, members in clusters.items():
        sizes[str(cluster_id)] = len(members)
    return sizes


# loads the checkpoint, starting over when it is broken,
# old or belongs to another clustering
def load_progress(clusters):
    path = config.DISAMBIGUATE_PROGRESS_FILE
    if not path.exists():
        return {}

    saved = store.load_json(path, None)
    if saved is None:
        console.show_detail(
            "The disambiguation checkpoint is unreadable; starting the stage over.")
        return {}

    # the clusters must be the same as the ones of the checkpoint
    sizes = count_cluster_sizes(clusters)
    if saved.get("threshold") != config.SIMILARITY_THRESHOLD or saved.get("sizes") != sizes:
        console.show_detail("The disambiguation checkpoint belongs to another clustering; "
                            "starting over.")
        return {}

    state = saved.get("clusters", {})
    if not isinstance(state, dict):
        console.show_detail("The disambiguation checkpoint is in an old format; starting over.")
        return {}

    # each cluster must have the three fields
    for entry in state.values():
        if not isinstance(entry, dict) or not {"kept", "discarded", "nodes"} <= set(entry):
            console.show_detail(
                "The disambiguation checkpoint is in an old format; starting over.")
            return {}

    return state


# saves the checkpoint, a failure only shows a message
# so the stage goes on
def save_progress(clusters, state):
    sizes = count_cluster_sizes(clusters)
    try:
        store.save_json_safely({
            "threshold": config.SIMILARITY_THRESHOLD,
            "sizes": sizes,
            "clusters": state,
        }, config.DISAMBIGUATE_PROGRESS_FILE)
    except OSError as error:
        console.show_detail(f"Could not write the disambiguation checkpoint ({error}); "
                            "the stage goes on.")


# computes the similarities of the clusters that go to the model
def build_similarities(clusters, state):
    # the embeddings choose the kept relation a discarded one is
    # folded under and chain a type too large for one batch, only
    # a type with two relations or more goes to the model, so only
    # its cluster needs them
    needing = {}
    for cluster_id, members in clusters.items():
        if str(cluster_id) not in state and needs_the_model(members):
            needing[cluster_id] = members

    similarities = {}
    if needing:
        local_models.free_gpu_for_embeddings()
        embeddings.load_encoder()
        for cluster_id, members in needing.items():
            similarities[cluster_id] = embeddings.build_similarity_matrix(members)
        embeddings.unload_encoder()
    return similarities


# reduces every cluster and returns the relations kept,
# the relations discarded and the lines of the summary
def reduce_clusters(clusters):
    state = load_progress(clusters)
    tree.begin("disambiguate", resuming=bool(state))

    if not clusters:
        return [], [], []

    similarities = build_similarities(clusters, state)

    total_before = 0
    for members in clusters.values():
        total_before += len(members)
    console.show_info(f"{total_before} relation(s) in {len(clusters)} cluster(s); inside each "
                      f"cluster the relations of one type go to the model in batches of at "
                      f"most {BATCH_SIZE}, and it lists those that denote different relations.")

    started_at = time.time()
    done = 0
    requests_total = 0
    reused = 0
    kept_relations = []
    discarded_relations = []

    # loop over the clusters
    for position, (cluster_id, members) in enumerate(clusters.items(), start=1):
        key = str(cluster_id)
        saved = state.get(key)

        # a finished cluster comes from the checkpoint, the tree already
        # has its folds, the members read back from the cluster file
        # only need the nodes those folds made
        if saved:
            for place, node in saved["nodes"].items():
                members[int(place)][tree.NODE_KEY] = node
            for place in saved["kept"]:
                kept_relations.append(members[place])
            for place in saved["discarded"]:
                discarded_relations.append(members[place])
            done += len(members)
            reused += 1
            continue

        console.update_status(
            step="Disambiguating",
            unit=f"cluster {position}/{len(clusters)} ({len(members)} relations)",
            relations=f"{done}/{total_before}",
            elapsed=console.format_elapsed_since(started_at),
            force=True,
        )

        # reduces the cluster
        kept, discarded, requests = reduce_cluster(members, similarities.get(cluster_id))
        for place in kept:
            kept_relations.append(members[place])
        for place in discarded:
            discarded_relations.append(members[place])
        requests_total += requests
        done += len(members)

        # saves the cluster in the checkpoint
        nodes = {}
        for place in kept + discarded:
            nodes[str(place)] = members[place].get(tree.NODE_KEY)
        state[key] = {
            "kept": kept,
            "discarded": discarded,
            "nodes": nodes,
        }
        save_progress(clusters, state)

    summary = [
        ("Relations in", total_before),
        ("Clusters processed", len(clusters)),
        ("Requests to the model", requests_total),
        ("Relations discarded (kept in the tree)", len(discarded_relations)),
    ]
    if reused:
        summary.append(("Clusters reused from the checkpoint", reused))

    return kept_relations, discarded_relations, summary


# runs the disambiguate stage and returns True or False
def run(options=None):
    clusters = store.load_clusters()
    isolated = store.load_isolated()

    # checks if the cluster stage already ran
    if not clusters and not isolated:
        console.show_error(f"No cluster found in {config.CLUSTERS_DIR} — run the 'cluster' "
                           "stage first.")
        return False

    relations.reset_counts()
    kept, discarded, summary = reduce_clusters(clusters)

    # the isolated relations pass without going to the model
    if isolated:
        kept.extend(isolated)
        summary.append(("Isolated relations passed through", len(isolated)))

    # saves the result and removes the checkpoint
    store.save_json(kept, config.DEDUPLICATED_FILE)
    tree.record_layer(kept, discarded=discarded)
    tree.finish()
    config.DISAMBIGUATE_PROGRESS_FILE.unlink(missing_ok=True)

    # shows the summary
    console.clear_status()
    console.show_success("Disambiguation finished.")
    console.show_summary([
        *summary,
        ("Relations out", len(kept)),
        *relations.build_counts_summary(),
        ("Saved to", config.DEDUPLICATED_FILE.name),
    ])
    return True


if __name__ == "__main__":
    sys.exit(config.run_single_stage(run, "disambiguate"))
