# used libraries
import time

import config
import console
import store


# key of the node id inside a relation
NODE_KEY = "tree_node"

# key of the children of a node, the relations it came from
BEFORE_KEY = "before"

# fields of the relation copied to its node
SHOWN_FIELDS = ("name", "description", "definition", "aristotelian_definition", "relation_type",
                "usage_example", "rationale")
LAYER_FIELD = "merge_layer"
ORIGIN_FIELDS = ("source_pdf", "source_page", "paragraph_index", "query_text", "evidence",
                 "snippet_reading")
RAW_INDEX_KEY = "raw_index"

# how a node was born
ACTION_EXTRACTED = "extracted"
ACTION_ENTERED = "entered"
ACTION_MERGED = "merged"
ACTION_FOLDED = "folded"

# state of the tree
nodes = {}
parents = {}

# the set each stage left, as node ids: R0 after extract, R1
# after merge, the clusters K, R2 after disambiguate, R3 after
# merge_global and the verdicts of verify
layers = {}
next_identifier = 0
current_stage = None
finished = False


# empties the tree
def reset():
    global nodes, parents, layers, next_identifier
    nodes = {}
    parents = {}
    layers = {}
    next_identifier = 0


# builds a node with the fields of the relation and its children
def build_node(identifier, stage, action, relation, before):
    node = {"id": identifier, "stage": stage, "action": action}

    for field in SHOWN_FIELDS:
        node[field] = relation.get(field) or ""
    if relation.get(LAYER_FIELD) is not None:
        node[LAYER_FIELD] = relation[LAYER_FIELD]

    # a merged node keeps the one chunk chosen for it,
    # as an occurrence keeps its own
    for field in ORIGIN_FIELDS:
        if relation.get(field) is not None:
            node[field] = relation[field]

    node[BEFORE_KEY] = list(before)
    return node


# adds a node to the tree and returns its id
def add_node(relation, action, before=()):
    global next_identifier

    identifier = next_identifier
    next_identifier += 1

    nodes[identifier] = build_node(identifier, current_stage, action, relation, before)
    for child in before:
        parents[child] = identifier
    return identifier


# removes the node and every node above it, since a parent
# without one of its children no longer describes a merge
def drop_node(identifier):
    node = nodes.pop(identifier, None)
    if node is None:
        return

    # frees the children
    for child in node[BEFORE_KEY]:
        if parents.get(child) == identifier:
            del parents[child]

    # removes the parent too
    parent = parents.pop(identifier, None)
    if parent is not None:
        drop_node(parent)


# returns the node of the relation, adding one when it has none
def find_node(relation):
    known = relation.get(NODE_KEY)
    if known in nodes:
        return known

    relation[NODE_KEY] = add_node(relation, ACTION_ENTERED)
    return relation[NODE_KEY]


# puts back a saved node and its children and returns its id
def take_node(nested):
    node = {}
    for key, value in nested.items():
        if key != BEFORE_KEY:
            node[key] = value
    node[BEFORE_KEY] = []

    for child in nested.get(BEFORE_KEY) or []:
        taken = take_node(child)
        node[BEFORE_KEY].append(taken)
        parents[taken] = node["id"]

    nodes[node["id"]] = node
    return node["id"]


# loads the tree saved on disk, starting over when it is broken
def load():
    global next_identifier, layers

    reset()
    saved = store.load_json(config.TREE_FILE, None)
    if not isinstance(saved, dict) or not isinstance(saved.get("names"), dict):
        return

    # I used try because a tree cut in half should not stop the stage
    try:
        for roots in saved["names"].values():
            for root in roots:
                take_node(root)
    except (AttributeError, KeyError, TypeError, RecursionError):
        console.show_detail(f"{config.TREE_FILE.name} is unreadable; the tree starts over.")
        reset()
        return

    # the next id comes after the highest one
    next_identifier = max(nodes, default=-1) + 1

    # keeps only the sets of known stages
    saved_layers = saved.get("layers")
    if isinstance(saved_layers, dict):
        layers = {}
        for stage, layer in saved_layers.items():
            if stage in config.STAGE_KEYS and isinstance(layer, dict):
                layers[stage] = layer


# starts a new tree with one leaf for each extracted relation
def plant(found):
    global current_stage

    reset()
    current_stage = config.STAGE_KEYS[0]

    identifiers = []
    for position, relation in enumerate(found):
        relation[NODE_KEY] = add_node(relation, ACTION_EXTRACTED)
        nodes[relation[NODE_KEY]][RAW_INDEX_KEY] = position
        identifiers.append(relation[NODE_KEY])
    layers[current_stage] = {"ids": identifiers}


# starts a stage, removing what this stage and the later ones
# left in an older run, when resuming the stage keeps its own
def begin(stage, resuming=False):
    global current_stage, finished

    if not nodes:
        load()

    # stages whose nodes are removed
    position = config.STAGE_KEYS.index(stage)
    if resuming:
        position += 1
    stale = set(config.STAGE_KEYS[position:])

    # I collect the ids first because drop_node changes the dictionary
    old_identifiers = []
    for identifier, node in nodes.items():
        if node["stage"] in stale:
            old_identifiers.append(identifier)

    for identifier in old_identifiers:
        drop_node(identifier)
    for key in stale:
        layers.pop(key, None)

    current_stage = stage
    finished = False
    save()


# marks the stage as finished and saves the tree
def finish():
    global finished

    finished = True
    save()


# adds the node of a result made from the sources, which become its children
def record(result, sources, action=ACTION_MERGED):
    if current_stage is None:
        return None

    # a source that already had a parent leaves it
    before = []
    for source in sources:
        identifier = find_node(source)
        drop_node(parents.get(identifier))
        before.append(identifier)

    result[NODE_KEY] = add_node(result, action, before)
    return result[NODE_KEY]


# puts the duplicate under the kept relation, a relation folded
# again in the same stage gets one more child instead of a new node
def fold(kept, duplicate):
    if current_stage is None:
        return None

    # the first fold creates the node
    node = nodes.get(kept.get(NODE_KEY))
    if node is None or node["action"] != ACTION_FOLDED or node["stage"] != current_stage:
        return record(kept, [kept, duplicate], ACTION_FOLDED)

    # adds the duplicate as one more child
    identifier = find_node(duplicate)
    drop_node(parents.get(identifier))
    node[BEFORE_KEY].append(identifier)
    parents[identifier] = node["id"]

    # updates the fields with the kept relation
    for field in SHOWN_FIELDS:
        node[field] = kept.get(field) or ""
    for field in ORIGIN_FIELDS:
        node.pop(field, None)
        if kept.get(field) is not None:
            node[field] = kept[field]
    return node["id"]


# counts the leaves below the node of the relation
def count_occurrences(relation):
    node = nodes.get(relation.get(NODE_KEY))
    if node is None:
        return 1

    # I used a stack instead of recursion because a tree
    # with many merges gets deep
    total = 0
    waiting = [node]
    while waiting:
        current = waiting.pop()
        if current[BEFORE_KEY]:
            for child in current[BEFORE_KEY]:
                if child in nodes:
                    waiting.append(nodes[child])
        else:
            total += 1
    return max(total, 1)


# writes the cluster of each relation in its node
def mark_clusters(found):
    if current_stage is None:
        return

    for relation in found:
        nodes[find_node(relation)]["cluster_id"] = relation.get("cluster_id")


# returns the node ids of the relations
def find_nodes(found):
    identifiers = []
    for relation in found:
        identifiers.append(find_node(relation))
    return identifiers


# writes down the set the running stage leaves: the ids of its
# relations and of any named part of it, like the clusters,
# the isolated, the discarded and the rejected relations
def record_layer(found, **groups):
    if current_stage is None:
        return

    layer = {"ids": find_nodes(found)}
    for key, members in groups.items():
        # the clusters come as a dictionary of groups
        if isinstance(members, dict):
            layer[key] = {}
            for name, group in members.items():
                layer[key][str(name)] = find_nodes(group)
        else:
            layer[key] = find_nodes(members)
    layers[current_stage] = layer
    save()


# writes the verdict of a stage in the node, without adding a node
def annotate(relation, key, value):
    if current_stage is None:
        return
    nodes[find_node(relation)][key] = value


# builds the node with its children inside it
def build_nested(identifier):
    node = dict(nodes[identifier])

    children = []
    for child in node[BEFORE_KEY]:
        children.append(build_nested(child))
    node[BEFORE_KEY] = children
    return node


# builds the document saved on disk, with the roots grouped by name
def build_document():
    names = {}
    relations = 0
    occurrences = 0

    for identifier, node in nodes.items():
        # a node without children is an occurrence
        if not node[BEFORE_KEY]:
            occurrences += 1

        # a node with a parent is inside another one
        if identifier in parents:
            continue
        relations += 1
        names.setdefault(node["name"], []).append(build_nested(identifier))

    return {
        "stage": current_stage,
        "finished": finished,
        "updated_at": time.time(),
        "occurrences": occurrences,
        "relations": relations,
        "layers": layers,
        "names": dict(sorted(names.items())),
    }


# builds a document where each extracted relation is a root
def build_document_of_occurrences(found):
    stage = config.STAGE_KEYS[0]
    names = {}

    identifiers = []
    occurrences = 0
    for position, relation in enumerate(found):
        if isinstance(relation, dict):
            node = build_node(position, stage, ACTION_EXTRACTED, relation, ())
            node[RAW_INDEX_KEY] = position
            names.setdefault(node["name"], []).append(node)
            identifiers.append(position)
            occurrences += 1

    return {
        "stage": stage,
        "finished": False,
        "occurrences": occurrences,
        "relations": occurrences,
        "layers": {stage: {"ids": identifiers}},
        "names": dict(sorted(names.items())),
    }


# saves the tree, a failure only shows a message so the stage goes on
def save():
    if current_stage is None:
        return

    try:
        store.save_json_safely(build_document(), config.TREE_FILE)
    except (OSError, RecursionError) as error:
        console.show_detail(f"Could not write {config.TREE_FILE.name} ({error}); "
                            "the stage goes on.")
