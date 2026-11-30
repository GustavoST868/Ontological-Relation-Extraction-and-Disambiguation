# used libraries
import shutil
import time

import config
import store
import tree
import tree_page


# format and version of the file a run leaves
FORMAT = "relation-extraction-run"
VERSION = 1
SUFFIX = ".json"

# a run leaves one folder, named after the model and the
# date, with these two files and, when it reached align,
# the aligned relations as owl, the runs saved before it
# are a single file of their own and are still read
TREE_NAME = "relations_tree.json"
PAGE_NAME = "relations_tree.html"
OWL_NAME = config.ALIGNED_OWL_FILE.name

# names the pipeline description gives to the set each stage leaves
LAYER_SETS = {
    "extract": "R0",
    "merge": "R1",
    "cluster": "K",
    "disambiguate": "R2",
    "merge_global": "R3",
    "verify": "V",
    "align": "A",
}

# what an occurrence was read with, copied onto its leaf
# I left the prompt out because it repeats the catalogue
# and the passages in every request and would be most of
# the file, and it can be built again from the chunk
LEAF_EVIDENCE = ("level", "rag_sources", "snippet_reading", "model_output", "rebel_triplet")


# formats a moment as year-month-dayThour:minute:second
def format_moment(moment):
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(moment))


# returns when the occurrences were extracted, which is
# the last write of the raw file
def read_extraction_time():
    try:
        return config.RAW_FILE.stat().st_mtime
    except OSError:
        return time.time()


# name of the folder of the run, with the model and the date
def build_folder_name(model, extracted_at):
    stamp = time.strftime("%Y-%m-%d_%H-%M", time.localtime(extracted_at))
    return f"{store.build_folder_name(model)}_{stamp}"


# collects the node and every node below it
def collect_nodes(node, found):
    found.append(node)
    for child in node.get(tree.BEFORE_KEY) or []:
        collect_nodes(child, found)


# returns the node and every node below it
def walk_nodes(node):
    found = []
    collect_nodes(node, found)
    return found


# returns every node of the tree document
def walk_document(document):
    found = []
    for roots in (document.get("names") or {}).values():
        for root in roots:
            collect_nodes(root, found)
    return found


# key that finds the occurrence of a leaf by its chunk and example
def build_evidence_key(relation):
    return (str(relation.get("source_pdf") or ""), str(relation.get("paragraph_index") or ""),
            str(relation.get("usage_example") or ""))


# gives each leaf what its occurrence was read with
# a leaf planted with its line number in the raw file finds
# it there, an older one is matched by its chunk and example
def attach_evidence(document, raw):
    # keeps the first occurrence of each key
    by_key = {}
    for relation in raw:
        key = build_evidence_key(relation)
        if key not in by_key:
            by_key[key] = relation

    # loop over the leaves
    for node in walk_document(document):
        if node.get(tree.BEFORE_KEY):
            continue

        # looks for the occurrence by its line, then by its key
        position = node.get(tree.RAW_INDEX_KEY)
        source = None
        if isinstance(position, int) and 0 <= position < len(raw):
            source = raw[position]
        if source is None or source.get("name") != node.get("name"):
            source = by_key.get(build_evidence_key(node))
        if source is None:
            continue

        # copies only the fields the leaf does not have
        for field in (*tree.ORIGIN_FIELDS, *LEAF_EVIDENCE):
            if node.get(field) is None and source.get(field) is not None:
                node[field] = source[field]


# counts what each stage left, in the order of the pipeline
def summarize_layers(layers):
    summary = []
    for key in config.STAGE_KEYS:
        layer = layers.get(key)
        if not isinstance(layer, dict):
            continue

        entry = {"stage": key, "set": LAYER_SETS[key], "label": config.STAGE_LABELS[key],
                 "count": len(layer.get("ids") or [])}

        # the extra sets some stages have
        if "clusters" in layer:
            entry["clusters"] = len(layer["clusters"])
        if "isolated" in layer:
            entry["isolated"] = len(layer["isolated"])
        if "discarded" in layer:
            entry["discarded"] = len(layer["discarded"])
        if "rejected" in layer:
            entry["rejected"] = len(layer["rejected"])
        summary.append(entry)
    return summary


# returns the tree of this run and the raw occurrences
# a run that extracted without merging has no tree of its
# own yet, the one on disk belongs to an older extraction,
# so the tree is built from its occurrences
def load_tree_document(stages):
    raw = store.load_lines(config.RAW_FILE)
    if "extract" in stages and "merge" not in stages:
        return tree.build_document_of_occurrences(raw), raw

    saved = store.load_json(config.TREE_FILE, None)
    if isinstance(saved, dict) and isinstance(saved.get("names"), dict):
        return saved, raw
    return tree.build_document_of_occurrences(raw), raw


# writes what a run leaves: the whole tree with every relation
# of every stage, the set each stage left and the page of the
# tree, in a folder named after the model and the date
def save(options, stages):
    document, raw = load_tree_document(stages)
    attach_evidence(document, raw)
    document.setdefault("layers", {})

    # the model of each stage that uses one
    stage_models = {}
    for key in config.LLM_STAGES:
        stage_models[key] = options.choose_model_for(key)

    extracted_at = read_extraction_time()
    model = options.choose_model_for("extract")
    saved = {
        "format": FORMAT,
        "version": VERSION,
        "run": options.build_signature(),
        "model": model,
        "stage_models": stage_models,
        "extracted_at": format_moment(extracted_at),
        "saved_at": format_moment(time.time()),
        "stages_run": list(stages),
        "options": dict(options.describe()),
        "sets": summarize_layers(document["layers"]),
        "tree": document,
    }

    # saves the tree, its page and the owl of align
    folder = config.RUNS_DIR / build_folder_name(model, extracted_at)
    store.save_json_safely(saved, folder / TREE_NAME)
    store.save_text_safely(tree_page.build(saved), folder / PAGE_NAME)
    if "align" in stages and config.ALIGNED_OWL_FILE.is_file():
        shutil.copyfile(config.ALIGNED_OWL_FILE, folder / OWL_NAME)
    return folder


# removes what the stages leave in result/ for one another,
# after the run was saved its folder is all that remains
def clear_working_state():
    for path in config.WORKING_FILES:
        path.unlink(missing_ok=True)
    shutil.rmtree(config.CLUSTERS_DIR, ignore_errors=True)


# returns what the dashboard calls a run, its folder
# or the file of an older run
def name_of(path):
    if path.name == TREE_NAME:
        return path.parent.name
    return path.name


# returns the time a file was last changed, used to sort the runs
def modified_time_of(path):
    return path.stat().st_mtime


# lists the saved runs, the newest first
def list_files():
    if not config.RUNS_DIR.is_dir():
        return []

    found = []
    for path in config.RUNS_DIR.glob(f"*/{TREE_NAME}"):
        if path.is_file():
            found.append(path)
    for path in config.RUNS_DIR.glob(f"*{SUFFIX}"):
        if path.is_file():
            found.append(path)
    return sorted(found, key=modified_time_of, reverse=True)


# finds the file of a run by its name, refusing names
# that could leave the folder of the runs
def find(name):
    if not isinstance(name, str) or not name or name in (".", ".."):
        return None
    if "/" in name or "\\" in name:
        return None

    # a run saved as a folder
    path = config.RUNS_DIR / name / TREE_NAME
    if path.is_file():
        return path

    # an older run saved as a single file
    path = config.RUNS_DIR / name
    if name.endswith(SUFFIX) and path.is_file():
        return path
    return None


# checks if the name belongs to a saved run
def is_run_name(name):
    return find(name) is not None


# loads a run, returning None when the file is not one
def load(path):
    document = store.load_json(path, None)
    if not isinstance(document, dict) or document.get("format") != FORMAT:
        return None
    if not isinstance(document.get("tree"), dict):
        return None
    return document


# counts the leaves below a node, each leaf is one occurrence
def count_leaves(node):
    children = node.get(tree.BEFORE_KEY) or []
    if not children:
        return 1

    total = 0
    for child in children:
        total += count_leaves(child)
    return total


# turns a node into a relation without its children
def flatten(node):
    relation = {}
    for key, value in node.items():
        if key != tree.BEFORE_KEY:
            relation[key] = value
    relation["occurrences"] = count_leaves(node)

    # a merged node keeps the chunk it was shown with, the
    # passages of that chunk are on the leaf it came from
    if relation.get("rag_sources") is None:
        key = (relation.get("source_pdf"), relation.get("paragraph_index"))
        for leaf in walk_nodes(node):
            if leaf.get(tree.BEFORE_KEY) or leaf.get("rag_sources") is None:
                continue
            if (leaf.get("source_pdf"), leaf.get("paragraph_index")) == key:
                relation["rag_sources"] = leaf["rag_sources"]
                break
    return relation


# checks if the stage left its set in the run
def has_layer(document, key):
    layers = (document.get("tree") or {}).get("layers") or {}
    return isinstance(layers.get(key), dict)


# returns the relations of one set of the run
# final is what the last stage kept, before_align what the
# last stage before align kept, rejected what verify turned
# down and raw every occurrence extracted
def read_relations(document, which="final"):
    tree_document = document.get("tree") or {}
    layers = tree_document.get("layers") or {}

    # every node by its id
    nodes = {}
    for node in walk_document(tree_document):
        nodes[node.get("id")] = node

    if which == "raw":
        identifiers = (layers.get("extract") or {}).get("ids")

        # an older run without the set uses every leaf
        if identifiers is None:
            found = []
            for node in nodes.values():
                if not node.get(tree.BEFORE_KEY):
                    found.append(flatten(node))
            return found
    elif which == "rejected":
        identifiers = (layers.get("verify") or {}).get("rejected") or []
    else:
        # looks for the last stage that left a set
        identifiers = None
        for key in reversed(config.STAGE_KEYS):
            if which == "before_align" and key == "align":
                continue
            if isinstance(layers.get(key), dict):
                identifiers = layers[key].get("ids")
                break

        # without sets, every root of the tree is a relation
        if identifiers is None:
            found = []
            for roots in (tree_document.get("names") or {}).values():
                for root in roots:
                    found.append(flatten(root))
            return found

    found = []
    for identifier in identifiers:
        if identifier in nodes:
            found.append(flatten(nodes[identifier]))
    return found
