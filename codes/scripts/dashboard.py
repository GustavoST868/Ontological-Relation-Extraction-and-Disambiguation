# used libraries
import argparse
import ipaddress
import json
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs, quote, unquote

# lets the dashboard find the other scripts
sys.path.insert(0, str(Path(__file__).resolve().parent))

import config
import files
import ollama
import relations
import reports
import run_file
import store
import top_ontology
import tree
from shell import session


# the dashboard only listens on this machine unless asked
DEFAULT_HOST = "127.0.0.1"

# relations per page of the table
PAGE_SIZE = 10
MAX_PAGE_SIZE = 200

# fields where the search looks
SEARCHED_FIELDS = ("name", "description", "definition", "aristotelian_definition", "usage_example",
                   "source_pdf")

# how many times and how long to wait for a run to stop
STOP_ATTEMPTS = 8
STOP_PAUSE = 0.7

# names of models ollama accepts
MODEL_NAME = re.compile(r"^[A-Za-z0-9._:/@-]{1,200}$")

# scripts whose processes are runs of the pipeline
PIPELINE_FILES = ("pipeline.py",) + tuple(f"{key}.py" for key in config.STAGE_KEYS)

TRUE_WORDS = ("1", "true", "yes", "on")

# the python of a running dashboard is the one it started with, the
# page is read again on every request, so a change to scripts/ shows
# up half applied until the dashboard restarts
STARTED_AT = time.time()

# fields of a relation sent to the table
SHOWN_FIELDS = ("name", "description", "definition", "aristotelian_definition", "usage_example",
                "query_text",
                "evidence", "relation_type", "source_pdf", "source_page", "verification",
                "alignment")

# the relation files reach hundreds of megabytes and the page asks for
# them every few seconds, so each one is read once per version (date
# and size) and kept parsed here
CACHE_LIMIT = 3
loaded_files = {}
run_documents = {}
counted = {}
loading = threading.Lock()


# returns the version of the file, its date and size, or None
def file_version(path):
    try:
        stat = path.stat()
    except OSError:
        return None
    return stat.st_mtime_ns, stat.st_size


# builds the cache entry with the relations and their facets
def build_entry(found, version):
    relations_found = []
    if isinstance(found, list):
        for relation in found:
            if isinstance(relation, dict):
                relations_found.append(relation)

    types, pdfs = collect_facets(relations_found)
    return {"version": version, "relations": relations_found, "types": types, "pdfs": pdfs,
            "haystacks": None}


# removes the oldest entries while the cache is too big
def trim_cache(cache):
    while len(cache) > CACHE_LIMIT:
        cache.pop(next(iter(cache)))


# loads a relation file, reading it again only when it changed
def load_cached(path, raw):
    version = file_version(path)
    if version is None:
        return build_entry([], None)

    with loading:
        # the entry in the cache goes to the end, as the newest
        entry = loaded_files.get(path)
        if entry and entry["version"] == version:
            loaded_files[path] = loaded_files.pop(path)
            return entry

        if raw:
            found = store.load_lines(path)
        else:
            found = store.load_json(path, [])
        entry = build_entry(found, version)
        loaded_files[path] = entry
        trim_cache(loaded_files)
        return entry


# counts the relations of a file without keeping them, the list of runs asks for every run
def count_relations(path, raw):
    version = file_version(path)
    if version is None:
        return 0

    # uses the cache when the file did not change
    with loading:
        entry = loaded_files.get(path)
        if entry and entry["version"] == version:
            return len(entry["relations"])
        known = counted.get(path)
        if known and known[0] == version:
            return known[1]

    if raw:
        count = store.count_lines(path)
    else:
        count = len(store.load_json(path, []) or [])
    with loading:
        counted[path] = (version, count)
    return count


# loads a run file, read once per version like the relation files
def load_run_document(path):
    version = file_version(path)
    if version is None:
        return None, None
    with loading:
        known = run_documents.get(path)
        if known and known[0] == version:
            return known[1], version

    document = run_file.load(path)
    with loading:
        run_documents[path] = (version, document)
        trim_cache(run_documents)
    return document, version


# returns one set of a run file as an entry: the final relations, unless
# the raw or the rejected ones were asked, or the final set is still empty
def load_run_set(path, source="auto"):
    document, version = load_run_document(path)
    if document is None:
        return build_entry([], None), "final"

    if source in ("raw", "rejected", "final"):
        wanted = source
    else:
        wanted = "final"
    if source == "auto" and not run_file.read_relations(document, "final"):
        wanted = "raw"

    key = (path, wanted)
    with loading:
        entry = loaded_files.get(key)
        if entry and entry["version"] == version:
            return entry, wanted

    entry = build_entry(run_file.read_relations(document, wanted), version)
    with loading:
        loaded_files[key] = entry
        trim_cache(loaded_files)
    return entry, wanted


# loads the relations of a result folder, the final ones or else the raw ones
def load_folder(folder, source="auto"):
    final_path = folder / config.FINAL_FILE.name
    raw_path = folder / config.RAW_FILE.name

    if source == "raw":
        return load_cached(raw_path, True), "raw"
    if source == "rejected":
        return load_cached(folder / config.REJECTED_FILE.name, False), "rejected"

    final = load_cached(final_path, False)
    if source == "final" or final["relations"]:
        return final, "final"
    return load_cached(raw_path, True), "raw"


# loads the relations of the current run
def load_relations(source):
    return load_folder(config.RESULT_DIR, source)


# reads one value of the query, without spaces around it
def read_query_value(query, key, fallback=""):
    return (query.get(key, [fallback])[0] or "").strip()


# reads the filters and the page of the table from the query
def read_filters(query):
    try:
        page = int(read_query_value(query, "page", "1") or 1)
    except ValueError:
        page = 1

    try:
        per_page = int(read_query_value(query, "per_page", str(PAGE_SIZE)) or PAGE_SIZE)
    except ValueError:
        per_page = PAGE_SIZE

    return {
        "search": read_query_value(query, "search").lower(),
        "type": read_query_value(query, "type"),
        "pdf": read_query_value(query, "pdf"),
        "kind": read_query_value(query, "kind").lower(),
        "page": max(1, page),
        "per_page": max(1, min(per_page, MAX_PAGE_SIZE)),
    }


# joins the searched fields of the relation in lower case
def build_haystack(relation):
    texts = []
    for key in SEARCHED_FIELDS:
        texts.append(str(relation.get(key) or ""))
    return " ".join(texts).lower()


# checks if the relation passes every filter
def relation_matches(relation, filters, haystack=None):
    if filters["type"] and relation.get("relation_type") != filters["type"]:
        return False
    if filters["pdf"] and relation.get("source_pdf") != filters["pdf"]:
        return False
    if filters["kind"] and (relation.get("verification") or {}).get("verdict") != filters["kind"]:
        return False

    if filters["search"]:
        if haystack is None:
            haystack = build_haystack(relation)
        if filters["search"] not in haystack:
            return False

    return True


# returns the classes and the pdfs of the relations, for the filters
def collect_facets(found):
    types = set()
    pdfs = set()

    for relation in found:
        if not isinstance(relation, dict):
            continue
        if relation.get("relation_type"):
            types.add(str(relation["relation_type"]))
        if relation.get("source_pdf"):
            pdfs.add(str(relation["source_pdf"]))

    return sorted(types), sorted(pdfs)


# returns the fields of the relation shown in the table, with its position
def shown_part(relation, position):
    shown = {}
    for key in SHOWN_FIELDS:
        if key in relation:
            shown[key] = relation[key]
    shown["position"] = position
    return shown


# builds one page of the table with the filters applied
def build_page(entry, filters):
    found = entry["relations"]

    # the search texts are built once and kept in the entry
    if filters["search"] and entry["haystacks"] is None:
        haystacks = []
        for relation in found:
            haystacks.append(build_haystack(relation))
        entry["haystacks"] = haystacks
    haystacks = entry["haystacks"] or [None] * len(found)

    # the positions that pass the filters, a range when there is no filter
    if filters["type"] or filters["pdf"] or filters["kind"] or filters["search"]:
        matched = []
        for position, relation in enumerate(found):
            if relation_matches(relation, filters, haystacks[position]):
                matched.append(position)
    else:
        matched = range(len(found))

    # the page, rounding the number of pages up
    per_page = filters["per_page"]
    pages = max(1, -(-len(matched) // per_page))
    page = min(max(1, filters["page"]), pages)
    start = (page - 1) * per_page

    shown = []
    for position in matched[start:start + per_page]:
        shown.append(shown_part(found[position], position))

    if entry["version"]:
        version = "%d-%d" % entry["version"]
    else:
        version = ""

    return {
        "count": len(found),
        "filtered_count": len(matched),
        "page": page,
        "pages": pages,
        "per_page": per_page,
        "relations": shown,
        "types": entry["types"],
        "pdfs": entry["pdfs"],
        "version": version,
    }


# builds the page of the current run
def build_relations_payload(source, filters):
    entry, used = load_relations(source)
    payload = build_page(entry, filters)
    payload["source"] = used
    return payload


# describes the run files of the pipeline
def list_run_files():
    runs = []
    for path in run_file.list_files():
        document, version = load_run_document(path)
        if document is None:
            continue
        final = run_file.read_relations(document, "final")
        count = len(final) or len(run_file.read_relations(document, "raw"))
        runs.append({
            "name": run_file.name_of(path),
            "options": document.get("options") or {},
            "count": count,
            "final": bool(final),
            "updated_at": path.stat().st_mtime,
        })
    return runs


# sort key of the runs by date
def updated_at_of(run):
    return run["updated_at"]


# returns the date of the newest file of the folder
def newest_change_in(folder):
    newest = None
    for path in folder.rglob("*"):
        if path.is_file():
            changed = path.stat().st_mtime
            if newest is None or changed > newest:
                newest = changed
    if newest is None:
        return folder.stat().st_mtime
    return newest


# lists the run files and the older folders, the newest first
def list_snapshots():
    runs = list_run_files()
    if not config.SNAPSHOTS_DIR.exists():
        runs.sort(key=updated_at_of, reverse=True)
        return {"runs": runs}

    for folder in config.SNAPSHOTS_DIR.iterdir():
        if not folder.is_dir():
            continue

        count = count_relations(folder / config.FINAL_FILE.name, False)
        has_final = count > 0
        meta = store.load_json(folder / "run_meta.json", {}) or {}

        try:
            updated_at = newest_change_in(folder)
        except OSError:
            updated_at = folder.stat().st_mtime

        # without final relations it counts the raw ones
        if not has_final:
            count = count_relations(folder / config.RAW_FILE.name, True)

        runs.append({
            "name": folder.name,
            "options": meta.get("options", {}),
            "count": count,
            "final": has_final,
            "updated_at": updated_at,
        })

    runs.sort(key=updated_at_of, reverse=True)
    return {"runs": runs}


# builds one page of a saved run, or None when it does not exist
def build_snapshot_page(name, filters, source="auto"):
    if not name or "/" in name or "\\" in name or name in (".", ".."):
        return None

    path = run_file.find(name)
    if path is not None:
        entry, source = load_run_set(path, source)
    else:
        folder = config.SNAPSHOTS_DIR / name
        if not folder.is_dir():
            return None
        entry, source = load_folder(folder, source)
    payload = build_page(entry, filters)
    payload["name"] = name
    payload["source"] = source
    return payload


# returns the tree file of the folder, otherwise its raw file, or None
def find_tree_source(folder):
    for path in (folder / config.TREE_FILE.name, folder / config.RAW_FILE.name):
        if path.is_file():
            return path
    return None


# lists the runs that have a tree, the current one first, then the newest
def list_tree_runs():
    runs = []
    if find_tree_source(config.RESULT_DIR):
        runs.append({"name": reports.CURRENT_RUN, "label": reports.CURRENT_LABEL})

    snapshots = []
    for path in run_file.list_files():
        name = run_file.name_of(path)
        snapshots.append((path.stat().st_mtime, name, name.removesuffix(run_file.SUFFIX)))
    if config.SNAPSHOTS_DIR.is_dir():
        for folder in config.SNAPSHOTS_DIR.iterdir():
            if not folder.is_dir():
                continue
            source = find_tree_source(folder)
            if source:
                snapshots.append((source.stat().st_mtime, folder.name,
                                  folder.name + " (old snapshot)"))

    for updated_at, name, label in sorted(snapshots, reverse=True):
        runs.append({"name": name, "label": label})
    return runs


# key of the chunk of a relation: its pdf and paragraph
def build_chunk_key(relation):
    return str(relation.get("source_pdf") or ""), str(relation.get("paragraph_index") or "")


# collects the leaves below the node
def collect_leaves(node, found):
    children = node.get(tree.BEFORE_KEY) or []
    if not children:
        found.append(node)
    for child in children:
        collect_leaves(child, found)


# returns the leaves below the node
def walk_leaves(node):
    found = []
    collect_leaves(node, found)
    return found


# gives the leaves of older trees without a chunk the chunk of their
# paragraph, read from the raw file
def add_missing_chunks(document, raw_path):
    missing = []
    for roots in (document.get("names") or {}).values():
        for root in roots:
            for leaf in walk_leaves(root):
                if not leaf.get("query_text") and leaf.get("source_pdf"):
                    missing.append(leaf)
    if not missing or not raw_path.is_file():
        return

    # the first chunk of each paragraph
    chunks = {}
    for relation in store.load_lines(raw_path):
        if isinstance(relation, dict) and relation.get("query_text"):
            chunks.setdefault(build_chunk_key(relation), relation["query_text"])

    for leaf in missing:
        chunk = chunks.get(build_chunk_key(leaf))
        if chunk:
            leaf["query_text"] = chunk


# trees written before merged nodes kept a chunk of their own, so each
# one gets here the chunk, among those of its sources, that shows it best
def choose_merged_chunks(node):
    children = node.get(tree.BEFORE_KEY) or []
    for child in children:
        choose_merged_chunks(child)

    if children and not node.get("query_text"):
        evidence = dict(node)
        relations.keep_best_evidence(evidence, children)
        for field in tree.ORIGIN_FIELDS:
            if field in evidence:
                node[field] = evidence[field]


# builds the tree of the run for the tree tab, saying only "unchanged"
# when the page already has this version
def build_tree_payload(name, version):
    runs = list_tree_runs()
    if not name and runs:
        name = runs[0]["name"]

    payload = {"runs": runs, "run": name, "file": config.TREE_FILE.name}
    name = reports.clean_run_name(name)

    # a run of the pipeline saved as a file
    if name:
        path = run_file.find(name)
    else:
        path = name
    if path:
        payload["file"] = path.relative_to(config.RESULT_DIR).as_posix()
        payload["version"] = str(path.stat().st_mtime_ns)
        if payload["version"] == version:
            payload["unchanged"] = True
            return payload

        document, _ = load_run_document(path)
        payload["tracked"] = True
        if document:
            payload["tree"] = document["tree"]
        else:
            payload["tree"] = document
        if not payload["tree"]:
            payload["message"] = f"{payload['file']} could not be read."
        return payload

    # a result folder
    if name:
        source = find_tree_source(reports.find_run_folder(name))
    else:
        source = name
    if not source:
        payload["message"] = "This run has no relations yet."
        return payload

    payload["version"] = str(source.stat().st_mtime_ns)
    if payload["version"] == version:
        payload["unchanged"] = True
        return payload

    # the tree file, or a tree built from the raw occurrences
    payload["tracked"] = source.name == config.TREE_FILE.name
    if payload["tracked"]:
        payload["tree"] = store.load_json(source, None)
    else:
        payload["tree"] = tree.build_document_of_occurrences(store.load_lines(source))

    if not isinstance(payload["tree"], dict):
        payload["tree"] = None
        payload["message"] = f"{source.name} could not be read."
    else:
        add_missing_chunks(payload["tree"], source.parent / config.RAW_FILE.name)
        for roots in (payload["tree"].get("names") or {}).values():
            for root in roots:
                choose_merged_chunks(root)
    return payload


# returns the runs and the columns of the export tab
def build_export_payload():
    return {
        "runs": reports.list_available_runs(),
        "base_columns": list(reports.BASE_COLUMNS),
        "detail_columns": list(reports.DETAIL_COLUMNS),
        "folder": str(config.EXPORTS_DIR.relative_to(config.BASE_DIR)),
    }


# reads one value of a query or a json body
def read_single(source, key, fallback=""):
    found = source.get(key, fallback)
    if isinstance(found, list):
        if found:
            found = found[0]
        else:
            found = fallback
    return found


# reads yes or no from a boolean or a text
def is_truthy(value):
    if isinstance(value, bool):
        return value
    if value is None:
        value = ""
    return str(value).strip().lower() in TRUE_WORDS


# reads the names of the runs, as a list or separated by commas
def read_wanted_runs(source):
    raw = source.get("runs")
    if raw is None:
        return []
    if isinstance(raw, str):
        raw = [raw]

    names = []
    for item in raw:
        for part in str(item).split(","):
            if part.strip():
                names.append(part.strip())
    return names


# reads the choices of the export tab
def read_export_choices(source):
    return {
        "names": read_wanted_runs(source),
        "columns": reports.choose_columns(is_truthy(read_single(source, "detail"))),
        "delimiter": reports.choose_delimiter(read_single(source, "delimiter")),
        "separate": is_truthy(read_single(source, "separate")),
        "template": reports.choose_template(read_single(source, "template")),
        "phase": reports.choose_phase(read_single(source, "phase")),
    }


# loads the chosen runs and returns the choices, the runs and a complaint
def choose_runs(source):
    choices = read_export_choices(source)
    runs, missing = reports.gather_runs(choices["names"])

    if not choices["names"]:
        return choices, runs, "Choose at least one model."
    if not runs:
        return choices, runs, "No such run: " + ", ".join(missing)
    return choices, runs, ""


# returns the models of ollama for the run tab
def build_model_payload(message="", ok=True, refresh=False):
    models, error, cloud_error = ollama.list_available_models(refresh)
    return {
        "ok": ok,
        "models": models,
        "chosen": config.read_current_options().model,
        "loaded": ollama.read_loaded_model(),
        "host": config.OLLAMA_HOST,
        "max_parameters": config.OLLAMA_MAX_PARAMETERS,
        "error": error,
        "cloud": {
            "enabled": config.OLLAMA_CLOUD_MODELS,
            "host": config.OLLAMA_CLOUD_HOST,
            "key": bool(config.read_cloud_key()),
            "error": cloud_error,
        },
        "message": message,
    }


# shape of a key of ollama cloud
CLOUD_KEY = re.compile(r"^[A-Za-z0-9._~+/=-]{8,400}$")


# saves the key of ollama cloud in .env, an empty key removes it
def save_cloud_key(body):
    key = str(body.get("key") or "").strip()
    if key and not CLOUD_KEY.match(key):
        return build_model_payload("That does not look like an Ollama API key.", ok=False)

    if not config.save_setting("OLLAMA_API_KEY", key):
        return build_model_payload(f"Could not write {config.ENV_FILE.name}.", ok=False)

    os.environ["OLLAMA_API_KEY"] = key
    if key:
        note = "Ollama Cloud key saved; cloud models now go straight to ollama.com."
    else:
        note = "Ollama Cloud key removed; cloud models go through the local daemon."
    return build_model_payload(note, refresh=True)


# lists the owl files of ontology/
def list_ontologies():
    if not config.ONTOLOGY_DIR.is_dir():
        return []

    found = []
    for path in sorted(config.ONTOLOGY_DIR.iterdir()):
        if path.is_file() and path.suffix.lower() in top_ontology.SUFFIXES:
            found.append(str(path.relative_to(config.BASE_DIR)))
    return found


# checks if a script changed after the dashboard started
def code_is_newer():
    for path in config.SCRIPTS_DIR.glob("*.py"):
        try:
            if path.stat().st_mtime > STARTED_AT:
                return True
        except OSError:
            continue
    return False


# returns everything the run tab needs
def build_run_payload(message="", ok=True):
    payload = build_model_payload(message, ok)
    options = config.read_current_options()

    stages = []
    for key, label in config.STAGES:
        stages.append({"key": key, "label": label, "uses_model": key in config.LLM_STAGES})
    payload["stages"] = stages

    payload["options"] = options.build_dict()
    payload["ontologies"] = list_ontologies()
    payload["verbose"] = config.VERBOSE
    payload["outdated"] = code_is_newer()
    payload["idle"] = session.waiting_at_the_prompt()
    return payload


# checks if the command runs python on a script of the pipeline
def is_pipeline_command(command):
    if len(command) < 2 or "python" not in Path(command[0]).name:
        return False

    for part in command[1:]:
        if Path(part).name in PIPELINE_FILES:
            return True
    return False


# checks if the process runs inside this project
def belongs_to_project(pid, command):
    root = str(config.BASE_DIR.resolve())

    try:
        if os.readlink(f"/proc/{pid}/cwd") == root:
            return True
    except OSError:
        pass

    for part in command:
        if part.startswith(root):
            return True
    return False


# finds the runs of the pipeline started anywhere, even outside the terminal
def find_running_pipelines():
    found = []

    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit() or int(entry.name) == os.getpid():
            continue

        try:
            raw = (entry / "cmdline").read_bytes()
        except OSError:
            continue

        # the arguments are separated by null bytes
        command = []
        for part in raw.decode("utf-8", "replace").split("\0"):
            if part:
                command.append(part)

        if is_pipeline_command(command) and belongs_to_project(int(entry.name), command):
            found.append(int(entry.name))

    return found


# sends ctrl+c to every run and waits for them to end
def interrupt_pipelines():
    signalled = []
    still_going = []

    for pid in find_running_pipelines():
        try:
            os.kill(pid, signal.SIGINT)
            signalled.append(pid)
        except OSError:
            continue

    # waits for the processes to end
    for attempt in range(STOP_ATTEMPTS):
        still_going = []
        for pid in signalled:
            if Path(f"/proc/{pid}").exists():
                still_going.append(pid)
        if not still_going:
            break
        time.sleep(STOP_PAUSE)

    return signalled, still_going


# stops the command of the terminal, the other runs and frees the gpu
def stop_everything():
    was_running = session.is_running() and not session.waiting_at_the_prompt()
    stopped = False

    # ctrl+c in the terminal until the prompt comes back
    if was_running:
        session.interrupt()
        for attempt in range(STOP_ATTEMPTS):
            time.sleep(STOP_PAUSE)
            if session.waiting_at_the_prompt():
                stopped = True
                break
            session.interrupt()

    signalled, still_going = interrupt_pipelines()
    freed, trouble = ollama.free_ollama_memory()

    # the message
    if was_running and stopped:
        note = "Extraction stopped."
    elif was_running:
        note = "The command in the terminal did not stop — press Ctrl+C there."
    elif signalled:
        note = f"Stopped {len(signalled)} run(s) started outside the terminal."
    else:
        note = "Nothing was running."

    if still_going:
        pids = []
        for pid in still_going:
            pids.append(str(pid))
        note += (f" {len(still_going)} of them is still going "
                 f"(pid {', '.join(pids)}).")

    if freed:
        note += " Freed from the GPU: " + ", ".join(freed) + "."
    elif not trouble:
        note += " No model was in memory."

    if trouble:
        note += " " + " ".join(trouble)

    return {
        "ok": not trouble and not still_going and (stopped or not was_running),
        "was_running": was_running or bool(signalled),
        "stopped": stopped or (bool(signalled) and not still_going),
        "signalled": signalled,
        "still_going": still_going,
        "freed": freed,
        "errors": trouble,
        "message": note,
    }


# checks if ollama does not have the model, an unreachable list does
# not block a name, since ollama.com may only be down for a moment
def is_unknown_model(name, installed, cloud, known):
    if ollama.is_cloud_model(name):
        return bool(cloud) and name not in known
    return bool(installed) and name not in known


# reads the options of the run tab and returns them with a complaint
def read_wanted_options(body):
    # the stages, in the order of the pipeline
    asked_stages = body.get("stages") or []
    stages = []
    for key in config.STAGE_KEYS:
        if key in asked_stages:
            stages.append(key)
    if not stages:
        return None, "Choose at least one stage."

    # the main model
    model = str(body.get("model") or "").strip()
    if not MODEL_NAME.match(model):
        return None, "Invalid model name."

    installed, error = ollama.list_installed_models()
    cloud, cloud_error = ollama.list_cloud_models()
    known = []
    for entry in installed + cloud:
        known.append(entry["name"])

    if is_unknown_model(model, installed, cloud, known):
        return None, f"Ollama does not have '{model}' installed."

    # the model of each stage
    per_stage = {}
    for key, chosen in (body.get("models") or {}).items():
        if key not in config.LLM_STAGES:
            continue

        chosen = str(chosen or "").strip()
        if not chosen or chosen == model:
            continue
        if not MODEL_NAME.match(chosen):
            return None, f"Invalid model name for '{key}'."
        if is_unknown_model(chosen, installed, cloud, known):
            return None, f"Ollama does not have '{chosen}' installed (chosen for '{key}')."

        per_stage[key] = chosen

    if "align" in stages and not list_ontologies():
        return None, f"The 'align' stage needs an OWL file in {config.ONTOLOGY_DIR.name}/."

    if body.get("rebel"):
        mode = config.MODE_REBEL
    else:
        mode = config.MODE_OLLAMA

    return config.Options(
        model=model,
        models=per_stage,
        mode=mode,
        unit=config.choose_valid_value(body.get("unit"), config.UNITS, config.UNIT_PARAGRAPH),
        use_rag=bool(body.get("use_rag")),
        use_classes=bool(body.get("use_classes")),
        use_annotation=bool(body.get("use_annotation")),
        use_reading=bool(body.get("use_reading")),
        restart=bool(body.get("restart")),
        stages=stages,
    ), ""


# builds the command of the pipeline typed in the terminal
def build_pipeline_command(wanted, verbose=False):
    parts = ["python", "scripts/pipeline.py"]

    # the stages only when not every one was chosen
    if len(wanted.stages) != len(config.STAGE_KEYS):
        parts += wanted.stages

    # the models
    parts += ["--model", shlex.quote(wanted.model)]
    for key, name in wanted.stage_models:
        parts += [f"--model-{key.replace('_', '-')}", shlex.quote(name)]

    parts += ["--unit", wanted.unit]
    if wanted.uses_rebel:
        parts.append("--rebel")
    else:
        parts.append("--no-rebel")

    # every switch is written, so the command does not depend on .env
    switches = (
        (wanted.use_rag, "--rag", "--no-rag"),
        (wanted.use_classes, "--classes", "--open-classes"),
        (wanted.use_annotation, "--annotation", "--no-annotation"),
        (wanted.use_reading, "--reading", "--no-reading"),
        (wanted.restart, "--restart", "--no-restart"),
    )
    for value, when_on, when_off in switches:
        if value:
            parts.append(when_on)
        else:
            parts.append(when_off)

    if verbose:
        parts.append("--verbose")

    return " ".join(parts)


# makes the choices the current ones and saves the model and the backend in .env
def apply_choices(wanted):
    config.OLLAMA_MODEL = wanted.model
    config.use_options(wanted)
    os.environ.update(wanted.build_environment())

    saved_model = config.save_setting("OLLAMA_EXTRACTION_MODEL", wanted.model)
    saved_mode = config.save_setting("EXTRACTION_MODE", wanted.mode)
    return saved_model and saved_mode


# returns the names of the runs
def names_of_runs(runs):
    names = []
    for name, found in runs:
        names.append(name)
    return names


# counts the relations of every run
def count_run_relations(runs):
    total = 0
    for name, found in runs:
        total += len(found)
    return total


# work of the file manager, each one returns the answer or raises files.Refused

# creates a folder
def make_folder_payload(wanted, body):
    return {"path": files.make_folder(wanted, body.get("name"))}


# creates an empty file
def make_file_payload(wanted, body):
    return {"path": files.make_file(wanted, body.get("name"))}


# renames an item
def rename_payload(wanted, body):
    return {"path": files.rename(wanted, body.get("name"))}


# deletes the items, to the trash or forever
def delete_payload(wanted, body):
    done, trouble, trashed = files.delete(body.get("paths") or [],
                                          is_truthy(body.get("forever")))
    return {"ok": not trouble, "done": done, "trashed": trashed,
            "message": " ".join(trouble)}


# copies or moves the items
def paste_payload(wanted, body):
    done, trouble = files.paste(body.get("paths") or [], body.get("to") or "",
                                body.get("mode") == "move")
    return {"ok": not trouble, "done": done, "message": " ".join(trouble)}


# work of each action of the file manager that changes something
FILE_ACTIONS = {
    "mkdir": make_folder_payload,
    "touch": make_file_payload,
    "rename": rename_payload,
    "delete": delete_payload,
    "paste": paste_payload,
}


# receives an upload
def upload_payload(query, stream, length):
    return {"path": files.receive_upload(
        read_single(query, "path"), read_single(query, "name"), stream, length)}


# class that answers the requests of the page
class Dashboard(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    # method that keeps the requests out of the terminal
    def log_message(self, template, *arguments):
        pass

    # method to send a json answer
    def send_json(self, payload, status=200):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    # method to send the page of the dashboard
    def send_page(self, path):
        if not path.exists():
            self.send_json({"error": f"{path.name} not found"}, status=500)
            return

        body = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    # method to send a file to be downloaded
    def send_file(self, body, content_type, disposition):
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Disposition", disposition)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    # method to check that the request came from the dashboard, a page
    # elsewhere must not reach the terminal: a cross site post carries a
    # foreign origin, and dns rebinding a host that is a domain name
    def is_trusted(self):
        host = urlparse(f"//{self.headers.get('Host', '')}").hostname or ""
        if host != "localhost":
            try:
                ipaddress.ip_address(host)
            except ValueError:
                return False

        origin = self.headers.get("Origin")
        return origin is None or urlparse(origin).netloc == self.headers.get("Host")

    # method that answers 403 to a request that is not trusted
    def refuse_untrusted(self):
        if self.is_trusted():
            return False
        self.send_json({"error": "Request refused: it did not come from the dashboard."},
                       status=403)
        return True

    # method to read the json body, an empty dictionary when it is missing or broken
    def read_body(self):
        length = int(self.headers.get("Content-Length", 0) or 0)
        if length == 0:
            return {}

        try:
            return json.loads(self.rfile.read(length).decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            return {}

    # method that answers the get requests
    def do_GET(self):
        if self.refuse_untrusted():
            return
        address = urlparse(self.path)
        path = address.path
        query = parse_qs(address.query)

        # page
        if path in ("/", "/index.html"):
            self.send_page(config.WEB_INDEX_FILE)

        # relations of the current run
        elif path == "/api/relations":
            source = (query.get("source", ["auto"])[0]).lower()
            self.send_json(build_relations_payload(source, read_filters(query)))

        # saved runs
        elif path == "/api/runs":
            self.send_json(list_snapshots())

        # relations of a saved run
        elif path.startswith("/api/runs/"):
            payload = build_snapshot_page(unquote(path[len("/api/runs/"):]), read_filters(query),
                                          (query.get("source") or ["auto"])[0])
            if payload is None:
                self.send_json({"error": "Run not found."}, status=404)
            else:
                self.send_json(payload)

        # tree
        elif path == "/api/tree":
            self.send_json(build_tree_payload(read_single(query, "run"),
                                              read_single(query, "version")))

        # export
        elif path == "/api/export":
            self.send_json(build_export_payload())

        elif path == "/api/export/preview":
            self.send_export_preview(query)

        elif path == "/api/export/download":
            self.send_export(query)

        elif path == "/api/export/report":
            self.send_report(query)

        # models and run
        elif path == "/api/model":
            self.send_json(build_model_payload(refresh=is_truthy(read_single(query, "refresh"))))

        elif path == "/api/run":
            self.send_json(build_run_payload())

        # file manager
        elif path.startswith("/api/files/"):
            self.answer_files_read(path[len("/api/files/"):], query)

        # output of the terminal
        elif path == "/api/terminal/output":
            try:
                since = int(query.get("since", ["0"])[0] or 0)
            except ValueError:
                since = 0
            text, next_offset = session.output_since(since)
            self.send_json({"text": text, "next": next_offset, **session.state()})

        else:
            self.send_json({"error": "not found"}, status=404)

    # method to send the first rows of the export
    def send_export_preview(self, query):
        choices, runs, complaint = choose_runs(query)
        self.send_json({
            "columns": choices["columns"],
            "rows": reports.build_preview(runs, choices["columns"]),
            "count": count_run_relations(runs),
            "runs": names_of_runs(runs),
            "message": complaint,
        })

    # method to send the csv, or the zip with one csv per run
    def send_export(self, query):
        choices, runs, complaint = choose_runs(query)
        if complaint:
            self.send_json({"error": complaint}, status=400)
            return

        try:
            body, name, content_type = reports.build_export(
                runs, choices["columns"], choices["delimiter"], choices["separate"])
        except (OSError, ValueError) as error:
            self.send_json({"error": f"Could not build the export: {error}"}, status=500)
            return

        self.send_file(body, content_type, f'attachment; filename="{name}"')

    # method that answers the post requests
    def do_POST(self):
        if self.refuse_untrusted():
            return
        path = urlparse(self.path).path

        # terminal
        if path == "/api/terminal/input":
            session.send(str(self.read_body().get("text") or ""))
            self.send_json({"ok": True})

        elif path == "/api/terminal/interrupt":
            session.interrupt()
            self.send_json({"ok": True})

        elif path == "/api/terminal/restart":
            session.restart()
            self.send_json({"ok": True, **session.state()})

        elif path == "/api/terminal/size":
            body = self.read_body()
            session.resize(body.get("rows", 34), body.get("columns", 110))
            self.send_json({"ok": True, **session.state()})

        # run and stop
        elif path == "/api/run":
            self.start_run(self.read_body())

        elif path == "/api/stop":
            self.stop_run()

        # key of ollama cloud
        elif path == "/api/cloud-key":
            payload = save_cloud_key(self.read_body())
            if payload["ok"]:
                status = 200
            else:
                status = 400
            self.send_json(payload, status=status)

        # export and report saved in result/
        elif path == "/api/export/save":
            self.save_export(self.read_body())

        elif path == "/api/export/report/save":
            self.save_report(self.read_body())

        # file manager
        elif path == "/api/files/upload":
            query = parse_qs(urlparse(self.path).query)
            self.answer_files_change(upload_payload, query, self.rfile,
                                     int(self.headers.get("Content-Length", 0) or 0))

        elif path.startswith("/api/files/"):
            self.answer_files_write(path[len("/api/files/"):], self.read_body())

        else:
            self.send_json({"error": "not found"}, status=404)

    # method that types the command of the pipeline in the terminal
    def start_run(self, body):
        if not session.is_running():
            session.start()
            time.sleep(0.4)

        # the terminal must be free
        if not session.waiting_at_the_prompt():
            self.send_json(
                {"ok": False,
                 "message": "Something is already running in the terminal. "
                            "Stop it with Ctrl+C first."},
                status=409,
            )
            return

        wanted, complaint = read_wanted_options(body)
        if complaint:
            self.send_json({"ok": False, "message": complaint}, status=400)
            return

        command = build_pipeline_command(wanted, bool(body.get("verbose")))
        saved = apply_choices(wanted)
        session.send(command + "\n")

        if saved:
            note = ""
        else:
            note = ("  (.env could not be written, so the model and the backend "
                    "last until the dashboard stops)")

        payload = build_run_payload(f"Started: {command}{note}")
        payload["command"] = command
        self.send_json(payload)

    # method to send the pdf report
    def send_report(self, query):
        choices, runs, complaint = choose_runs(query)
        if complaint:
            self.send_json({"error": complaint}, status=400)
            return

        names = names_of_runs(runs)
        try:
            body = reports.build_report(names, choices["template"], choices["phase"])
        except (OSError, ValueError, RuntimeError) as error:
            self.send_json({"error": f"Could not build the report: {error}"}, status=500)
            return

        name = reports.build_report_file_name(names, choices["template"], choices["phase"])
        self.send_file(body, "application/pdf", f'attachment; filename="{name}"')

    # method to save the pdf report in result/reports
    def save_report(self, body):
        choices, runs, complaint = choose_runs(body)
        if complaint:
            self.send_json({"ok": False, "message": complaint}, status=400)
            return

        try:
            written = reports.save_report(names_of_runs(runs),
                                          choices["template"], choices["phase"])
        except (OSError, ValueError, RuntimeError) as error:
            self.send_json({"ok": False, "message": f"Could not write the report: {error}"},
                           status=500)
            return

        self.send_json({"ok": True, "files": [written], "message": f"Report written to {written}"})

    # method to save the csv in result/exports
    def save_export(self, body):
        choices, runs, complaint = choose_runs(body)
        if complaint:
            self.send_json({"ok": False, "message": complaint}, status=400)
            return

        try:
            written = reports.save_export(runs, choices["columns"],
                                          choices["delimiter"], choices["separate"])
        except OSError as error:
            self.send_json({"ok": False, "message": f"Could not write the export: {error}"},
                           status=500)
            return

        rows = count_run_relations(runs)
        self.send_json({"ok": True, "files": written, "rows": rows,
                        "message": f"{rows} relation(s) written to " + ", ".join(written)})

    # method that answers the file manager requests that only read
    def answer_files_read(self, action, query):
        wanted = read_single(query, "path")

        if action == "list":
            payload = files.build_listing(wanted)
        elif action == "search":
            payload = files.search(wanted, read_single(query, "q"))
        elif action == "preview":
            payload = files.read_preview(wanted)
        elif action == "raw":
            self.send_stored_file(wanted, is_truthy(read_single(query, "download")))
            return
        elif action == "zip":
            self.send_zipped_folder(wanted)
            return
        else:
            self.send_json({"error": "not found"}, status=404)
            return

        if payload is None:
            self.send_json({"error": "That file or folder no longer exists."}, status=404)
        else:
            self.send_json(payload)

    # method that answers the file manager requests that change something
    def answer_files_write(self, action, body):
        wanted = body.get("path") or ""

        work = FILE_ACTIONS.get(action)
        if work is None:
            self.send_json({"error": "not found"}, status=404)
            return

        self.answer_files_change(work, wanted, body)

    # method that runs the work and answers with its result or its problem
    def answer_files_change(self, work, *arguments):
        try:
            payload = work(*arguments)
        except files.Refused as problem:
            self.send_json({"ok": False, "message": str(problem)}, status=400)
            return
        except OSError as problem:
            self.send_json({"ok": False, "message": str(problem)}, status=500)
            return

        # 207 tells the page that only part of the work was done
        payload.setdefault("ok", True)
        if payload["ok"]:
            status = 200
        else:
            status = 207
        self.send_json(payload, status=status)

    # method to send a file of the project, shown or downloaded
    def send_stored_file(self, wanted, as_attachment):
        found = files.open_for_download(wanted)
        if found is None:
            self.send_json({"error": "That file no longer exists."}, status=404)
            return

        target, content_type = found
        if as_attachment:
            disposition = "attachment"
        else:
            disposition = "inline"

        try:
            size = target.stat().st_size
            handle = target.open("rb")
        except OSError as problem:
            self.send_json({"error": str(problem)}, status=500)
            return

        # copies the file in blocks
        with handle:
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Disposition",
                             f"{disposition}; filename*=UTF-8''{quote(target.name)}")
            self.send_header("Content-Length", str(size))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            shutil.copyfileobj(handle, self.wfile, files.COPY_CHUNK)

    # method to send a folder as a zip, written while it is sent, so the
    # size is unknown and the connection closes at the end
    def send_zipped_folder(self, wanted):
        found = files.open_folder_for_download(wanted)
        if found is None:
            self.send_json({"error": "That folder no longer exists."}, status=404)
            return

        folder, name = found
        self.send_response(200)
        self.send_header("Content-Type", "application/zip")
        self.send_header("Content-Disposition", f"attachment; filename*=UTF-8''{quote(name)}")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        files.write_zip(folder, self.wfile)

    # method that stops everything and answers with the run tab
    def stop_run(self):
        result = stop_everything()
        payload = build_run_payload(result["message"], result["ok"])
        for key, value in result.items():
            if key not in ("message", "ok"):
                payload[key] = value
        self.send_json(payload)


# server that ignores the connections the browser closes
class QuietServer(ThreadingHTTPServer):

    daemon_threads = True

    # method that hides the errors of closed connections
    def handle_error(self, request, client_address):
        error = sys.exc_info()[1]
        if isinstance(error, (ConnectionResetError, BrokenPipeError, ConnectionAbortedError)):
            return
        super().handle_error(request, client_address)


# server for an ipv6 address
class SixServer(QuietServer):

    address_family = socket.AF_INET6


# server that answers on ipv6 and ipv4 at once
class DualStackServer(SixServer):

    # method that turns off the ipv6 only mode before binding
    def server_bind(self):
        self.socket.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
        super().server_bind()


# returns the tailscale addresses of this machine
def read_tailscale_addresses():
    try:
        output = subprocess.check_output(["tailscale", "ip"], stderr=subprocess.DEVNULL,
                                         text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return []
    return output.split()


# builds the url, with brackets around an ipv6 address
def build_url(address, port):
    if ":" in address:
        return f"http://[{address}]:{port}"
    return f"http://{address}:{port}"


# builds the server of one address
def build_server(address, port):
    if ":" in address:
        return SixServer((address, port), Dashboard)
    return QuietServer((address, port), Dashboard)


# builds the servers of the host and returns them with their addresses
def build_servers(host, port):
    # this machine and its tailscale addresses
    if host == "tailscale":
        addresses = read_tailscale_addresses()
        if not addresses:
            raise OSError("Tailscale reported no address for this machine. Is it running "
                          "(tailscale status)?")
        addresses = ["127.0.0.1", *addresses]

        servers = []
        for address in addresses:
            servers.append(build_server(address, port))
        return servers, addresses

    # every interface, ipv6 and ipv4 when possible
    if host in ("", "0.0.0.0", "::"):
        try:
            return ([DualStackServer(("::", port), Dashboard)],
                    ["127.0.0.1", *read_tailscale_addresses()])
        except OSError:
            return [QuietServer(("0.0.0.0", port), Dashboard)], ["127.0.0.1"]

    return [build_server(host, port)], [host]


# checks if some thread is still alive
def any_alive(threads):
    for thread in threads:
        if thread.is_alive():
            return True
    return False


# starts the servers and the terminal and waits until ctrl+c
def run_dashboard(port, host, open_browser=True):
    config.RESULT_DIR.mkdir(parents=True, exist_ok=True)

    try:
        servers, addresses = build_servers(host, port)
    except OSError as error:
        print(f"! The dashboard could not start: {error}")
        return 1

    session.start()

    for address in addresses:
        print(f"Dashboard ready at {build_url(address, port)}")

    # warns that the terminal is reachable from outside
    if host not in ("127.0.0.1", "localhost"):
        if host == "tailscale":
            reach = "every device on your tailnet"
        else:
            reach = f"anyone who can reach this port on {host}"
        print(f"! The Terminal tab runs commands on this machine: {reach} has a shell here.")

    if open_browser:
        threading.Timer(0.6, webbrowser.open, args=[build_url("127.0.0.1", port)]).start()

    # one thread per server
    threads = []
    for server in servers:
        threads.append(threading.Thread(target=server.serve_forever, daemon=True))
    for thread in threads:
        thread.start()

    # waits, closing the servers and the terminal at the end
    try:
        while any_alive(threads):
            for thread in threads:
                thread.join(timeout=0.5)
    except KeyboardInterrupt:
        print("\nShutting the dashboard down…")
    finally:
        for server in servers:
            server.shutdown()
            server.server_close()
        session.stop()

    return 0


# reads the arguments and starts the dashboard
def main(argv=None):
    parser = argparse.ArgumentParser(description="Web dashboard for the relation extraction "
                                                 "pipeline.")
    parser.add_argument("--port", type=int, default=config.DASHBOARD_PORT,
                        help="Port to listen on (default: %(default)s).")
    parser.add_argument("--host", default=DEFAULT_HOST,
                        help="Address to listen on. 'tailscale' also listens on this machine's "
                             "Tailscale addresses, and nowhere else; 0.0.0.0 exposes the "
                             "dashboard — and its terminal — on every interface "
                             "(default: %(default)s).")
    parser.add_argument("--no-browser", action="store_true", help="Do not open the browser.")
    arguments = parser.parse_args(argv)

    return run_dashboard(arguments.port, arguments.host, open_browser=not arguments.no_browser)


if __name__ == "__main__":
    sys.exit(main())
