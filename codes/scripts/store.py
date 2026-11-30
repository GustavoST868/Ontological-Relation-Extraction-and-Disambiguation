# used libraries
import json
import os
import time

import config


# saves the data as indented json
def save_json(data, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as target:
        json.dump(data, target, indent=2, ensure_ascii=False)


# saves the json in a temporary file and then replaces
# the old one, so a crash never leaves a broken file
def save_json_safely(data, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as target:
        json.dump(data, target, indent=2, ensure_ascii=False)
    temporary.replace(path)


# saves the text in the same safe way
def save_text_safely(text, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


# loads a json and returns the default when it is missing or broken
def load_json(path, default=None):
    if not path.exists():
        return default
    try:
        with path.open("r", encoding="utf-8") as source:
            return json.load(source)
    except (json.JSONDecodeError, OSError):
        return default


# loads a jsonl file, skipping the empty and broken lines
def load_lines(path):
    items = []
    if not path.exists():
        return items

    with path.open("r", encoding="utf-8") as source:
        for line in source:
            line = line.strip()
            if not line:
                continue

            # a line cut by a crash should not stop the reading
            try:
                items.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return items


# counts the lines that are not empty
def count_lines(path):
    if not path.exists():
        return 0

    total = 0
    with path.open("r", encoding="utf-8") as source:
        for line in source:
            if line.strip():
                total += 1
    return total


# checks if the file does not end with a line break
def is_missing_final_newline(path):
    if not path.exists() or path.stat().st_size == 0:
        return False
    with path.open("rb") as probe:
        probe.seek(-1, os.SEEK_END)
        return probe.read(1) != b"\n"


# adds one json line at the end of the file
def append_line(entry, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as target:
        # a crash may have left the last line without its break
        if is_missing_final_newline(path):
            target.write("\n")
        target.write(json.dumps(entry, ensure_ascii=False) + "\n")
        target.flush()


# reads the checkpoint of the extraction and returns the
# done paragraphs and whether the extraction finished
def load_extraction_progress(signature):
    done = set()
    finished = False
    path = config.EXTRACT_PROGRESS_FILE

    if not path.exists():
        return done, finished

    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return set(), False

    # loop to read each event of the checkpoint
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            entry = json.loads(line)
        except ValueError:
            continue

        # a checkpoint of other settings is not used
        if entry.get("signature") != signature:
            return set(), False

        if entry.get("event") == "finished":
            finished = True
        elif entry.get("source_pdf") and entry.get("paragraph_index") is not None:
            done.add((entry["source_pdf"], entry["paragraph_index"]))

    return done, finished


# writes one event in the checkpoint of the extraction
def append_extraction_progress(entry):
    append_line(entry, config.EXTRACT_PROGRESS_FILE)


# removes the checkpoint of the extraction
def reset_extraction_progress():
    config.EXTRACT_PROGRESS_FILE.unlink(missing_ok=True)


# keeps in the raw file only the relations of the done
# paragraphs, so a resumed run does not repeat them
def drop_unfinished_paragraphs(done):
    raw_file = config.RAW_FILE
    if not raw_file.exists():
        return 0

    temporary = raw_file.with_suffix(".jsonl.tmp")
    dropped = 0

    with raw_file.open("r", encoding="utf-8") as source, \
            temporary.open("w", encoding="utf-8") as target:
        for line in source:
            line = line.strip()
            if not line:
                continue

            # a broken line is dropped
            try:
                relation = json.loads(line)
            except ValueError:
                dropped += 1
                continue

            paragraph = (relation.get("source_pdf"), relation.get("paragraph_index"))
            if paragraph in done:
                target.write(line + "\n")
            else:
                dropped += 1

    temporary.replace(raw_file)
    return dropped


# removes the clusters of an older run
def clear_clusters():
    config.CLUSTERS_DIR.mkdir(parents=True, exist_ok=True)
    for old in config.CLUSTERS_DIR.glob("cluster_*.json"):
        old.unlink()
    config.ISOLATED_FILE.unlink(missing_ok=True)


# saves one cluster in its own file
def save_cluster(cluster_id, relations):
    save_json(relations, config.CLUSTERS_DIR / f"cluster_{cluster_id}.json")


# loads every cluster by its number
def load_clusters():
    config.CLUSTERS_DIR.mkdir(parents=True, exist_ok=True)
    clusters = {}
    for cluster_file in sorted(config.CLUSTERS_DIR.glob("cluster_*.json")):
        cluster_id = int(cluster_file.stem.split("_")[1])
        clusters[cluster_id] = load_json(cluster_file, [])
    return clusters


# saves the relations that are in no cluster
def save_isolated(relations):
    save_json(relations, config.ISOLATED_FILE)


# loads the relations that are in no cluster
def load_isolated():
    return load_json(config.ISOLATED_FILE, [])


# turns the signature of a run into a valid folder name
def build_folder_name(signature):
    name = (signature or "unknown_run").strip().replace("/", "__").replace("\\", "__")

    # removes the characters that cannot be printed
    printable = ""
    for character in name:
        if character.isprintable():
            printable += character

    return printable or "unknown_run"


# returns a path that does not exist yet, adding (1), (2) and so on
def find_free_path(directory, name, suffix):
    candidate = directory / f"{name}{suffix}"
    if not candidate.exists():
        return candidate

    for number in range(1, 1000):
        candidate = directory / f"{name} ({number}){suffix}"
        if not candidate.exists():
            return candidate

    # after 1000 names I use the time to be unique
    return directory / f"{name} ({int(time.time())}){suffix}"
