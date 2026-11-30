# used libraries
import hashlib
import json
import re

import numpy

import config
import console
import embeddings
import language
import pdf_reader
import store


# kinds of file read from the corpus
SUPPORTED_SUFFIXES = {".pdf", ".txt", ".md"}

# smaller paragraphs and sentences are usually titles or noise
MIN_PARAGRAPH_CHARACTERS = 80
MIN_SENTENCE_CHARACTERS = 20

# passages returned for each text
PASSAGES_PER_CORPUS = 10

# when the way of splitting the files changes, this number
# goes up and the whole index is built again
CHUNKING_VERSION = 2
VERSION_KEY = "__chunking_version__"
MODEL_KEY = "__embedding_model__"

# size of each block read to compute the hash
HASH_BLOCK_SIZE = 1 << 20


# returns the corpora used, only the ontology corpus is
# read, any other folder inside rag/ is ignored
def list_corpus_names():
    if not build_corpus_dir(config.RAG_CORPUS).is_dir():
        return []
    return [config.RAG_CORPUS]


# folder with the files of the corpus
def build_corpus_dir(corpus):
    return config.RAG_DIR / corpus


# folder with the index of the corpus
def build_index_dir(corpus):
    return config.RAG_INDEX_DIR / corpus.replace(" ", "_").lower()


# file with the hash of each indexed file
def build_manifest_path(corpus):
    return build_index_dir(corpus) / "manifest.json"


# file with the passages
def build_chunks_path(corpus):
    return build_index_dir(corpus) / "chunks.jsonl"


# file with the vectors of the passages
def build_vectors_path(corpus):
    return build_index_dir(corpus) / "embeddings.npy"


# lists the files of the corpus, skipping the index and the readme
def list_source_files(corpus):
    root = build_corpus_dir(corpus)
    if not root.exists():
        return []

    files = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue
        if config.RAG_INDEX_DIR in path.parents:
            continue
        if path.parent == root and path.stem.upper() == "README":
            continue
        files.append(path)
    return files


# computes the sha256 of the file in blocks, so a big pdf
# does not need to be in memory all at once
def compute_file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        block = source.read(HASH_BLOCK_SIZE)
        while block:
            digest.update(block)
            block = source.read(HASH_BLOCK_SIZE)
    return digest.hexdigest()


# loads the manifest of the corpus
def load_manifest(corpus):
    return store.load_json(build_manifest_path(corpus), {})


# saves the hashes with the version and the model of the index
def save_manifest(corpus, hashes):
    manifest = dict(hashes)
    manifest[VERSION_KEY] = CHUNKING_VERSION
    manifest[MODEL_KEY] = config.EMBEDDING_MODEL
    store.save_json(manifest, build_manifest_path(corpus))


# loads the passages of the corpus
def load_chunks(corpus):
    path = build_chunks_path(corpus)
    if not path.exists():
        return []

    chunks = []
    with path.open("r", encoding="utf-8") as source:
        for line in source:
            line = line.strip()
            if line:
                chunks.append(json.loads(line))
    return chunks


# saves the passages, one per line
def save_chunks(corpus, chunks):
    build_index_dir(corpus).mkdir(parents=True, exist_ok=True)
    with build_chunks_path(corpus).open("w", encoding="utf-8") as target:
        for chunk in chunks:
            target.write(json.dumps(chunk, ensure_ascii=False) + "\n")


# loads the vectors, returning None when they are missing or broken
def load_vectors(corpus):
    path = build_vectors_path(corpus)
    if not path.exists():
        return None

    try:
        vectors = numpy.load(path)
    except (OSError, ValueError):
        return None

    if vectors.size:
        return vectors
    return None


# saves the vectors, removing the file when there are none
def save_vectors(corpus, vectors):
    build_index_dir(corpus).mkdir(parents=True, exist_ok=True)
    path = build_vectors_path(corpus)

    if vectors is None or len(vectors) == 0:
        path.unlink(missing_ok=True)
        return

    numpy.save(path, numpy.asarray(vectors, dtype=numpy.float32))


# reads the paragraphs of a pdf, txt or md file
def read_paragraphs_of_file(path):
    # the pdf has its own reader
    if path.suffix.lower() == ".pdf":
        found = pdf_reader.read_paragraphs(path, min_characters=MIN_PARAGRAPH_CHARACTERS)
        paragraphs = []
        for text, page in found:
            paragraphs.append(text)
        return paragraphs

    try:
        raw = path.read_text(encoding="utf-8", errors="ignore")
    except OSError as error:
        console.show_warning(f"RAG: could not read '{path}': {error}")
        return []

    # in text files a blank line separates the paragraphs
    paragraphs = []
    for block in re.split(r'\n\s*\n', raw):
        paragraph = " ".join(block.split())
        if len(paragraph) >= MIN_PARAGRAPH_CHARACTERS:
            paragraphs.append(paragraph)
    return paragraphs


# reads the sentences of a file, each sentence is one passage
def read_sentences_of_file(path):
    sentences = []
    for paragraph in read_paragraphs_of_file(path):
        for sentence in language.split_into_sentences(paragraph):
            if len(sentence) >= MIN_SENTENCE_CHARACTERS:
                sentences.append(sentence)
    return sentences


# removes the version and the model from the manifest and
# empties it when they changed, so everything is indexed again
def check_manifest(corpus, manifest):
    if manifest.pop(VERSION_KEY, None) != CHUNKING_VERSION:
        if manifest:
            console.show_info(f"RAG[{corpus}]: chunking changed; reindexing every file.")
        manifest = {}

    indexed_model = manifest.pop(MODEL_KEY, None)
    if manifest and indexed_model != config.EMBEDDING_MODEL:
        console.show_info(f"RAG[{corpus}]: embedding model changed ('{indexed_model}' -> "
                          f"'{config.EMBEDDING_MODEL}'); recomputing the whole index.")
        manifest = {}

    return manifest


# clears the index of a corpus that has no files anymore
def clear_empty_index(corpus, manifest):
    has_index = build_chunks_path(corpus).exists() or build_vectors_path(corpus).exists()
    if manifest or has_index:
        console.show_info(f"RAG[{corpus}]: folder is empty; clearing the existing index.")
        save_manifest(corpus, {})
        save_chunks(corpus, [])
        save_vectors(corpus, None)
    else:
        console.show_detail(f"RAG[{corpus}]: no material; continuing without this corpus.")


# returns the names whose hash is different from the manifest
def find_changed_files(hashes, manifest):
    changed = set()
    for name, digest in hashes.items():
        if manifest.get(name) != digest:
            changed.add(name)
    return changed


# turns the changed files into passages and their texts
def build_new_chunks(root, changed_files):
    new_chunks = []
    new_texts = []
    for path in changed_files:
        name = str(path.relative_to(root))
        sentences = read_sentences_of_file(path)
        console.show_detail(f"  {name}: {len(sentences)} passage(s)")
        for position, text in enumerate(sentences):
            new_chunks.append({"source_file": name, "chunk_index": position, "text": text})
            new_texts.append(text)
    return new_chunks, new_texts


# updates the index of the corpus, encoding again only the
# files that are new or changed since the last run
def update_index(corpus):
    root = build_corpus_dir(corpus)
    files = list_source_files(corpus)
    manifest = check_manifest(corpus, load_manifest(corpus))

    # the corpus has no files
    if not files:
        clear_empty_index(corpus, manifest)
        return [], None

    # computes the hash of each file
    hashes = {}
    for path in files:
        hashes[str(path.relative_to(root))] = compute_file_hash(path)

    changed = find_changed_files(hashes, manifest)
    removed = set(manifest) - set(hashes)

    # loads the index and checks if the passages match the vectors
    chunks = load_chunks(corpus)
    vectors = load_vectors(corpus)
    healthy = vectors is not None and len(chunks) == len(vectors)

    # nothing to do
    if not changed and not removed and healthy:
        console.show_info(f"RAG[{corpus}]: index up to date — {len(chunks)} passage(s).")
        return chunks, vectors

    # a broken index is built again from the start
    if not healthy:
        changed = set(hashes)
        removed = set()
        chunks = []
        vectors = None

    stale = changed | removed

    # keeps the passages of the files that did not change
    kept_positions = []
    kept_chunks = []
    for position, chunk in enumerate(chunks):
        if chunk["source_file"] not in stale:
            kept_positions.append(position)
            kept_chunks.append(chunk)

    if vectors is not None and kept_positions:
        kept_vectors = vectors[kept_positions]
    else:
        kept_vectors = None

    # lists the files that need to be read again
    changed_files = []
    for path in files:
        if str(path.relative_to(root)) in changed:
            changed_files.append(path)

    console.show_info(f"RAG[{corpus}]: {len(changed_files)} new/changed and {len(removed)} "
                      "removed file(s); updating the index.")

    # reads and encodes the new passages
    new_chunks, new_texts = build_new_chunks(root, changed_files)
    new_vectors = None
    if new_texts:
        embeddings.load_encoder()
        console.update_status(step="Indexing the RAG corpora",
                              unit=f"{corpus}: {len(new_texts)} passages", force=True)
        new_vectors = embeddings.encode_documents(new_texts)

    # joins the kept vectors with the new ones
    if kept_vectors is not None and new_vectors is not None:
        all_vectors = numpy.concatenate([kept_vectors, new_vectors], axis=0)
    elif new_vectors is not None:
        all_vectors = new_vectors
    else:
        all_vectors = kept_vectors

    all_chunks = kept_chunks + new_chunks

    # saves the index
    save_manifest(corpus, hashes)
    save_chunks(corpus, all_chunks)
    save_vectors(corpus, all_vectors)

    console.show_info(f"RAG[{corpus}]: index updated — {len(all_chunks)} passage(s) from "
                      f"{len(files)} file(s).")
    return all_chunks, all_vectors


# updates the index of every corpus
def update_all_indexes():
    corpora = list_corpus_names()
    if not corpora:
        console.show_info(f"RAG: rag/{config.RAG_CORPUS}/ not found; running without "
                          "retrieved context.")
        return {}

    indexes = {}
    for corpus in corpora:
        indexes[corpus] = update_index(corpus)
    return indexes


# returns, for each text, the closest passages above the minimum score
def find_closest_passages(texts, chunks, vectors, query_vectors):
    # without an index every text gets an empty list
    if not chunks or vectors is None or len(vectors) == 0:
        results = []
        for text in texts:
            results.append([])
        return results

    # the vectors are normalized, so the product is the cosine
    scores = query_vectors @ vectors.T

    # loop over the texts, from the best passage to the worst
    results = []
    for row in scores:
        picked = []
        for position in numpy.argsort(-row)[:PASSAGES_PER_CORPUS]:
            score = float(row[position])
            if score < config.RAG_MIN_SCORE:
                break
            chunk = chunks[position]
            picked.append({
                "text": chunk["text"],
                "source_file": chunk["source_file"],
                "score": score,
            })
        results.append(picked)
    return results


# returns, for each text, the passages found in each corpus
def retrieve_passages(texts, indexes):
    if not texts:
        return []

    # without indexes every text gets an empty dictionary
    if not indexes:
        found = []
        for text in texts:
            found.append({})
        return found

    query_vectors = embeddings.encode_queries(texts)

    # searches each corpus
    per_corpus = {}
    for corpus, (chunks, vectors) in indexes.items():
        per_corpus[corpus] = find_closest_passages(texts, chunks, vectors, query_vectors)

    # groups the results by text
    found = []
    for position in range(len(texts)):
        passages = {}
        for corpus, results in per_corpus.items():
            passages[corpus] = results[position]
        found.append(passages)
    return found
