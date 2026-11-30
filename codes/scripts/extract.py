# used libraries
import json
import re
import sys
import time
from pathlib import Path

# lets the stage run alone and still find the other scripts
sys.path.insert(0, str(Path(__file__).resolve().parent))

import config
import console
import embeddings
import language
import local_models
import ollama
import pdf_reader
import prompts
import rag
import rebel
import relations
import store


# seconds between two snippets
PAUSE_BETWEEN_SNIPPETS = 1

# the reading answers six questions per entity before it marks it, so it needs room
MAX_READING_TOKENS = 3000

# limits of what the reading keeps
MAX_VERBS = 8
MAX_LINKS = 6
MAX_ENTITIES = 6
MAX_READING_CHARS = 600
MAX_ONTOLOGY_CHARS = 900
MAX_ENTITY_NOTE_CHARS = 160
MAX_TESTS_CHARS = 480

# a line of the reading, as "label: text"
READING_LABEL = re.compile(r"^\W*(verbs|entity|reading|links|ontology|ask|what|change|same|whole|needs|kind)"
                           r"\s*[:\-–]\s*(.*)$", re.IGNORECASE)

# the questions the reading answers about an entity before it marks it, in their order
TEST_LABELS = ("what", "change", "same", "whole", "needs", "kind")
READING_LINK = re.compile(r"^([^|]+)\|([^|]+)\|([^|]+)$")

# the ontoclean marks of an entity: rigidity, identity (+O when it supplies
# its own), unity and dependence, each with the sign +, - or ~
METAPROPERTY = re.compile(r"([+\-~−])\s*([RIOUD])\b")

# answers that mean nothing was found
EMPTY_ANSWERS = ("none", "nenhum", "n/a", "-", "—", "")


# counters of the readings
reading_counts = {
    "readings": 0,
    "unusable": 0,
    "dropped_links": 0,
    "dropped_entities": 0,
}

# the reading of the last snippet, every class of a snippet uses the same one
last_snippet = None
last_notes = ""


# sets every counter to zero
def reset_counts():
    relations.reset_counts()
    for key in reading_counts:
        reading_counts[key] = 0


# returns the counters for the summary, only the ones that happened
def build_counts_summary():
    pairs = list(relations.build_counts_summary())

    if reading_counts["readings"]:
        pairs.append(("Snippet readings", reading_counts["readings"]))
    if reading_counts["unusable"]:
        pairs.append(("Readings with nothing usable", reading_counts["unusable"]))
    if reading_counts["dropped_links"]:
        pairs.append(("Links dropped (not in the snippet)", reading_counts["dropped_links"]))
    if reading_counts["dropped_entities"]:
        pairs.append(("Entities dropped (not in the snippet or unmarked)",
                      reading_counts["dropped_entities"]))

    return pairs


# checks if the reading of the snippet is turned on
def is_reading_on():
    return config.read_current_options().use_reading


# returns the notes of the snippet, reading it only once
def build_notes_for(snippet, annotated_text=None):
    global last_snippet, last_notes

    if not is_reading_on() or not snippet or not snippet.strip():
        return ""

    if snippet == last_snippet:
        return last_notes

    last_snippet = snippet
    last_notes = read_snippet(snippet, annotated_text)
    return last_notes


# asks the model to read the snippet and returns the notes that
# can be checked against it, a failed reading only returns no notes
def read_snippet(snippet, annotated_text=None):
    if annotated_text is not None:
        text = annotated_text
    else:
        text = snippet

    annotated = config.read_current_options().use_annotation
    prompt = prompts.build_reading_prompt(text, annotated=annotated)

    # asks the model
    reading_counts["readings"] += 1
    try:
        answer = ollama.ask_ollama(prompt, max_tokens=MAX_READING_TOKENS)
    except ollama.TruncatedAnswer as error:
        reading_counts["unusable"] += 1
        console.show_once("reading-truncated",
                          f"A snippet reading was cut off before any line arrived; extraction "
                          f"continues without notes. {error}", console.show_warning)
        return ""
    except Exception as error:
        reading_counts["unusable"] += 1
        console.show_once("reading-failed",
                          f"The snippet reading failed ({error}); extraction continues without "
                          "notes.", console.show_warning)
        return ""
    finally:
        ollama.count_operation("snippet reading")

    # keeps only what is in the snippet
    notes = build_notes_from_answer(answer, snippet)
    if not notes:
        reading_counts["unusable"] += 1
        console.show_detail(f"Nothing usable in the snippet reading; extracting without notes. "
                            f"It began: {str(answer)[:120]!r}")
    return notes


# returns the first line under each label, except "entity", which comes
# once per entity, each one with the answers written just before it
def read_labelled_lines(answer):
    found = {"entity": []}
    answers = []
    for line in relations.strip_reasoning(answer).splitlines():
        match = READING_LABEL.match(line.strip())
        if not match:
            continue
        label = match.group(1).lower()
        text = match.group(2).strip()

        # "ask" starts the questions of a new entity
        if label == "ask":
            answers = []
        elif label in TEST_LABELS:
            if text:
                answers.append(label.capitalize() + ": " + text.rstrip(".") + ".")
        elif label == "entity":
            found["entity"].append((text, " ".join(answers)))
            answers = []
        else:
            found.setdefault(label, text)
    return found


# keeps the verbs that are in the snippet, without repeating
def keep_verbs_in_snippet(raw, snippet):
    kept = []
    seen = set()

    for item in raw.split(";"):
        item = item.strip().strip('"').strip()
        if not item or item.lower() in EMPTY_ANSWERS:
            continue
        if not relations.is_in_source(item, snippet):
            continue
        if item.lower() in seen:
            continue

        seen.add(item.lower())
        kept.append(item)
        if len(kept) >= MAX_VERBS:
            break

    return kept


# keeps the links "subject | cue | object" whose two ends are in the snippet
def keep_links_in_snippet(raw, snippet):
    kept = []
    seen = set()

    for entry in raw.split(";"):
        entry = entry.strip()
        if not entry or entry.lower() in EMPTY_ANSWERS:
            continue

        # the link must have three parts
        match = READING_LINK.match(entry)
        if not match:
            reading_counts["dropped_links"] += 1
            continue

        subject = match.group(1).strip()
        cue = match.group(2).strip()
        target = match.group(3).strip()
        if not (subject and cue and target):
            reading_counts["dropped_links"] += 1
            continue

        # the ends must be in the snippet
        if not (relations.is_in_source(subject, snippet)
                and relations.is_in_source(target, snippet)):
            reading_counts["dropped_links"] += 1
            continue

        key = (subject.lower(), target.lower())
        if key in seen:
            continue

        seen.add(key)
        kept.append(f"{subject} | {cue} | {target}")
        if len(kept) >= MAX_LINKS:
            break

    return kept


# reads the ontoclean marks, in the order R, I, U, D
def read_metaproperties(raw):
    marks = {}
    for sign, letter in METAPROPERTY.findall(raw):
        if sign == "−":
            sign = "-"

        # +O is the identity mark of a property that supplies its own criterion
        if letter == "O":
            key = "I"
        else:
            key = letter
        marks.setdefault(key, sign + letter)

    ordered = []
    for key in "RIUD":
        if key in marks:
            ordered.append(marks[key])
    return " ".join(ordered)


# keeps the entities named in the snippet that have at least one ontoclean mark
def keep_entities_in_snippet(lines, snippet):
    kept = []
    seen = set()

    for line, answers in lines:
        parts = []
        for part in line.split("|"):
            parts.append(part.strip())
        entity = parts[0].strip('"').strip()
        if not entity or entity.lower() in EMPTY_ANSWERS or entity.lower() in seen:
            continue
        if not relations.is_in_source(entity, snippet):
            reading_counts["dropped_entities"] += 1
            continue

        # the marks
        if len(parts) > 1:
            marks = read_metaproperties(parts[1])
        else:
            marks = ""
        if not marks:
            reading_counts["dropped_entities"] += 1
            continue

        # the entity, its marks and its notes that are not empty
        written = [entity, marks]
        for part in parts[2:4]:
            note = trim_reading(part, MAX_ENTITY_NOTE_CHARS)
            if note:
                written.append(note)

        seen.add(entity.lower())
        kept.append((" | ".join(written), trim_reading(answers, MAX_TESTS_CHARS)))
        if len(kept) >= MAX_ENTITIES:
            break

    return kept


# cuts the text at the last sentence or clause that fits in the limit
def trim_reading(raw, limit=MAX_READING_CHARS):
    text = " ".join(raw.split())
    if len(text) <= limit:
        return text

    cut = text[:limit]
    end = max(cut.rfind(". "), cut.rfind("; "))
    if end > 0:
        return cut[:end + 1].strip()
    return cut.rsplit(" ", 1)[0].strip()


# builds the notes given to the extraction from the reading
def build_notes_from_answer(answer, snippet):
    lines = read_labelled_lines(answer)

    verbs = keep_verbs_in_snippet(lines.get("verbs", ""), snippet)
    entities = keep_entities_in_snippet(lines["entity"], snippet)
    reading = trim_reading(lines.get("reading", ""))
    links = keep_links_in_snippet(lines.get("links", ""), snippet)
    ontology = trim_reading(lines.get("ontology", ""), MAX_ONTOLOGY_CHARS)
    if ontology.lower().strip(" .") in EMPTY_ANSWERS:
        ontology = ""

    # without a reading and without links there is nothing to give
    if not reading and not links:
        return ""

    block = []
    if verbs:
        block.append("Verbs: " + "; ".join(verbs))
    for entity, answers in entities:
        block.append("Entity: " + entity)
        if answers:
            block.append("Tests: " + answers)
    if reading:
        block.append("Reading: " + reading)
    if links:
        block.append("Links: " + "; ".join(links))
    else:
        block.append("Links: none")

    # without links there is nothing for the ontological judgement to be about
    if ontology and links:
        block.append("Ontology: " + ontology)

    return "\n".join(block)


# adds the verbs spacy found to the snippet, when the annotation is on
def annotate_snippet(snippet):
    if not config.read_current_options().use_annotation:
        return snippet

    # I used try so a missing spacy model only sends the raw text
    try:
        return language.annotate_text(snippet)
    except Exception as error:
        console.show_once("annotation-unavailable",
                          f"Linguistic annotation unavailable ({error}); sending the raw text "
                          "instead.", console.show_warning)
        return snippet


# writes in each relation the prompt and the answer it came from
def record_source(found, capture, prompt, notes=""):
    for relation in found:
        relation["prompt"] = capture.get("prompt") or prompt
        relation["model_output"] = capture.get("answer")
        if notes:
            relation["snippet_reading"] = notes
    return found


# asks for the relations of one class in the snippet
def ask_for_class(snippet, category, passages, annotated, notes):
    relation_type = category[0]
    prompt = prompts.build_class_extraction_prompt(
        annotated, category, passages=passages,
        annotated=config.read_current_options().use_annotation, notes=notes,
    )

    capture = {}
    found = relations.ask_for_relations(
        prompt, expected_type=relation_type, source_text=snippet,
        kind="extraction", capture=capture,
    )
    return record_source(found, capture, prompt, notes)


# asks for the relations of any class in the snippet
def ask_openly(snippet, passages, annotated, notes):
    prompt = prompts.build_open_extraction_prompt(
        annotated, passages=passages,
        annotated=config.read_current_options().use_annotation, notes=notes,
    )

    capture = {}
    found = relations.ask_for_relations(
        prompt, expected_type=None, source_text=snippet, free_type=True,
        kind="extraction", capture=capture,
    )
    return record_source(found, capture, prompt, notes)


# checks if the relation joins the same two entities as the rebel triple
def is_about_candidate(relation, triple):
    parts = []
    for part in relation.get("usage_example", "").split("|"):
        parts.append(part.strip())
    if len(parts) != 3:
        return False

    subject, predicate, target = parts
    head = triple.get("head", "")
    tail = triple.get("tail", "")

    # the entities may come in either order
    same_order = (relations.is_same_entity(subject, head)
                  and relations.is_same_entity(target, tail))
    other_order = (relations.is_same_entity(subject, tail)
                   and relations.is_same_entity(target, head))
    return same_order or other_order


# asks the model to complete a triple proposed by rebel, dropping the
# answers about other entities
def ask_to_complete(snippet, triple, passages):
    use_classes = config.read_current_options().use_classes
    prompt = prompts.build_triple_completion_prompt(
        snippet, triple, passages=passages, use_classes=use_classes
    )

    capture = {}
    found = relations.ask_for_relations(
        prompt, expected_type=None, source_text=snippet, free_type=not use_classes,
        kind="triple completion", capture=capture,
    )

    candidate = f"{triple.get('head', '')} | {triple.get('type', '')} | {triple.get('tail', '')}"

    kept = []
    for relation in found:
        if not is_about_candidate(relation, triple):
            relations.counts["off_candidate"] += 1
            console.show_detail(f"Dropped: the model answered about "
                                f"'{relation.get('usage_example')}' instead of the candidate "
                                f"'{candidate}'.")
            continue

        relation["prompt"] = capture.get("prompt") or prompt
        relation["model_output"] = capture.get("answer")
        relation["rebel_triplet"] = candidate
        kept.append(relation)

    return kept


# returns the triples of rebel whose two ends are in the snippet
def find_rebel_candidates(snippet):
    proposed = rebel.extract_triples(snippet)

    grounded = []
    for triple in proposed:
        if (relations.is_in_source(triple.get("head", ""), snippet)
                and relations.is_in_source(triple.get("tail", ""), snippet)):
            grounded.append(triple)

    console.show_detail(f"REBEL proposed {len(proposed)} triple(s), "
                        f"{len(proposed) - len(grounded)} not grounded in the text, "
                        f"{len(grounded)} going to the model.")
    return grounded


# gives the relations of the snippet one by one, as each request answers,
# I used yield so each relation is written to the file as soon as it comes
def extract_relations_from(snippet, passages=None, on_request=None):
    if not snippet or not snippet.strip():
        return

    options = config.read_current_options()

    # rebel proposes the triples and the model completes each one
    if options.uses_rebel:
        triples = find_rebel_candidates(snippet)
        for position, triple in enumerate(triples, start=1):
            if on_request is not None:
                on_request(f"{triple.get('head', '')} → {triple.get('tail', '')}",
                           position, len(triples))
            yield from ask_to_complete(snippet, triple, passages)
        return

    annotated = annotate_snippet(snippet)
    categories = prompts.read_categories()

    # counts the requests of the snippet
    if options.use_classes:
        extraction_requests = len(categories)
    else:
        extraction_requests = 1

    if is_reading_on():
        reading_requests = 1
    else:
        reading_requests = 0

    total = extraction_requests + reading_requests

    # reads the snippet
    if reading_requests and on_request is not None:
        on_request("reading the snippet", 1, total)
    notes = build_notes_for(snippet, annotated)

    # one open request
    if not options.use_classes:
        if on_request is not None:
            on_request("open extraction", total, total)
        yield from ask_openly(snippet, passages, annotated, notes)
        return

    # one request per class
    for position, category in enumerate(categories, start=1):
        if on_request is not None:
            on_request(category[0], position + reading_requests, total)
        yield from ask_for_class(snippet, category, passages, annotated, notes)


# returns how many requests each snippet takes, or None with rebel,
# where it depends on the triples found
def count_requests_per_snippet():
    options = config.read_current_options()
    if options.uses_rebel:
        return None

    if options.use_classes:
        asked = len(prompts.read_categories())
    else:
        asked = 1

    if is_reading_on():
        return asked + 1
    return asked


# loads what the extraction needs and returns the indexes of the rag
def prepare_models(options):
    indexes = {}

    # updates the rag index and frees the encoder right after
    if options.use_rag:
        local_models.free_gpu_for_embeddings()
        embeddings.load_encoder()
        try:
            indexes = rag.update_all_indexes()
        finally:
            embeddings.unload_encoder()

    if options.use_annotation or options.by_sentence:
        language.prepare_pipeline()

    if options.uses_rebel:
        rebel.prepare_rebel()

    return indexes


# splits the paragraph into sentences that are long enough, with
# spacy or by punctuation, and keeps the paragraph when none is
def split_into_sentences(paragraph):
    try:
        sentences = language.split_into_sentences(paragraph)
    except Exception as error:
        console.show_once("sentence-split-fallback",
                          f"spaCy could not split the sentences ({error}); falling back to "
                          "punctuation.", console.show_warning)
        sentences = relations.split_into_sentences(paragraph)

    kept = []
    for text in sentences:
        if len(text) >= config.MIN_SENTENCE_CHARACTERS:
            kept.append(text)

    return kept or [paragraph]


# returns the snippets of the pdf, paragraphs or sentences, with their pages
def build_snippets(pdf_path, options):
    paragraphs = pdf_reader.read_paragraphs(pdf_path)
    if not options.by_sentence:
        return paragraphs

    snippets = []
    for paragraph, page_number in paragraphs:
        for sentence in split_into_sentences(paragraph):
            snippets.append((sentence, page_number))
    return snippets


# returns the passages of the rag for each text
def retrieve_context(texts, indexes):
    # only the corpora with an index
    usable = {}
    for corpus, (chunks, vectors) in (indexes or {}).items():
        if chunks and vectors is not None:
            usable[corpus] = (chunks, vectors)

    if not usable:
        empty = []
        for text in texts:
            empty.append({})
        return empty

    console.show_detail(f"RAG: retrieving up to {rag.PASSAGES_PER_CORPUS} sentences scoring "
                        f"at least {config.RAG_MIN_SCORE} from {', '.join(usable)} for "
                        f"{len(texts)} snippet(s).")
    local_models.free_gpu_for_embeddings()
    try:
        passages = rag.retrieve_passages(texts, usable)
    finally:
        embeddings.unload_encoder()
    return passages


# returns the corpus, file and score of each passage, kept with the relation
def build_rag_sources(passages):
    sources = []
    for corpus, items in (passages or {}).items():
        for item in items:
            sources.append({
                "corpus": corpus,
                "file": item["source_file"],
                "score": round(item["score"], 3),
            })
    return sources


# extracts the relations of one pdf, skipping the snippets already done,
# and returns the relations found so far in the run
def extract_pdf(pdf_path, position, pdf_count, raw_file, indexes, done, signature,
                total_so_far, started_at, options):
    snippets = build_snippets(pdf_path, options)
    if not snippets:
        console.show_warning(f"No text found in {pdf_path.name}; skipping it.")
        return total_so_far

    word = options.unit_word

    # the snippets that are not in the checkpoint
    pending = []
    for number, (text, page) in enumerate(snippets, start=1):
        if (pdf_path.name, number) not in done:
            pending.append((number, text, page))

    already_done = len(snippets) - len(pending)

    if not pending:
        console.show_info(f"{pdf_path.name}: all {len(snippets)} {word}(s) already done.")
        return total_so_far

    if already_done:
        console.show_info(f"{pdf_path.name}: {len(snippets)} {word}(s), {already_done} already "
                          f"done, {len(pending)} to do.")
    else:
        console.show_info(f"{pdf_path.name}: {len(snippets)} {word}(s).")

    # the passages of every pending snippet at once
    texts = []
    for number, text, page in pending:
        texts.append(text)
    passages = retrieve_context(texts, indexes)
    requests_total = count_requests_per_snippet()

    # loop over the pending snippets
    for place, (number, snippet, page_number) in enumerate(pending):
        if requests_total is None:
            unit = "reading…"
        else:
            unit = f"0/{requests_total}"

        console.update_status(
            document=pdf_path.name,
            document_position=f"{position}/{pdf_count}",
            paragraph=f"{number}/{len(snippets)} {word}",
            unit=unit,
            relations=total_so_far,
            elapsed=console.format_elapsed_since(started_at),
            force=True,
        )

        # shows the request being made in the status line
        def show_request(label, request_number, request_total):
            console.update_status(unit=f"{request_number}/{request_total} {label}",
                                  elapsed=console.format_elapsed_since(started_at))

        # writes each relation as soon as it comes
        for relation in extract_relations_from(snippet, passages=passages[place],
                                               on_request=show_request):
            relation.update(
                source_pdf=pdf_path.name,
                source_page=page_number,
                paragraph_index=number,
                level=options.unit,
                query_text=snippet,
                rag_sources=build_rag_sources(passages[place]),
            )
            raw_file.write(json.dumps(relation, ensure_ascii=False) + "\n")
            raw_file.flush()

            total_so_far += 1
            console.update_status(relations=total_so_far)

        # marks the snippet as done in the checkpoint
        store.append_extraction_progress({
            "signature": signature,
            "source_pdf": pdf_path.name,
            "paragraph_index": number,
            "paragraph_total": len(snippets),
        })

        time.sleep(PAUSE_BETWEEN_SNIPPETS)

    return total_so_far


# reads the checkpoint and returns the snippets done, whether the run
# resumes and whether the extraction was already finished
def load_checkpoint(options, signature):
    # the user asked to start over
    if options.restart:
        console.show_info("Starting from scratch: the previous checkpoint is discarded.")
        store.reset_extraction_progress()
        return set(), False, False

    done, finished = store.load_extraction_progress(signature)

    # finished before
    if finished and config.RAW_FILE.exists():
        return done, False, True

    # stopped in the middle, the relations of unfinished snippets are dropped
    if done and config.RAW_FILE.exists():
        dropped = store.drop_unfinished_paragraphs(done)
        console.show_info(f"Resuming: {len(done)} {options.unit_word}(s) already in the "
                          "checkpoint.")
        if dropped:
            console.show_detail(f"{dropped} line(s) from unfinished {options.unit_word}s were "
                                f"dropped from {config.RAW_FILE.name} and will be extracted "
                                "again.")
        return done, True, False

    # the checkpoint has no raw file to go with it
    if done and not config.RAW_FILE.exists():
        console.show_warning(f"{config.RAW_FILE.name} is gone; the checkpoint was discarded "
                             "and extraction restarts.")

    store.reset_extraction_progress()
    return set(), False, False


# runs the extract stage and returns True or False
def run(options=None):
    options = options or config.read_current_options()
    signature = options.build_extraction_signature()

    # checks the pdfs
    if not config.PAPERS_DIR.exists():
        console.show_error(f"{config.PAPERS_DIR} not found.")
        return False

    pdf_files = sorted(config.PAPERS_DIR.glob("*.pdf"))
    if not pdf_files:
        console.show_error(f"No PDF found in {config.PAPERS_DIR}.")
        return False

    config.RESULT_DIR.mkdir(parents=True, exist_ok=True)
    done, resuming, finished = load_checkpoint(options, signature)

    # a finished extraction only reads the new pdfs
    if finished:
        read_before = set()
        for pdf, number in done:
            read_before.add(pdf)

        new = []
        for path in pdf_files:
            if path.name not in read_before:
                new.append(path.name)

        if not new:
            console.show_info(f"Extraction already complete for this configuration: "
                              f"{store.count_lines(config.RAW_FILE)} relation(s) in "
                              f"{config.RAW_FILE.name}. Reusing them and moving on.")
            console.show_detail("Use --restart to extract again.")
            return True

        console.show_info(f"Extraction was complete, but {len(new)} PDF(s) are new in "
                          f"{config.PAPERS_DIR.name}/; extracting only those.")
        resuming = True

    reset_counts()
    started_at = time.time()
    found_total = 0

    # a resumed run adds to the raw file
    if resuming:
        how = "a"
    else:
        how = "w"

    # extracts every pdf and releases the models even when it fails
    try:
        indexes = prepare_models(options)
        console.show_info(f"Extracting from {len(pdf_files)} PDF(s), "
                          f"one request per {options.unit_word}…")

        with config.RAW_FILE.open(how, encoding="utf-8") as raw_file:
            for position, pdf_path in enumerate(pdf_files, start=1):
                found_total = extract_pdf(
                    pdf_path, position, len(pdf_files), raw_file, indexes, done, signature,
                    found_total, started_at, options,
                )
    finally:
        console.clear_status()
        local_models.release_everything()

    store.append_extraction_progress({"signature": signature, "event": "finished"})

    # shows the summary
    console.show_success(f"Extraction finished in {console.format_elapsed_since(started_at)}.")
    console.show_summary([
        ("Relations this run", found_total),
        ("Relations in file", store.count_lines(config.RAW_FILE)),
        *build_counts_summary(),
        ("Saved to", config.RAW_FILE.name),
    ])
    return True


if __name__ == "__main__":
    sys.exit(config.run_single_stage(run, "extract"))
