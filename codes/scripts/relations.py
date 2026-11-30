# used libraries
import ast
import difflib
import json
import re
import time
from collections import defaultdict

import config
import console
import ollama
import prompts
import tree


# fields every relation needs
RELATION_FIELDS = ("name", "description", "definition", "relation_type", "usage_example")

# the argument of the model for each field above, written with them, it
# is optional, a relation without it is kept, and one field is enough
RATIONALE_KEY = "rationale"
MAX_RATIONALE_CHARS = 400

# the part of the chunk the model quoted as stating the relation, kept as
# the chunk spells it, the model only points at it, so the chunk is never
# rewritten, a quote not found in the chunk is dropped but the relation stays
EVIDENCE_KEY = "evidence"

# where one occurrence was read and how it was asked for, they travel with its chunk
EVIDENCE_FIELDS = ("source_pdf", "source_page", "paragraph_index", "level", "query_text",
                   EVIDENCE_KEY, "rag_sources", "snippet_reading", "prompt", "model_output")

# words are compared by their first letters, so "deposits" finds "deposited"
STEM_LENGTH = 5

# lower snake_case name of one to three words
NAME_PATTERN = re.compile(r"^[a-z]+(?:_[a-z]+){0,2}$")

# size of the description and of the definition
MAX_DESCRIPTION_SENTENCES = 1
MAX_DESCRIPTION_CHARS = 250
MAX_DEFINITION_SENTENCES = 3
MAX_DEFINITION_CHARS = 400

# words the model copies from the schema instead of the text
PLACEHOLDER_WORDS = {"subject", "predicate", "object", "entity", "entity a", "entity b"}

# words that point at an entity without naming it, a subject or object
# made only of these is a pronoun, not an entity copied from the chunk
CONTENTLESS_WORDS = {
    "it", "its", "they", "them", "their", "this", "that", "these", "those", "he", "she",
    "we", "us", "which", "who", "whom", "one", "ones", "the", "a", "an", "such", "both",
    "each", "former", "latter", "here", "there", "same", "other", "others",
}

# parthood names belong to the mereological class
MEREOLOGICAL_CLASS = "Mereological Relations"
PARTHOOD_NAME = re.compile(r"(^|_)part_of$|^has_part")

# relations shown in one merge request
MERGE_BATCH_SIZE = 10

# layer of a relation, a merge of layer N makes a relation of layer N + 1
LAYER_KEY = "merge_layer"
FIRST_LAYER = 1

# marks a text that is not json at all, since None is a valid json value
NOTHING_PARSED = object()

# quotation marks and dashes made plain before the evidence is looked for
QUOTE_VARIANTS = str.maketrans({"“": '"', "”": '"', "„": '"', "‘": "'", "’": "'",
                                "‐": "-", "‑": "-", "–": "-", "—": "-"})
ELLIPSIS = re.compile(r"\.\.\.|…")

# a flat list between brackets, like the numbers of a selection answer
LIST_PATTERN = re.compile(r"\[[^\[\]]*\]")
QUOTE_EDGES = " \"'.,;:"

# reasoning some models write before the answer
REASONING_BLOCK = re.compile(
    r"<\s*(think|thinking|reasoning|analysis)\s*>.*?<\s*/\s*\1\s*>", re.DOTALL | re.IGNORECASE
)
REASONING_OPEN = re.compile(r"<\s*(think|thinking|reasoning|analysis)\s*>", re.IGNORECASE)
REASONING_CLOSE = re.compile(r"<\s*/\s*(think|thinking|reasoning|analysis)\s*>", re.IGNORECASE)


# counters of the requests of a stage
counts = {
    "requests": 0,
    "unreadable": 0,
    "truncated": 0,
    "off_candidate": 0,
}


# sets every counter to zero
def reset_counts():
    for key in counts:
        counts[key] = 0


# returns the counters for the summary, only the ones that happened
def build_counts_summary():
    pairs = [("Model requests", counts["requests"])]
    if counts["unreadable"]:
        pairs.append(("Unreadable answers", counts["unreadable"]))
    if counts["truncated"]:
        pairs.append(("Truncated answers", counts["truncated"]))
    if counts["off_candidate"]:
        pairs.append(("Answers about another candidate", counts["off_candidate"]))
    return pairs


# keeps only the letters, numbers and spaces, in lower case
def strip_to_plain_text(text):
    if not text:
        return ""

    kept = ""
    for character in str(text).lower():
        if character.isalnum() or character.isspace():
            kept += character
    return " ".join(kept.split())


# replaces anything that is not a letter, number or space by a space
def strip_to_words(text):
    return re.sub(r"[^a-z0-9\s]", " ", str(text or "").lower())


# turns the name into lower snake_case with at most three words
def build_snake_name(name):
    if not isinstance(name, str):
        return ""

    cleaned = name.strip().lower().replace(" ", "_").replace("-", "_")
    cleaned = re.sub(r"[^a-z_]", "", cleaned)

    words = []
    for word in cleaned.split("_"):
        if word:
            words.append(word)
    return "_".join(words[:3])


# splits the text into sentences, and at the semicolons when asked
def split_into_sentences(text, split_on_semicolon=False):
    if split_on_semicolon:
        pattern = r"(?<=[.!?])\s+|;\s+"
    else:
        pattern = r"(?<=[.!?])\s+"

    sentences = []
    for part in re.split(pattern, str(text or "").strip()):
        if part.strip():
            sentences.append(part.strip())
    return sentences


# keeps the first sentences that fit, cutting the last one at a
# comma, a semicolon or a space when even one sentence is too long
def condense(text, max_sentences, max_chars, split_on_semicolon=False):
    sentences = split_into_sentences(text, split_on_semicolon=split_on_semicolon)
    if not sentences:
        return ""

    # adds sentences while they fit
    kept = sentences[0]
    for sentence in sentences[1:max_sentences]:
        if len(kept) + 1 + len(sentence) > max_chars:
            break
        kept = f"{kept} {sentence}"

    if len(kept) <= max_chars:
        return kept

    # cuts at a separator in the last part of the window
    window = kept[:max_chars]
    cut = ""
    for separator in ("; ", ", "):
        position = window.rfind(separator)
        if position >= max_chars * 0.6:
            cut = window[:position]
            break

    # otherwise cuts at the last space
    if not cut:
        cut = window.rsplit(" ", 1)[0]

    cut = cut.rstrip(" ,;:-—")
    if cut.endswith((".", "!", "?")):
        return cut
    return f"{cut}."


# turns "a, b, c" or "a - b - c" into "a | b | c"
def tidy_usage_example(value):
    if not isinstance(value, str):
        return ""

    value = value.strip()
    if value.count("|") == 2:
        return value

    separator = r'([|–—,;]\s*|\s+[-–—]\s+|\s*,\s*|\s*;\s*)'
    match = re.match(rf'^\s*(.+?)\s*{separator}\s*(.+?)\s*{separator}\s*(.+?)\s*$', value)
    if match:
        parts = [match.group(1).strip(), match.group(3).strip(), match.group(5).strip()]
        if "" not in parts:
            return " | ".join(parts)

    return value


# checks if the predicate of the example is close enough to the name
def predicate_matches_name(predicate, name, threshold=0.6):
    normalized = build_snake_name(predicate)
    if not normalized or not name:
        return False
    if normalized == name:
        return True
    return difflib.SequenceMatcher(None, normalized, name).ratio() >= threshold


# checks if the phrase is a word of the schema, like "subject"
def is_placeholder(phrase):
    return strip_to_plain_text(phrase) in PLACEHOLDER_WORDS


# checks if the phrase is made only of pronouns and articles
def is_contentless(phrase):
    words = strip_to_words(phrase).split()
    if not words:
        return False
    for word in words:
        if word not in CONTENTLESS_WORDS:
            return False
    return True


# returns the words of the entity without articles and pronouns
def build_entity_key(phrase):
    words = []
    for word in strip_to_words(phrase).split():
        if word not in CONTENTLESS_WORDS:
            words.append(word)
    return " ".join(words)


# checks if the phrase is in the text, whole or with most of its long words
def is_in_source(phrase, source_text, min_overlap=0.6):
    phrase_words = strip_to_words(phrase).strip()
    source = strip_to_words(source_text)

    if not phrase_words:
        return False
    if phrase_words in source:
        return True

    # only short words, nothing to compare
    long_words = []
    for word in phrase_words.split():
        if len(word) > 2:
            long_words.append(word)
    if not long_words:
        return True

    # counts the long words found in the text
    source_words = set(source.split())
    hits = 0
    for word in long_words:
        if word in source_words:
            hits += 1

    return (hits / len(long_words)) >= min_overlap


# checks if the two phrases name the same entity
def is_same_entity(phrase, other, threshold=0.75):
    left = strip_to_words(phrase).strip()
    right = strip_to_words(other).strip()

    if not left or not right:
        return False
    if left in right or right in left:
        return True
    return difflib.SequenceMatcher(None, left, right).ratio() >= threshold


# checks with spacy if every word of the phrase is a verb
def looks_like_a_verb(phrase):
    if not phrase:
        return False

    # I used try so a missing spacy model does not reject relations
    try:
        import language
        pipeline = language.load_pipeline()
        tokens = []
        for token in pipeline(phrase):
            if not token.is_space and not token.is_punct:
                tokens.append(token)

        if not tokens:
            return False
        for token in tokens:
            if token.pos_ not in ("VERB", "AUX"):
                return False
        return True
    except Exception:
        return False


# shows why a candidate was rejected
def report_rejection(reason, candidate):
    console.show_detail(f"rejected ({reason}): {str(candidate)[:160]}")


# reads the argument of each field the model wrote one for
def read_rationale(value):
    if not isinstance(value, dict):
        return {}

    found = {}
    for field in RELATION_FIELDS:
        text = value.get(field)
        if isinstance(text, str) and text.strip():
            condensed = condense(" ".join(text.split()), 3, MAX_RATIONALE_CHARS)
            if condensed:
                found[field] = condensed
    return found


# returns the text in lower case with its spaces joined and its quotation
# marks and dashes made plain, with the position each character came from
def flatten_for_quote(text):
    flat = []
    places = []
    for position, character in enumerate(text):
        if character.isspace():
            if flat and flat[-1] != " ":
                flat.append(" ")
                places.append(position)
            continue
        for plain in character.translate(QUOTE_VARIANTS).lower():
            flat.append(plain)
            places.append(position)
    return "".join(flat), places


# returns the part of the chunk the model quoted, copied from the chunk,
# or "" when the quote is not in it, case, spaces, quotation marks and
# dashes may differ, and an ellipsis may stand for the words between its ends
def find_evidence(quote, chunk):
    if not isinstance(quote, str) or not chunk:
        return ""

    flat_chunk, places = flatten_for_quote(chunk)

    # the pieces of the quote between the ellipses
    pieces = []
    for piece in ELLIPSIS.split(quote):
        flat_piece = flatten_for_quote(piece)[0].strip(QUOTE_EDGES)
        if flat_piece:
            pieces.append(flat_piece)
    if not pieces:
        return ""

    # finds each piece after the previous one
    start = flat_chunk.find(pieces[0])
    if start < 0:
        return ""
    end = start + len(pieces[0])
    for piece in pieces[1:]:
        found = flat_chunk.find(piece, end)
        if found < 0:
            return ""
        end = found + len(piece)

    return chunk[places[start]:places[end - 1] + 1]


# checks if the first sentence of the definition names one of the genus words
def names_the_genus(definition, genus_words):
    first_sentence = split_into_sentences(definition)[0].lower()
    for word in genus_words:
        if word in first_sentence:
            return True
    return False


# checks and cleans one relation written by the model, returning None
# when it is not usable, allowed_types, when given, are the classes a
# merged relation may take, the ones of the relations it was made from,
# so a merge never moves them into a third class
def check_relation(candidate, expected_type=None, check_usage=True, source_text=None,
                   free_type=False, allowed_types=None):
    if not isinstance(candidate, dict):
        report_rejection("not a dict", candidate)
        return None

    # every field must exist
    missing = set(RELATION_FIELDS) - set(candidate)
    if missing:
        report_rejection(f"missing fields: {', '.join(sorted(missing))}", candidate)
        return None

    # and must not be empty
    relation = {}
    for field in RELATION_FIELDS:
        value = candidate.get(field)
        if not isinstance(value, str) or not value.strip():
            report_rejection(f"empty field '{field}'", candidate)
            return None
        relation[field] = " ".join(value.split())

    # the argument of the model
    rationale = read_rationale(candidate.get(RATIONALE_KEY))
    if rationale:
        relation[RATIONALE_KEY] = rationale

    # the quote, only when it is really in the chunk
    evidence = find_evidence(candidate.get(EVIDENCE_KEY), source_text)
    if evidence:
        relation[EVIDENCE_KEY] = evidence
    elif candidate.get(EVIDENCE_KEY):
        console.show_detail(f"The evidence quoted for '{relation['name']}' is not in the chunk; "
                            "keeping the relation without it.")

    # shortens the description and the definition
    relation["description"] = condense(
        relation["description"], MAX_DESCRIPTION_SENTENCES, MAX_DESCRIPTION_CHARS,
        split_on_semicolon=True,
    )
    relation["definition"] = condense(
        relation["definition"], MAX_DEFINITION_SENTENCES, MAX_DEFINITION_CHARS
    )
    if not relation["description"] or not relation["definition"]:
        report_rejection("description or definition empty after condensing", candidate)
        return None

    # the name
    relation["name"] = build_snake_name(relation["name"])
    if not relation["name"] or not NAME_PATTERN.fullmatch(relation["name"]):
        report_rejection(f"invalid name: {relation['name']}", candidate)
        return None

    # the class: the expected one, the one written, or one of the catalogue
    if expected_type:
        relation["relation_type"] = expected_type
    elif free_type:
        relation["relation_type"] = relation["relation_type"].strip()
    else:
        written = relation["relation_type"].strip()
        name = prompts.find_category_name(written)
        if name is None:
            report_rejection(f"unknown class: {written}", candidate)
            return None
        relation["relation_type"] = name

    if allowed_types and not free_type and relation["relation_type"] not in allowed_types:
        report_rejection(f"class '{relation['relation_type']}' is none of "
                         f"{', '.join(sorted(allowed_types))}", candidate)
        return None

    # the genus of the class and the parthood names
    genus_words = prompts.read_genus_words(relation["relation_type"])
    if genus_words:
        if not names_the_genus(relation["definition"], genus_words):
            report_rejection(f"definition does not name the genus of "
                             f"'{relation['relation_type']}'", candidate)
            return None
        if (PARTHOOD_NAME.search(relation["name"])
                and relation["relation_type"] != MEREOLOGICAL_CLASS):
            report_rejection(f"parthood name '{relation['name']}' outside "
                             f"'{MEREOLOGICAL_CLASS}'", candidate)
            return None

    relation["usage_example"] = tidy_usage_example(relation["usage_example"])
    if not check_usage:
        return relation

    # the usage example must be a triple
    if relation["usage_example"].count("|") != 2:
        report_rejection(f"usage example is not 'Subject | Predicate | Object': "
                         f"{relation['usage_example']}", candidate)
        return None

    parts = relation["usage_example"].split("|")
    subject = parts[0].strip()
    predicate = parts[1].strip()
    target = parts[2].strip()

    # the predicate must look like the name
    if not predicate_matches_name(predicate, relation["name"]):
        report_rejection(f"predicate '{predicate}' does not match the name "
                         f"'{relation['name']}'", candidate)
        return None

    # the subject and the object must be real entities
    if is_placeholder(subject) or is_placeholder(target):
        report_rejection(f"usage example uses a schema placeholder: "
                         f"{relation['usage_example']}", candidate)
        return None

    if is_contentless(subject) or is_contentless(target):
        report_rejection(f"usage example names a pronoun, not an entity: "
                         f"{relation['usage_example']}", candidate)
        return None

    if build_entity_key(subject) == build_entity_key(target):
        report_rejection(f"usage example relates '{subject}' to itself", candidate)
        return None

    if looks_like_a_verb(target):
        report_rejection(f"usage example object '{target}' looks like a verb, not an entity",
                         candidate)
        return None

    # and must be in the text
    if source_text and (not is_in_source(subject, source_text)
                        or not is_in_source(target, source_text)):
        report_rejection(f"usage example is not in the source text: "
                         f"{relation['usage_example']}", candidate)
        return None

    # the predicate only had to look like the name, from here on it is
    # the name, so the merges and the clustering never see two spellings
    relation["usage_example"] = f"{subject} | {relation['name']} | {target}"
    return relation


# checks a relation with its usage example
def validate_relation(candidate, free_type=False, expected_type=None, allowed_types=None):
    return check_relation(candidate, expected_type=expected_type, check_usage=True,
                          free_type=free_type, allowed_types=allowed_types)


# reads the text as json, returning NOTHING_PARSED when it is not json
def read_json_text(text):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return NOTHING_PARSED


# checks if the answer says that there is no relation
def means_no_relations(value):
    if value is None:
        return True

    if isinstance(value, list):
        return len(value) == 0

    if isinstance(value, dict):
        if not value:
            return True
        if isinstance(value.get("relations"), list) and not value["relations"]:
            return True
        for item in value.values():
            if item not in (None, [], "", {}):
                return False
        return True

    return False


# finds the list of relations inside the answer, None when there is none
def find_relation_list(value):
    if isinstance(value, list):
        return value

    if isinstance(value, dict):
        # {"relations": [...]}
        if isinstance(value.get("relations"), list):
            return value["relations"]

        # one relation alone
        if set(RELATION_FIELDS).issubset(value.keys()):
            return [value]

        # the only list inside the dictionary
        lists = []
        for item in value.values():
            if isinstance(item, list):
                lists.append(item)
        if len(lists) == 1:
            return lists[0]

        if means_no_relations(value):
            return []
        return None

    if means_no_relations(value):
        return []
    return None


# returns the position after the bracket that closes the one at start,
# ignoring the brackets inside strings, or None when it never closes
def find_balanced_end(text, start):
    opening = text[start]
    if opening == "{":
        closing = "}"
    else:
        closing = "]"

    depth = 0
    inside_string = False
    escaped = False

    for index in range(start, len(text)):
        character = text[index]
        if escaped:
            escaped = False
            continue
        if character == "\\" and inside_string:
            escaped = True
            continue
        if character == '"':
            inside_string = not inside_string
            continue
        if inside_string:
            continue
        if character == opening:
            depth += 1
        elif character == closing:
            depth -= 1
            if depth == 0:
                return index + 1

    return None


# returns every json object or list written inside the text
def find_json_values(text):
    values = []
    index = 0
    while index < len(text):
        if text[index] in "{[":
            end = find_balanced_end(text, index)
            if end is not None:
                try:
                    value = json.loads(text[index:end])
                except json.JSONDecodeError:
                    pass
                else:
                    values.append(value)
                    index = end
                    continue
        index += 1
    return values


# checks if the value has the shape of an answer with relations
def looks_like_relations(value):
    if isinstance(value, list):
        return True
    if isinstance(value, dict):
        if isinstance(value.get("relations"), list):
            return True
        return set(RELATION_FIELDS).issubset(value.keys())
    return False


# reads the json of an answer that has text around it, preferring the
# last value that looks like relations, otherwise the last value
def read_json_from_text(text):
    text = re.sub(r'```json\s*|\s*```', '', text)

    values = find_json_values(text)
    if not values:
        return None

    for value in reversed(values):
        if looks_like_relations(value):
            return value
    return values[-1]


# removes the reasoning the model wrote before the answer
def strip_reasoning(answer):
    if not answer:
        return ""

    # whole blocks
    text = REASONING_BLOCK.sub("", answer)

    # a block whose opening was lost
    closings = list(REASONING_CLOSE.finditer(text))
    if closings:
        text = text[closings[-1].end():]

    # a block that never closed
    openings = list(REASONING_OPEN.finditer(text))
    if openings:
        text = text[openings[-1].end():]

    return text.strip()


# reads the answer of the model as one object or as a list of relations
def parse_answer(answer, expected_type=None, want_list=False, check_schema=True,
                 source_text=None, free_type=False):
    # removes the reasoning and the fence
    answer = strip_reasoning(answer)
    if answer.startswith("```"):
        answer = answer.split("\n", 1)[-1].rsplit("```", 1)[0].strip()

    # reads the json, alone or inside the text
    parsed = read_json_text(answer)
    if parsed is NOTHING_PARSED:
        parsed = read_json_from_text(answer)
    if parsed is None or parsed is NOTHING_PARSED:
        report_rejection("could not read any JSON", answer[:200])
        return None

    # one object
    if not want_list:
        if (isinstance(parsed, dict) and isinstance(parsed.get("relations"), list)
                and len(parsed["relations"]) == 1):
            parsed = parsed["relations"][0]
        if not isinstance(parsed, dict):
            return None
        if not check_schema:
            return parsed
        return check_relation(parsed, expected_type, check_usage=True,
                              source_text=source_text, free_type=free_type)

    # a list of relations
    items = find_relation_list(parsed)
    if not isinstance(items, list):
        report_rejection("the answer is not a list of relations", items)
        return None

    found = []
    for item in items:
        relation = check_relation(item, expected_type, check_usage=check_schema,
                                  source_text=source_text, free_type=free_type)
        if relation is not None:
            found.append(relation)
    return found


# keeps the prompt and the answer of the request when asked
def record_capture(capture, prompt, answer, attempt):
    if capture is not None:
        capture["prompt"] = prompt
        capture["answer"] = answer
        capture["attempts"] = attempt + 1


# asks the model and reads the answer, trying again when the request
# fails, a cut answer is not asked again, since temperature 0 and the
# fixed seed would only give the same answer, reader, when given, reads
# the answer in place of parse_answer: it gets the text without the
# reasoning and returns None when it can read nothing
def ask_and_parse(prompt, expected_type=None, want_list=False, check_schema=True,
                  source_text=None, free_type=False, kind="request", capture=None,
                  attempts=3, pause=2, max_tokens=None, reader=None):
    if want_list:
        empty = []
    else:
        empty = None

    answer = None

    try:
        for attempt in range(attempts):
            try:
                counts["requests"] += 1
                answer = ollama.ask_ollama(prompt, max_tokens=max_tokens)
                record_capture(capture, prompt, answer, attempt)

                # reads the answer
                if reader is not None:
                    result = reader(strip_reasoning(answer))
                else:
                    result = parse_answer(
                        answer, expected_type, want_list=want_list, check_schema=check_schema,
                        source_text=source_text, free_type=free_type,
                    )
                if result is not None:
                    return result

                counts["unreadable"] += 1
                console.show_detail(
                    "No relation could be read from the answer; moving on to the next request. "
                    f"It began: {str(answer)[:120]!r}"
                )
                return empty

            except ollama.TruncatedAnswer as error:
                record_capture(capture, prompt, answer, attempt)
                counts["truncated"] += 1
                console.show_once(
                    "truncated-answer",
                    f"A model answer was cut off before the end. Identical retries are skipped "
                    f"(temperature 0, fixed seed). {error}",
                    console.show_warning,
                )
                return empty

            except Exception as error:
                console.show_warning(
                    f"Request failed (attempt {attempt + 1}/{attempts}): {error}")
                if attempt < attempts - 1:
                    time.sleep(pause)

        return empty
    finally:
        # counts the request for the recycling of the model
        ollama.count_operation(kind)


# asks for a list of relations
def ask_for_relations(prompt, expected_type=None, source_text=None, free_type=False,
                      kind="extraction", capture=None):
    return ask_and_parse(
        prompt, expected_type=expected_type, want_list=True, check_schema=True,
        source_text=source_text, free_type=free_type, kind=kind, capture=capture,
    )


# asks for one json object without checking it as a relation
def ask_for_answer(prompt, kind="request"):
    return ask_and_parse(prompt, want_list=False, check_schema=False, kind=kind,
                         attempts=2, pause=1)


# returns the last list written in the text, as python reads it, or
# None, a model asked for a list may still put a fence or a sentence around it
def read_list_from_text(text):
    text = re.sub(r"```[A-Za-z]*\s*|\s*```", "", text or "")
    for written in reversed(LIST_PATTERN.findall(text)):
        try:
            value = ast.literal_eval(written)
        except (ValueError, SyntaxError, TypeError):
            continue
        if isinstance(value, (list, tuple)):
            return list(value)
    return None


# asks for a python list
def ask_for_list(prompt, kind="request"):
    return ask_and_parse(prompt, kind=kind, attempts=2, pause=1, reader=read_list_from_text)


# key of a name, in lower case and with single spaces
def build_name_key(text):
    return " ".join(str(text).lower().split())


# checks if two names are the same, a plural or very close
def are_names_similar(first, second, threshold=0.85):
    if first == second:
        return True
    if first == second + "s" or second == first + "s":
        return True
    return difflib.SequenceMatcher(None, first, second).ratio() >= threshold


# groups the relations with similar names, inside the same class when asked
def group_by_name(relations, same_class_required):
    groups = defaultdict(list)
    keys = []

    for relation in relations:
        relation_type = build_name_key(relation.get("relation_type", ""))
        name = build_name_key(relation.get("name", ""))

        # looks for a group with a similar name
        found = None
        for existing_type, existing_name in keys:
            if same_class_required and existing_type != relation_type:
                continue
            if are_names_similar(existing_name, name):
                found = (existing_type, existing_name)
                break

        # otherwise starts a new group
        if found is None:
            found = (relation_type, name)
            keys.append(found)

        groups[found].append(relation)

    return groups


# reads the groups of the merge answer, which must split the whole
# batch, each relation in exactly one group, otherwise returns None
def read_merge_groups(answer, batch):
    if not isinstance(answer, dict):
        return None

    groups = answer.get("groups")
    if not isinstance(groups, list) or not groups:
        return None

    seen = set()
    parsed = []

    for group in groups:
        if not isinstance(group, dict):
            return None

        members = group.get("members")
        if not isinstance(members, list) or not members:
            return None

        # the numbers start at 1 in the prompt
        try:
            indexes = []
            for member in members:
                indexes.append(int(member) - 1)
        except (TypeError, ValueError):
            return None

        # every number must be in the batch and in only one group
        for index in indexes:
            if index < 0 or index >= len(batch):
                return None
        if seen.intersection(indexes):
            return None

        seen.update(indexes)
        parsed.append((indexes, group))

    if len(seen) == len(batch):
        return parsed
    return None


# merges one batch and returns the relations that stay in their layer
# and the relations made by a merge, which belong to the next layer
def merge_batch(batch, build_prompt, tally):
    if len(batch) == 1:
        return list(batch), []

    free_type = not config.read_current_options().use_classes
    answer = ask_for_answer(build_prompt(batch), kind="merge")
    parsed = read_merge_groups(answer, batch)

    # an answer that does not split the batch keeps it apart
    if parsed is None:
        console.show_detail(f"The merge answer did not partition the {len(batch)} relations; "
                            "keeping them apart.")
        tally["refused"] += 1
        return list(batch), []

    unmerged = []
    produced = []
    for indexes, fields in parsed:
        # a group of one is not a merge
        if len(indexes) == 1:
            unmerged.append(batch[indexes[0]])
            continue

        members = []
        for index in indexes:
            members.append(batch[index])

        # the class stays the one of the members when they all share it
        types = set()
        for member in members:
            types.add(member.get("relation_type"))
        if len(types) == 1:
            expected_type = next(iter(types))
        else:
            expected_type = None

        # checks the merged relation the model wrote
        written = {}
        for field in (*RELATION_FIELDS, RATIONALE_KEY):
            written[field] = fields.get(field)
        merged = validate_relation(written, free_type=free_type, expected_type=expected_type,
                                   allowed_types=types)
        if merged is None:
            console.show_detail(f"A merge of {len(indexes)} relations failed validation; "
                                "keeping them apart.")
            tally["refused"] += 1
            unmerged.extend(members)
            continue

        names = []
        for member in members:
            names.append(member.get("name"))
        console.show_detail(f"Merged {len(indexes)} relations into '{merged['name']}': {names}")
        tally["merged"] += len(indexes) - 1

        # the merged relation starts from the first member, whose argument
        # was about its own fields and not the merged ones
        relation = dict(batch[indexes[0]])
        relation.pop(RATIONALE_KEY, None)
        relation.update(merged)
        keep_best_evidence(relation, members)
        relation[LAYER_KEY] = batch[indexes[0]][LAYER_KEY] + 1
        tree.record(relation, members)
        produced.append(relation)

    tree.save()
    return unmerged, produced


# merges the relations of one layer among themselves, a relation used
# by a merge leaves the layer at once, so it is never in a second merge
# of that layer, the ones left are put in batches again until a whole
# round merges nothing, returns the ones left and the next layer
def merge_one_layer(available, build_prompt, tally):
    next_layer = []

    while len(available) > 1:
        remaining = []
        produced_this_round = []
        for start in range(0, len(available), MERGE_BATCH_SIZE):
            unmerged, produced = merge_batch(available[start:start + MERGE_BATCH_SIZE],
                                             build_prompt, tally)
            remaining.extend(unmerged)
            produced_this_round.extend(produced)

        next_layer.extend(produced_this_round)
        available = remaining
        if not produced_this_round:
            break

    return available, next_layer


# every relation starts in layer 1, a merge of relations of layer N
# makes a relation of layer N + 1, and only relations of the same layer
# are merged together, the ones left unmerged are final in their layer
def merge_one_group(group, build_prompt, tally):
    current = list(group)
    kept = []
    while current:
        left, current = merge_one_layer(current, build_prompt, tally)
        kept.extend(left)

    return kept


# returns the first letters of each word of the text
def build_prefixes(text):
    prefixes = set()
    for word in strip_to_words(text).split():
        prefixes.add(word[:STEM_LENGTH])
    return prefixes


# returns the share of the long words of the text found in the prefixes
def share_found(text, prefixes):
    long_words = []
    for word in strip_to_words(text).split():
        if len(word) > 2:
            long_words.append(word)
    if not long_words:
        return 0.0

    found = 0
    for word in long_words:
        if word[:STEM_LENGTH] in prefixes:
            found += 1
    return found / len(long_words)


# scores how plainly a chunk shows a relation: the subject and object
# of its example weigh most, then the words of its name, then those of
# its definition, words are compared by their first letters, so
# "deposits" finds "deposited"
def score_chunk(relation, chunk):
    prefixes = build_prefixes(chunk)
    if not prefixes:
        return 0.0

    parts = []
    for part in tidy_usage_example(relation.get("usage_example")).split("|"):
        parts.append(part.strip())
    if len(parts) == 3:
        subject, predicate, target = parts
    else:
        subject, predicate, target = ("", "", "")
    plain_chunk = strip_to_words(chunk)

    score = 0.0

    # the subject and the object
    for phrase in (subject, target):
        score += 3 * share_found(phrase, prefixes)
        if phrase and strip_to_words(phrase).strip() in plain_chunk:
            score += 1

    # the predicate, or the name when there is none
    score += 2 * share_found(predicate or str(relation.get("name") or "").replace("_", " "),
                             prefixes)

    # the definition
    score += share_found(relation.get("definition"), prefixes)
    return score


# a merged relation keeps the one chunk, among those of the relations it
# was made from, that shows it best, with the pdf, page and request that
# chunk came from, chunks are chosen, never mixed
def keep_best_evidence(relation, sources):
    # the best score, and the shortest chunk on a tie
    best = None
    best_key = None
    for source in sources:
        if not source.get("query_text"):
            continue
        key = (score_chunk(relation, source["query_text"]), -len(source["query_text"]))
        if best is None or key > best_key:
            best = source
            best_key = key

    if best is not None:
        take_evidence(relation, dict(best))
    check_chunk_origin(relation, sources)


# copies the evidence fields of the source to the relation
def take_evidence(relation, source):
    for field in EVIDENCE_FIELDS:
        relation.pop(field, None)
        if source.get(field) is not None:
            relation[field] = source[field]


# the chunk of a merged relation must be exactly the chunk of one of the
# relations it was made from, one that is not is reported and replaced by
# the chunk of the first source that has one, without any chunk among the
# sources the merged relation has none either, returns whether it was right
def check_chunk_origin(relation, sources):
    chunks = []
    replacement = {}
    for source in sources:
        if source.get("query_text"):
            if not chunks:
                replacement = source
            chunks.append(source["query_text"])
    chunk = relation.get("query_text")

    if chunk in chunks or (not chunk and not chunks):
        return True

    console.show_detail(f"The chunk of the merged relation '{relation.get('name')}' is not one "
                        f"of the {len(chunks)} chunk(s) of the relations it came from; "
                        "replacing it.")
    take_evidence(relation, dict(replacement))
    return False


# returns the relation a fold keeps whole: one of the class with the
# most occurrences behind it, and in that class the one with the most,
# its fields are never mixed with the others, so its definition always
# matches its class
def choose_representative(group):
    weights = []
    for relation in group:
        weights.append(tree.count_occurrences(relation))

    # occurrences of each class
    by_type = defaultdict(int)
    for relation, weight in zip(group, weights):
        by_type[build_name_key(relation.get("relation_type", ""))] += weight

    # the class first, then the relation, then the first position
    best = None
    best_rank = None
    for position in range(len(group)):
        relation_type = build_name_key(group[position].get("relation_type", ""))
        rank = (by_type[relation_type], weights[position], -position)
        if best is None or rank > best_rank:
            best = position
            best_rank = rank

    return group[best]


# folds the relations with exactly the same name, and the same class when
# asked, under one representative, the others stay in the tree below it
def fold_exact_duplicates(relations, by_class=True):
    groups = {}

    for relation in relations:
        name = build_name_key(relation.get("name", ""))
        if by_class:
            key = (build_name_key(relation.get("relation_type", "")), name)
        else:
            key = name
        groups.setdefault(key, []).append(relation)

    kept = []
    for group in groups.values():
        chosen = choose_representative(group)

        # the representative keeps the best chunk of the group
        if len(group) > 1:
            copies = []
            for relation in group:
                copies.append(dict(relation))
            keep_best_evidence(chosen, copies)

        for relation in group:
            if relation is not chosen:
                tree.fold(chosen, relation)
        kept.append(chosen)

    return kept


# merges the relations with similar names, layer by layer, and then
# folds the exact duplicates, returns the relations and the summary
def merge_by_name(relations, same_class_required, build_prompt, label):
    for relation in relations:
        relation[LAYER_KEY] = FIRST_LAYER

    groups = group_by_name(relations, same_class_required=same_class_required)

    # a group with only one relation has nothing to merge
    candidates = []
    kept = []
    for group in groups.values():
        if len(group) > 1:
            candidates.append(group)
        else:
            kept.append(group[0])

    total_before = len(relations)
    tally = {"merged": 0, "refused": 0}

    # loop over the groups
    for position, group in enumerate(candidates, start=1):
        console.update_status(
            step=label,
            unit=f"group {position}/{len(candidates)} · '{group[0].get('name')}'",
            relations=total_before - tally["merged"],
        )
        kept.extend(merge_one_group(group, build_prompt, tally))

    # folds the exact duplicates
    before_folding = len(kept)
    kept = fold_exact_duplicates(kept, by_class=same_class_required)
    tree.save()
    folded = before_folding - len(kept)

    summary = [
        ("Relations in", total_before),
        ("Name groups examined", len(candidates)),
        ("Merged away", total_before - len(kept)),
    ]
    if folded:
        summary.append(("Folded as exact duplicates", folded))
    if tally["refused"]:
        summary.append(("Merges refused", tally["refused"]))
    summary.append(("Relations out", len(kept)))

    return kept, summary
