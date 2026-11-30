# used libraries
import json
import re
from string import Template

import config


# each prompt file is split in sections that start with "@@@ name @@@"
SECTION_HEADER = re.compile(r"^@@@[ \t]*([\w.-]+)[ \t]*@@@[ \t]*$")

# a part of the prompt that only stays when its block is active
OPTIONAL_BLOCK = re.compile(r"\{\{#(\w+)\}\}(.*?)\{\{/\1\}\}", re.DOTALL)

# fields every category of the typology needs
CATEGORY_FIELDS = ("name", "genus", "genus_words", "definition", "example", "common_relations",
                   "narrative")
CATEGORY_KEY_NOISE = re.compile(r"[^a-z0-9]+")

# note that tells parthood from participation
PARTHOOD_NOTE = ("Parthood, as in is_part_of, has_part or forms_part_of, is mereological, and "
                 "taking part in a process, as in participates_in or has_participant, is "
                 "participation. Never write one for the other.")

PARTHOOD_CLASSES = ("Mereological Relations", "Participation Relations")

# title of the passages of each corpus in the prompt
CORPUS_LABELS = {
    "Paper Ontology": "Most related sentences of the ontology corpus",
}

# the files are read again only when they change
sections_cache = {}
sections_origin = {}
files_state = None
categories_cache = None
categories_state = None


# returns the date and size of each prompt file, to know when one changed
def read_files_signature():
    signature = []
    for path in config.PROMPT_FILES:
        try:
            information = path.stat()
        except OSError as error:
            raise FileNotFoundError(
                f"Could not read the prompt file {path}: {error}") from None
        signature.append((information.st_mtime_ns, information.st_size))
    return tuple(signature)


# saves the section that was being read
def close_section(found, name, body):
    if name is not None:
        found[name] = "\n".join(body).strip("\n") + "\n"


# splits the text of a prompt file in its sections
def split_sections(text):
    found = {}
    name = None
    body = []

    for line in text.splitlines():
        # a header closes the section before it
        header = SECTION_HEADER.match(line)
        if header:
            close_section(found, name, body)
            name = header.group(1)
            body = []
            continue
        if name is not None:
            body.append(line)

    close_section(found, name, body)
    return found


# reads the sections of every prompt file, a section can only be in one file
def read_all_files():
    merged = {}
    origin = {}

    for path in config.PROMPT_FILES:
        for name, body in split_sections(path.read_text(encoding="utf-8")).items():
            if name in merged:
                raise ValueError(
                    f"The section '@@@ {name} @@@' is defined twice: in {origin[name].name} "
                    f"and in {path.name}. A section belongs to one file only."
                )
            merged[name] = body
            origin[name] = path

    return merged, origin


# returns the sections, reading the files again when they changed
def read_sections():
    global sections_cache, sections_origin, files_state

    signature = read_files_signature()
    if signature != files_state:
        sections_cache, sections_origin = read_all_files()
        files_state = signature
    return sections_cache


# returns one section, with the existing ones in the error when it is missing
def read_section(name):
    available = read_sections()
    if name not in available:
        names = []
        for path in config.PROMPT_FILES:
            names.append(path.name)
        raise KeyError(
            f"There is no '@@@ {name} @@@' section in {', '.join(names)}. "
            f"They hold: {', '.join(available) or 'no section at all'}."
        )
    return available[name]


# keeps the optional blocks that are active and removes the others
def apply_optional_blocks(text, active_blocks):
    pieces = []
    position = 0
    for match in OPTIONAL_BLOCK.finditer(text):
        pieces.append(text[position:match.start()])
        if match.group(1) in active_blocks:
            pieces.append(match.group(2))
        position = match.end()
    pieces.append(text[position:])
    return "".join(pieces)


# builds the prompt of the section with its blocks and its values
def render_prompt(name, active_blocks=(), **values):
    text = read_section(name)
    text = apply_optional_blocks(text, active_blocks)
    return Template(text).substitute(**values)


# checks if every common relation has a name and a definition
def has_valid_common_relations(entry):
    for item in entry["common_relations"]:
        if not isinstance(item, dict) or not item.get("name") or not item.get("definition"):
            return False
    return True


# checks the categories of the json file and returns them
def parse_categories(document):
    source = config.CATEGORIES_FILE.name
    if isinstance(document, dict):
        entries = document.get("categories")
    else:
        entries = None
    if not entries:
        raise ValueError(f"No relation category found in {source}.")

    # each category needs every field
    found = []
    for position, entry in enumerate(entries, start=1):
        missing = []
        for key in CATEGORY_FIELDS:
            if not entry.get(key):
                missing.append(key)
        if missing:
            label = entry.get("name") or f"number {position}"
            raise ValueError(f"Category {label} in {source} is missing: {', '.join(missing)}.")
        if not has_valid_common_relations(entry):
            raise ValueError(f"Category {entry['name']} in {source} has a common relation "
                             f"without a name or a definition.")
        found.append(entry)

    # the names must be unique
    names = []
    for entry in found:
        names.append(entry["name"])
    duplicates = set()
    for value in names:
        if names.count(value) > 1:
            duplicates.add(value)
    if duplicates:
        raise ValueError(f"Duplicate categories in {source}: {', '.join(sorted(duplicates))}.")

    return found


# returns the categories as the json file has them, read again when it changes
def read_category_entries():
    global categories_cache, categories_state
    path = config.CATEGORIES_FILE
    try:
        information = path.stat()
    except OSError as error:
        raise FileNotFoundError(f"Could not read the category file {path}: {error}") from None

    signature = (information.st_mtime_ns, information.st_size)
    if categories_cache is None or signature != categories_state:
        categories_cache = parse_categories(json.loads(path.read_text(encoding="utf-8")))
        categories_state = signature
    return categories_cache


# returns each category as [name, definition, example, narrative]
def read_categories():
    categories = []
    for entry in read_category_entries():
        categories.append([entry["name"], entry["definition"], entry["example"],
                           entry["narrative"]])
    return categories


# returns the genus of each category: the phrase the prompt asks for and
# the words the validator accepts in the first sentence of a definition
def read_category_genus():
    genera = {}
    for entry in read_category_entries():
        genera[entry["name"]] = (entry["genus"], tuple(entry["genus_words"]))
    return genera


# returns the most common relations of each category, the most general
# names the prompt offers, each with its definition by genus and differentia
def read_category_relations():
    relations = {}
    for entry in read_category_entries():
        relations[entry["name"]] = entry["common_relations"]
    return relations


# returns the names of the categories
def read_category_names():
    names = set()
    for name, definition, example, narrative in read_categories():
        names.add(name)
    return names


# form a class name is compared in: lower case, without punctuation,
# "&" read as "and" and without a final "relation" or "relations"
def build_category_key(name):
    words = CATEGORY_KEY_NOISE.sub(" ", name.lower().replace("&", " and ")).split()
    if words and words[-1] in ("relation", "relations"):
        words = words[:-1]
    return " ".join(words)


# returns the catalogue name the written class stands for, or None
def find_category_name(written):
    if not isinstance(written, str):
        return None
    key = build_category_key(written)
    for name in read_category_names():
        if build_category_key(name) == key:
            return name
    return None


# writes the passages of each corpus under its title
def format_context(passages):
    if not passages:
        return ""

    blocks = []
    for corpus, items in passages.items():
        if not items:
            continue
        label = CORPUS_LABELS.get(corpus, corpus or "Reference corpus")

        texts = []
        for item in items:
            texts.append(item["text"])
        lines = "\n".join(texts)
        blocks.append(f"{label} ({len(items)}):\n{lines}")

    return "\n\n".join(blocks)


# writes the relations numbered, one block each
def format_relations(relations):
    blocks = []
    for position, relation in enumerate(relations):
        blocks.append(
            f"Relation {position + 1}:\n"
            f"Name: {relation.get('name', '')}\n"
            f"Description: {relation.get('description', '')}\n"
            f"Definition: {relation.get('definition', '')}\n"
            f"Type: {relation.get('relation_type', '')}\n"
            f"Usage: {relation.get('usage_example', '')}"
        )
    return "\n\n".join(blocks)


# writes a list as a sentence would: "a", "a and b", "a, b and c"
def join_in_prose(items):
    items = list(items)
    if len(items) <= 1:
        return "".join(items)
    return f"{', '.join(items[:-1])} and {items[-1]}"


# writes every category with its definition
def format_catalogue():
    blocks = []
    for name, definition, example, narrative in read_categories():
        blocks.append(f'"{name}": {definition}')
    return "\n\n".join(blocks)


# writes the other classes as a sentence, each in quotes, since some names have commas
def format_other_classes(relation_type):
    names = []
    for name, definition, example, narrative in read_categories():
        if name != relation_type:
            names.append(f'"{name}"')
    return join_in_prose(names)


# writes the definitions of the common relations of the class as
# running text, each one opens with the name it defines
def format_common_relations(relation_type):
    definitions = []
    for item in read_category_relations()[relation_type]:
        definitions.append(item["definition"])
    return " ".join(definitions)


# returns the words of the genus of the class
def read_genus_words(relation_type):
    entry = read_category_genus().get(relation_type)
    if entry is None:
        return ()
    return entry[1]


# genus of a type outside the catalogue
GENERIC_GENUS = "relation"


# returns the genus of the category of the type, like "location
# relation", or only "relation" for a type outside the catalogue
def read_type_genus(relation_type):
    entry = read_category_genus().get(relation_type)
    if entry and entry[0]:
        return entry[0]
    return GENERIC_GENUS


# returns the other subtypes of the genus the prompt names, the most
# common relations of the category, from which the differentia of an
# aristotelian definition sets the relation apart
def format_type_siblings(relation_type):
    names = []
    for item in read_category_relations().get(relation_type, ()):
        names.append(item["name"])

    if not names:
        return f"the other relations of the kind {read_type_genus(relation_type)}"
    return join_in_prose(names)


# explains which genus the definition must name, with None the
# model picks the class, so every genus is listed
def describe_genus(relation_type=None):
    genera = read_category_genus()
    if relation_type in genera:
        text = (f'The genus is "{genera[relation_type][0]}", the one of the category '
                f'"{relation_type}", named in those words in the first sentence.')
    elif relation_type is None and config.read_current_options().use_classes:
        pairs = []
        for name in sorted(genera):
            pairs.append(f'"{genera[name][0]}" for "{name}"')
        listed = join_in_prose(pairs)
        text = ('The genus is the one of the category written in "relation_type", named in '
                f'the first sentence in these words: {listed}.')
    else:
        text = 'The genus names the kind written in "relation_type", and no other kind.'

    # the note names particular relations, so it only goes where the
    # two classes it tells apart are in play, anywhere else it would
    # put those relations in the mind of the model
    if relation_type is None or relation_type in PARTHOOD_CLASSES:
        return f"{text} {PARTHOOD_NOTE}"
    return text


# returns the optional blocks that have something to show
def choose_active_blocks(context, annotated, notes):
    blocks = []
    if context:
        blocks.append("context")
    if annotated:
        blocks.append("annotation")
    if notes:
        blocks.append("analysis")
    return tuple(blocks)


# prompt that reads the snippet before the extraction
def build_reading_prompt(snippet, annotated=True):
    if annotated:
        blocks = ("annotation",)
    else:
        blocks = ()
    return render_prompt("analyse_snippet", active_blocks=blocks, chunk_text=snippet)


# prompt that extracts the relations of one class
def build_class_extraction_prompt(snippet, category, passages=None, annotated=True, notes=""):
    relation_type, definition, example, narrative = category
    context = format_context(passages)
    return render_prompt(
        "extract",
        active_blocks=choose_active_blocks(context, annotated, notes),
        relation_type=relation_type,
        relation_definition=definition,
        genus=describe_genus(relation_type),
        common_relations=format_common_relations(relation_type),
        examples_narrative=narrative,
        other_categories=format_other_classes(relation_type),
        snippets=context,
        analysis=notes,
        chunk_text=snippet,
    )


# prompt that extracts the relations of any class
def build_open_extraction_prompt(snippet, passages=None, annotated=True, notes=""):
    context = format_context(passages)
    return render_prompt(
        "extract_open",
        active_blocks=choose_active_blocks(context, annotated, notes),
        genus=describe_genus(""),
        snippets=context,
        analysis=notes,
        chunk_text=snippet,
    )


# prompt that completes a triple proposed by rebel
def build_triple_completion_prompt(snippet, triple, passages=None, use_classes=True):
    context = format_context(passages)

    blocks = []
    if context:
        blocks.append("context")

    # with classes the model picks one of the catalogue
    if use_classes:
        blocks.append("classes")
        catalogue = format_catalogue()
        genus = describe_genus(None)
    else:
        blocks.append("open_classes")
        catalogue = ""
        genus = describe_genus("")

    return render_prompt(
        "complete_relation",
        active_blocks=tuple(blocks),
        subject=triple.get("head", ""),
        object=triple.get("tail", ""),
        rebel_relation=triple.get("type", ""),
        rebel_window=triple.get("window") or snippet,
        categories=catalogue,
        genus=genus,
        snippets=context,
        chunk_text=snippet,
    )


# prompt that merges the relations with the same name in one class
def build_merge_prompt(relations):
    return render_prompt(
        "merge",
        count=len(relations),
        listed=format_relations(relations),
        relation_type=relations[0]["relation_type"],
        genus=describe_genus(relations[0]["relation_type"]),
    )


# prompt that merges the relations with the same name in every class
def build_global_merge_prompt(relations):
    return render_prompt(
        "merge_global",
        count=len(relations),
        genus=describe_genus(),
        listed=format_relations(relations),
    )


# prompt that lists the relations of a cluster that are different
def build_disambiguation_prompt(relations):
    return render_prompt(
        "disambiguate",
        count=len(relations),
        relation_type=relations[0].get("relation_type") or "unclassified",
        listed=format_relations(relations),
    )


# prompt of verify, the question is "verify_kind" (ontological
# or syntactic) or "verify_consistency"
def build_verification_prompt(relation, question):
    return render_prompt(
        question,
        relation_name=relation.get("name", ""),
        relation_type=relation.get("relation_type", ""),
        description=relation.get("description", ""),
        definition=relation.get("definition", ""),
        usage_example=relation.get("usage_example", ""),
        chunk_text=relation.get("query_text") or "(no passage was kept for this relation)",
    )


# prompt that aligns the relation to the ontology
def build_alignment_prompt(relation, ontology, classes, properties):
    return render_prompt(
        "align",
        ontology_name=ontology.name,
        ontology_classes=classes,
        ontology_properties=properties,
        relation_name=relation.get("name", ""),
        relation_type=relation.get("relation_type", ""),
        type_genus=read_type_genus(relation.get("relation_type", "")),
        type_siblings=format_type_siblings(relation.get("relation_type", "")),
        description=relation.get("description", ""),
        definition=relation.get("definition", ""),
        usage_example=relation.get("usage_example", ""),
        chunk_text=relation.get("query_text") or "(no passage was kept for this relation)",
    )
