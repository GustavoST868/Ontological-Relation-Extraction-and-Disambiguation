# used libraries
import hashlib
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from xml.sax.saxutils import escape, quoteattr

# lets the stage run alone and still find the other scripts
sys.path.insert(0, str(Path(__file__).resolve().parent))

import config
import console
import ollama
import prompts
import relations
import store
import top_ontology
import tree


# key of the record of the alignment inside the relation
ALIGNMENT_KEY = "alignment"

# status of the alignment
ALIGNED = "aligned"
UNALIGNED = "unaligned"
UNANSWERED = "unanswered"

# how the relation fits the property of the ontology
EQUIVALENT = "equivalent"
SUBPROPERTY = "subproperty"
NONE = "none"
MATCHES = (EQUIVALENT, SUBPROPERTY, NONE)

# the relation as it is written again, once it sits in the top
# level ontology, the model writes the name, the description and
# the usage example, the definition in the style of the top level
# ontology (bfo) is built from the two classes it chose and the
# condition it wrote, and the aristotelian one, "X is a Y that Z",
# from the name X, the kind Y of the typology the relation is a
# subtype of, and the differentia Z it wrote
ARISTOTELIAN_KEY = "aristotelian_definition"
DIFFERENTIA_KEY = "differentia"
REWRITTEN_FIELDS = ("name", "description", "definition", ARISTOTELIAN_KEY, "usage_example")
ANSWER_KEYS = ("subject_class", "object_class", "property", "match", "name", "description",
               "condition", DIFFERENTIA_KEY, "usage_example", "reason")

# patterns used to clean the differentia
DIFFERENTIA_OPENING = re.compile(r"^that\s+", re.IGNORECASE)
BARE_CONDITION = re.compile(r"^(?:only\s+)?(?:when|if|iff|where|such that)\b", re.IGNORECASE)
EXAMPLE_MARKERS = re.compile(r"\b(?:such as|for example|for instance|e\.g\.|i\.e\.)",
                             re.IGNORECASE)
ACTION_ALIGNED = "aligned"

# reads each field from an answer whose json never closed
FIELD_IN_TEXT = {}
for answer_key in ANSWER_KEYS:
    FIELD_IN_TEXT[answer_key] = re.compile(rf'"{answer_key}"\s*:\s*"((?:[^"\\]|\\.)*)',
                                           re.DOTALL)


# the answer depends on the model, the ontology, the prompt and what
# it shows of the relation, so editing the ontology or the prompt
# asks every relation again
def build_answer_key(relation, ontology):
    shown = [ollama.read_model_name(), ontology.signature, prompts.read_section("align")]
    for field in relations.RELATION_FIELDS:
        shown.append(relation.get(field, ""))
    shown.append(relation.get("query_text") or "")
    return hashlib.sha1(json.dumps(shown, ensure_ascii=False).encode("utf-8")).hexdigest()


# loads the answers saved in the checkpoint
def load_answers():
    answers = {}
    for entry in store.load_lines(config.ALIGN_PROGRESS_FILE):
        if isinstance(entry, dict) and entry.get("key"):
            answers[entry["key"]] = entry.get("answer")
    return answers


# reads the fields of the answer in one line each, returning
# None when it has neither a class nor a property
def read_answer(answer):
    if not isinstance(answer, dict):
        return None

    read = {}
    for key in ANSWER_KEYS:
        read[key] = " ".join(str(answer.get(key) or "").split())
    read["match"] = read["match"].lower()

    if not read["subject_class"] and not read["property"]:
        return None
    return read


# reads the fields one by one from an answer whose json never closed
def read_fields_from_text(text):
    found = {}
    any_found = False
    for key, pattern in FIELD_IN_TEXT.items():
        found[key] = pattern.search(text or "")
        if found[key]:
            any_found = True

    if not any_found:
        return None

    fields = {}
    for key, match in found.items():
        if match:
            fields[key] = match.group(1)
        else:
            fields[key] = ""
    return fields


# asks the model where the relation fits in the ontology, reusing
# the checkpoint, and returns the answer and whether it was reused
def ask_model(relation, ontology, listed, answers):
    key = build_answer_key(relation, ontology)
    if key in answers:
        return read_answer(answers[key]), True

    # asks the model
    capture = {}
    answer = relations.ask_and_parse(prompts.build_alignment_prompt(relation, ontology, *listed),
                                     want_list=False, check_schema=False, kind="alignment",
                                     capture=capture, attempts=2, pause=1)

    # tries to read the fields from the raw text
    if read_answer(answer) is None:
        answer = read_fields_from_text(relations.strip_reasoning(capture.get("answer") or ""))

    # saves the answer in the checkpoint
    store.append_line({"key": key, "answer": answer, "raw": capture.get("answer")},
                      config.ALIGN_PROGRESS_FILE)
    answers[key] = answer
    return read_answer(answer), False


# adds one warning to the list
def add_issue(issues, code, message):
    issues.append({"severity": "warning", "code": code, "message": message})


# finds the class the model wrote, with a warning when it does not exist
def find_class(ontology, written, role, issues):
    found = ontology.find_class(written)
    if found is None and written:
        add_issue(issues, "class", f"the {role} class '{written}' is not a class of "
                                   f"{ontology.name}")
    return found


# returns the iri and label of the entity, or None
def build_dict_or_none(entity):
    if entity:
        return entity.build_dict()
    return None


# checks what the answer says against the ontology, names that are
# not in it are dropped with a warning, and a property whose domain
# or range does not admit the classes chosen is kept with a warning,
# since the classes may be the mistake
def build_record(ontology, answer):
    record = {"ontology": ontology.name, "ontology_iri": ontology.iri,
              "ontology_file": ", ".join(ontology.file_names), "issues": []}
    if answer is None:
        record["status"] = UNANSWERED
        return record

    # the classes of the subject and of the object
    issues = record["issues"]
    subject = find_class(ontology, answer["subject_class"], "subject", issues)
    target = find_class(ontology, answer["object_class"], "object", issues)
    record["subject_class"] = build_dict_or_none(subject)
    record["object_class"] = build_dict_or_none(target)
    record["reason"] = answer["reason"]

    # the property, "none" means the model found no property
    found = ontology.find_property(answer["property"])
    if found is None and top_ontology.build_key(answer["property"]) not in ("", "none"):
        add_issue(issues, "property", f"'{answer['property']}' is not a relation of "
                                      f"{ontology.name}")

    # an unknown match is read as a subproperty
    if answer["match"] in MATCHES:
        match = answer["match"]
    else:
        match = SUBPROPERTY

    if found is None or match == NONE:
        record.update(status=UNALIGNED, property=None, match=NONE)
        return record

    record.update(status=ALIGNED, property=found.build_dict(), match=match)

    # checks the classes against the domain and the range
    for role, chosen, allowed in (("domain", subject, found.domain), ("range", target, found.range)):
        if chosen is not None and not ontology.fits(chosen.iri, allowed):
            add_issue(issues, role, f"'{chosen.label}' is outside the {role} of "
                                    f"'{found.label}' ({ontology.describe(allowed)})")
    return record


# chooses "a" or "an" before a class label as the ontology writes
# it: an independent continuant, a one-dimensional spatial region
def choose_article(label):
    word = label.strip().lower()
    if word[:1] in "aeiou" and not word.startswith(("one", "uni", "use")):
        return "an"
    return "a"


# returns Z as the model wrote it, without what the built definition
# already says: a leading "&", "and" or "such that", and the final period
def read_condition(text):
    condition = " ".join(str(text or "").split())
    condition = re.sub(r"^(?:&|and\b|such that\b|where\b|iff\b)\s*", "", condition,
                       flags=re.IGNORECASE)
    return condition.rstrip(" .;")


# builds "b <name> c =Def b is a X & c is a Y & Z", in the form of
# the definitions of the top level ontology, X and Y are the labels
# of the classes of the subject and the object and Z the condition
# the model wrote, returns None when a class or the condition is missing
def build_definition(name, record, condition):
    subject = record.get("subject_class")
    target = record.get("object_class")
    condition = read_condition(condition)
    if not subject or not target or not condition:
        return None
    return (f"b {name} c =Def b is {choose_article(subject['label'])} {subject['label']} "
            f"& c is {choose_article(target['label'])} {target['label']} & {condition}")


# returns Y of "X is a Y that Z": the kind of relation of the typology
# the relation is a subtype of, like "location relation", the relation
# of the top level ontology it was aligned to is not its typology, so
# it never takes that place
def choose_genus(relation_type):
    return {"label": prompts.read_type_genus(relation_type), "iri": None}


# checks if the text starts with "<name> is " for one of the names
def starts_with_a_name(text, names):
    for name in names:
        if name and text.lower().startswith(f"{name.lower()} is "):
            return True
    return False


# returns Z of "X is a Y that Z" as the model wrote it, without what
# the built sentence already says: the opening "that" and the final
# period, or everything up to the first "that" if it wrote the whole
# sentence, a bare condition "when ..." becomes "holds when ..." so
# that it can follow "that"
def read_differentia(text, names):
    differentia = " ".join(str(text or "").split())

    # the model wrote the whole sentence
    if starts_with_a_name(differentia, names):
        if " that " in differentia:
            differentia = differentia.split(" that ", 1)[1]
        else:
            differentia = ""

    differentia = DIFFERENTIA_OPENING.sub("", differentia).rstrip(" .;")

    # lowers the first letter of a normal word, keeping acronyms
    if differentia[:1].isupper() and differentia[1:2].islower():
        differentia = differentia[0].lower() + differentia[1:]

    if BARE_CONDITION.match(differentia):
        differentia = f"holds {differentia}"
    return differentia


# builds "X is a Y that Z.": the name X, the kind Y of the typology
# and the differentia Z the model wrote, which sets X apart from the
# other subtypes of Y, returns None when the differentia is empty
def build_aristotelian_definition(name, genus, differentia):
    if not differentia:
        return None
    return f"{name} is {choose_article(genus)} {genus} that {differentia}."


# returns a name or a label as plain words, without a leading "is" or
# a final "relation": is_part_of and "part of relation" read "part of"
def read_phrase(text):
    words = top_ontology.build_key(text).split()
    if words[:1] in (["is"], ["are"]):
        words = words[1:]
    if words[-1:] == ["relation"]:
        words = words[:-1]
    return " ".join(words)


# checks if the phrase is in the text as whole words, a phrase made
# only of short words, like the "a" of is_a, says nothing
def contains_phrase(text, phrase):
    has_long_word = False
    for word in phrase.split():
        if len(word) >= 3:
            has_long_word = True
            break
    if not has_long_word:
        return False
    return f" {phrase} " in f" {top_ontology.build_key(text)} "


# checks the rules of a definition by genus and differentia the
# sentence can still break: a genus or a differentia that names the
# relation itself, a differentia that only repeats the genus, and an
# example inside the definition
def check_aristotelian(name, genus, differentia, issues):
    name_phrase = read_phrase(name)
    genus_phrase = read_phrase(genus["label"])

    # circular definitions
    if name_phrase and name_phrase == genus_phrase:
        add_issue(issues, "circular", f"the Aristotelian definition is circular: its genus "
                                      f"'{genus['label']}' is the name '{name}' itself")
    elif contains_phrase(differentia, name_phrase):
        add_issue(issues, "circular", f"the Aristotelian definition is circular: its "
                                      f"differentia uses the name '{name}'")

    # differentia that repeats the genus
    if (genus["label"] != prompts.GENERIC_GENUS and genus_phrase != name_phrase
            and contains_phrase(differentia, genus_phrase)):
        add_issue(issues, DIFFERENTIA_KEY, f"the differentia repeats the genus "
                                           f"'{genus['label']}' instead of setting the "
                                           "relation apart from it")

    # example inside the definition
    if EXAMPLE_MARKERS.search(differentia):
        add_issue(issues, DIFFERENTIA_KEY, "the differentia gives an example, which does "
                                           "not belong in the definition")


# splits the usage example in its parts
def split_example(text):
    parts = []
    for part in text.split("|"):
        parts.append(part.strip())
    return parts


# builds the new version of the relation once it sits in the top
# level ontology, the definition takes the form "b <name> c =Def b is
# a X & c is a Y & Z" when both classes are of the ontology, an aligned
# relation also takes the other fields the model wrote, each one only
# when it is usable: a lower snake_case name no other relation has,
# since merge_global left one relation per name, and a usage example
# with the same two entities and the name as its predicate, anything
# else keeps the field it was meant to replace
def rewrite_relation(relation, answer, record, taken):
    aligned = dict(relation)
    aligned.pop(tree.NODE_KEY, None)

    if record["status"] == ALIGNED:
        # the new name, when it is valid and free
        if answer["name"]:
            name = relations.build_snake_name(answer["name"])
        else:
            name = ""
        if name and relations.NAME_PATTERN.fullmatch(name) and name not in taken:
            aligned["name"] = name
            taken.discard(relation.get("name"))
            taken.add(name)

        if answer["description"]:
            aligned["description"] = answer["description"]

        # the example with the name as its predicate
        old = split_example(relation.get("usage_example", ""))
        new = split_example(answer["usage_example"])
        if len(new) == 3 and "" not in new:
            aligned["usage_example"] = f"{new[0]} | {aligned['name']} | {new[2]}"
        elif len(old) == 3:
            aligned["usage_example"] = f"{old[0]} | {aligned['name']} | {old[2]}"

    # the definition in the style of the ontology
    definition = build_definition(aligned["name"], record, answer["condition"])
    if definition:
        aligned["definition"] = definition
    else:
        add_issue(record["issues"], "definition",
                  "the definition was kept as it was: it needs a subject class and an "
                  f"object class of {record['ontology']} and a condition")

    # the aristotelian definition
    genus = choose_genus(relation.get("relation_type", ""))
    record["genus"] = genus
    differentia = read_differentia(answer[DIFFERENTIA_KEY],
                                   (answer["name"], aligned["name"], relation.get("name")))
    aristotelian = build_aristotelian_definition(aligned["name"], genus["label"], differentia)
    if aristotelian:
        aligned[ARISTOTELIAN_KEY] = aristotelian
        check_aristotelian(aligned["name"], genus, differentia, record["issues"])
    else:
        add_issue(record["issues"], ARISTOTELIAN_KEY,
                  "no Aristotelian definition (X is a Y that Z) was assembled: the "
                  "model wrote no differentia")

    # the fields that changed
    changed = []
    for field in REWRITTEN_FIELDS:
        if aligned.get(field) != relation.get(field):
            changed.append(field)
    record["aligned_from"] = relation.get("name", "")
    record["changed"] = changed

    # the reason of the model explains each changed field
    if answer["reason"]:
        rationale = {}
        for field in changed:
            rationale[field] = answer["reason"]
        aligned[relations.RATIONALE_KEY] = rationale
    return aligned


# iri of the relation in the aligned ontology
def build_relation_iri(relation):
    return f"{config.ALIGNED_ONTOLOGY_IRI}#{relation['name']}"


# writes the aligned relations as object properties of their own
# ontology, which imports the ontologies of ontology/ and puts each
# relation under the property it was aligned to
def build_owl(found, ontology):
    # header with the imports
    lines = [
        '<?xml version="1.0"?>',
        '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"',
        '         xmlns:rdfs="http://www.w3.org/2000/01/rdf-schema#"',
        '         xmlns:owl="http://www.w3.org/2002/07/owl#"',
        '         xmlns:skos="http://www.w3.org/2004/02/skos/core#">',
        f'    <owl:Ontology rdf:about={quoteattr(config.ALIGNED_ONTOLOGY_IRI)}>',
    ]
    for iri in dict.fromkeys(ontology.iris):
        lines.append(f'        <owl:imports rdf:resource={quoteattr(iri)}/>')
    lines.append('    </owl:Ontology>')

    # one property per relation
    for relation in found:
        record = relation.get(ALIGNMENT_KEY) or {}
        lines.append("")
        lines.append(f'    <owl:ObjectProperty rdf:about={quoteattr(build_relation_iri(relation))}>')
        lines.append(f'        <rdfs:label xml:lang="en">{escape(relation["name"])}</rdfs:label>')

        # the texts of the relation
        for tag, field in (("skos:definition", "definition"), ("skos:definition", ARISTOTELIAN_KEY),
                           ("rdfs:comment", "description"), ("skos:example", "usage_example")):
            if relation.get(field):
                lines.append(f'        <{tag} xml:lang="en">{escape(relation[field])}</{tag}>')

        # the property it was aligned to
        if record.get("status") == ALIGNED:
            if record["match"] == EQUIVALENT:
                tag = "owl:equivalentProperty"
            else:
                tag = "rdfs:subPropertyOf"
            lines.append(f'        <{tag} rdf:resource={quoteattr(record["property"]["iri"])}/>')

        # the domain and the range
        for tag, key in (("rdfs:domain", "subject_class"), ("rdfs:range", "object_class")):
            if record.get(key):
                lines.append(f'        <{tag} rdf:resource={quoteattr(record[key]["iri"])}/>')
        lines.append('    </owl:ObjectProperty>')

    lines.append('</rdf:RDF>')
    return "\n".join(lines) + "\n"


# aligns every relation and returns the final relations, each aligned
# one replaced by its new version, which enters the tree as a node of
# its own above the node verify left
def align_all(found, ontology):
    answers = load_answers()
    listed = (top_ontology.format_classes(ontology), top_ontology.format_properties(ontology))

    tally = defaultdict(int)
    started_at = time.time()
    final = []

    # the names already used
    taken = set()
    for relation in found:
        taken.add(relation.get("name"))

    # loop over the relations
    for position, relation in enumerate(found):
        console.update_status(
            step="Aligning",
            unit=f"{position + 1}/{len(found)} · '{relation.get('name')}'",
            relations=f"{tally[ALIGNED]} aligned, {tally[UNALIGNED]} without a match",
            elapsed=console.format_elapsed_since(started_at),
        )

        answer, reused = ask_model(relation, ontology, listed, answers)
        if reused:
            tally["reused"] += 1

        # checks the answer
        record = build_record(ontology, answer)
        tally[record["status"]] += 1
        if record["status"] == ALIGNED:
            tally[record["match"]] += 1

        # a relation no property of the ontology fits still gets its
        # definition in the form of the ontology, and so a node of its
        # own, when both classes were found
        if answer:
            aligned = rewrite_relation(relation, answer, record, taken)
        else:
            aligned = None

        # counts the result
        if record["issues"]:
            tally["warned"] += 1
        if aligned is not None and "definition" in record["changed"]:
            tally["defined"] += 1
        if aligned is not None and ARISTOTELIAN_KEY in record["changed"]:
            tally["aristotelian"] += 1

        # nothing changed, the relation only gets the record
        if aligned is None or (record["status"] != ALIGNED and not record["changed"]):
            record.pop("aligned_from", None)
            record.pop("changed", None)
            relation[ALIGNMENT_KEY] = record
            tree.annotate(relation, ALIGNMENT_KEY, record)
            final.append(relation)
            continue

        # the new version enters the tree above the old one
        aligned[ALIGNMENT_KEY] = record
        tree.record(aligned, [relation], action=ACTION_ALIGNED)
        for key in (ALIGNMENT_KEY, "verification"):
            if aligned.get(key) is not None:
                tree.annotate(aligned, key, aligned[key])
        if record["changed"]:
            tally["rewritten"] += 1
        final.append(aligned)

    return final, tally


# loads every ontology of ontology/ and combines them in one,
# so the relations are aligned to all of them at once
def load_ontology():
    paths = top_ontology.find_files()
    if not paths:
        console.show_error(f"No ontology found: put an OWL file in "
                           f"{config.ONTOLOGY_DIR.relative_to(config.BASE_DIR)}/.")
        return None

    # a file that cannot be read is skipped with a warning
    loaded = []
    for path in paths:
        if not path.is_file():
            console.show_warning(f"TOP_ONTOLOGY_FILE names {path}, which does not exist; "
                                 "skipping it.")
            continue
        try:
            loaded.append(top_ontology.load(path))
        except (OSError, ValueError) as error:
            console.show_warning(f"Skipping {path.name}: {error}")
    if not loaded:
        console.show_error("None of the ontologies could be read.")
        return None

    for ontology in loaded:
        console.show_info(f"  {ontology.path.name}: {ontology.name} "
                          f"({len(ontology.classes)} classes, {len(ontology.properties)} relations)")
    try:
        return top_ontology.combine(loaded)
    except ValueError as error:
        console.show_error(str(error))
        return None


# returns only the entries that are relations
def keep_relations(entries):
    found = []
    for relation in entries:
        if isinstance(relation, dict):
            found.append(relation)
    return found


# returns what verify kept, the final file has it until this stage
# replaces it with the aligned versions, so I set it aside first, and
# running this stage again starts from that copy instead of its output
def load_input():
    found = keep_relations(store.load_json(config.FINAL_FILE, []))

    # the final file was already aligned, uses the copy
    for relation in found:
        if ALIGNMENT_KEY in relation:
            return keep_relations(store.load_json(config.VERIFIED_FILE, []))

    if found:
        store.save_json(found, config.VERIFIED_FILE)
    return found


# runs the align stage and returns True or False
def run(options=None):
    # checks if the verify stage already ran
    if not config.FINAL_FILE.exists():
        console.show_error(f"{config.FINAL_FILE.name} not found — run the 'verify' stage first.")
        return False

    found = load_input()
    if not found:
        console.show_error(f"There is nothing to align: {config.FINAL_FILE.name} is empty, or "
                           f"already aligned without {config.VERIFIED_FILE.name} beside it.")
        return False

    ontology = load_ontology()
    if ontology is None:
        return False

    relations.reset_counts()
    tree.begin("align")
    console.show_info(f"Aligning {len(found)} relation(s) to {ontology.name} "
                      f"({len(ontology.classes)} classes, {len(ontology.properties)} relations, "
                      f"from {len(ontology.file_names)} file(s) in {config.ONTOLOGY_DIR.name}/)…")

    # aligns and saves the relations and the owl
    final, tally = align_all(found, ontology)
    store.save_json(final, config.FINAL_FILE)
    store.save_text_safely(build_owl(final, ontology), config.ALIGNED_OWL_FILE)
    tree.record_layer(final)
    tree.finish()
    config.ALIGN_PROGRESS_FILE.unlink(missing_ok=True)

    # shows the summary
    console.clear_status()
    console.show_success(f"Alignment finished: {tally[ALIGNED]} of {len(found)} relation(s) "
                         f"aligned to {ontology.name}.")
    summary = [
        ("Relations in", len(found)),
        ("Aligned as subproperties", tally[SUBPROPERTY]),
        ("Aligned as equivalent", tally[EQUIVALENT]),
        ("Written again to fit the ontology", tally["rewritten"]),
        ("Definitions as b R c =Def b is a X & c is a Y & Z (BFO)", tally["defined"]),
        ("Aristotelian definitions as X is a Y that Z (genus and differentia)",
         tally["aristotelian"]),
        ("No relation of the ontology fits", tally[UNALIGNED]),
        ("With a warning (unknown name, domain, range, definition or circularity)",
         tally["warned"]),
    ]
    if tally[UNANSWERED]:
        summary.append(("No readable answer", tally[UNANSWERED]))
    if tally["reused"]:
        summary.append(("Answers reused from the checkpoint", tally["reused"]))
    summary += [
        *relations.build_counts_summary(),
        ("Saved to", f"{config.FINAL_FILE.name} and {config.ALIGNED_OWL_FILE.name}"),
    ]
    console.show_summary(summary)
    return True


if __name__ == "__main__":
    sys.exit(config.run_single_stage(run, "align"))
