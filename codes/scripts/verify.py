# used libraries
import hashlib
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

# lets the stage run alone and still find the other scripts
sys.path.insert(0, str(Path(__file__).resolve().parent))

import config
import console
import ollama
import prompts
import relations
import store
import tree


# key of the record of the verification inside the relation
VERIFICATION_KEY = "verification"

# severity of each issue found by the checks
ERROR = "error"
WARNING = "warning"
REPAIRED = "repaired"

# what the model may say about the kind of the relation
ONTOLOGICAL = "ontological"
SYNTACTIC = "syntactic"
VERDICTS = (ONTOLOGICAL, SYNTACTIC)

# the two questions go in separate requests, when I asked
# both together the model let one decide the other and
# rejected as inconsistent relations it only found syntactic
KIND_QUESTION = "verify_kind"
CONSISTENCY_QUESTION = "verify_consistency"

# reads each field from an answer whose json never closed
FIELD_IN_TEXT = {
    "verdict": re.compile(r'"verdict"\s*:\s*"(ontological|syntactic)"', re.IGNORECASE),
    "consistent": re.compile(r'"consistent"\s*:\s*"?(true|false)"?', re.IGNORECASE),
    "reason": re.compile(r'"reason"\s*:\s*"((?:[^"\\]|\\.)*)', re.DOTALL),
}

# final status of a relation
ACCEPTED = "accepted"
REJECTED = "rejected"
UNVERIFIED = "unverified"


# adds one issue to the list
def add_issue(issues, severity, code, message):
    issues.append({"severity": severity, "code": code, "message": message})


# checks if the relation is whole enough for the
# other checks to mean anything
def check_fields(relation, issues):
    for field in relations.RELATION_FIELDS:
        value = relation.get(field)
        if not isinstance(value, str) or not value.strip():
            add_issue(issues, ERROR, "fields", f"the field '{field}' is empty")

    if issues:
        return False

    if not relations.NAME_PATTERN.fullmatch(relation["name"]):
        add_issue(issues, ERROR, "name", f"'{relation['name']}' is not a lower snake_case name "
                                         "of one to three words")
    return True


# returns the subject and the object of the usage example, or None
# when it is not a triple, a predicate that drifted from the name
# is set back to it, since the prompts ask for the name as it is
def check_triple(relation, issues):
    parts = []
    for part in relation["usage_example"].split("|"):
        parts.append(part.strip())

    # the example must have three parts, none empty
    if len(parts) != 3 or "" in parts:
        add_issue(issues, ERROR, "usage_example",
                  f"'{relation['usage_example']}' is not 'Subject | Predicate | Object'")
        return None

    # puts the name back in the predicate
    subject, predicate, target = parts
    if predicate != relation["name"]:
        relation["usage_example"] = f"{subject} | {relation['name']} | {target}"
        add_issue(issues, REPAIRED, "predicate",
                  f"the predicate '{predicate}' was replaced by the name '{relation['name']}'")

    # the subject and the object cannot be the same thing
    if relations.strip_to_plain_text(subject) == relations.strip_to_plain_text(target):
        add_issue(issues, ERROR, "same_entity",
                  f"the subject '{subject}' and the object '{target}' are the same entity")
    return subject, target


# checks if the class exists and if the definition names its genus
def check_class(relation, issues):
    relation_type = relation["relation_type"]

    # with classes, the type must be one of the catalogue
    if config.read_current_options().use_classes:
        name = prompts.find_category_name(relation_type)
        if name is None:
            add_issue(issues, ERROR, "class",
                      f"'{relation_type}' is not a class of the catalogue")
            return
        if name != relation_type:
            add_issue(issues, REPAIRED, "class",
                      f"the class '{name}' was written as '{relation_type}'")
            relation["relation_type"] = name
            relation_type = name

    genus_words = prompts.read_genus_words(relation_type)
    if not genus_words:
        return

    # the first sentence of the definition must name the genus
    first_sentence = relations.split_into_sentences(relation["definition"])[0].lower()
    names_genus = False
    for word in genus_words:
        if word in first_sentence:
            names_genus = True
            break
    if not names_genus:
        add_issue(issues, ERROR, "genus",
                  f"the definition does not name the genus of '{relation_type}'")

    # a parthood name must be in the mereological class
    if (relations.PARTHOOD_NAME.search(relation["name"])
            and relation_type != relations.MEREOLOGICAL_CLASS):
        add_issue(issues, ERROR, "parthood",
                  f"the parthood name '{relation['name']}' is filed under '{relation_type}'")


# checks if the subject and the object are in the chunk
def check_evidence(relation, triple, issues):
    chunk = relation.get("query_text")
    if not chunk:
        add_issue(issues, WARNING, "chunk", "no chunk was kept for this relation")
        return

    for role, phrase in zip(("subject", "object"), triple):
        if not relations.is_in_source(phrase, chunk):
            add_issue(issues, WARNING, "grounding",
                      f"the {role} '{phrase}' of the usage example is not in its chunk")


# runs every check of one relation
def check_one(relation):
    issues = []
    if not check_fields(relation, issues):
        return issues

    triple = check_triple(relation, issues)
    check_class(relation, issues)
    if triple is not None:
        check_evidence(relation, triple, issues)
    return issues


# returns the subject and the object as plain text, or None
def read_entities(relation):
    parts = []
    for part in str(relation.get("usage_example") or "").split("|"):
        parts.append(part.strip())

    if len(parts) != 3:
        return None
    return relations.strip_to_plain_text(parts[0]), relations.strip_to_plain_text(parts[2])


# finds the issues that only show across relations: a name used
# twice, which the global merge should have made impossible, and
# two names given to the same pair of entities, which hints that
# one relation was split in two
def check_collection(found):
    issues = defaultdict(list)

    # groups the positions by name and by pair of entities
    by_name = defaultdict(list)
    by_entities = defaultdict(list)
    for position, relation in enumerate(found):
        by_name[relations.build_name_key(relation.get("name", ""))].append(position)
        entities = read_entities(relation)
        if entities and entities[0] and entities[1]:
            by_entities[entities].append(position)

    # names used more than once
    for name, positions in by_name.items():
        if name and len(positions) > 1:
            for position in positions:
                add_issue(issues[position], WARNING, "duplicate_name",
                          f"{len(positions)} relations are named '{name}'")

    # pairs of entities with more than one name
    for entities, positions in by_entities.items():
        names = set()
        for position in positions:
            names.add(found[position].get("name", ""))
        names = sorted(names)
        if len(names) < 2:
            continue

        for position in positions:
            others = []
            for name in names:
                if name != found[position].get("name"):
                    others.append(name)
            add_issue(issues[position], WARNING, "same_entities",
                      f"the same pair '{entities[0]}' / '{entities[1]}' is also related by "
                      f"{', '.join(others)}")

    return issues


# the answer depends only on the model, the question and what the
# prompt shows of the relation, so the checkpoint keeps it by them
def build_answer_key(relation, question):
    shown = [ollama.read_model_name(), question]
    for field in relations.RELATION_FIELDS:
        shown.append(relation.get(field, ""))
    shown.append(relation.get("query_text") or "")
    return hashlib.sha1(json.dumps(shown, ensure_ascii=False).encode("utf-8")).hexdigest()


# loads the answers saved in the checkpoint
def load_answers():
    answers = {}
    for entry in store.load_lines(config.VERIFY_PROGRESS_FILE):
        if isinstance(entry, dict) and entry.get("key"):
            answers[entry["key"]] = entry.get("answer")
    return answers


# reads True or False from a json boolean or its spelling as
# text, and returns None for anything else
def read_flag(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in ("true", "false"):
        return value.strip().lower() == "true"
    return None


# reads the reason in one line
def read_reason(answer):
    return " ".join(str(answer.get("reason") or "").split())


# reads the answer about the kind of the relation
def read_kind(answer):
    if not isinstance(answer, dict):
        return None
    verdict = str(answer.get("verdict") or "").strip().lower()
    if verdict not in VERDICTS:
        return None
    return {"verdict": verdict, "reason": read_reason(answer)}


# reads the answer about the consistency of the relation
def read_consistency(answer):
    if not isinstance(answer, dict):
        return None
    consistent = read_flag(answer.get("consistent"))
    if consistent is None:
        return None
    return {"consistent": consistent, "reason": read_reason(answer)}


# reader and needed field of each question
READERS = {KIND_QUESTION: read_kind, CONSISTENCY_QUESTION: read_consistency}
NEEDED = {KIND_QUESTION: "verdict", CONSISTENCY_QUESTION: "consistent"}


# reads the fields one by one from an answer whose json never
# closed, a model that stops before the last brace already said
# everything it needed to say
def read_fields_from_text(text, question):
    found = {}
    for key, pattern in FIELD_IN_TEXT.items():
        found[key] = pattern.search(text or "")

    needed = NEEDED[question]
    if not found[needed]:
        return None

    # consistent becomes a boolean, the verdict stays as text
    value = found[needed].group(1).lower()
    if needed == "consistent":
        value = value == "true"

    if found["reason"]:
        reason = found["reason"].group(1)
    else:
        reason = ""
    return {needed: value, "reason": reason}


# asks one question about the relation, reusing the checkpoint,
# and returns the answer read and whether it was reused
def ask_question(relation, question, answers):
    read = READERS[question]
    key = build_answer_key(relation, question)
    if key in answers:
        return read(answers[key]), True

    # asks the model
    capture = {}
    answer = relations.ask_and_parse(prompts.build_verification_prompt(relation, question),
                                     want_list=False, check_schema=False, kind="verification",
                                     capture=capture, attempts=2, pause=1)

    # tries to read the fields from the raw text
    if read(answer) is None:
        answer = read_fields_from_text(relations.strip_reasoning(capture.get("answer") or ""),
                                       question)

    # saves the answer in the checkpoint
    store.append_line({"key": key, "answer": answer, "raw": capture.get("answer")},
                      config.VERIFY_PROGRESS_FILE)
    answers[key] = answer
    return read(answer), False


# asks both questions, each in its own request, and returns None
# when the consistency has no answer, since that is the one that
# decides, a missing verdict only stays out of the record
def ask_model(relation, answers):
    kind, kind_reused = ask_question(relation, KIND_QUESTION, answers)
    consistency, consistency_reused = ask_question(relation, CONSISTENCY_QUESTION, answers)
    reused = kind_reused and consistency_reused
    if consistency is None:
        return None, reused

    judged = {"consistent": consistency["consistent"],
              "consistency_reason": consistency["reason"],
              "verdict": None,
              "verdict_reason": ""}
    if kind:
        judged["verdict"] = kind["verdict"]
        judged["verdict_reason"] = kind["reason"]

    # joins the two reasons that are not empty
    reasons = []
    for part in (judged["verdict_reason"], judged["consistency_reason"]):
        if part:
            reasons.append(part)
    judged["reason"] = " ".join(reasons)
    return judged, reused


# checks if some issue has the severity
def has_severity(issues, severity):
    for issue in issues:
        if issue["severity"] == severity:
            return True
    return False


# a relation is kept when no check found an error and the model
# judged it consistent, the kind stays in the record for the
# dashboard to filter, one the model could not judge is kept as
# unverified instead of dropped because of a failed request
def decide(issues, judged):
    if has_severity(issues, ERROR):
        return REJECTED
    if judged is None:
        return UNVERIFIED
    if not judged["consistent"]:
        return REJECTED
    return ACCEPTED


# explains in one line why the relation was rejected
def describe_rejection(issues, judged):
    reasons = []
    for issue in issues:
        if issue["severity"] == ERROR:
            reasons.append(issue["message"])
    if judged is not None and not judged["consistent"]:
        reasons.append(f"judged inconsistent: {judged['consistency_reason']}")
    return "; ".join(reasons)


# chooses the file to verify, the global merge writes its own
# file, runs from before this stage existed only have the final
# file, which then still has the unverified relations
def choose_input():
    if config.GLOBAL_MERGED_FILE.exists():
        return config.GLOBAL_MERGED_FILE

    final = store.load_json(config.FINAL_FILE, [])
    if not isinstance(final, list) or not final:
        return None

    # a final file already verified is not used again
    for relation in final:
        if isinstance(relation, dict) and VERIFICATION_KEY in relation:
            return None
    return config.FINAL_FILE


# verifies every relation and returns the kept, the rejected and the counts
def verify_all(found):
    answers = load_answers()
    across = check_collection(found)

    tally = defaultdict(int)
    kept = []
    rejected = []
    started_at = time.time()

    # loop over the relations
    for position, relation in enumerate(found):
        console.update_status(
            step="Verifying",
            unit=f"{position + 1}/{len(found)} · '{relation.get('name')}'",
            relations=f"{tally[ACCEPTED]} kept, {tally[REJECTED]} rejected",
            elapsed=console.format_elapsed_since(started_at),
        )

        # runs the checks and only asks the model when none found an error
        issues = check_one(relation) + across.get(position, [])
        judged = None
        if not has_severity(issues, ERROR):
            judged, reused = ask_model(relation, answers)
            if reused:
                tally["reused"] += 1

        # counts the result
        status = decide(issues, judged)
        tally[status] += 1
        if status == REJECTED and judged is None:
            tally["by_checks"] += 1
        if has_severity(issues, REPAIRED):
            tally["repaired"] += 1
        if judged is not None:
            if judged["verdict"]:
                tally[judged["verdict"]] += 1
            if not judged["consistent"]:
                tally["inconsistent"] += 1

        # builds the record of the verification
        record = {"status": status, "issues": issues}
        if judged is not None:
            record.update(judged)
        if status == REJECTED:
            record["rejected_because"] = describe_rejection(issues, judged)

        relation[VERIFICATION_KEY] = record
        tree.annotate(relation, VERIFICATION_KEY, record)
        if status == REJECTED:
            rejected.append(relation)
        else:
            kept.append(relation)

    return kept, rejected, tally


# runs the verify stage and returns True or False
def run(options=None):
    # checks if the merge_global stage already ran
    source = choose_input()
    if source is None:
        console.show_error(f"{config.GLOBAL_MERGED_FILE.name} not found — run the "
                           "'merge_global' stage first.")
        return False

    # loads only the entries that are relations
    found = []
    for relation in store.load_json(source, []):
        if isinstance(relation, dict):
            found.append(relation)
    if not found:
        console.show_error(f"{source.name} is empty; there is nothing to verify.")
        return False

    relations.reset_counts()
    tree.begin("verify")
    console.show_info(f"Verifying {len(found)} relation(s) from {source.name}: consistency, "
                      "and whether each one is ontological rather than syntactic…")

    # verifies and saves the result
    kept, rejected, tally = verify_all(found)
    store.save_json(kept, config.FINAL_FILE)
    store.save_json(rejected, config.REJECTED_FILE)
    tree.record_layer(kept, rejected=rejected)
    tree.finish()
    config.VERIFY_PROGRESS_FILE.unlink(missing_ok=True)

    # shows the summary
    console.clear_status()
    console.show_success(f"Verification finished: {len(kept)} relation(s) kept, "
                         f"{len(rejected)} rejected.")
    summary = [
        ("Relations in", len(found)),
        ("Judged ontological", tally[ONTOLOGICAL]),
        ("Judged syntactic", tally[SYNTACTIC]),
        ("Judged inconsistent", tally["inconsistent"]),
        ("Rejected by the checks alone", tally["by_checks"]),
        ("Fields repaired (predicate or class)", tally["repaired"]),
    ]
    if tally[UNVERIFIED]:
        summary.append(("Kept unverified (no readable answer)", tally[UNVERIFIED]))
    if tally["reused"]:
        summary.append(("Answers reused from the checkpoint", tally["reused"]))
    summary += [
        ("Relations kept", len(kept)),
        ("Relations rejected", len(rejected)),
        *relations.build_counts_summary(),
        ("Saved to", f"{config.FINAL_FILE.name} and {config.REJECTED_FILE.name}"),
    ]
    console.show_summary(summary)
    return True


if __name__ == "__main__":
    sys.exit(config.run_single_stage(run, "verify"))
