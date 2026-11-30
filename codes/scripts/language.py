# used libraries
import subprocess
import sys

import config
import console


# spacy tags of the verbs
VERB_TAGS = {"VERB", "AUX"}

# dependency links used to build the skeleton of the verbs
SUBJECT_LINKS = {"nsubj", "nsubjpass", "csubj", "csubjpass"}
OBJECT_LINKS = {"dobj", "obj", "attr", "oprd", "acomp", "dative", "xcomp"}
PREPOSITION_LINKS = {"prep", "agent"}
CLAUSE_LINKS = {"acl", "relcl", "advcl", "pcomp"}

# limits so the skeleton does not get bigger than the text
MAX_SKELETON_LINES = 12
MAX_LINKS_PER_VERB = 3

loaded_pipelines = {}


# downloads the spacy model when it is not installed
def download_model(name):
    try:
        import spacy
        spacy.load(name)
    except OSError:
        console.show_info(f"spaCy model '{name}' not found; downloading it now…")
        subprocess.run([sys.executable, "-m", "spacy", "download", name], check=True)
    except ImportError:
        raise RuntimeError("spaCy is not installed. Install it with: pip install spacy")


# loads the spacy model only once and keeps it in memory
def load_pipeline(name=None):
    name = name or config.SPACY_MODEL
    if name not in loaded_pipelines:
        download_model(name)
        import spacy
        loaded_pipelines[name] = spacy.load(name)
    return loaded_pipelines[name]


# loads the model before the stage starts
def prepare_pipeline():
    load_pipeline()
    console.show_detail(f"Linguistic model '{config.SPACY_MODEL}' ready.")


# removes the spacy models from memory
def unload_pipeline():
    if not loaded_pipelines:
        return

    import gc

    loaded_pipelines.clear()
    gc.collect()
    console.show_detail("Linguistic model unloaded from memory.")


# splits the text into sentences that are not empty
def split_into_sentences(text):
    sentences = []
    for sentence in load_pipeline()(text).sents:
        if sentence.text.strip():
            sentences.append(sentence.text.strip())
    return sentences


# returns the noun phrase that contains the token
def find_noun_phrase(token):
    for chunk in token.doc.noun_chunks:
        if chunk.start <= token.i < chunk.end:
            return chunk.text
    return token.text


# returns the noun phrase plus its first prepositional
# complement, like "rocks of the basin"
def find_extended_phrase(token):
    phrase = find_noun_phrase(token)

    for child in token.children:
        if child.dep_ != "prep":
            continue
        for grandchild in child.children:
            if grandchild.dep_ == "pobj":
                return f"{phrase} {child.text} {find_noun_phrase(grandchild)}"

    return phrase


# finds the subject and the complements of a verb
def find_verb_connections(verb):
    subject = None
    objects = []
    prepositional = []

    # loop to classify the children of the verb
    for child in verb.children:
        if child.dep_ in SUBJECT_LINKS and subject is None:
            subject = find_noun_phrase(child)
        elif child.dep_ in OBJECT_LINKS:
            objects.append(("", find_extended_phrase(child)))
        elif child.dep_ in PREPOSITION_LINKS:
            for grandchild in child.children:
                if grandchild.dep_ == "pobj":
                    prepositional.append((child.text, find_noun_phrase(grandchild)))

    # in a relative clause the subject is the noun it describes
    if subject is None and verb.dep_ in CLAUSE_LINKS:
        subject = find_noun_phrase(verb.head)

    links = objects + prepositional
    return subject, links[:MAX_LINKS_PER_VERB]


# builds one line "subject — verb — complements" for each verb
def build_verb_skeleton(text):
    if not text or not text.strip():
        return ""

    lines = []
    for token in load_pipeline()(text):
        # skips what is not a main verb
        if token.pos_ not in VERB_TAGS:
            continue
        if token.dep_ in ("aux", "auxpass"):
            continue

        # skips the verbs without subject or complement
        subject, links = find_verb_connections(token)
        if not subject or not links:
            continue

        # joins the auxiliaries to the verb
        auxiliaries = []
        for child in token.lefts:
            if child.dep_ in ("aux", "auxpass"):
                auxiliaries.append(child.text)
        verb = f"{' '.join(auxiliaries)} {token.text}".strip()

        # joins the complements
        complements = []
        for label, phrase in links:
            complements.append(f"{label} {phrase}".strip())
        tied = ", ".join(complements)

        lines.append(f"- {subject} — {verb} — {tied}")
        if len(lines) >= MAX_SKELETON_LINES:
            break

    return "\n".join(lines)


# adds the skeleton of the verbs below the text
def annotate_text(text):
    skeleton = build_verb_skeleton(text)
    if not skeleton:
        return text
    return f"{text}\n\nVerbs and what they connect:\n{skeleton}"
