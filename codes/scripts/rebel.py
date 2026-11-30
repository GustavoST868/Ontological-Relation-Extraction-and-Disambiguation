# used libraries
import os
import re

import config
import console
import local_models


# splits sentences by punctuation when spacy is not available
SENTENCE_FALLBACK = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\"'])")

rebel_model = None
rebel_tokenizer = None
rebel_device = None


# chooses the device of rebel only once
def choose_rebel_device():
    global rebel_device
    if rebel_device is None:
        rebel_device = local_models.choose_device(
            config.REBEL_DEVICE, "REBEL_DEVICE", "REBEL", "rebel-cpu")
    return rebel_device


# moves the model to the device and falls back to the cpu
# when the gpu has no room, leaving the gpu to ollama
def place_on_device(loaded_model, wanted):
    global rebel_device

    # the cpu always has room
    if not wanted.startswith("cuda"):
        loaded_model.to(wanted)
        return wanted

    # tries the gpu
    try:
        loaded_model.to(wanted)
        return wanted
    except Exception as error:
        if "out of memory" not in str(error).lower():
            raise
        console.show_warning(
            f"Not enough VRAM for REBEL ({error.__class__.__name__}); it will run on the "
            "CPU and the GPU stays entirely for the Ollama model.")

    # cleans what was left in the gpu
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass

    rebel_device = "cpu"
    loaded_model.to("cpu")
    return "cpu"


# loads the tokenizer and the model of rebel only once
def load_rebel():
    global rebel_model, rebel_tokenizer
    if rebel_model is not None:
        return rebel_model, rebel_tokenizer

    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    name = config.REBEL_MODEL
    wanted = choose_rebel_device()
    console.show_detail(f"Loading the REBEL extractor '{name}'…")

    # a name that is not a folder comes from the cache,
    # I only go to the internet when it is not there
    arguments = {}
    if not os.path.isdir(name):
        config.MODEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        arguments["cache_dir"] = str(config.MODEL_CACHE_DIR)
        if local_models.is_model_downloaded(name):
            arguments["local_files_only"] = True
        else:
            console.show_info(f"Downloading REBEL into '{config.MODEL_CACHE_DIR}' "
                              "(~1.6 GiB, first time only)…")
        if config.HF_TOKEN:
            arguments["token"] = config.HF_TOKEN

    # loads and puts the model on the device
    rebel_tokenizer = AutoTokenizer.from_pretrained(name, **arguments)
    rebel_model = AutoModelForSeq2SeqLM.from_pretrained(name, **arguments)
    where = place_on_device(rebel_model, wanted)

    rebel_model.eval()
    console.show_detail(f"REBEL '{name}' ready on '{where}'.")
    return rebel_model, rebel_tokenizer


# loads rebel before the stage starts
def prepare_rebel():
    load_rebel()


# removes rebel from memory and from the gpu
def unload_rebel():
    global rebel_model, rebel_tokenizer
    if rebel_model is None:
        return

    import gc

    del rebel_model
    rebel_model = None
    rebel_tokenizer = None
    gc.collect()
    local_models.empty_gpu_cache()

    console.show_detail("REBEL unloaded from memory.")


# splits the text into sentences with spacy, and by
# punctuation when spacy fails
def split_into_sentences(text):
    text = " ".join((text or "").split())
    if not text:
        return []

    # I used try so a missing spacy model does not stop rebel
    try:
        import language
        sentences = language.split_into_sentences(text)
        if sentences:
            return sentences
    except Exception as error:
        console.show_once("rebel-sentence-fallback",
                          f"spaCy sentence splitting unavailable ({error}); falling back to "
                          "punctuation.", console.show_warning)

    # splits by punctuation
    sentences = []
    for part in SENTENCE_FALLBACK.split(text):
        if part.strip():
            sentences.append(part.strip())
    return sentences


# groups the sentences in windows that overlap, so a relation
# split between two sentences still fits in one window
def build_sentence_windows(text):
    sentences = split_into_sentences(text)
    if not sentences:
        return []

    size = max(1, config.REBEL_WINDOW_SENTENCES)
    stride = max(1, config.REBEL_WINDOW_STRIDE)
    if len(sentences) <= size:
        return [" ".join(sentences)]

    # loop to slide the window over the sentences
    windows = []
    for start in range(0, len(sentences), stride):
        window = " ".join(sentences[start:start + size])
        if window and window not in windows:
            windows.append(window)
        if start + size >= len(sentences):
            break
    return windows


# adds the triple when its three parts are filled
def close_triple(triples, subject, relation, target):
    if subject.strip() and relation.strip() and target.strip():
        triples.append({
            "head": " ".join(subject.split()),
            "type": " ".join(relation.split()),
            "tail": " ".join(target.split()),
        })


# reads the triples from the text generated by rebel, which
# has the form <triplet> subject <subj> object <obj> relation
def read_triples(decoded):
    triples = []
    subject = ""
    relation = ""
    target = ""
    reading = None

    # removes the special tokens that are not markers
    text = decoded.replace("<s>", "").replace("<pad>", "").replace("</s>", "")

    # loop over the tokens, each marker changes the part being read
    for token in text.split():
        if token == "<triplet>":
            close_triple(triples, subject, relation, target)
            subject = ""
            relation = ""
            target = ""
            reading = "subject"
        elif token == "<subj>":
            close_triple(triples, subject, relation, target)
            target = ""
            relation = ""
            reading = "object"
        elif token == "<obj>":
            relation = ""
            reading = "relation"
        elif reading == "subject":
            subject += " " + token
        elif reading == "object":
            target += " " + token
        elif reading == "relation":
            relation += " " + token

    close_triple(triples, subject, relation, target)
    return triples


# key that ignores the case, used to remove repeated triples
def build_triple_key(triple):
    return (triple["head"].strip().lower(),
            triple["type"].strip().lower(),
            triple["tail"].strip().lower())


# runs rebel over the windows on the device
def generate_sequences(loaded_model, loaded_tokenizer, windows, where, beams, returned):
    import torch

    inputs = loaded_tokenizer(
        windows,
        max_length=config.REBEL_MAX_INPUT_TOKENS,
        padding=True,
        truncation=True,
        return_tensors="pt",
    ).to(where)

    with torch.no_grad():
        return loaded_model.generate(
            **inputs,
            max_length=config.REBEL_MAX_OUTPUT_TOKENS,
            num_beams=beams,
            num_return_sequences=returned,
            length_penalty=0.0,
            early_stopping=True,
        )


# extracts the triples of the text with rebel
def extract_triples(text):
    global rebel_device

    windows = build_sentence_windows(text)
    if not windows:
        return []

    import torch

    loaded_model, loaded_tokenizer = load_rebel()
    beams = max(1, config.REBEL_BEAMS)
    returned = max(1, min(config.REBEL_RETURNED_SEQUENCES, beams))

    # generates on the gpu and moves to the cpu when it gets full
    try:
        generated = generate_sequences(loaded_model, loaded_tokenizer, windows,
                                       choose_rebel_device(), beams, returned)
    except torch.cuda.OutOfMemoryError as error:
        console.show_warning(
            f"REBEL ran out of VRAM while generating ({error}); moving it to the CPU.")
        rebel_device = "cpu"
        loaded_model.to("cpu")
        torch.cuda.empty_cache()
        generated = generate_sequences(loaded_model, loaded_tokenizer, windows,
                                       "cpu", beams, returned)

    decoded = loaded_tokenizer.batch_decode(generated, skip_special_tokens=False)

    # keeps each triple once, with the window it came from
    # each window returns "returned" sequences in a row
    found = {}
    for position, sequence in enumerate(decoded):
        window = windows[position // returned]
        for triple in read_triples(sequence):
            key = build_triple_key(triple)
            if key in found:
                continue
            triple["window"] = window
            found[key] = triple

    # cuts the list at the limit of the settings
    triples = list(found.values())
    limit = config.REBEL_MAX_TRIPLES
    if limit > 0 and len(triples) > limit:
        console.show_detail(f"REBEL returned {len(triples)} triples for this snippet; keeping "
                            f"the first {limit} (REBEL_MAX_TRIPLETS_PER_CHUNK).")
        triples = triples[:limit]

    return triples
