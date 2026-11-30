# used libraries
import argparse
import os
from dataclasses import dataclass, asdict, field
from pathlib import Path


# folders of the project
SCRIPTS_DIR = Path(__file__).resolve().parent
BASE_DIR = SCRIPTS_DIR.parent

PAPERS_DIR = BASE_DIR / "papers"
RAG_DIR = BASE_DIR / "rag"
RAG_INDEX_DIR = RAG_DIR / ".index"
# the one corpus the prompts draw on, the ontology literature in rag/Paper Ontology/
RAG_CORPUS = "Paper Ontology"

PROMPTS_DIR = BASE_DIR / "prompts"

# the ontologies the last stage aligns the relations to, every
# owl file in it, combined, TOP_ONTOLOGY_FILE adds one kept anywhere else
ONTOLOGY_DIR = BASE_DIR / "ontology"

# one prompt file per stage, in the order the stages run, the reading
# of the snippet happens inside extraction but is a request of its own
PROMPT_FILES = (
    PROMPTS_DIR / "reading.txt",
    PROMPTS_DIR / "extract.txt",
    PROMPTS_DIR / "merge.txt",
    PROMPTS_DIR / "disambiguate.txt",
    PROMPTS_DIR / "merge_global.txt",
    PROMPTS_DIR / "verify.txt",
    PROMPTS_DIR / "align.txt",
)

# the relation typology, each category with its definition and references
CATEGORIES_FILE = PROMPTS_DIR / "relation_categories.json"

# cache of the hugging face models
MODEL_CACHE_DIR = BASE_DIR / "model"

# files each stage leaves for the next one
RESULT_DIR = BASE_DIR / "result"
RAW_FILE = RESULT_DIR / "relations_raw.jsonl"
MERGED_FILE = RESULT_DIR / "relations_merged.json"
DEDUPLICATED_FILE = RESULT_DIR / "relations_deduplicated.json"
GLOBAL_MERGED_FILE = RESULT_DIR / "relations_merged_global.json"
FINAL_FILE = RESULT_DIR / "relations_extracted.json"
REJECTED_FILE = RESULT_DIR / "relations_rejected.json"
CLUSTERS_DIR = RESULT_DIR / "clusters"
CLUSTER_NAMES_FILE = RESULT_DIR / "cluster_names.json"
TREE_FILE = RESULT_DIR / "relations_tree.json"
ISOLATED_FILE = CLUSTERS_DIR / "isolated_relations.json"
ALIGNED_OWL_FILE = RESULT_DIR / "relations_aligned.owl"
VERIFIED_FILE = RESULT_DIR / "relations_verified.json"

# checkpoints of the stages
EXTRACT_PROGRESS_FILE = RESULT_DIR / "extraction_progress.jsonl"
DISAMBIGUATE_PROGRESS_FILE = RESULT_DIR / "disambiguation_progress.json"
VERIFY_PROGRESS_FILE = RESULT_DIR / "verification_progress.jsonl"
ALIGN_PROGRESS_FILE = RESULT_DIR / "alignment_progress.jsonl"

# files removed once a whole run is saved
WORKING_FILES = (RAW_FILE, MERGED_FILE, DEDUPLICATED_FILE, GLOBAL_MERGED_FILE, FINAL_FILE,
                 REJECTED_FILE, CLUSTER_NAMES_FILE, TREE_FILE, VERIFIED_FILE, ALIGNED_OWL_FILE,
                 EXTRACT_PROGRESS_FILE, DISAMBIGUATE_PROGRESS_FILE, VERIFY_PROGRESS_FILE,
                 ALIGN_PROGRESS_FILE)

# folders of the saved runs, exports and reports
SNAPSHOTS_DIR = RESULT_DIR / "models"
RUNS_DIR = RESULT_DIR / "runs"
EXPORTS_DIR = RESULT_DIR / "exports"
REPORTS_DIR = RESULT_DIR / "reports"

# page of the dashboard
WEB_DIR = SCRIPTS_DIR / "web"
WEB_INDEX_FILE = WEB_DIR / "index.html"
LOGO_FILE = SCRIPTS_DIR / "assets" / "logo-inf-ufrgs.jpg"

# file with the settings of the user
ENV_FILE = BASE_DIR / ".env"



# reads a text setting, with the default when it is empty
def read_text_setting(name, default):
    value = (os.getenv(name) or "").strip()
    return value or default


# reads a number setting, with the default when it is empty or invalid
def read_number_setting(name, default):
    value = (os.getenv(name) or "").strip()
    if not value:
        return default
    try:
        return float(value)
    except ValueError:
        return default


# reads a whole number setting
def read_whole_number_setting(name, default):
    return int(read_number_setting(name, default))


# reads a yes or no setting
def read_flag_setting(name, default):
    value = (os.getenv(name) or "").strip().lower()
    if value in ("1", "true", "yes", "on"):
        return True
    if value in ("0", "false", "no", "off"):
        return False
    return default


# the english bge models expect an instruction before the questions
def choose_query_prefix(model_name):
    name = (model_name or "").lower()
    if "bge" in name and "-en" in name:
        return BGE_QUERY_INSTRUCTION
    return ""


# general settings
HF_TOKEN = os.getenv("HF_TOKEN") or None
SEED = 42
VERBOSE = read_flag_setting("VERBOSE", False)

# ollama
OLLAMA_HOST = read_text_setting("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = read_text_setting("OLLAMA_EXTRACTION_MODEL", "gemma3:12b")
OLLAMA_MAX_PARAMETERS = read_number_setting("OLLAMA_MAX_PARAMETERS", 12)
OLLAMA_KEEP_ALIVE = read_text_setting("OLLAMA_KEEP_ALIVE", "30m")

# ollama cloud, a model whose name ends in "-cloud" (or ":cloud"
# when it has no tag), as ollama itself names them, runs on
# ollama.com instead of the local gpu, with OLLAMA_API_KEY the
# requests go straight to OLLAMA_CLOUD_HOST, without it they go
# through the local daemon, which forwards them after `ollama signin`
OLLAMA_CLOUD_HOST = read_text_setting("OLLAMA_CLOUD_HOST", "https://ollama.com")
OLLAMA_CLOUD_TIMEOUT = read_number_setting("OLLAMA_CLOUD_TIMEOUT", 900)
OLLAMA_CLOUD_RETRIES = read_whole_number_setting("OLLAMA_CLOUD_RETRIES", 5)

# size of the context and of the answer
CONTEXT_SIZE = read_whole_number_setting("OLLAMA_NUM_CTX", 0)
CONTEXT_MARGIN = read_whole_number_setting("OLLAMA_CTX_MARGIN", 2048)
CONTEXT_LIMIT = read_whole_number_setting("OLLAMA_CTX_MAX", 0)
CONTEXT_LIMIT_FALLBACK = read_whole_number_setting("OLLAMA_CTX_MAX_FALLBACK", 32768)
CHARS_PER_TOKEN = read_number_setting("OLLAMA_CHARS_PER_TOKEN", 3.0)
MAX_ANSWER_TOKENS = read_whole_number_setting("OLLAMA_NUM_PREDICT", -1)

# the model is loaded again after this many requests
RECYCLE_EVERY = read_whole_number_setting("LLM_RECYCLE_EVERY", 100)
RECYCLE_PAUSE = read_number_setting("LLM_RECYCLE_PAUSE", 3)

# embeddings
EMBEDDING_MODEL = read_text_setting("EMBEDDING_MODEL", "BAAI/bge-large-en-v1.5")
EMBEDDING_DEVICE = read_text_setting("EMBEDDING_DEVICE", "auto")
EMBEDDING_BATCH_SIZE = read_whole_number_setting("EMBEDDING_BATCH_SIZE", 0)

BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
EMBEDDING_QUERY_PREFIX = os.getenv("EMBEDDING_QUERY_PREFIX",
                                   choose_query_prefix(EMBEDDING_MODEL))

# two relations with this similarity go to the same cluster
SIMILARITY_THRESHOLD = read_number_setting("RELATION_SIMILARITY_THRESHOLD", 0.80)

# the cosine similarity a reference sentence needs to reach a prompt
# with bge-large-en-v1.5 a geology paragraph and an unrelated ontology
# sentence already score about 0.5 (the median of a run was 0.53 and
# the highest 0.64), so 0.57 keeps roughly the closest tenth, another
# embedding model needs its own value
RAG_MIN_SCORE = read_number_setting("RAG_MIN_SCORE", 0.57)

# spacy
SPACY_MODEL = read_text_setting("POS_MODEL", "en_core_web_sm")

# rebel
REBEL_MODEL = read_text_setting("REBEL_MODEL_ID", "Babelscape/rebel-large")
REBEL_DEVICE = read_text_setting("REBEL_DEVICE", "auto")
REBEL_WINDOW_SENTENCES = read_whole_number_setting("REBEL_WINDOW_SENTENCES", 2)
REBEL_WINDOW_STRIDE = read_whole_number_setting("REBEL_WINDOW_STRIDE", 1)
REBEL_BEAMS = read_whole_number_setting("REBEL_NUM_BEAMS", 3)
REBEL_RETURNED_SEQUENCES = read_whole_number_setting("REBEL_NUM_RETURN_SEQUENCES", 3)
REBEL_MAX_INPUT_TOKENS = read_whole_number_setting("REBEL_MAX_INPUT_TOKENS", 256)
REBEL_MAX_OUTPUT_TOKENS = read_whole_number_setting("REBEL_MAX_OUTPUT_TOKENS", 256)
REBEL_MAX_TRIPLES = read_whole_number_setting("REBEL_MAX_TRIPLETS_PER_CHUNK", 25)

# shorter sentences are not read on their own
MIN_SENTENCE_CHARACTERS = read_whole_number_setting("MIN_SENTENCE_CHARACTERS", 30)

DASHBOARD_PORT = read_whole_number_setting("DASHBOARD_PORT", 8765)

# namespace of the aligned relations in relations_aligned.owl
ALIGNED_ONTOLOGY_IRI = read_text_setting("ALIGNED_ONTOLOGY_IRI",
                                         "http://example.org/relation-extraction/relations")


# reads the value of a setting as .env has it now,
# not as it was when the process started
def read_saved_setting(name):
    try:
        lines = ENV_FILE.read_text(encoding="utf-8").splitlines()
    except OSError:
        return ""

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("export "):
            stripped = stripped[len("export "):].strip()
        if stripped.startswith(f"{name}="):
            value = stripped[len(name) + 1:].strip()

            # removes the quotes around the value
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                value = value[1:-1]
            return value.strip()
    return ""


# reads OLLAMA_CLOUD_MODELS from the environment, otherwise from .env
# ollama cloud bills every token (ollama.com/pricing has no free tier),
# so OLLAMA_CLOUD_MODELS=0 turns the cloud models off and leaves only
# the local ones, which cost nothing to run
def read_cloud_models_setting():
    value = (os.getenv("OLLAMA_CLOUD_MODELS") or read_saved_setting("OLLAMA_CLOUD_MODELS"))
    return value.strip().lower() not in ("0", "false", "no", "off")


OLLAMA_CLOUD_MODELS = read_cloud_models_setting()


# reads the key of ollama cloud, .env is read again so
# a key saved later counts at once
def read_cloud_key():
    return (os.getenv("OLLAMA_API_KEY") or "").strip() or read_saved_setting("OLLAMA_API_KEY")


# writes the setting in .env, replacing the old line when there is one
def save_setting(name, value):
    try:
        if ENV_FILE.exists():
            lines = ENV_FILE.read_text(encoding="utf-8").splitlines()
        else:
            lines = []
    except OSError:
        return False

    written = f'{name}="{value}"'
    replaced = False

    # replaces the line of the setting
    for position, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith(f"{name}=") or stripped.startswith(f"export {name}="):
            lines[position] = written
            replaced = True
            break

    if not replaced:
        lines.append(written)

    try:
        ENV_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    except OSError:
        return False
    return True


# stages of the pipeline, in the order they run
STAGES = (
    ("extract", "Extract relations from the PDFs in papers/"),
    ("merge", "Merge duplicate relations (same class, similar name)"),
    ("cluster", "Group relations by semantic similarity"),
    ("disambiguate", "Reduce semantic redundancy inside each cluster"),
    ("merge_global", "Enforce one relation per name across every class"),
    ("verify", "Differentiate ontological from syntactic relations and check consistency"),
    ("align", "Align the final relations to the top-level ontology in ontology/"),
)
STAGE_KEYS = tuple(key for key, label in STAGES)
STAGE_LABELS = dict(STAGES)

# stages that use a language model
LLM_STAGES = ("extract", "merge", "disambiguate", "merge_global", "verify", "align")

# how the relations are extracted
MODE_OLLAMA = "ollama"
MODE_REBEL = "rebel_ollama"
MODES = (MODE_OLLAMA, MODE_REBEL)

# how much text one extraction request reads
UNIT_PARAGRAPH = "paragraph"
UNIT_SENTENCE = "sentence"
UNITS = (UNIT_PARAGRAPH, UNIT_SENTENCE)


running_stage = None


# marks the stage that is running, None for anything unknown
def use_stage(key):
    global running_stage
    if key in STAGE_KEYS:
        running_stage = key
    else:
        running_stage = None
    return running_stage


# returns the stage that is running
def read_current_stage():
    return running_stage


# name of the variable with the model of a stage
def build_stage_variable(key):
    return f"OLLAMA_MODEL_{key.upper()}"


# reads the model of each stage from the environment
def read_stage_models_from_environment():
    found = {}
    for key in LLM_STAGES:
        name = (os.getenv(build_stage_variable(key)) or "").strip()
        if name:
            found[key] = name
    return found


# returns the value when it is allowed, otherwise the default
def choose_valid_value(value, allowed, default):
    cleaned = (value or "").strip().lower()
    if cleaned in allowed:
        return cleaned
    return default


# returns every stage, the default list of an options
def list_all_stages():
    return list(STAGE_KEYS)


# writes a flag as "1" or "0" for the environment
def flag_text(value):
    if value:
        return "1"
    return "0"


# writes a flag as "on" or "off" for the summary
def on_or_off(value):
    if value:
        return "on"
    return "off"


# options of a run
@dataclass
class Options:

    # options attributes
    model: str = OLLAMA_MODEL
    models: dict = field(default_factory=dict)
    mode: str = MODE_OLLAMA
    unit: str = UNIT_PARAGRAPH
    use_rag: bool = True
    use_classes: bool = True
    use_annotation: bool = True
    use_reading: bool = True
    restart: bool = False
    stages: list = field(default_factory=list_all_stages)

    # builds the options from the environment
    @classmethod
    def read_from_environment(cls):
        return cls(
            model=read_text_setting("OLLAMA_EXTRACTION_MODEL", OLLAMA_MODEL),
            models=read_stage_models_from_environment(),
            mode=choose_valid_value(os.getenv("EXTRACTION_MODE"), MODES, MODE_OLLAMA),
            unit=choose_valid_value(os.getenv("EXTRACTION_UNIT"), UNITS, UNIT_PARAGRAPH),
            use_rag=read_flag_setting("USE_RAG", True),
            use_classes=read_flag_setting("USE_ONTOLOGY_CLASSES", True),
            use_annotation=read_flag_setting("USE_LINGUISTIC_ANNOTATION", True),
            use_reading=read_flag_setting("USE_SNIPPET_ANALYSIS", True),
            restart=read_flag_setting("EXTRACTION_FRESH", False),
            stages=list(STAGE_KEYS),
        )

    # returns the model of the stage, otherwise the main model
    def choose_model_for(self, stage):
        return self.models.get(stage) or self.model

    # the stages whose model is different from the main one
    @property
    def stage_models(self):
        chosen = []
        for key in STAGE_KEYS:
            name = self.models.get(key)
            if name and name != self.model:
                chosen.append((key, name))
        return chosen

    # writes the options as environment variables
    def build_environment(self):
        chosen = dict(self.stage_models)
        environment = {}
        for key in LLM_STAGES:
            environment[build_stage_variable(key)] = chosen.get(key, "")

        environment["OLLAMA_EXTRACTION_MODEL"] = self.model
        environment["EXTRACTION_MODE"] = self.mode
        environment["EXTRACTION_UNIT"] = self.unit
        environment["USE_RAG"] = flag_text(self.use_rag)
        environment["USE_ONTOLOGY_CLASSES"] = flag_text(self.use_classes)
        environment["USE_LINGUISTIC_ANNOTATION"] = flag_text(self.use_annotation)
        environment["USE_SNIPPET_ANALYSIS"] = flag_text(self.use_reading)
        environment["EXTRACTION_FRESH"] = flag_text(self.restart)
        return environment

    # puts the options in the environment and makes them the current ones
    def apply(self):
        os.environ.update(self.build_environment())
        use_options(self)
        return self

    # returns the options as a dictionary
    def build_dict(self):
        return asdict(self)

    # checks if rebel proposes the triples
    @property
    def uses_rebel(self):
        return self.mode == MODE_REBEL

    # checks if each request reads one sentence
    @property
    def by_sentence(self):
        return self.unit == UNIT_SENTENCE

    # the word used for the unit in the messages
    @property
    def unit_word(self):
        if self.by_sentence:
            return "sentence"
        return "paragraph"

    # name of the extraction settings, used by the checkpoint and the folders
    def build_extraction_signature(self):
        name = self.choose_model_for("extract")
        if self.uses_rebel:
            name = f"{REBEL_MODEL.split('/')[-1]}+{name}"

        # marks of what was turned off
        marks = []
        if self.by_sentence:
            marks.append("sentences")
        if not self.use_rag:
            marks.append("norag")
        if not self.use_classes:
            marks.append("openclasses")
        if not self.use_annotation:
            marks.append("noannotation")
        if not self.use_reading:
            marks.append("noreading")

        if marks:
            return f"{name}[{'+'.join(marks)}]"
        return name

    # name of the whole run, with the models of the other stages
    def build_signature(self):
        signature = self.build_extraction_signature()

        rest = []
        for key, name in self.stage_models:
            if key != "extract":
                rest.append(f"{key}={name}")

        if not rest:
            return signature

        # joins the models inside the brackets
        marks = "+".join(rest)
        if signature.endswith("]"):
            return f"{signature[:-1]}+{marks}]"
        return f"{signature}[{marks}]"

    # describes the options as pairs for the summary
    def describe(self):
        lines = [("Model", self.model)]

        for key, name in self.stage_models:
            lines.append((f"Model for {key}", name))

        if self.uses_rebel:
            lines.append(("Backend", "Ollama + REBEL"))
        else:
            lines.append(("Backend", "Ollama only"))
        lines.append(("Extraction unit", "one request per " + self.unit_word))
        lines.append(("RAG context", on_or_off(self.use_rag)))
        lines.append(("Ontology classes", on_or_off(self.use_classes)))
        lines.append(("Linguistic annotation", on_or_off(self.use_annotation)))
        lines.append(("Snippet reading", on_or_off(self.use_reading)))
        if self.restart:
            lines.append(("Start from scratch", "yes"))
        else:
            lines.append(("Start from scratch", "no (resume checkpoint)"))
        if "align" in self.stages:
            lines.append(("Ontologies", f"all in {ONTOLOGY_DIR.name}/"))
        lines.append(("Stages", ", ".join(self.stages)))
        return lines


chosen_options = None


# returns the current options, read from the environment the first time
def read_current_options():
    global chosen_options
    if chosen_options is None:
        chosen_options = Options.read_from_environment()
    return chosen_options


# makes the options the current ones
def use_options(options):
    global chosen_options
    chosen_options = options
    return options


# builds the parser of the command line, with the defaults
# taken from the environment
def build_parser(description):
    parser = argparse.ArgumentParser(description=description)
    defaults = Options.read_from_environment()

    # models
    parser.add_argument(
        "--model", default=defaults.model,
        help=f"Ollama model used by every stage that has not been given one of "
             f"its own (default: {defaults.model}).",
    )
    for key in LLM_STAGES:
        parser.add_argument(
            f"--model-{key.replace('_', '-')}", dest=f"model_{key}",
            default=defaults.models.get(key),
            help=f"Ollama model for the '{key}' stage alone (default: whatever --model says).",
        )

    # unit
    parser.add_argument(
        "--unit", choices=list(UNITS), default=defaults.unit,
        help="How much text one extraction request is about (default: %(default)s).",
    )

    # rebel
    parser.add_argument(
        "--rebel", action="store_true", default=defaults.uses_rebel,
        help="Let REBEL propose the candidate triples and the model complete each one.",
    )
    parser.add_argument(
        "--no-rebel", dest="rebel", action="store_false",
        help="The model reads each snippet and writes the relations itself (the default).",
    )

    # rag
    parser.add_argument(
        "--no-rag", dest="use_rag", action="store_false", default=defaults.use_rag,
        help="Do not inject passages from the corpora in rag/ into the prompts.",
    )
    parser.add_argument(
        "--rag", dest="use_rag", action="store_true",
        help="Inject them (the default, unless USE_RAG says otherwise).",
    )

    # classes
    parser.add_argument(
        "--open-classes", dest="use_classes", action="store_false",
        default=defaults.use_classes,
        help="Extract in one open request per snippet, with the model naming the relation type, "
             "instead of one request per class of the catalogue.",
    )
    parser.add_argument(
        "--classes", dest="use_classes", action="store_true",
        help="One request per class of the catalogue (the default).",
    )

    # annotation
    parser.add_argument(
        "--no-annotation", dest="use_annotation", action="store_false",
        default=defaults.use_annotation,
        help="Do not append the subjects and verbs spaCy found to the snippet.",
    )
    parser.add_argument(
        "--annotation", dest="use_annotation", action="store_true",
        help="Append them (the default).",
    )

    # reading
    parser.add_argument(
        "--no-reading", dest="use_reading", action="store_false",
        default=defaults.use_reading,
        help="Skip the reading request that precedes the extraction of each snippet.",
    )
    parser.add_argument(
        "--reading", dest="use_reading", action="store_true",
        help="Read each snippet before extracting from it (the default).",
    )

    # checkpoint
    parser.add_argument(
        "--restart", action="store_true", default=defaults.restart,
        help="Discard the extraction checkpoint and extract every snippet again.",
    )
    parser.add_argument(
        "--no-restart", dest="restart", action="store_false",
        help="Resume from the checkpoint (the default).",
    )

    # messages
    parser.add_argument(
        "--verbose", action="store_true", default=VERBOSE,
        help="Print the diagnostic detail as well.",
    )
    return parser


# builds the options from the arguments and applies them
def build_options(arguments, stages=None):
    global VERBOSE

    if arguments.verbose:
        os.environ["VERBOSE"] = "1"
        VERBOSE = True

    # the model of each stage
    per_stage = {}
    for key in LLM_STAGES:
        chosen = (getattr(arguments, f"model_{key}", None) or "").strip()
        if chosen:
            per_stage[key] = chosen

    if stages:
        wanted_stages = list(stages)
    else:
        wanted_stages = list(STAGE_KEYS)

    if arguments.rebel:
        mode = MODE_REBEL
    else:
        mode = MODE_OLLAMA

    options = Options(
        model=arguments.model,
        models=per_stage,
        mode=mode,
        unit=arguments.unit,
        use_rag=arguments.use_rag,
        use_classes=arguments.use_classes,
        use_annotation=arguments.use_annotation,
        use_reading=arguments.use_reading,
        restart=arguments.restart,
        stages=wanted_stages,
    )
    return options.apply()


# runs one stage alone from the command line and returns the exit code
def run_single_stage(stage_function, name):
    import console
    import local_models

    parser = build_parser(f"Run the '{name}' stage on its own.")
    options = build_options(parser.parse_args(), stages=[name])
    use_stage(name)

    console.show_heading(f"Stage: {name}")
    console.show_summary(options.describe())

    # releases the models even when the stage fails
    try:
        try:
            succeeded = stage_function(options)
        finally:
            console.clear_status()
            local_models.release_everything()
    except KeyboardInterrupt:
        console.clear_status()
        console.show_warning("Interrupted. Run again to resume from the checkpoint.")
        return 130

    if succeeded:
        return 0
    return 1
