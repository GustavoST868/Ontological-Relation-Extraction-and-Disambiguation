# used libraries
import csv
import html
import io
import json
import time
import zipfile

import config
import prompts
import run_file
import store

# reportlab is only needed for the pdf, without it the csv still works
try:
    from reportlab import rl_config
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_JUSTIFY
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.graphics.charts.barcharts import VerticalBarChart
    from reportlab.graphics.shapes import Drawing, String
    from reportlab.platypus import (
        CondPageBreak, HRFlowable, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,
        Spacer, Table, TableStyle,
    )
    from reportlab.platypus.tableofcontents import TableOfContents
    rl_config.canvas_basefontname = "Times-Roman"
    AVAILABLE = True
except ImportError:
    AVAILABLE = False
    mm = 72 / 25.4

MISSING_REPORTLAB = ("reportlab is not installed. Run  pip install reportlab  "
                     "(or ./run.sh, which installs it) and try again.")

# the run in result/
CURRENT_RUN = "current"
CURRENT_LABEL = "Current run (result/)"

# columns of the csv
BASE_COLUMNS = (
    "model", "name", "relation_type",
    "subject", "predicate", "object",
    "description", "definition", "aristotelian_definition", "usage_example",
    "source_pdf", "source_page", "paragraph_index",
    "cluster_id", "level", "merge_layer", "rebel_triplet",
    "aligned_to", "alignment_match", "subject_class", "object_class",
)
TRIPLE_COLUMNS = ("subject", "predicate", "object")

# what the align stage chose, read from the alignment record of the relation
ALIGNMENT_COLUMNS = {"aligned_to": "property", "alignment_match": "match",
                     "subject_class": "subject_class", "object_class": "object_class"}

# columns added when the user asks for the details
DETAIL_COLUMNS = ("query_text", "snippet_reading", "rag_sources", "prompt", "model_output")

DELIMITERS = {"comma": ",", "semicolon": ";", "tab": "\t"}
DEFAULT_DELIMITER = "comma"

# size of the preview and of each cell
PREVIEW_ROWS = 8
PREVIEW_CELL_CHARS = 160
CELL_CHARS = 32000

# page and fonts of the pdf
PAGE_MARGIN = 18 * mm

BODY_FONT = "Times-Roman"
HEADING_FONT = "Times-Bold"
BODY_SIZE = 12
BODY_LEADING = 15.5

# fields of each relation in the pdf, with their label and style
FIELDS = (
    ("description", "Description", "body"),
    ("definition", "Definition", "body"),
    ("aristotelian_definition", "Aristotelian definition", "body"),
    ("usage_example", "Usage example", "example"),
    ("query_text", "Chunk", "quote"),
)

UNCLASSIFIED = "Unclassified"

# the verdict of verify that lets a relation into the pdf
ONTOLOGICAL = "ontological"


CONTENT_WIDTH = 174 * mm

# the bar charts are printed in black and greys, when the bars
# are stacked by model, each model takes the next shade
BAR_COLOR = "#262626"
GREY_SHADES = ("#262626", "#8c8c8c", "#cfcfcf", "#595959", "#b0b0b0", "#e8e8e8")
CHART_HEIGHT = 72 * mm
CHART_LABEL_SPACE = 40 * mm
CHART_LABEL_CHARS = 40
CHART_LABEL_ANGLE = 45
CHART_FONT_SIZE = 8.5

# the pdf layouts the dashboard offers: one section per model, each with
# its own charts, or one chart over every type and the relations by type
REPORT_TEMPLATES = ("model", "type")
DEFAULT_TEMPLATE = "model"

# which relations a pdf shows: the ones the align stage rewrote against
# the ontologies of ontology/, or the same relations before it
REPORT_PHASES = ("after_align", "before_align")
DEFAULT_PHASE = "after_align"
PHASE_TITLES = {"after_align": "after alignment with the ontologies",
                "before_align": "before alignment with the ontologies"}

# the table of types shows a column per model up to this many models
TYPE_TABLE_MODELS = 4


# returns the columns of the csv, with the details when asked
def choose_columns(detail=False):
    if detail:
        return list(BASE_COLUMNS) + list(DETAIL_COLUMNS)
    return list(BASE_COLUMNS)


# returns the delimiter by its name, comma when it is unknown
def choose_delimiter(name):
    return DELIMITERS.get((name or "").strip().lower(), DELIMITERS[DEFAULT_DELIMITER])


# returns the name of the run, or None when it could leave the folder
def clean_run_name(name):
    name = (name or "").strip()
    if not name or name in (".", "..") or "/" in name or "\\" in name:
        return None
    return name


# returns the folder of the run
def find_run_folder(name):
    if name == CURRENT_RUN:
        return config.RESULT_DIR
    return config.SNAPSHOTS_DIR / name


# returns the phase by its name, the default when it is unknown
def choose_phase(name):
    name = (name or "").strip().lower()
    if name in REPORT_PHASES:
        return name
    return DEFAULT_PHASE


# loads the file of a run of the pipeline, or None
def load_run_document(name):
    path = run_file.find(name)
    if not path:
        return path, None
    return path, run_file.load(path)


# checks if the align stage left its relations in this run
def run_was_aligned(name):
    name = clean_run_name(name)
    if name is None:
        return False
    if run_file.is_run_name(name):
        path, document = load_run_document(name)
        return bool(document) and run_file.has_layer(document, "align")
    folder = find_run_folder(name)
    return (folder / config.VERIFIED_FILE.name).is_file()


# returns the relations as they were before align rewrote them: the set
# the stage before it kept in a run file, or the copy align saved before
# writing over the final file in a result folder
def load_before_align(name):
    if run_file.is_run_name(name):
        path, document = load_run_document(name)
        if not document:
            return None
        return run_file.read_relations(document, "before_align"), "final", path

    folder = find_run_folder(name)
    verified_file = folder / config.VERIFIED_FILE.name
    verified = store.load_json(verified_file, [])
    if isinstance(verified, list) and verified:
        return verified, "final", verified_file
    return None


# loads the relations of a run and returns them with their kind and their file
def load_run(name, phase=DEFAULT_PHASE):
    name = clean_run_name(name)
    if name is None:
        return None

    # the relations before align, when asked
    if phase == "before_align" and run_was_aligned(name):
        loaded = load_before_align(name)
        if loaded is not None:
            return loaded

    # a run of the pipeline saved as a file
    if run_file.is_run_name(name):
        path, document = load_run_document(name)
        if not document:
            return None
        final = run_file.read_relations(document, "final")
        if final:
            return final, "final", path
        return run_file.read_relations(document, "raw"), "raw", path

    # a result folder, the final file or else the raw one
    folder = find_run_folder(name)
    if not folder.is_dir():
        return None

    final_file = folder / config.FINAL_FILE.name
    final = store.load_json(final_file, [])
    if isinstance(final, list) and final:
        return final, "final", final_file

    raw_file = folder / config.RAW_FILE.name
    return store.load_lines(raw_file), "raw", raw_file


# returns the options a run was made with: in its own file for a run
# of the pipeline, in run_meta.json beside the relations for an older folder
def read_run_meta(name, path):
    if run_file.is_run_name(name):
        document = run_file.load(path) or {}
        return {"options": document.get("options") or {}}
    return store.load_json(path.parent / "run_meta.json", {}) or {}


# describes a run for the list of the dashboard
def describe_run(name, relations, source, path):
    try:
        updated_at = path.stat().st_mtime
    except OSError:
        updated_at = 0

    meta = read_run_meta(name, path)

    # counts the classes and the pdfs
    types = set()
    pdfs = set()
    for relation in relations:
        if not isinstance(relation, dict):
            continue
        if relation.get("relation_type"):
            types.add(str(relation["relation_type"]))
        if relation.get("source_pdf"):
            pdfs.add(str(relation["source_pdf"]))

    if name == CURRENT_RUN:
        label = CURRENT_LABEL
    else:
        label = name

    return {
        "name": name,
        "label": label,
        "count": len(relations),
        "source": source,
        "classes": len(types),
        "pdfs": len(pdfs),
        "options": meta.get("options", {}),
        "updated_at": updated_at,
    }


# sort key of the runs by date
def updated_at_of(run):
    return run["updated_at"]


# lists the current run first and then the saved runs, the newest first
def list_available_runs():
    found = []

    current = load_run(CURRENT_RUN)
    if current and current[0]:
        found.append(describe_run(CURRENT_RUN, *current))

    # the runs of the pipeline
    snapshots = []
    for path in run_file.list_files():
        name = run_file.name_of(path)
        loaded = load_run(name)
        if loaded is not None and loaded[0]:
            snapshots.append(describe_run(name, *loaded))

    # the older folders
    if config.SNAPSHOTS_DIR.is_dir():
        for folder in config.SNAPSHOTS_DIR.iterdir():
            if not folder.is_dir():
                continue
            loaded = load_run(folder.name)
            if loaded is None or not loaded[0]:
                continue
            snapshots.append(describe_run(folder.name, *loaded))

    snapshots.sort(key=updated_at_of, reverse=True)
    return found + snapshots


# loads the asked runs and returns them with the names not found
def gather_runs(names):
    wanted = []
    missing = []

    for name in names or []:
        loaded = load_run(name)
        if loaded is None:
            missing.append(str(name))
        else:
            wanted.append((clean_run_name(name), loaded[0]))

    return wanted, missing


# returns the subject, predicate and object of the example
def split_usage_example(relation):
    written = str(relation.get("usage_example") or "")
    parts = []
    for part in written.split("|"):
        parts.append(part.strip())

    if len(parts) == 3:
        return tuple(parts)
    return ("", "", "")


# writes the passages as "corpus/file (score)"
def format_rag_sources(sources):
    if not isinstance(sources, list):
        return ""

    written = []
    for source in sources:
        if isinstance(source, dict):
            where = f"{source.get('corpus') or ''}/{source.get('file') or ''}"
            score = source.get("score")
            if score is not None:
                written.append(f"{where} ({score})")
            else:
                written.append(where)
        else:
            written.append(str(source))

    return "; ".join(written)


# cuts the text so it fits in one cell of a spreadsheet
def fit_in_cell(text):
    if len(text) <= CELL_CHARS:
        return text
    return text[:CELL_CHARS] + f"… [cut, {len(text)} characters in all]"


# returns the value of one column of the relation
def read_cell_value(relation, column, run_name):
    if column == "model":
        return run_name
    if column in TRIPLE_COLUMNS:
        return split_usage_example(relation)[TRIPLE_COLUMNS.index(column)]
    if column == "rag_sources":
        return fit_in_cell(format_rag_sources(relation.get("rag_sources")))

    # the alignment columns come from the record of align
    if column in ALIGNMENT_COLUMNS:
        value = (relation.get("alignment") or {}).get(ALIGNMENT_COLUMNS[column])
        if isinstance(value, dict):
            return value.get("label") or ""
        return str(value or "")

    value = relation.get(column)
    if value is None:
        return ""
    if isinstance(value, (list, dict)):
        return fit_in_cell(json.dumps(value, ensure_ascii=False))
    return fit_in_cell(str(value))


# returns the row of the relation
def build_row(relation, run_name, columns):
    row = []
    for column in columns:
        if isinstance(relation, dict):
            row.append(read_cell_value(relation, column, run_name))
        else:
            row.append("")
    return row


# returns the rows of every run, up to the limit when there is one
def build_rows(runs, columns, limit=None):
    rows = []
    for name, relations in runs:
        for relation in relations:
            rows.append(build_row(relation, name, columns))
            if limit is not None and len(rows) >= limit:
                return rows
    return rows


# returns the first rows with the long cells cut
def build_preview(runs, columns):
    rows = build_rows(runs, columns, limit=PREVIEW_ROWS)

    shortened = []
    for row in rows:
        cells = []
        for cell in row:
            if len(cell) <= PREVIEW_CELL_CHARS:
                cells.append(cell)
            else:
                cells.append(cell[:PREVIEW_CELL_CHARS] + "…")
        shortened.append(cells)
    return shortened


# builds the csv, with the mark that makes excel read it as utf-8
def build_csv(runs, columns, delimiter=","):
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, delimiter=delimiter, quoting=csv.QUOTE_MINIMAL)
    writer.writerow(columns)
    writer.writerows(build_rows(runs, columns))
    return buffer.getvalue().encode("utf-8-sig")


# turns the name of the run into a valid file name
def clean_file_name(run_name):
    kept = ""
    for character in (run_name or "run"):
        if character.isalnum() or character in "-_.+":
            kept += character
        else:
            kept += "_"
    return kept.strip("_") or "run"


# date and time used in the file names
def build_stamp():
    return time.strftime("%Y%m%d-%H%M")


# builds a zip with one csv per run
def build_csv_archive(runs, columns, delimiter=","):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name, relations in runs:
            archive.writestr(f"relations-{clean_file_name(name)}.csv",
                             build_csv([(name, relations)], columns, delimiter))
    return buffer.getvalue()


# label of the file: the run, or all-models for several runs
def choose_export_label(runs):
    if len(runs) == 1:
        return clean_file_name(runs[0][0])
    return "all-models"


# returns the content, the name and the type of the download
def build_export(runs, columns, delimiter=",", separate=False):
    if separate:
        return (build_csv_archive(runs, columns, delimiter),
                f"relations-{build_stamp()}.zip", "application/zip")

    label = choose_export_label(runs)
    return (build_csv(runs, columns, delimiter),
            f"relations-{label}-{build_stamp()}.csv", "text/csv; charset=utf-8")


# saves the csv files in result/exports and returns their paths
def save_export(runs, columns, delimiter=",", separate=False):
    config.EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
    written = []

    if separate:
        # one file per run
        for name, relations in runs:
            path = store.find_free_path(
                config.EXPORTS_DIR, f"relations-{clean_file_name(name)}-{build_stamp()}", ".csv")
            path.write_bytes(build_csv([(name, relations)], columns, delimiter))
            written.append(path)
    else:
        # one file with every run
        label = choose_export_label(runs)
        path = store.find_free_path(
            config.EXPORTS_DIR, f"relations-{label}-{build_stamp()}", ".csv")
        path.write_bytes(build_csv(runs, columns, delimiter))
        written.append(path)

    paths = []
    for path in written:
        paths.append(str(path.relative_to(config.BASE_DIR)))
    return paths


# escapes the text for the paragraphs of reportlab
def escape_html(value):
    if value is None:
        return ""
    return html.escape(str(value).strip()).replace("\n", "<br/>")


# returns the names of the classes in the order of the catalogue
def read_class_order():
    try:
        names = []
        for name, definition, example, narrative in prompts.read_categories():
            names.append(name)
        return names
    except (OSError, ValueError):
        return []


# groups the relations by class, in the order of the catalogue, then
# the classes outside it and at the end the unclassified ones
def group_by_class(relations):
    grouped = {}
    for relation in relations:
        if not isinstance(relation, dict):
            continue
        name = (relation.get("relation_type") or "").strip() or UNCLASSIFIED
        grouped.setdefault(name, []).append(relation)

    canonical = read_class_order()

    # the classes of the catalogue
    known = []
    for name in canonical:
        if name in grouped:
            known.append(name)

    # the classes outside the catalogue
    unknown = []
    for name in grouped:
        if name not in canonical and name != UNCLASSIFIED:
            unknown.append(name)
    unknown.sort()

    if UNCLASSIFIED in grouped:
        trailing = [UNCLASSIFIED]
    else:
        trailing = []

    ordered = []
    for name in known + unknown + trailing:
        ordered.append((name, grouped[name]))
    return ordered


# returns the signature of the last line of the extraction checkpoint
def read_checkpoint_signature():
    try:
        lines = config.EXTRACT_PROGRESS_FILE.read_text(encoding="utf-8").splitlines()
    except OSError:
        return ""

    for line in reversed(lines):
        line = line.strip()
        if not line:
            continue
        try:
            return str(json.loads(line).get("signature") or "")
        except ValueError:
            continue
    return ""


# checks if the stage left its file in the folder
def stage_left_something_behind(key, folder):
    if key == "extract":
        return store.count_lines(folder / config.RAW_FILE.name) > 0
    if key == "merge":
        return (folder / config.MERGED_FILE.name).is_file()
    if key == "cluster":
        clusters = folder / "clusters"
        if not clusters.is_dir():
            return False
        return any(clusters.glob("cluster_*.json"))
    if key == "disambiguate":
        return (folder / config.DEDUPLICATED_FILE.name).is_file()
    if key == "merge_global":
        return ((folder / config.GLOBAL_MERGED_FILE.name).is_file()
                or (folder / config.FINAL_FILE.name).is_file())
    if key == "verify":
        return (folder / config.REJECTED_FILE.name).is_file()
    if key == "align":
        return (folder / config.ALIGNED_OWL_FILE.name).is_file()
    return False


# returns which stages ran, from the options or else from the files left
def read_stages_of(folder, meta):
    written = str((meta.get("options") or {}).get("Stages") or "").strip()
    if written:
        ran = set()
        for part in written.split(","):
            if part.strip():
                ran.add(part.strip())

        stages = []
        for key, label in config.STAGES:
            stages.append((key, label, key in ran))
        return stages, ""

    stages = []
    for key, label in config.STAGES:
        stages.append((key, label, stage_left_something_behind(key, folder)))
    return stages, "inferred from the files"


# returns the model of the run and a note about where it came from
def read_model_of(name, meta):
    written = (meta.get("options") or {}).get("Model")
    if written:
        return str(written), ""

    if name == CURRENT_RUN:
        signature = read_checkpoint_signature()
        if signature:
            return signature, "from the extraction checkpoint"
        return config.read_current_options().model, "configured now, not recorded"

    return name, ""


# returns the verdict of verify, in lower case
def read_verdict(relation):
    verification = relation.get("verification")
    if not isinstance(verification, dict):
        return ""
    return str(verification.get("verdict") or "").strip().lower()


# keeps only the relations verify judged ontological, the syntactic
# ones and the ones never judged stay out of the pdf
def keep_ontological(relations):
    kept = []
    for relation in relations:
        if isinstance(relation, dict) and read_verdict(relation) == ONTOLOGICAL:
            kept.append(relation)
    return kept


# checks if some relation was judged by verify
def has_judged_relation(relations):
    for relation in relations:
        if isinstance(relation, dict) and read_verdict(relation):
            return True
    return False


# describes the section of one run in the report
def describe_section(name, ontological_only=False, phase=None):
    loaded = load_run(name, phase or DEFAULT_PHASE)
    if loaded is None:
        return None

    # a run without align has no aligned relations
    relations, source, path = loaded
    aligned = run_was_aligned(name)
    if phase == "after_align" and not aligned:
        relations = []
    everything = len(relations)
    judged = has_judged_relation(relations)
    if ontological_only:
        relations = keep_ontological(relations)

    folder = path.parent
    meta = read_run_meta(name, path)
    model, model_note = read_model_of(name, meta)
    stages, stages_note = read_stages_of(folder, meta)
    groups = group_by_class(relations)

    # relations that kept their chunk
    with_chunk = 0
    for relation in relations:
        if isinstance(relation, dict) and relation.get("query_text"):
            with_chunk += 1

    if name == CURRENT_RUN:
        label = CURRENT_LABEL
    else:
        label = name

    return {
        "run": name,
        "label": label,
        "model": model,
        "model_note": model_note,
        "stages": stages,
        "stages_note": stages_note,
        "options": meta.get("options", {}),
        "source": source,
        "count": len(relations),
        "everything": everything,
        "judged": judged,
        "ontological_only": ontological_only,
        "phase": phase,
        "aligned": aligned,
        "classes": count_by_class(groups),
        "with_chunk": with_chunk,
        "relations": relations,
        "groups": groups,
    }


# describes the sections without their relations, for the page
def build_outline(names):
    sections = []
    missing = []

    for name in names or []:
        described = describe_section(name)
        if described is None:
            missing.append(str(name))
            continue

        outline = {}
        for key, value in described.items():
            if key not in ("relations", "groups"):
                outline[key] = value
        sections.append(outline)

    return sections, missing


# builds a text style of the pdf
def build_text_style(name, font=BODY_FONT, size=BODY_SIZE, leading=BODY_LEADING,
                     space_before=0, space_after=0, justified=False, left_indent=0,
                     keep_with_next=0):
    if justified:
        alignment = TA_JUSTIFY
    else:
        alignment = 0

    return ParagraphStyle(
        name,
        fontName=font,
        fontSize=size,
        leading=leading,
        textColor=colors.black,
        spaceBefore=space_before,
        spaceAfter=space_after,
        alignment=alignment,
        leftIndent=left_indent,
        keepWithNext=keep_with_next,
    )


# builds every style of the pdf
def build_styles():
    return {
        "model": build_text_style("Model", font=HEADING_FONT, space_after=2),
        "note": build_text_style("Note", space_after=10),
        "section": build_text_style("Section", font=HEADING_FONT, space_before=10,
                                    space_after=5),
        "class": build_text_style("Class", font=HEADING_FONT, space_before=12, space_after=7,
                                  keep_with_next=1),
        "relation": build_text_style("Relation", font=HEADING_FONT, space_after=2),
        "label": build_text_style("Label", space_before=4, space_after=1),
        "body": build_text_style("Body", justified=True),
        "example": build_text_style("Example"),
        "quote": build_text_style("Quote", justified=True, left_indent=9),
        "type_definition": build_text_style("TypeDefinition", font="Times-Italic", size=11,
                                            leading=14, justified=True, space_after=8),
        "model_heading": build_text_style("ModelHeading", font="Times-Italic", size=11,
                                          space_before=6, space_after=4, keep_with_next=1),
        "empty": build_text_style("Empty", space_after=10),
        "cell": build_text_style("Cell"),
        "legend": build_text_style("Legend", size=9.5, leading=12),
        "legend_number": ParagraphStyle("LegendNumber", fontName=BODY_FONT, fontSize=9.5,
                                        leading=12, alignment=2),
    }


# builds the paragraphs of one relation, its name and each field
def build_relation_flowables(relation, styles):
    name = relation.get("name") or "unnamed"
    parts = [Paragraph(escape_html(name), styles["relation"])]

    for key, label, style in FIELDS:
        value = relation.get(key)
        parts.append(Paragraph(label.upper(), styles["label"]))
        if value and key == "query_text":
            parts.append(Paragraph(build_chunk_markup(value, relation.get("evidence")),
                                   styles[style]))
        elif value:
            parts.append(Paragraph(escape_html(value), styles[style]))
        else:
            parts.append(Paragraph("—", styles["empty"]))

    parts.append(Spacer(1, 4.5 * mm))
    return parts


# returns the chunk with the part the model quoted as the evidence in
# bold, as the dashboard shows it, the quote was copied from the chunk
def build_chunk_markup(chunk, evidence):
    chunk = str(chunk or "").strip()
    evidence = str(evidence or "").strip()
    if evidence:
        start = chunk.find(evidence)
    else:
        start = -1
    if start < 0:
        return escape_html(chunk)

    end = start + len(evidence)
    pieces = [html.escape(chunk[:start]), f"<b>{html.escape(evidence)}</b>",
              html.escape(chunk[end:])]
    return "".join(pieces).replace("\n", "<br/>")


# line under the name of the model with what the section has
def build_facts_line(section):
    parts = []
    if section["label"] != section["model"]:
        parts.append(section["label"])
    if section["model_note"]:
        parts.append(section["model_note"])
    if section["source"] == "raw":
        parts.append("raw — stopped before the end")

    if section.get("ontological_only"):
        parts.append(f"{section['count']} ontological relations "
                     f"(of {section['everything']} extracted)")
    else:
        parts.append(f"{section['count']} relations")
    parts.append(f"{len(section['classes'])} classes")
    return " · ".join(parts)


# explains why a section has no relation
def describe_empty(section):
    if section.get("phase") == "after_align" and not section.get("aligned"):
        return "The align stage did not run on this run, so it has no aligned relations."
    if section.get("ontological_only") and not section.get("judged"):
        return ("No relation of this run was judged ontological or syntactic: the verify "
                "stage did not run on it.")
    if section.get("ontological_only"):
        return "No relation of this run was judged ontological."
    return "No relation was recorded for this run."


# returns each class with its number of relations
def count_by_class(groups):
    counted = []
    for class_name, group in groups:
        counted.append((class_name, len(group)))
    return counted


# cuts the label of a bar
def shorten_chart_label(text):
    text = str(text)
    if len(text) > CHART_LABEL_CHARS:
        return text[:CHART_LABEL_CHARS - 1] + "…"
    return text


# returns the grey of the model
def pick_model_color(position):
    return colors.HexColor(GREY_SHADES[position % len(GREY_SHADES)])


# builds vertical bars, one per name, with the names slanted under the
# axis, series has one list of counts per model, stacked when there is
# more than one, the total is written above each bar, zero included
def build_vertical_chart(names, series):
    # the total of each bar
    totals = []
    for position in range(len(names)):
        total = 0
        for layer in series:
            total += layer[position]
        totals.append(total)

    drawing = Drawing(CONTENT_WIDTH, CHART_LABEL_SPACE + CHART_HEIGHT + 6 * mm)

    # the chart and its axis of names
    labels = []
    for name in names:
        labels.append(shorten_chart_label(name))

    chart = VerticalBarChart()
    chart.x = 12 * mm
    chart.y = CHART_LABEL_SPACE
    chart.width = CONTENT_WIDTH - chart.x - 2 * mm
    chart.height = CHART_HEIGHT
    chart.data = series
    if len(series) > 1:
        chart.categoryAxis.style = "stacked"
    chart.categoryAxis.categoryNames = labels
    chart.categoryAxis.labels.angle = CHART_LABEL_ANGLE
    chart.categoryAxis.labels.boxAnchor = "ne"
    chart.categoryAxis.labels.dx = 2
    chart.categoryAxis.labels.dy = -3
    chart.categoryAxis.labels.fontName = BODY_FONT
    chart.categoryAxis.labels.fontSize = CHART_FONT_SIZE
    chart.categoryAxis.strokeColor = colors.black

    # the axis of values
    if totals:
        top = max(totals)
    else:
        top = 0
    chart.valueAxis.valueMin = 0
    chart.valueAxis.valueMax = top * 1.12 + 1
    chart.valueAxis.valueStep = max(1, round(top / 6))
    chart.valueAxis.labels.fontName = BODY_FONT
    chart.valueAxis.labels.fontSize = CHART_FONT_SIZE
    chart.valueAxis.strokeColor = colors.black
    chart.valueAxis.gridStrokeColor = colors.HexColor("#e6e6e6")
    chart.valueAxis.visibleGrid = True

    # the colors of the bars
    for position in range(len(series)):
        if len(series) > 1:
            chart.bars[position].fillColor = pick_model_color(position)
            chart.bars[position].strokeColor = colors.black
            chart.bars[position].strokeWidth = 0.4
        else:
            chart.bars[position].fillColor = colors.HexColor(BAR_COLOR)
            chart.bars[position].strokeColor = None
    chart.barWidth = 6
    chart.groupSpacing = 4
    drawing.add(chart)

    # the totals above the bars
    step = chart.width / max(len(names), 1)
    scale = chart.height / chart.valueAxis.valueMax
    for position, total in enumerate(totals):
        drawing.add(String(chart.x + (position + 0.5) * step, chart.y + total * scale + 2,
                           str(total), fontName=BODY_FONT, fontSize=CHART_FONT_SIZE,
                           textAnchor="middle"))

    return drawing


# builds the chart of relations per type of one section
def build_chart_flowables(section, styles, bookmarks):
    classes = count_by_class(section["groups"])
    if not classes:
        return []

    names = []
    counts = []
    for name, count in classes:
        names.append(name)
        counts.append(count)

    return [KeepTogether([
        bookmarks.mark(Paragraph("RELATIONS PER TYPE", styles["section"]), 1,
                       "Relations per type"),
        build_vertical_chart(names, [counts]),
    ])]


# builds the section of one model: its title, its chart and its relations by class
def build_model_flowables(section, styles, bookmarks):
    story = [
        bookmarks.mark(Paragraph(escape_html(section["model"]), styles["model"]), 0,
                       section["model"]),
        Paragraph(escape_html(build_facts_line(section)), styles["note"]),
        HRFlowable(width="100%", color=colors.HexColor("#cfcfcf"), spaceAfter=6),
    ]

    if not section["count"]:
        story.append(Spacer(1, 4 * mm))
        story.append(Paragraph(escape_html(describe_empty(section)), styles["empty"]))
        return story

    story.extend(build_chart_flowables(section, styles, bookmarks))
    story.append(PageBreak())

    # the relations, the name and the first field always on the same page
    for class_name, group in section["groups"]:
        story.append(bookmarks.mark(Paragraph(escape_html(class_name), styles["class"]), 1,
                                    class_name))
        for relation in group:
            parts = build_relation_flowables(relation, styles)
            story.append(KeepTogether(parts[:3]))
            story.extend(parts[3:])

    return story


# writes the page number at the bottom right
def draw_page_number(canvas, document):
    canvas.saveState()
    canvas.setFont(BODY_FONT, BODY_SIZE)
    canvas.setFillColor(colors.black)
    canvas.drawRightString(A4[0] - PAGE_MARGIN, PAGE_MARGIN * 0.55,
                           str(canvas.getPageNumber()))
    canvas.restoreState()


# returns the layout by its name, the default when it is unknown
def choose_template(name):
    name = (name or "").strip().lower()
    if name in REPORT_TEMPLATES:
        return name
    return DEFAULT_TEMPLATE


# returns the definition of each class of the catalogue
def read_class_definitions():
    try:
        definitions = {}
        for name, definition, example, narrative in prompts.read_categories():
            definitions[name] = definition
        return definitions
    except (OSError, ValueError):
        return {}


# returns the class of the relation as the catalogue names it
def read_type_of(relation):
    written = str(relation.get("relation_type") or "").strip()
    if not written:
        return UNCLASSIFIED
    return prompts.find_category_name(written) or written


# groups the relations of every section by type: every type of the
# catalogue, even the ones no model found, then the other types a model
# wrote, then the unclassified, each with the relations of each section
# kept apart, as [(type, [(section, [relations])])]
def group_by_type(sections):
    found = {}
    for position, section in enumerate(sections):
        for relation in section["relations"]:
            if not isinstance(relation, dict):
                continue
            per_section = found.setdefault(read_type_of(relation), {})
            per_section.setdefault(position, []).append(relation)

    # the order of the types
    canonical = read_class_order()
    unknown = []
    for name in found:
        if name not in canonical and name != UNCLASSIFIED:
            unknown.append(name)
    unknown.sort()
    names = canonical + unknown
    if UNCLASSIFIED in found:
        names.append(UNCLASSIFIED)

    grouped = []
    for name in names:
        per_section = found.get(name, {})
        parts = []
        for position in range(len(sections)):
            parts.append((sections[position], per_section.get(position, [])))
        grouped.append((name, parts))
    return grouped


# builds the chart of every type, one layer per section
def build_type_chart(grouped, sections):
    names = []
    for name, parts in grouped:
        names.append(name)

    series = []
    for position in range(len(sections)):
        counts = []
        for name, parts in grouped:
            counts.append(len(parts[position][1]))
        series.append(counts)

    return build_vertical_chart(names, series)


# builds the legend with the grey of each model
def build_model_legend(sections, styles):
    rows = []
    swatches = []
    for position, section in enumerate(sections):
        swatches.append(("BACKGROUND", (0, position), (0, position), pick_model_color(position)))
        rows.append([
            "",
            Paragraph(escape_html(section["model"]), styles["legend"]),
            Paragraph(escape_html(build_facts_line(section)), styles["legend"]),
        ])

    table = Table(rows, colWidths=[4 * mm, 70 * mm, 100 * mm], hAlign="LEFT")
    table.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
        ("LEFTPADDING", (1, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 0),
        ("LINEBELOW", (1, 0), (-1, -2), 0.25, colors.HexColor("#e6e6e6")),
    ] + swatches + [("LINEBELOW", (0, 0), (0, -2), 1.5, colors.white)]))
    return table


# counts the relations of one type in every section
def count_type_relations(parts):
    count = 0
    for section, relations in parts:
        count += len(relations)
    return count


# builds the table with the count of each type, per model when they
# are few enough to fit, then the total and its share of the report
def build_type_table(grouped, sections, styles):
    per_model = 1 < len(sections) <= TYPE_TABLE_MODELS

    # every relation of the report, 1 to avoid a division by zero
    total = 0
    for name, parts in grouped:
        total += count_type_relations(parts)
    total = total or 1

    # the header
    header = [Paragraph("<b>Type</b>", styles["legend"])]
    if per_model:
        for section in sections:
            header.append(Paragraph(f"<b>{escape_html(section['model'])}</b>",
                                    styles["legend_number"]))
    header += [Paragraph("<b>Total</b>", styles["legend_number"]),
               Paragraph("<b>%</b>", styles["legend_number"])]

    # one row per type
    rows = [header]
    for name, parts in grouped:
        count = count_type_relations(parts)
        row = [Paragraph(escape_html(name), styles["legend"])]
        if per_model:
            for section, relations in parts:
                row.append(Paragraph(str(len(relations)), styles["legend_number"]))
        row += [Paragraph(str(count), styles["legend_number"]),
                Paragraph(f"{100 * count / total:.1f}%", styles["legend_number"])]
        rows.append(row)

    # the width of the columns
    numbers = 2
    if per_model:
        numbers += len(sections)
    number_width = min(22 * mm, (CONTENT_WIDTH - 70 * mm) / numbers)
    widths = [CONTENT_WIDTH - number_width * numbers] + [number_width] * numbers

    table = Table(rows, colWidths=widths, hAlign="LEFT", repeatRows=1)
    table.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "BOTTOM"),
        ("TOPPADDING", (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.HexColor("#9a9a9a")),
        ("LINEBELOW", (0, 1), (-1, -2), 0.25, colors.HexColor("#e6e6e6")),
    ]))
    return table


# builds the part of one type: its title, its definition and its relations
def build_type_flowables(name, parts, definitions, styles, bookmarks):
    count = count_type_relations(parts)
    story = [
        CondPageBreak(45 * mm),
        bookmarks.mark(Paragraph(escape_html(name), styles["class"]), 0, name),
    ]
    if definitions.get(name):
        story.append(Paragraph(escape_html(definitions[name]), styles["type_definition"]))

    if not count:
        story.append(Paragraph("No relation of this type was extracted.", styles["empty"]))
        story.append(HRFlowable(width="100%", color=colors.HexColor("#cfcfcf"), spaceAfter=4))
        return story

    # with several models each one gets a heading above its first relation
    several = len(parts) > 1
    for section, relations in parts:
        if not relations:
            continue
        heading = []
        if several:
            heading = [Paragraph(escape_html(section["model"]), styles["model_heading"])]
        for relation in relations:
            flowables = build_relation_flowables(relation, styles)
            story.append(KeepTogether(heading + flowables[:3]))
            story.extend(flowables[3:])
            heading = []

    story.append(HRFlowable(width="100%", color=colors.HexColor("#cfcfcf"), spaceAfter=4))
    return story


# builds the report by type: the chart, the legend, the table and the types
def build_type_story(sections, styles, bookmarks):
    grouped = group_by_type(sections)
    definitions = read_class_definitions()

    # the types with at least one relation
    found = 0
    for name, parts in grouped:
        if count_type_relations(parts):
            found += 1

    story = [bookmarks.mark(Paragraph(
        f"RELATIONS PER TYPE ({found} of {len(grouped)} types found)", styles["section"]),
        0, "Relations per type")]
    story.append(build_type_chart(grouped, sections))
    if len(sections) > 1:
        story.append(Spacer(1, 2 * mm))
        story.append(build_model_legend(sections, styles))
    story.append(Spacer(1, 4 * mm))
    story.append(KeepTogether([build_type_table(grouped, sections, styles)]))
    story.append(PageBreak())

    for name, parts in grouped:
        story.extend(build_type_flowables(name, parts, definitions, styles, bookmarks))
    return story


# class that gives the anchors the contents link to, each marked heading
# has its anchor in its own first line, so a link lands on the heading
# itself, at the zoom the reader already has, and not on the top of the page
class Bookmarks:

    # constructor
    def __init__(self):
        self.count = 0

    # returns the paragraph with its anchor and its contents entry
    def mark(self, paragraph, level, text):
        self.count += 1
        key = f"section-{self.count}"
        marked = Paragraph(f'<a name="{key}"/>{paragraph.text}', paragraph.style)
        marked.contents_entry = (level, str(text), key)
        return marked


if AVAILABLE:
    # document whose marked headings become contents entries,
    # pdf anchors and entries of the outline of the viewer
    class ReportDocument(SimpleDocTemplate):

        # method that registers the heading after it is placed on a page
        def afterFlowable(self, flowable):
            entry = getattr(flowable, "contents_entry", None)
            if entry is None:
                return
            level, text, key = entry
            self.canv.addOutlineEntry(text, key, level=level, closed=False)
            self.notify("TOCEntry", (level, escape_html(text), self.page, key))


# builds the table of contents
def build_contents(styles):
    contents = TableOfContents(dotsMinLevel=0)
    contents.levelStyles = [
        ParagraphStyle("Contents0", fontName=BODY_FONT, fontSize=BODY_SIZE - 0.5,
                       leading=BODY_LEADING - 1.5, leftIndent=0, firstLineIndent=0),
        ParagraphStyle("Contents1", fontName=BODY_FONT, fontSize=BODY_SIZE - 1,
                       leading=BODY_LEADING - 1.5, leftIndent=8 * mm, firstLineIndent=0),
    ]
    return [Paragraph("CONTENTS", styles["section"]), contents, PageBreak()]


# builds the pdf of the runs and returns its bytes
def build_report(names, template=DEFAULT_TEMPLATE, phase=DEFAULT_PHASE):
    if not AVAILABLE:
        raise RuntimeError(MISSING_REPORTLAB)

    # the sections, only with the ontological relations
    template = choose_template(template)
    phase = choose_phase(phase)
    sections = []
    for name in names:
        described = describe_section(name, ontological_only=True, phase=phase)
        if described is not None:
            sections.append(described)

    if not sections:
        raise ValueError("There is no run to report on.")

    # the title
    if template == "type":
        title = "Extracted relations by type"
    else:
        title = "Extracted relations report"
    title = f"{title}, {PHASE_TITLES[phase]}"

    styles = build_styles()
    buffer = io.BytesIO()
    document = ReportDocument(
        buffer, pagesize=A4,
        leftMargin=PAGE_MARGIN, rightMargin=PAGE_MARGIN,
        topMargin=PAGE_MARGIN, bottomMargin=PAGE_MARGIN,
        title=title, author="extract_relations",
    )

    story = build_contents(styles)

    # the body by type or by model
    bookmarks = Bookmarks()
    if template == "type":
        story.extend(build_type_story(sections, styles, bookmarks))
    else:
        for position, section in enumerate(sections):
            if position:
                story.append(PageBreak())
            story.extend(build_model_flowables(section, styles, bookmarks))

    # multiBuild runs twice so the contents get their page numbers
    document.multiBuild(story, onFirstPage=draw_page_number, onLaterPages=draw_page_number)
    return buffer.getvalue()


# name of the pdf, with the runs, the layout and the phase
def build_report_file_name(names, template=DEFAULT_TEMPLATE, phase=DEFAULT_PHASE):
    if len(names) == 1:
        label = clean_file_name(names[0])
    else:
        label = "all-models"
    if choose_template(template) == "type":
        label += "-by-type"
    label += "-" + choose_phase(phase).replace("_", "-")
    return f"report-{label}-{build_stamp()}.pdf"


# saves the pdf in result/reports and returns its path
def save_report(names, template=DEFAULT_TEMPLATE, phase=DEFAULT_PHASE):
    body = build_report(names, template, phase)
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    name = build_report_file_name(names, template, phase)
    path = store.find_free_path(config.REPORTS_DIR, name[:-len(".pdf")], ".pdf")
    path.write_bytes(body)
    return str(path.relative_to(config.BASE_DIR))
