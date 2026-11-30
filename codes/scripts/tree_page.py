# used libraries
import html
import re
import time

import config
import tree


# the same fields, labels and markup as the tree tab and its
# download html, so the page a run leaves reads exactly like
# the one the dashboard saves for a single relation
FIELDS = (
    ("name", "Name"),
    ("description", "Description"),
    ("definition", "Definition"),
    ("aristotelian_definition", "Aristotelian definition"),
    ("relation_type", "Class"),
    ("usage_example", "Example of use"),
    ("query_text", "Chunk"),
)
MERGE_STAGES = ("merge", "disambiguate", "merge_global")

# rules of the dashboard stylesheet copied to the page
STYLE_WANTED = re.compile(r"\.tree-|\.triple|\.tag\b|\.why|^:root")
STYLE_UNWANTED = re.compile(r"body\[|#|\.tree-(top|help|layout|list|pick|stage|zoom)")

# style of the page itself
PAGE_STYLE = """
*{box-sizing:border-box}
html,body{margin:0;background:var(--bg-sunk);color:var(--text);font-family:var(--sans);font-size:14px;line-height:1.45}
.page-head{position:sticky;top:0;left:0;z-index:2;display:flex;flex-wrap:wrap;gap:6px 14px;align-items:center;padding:12px 20px;background:var(--bg-soft);border-bottom:1px solid var(--border)}
.page-head h1{margin:0;font-size:18px;font-weight:600}
.page-head .meta{flex:1;font-size:12.5px;color:var(--text-faint)}
.page-head button,.page-head input{padding:5px 10px;border:1px solid var(--border);border-radius:var(--radius-sm);background:var(--bg-soft);font:inherit;font-size:12.5px;color:var(--text)}
.page-head button{cursor:pointer}
.page-head button:hover{background:var(--bg-sunk)}
.page-head input[type=search]{flex:0 1 260px;min-width:140px}
.page-head label{display:inline-flex;gap:5px;align-items:center;font-size:12.5px;color:var(--text-muted)}
.sets{display:flex;flex-wrap:wrap;gap:6px 18px;padding:8px 20px;font-size:12.5px;color:var(--text-muted);background:var(--bg-soft);border-bottom:1px solid var(--border-soft);font-variant-numeric:tabular-nums}
.sets b{color:var(--text);font-weight:600}
.tree-legend{background:var(--bg-soft)}
.relation{margin:14px 20px;background:var(--bg-soft);border:1px solid var(--border-soft);border-radius:var(--radius-md)}
.relation>h2{display:flex;flex-wrap:wrap;gap:4px 10px;align-items:baseline;margin:0;padding:10px 14px;border-bottom:1px solid var(--border-soft);font-size:14px;font-weight:600}
.relation>h2 .count{font-size:12px;font-weight:400;color:var(--text-faint)}
.relation>h2 .verdict{font-size:12px;font-weight:400;color:var(--text-muted)}
.relation>h2 .verdict.rejected{color:var(--bad)}
.relation .tree-forest{margin:0;width:auto;padding:14px 16px;overflow-x:auto}
.relation.hidden,body.no-rejected .relation.rejected{display:none}
.empty{margin:28px 20px;color:var(--text-faint)}
@media (max-width:760px){.relation{margin:10px 8px}.page-head,.sets{padding-left:12px;padding-right:12px}}
@media print{.page-head button,.page-head input,.page-head label{display:none}.page-head{position:static}}
"""

# script that runs inside the saved page, which has nothing else
PAGE_SCRIPT = """
(function(){
  document.addEventListener("click", function(event){
    var why = event.target.closest("[data-why]");
    if(why){
      why.closest(".tree-field").classList.toggle("why-open");
      return;
    }
    var all = event.target.closest("[data-all]");
    if(all){
      var action = all.dataset.all;
      document.querySelectorAll(".relation:not(.hidden) .tree-item").forEach(function(item){
        if(action === "open" || action === "close"){
          if(item.querySelector(":scope > .tree-kids")){
            item.classList.toggle("open", action === "open");
          }
        }
        else {
          item.classList.toggle("shown", action === "show");
        }
      });
      return;
    }
    var row = event.target.closest(".tree-row");
    if(!row){
      return;
    }
    var item = row.closest(".tree-item");
    if(event.target.closest("[data-twist]")){
      item.classList.toggle("open");
    }
    else {
      item.classList.toggle("shown");
    }
  });
  var search = document.getElementById("search");
  search.addEventListener("input", function(){
    var wanted = search.value.trim().toLowerCase();
    document.querySelectorAll(".relation").forEach(function(section){
      section.classList.toggle("hidden", Boolean(wanted) && section.dataset.words.indexOf(wanted) < 0);
    });
  });
  document.getElementById("no-rejected").addEventListener("change", function(event){
    document.body.classList.toggle("no-rejected", event.target.checked);
  });
})();
"""


# escapes the value for html, with None as an empty text
def escape(value):
    if value is None:
        value = ""
    return html.escape(str(value), quote=True).replace("&#x27;", "&#39;")


# splits a stylesheet in its top level rules as (selector, text)
# pairs, an at-rule such as @media comes back whole, with its
# prelude as the selector
def split_rules(css):
    css = re.sub(r"/\*.*?\*/", "", css, flags=re.S)
    rules = []
    depth = 0
    start = 0
    opened = None

    # loop over the characters counting the braces
    for position, character in enumerate(css):
        if character == "{":
            if depth == 0:
                opened = position
            depth += 1
        elif character == "}":
            depth -= 1
            if depth == 0 and opened is not None:
                selector = css[start:opened].strip()
                rules.append((selector, f"{selector}{css[opened:position + 1].strip()}"))
                start = position + 1
                opened = None
    return rules


# picks the tree rules of the dashboard stylesheet, in the
# same way the download html picks them
def read_tree_styles():
    try:
        page = config.WEB_INDEX_FILE.read_text(encoding="utf-8")
    except OSError:
        return ""
    found = re.search(r"<style>(.*?)</style>", page, flags=re.S)
    if not found:
        return ""

    kept = []
    for selector, text in split_rules(found.group(1)):
        if selector.startswith("@"):
            continue
        if STYLE_WANTED.search(selector) and not STYLE_UNWANTED.search(selector):
            kept.append(re.sub(r"\s*\n\s*", "", text))
    return "\n".join(kept)


# returns the children of the node
def children_of(node):
    return node.get(tree.BEFORE_KEY) or []


# returns the three parts of the usage example, or None
def example_parts(node):
    parts = []
    for part in str(node.get("usage_example") or "").split("|"):
        parts.append(part.strip())

    if len(parts) == 3:
        return parts
    return None


# returns the example as "subject → object"
def example_text(node):
    parts = example_parts(node)
    if parts:
        return f"{parts[0]} → {parts[2]}"
    return str(node.get("usage_example") or "")


# tag with the stage that made the node
def node_tag(node):
    # a leaf only has a tag when it entered without an occurrence
    if not children_of(node):
        if node.get("action") == tree.ACTION_ENTERED:
            return '<span class="tag">untracked</span>'
        return ""

    stage = escape(node.get("stage"))
    return f'<span class="tag stage-{stage}">{stage}</span>'


# tag with what verify judged the relation, ontological or
# syntactic, as the tree tab shows beside the name
def verdict_tag(node):
    verdict = (node.get("verification") or {}).get("verdict")
    if verdict not in ("ontological", "syntactic"):
        return ""
    return (f'<span class="tag kind kind-{verdict}" title="Judged {verdict} by the verify '
            f'stage">{verdict}</span>')


# kind of the card: start for a leaf, final for a root, merged for the rest
def node_kind(node, is_root):
    if not children_of(node):
        return "start"
    if is_root:
        return "final"
    return "merged"


# the chunk with the part the model quoted as the evidence in bold,
# the quote was copied from the chunk, so it is found as it is
def chunk_markup(node):
    chunk = str(node.get("query_text") or "")
    evidence = str(node.get("evidence") or "")

    if evidence:
        start = chunk.find(evidence)
    else:
        start = -1
    if start < 0:
        return escape(chunk)

    before = escape(chunk[:start])
    after = escape(chunk[start + len(evidence):])
    return f"{before}<b>{escape(evidence)}</b>{after}"


# markup of the value of one field
def field_value_markup(node, key):
    # the example is shown as a triple
    if key == "usage_example":
        parts = example_parts(node)
        if parts:
            return (f'<div class="triple"><span>{escape(parts[0])}</span>'
                    f'<em>{escape(parts[1])}</em>'
                    f"<span>{escape(parts[2])}</span></div>")

    if key == "query_text":
        return f"<p>{chunk_markup(node)}</p>"
    return f"<p>{escape(node.get(key))}</p>"


# returns the reasoning of the model for the field, or an empty text
def rationale_of(node, key):
    rationale = node.get("rationale")
    if isinstance(rationale, dict) and isinstance(rationale.get(key), str):
        return rationale[key]
    return ""


# markup of the alignment of the node, or an empty text
def alignment_field_markup(node):
    alignment = node.get("alignment")
    if not isinstance(alignment, dict) or alignment.get("status") != "aligned":
        return ""

    # the classes of the subject and of the object
    labels = []
    for key in ("subject_class", "object_class"):
        labels.append((alignment.get(key) or {}).get("label") or "?")
    classes = " → ".join(labels)

    property_label = (alignment.get("property") or {}).get("label")
    return (f'<div class="tree-field"><h5>Alignment</h5>'
            f'<p>{escape(alignment.get("ontology"))} · {escape(alignment.get("match"))} of '
            f'“{escape(property_label)}” · {escape(classes)}</p>'
            f'<p>{escape(alignment.get("reason"))}</p></div>')


# markup of every field of the node
def fields_markup(node):
    markup = []
    for key, label in FIELDS:
        if not node.get(key):
            continue

        # the button that shows the reasoning of the model
        why = rationale_of(node, key)
        button = ""
        reason = ""
        if why:
            button = '<button class="why" data-why="1" title="Why the model wrote this">i</button>'
            reason = f"<div class=\"why-text\"><b>Model's reasoning</b>{escape(why)}</div>"

        markup.append(f'<div class="tree-field"><h5>{label}{button}</h5>{reason}'
                      f"{field_value_markup(node, key)}</div>")

    markup.append(alignment_field_markup(node))
    return "".join(markup)


# markup of the node and its children
def node_markup(node, is_root=False):
    kids = children_of(node)

    # the button that opens the children
    toggle = ""
    if kids:
        toggle = f'<span class="tree-toggle" data-twist="1" data-count="{len(kids)}"></span>'

    kind = escape(node.get("relation_type"))
    relation_class = ""
    if kind:
        relation_class = f'<span class="tree-class">{kind}</span>'

    # the children inside a list
    below = ""
    if kids:
        items = []
        for child in kids:
            items.append(f"<li>{node_markup(child)}</li>")
        below = '<ul class="tree-kids">' + "".join(items) + "</ul>"

    # every tree starts folded at its root, so the page
    # opens on the list of relations
    opened = ""
    if kids and not is_root:
        opened = " open"

    return (f'<div class="tree-item{opened}">'
            f'<div class="tree-card {node_kind(node, is_root)}"><div class="tree-row">'
            f'<span class="tree-name">{escape(node.get("name"))}</span>{verdict_tag(node)}'
            f'{node_tag(node)}{toggle}'
            f'{relation_class}<span class="tree-text">{escape(example_text(node))}</span></div>'
            f'<div class="tree-fields">{fields_markup(node)}</div></div>{below}</div>')


# walks the tree collecting the names and the merge stages,
# and returns how many leaves were found
def visit_group_node(node, words, stages):
    words.add(str(node.get("name") or "").lower())

    occurrences = 0
    if children_of(node):
        stages.add(node.get("stage"))
    else:
        occurrences += 1

    for child in children_of(node):
        occurrences += visit_group_node(child, words, stages)
    return occurrences


# describes one tree: its leaves, the stages that merged it
# and the words used by the filter of the page
def describe_group(name, root):
    stages = set()
    words = {name.lower()}
    occurrences = visit_group_node(root, words, stages)

    return {"name": root.get("name") or name, "root": root, "occurrences": occurrences,
            "stages": stages, "words": " ".join(sorted(words))}


# sort key that puts the trees with more occurrences first
def most_occurrences_first(group):
    return (-group["occurrences"], group["name"])


# lists every tree of the document
def list_groups(document):
    groups = []
    for name, roots in (document.get("names") or {}).items():
        for root in roots:
            groups.append(describe_group(name, root))

    groups.sort(key=most_occurrences_first)
    return groups


# text with the occurrences of the tree
def group_count(group):
    if not group["stages"]:
        return "1 occurrence · not merged"
    return f"{group['occurrences']} occurrences merged"


# markup of the verdict of verify beside the name
def verdict_markup(root):
    verification = root.get("verification")
    if not isinstance(verification, dict) or not verification.get("status"):
        return ""

    status = str(verification["status"])
    words = [status]
    if verification.get("verdict"):
        words.append(str(verification["verdict"]))

    title = verification.get("rejected_because") or verification.get("reason") or ""
    return (f'<span class="verdict {escape(status)}" title="{escape(title)}">'
            f'{escape(" · ".join(words))}</span>')


# markup of the alignment beside the name
def alignment_markup(root):
    alignment = root.get("alignment")
    if not isinstance(alignment, dict) or alignment.get("status") != "aligned":
        return ""

    words = f"{alignment.get('match')} of {(alignment.get('property') or {}).get('label')}"
    title = alignment.get("reason") or ""
    return f'<span class="verdict" title="{escape(title)}">{escape(words)}</span>'


# markup of one tree with its title
def group_markup(group):
    root = group["root"]

    # a rejected relation can be hidden by the page
    rejected = ""
    if (root.get("verification") or {}).get("status") == "rejected":
        rejected = " rejected"

    # the count and the class, without the empty ones
    meta_parts = []
    for part in (group_count(group), root.get("relation_type")):
        if part:
            meta_parts.append(part)
    meta = " · ".join(meta_parts)

    return (f'<section class="relation{rejected}" data-words="{escape(group["words"])}">'
            f'<h2>{escape(group["name"])}<span class="count">{escape(meta)}</span>'
            f'{verdict_markup(root)}{alignment_markup(root)}</h2>'
            f'<div class="tree-forest">{node_markup(root, is_root=True)}</div></section>')


# markup of the line with the set each stage left
def sets_markup(saved):
    parts = []
    for entry in saved.get("sets") or []:
        text = (f"<b>{escape(entry.get('set'))}</b> {escape(entry.get('stage'))}: "
                f"{escape(entry.get('count'))}")

        # the extra sets some stages have
        extras = []
        for key in ("clusters", "isolated", "discarded", "rejected"):
            if key in entry:
                extras.append(f"{entry[key]} {key}")
        if extras:
            text += f" ({escape(', '.join(extras))})"
        parts.append(f"<span>{text}</span>")

    if not parts:
        return ""
    return f'<div class="sets">{"".join(parts)}</div>'


# builds the line under the title with the run, the dates and the counts
def build_meta(saved, document, groups):
    candidates = [saved.get("run")]
    if saved.get("extracted_at"):
        candidates.append(f"extracted {saved['extracted_at']}")
    candidates.append(f"{len(groups)} relations")
    if document.get("occurrences") is not None:
        candidates.append(f"{document.get('occurrences')} occurrences")
    candidates.append(f"saved {time.strftime('%Y-%m-%d %H:%M')}")

    # keeps only the parts that are not empty
    parts = []
    for part in candidates:
        if part:
            parts.append(str(part))
    return " · ".join(parts)


# builds one page with every relation tree of a run,
# with its style and its script inside it
def build(saved):
    document = saved.get("tree") or {}
    groups = list_groups(document)
    model = saved.get("model") or saved.get("run") or "run"
    title = f"{model} — relation trees"
    meta = build_meta(saved, document, groups)

    legend = ('<div class="tree-legend"><span><i class="final"></i>Final relation</span>'
              '<span><i class="merged"></i>Intermediate merge</span>'
              '<span><i class="start"></i>Starting occurrence</span></div>')

    # one section for each tree
    sections = []
    for group in groups:
        sections.append(group_markup(group))
    body = "\n".join(sections) or '<p class="empty">This run has no relations.</p>'

    return ("<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n<meta charset=\"UTF-8\" />\n"
            '<meta name="viewport" content="width=device-width, initial-scale=1.0" />\n'
            f"<title>{escape(title)}</title>\n<style>\n{read_tree_styles()}\n{PAGE_STYLE}</style>\n"
            "</head>\n<body>\n"
            f'<header class="page-head"><h1>{escape(title)}</h1>'
            f'<span class="meta">{escape(meta)}</span>'
            '<input type="search" id="search" placeholder="Filter by name…" />'
            '<label><input type="checkbox" id="no-rejected" /> Hide rejected</label>'
            '<button data-all="open">Expand all</button>'
            '<button data-all="close">Collapse all</button>'
            '<button data-all="show">Show all fields</button>'
            '<button data-all="hide">Hide all fields</button>'
            f"</header>\n{sets_markup(saved)}\n{legend}\n<main>\n{body}\n</main>\n"
            f"<script>{PAGE_SCRIPT}</script>\n</body>\n</html>\n")
