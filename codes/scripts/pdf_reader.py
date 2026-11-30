# used libraries
import html
import re
import shutil
import subprocess
from collections import Counter, namedtuple
from pathlib import Path

from PyPDF2 import PdfReader

import console


# titles of the references section, in english, portuguese and spanish
REFERENCES_TITLE = (
    r'references(?:\s+(?:cited|and\s+notes))?|reference\s+list|cited\s+references|'
    r'bibliography|works\s+cited|literature\s+cited|'
    r'referências(?:\s+bibliográficas)?|referencias(?:\s+bibliograficas)?|bibliografia'
)
SECTION_NUMBER = r'(?:\d+(?:\.\d+)*|[IVXivx]+)[.)]?\s+'

# the references title alone in its line
REFERENCES_HEADING = re.compile(
    r'(?i)^[ \t]*(?:' + SECTION_NUMBER + r')?(?:' + REFERENCES_TITLE + r')[ \t]*[:.]?[ \t]*$',
    re.MULTILINE,
)

# the references title in the second column of a page read with -layout
REFERENCES_AFTER_GUTTER = re.compile(
    r'(?i)^.*?[ \t]{3,}((?:' + SECTION_NUMBER + r')?(?:' + REFERENCES_TITLE
    + r')[ \t]*[:.]?)[ \t]*$',
    re.MULTILINE,
)

# the references title at the start of a paragraph that goes on
REFERENCES_INLINE = re.compile(
    r'(?i)^(?:' + SECTION_NUMBER + r')?(?:' + REFERENCES_TITLE + r')\s*[:.]?\s+(?=\S)'
)

# titles of the introduction
INTRODUCTION_TITLE = r'introduction|introdução|introducao|introducción|introduccion'

INTRODUCTION_HEADING = re.compile(
    r'(?i)^(?:' + SECTION_NUMBER + r')?(?:' + INTRODUCTION_TITLE + r')\s*[:.]?\s*$'
)
INTRODUCTION_NUMBERED_INLINE = re.compile(
    r'(?i)^(?:' + SECTION_NUMBER + r')(?:' + INTRODUCTION_TITLE + r')\s*[:.]?\s+(?=\S)'
)
INTRODUCTION_CAPS_INLINE = re.compile(
    r'^(?:INTRODUCTION|INTRODUÇÃO|INTRODUCAO|INTRODUCCIÓN|INTRODUCCION)\s*[:.]?\s+(?=\S)'
)

# the introduction is looked for only in the first pages
MAX_INTRODUCTION_PAGE = 3

# settings of the search for the gap between two columns
COLUMN_MAX_CROSSING = 0.015
COLUMN_MIN_SIDE = 0.25
COLUMN_MIN_WORDS = 40
COLUMN_STEPS = 200
MAX_COLUMN_SPLITS = 2

# settings used to tell where a paragraph starts
LINE_OVERLAP_TOLERANCE = 0.5
PARAGRAPH_GAP_FACTOR = 0.5
FIRST_LINE_INDENT_FACTOR = 0.6
JUSTIFIED_SHARE = 0.8
SHORT_LINE_SHARE = 0.92

# a line repeated in the margin of many pages is a running header
MARGIN_BAND_SHARE = 0.12
MIN_RUNNING_PAGES = 3

# end of a sentence and characters that only continue one
SENTENCE_END = re.compile(r'[.!?]["\')\]”’]*$')
CONTINUATION_CHARACTERS = ';,)]'

# ligatures some pdfs keep as one character
LIGATURES = {
    "ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl",
    "ﬃ": "ffi", "ﬄ": "ffl", "ﬅ": "st", "ﬆ": "st",
}
LIGATURE_PATTERN = re.compile("[" + "".join(LIGATURES) + "]")

# tags of the output of pdftotext -bbox-layout
PAGE_TAG = re.compile(r'<page\b[^>]*>(.*?)</page>', re.S)
WORD_TAG = re.compile(r'<word\s+([^>]*)>(.*?)</word>', re.S)
ATTRIBUTE = re.compile(r'([\w-]+)="([^"]*)"')

# a word and a line with their boxes on the page
Word = namedtuple("Word", "x_min x_max y_min y_max text")
Line = namedtuple("Line", "x_min x_max y_min y_max text words")


# runs pdftotext and returns its output, or None when it fails
def run_pdftotext(pdf_path, *flags):
    program = shutil.which("pdftotext")
    if not program:
        return None

    try:
        finished = subprocess.run(
            [program, *flags, str(pdf_path), "-"], check=True, capture_output=True, text=True
        )
        return finished.stdout
    except (OSError, subprocess.CalledProcessError) as error:
        console.show_warning(f"Error extracting text from {pdf_path}: {error}")
        return None


# reads the text of each page with pypdf2
def read_pages_with_pypdf(pdf_path):
    pages = []

    # I used try because a broken pdf should not stop the run
    try:
        with Path(pdf_path).open("rb") as source:
            reader = PdfReader(source)
            for page in reader.pages:
                pages.append(page.extract_text() or "")
    except Exception as error:
        console.show_warning(f"Error extracting text from {pdf_path}: {error}")
    return pages


# reads the text of each page with pdftotext, otherwise with pypdf2
def read_text_pages(pdf_path):
    output = run_pdftotext(pdf_path, "-layout")
    if output is not None:
        return output.split("\f")

    console.show_once("no-pdftotext",
                      "pdftotext not found; falling back to PyPDF2 text extraction.",
                      console.show_warning)
    return read_pages_with_pypdf(pdf_path)


# returns the letters of the ligature found
def replace_ligature(match):
    return LIGATURES[match.group(0)]


# replaces the ligatures by their letters
def expand_ligatures(text):
    return LIGATURE_PATTERN.sub(replace_ligature, text)


# reads the words of each page with their boxes
def read_word_pages(pdf_path):
    output = run_pdftotext(pdf_path, "-bbox-layout")
    if not output:
        return None

    pages = []
    for page_body in PAGE_TAG.findall(output):
        words = []
        for attributes, text in WORD_TAG.findall(page_body):
            text = html.unescape(text).strip()
            if not text:
                continue

            # a word without a valid box is skipped
            values = dict(ATTRIBUTE.findall(attributes))
            try:
                words.append(Word(
                    float(values["xMin"]), float(values["xMax"]),
                    float(values["yMin"]), float(values["yMax"]),
                    expand_ligatures(text),
                ))
            except (KeyError, ValueError):
                continue
        pages.append(words)

    return pages or None


# looks for a vertical cut, in the middle half of the page, that
# almost no word crosses and leaves enough words on each side
def find_column_cut(words):
    if len(words) < COLUMN_MIN_WORDS:
        return None

    # left and right edges of the text
    left_edge = words[0].x_min
    right_edge = words[0].x_max
    for word in words:
        left_edge = min(left_edge, word.x_min)
        right_edge = max(right_edge, word.x_max)
    span = right_edge - left_edge
    if span <= 0:
        return None

    best_cut = None
    best_share = COLUMN_MAX_CROSSING

    # loop over the candidate cuts
    for step in range(COLUMN_STEPS + 1):
        cut = left_edge + span * (0.25 + 0.5 * step / COLUMN_STEPS)
        crossing = 0
        left = 0
        right = 0

        # counts the words on each side and the ones crossing
        for word in words:
            if word.x_max <= cut:
                left += 1
            elif word.x_min >= cut:
                right += 1
            else:
                crossing += 1

        # each side needs enough words
        if min(left, right) < COLUMN_MIN_SIDE * len(words):
            continue

        share = crossing / len(words)
        if share < best_share:
            best_cut = cut
            best_share = share

    return best_cut


# splits the words in columns, at most MAX_COLUMN_SPLITS times
def split_into_columns(words, depth=0):
    if depth < MAX_COLUMN_SPLITS:
        cut = find_column_cut(words)
    else:
        cut = None

    if cut is None:
        return [words]

    # the words on each side of the cut
    left = []
    right = []
    for word in words:
        if word.x_max <= cut:
            left.append(word)
    for word in words:
        if word.x_min >= cut:
            right.append(word)

    # a word crossing the cut goes to the side with more of it
    for word in words:
        if word.x_max > cut > word.x_min:
            if cut - word.x_min >= word.x_max - cut:
                left.append(word)
            else:
                right.append(word)

    return split_into_columns(left, depth + 1) + split_into_columns(right, depth + 1)


# returns the median of the values, or 0 when there are none
def find_median(values):
    ordered = sorted(values)
    if not ordered:
        return 0.0

    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2


# sort key from the top to the bottom and then from the left
def top_then_left(word):
    return (word.y_min, word.x_min)


# sort key from the left
def left_of(word):
    return word.x_min


# builds the line from its words
def build_line(row):
    x_min = row[0].x_min
    x_max = row[0].x_max
    y_min = row[0].y_min
    y_max = row[0].y_max
    texts = []
    for word in row:
        x_min = min(x_min, word.x_min)
        x_max = max(x_max, word.x_max)
        y_min = min(y_min, word.y_min)
        y_max = max(y_max, word.y_max)
        texts.append(word.text)
    return Line(x_min, x_max, y_min, y_max, " ".join(texts), row)


# groups the words in lines, a word whose center is close to the
# center of the line being built belongs to it
def group_into_lines(words):
    if not words:
        return []

    # the tolerance comes from the usual height of a word
    heights = []
    for word in words:
        heights.append(word.y_max - word.y_min)
    line_height = find_median(heights) or 1.0
    tolerance = LINE_OVERLAP_TOLERANCE * line_height

    rows = []
    current = []
    current_center = None

    # loop over the words from the top to the bottom
    for word in sorted(words, key=top_then_left):
        center = (word.y_min + word.y_max) / 2
        if current and abs(center - current_center) > tolerance:
            rows.append(current)
            current = []
        if not current:
            current_center = center
        current.append(word)

    if current:
        rows.append(current)

    # builds each line from the left to the right
    lines = []
    for row in rows:
        row.sort(key=left_of)
        lines.append(build_line(row))
    return lines


# groups the lines in paragraphs, a new paragraph starts after a
# bigger gap, at an indented line, or after a short line when the
# text is justified
def group_into_paragraphs(lines):
    if not lines:
        return []

    # usual height of a line
    heights = []
    for line in lines:
        heights.append(line.y_max - line.y_min)
    line_height = find_median(heights) or 1.0

    # usual gap between two lines
    gaps = []
    for current_line, following_line in zip(lines, lines[1:]):
        gaps.append(following_line.y_min - current_line.y_max)

    if gaps:
        positive_gaps = []
        for gap in gaps:
            if gap >= 0:
                positive_gaps.append(gap)
        body_gap = find_median(positive_gaps)
    else:
        body_gap = 0.0

    # the left edge most lines start at, the smallest one on a tie
    left_edges = Counter()
    for line in lines:
        left_edges[round(line.x_min)] += 1
    most_common = max(left_edges.values())
    body_left = None
    for edge, count in left_edges.items():
        if count == most_common and (body_left is None or edge < body_left):
            body_left = edge

    body_right = lines[0].x_max
    for line in lines:
        body_right = max(body_right, line.x_max)
    column_width = body_right - body_left

    # the text is justified when most lines reach the right edge
    full_lines = 0
    for line in lines:
        if line.x_max >= body_left + SHORT_LINE_SHARE * column_width:
            full_lines += 1
    justified = column_width > 0 and full_lines / len(lines) >= JUSTIFIED_SHARE

    paragraphs = []
    current = []

    # loop over the lines deciding where each paragraph starts
    for position, line in enumerate(lines):
        if current:
            previous = lines[position - 1]
            gap = line.y_min - previous.y_max

            bigger_gap = gap > body_gap + PARAGRAPH_GAP_FACTOR * line_height
            indented = line.x_min > body_left + FIRST_LINE_INDENT_FACTOR * line_height
            after_short_line = (justified and
                                previous.x_max < body_left + SHORT_LINE_SHARE * column_width)

            if bigger_gap or indented or after_short_line:
                paragraphs.append(current)
                current = []
        current.append(line)

    if current:
        paragraphs.append(current)
    return paragraphs


# collects the hyphenated words written in one line, like "well-known",
# so their hyphen is kept when they are broken between two lines
def find_inline_hyphenations(texts):
    found = set()
    for text in texts:
        for match in re.finditer(r'\w+-\w+', text):
            found.add(match.group(0).lower())
    return found


# joins the lines of a paragraph, removing the hyphen of the words
# broken at the end of a line unless the word has a real hyphen
def join_lines(texts, hyphenations=frozenset()):
    joined = ""

    for text in texts:
        text = " ".join(text.split())
        if not text:
            continue
        if not joined:
            joined = text
            continue

        # a word broken between the two lines
        tail = re.search(r'(\w+)-$', joined)
        head = re.match(r'(\w+)', text)
        if tail and head and text[:1].islower():
            compound = f"{tail.group(1)}-{head.group(1)}".lower()
            if compound in hyphenations:
                joined = joined + text
            else:
                joined = joined[:-1] + text
        else:
            joined += " " + text

    return joined


# checks if the next block continues the sentence of the previous
# one, which happens when a paragraph is split by a page or column
def continues_previous_block(previous, following):
    if not previous or not following:
        return False
    if previous.endswith("-"):
        return True
    if SENTENCE_END.search(previous):
        return False
    return following[:1].islower() or following[:1] in CONTINUATION_CHARACTERS


# joins the blocks that continue the previous one, keeping the
# page where the paragraph started
def join_continuations(blocks):
    joined = []

    for text, page_number in blocks:
        if joined and continues_previous_block(joined[-1][0], text):
            previous, previous_page = joined[-1]
            if previous.endswith("-"):
                merged = previous[:-1] + text
            else:
                merged = f"{previous} {text}"
            joined[-1] = (merged, previous_page)
            continue
        joined.append((text, page_number))

    return joined


# form of a line that ignores the numbers, so "page 3" and
# "page 4" count as the same running header
def build_running_form(text):
    return re.sub(r'\d+', '#', " ".join(text.split())).lower()


# finds the lines repeated in the top or bottom margin of at least
# half of the pages, which are headers and footers
def find_running_lines(pages_of_words):
    if len(pages_of_words) < MIN_RUNNING_PAGES:
        return set()

    seen = {}
    for page_number, words in enumerate(pages_of_words, start=1):
        if not words:
            continue

        # the margins of the page
        top = words[0].y_min
        bottom = words[0].y_max
        for word in words:
            top = min(top, word.y_min)
            bottom = max(bottom, word.y_max)
        band = MARGIN_BAND_SHARE * (bottom - top)

        # keeps the pages where each margin line appears
        for line in group_into_lines(words):
            in_margin = line.y_max <= top + band or line.y_min >= bottom - band
            if in_margin and line.text.strip():
                seen.setdefault(build_running_form(line.text), set()).add(page_number)

    threshold = max(MIN_RUNNING_PAGES, len(pages_of_words) // 2)
    running = set()
    for text, pages in seen.items():
        if len(pages) >= threshold:
            running.add(text)
    return running


# checks if the line is a header or footer of the journal
def is_header_or_footer(text):
    lowered = text.lower()
    if "journal of south american earth sciences" in lowered:
        return True
    if lowered.startswith("contents lists available"):
        return True
    if lowered.startswith("journal homepage:"):
        return True
    return re.fullmatch(r"\d+", text.strip()) is not None


# removes the headers and footers of the page
def clean_page(text):
    kept = []
    for line in text.splitlines():
        if not is_header_or_footer(line.strip()):
            kept.append(line)
    return "\n".join(kept)


# returns where the references start in the page, or None
def find_references_position(page_text):
    positions = []

    at_line_start = REFERENCES_HEADING.search(page_text)
    if at_line_start:
        positions.append(at_line_start.start())

    after_gutter = REFERENCES_AFTER_GUTTER.search(page_text)
    if after_gutter:
        positions.append(after_gutter.start(1))

    if positions:
        return min(positions)
    return None


# keeps the pages up to the start of the references
def cut_at_references(pages):
    kept = []
    for page_text in pages:
        start = find_references_position(page_text)
        if start is not None:
            truncated = page_text[:start]
            if truncated.strip():
                kept.append(truncated)
            break
        kept.append(page_text)
    return kept


# checks if the text is the title of the references
def is_references_heading(text):
    return REFERENCES_HEADING.match(text.strip()) is not None


# returns what comes after the title of the introduction, an empty
# text when the title is alone, or None when it is not the title
def read_after_introduction_heading(text):
    stripped = text.strip()
    if not stripped:
        return None

    if INTRODUCTION_HEADING.match(stripped):
        return ""

    for pattern in (INTRODUCTION_NUMBERED_INLINE, INTRODUCTION_CAPS_INLINE):
        match = pattern.match(stripped)
        if match:
            return stripped[match.end():].strip()

    return None


# removes what comes before the introduction, like the title,
# the authors and the abstract
def drop_front_matter(blocks):
    for position, (text, page_number) in enumerate(blocks):
        if page_number > MAX_INTRODUCTION_PAGE:
            break

        body = read_after_introduction_heading(text)
        if body is None:
            continue

        remaining = blocks[position + 1:]
        if body:
            return [(body, page_number)] + remaining
        return remaining

    # without the introduction everything is kept
    console.show_warning(
        f"Introduction heading not found in the first {MAX_INTRODUCTION_PAGE} page(s); "
        "the text before the introduction was kept."
    )
    return blocks


# removes the references and everything after them
def drop_references(blocks):
    for position, (text, page_number) in enumerate(blocks):
        stripped = text.strip()
        if position == 0:
            continue
        if is_references_heading(stripped) or REFERENCES_INLINE.match(stripped):
            return blocks[:position]
    return blocks


# removes the headers, footers and running lines of the page
def drop_running_lines(words, running_lines):
    kept = []
    for line in group_into_lines(words):
        text = line.text.strip()
        if is_header_or_footer(text) or build_running_form(text) in running_lines:
            continue
        kept.extend(line.words)
    return kept


# checks if one of the lines is the title of the references
def has_references_heading(texts):
    for text in texts:
        if is_references_heading(text):
            return True
    return False


# builds the paragraphs from the words and their boxes,
# column by column, stopping at the references
def build_blocks_from_words(pages_of_words):
    collected = []
    reached_references = False
    running_lines = find_running_lines(pages_of_words)

    # loop over the pages, the columns and the paragraphs
    for page_number, words in enumerate(pages_of_words, start=1):
        if reached_references:
            break

        for column in split_into_columns(drop_running_lines(words, running_lines)):
            for paragraph in group_into_paragraphs(group_into_lines(column)):
                texts = []
                for line in paragraph:
                    texts.append(line.text)

                if has_references_heading(texts):
                    reached_references = True
                    break
                collected.append((texts, page_number))
            if reached_references:
                break

    # the hyphenated words of the whole paper
    every_text = []
    for texts, page_number in collected:
        every_text.extend(texts)
    hyphenations = find_inline_hyphenations(every_text)

    # joins the lines of each paragraph
    blocks = []
    for texts, page_number in collected:
        blocks.append((join_lines(texts, hyphenations), page_number))
    return blocks


# builds the paragraphs from the plain text of the pages,
# where a blank line separates two paragraphs
def build_blocks_from_text(pages):
    cleaned_pages = []
    for page in pages:
        cleaned_pages.append(expand_ligatures(clean_page(page)))
    cleaned = cut_at_references(cleaned_pages)
    hyphenations = find_inline_hyphenations(cleaned)

    blocks = []
    for page_number, page_text in enumerate(cleaned, start=1):
        for raw_paragraph in re.split(r'\n\s*\n', page_text):
            paragraph = join_lines(raw_paragraph.splitlines(), hyphenations)
            if paragraph:
                blocks.append((paragraph, page_number))
    return blocks


# keeps only the body of the paper, without the front matter and the references
def keep_body_only(blocks):
    before = len(blocks)
    blocks = drop_references(drop_front_matter(blocks))

    dropped = before - len(blocks)
    if dropped:
        console.show_detail(f"Dropped {dropped} block(s) outside the paper body (front matter "
                            f"and references); {len(blocks)} kept.")
    return blocks


# reads the paragraphs of the pdf with their pages, using the boxes
# of the words when pdftotext has them and the plain text otherwise
def read_paragraphs(pdf_path, min_characters=80):
    pages_of_words = read_word_pages(pdf_path)

    if pages_of_words:
        blocks = build_blocks_from_words(pages_of_words)
    else:
        pages = read_text_pages(pdf_path)
        if not pages:
            return []
        blocks = build_blocks_from_text(pages)

    blocks = keep_body_only(join_continuations(blocks))

    # skips the paragraphs that are too short
    kept = []
    for paragraph, page_number in blocks:
        if len(paragraph) >= min_characters:
            kept.append((paragraph, page_number))
    return kept
