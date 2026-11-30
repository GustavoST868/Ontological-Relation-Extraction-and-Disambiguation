# used libraries
import os
import sys
import time

import config


# terminal colors
RESET = "\033[0m"
DIM = "\033[2m"
BOLD = "\033[1m"
RED = "\033[91m"
YELLOW = "\033[93m"
GREEN = "\033[92m"
CYAN = "\033[96m"

# seconds between two redraws of the status line
STATUS_INTERVAL = 0.1

output = sys.stdout
on_terminal = hasattr(sys.stdout, "isatty") and sys.stdout.isatty()

# state of the status line
status_text = ""
status_fields = {}
status_drawn = False
status_time = 0.0
announced = set()


# paints the text only when the output is a terminal
def paint(text, color):
    if on_terminal:
        return f"{color}{text}{RESET}"
    return text


# reads the width of the terminal, with 100 when it is unknown
def read_terminal_width():
    try:
        return max(40, os.get_terminal_size().columns - 1)
    except OSError:
        return 100


# puts the text in one line and cuts it to the width
def shorten(text, width):
    single_line = text.replace("\n", " ")
    if len(single_line) <= width:
        return single_line
    return single_line[:width - 1] + "…"


# erases the status line from the terminal
def erase_status():
    global status_drawn
    if status_drawn and on_terminal:
        output.write("\r\033[2K")
        status_drawn = False


# draws the status line again
def draw_status():
    global status_drawn
    if status_text and on_terminal:
        output.write("\r\033[2K" + shorten(status_text, read_terminal_width()))
        output.flush()
        status_drawn = True


# writes a line above the status line
def write_line(text):
    erase_status()
    output.write(text + "\n")
    output.flush()
    draw_status()


# shows a normal message
def show_info(message):
    write_line(str(message))


# shows a detail only in verbose mode
def show_detail(message):
    if config.VERBOSE:
        write_line(paint(str(message), DIM))


# shows a success message
def show_success(message):
    write_line(paint(f"✔ {message}", GREEN))


# shows a warning
def show_warning(message):
    write_line(paint(f"! {message}", YELLOW))


# shows an error
def show_error(message):
    write_line(paint(f"✖ {message}", RED))


# shows a message only the first time its key appears
def show_once(key, message, level=show_info):
    if key in announced:
        return False
    announced.add(key)
    level(message)
    return True


# shows a section title
def show_heading(title):
    write_line("")
    write_line(paint(f"── {title} ", BOLD) + paint("─" * max(0, 60 - len(title)), DIM))


# shows the banner of a stage and puts it in the status line
def show_stage_banner(position, total, label):
    write_line("")
    write_line(paint(f"[{position}/{total}] {label}", BOLD + CYAN))
    update_status(step=label, force=True)


# shows a list of pairs with the keys aligned
def show_summary(pairs):
    if not pairs:
        return

    # finds the widest key
    width = 0
    for key, value in pairs:
        if len(str(key)) > width:
            width = len(str(key))

    for key, value in pairs:
        write_line(f"  {paint(str(key).ljust(width), DIM)}  {value}")


# updates the fields of the status line, I only redraw it
# after the interval so the terminal does not flicker
def update_status(force=False, **fields):
    global status_time, status_text

    # keeps the fields that came with a value
    for key, value in fields.items():
        if value is not None:
            status_fields[key] = value

    # waits for the interval unless it was forced
    now = time.time()
    if not force and (now - status_time) < STATUS_INTERVAL:
        return
    status_time = now

    status_text = build_status_line(status_fields)
    draw_status()


# builds the status line from the fields that exist
def build_status_line(fields):
    parts = []

    # stage
    if fields.get("step"):
        parts.append(fields["step"])

    # document and its position in the list
    document = fields.get("document")
    if document:
        position = fields.get("document_position")
        if position:
            parts.append(f"{document} ({position})")
        else:
            parts.append(document)

    # paragraph
    if fields.get("paragraph"):
        parts.append(f"par {fields['paragraph']}")

    # unit being processed
    if fields.get("unit"):
        parts.append(fields["unit"])

    # relations found so far
    found = fields.get("relations")
    if found is not None:
        if isinstance(found, int):
            parts.append(f"{found} relations")
        else:
            parts.append(str(found))

    # elapsed time
    if fields.get("elapsed"):
        parts.append(fields["elapsed"])

    return "  ·  ".join(str(part) for part in parts)


# erases the status line and forgets its fields
def clear_status():
    global status_text, status_fields
    erase_status()
    status_text = ""
    status_fields = {}


# formats the time since the start as hh:mm:ss
def format_elapsed_since(started_at):
    elapsed = max(0.0, time.time() - started_at)
    return time.strftime("%H:%M:%S", time.gmtime(elapsed))
