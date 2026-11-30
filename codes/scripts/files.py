# used libraries
import mimetypes
import os
import shutil
import subprocess
import time
import zipfile
from pathlib import Path

import config


# the file manager of the dashboard never goes above this folder
ROOT = Path(config.read_text_setting("FILES_ROOT", str(config.BASE_DIR))).expanduser()

# the preview reads only the start of the file
PREVIEW_MAX_BYTES = 256 * 1024

# size of each block of a copy or an upload
COPY_CHUNK = 1024 * 1024

# bytes looked at to tell a binary file from a text one
BINARY_PROBE_BYTES = 8192


# error with a message that can be shown to the user
class Refused(Exception):
    pass


# returns the root folder with the links resolved
def root():
    return ROOT.resolve()


# turns a path relative to the root into a real path, returning
# None when it leaves the root or, if asked, does not exist
def resolve_path(relative, must_exist=True):
    base = root()
    raw = str(relative or "").strip().replace("\\", "/").strip("/")
    if raw in ("", "."):
        candidate = base
    else:
        candidate = base / raw

    try:
        found = candidate.resolve()
    except OSError:
        return None

    # refuses anything outside the root
    if found != base and base not in found.parents:
        return None
    if must_exist and not found.exists():
        return None
    return found


# finds an item without following it when it is a link, so a
# link can be renamed or deleted and not the file it points to
def locate(relative):
    raw = str(relative or "").strip().replace("\\", "/").strip("/")
    if raw in ("", "."):
        return None

    parent = resolve_path(str(Path(raw).parent))
    name = clean_name(Path(raw).name)
    if parent is None or not parent.is_dir() or name is None:
        return None

    found = parent / name
    if not found.exists() and not found.is_symlink():
        return None
    return found


# returns the path relative to the root, with / between the folders
def relative_to_root(path):
    base = root()
    if path == base:
        return ""
    return path.relative_to(base).as_posix()


# returns the name without spaces around it, or None when it
# is empty or could point to another folder
def clean_name(name):
    cleaned = str(name or "").strip()
    if not cleaned or cleaned in (".", ".."):
        return None
    if "/" in cleaned or "\\" in cleaned or "\0" in cleaned:
        return None
    return cleaned


# returns a name that does not exist in the folder yet, adding (1), (2) and so on
def free_destination(folder, name):
    candidate = folder / name
    if not candidate.exists():
        return candidate

    stem = Path(name).stem
    suffix = Path(name).suffix
    for number in range(1, 1000):
        candidate = folder / f"{stem} ({number}){suffix}"
        if not candidate.exists():
            return candidate

    # after 1000 names I use the time to be unique
    return folder / f"{stem} ({int(time.time())}){suffix}"


# describes one item of a folder for the page
def describe(entry):
    try:
        status = entry.stat()
        path = relative_to_root(entry.parent.resolve() / entry.name)
    except (OSError, ValueError):
        return None

    # counts the items inside a folder
    is_folder = entry.is_dir()
    count = None
    if is_folder:
        try:
            count = 0
            for child in entry.iterdir():
                count += 1
        except OSError:
            count = None

    # a folder has no size, kind or suffix
    if is_folder:
        size = None
        kind = "folder"
        suffix = ""
    else:
        size = status.st_size
        kind = mimetypes.guess_type(entry.name)[0] or ""
        suffix = entry.suffix.lower().lstrip(".")

    return {
        "name": entry.name,
        "path": path,
        "folder": is_folder,
        "link": entry.is_symlink(),
        "size": size,
        "modified": status.st_mtime,
        "hidden": entry.name.startswith("."),
        "count": count,
        "kind": kind,
        "suffix": suffix,
    }


# lists the folders of the project shown as shortcuts
def build_places():
    places = [{"name": root().name or "/", "path": "", "icon": "home"}]
    for folder in (config.PAPERS_DIR, config.RESULT_DIR, config.EXPORTS_DIR,
                   config.RUNS_DIR, config.SNAPSHOTS_DIR, config.RAG_DIR, config.SCRIPTS_DIR):
        # skips the folders outside the root
        try:
            relative = folder.resolve().relative_to(root()).as_posix()
        except ValueError:
            continue
        if relative != "." and folder.is_dir():
            places.append({"name": relative, "path": relative, "icon": "folder"})
    return places


# sort key that puts the folders first and then sorts by name
def folders_first_by_name(item):
    return (not item["folder"], item["name"].lower())


# sort key that puts the folders first and then sorts by path
def folders_first_by_path(item):
    return (not item["folder"], item["path"].lower())


# lists a folder with its items, the trail of parents and the free space
def build_listing(relative):
    target = resolve_path(relative)
    if target is None or not target.is_dir():
        return None

    # reads the items of the folder
    entries = []
    error = ""
    try:
        for entry in target.iterdir():
            described = describe(entry)
            if described is not None:
                entries.append(described)
    except OSError as problem:
        error = str(problem)

    entries.sort(key=folders_first_by_name)

    # builds the trail from the root to this folder
    here = relative_to_root(target)
    parts = []
    for part in here.split("/"):
        if part:
            parts.append(part)

    trail = [{"name": root().name or "/", "path": ""}]
    for index in range(len(parts)):
        trail.append({"name": parts[index], "path": "/".join(parts[:index + 1])})

    # free space of the disk
    try:
        usage = shutil.disk_usage(target)
        free = usage.free
    except OSError:
        free = None

    # the root has no parent
    if parts:
        parent = "/".join(parts[:-1])
    else:
        parent = None

    return {
        "path": here,
        "root": str(root()),
        "parent": parent,
        "trail": trail,
        "entries": entries,
        "places": build_places(),
        "free": free,
        "error": error,
    }


# looks for the items whose name has the words, below the folder
def search(relative, words, limit=300):
    target = resolve_path(relative)
    if target is None or not target.is_dir():
        return None

    wanted = str(words or "").strip().lower()
    found = []
    if wanted:
        for entry in target.rglob("*"):
            if wanted in entry.name.lower():
                described = describe(entry)
                if described is not None:
                    found.append(described)
                    if len(found) >= limit:
                        break

    found.sort(key=folders_first_by_path)
    return {"path": relative_to_root(target), "entries": found, "truncated": len(found) >= limit}


# builds the preview of a file, images, pdfs, audio and video are
# shown by the browser, the rest only when it is text
def read_preview(relative):
    target = resolve_path(relative)
    if target is None or not target.is_file():
        return None

    kind = mimetypes.guess_type(target.name)[0] or ""
    preview = {"name": target.name, "path": relative_to_root(target), "kind": kind,
               "size": target.stat().st_size, "modified": target.stat().st_mtime}

    # files the browser shows by itself
    if kind.startswith("image/"):
        preview["show"] = "image"
        return preview
    if kind == "application/pdf":
        preview["show"] = "pdf"
        return preview
    if kind.startswith("audio/") or kind.startswith("video/"):
        preview["show"] = kind.split("/")[0]
        return preview

    # reads the start of the file
    try:
        with target.open("rb") as handle:
            raw = handle.read(PREVIEW_MAX_BYTES + 1)
    except OSError as problem:
        preview.update(show="none", error=str(problem))
        return preview

    # a null byte at the start means a binary file
    if b"\0" in raw[:BINARY_PROBE_BYTES]:
        preview["show"] = "none"
        return preview

    preview["show"] = "text"
    preview["truncated"] = len(raw) > PREVIEW_MAX_BYTES
    preview["text"] = raw[:PREVIEW_MAX_BYTES].decode("utf-8", "replace")
    return preview


# returns the file and its type to be downloaded
def open_for_download(relative):
    target = resolve_path(relative)
    if target is None or not target.is_file():
        return None
    return target, mimetypes.guess_type(target.name)[0] or "application/octet-stream"


# returns the folder and the name of its zip to be downloaded
def open_folder_for_download(relative):
    target = resolve_path(relative)
    if target is None or not target.is_dir():
        return None
    return target, (target.name or "files") + ".zip"


# writes the folder as a zip in the stream, keeping the empty folders
def write_zip(folder, stream):
    with zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED, compresslevel=5) as archive:
        top = Path(folder.name or "files")
        for current, folders, names in os.walk(folder):
            current = Path(current)
            inside = top / current.relative_to(folder)
            folders.sort()

            # an empty folder needs its own entry
            if not folders and not names:
                archive.writestr(inside.as_posix() + "/", "")

            # a file that cannot be read is skipped
            for name in sorted(names):
                path = current / name
                if not path.is_file():
                    continue
                try:
                    archive.write(path, (inside / name).as_posix())
                except OSError:
                    continue


# checks the folder and the name of a new item and returns its path
def prepare_new_item(relative, name):
    parent = resolve_path(relative)
    wanted = clean_name(name)
    if parent is None or not parent.is_dir():
        raise Refused("That folder no longer exists.")
    if wanted is None:
        raise Refused("Invalid name.")
    if (parent / wanted).exists():
        raise Refused(f"'{wanted}' already exists.")
    return parent / wanted


# creates a folder
def make_folder(relative, name):
    created = prepare_new_item(relative, name)
    created.mkdir()
    return relative_to_root(created)


# creates an empty file
def make_file(relative, name):
    created = prepare_new_item(relative, name)
    created.touch()
    return relative_to_root(created)


# renames an item inside its own folder
def rename(relative, name):
    target = locate(relative)
    wanted = clean_name(name)
    if target is None:
        raise Refused("That item cannot be renamed.")
    if wanted is None:
        raise Refused("Invalid name.")

    destination = target.parent / wanted
    if (destination.exists() or destination.is_symlink()) and destination != target:
        raise Refused(f"'{wanted}' already exists.")
    target.rename(destination)
    return relative_to_root(destination)


# moves the item to the trash with gio, returning False when it fails
def send_to_trash(target):
    gio = shutil.which("gio")
    if not gio:
        return False
    try:
        subprocess.run([gio, "trash", "--", str(target)], check=True, timeout=60,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError):
        return False
    return not target.exists() and not target.is_symlink()


# deletes the items, to the trash or forever, and returns what was
# done, the problems and how many went to the trash
def delete(relatives, forever=False):
    done = []
    trouble = []
    trashed = 0

    for relative in relatives or []:
        target = locate(relative)
        if target is None:
            if relative:
                trouble.append(f"{relative}: cannot be deleted.")
            else:
                trouble.append("The root folder cannot be deleted.")
            continue

        # to the trash
        if not forever:
            if send_to_trash(target):
                trashed += 1
                done.append(relative)
            else:
                trouble.append(f"{target.name}: could not be moved to the trash.")
            continue

        # forever
        try:
            if target.is_dir() and not target.is_symlink():
                shutil.rmtree(target)
            else:
                target.unlink()
            done.append(relative)
        except OSError as problem:
            trouble.append(f"{relative}: {problem}")

    return done, trouble, trashed


# checks if the source is a folder that contains the destination
def is_inside_itself(source, folder):
    if not source.is_dir() or source.is_symlink():
        return False
    return folder == source.resolve() or source.resolve() in folder.parents


# copies or moves the items into the folder and returns what
# was done and the problems
def paste(relatives, into, move):
    folder = resolve_path(into)
    if folder is None or not folder.is_dir():
        raise Refused("The destination folder no longer exists.")

    done = []
    trouble = []
    for relative in relatives or []:
        source = locate(relative)
        if source is None:
            trouble.append(f"{relative}: not found.")
            continue
        if is_inside_itself(source, folder):
            trouble.append(f"{source.name}: a folder cannot go inside itself.")
            continue

        # moving to the same folder does nothing
        if move and source.parent.resolve() == folder:
            continue

        destination = free_destination(folder, source.name)
        try:
            if move:
                shutil.move(str(source), str(destination))
            elif source.is_dir() and not source.is_symlink():
                shutil.copytree(source, destination, symlinks=True)
            else:
                shutil.copy2(source, destination, follow_symlinks=False)
            done.append(relative_to_root(destination))
        except OSError as problem:
            trouble.append(f"{source.name}: {problem}")

    return done, trouble


# saves an upload in a .part file and only renames it at the
# end, so a cut upload never looks like a whole file
def receive_upload(relative, name, stream, length):
    folder = resolve_path(relative)
    wanted = clean_name(Path(str(name or "")).name)
    if folder is None or not folder.is_dir():
        raise Refused("The destination folder no longer exists.")
    if wanted is None:
        raise Refused("Invalid file name.")

    destination = free_destination(folder, wanted)
    partial = destination.with_name(destination.name + ".part")
    remaining = length
    try:
        # copies the stream in blocks
        with partial.open("wb") as handle:
            while remaining > 0:
                chunk = stream.read(min(COPY_CHUNK, remaining))
                if not chunk:
                    break
                handle.write(chunk)
                remaining -= len(chunk)
        if remaining > 0:
            raise Refused("The upload was cut short.")
        partial.rename(destination)
    finally:
        # removes what was left of a failed upload
        if partial.exists():
            partial.unlink()

    return relative_to_root(destination)
