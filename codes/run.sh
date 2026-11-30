#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'USAGE'
Start the relation extraction project.

  ./run.sh                     ask which stages to run, then run them
  ./run.sh pipeline            every stage, without asking
  ./run.sh pipeline merge ...  the same, with any switch pipeline.py takes
  ./run.sh dashboard           the dashboard, and the browser on it
  ./run.sh dashboard --no-browser        the dashboard, without a browser
  ./run.sh dashboard --port 9000         the dashboard on another port
  ./run.sh dashboard --host tailscale    also reachable from the tailnet, and
                                         nowhere else

Any switch given first — --port, --no-browser, --host — still means the
dashboard, as it did before.

Either way this prepares the environment first: the virtualenv, the
dependencies and a word about pdftotext when it is missing.
USAGE
}

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

if [ "${1:-}" = "-h" ] || [ "${1:-}" = "--help" ]; then
    usage
    exit 0
fi

if [ -f "$PROJECT_DIR/.env" ]; then
    set -a; source "$PROJECT_DIR/.env"; set +a
fi

# Let torch grow its allocator instead of fragmenting the little VRAM that is
# left once Ollama has taken its share.
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

VENV_DIR="$PROJECT_DIR/venv"

if [ ! -d "$VENV_DIR" ]; then
    echo "Creating the virtual environment in $VENV_DIR..."
    python3 -m venv "$VENV_DIR"
fi

source "$VENV_DIR/bin/activate"

# Install only when requirements.txt changed since the last successful install;
# the first one downloads torch and its CUDA libraries, several GB, so pip
# keeps its progress bars.
REQUIREMENTS_STAMP="$VENV_DIR/.requirements.sha256"
requirements_hash="$(sha256sum requirements.txt | cut -d' ' -f1)"

if [ "$(cat "$REQUIREMENTS_STAMP" 2>/dev/null || true)" != "$requirements_hash" ]; then
    echo "Installing dependencies (the first time downloads several GB; this takes a while)..."
    pip install --quiet --upgrade pip
    pip install -r requirements.txt
    echo "$requirements_hash" > "$REQUIREMENTS_STAMP"
else
    echo "Dependencies already installed."
fi

if ! command -v pdftotext >/dev/null 2>&1; then
    echo "Note: 'pdftotext' (poppler-utils) not found; PDF extraction falls back to PyPDF2,"
    echo "      which reads layout slightly worse. Install it with: sudo apt install poppler-utils"
fi


stage_catalogue() {
    python - <<'PYTHON'
import sys
sys.path.insert(0, "scripts")
import config

for key, label in config.STAGES:
    print(f"{key}\t{label}")
PYTHON
}

model_catalogue() {
    python - <<'PYTHON' 2>/dev/null || true
import sys
sys.path.insert(0, "scripts")
import ollama

models, error = ollama.list_installed_models()
if error:
    sys.exit(1)
for entry in models:
    marks = []
    if entry["size"]:
        marks.append(f"{entry['size']}B")
    if entry["heavy"]:
        marks.append("above the size ceiling")
    print(f"{entry['name']}\t{', '.join(marks)}")
PYTHON
}

STAGE_KEYS=()
STAGE_LABELS=()
while IFS=$'\t' read -r key label; do
    [ -n "$key" ] || continue
    STAGE_KEYS+=("$key")
    STAGE_LABELS+=("$label")
done < <(stage_catalogue)

chosen_stages=()

ask_for_stages() {
    echo
    echo "Which stages should run?"
    echo
    local position=1
    for index in "${!STAGE_KEYS[@]}"; do
        printf '  %d) %-14s %s\n' "$position" "${STAGE_KEYS[$index]}" "${STAGE_LABELS[$index]}"
        position=$((position + 1))
    done
    echo
    echo "  d) open the dashboard instead      q) quit"
    echo

    local answer
    read -r -p "Stages [enter = all of them]: " answer || answer=""
    answer="${answer//,/ }"

    case "${answer,,}" in
        q|quit|exit) echo "Nothing to do."; exit 0 ;;
        d|dashboard) exec python scripts/dashboard.py ;;
        ""|a|all) chosen_stages=("${STAGE_KEYS[@]}"); return 0 ;;
    esac

    local token
    for token in $answer; do
        local picked=""
        if [[ "$token" =~ ^[0-9]+$ ]] && [ "$token" -ge 1 ] && [ "$token" -le "${#STAGE_KEYS[@]}" ]; then
            picked="${STAGE_KEYS[$((token - 1))]}"
        else
            local key
            for key in "${STAGE_KEYS[@]}"; do
                [ "${token,,}" = "$key" ] && picked="$key"
            done
        fi

        if [ -z "$picked" ]; then
            echo "  '$token' is not one of the stages; ignoring it."
            continue
        fi

        local already="" existing
        for existing in ${chosen_stages[@]+"${chosen_stages[@]}"}; do
            [ "$existing" = "$picked" ] && already="yes"
        done
        [ -n "$already" ] || chosen_stages+=("$picked")
    done

    if [ "${#chosen_stages[@]}" -eq 0 ]; then
        echo "  Nothing chosen; running every stage."
        chosen_stages=("${STAGE_KEYS[@]}")
    fi
}

current_model() {
    python - <<'PYTHON' 2>/dev/null || true
import sys
sys.path.insert(0, "scripts")
import config

print(config.read_current_options().model)
PYTHON
}

ask_for_model() {
    local current
    current="$(current_model)"
    local names=() marks=()
    while IFS=$'\t' read -r name mark; do
        [ -n "$name" ] || continue
        names+=("$name")
        marks+=("$mark")
    done < <(model_catalogue)

    if [ "${#names[@]}" -eq 0 ]; then
        echo
        echo "Ollama did not answer, so the model stays as configured${current:+ ($current)}."
        return 0
    fi

    echo
    echo "Which model?"
    echo
    local position=1
    for index in "${!names[@]}"; do
        local flag="  "
        [ "${names[$index]}" = "$current" ] && flag=" *"
        printf ' %s %2d) %-22s %s\n' "$flag" "$position" "${names[$index]}" "${marks[$index]}"
        position=$((position + 1))
    done
    echo

    local answer
    read -r -p "Model [enter = $current]: " answer || answer=""
    if [ -z "$answer" ]; then
        return 0
    fi

    if [[ "$answer" =~ ^[0-9]+$ ]] && [ "$answer" -ge 1 ] && [ "$answer" -le "${#names[@]}" ]; then
        export OLLAMA_EXTRACTION_MODEL="${names[$((answer - 1))]}"
    else
        local name
        for name in "${names[@]}"; do
            [ "$answer" = "$name" ] && export OLLAMA_EXTRACTION_MODEL="$name"
        done
        if [ "${OLLAMA_EXTRACTION_MODEL:-}" != "$answer" ]; then
            echo "  Ollama does not have '$answer' installed; keeping $current."
        fi
    fi
}

case "${1:-}" in
    pipeline)
        shift
        exec python scripts/pipeline.py "$@"
        ;;
    dashboard)
        shift
        exec python scripts/dashboard.py "$@"
        ;;
    -*)
        exec python scripts/dashboard.py "$@"
        ;;
esac

if [ $# -gt 0 ]; then
    echo "Unknown argument '$1'. Try ./run.sh --help." >&2
    exit 2
fi

if [ ! -t 0 ]; then
    exec python scripts/pipeline.py
fi

ask_for_stages
ask_for_model

echo
echo "Running: ${chosen_stages[*]}   (model: $(current_model))"
exec python scripts/pipeline.py "${chosen_stages[@]}"
