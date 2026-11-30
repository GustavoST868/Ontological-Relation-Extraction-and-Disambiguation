# used libraries
import math
import random
import time

import requests

import config
import console
import local_models


# error for an answer cut before the model finished it
class TruncatedAnswer(RuntimeError):
    pass


# the context window grows in blocks of this size
CONTEXT_BLOCK = 512

# how long to wait for ollama to free the gpu
UNLOAD_WAIT_SECONDS = 20
UNLOAD_POLL_SECONDS = 0.5

# cloud models
CLOUD_SUFFIXES = ("-cloud", ":cloud")
CLOUD_LIST_SECONDS = 300
RETRY_STATUSES = (429, 500, 502, 503, 504)

# state of the model in use
active_model = None
chars_per_token = None
context_in_use = 0
model_cards = {}
operations_done = 0
cloud_listing = {"at": 0.0, "models": [], "error": None}


# checks if the model runs on ollama cloud
def is_cloud_model(name):
    name = name or ""
    if name.endswith(":cloud"):
        return True
    return name.endswith("-cloud") and ":" in name


# returns the name ollama.com knows a cloud model by, without the -cloud mark
def read_remote_name(name):
    if name.endswith(":cloud"):
        return name[:-len(":cloud")]
    if is_cloud_model(name):
        return name[:-len("-cloud")]
    return name


# returns the local name of a model ollama.com lists:
# gpt-oss:120b becomes gpt-oss:120b-cloud
def build_cloud_name(remote):
    if ":" in remote:
        return f"{remote}-cloud"
    return f"{remote}:cloud"


# headers with the key of ollama cloud, when there is one
def build_cloud_headers():
    key = config.read_cloud_key()
    if key:
        return {"Authorization": f"Bearer {key}"}
    return {}


# returns where a request about the model goes: the host,
# the headers, the name there and the timeout
def choose_route(name):
    if is_cloud_model(name) and config.read_cloud_key():
        return (config.OLLAMA_CLOUD_HOST, build_cloud_headers(), read_remote_name(name),
                config.OLLAMA_CLOUD_TIMEOUT)
    return config.OLLAMA_HOST, {}, name, None


# describes where the model runs
def describe_route(name):
    if not is_cloud_model(name):
        return f"Ollama at {config.OLLAMA_HOST}"
    if config.read_cloud_key():
        return f"Ollama Cloud at {config.OLLAMA_CLOUD_HOST}"
    return f"Ollama Cloud through the local daemon at {config.OLLAMA_HOST} (ollama signin)"


# returns the model of the running stage
def read_model_name():
    options = config.read_current_options()
    return options.choose_model_for(config.read_current_stage()) or config.OLLAMA_MODEL


# reads the card of the model only once, with an empty card when it fails
def read_model_card(name):
    if name not in model_cards:
        # ollama.com describes its models to anyone, with a key or not
        if is_cloud_model(name):
            host = config.OLLAMA_CLOUD_HOST
            headers = build_cloud_headers()
            asked = read_remote_name(name)
        else:
            host = config.OLLAMA_HOST
            headers = {}
            asked = name

        try:
            answer = requests.post(
                f"{host}/api/show", json={"model": asked}, headers=headers, timeout=30
            )
            answer.raise_for_status()
            model_cards[name] = answer.json() or {}
        except Exception as error:
            console.show_warning(f"Could not read the Ollama card of '{name}': {error}")
            model_cards[name] = {}
    return model_cards[name]


# checks if the model can reason before answering
def model_can_think(name):
    return "thinking" in (read_model_card(name).get("capabilities") or [])


# returns the lightest reasoning the model accepts: off, or its lowest
# level when it cannot turn the reasoning off (gpt-oss and glm only
# take low, medium and high)
def choose_think_value(name):
    allowed = (read_model_card(name).get("thinking") or {}).get("values")
    if not allowed or False in allowed:
        return False
    return allowed[0]


# returns the largest context the card reports, or None
def read_model_context_limit(name):
    information = read_model_card(name).get("model_info") or {}

    lengths = []
    for key, value in information.items():
        if key.endswith(".context_length") and isinstance(value, int) and value > 0:
            lengths.append(value)

    if lengths:
        return max(lengths)
    return None


# returns the largest window allowed: the setting, the model limit or the fallback
def read_context_ceiling(name):
    if config.CONTEXT_LIMIT > 0:
        return config.CONTEXT_LIMIT

    limit = read_model_context_limit(name)
    if limit:
        return limit

    console.show_once(
        f"context-fallback-{name}",
        f"Ollama did not report the context limit of '{name}'; capping the window at "
        f"{config.CONTEXT_LIMIT_FALLBACK} tokens (OLLAMA_CTX_MAX_FALLBACK).",
        console.show_warning,
    )
    return config.CONTEXT_LIMIT_FALLBACK


# estimates the tokens of the prompt by its characters
def estimate_tokens(prompt):
    ratio = chars_per_token or config.CHARS_PER_TOKEN
    return int(math.ceil(len(prompt or "") / ratio))


# learns the characters per token from the count ollama returns, I
# keep the smallest value so the estimate never falls short
def calibrate_token_ratio(prompt, prompt_tokens):
    global chars_per_token
    if not prompt or not prompt_tokens or prompt_tokens <= 0:
        return

    measured = min(max(len(prompt) / prompt_tokens, 1.5), 8.0)
    if chars_per_token is None or measured < chars_per_token:
        chars_per_token = measured


# chooses the window for the prompt plus the margin, rounded to a block
# the window only grows, so ollama does not reload the model each time
def choose_window(prompt, margin, ceiling):
    global context_in_use
    if config.CONTEXT_SIZE > 0:
        return config.CONTEXT_SIZE

    estimated = estimate_tokens(prompt)
    if margin <= 0:
        needed = ceiling
    else:
        needed = int(math.ceil((estimated + margin) / CONTEXT_BLOCK)) * CONTEXT_BLOCK
        needed = min(needed, ceiling)

    if needed > context_in_use:
        console.show_detail(
            f"Context window set to {needed} tokens (prompt estimated at {estimated}, "
            f"{needed - estimated} left for the answer)."
        )
        context_in_use = needed
    return context_in_use


# returns the window in use, or None before the first request
def read_current_window():
    if config.CONTEXT_SIZE > 0:
        return config.CONTEXT_SIZE
    return context_in_use or None


# describes how the window is chosen
def describe_window(name):
    if config.CONTEXT_SIZE > 0:
        return f"fixed at {config.CONTEXT_SIZE} tokens"

    ceiling = read_context_ceiling(name)
    if config.CONTEXT_MARGIN > 0:
        return (f"automatic — prompt + {config.CONTEXT_MARGIN} tokens of headroom, growing to "
                f"{ceiling} when an answer needs it")
    return f"automatic, already at the model maximum ({ceiling})"


# shows the model the first time it is used, unloading the previous one
def announce_model(name=None):
    global active_model, chars_per_token

    name = name or read_model_name()
    if active_model != name:
        # unloads the previous model
        if active_model is not None:
            console.show_detail(f"Switching from '{active_model}' to '{name}'.")
            unload_model_in_use()
            chars_per_token = None

        console.show_info(f"Using '{name}' through {describe_route(name)}.")
        if is_cloud_model(name) and not config.read_cloud_key():
            console.show_detail("No OLLAMA_API_KEY: the local daemon must be signed in "
                                "(ollama signin) to reach the cloud.")
        console.show_detail(f"Context window: {describe_window(name)}.")

        # how the model reasons
        if model_can_think(name) and choose_think_value(name) is not False:
            console.show_detail(
                f"Reasoning: '{choose_think_value(name)}' — the lowest level this model accepts.")
        elif model_can_think(name):
            console.show_detail(
                "Reasoning: off — the reading pass does that work once per snippet.")
        else:
            console.show_detail("Reasoning: this model does not reason; nothing to switch off.")

        active_model = name
    return name


# asks ollama to unload the model right now
def send_unload_request(name, timeout):
    return requests.post(
        f"{config.OLLAMA_HOST}/api/chat",
        json={"model": name, "messages": [], "keep_alive": 0},
        timeout=timeout,
    )


# unloads the model in use, a cloud model has nothing to unload
def unload_model_in_use():
    global active_model
    if active_model is None:
        return

    name = active_model
    if is_cloud_model(name):
        active_model = None
        return
    try:
        send_unload_request(name, None)
        console.show_detail(f"Model '{name}' unloaded from Ollama.")
    except Exception as error:
        console.show_warning(f"Could not ask Ollama to unload '{name}': {error}")
    finally:
        active_model = None


# returns the names of the models ollama has loaded, or None when it fails
def list_loaded_models():
    try:
        answer = requests.get(f"{config.OLLAMA_HOST}/api/ps", timeout=30)
        answer.raise_for_status()
        running = (answer.json() or {}).get("models") or []
    except Exception as error:
        console.show_detail(f"Could not ask Ollama what is loaded: {error}")
        return None

    names = []
    for entry in running:
        if entry:
            names.append(entry.get("name") or entry.get("model"))
    return names


# frees the gpu of every model ollama holds, not only the one we loaded,
# ollama keeps a model until its keep_alive ends, so a model left from
# an earlier stage or run still owns the vram the embeddings will ask for
def unload_every_loaded_model(wait_seconds=UNLOAD_WAIT_SECONDS):
    global active_model

    loaded = list_loaded_models()
    if loaded is None:
        unload_model_in_use()
        return

    # asks to unload each model
    for name in loaded:
        if not name:
            continue
        try:
            send_unload_request(name, None)
            console.show_detail(f"Model '{name}' unloaded from Ollama.")
        except Exception as error:
            console.show_warning(f"Could not ask Ollama to unload '{name}': {error}")

    active_model = None

    if not loaded:
        return

    # waits until ollama really freed them
    deadline = time.time() + wait_seconds
    while time.time() < deadline:
        if not list_loaded_models():
            return
        time.sleep(UNLOAD_POLL_SECONDS)

    console.show_detail("Ollama is still holding a model; continuing anyway.")


# loads the model again with the window in use
def load_model_into_memory(name):
    payload = {"model": name, "messages": [], "keep_alive": config.OLLAMA_KEEP_ALIVE}

    window = read_current_window()
    if window:
        payload["options"] = {"num_ctx": window}

    try:
        answer = requests.post(f"{config.OLLAMA_HOST}/api/chat", json=payload, timeout=None)
        answer.raise_for_status()
        console.show_detail(f"Model '{name}' reloaded in Ollama.")
    except Exception as error:
        console.show_warning(
            f"Could not reload '{name}' ({error}); the next request will load it.")


# unloads and loads the model again, I did it because after many
# requests the local model got slower and used more memory
def recycle_model(reason=""):
    name = active_model or read_model_name()
    if is_cloud_model(name):
        return
    console.show_detail(f"Recycling the model ({reason})…")

    try:
        unload_model_in_use()
    except Exception as error:
        console.show_warning(f"Could not unload the model for recycling: {error}")

    local_models.empty_gpu_cache()

    if config.RECYCLE_PAUSE > 0:
        time.sleep(config.RECYCLE_PAUSE)

    announce_model(name)
    load_model_into_memory(name)


# counts one operation and recycles the model every RECYCLE_EVERY of them
def count_operation(kind="request"):
    global operations_done
    if config.RECYCLE_EVERY <= 0:
        return

    operations_done += 1
    if operations_done < config.RECYCLE_EVERY:
        return

    operations_done = 0
    if is_cloud_model(active_model or read_model_name()):
        return

    # a failed recycle should not stop the run
    try:
        recycle_model(f"{config.RECYCLE_EVERY} operations done, the last a {kind}")
    except Exception as error:
        console.show_warning(f"Model recycling failed ({error}); continuing without a reload.")


# sends the prompt with temperature 0 and seed 42 and returns the text and the reply
def send_chat_request(prompt, window, max_tokens=None, name=None):
    payload = {
        "model": name,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "keep_alive": config.OLLAMA_KEEP_ALIVE,
        "options": {
            "num_ctx": window,
            "num_predict": max_tokens or config.MAX_ANSWER_TOKENS,
            "temperature": 0.0,
            "seed": config.SEED,
        },
    }

    if model_can_think(name):
        payload["think"] = choose_think_value(name)

    reply = post_chat(name, payload)

    calibrate_token_ratio(prompt, reply.get("prompt_eval_count"))

    text = (reply.get("message", {}).get("content") or "").strip()
    return text, reply


# registers a cloud model in the local daemon, a manifest of a few kb
def pull_cloud_model(name):
    console.show_detail(f"Asking the local Ollama to pull '{name}'…")
    answer = requests.post(f"{config.OLLAMA_HOST}/api/pull",
                           json={"model": name, "stream": False}, timeout=300)
    answer.raise_for_status()


# sends the chat to wherever the model lives, a cloud model is tried
# again when the service is busy or limits the rate, and is pulled
# into the local daemon when it goes through it and is not known yet
def post_chat(name, payload):
    cloud = is_cloud_model(name)
    if cloud:
        attempts = max(config.OLLAMA_CLOUD_RETRIES, 0) + 1
    else:
        attempts = 1
    pulled = False
    attempt = 0

    while True:
        host, headers, asked, timeout = choose_route(name)
        body = dict(payload, model=asked)

        # a lost connection is tried again
        try:
            answer = requests.post(f"{host}/api/chat", json=body, headers=headers,
                                   timeout=timeout)
        except (requests.ConnectionError, requests.Timeout) as error:
            attempt += 1
            if attempt >= attempts:
                raise
            wait_before_retry(name, attempt, f"{type(error).__name__}")
            continue

        # the daemon does not know the cloud model yet
        if (cloud and answer.status_code == 404 and not pulled
                and host == config.OLLAMA_HOST):
            pulled = True
            pull_cloud_model(name)
            continue

        # no key and no sign in
        if answer.status_code == 401 and cloud:
            raise RuntimeError(
                f"Ollama Cloud refused '{name}' (401): set OLLAMA_API_KEY in .env, or run "
                "`ollama signin` so the local daemon can reach the cloud.")

        # busy service
        if answer.status_code in RETRY_STATUSES and attempt + 1 < attempts:
            attempt += 1
            wait_before_retry(name, attempt, f"HTTP {answer.status_code}",
                              answer.headers.get("Retry-After"))
            continue

        if answer.status_code >= 400:
            detail = (answer.text or "").strip()[:300]
            raise requests.HTTPError(
                f"{answer.status_code} from {host} for '{name}': {detail}", response=answer)

        return answer.json()


# waits the time the service asked for, otherwise a time that
# doubles at each attempt, up to two minutes
def wait_before_retry(name, attempt, reason, retry_after=None):
    try:
        pause = float(retry_after)
    except (TypeError, ValueError):
        pause = min(5 * 2 ** (attempt - 1), 120)
    console.show_warning(f"'{name}' did not answer ({reason}); trying again in "
                         f"{pause:.0f} s (attempt {attempt + 1}).")
    time.sleep(pause)


# explains why the answer was cut and what to change
def describe_truncation(reply, window, max_tokens):
    prompt_tokens = reply.get("prompt_eval_count") or 0
    generated = reply.get("eval_count") or 0

    # the limit of tokens of the answer
    if max_tokens > 0 and generated >= max_tokens:
        return (f"generation hit the OLLAMA_NUM_PREDICT ceiling ({max_tokens}). Use "
                "OLLAMA_NUM_PREDICT=-1 to let the model decide when to stop")

    # the fixed window
    if config.CONTEXT_SIZE > 0:
        return (f"the context ran out — prompt ({prompt_tokens}) + generation ({generated}) "
                f"filled the fixed window of {window}. Raise OLLAMA_NUM_CTX, or leave it empty "
                "so the window is sized and grown automatically")

    # the largest window possible
    if config.CONTEXT_LIMIT > 0:
        source = "pinned in OLLAMA_CTX_MAX"
    else:
        source = "of the model itself"

    return (f"the context ran out — prompt ({prompt_tokens}) + generation ({generated}) filled "
            f"the {window}-token window, already the ceiling {source}. Use a model with a "
            "larger context or shorten the prompt")


# sends the prompt and returns the answer, when the answer is cut by
# the window it is sent again with a bigger one, up to the ceiling
def ask_ollama(prompt, max_tokens=None):
    name = announce_model()
    random.seed(config.SEED)

    ceiling = read_context_ceiling(name)
    margin = config.CONTEXT_MARGIN

    while True:
        window = choose_window(prompt, margin, ceiling)
        text, reply = send_chat_request(prompt, window, max_tokens=max_tokens, name=name)
        if text:
            return text

        # an empty answer that was not cut is returned as it is
        thinking = (reply.get("message", {}).get("thinking") or "").strip()
        if not thinking and reply.get("done_reason") != "length":
            return text

        limit = max_tokens or config.MAX_ANSWER_TOKENS
        generated = reply.get("eval_count") or 0
        hit_token_ceiling = limit > 0 and generated >= limit

        # grows the window and sends again
        if not hit_token_ceiling and config.CONTEXT_SIZE <= 0 and window < ceiling:
            if margin > 0:
                margin = margin * 2
            grown = choose_window(prompt, margin, ceiling)
            if grown > window:
                console.show_detail(
                    f"The answer filled the {window}-token window ({generated} tokens); "
                    f"reissuing with {grown}."
                )
                continue

        raise TruncatedAnswer(
            f"'{name}' finished with no answer (done_reason={reply.get('done_reason')}, "
            f"{generated} tokens generated, {len(thinking)} characters of reasoning): "
            f"{describe_truncation(reply, window, limit)}."
        )


# reads "12.2B" as 12.2, or None
def read_parameter_billions(reported):
    text = (reported or "").strip().upper().rstrip("B")
    try:
        return float(text)
    except ValueError:
        return None


# checks if the model is bigger than the limit of the settings
def is_heavy(billions):
    if config.OLLAMA_MAX_PARAMETERS <= 0 or billions is None:
        return False
    return int(billions) > config.OLLAMA_MAX_PARAMETERS


# sort key of the models by name
def name_of_entry(entry):
    return entry["name"]


# lists the local models and returns them with the error, if any
def list_installed_models():
    try:
        answer = requests.get(f"{config.OLLAMA_HOST}/api/tags", timeout=5)
        answer.raise_for_status()
    except Exception as error:
        return [], str(error)

    models = []
    for entry in answer.json().get("models", []):
        if "name" not in entry:
            continue

        # cloud models pulled into the daemon come from list_cloud_models
        if is_cloud_model(entry["name"]) or entry.get("remote_host"):
            continue

        size = read_parameter_billions((entry.get("details") or {}).get("parameter_size"))
        models.append({"name": entry["name"], "size": size, "heavy": is_heavy(size),
                       "cloud": False})

    models.sort(key=name_of_entry)
    return models, None


# lists the models ollama.com serves, named the way the local daemon
# names them, the list is kept for a few minutes
def list_cloud_models(refresh=False):
    if not config.OLLAMA_CLOUD_MODELS:
        return [], None

    # uses the list kept in memory
    now = time.time()
    if not refresh and now - cloud_listing["at"] < CLOUD_LIST_SECONDS and cloud_listing["models"]:
        return cloud_listing["models"], cloud_listing["error"]

    try:
        answer = requests.get(f"{config.OLLAMA_CLOUD_HOST}/api/tags",
                              headers=build_cloud_headers(), timeout=8)
        answer.raise_for_status()
        entries = answer.json().get("models", [])
    except Exception as error:
        cloud_listing.update(at=now, error=str(error))
        return cloud_listing["models"], str(error)

    # keeps only the models that write text
    models = []
    for entry in entries:
        remote = entry.get("name")
        capabilities = entry.get("capabilities")
        if not remote or (capabilities and "completion" not in capabilities):
            continue
        models.append({"name": build_cloud_name(remote), "size": None, "heavy": False,
                       "cloud": True})

    models.sort(key=name_of_entry)
    cloud_listing.update(at=now, models=models, error=None)
    return models, None


# lists the local models first and then the cloud ones, the errors
# come apart so a dead daemon and an unreachable ollama.com read differently
def list_available_models(refresh=False):
    local, error = list_installed_models()
    cloud, cloud_error = list_cloud_models(refresh)
    return local + cloud, error, cloud_error


# returns the models ollama has loaded, with an empty list when it fails
def list_loaded_entries():
    try:
        answer = requests.get(f"{config.OLLAMA_HOST}/api/ps", timeout=5)
        answer.raise_for_status()

        entries = []
        for entry in answer.json().get("models", []):
            if entry.get("name"):
                entries.append(entry)
        return entries
    except Exception:
        return []


# returns the first loaded model, or None
def read_loaded_model():
    running = list_loaded_entries()
    if running:
        return running[0]["name"]
    return None


# unloads one model, raising the error when it fails
def unload_model(name):
    answer = send_unload_request(name, 60)
    answer.raise_for_status()


# unloads every loaded model and returns the freed ones and the problems
def free_ollama_memory():
    resident = list_loaded_entries()
    freed = []
    trouble = []

    for entry in resident:
        name = entry["name"]
        try:
            unload_model(name)
            freed.append(name)
        except Exception as error:
            trouble.append(f"{name}: {error}")

    return freed, trouble
