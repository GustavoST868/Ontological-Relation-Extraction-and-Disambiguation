# used libraries
import ctypes
import gc
import os
import warnings
import embeddings
import language
import ollama
import rebel

# hides the progress bars and the warnings of hugging face
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

import config
import console


# checks if torch is installed and sees a cuda gpu
def has_cuda():
    try:
        import torch
    except ImportError:
        return False

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return torch.cuda.is_available()


# chooses cuda or cpu from the setting, falling
# back to the cpu when cuda was asked but is missing
def choose_device(setting_value, variable_name, label, once_key):
    wanted = (setting_value or "auto").strip().lower()
    cuda_available = has_cuda()

    # auto uses the gpu when there is one
    if wanted == "auto":
        if cuda_available:
            return "cuda"
        console.show_once(once_key, f"CUDA unavailable; {label} will run on the CPU.")
        return "cpu"

    # cuda was asked for but there is no gpu
    if wanted.startswith("cuda") and not cuda_available:
        console.show_warning(f"{variable_name}='{setting_value}' was asked for but CUDA is "
                             "unavailable; falling back to the CPU.")
        return "cpu"

    return wanted


# checks if the weights of a model are already in the cache
def is_model_downloaded(name):
    folder = config.MODEL_CACHE_DIR / ("models--" + name.replace("/", "--")) / "snapshots"
    if not folder.is_dir():
        return False

    # loop to look for a weight file in each snapshot
    for snapshot in folder.iterdir():
        if not snapshot.is_dir():
            continue
        for weight in snapshot.iterdir():
            if weight.suffix in (".safetensors", ".bin"):
                return True
    return False


# clears the vram cache of torch
def empty_gpu_cache():
    try:
        import torch
    except ImportError:
        return

    # I used try because a broken driver should not
    # stop the run only to clean the cache
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception as error:
        console.show_detail(f"Could not clear the torch VRAM cache: {error}")


# gives the free heap memory back to the system
def trim_heap():
    try:
        library = ctypes.CDLL("libc.so.6")
    except OSError:
        return

    # malloc_trim only exists in glibc
    try:
        library.malloc_trim(0)
    except (AttributeError, OSError):
        pass


# unloads one model without stopping when it fails
def release_one(label, unload_function):
    try:
        unload_function()
    except Exception as error:
        console.show_detail(f"Could not unload {label}: {error}")


# unloads every model and clears the gpu and the memory
def release_everything(reason=""):
    # unloads the models
    release_one("the language model", ollama.unload_model_in_use)
    release_one("the embedding model", embeddings.unload_encoder)
    release_one("REBEL", rebel.unload_rebel)
    release_one("the spaCy pipeline", language.unload_pipeline)

    # frees the memory
    gc.collect()
    empty_gpu_cache()
    trim_heap()

    if reason:
        console.show_detail(f"GPU and memory released ({reason}).")
    else:
        console.show_detail("GPU and memory released.")


# unloads the ollama models so the embeddings fit in the gpu
def free_gpu_for_embeddings():
    # the embeddings run on the cpu, nothing to free
    if not embeddings.choose_encoder_device().startswith("cuda"):
        return

    ollama.unload_every_loaded_model()
    gc.collect()
    empty_gpu_cache()
