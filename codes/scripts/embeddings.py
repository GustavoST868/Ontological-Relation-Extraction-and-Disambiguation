# used libraries
import os

import config
import console
import local_models


# fields of a relation compared by the embeddings
COMPARED_FIELDS = ("description", "definition")

# the batch never gets smaller than this
SMALLEST_BATCH_SIZE = 1

encoder = None
encoder_device = None


# chooses the device of the encoder only once
def choose_encoder_device():
    global encoder_device
    if encoder_device is None:
        encoder_device = local_models.choose_device(
            config.EMBEDDING_DEVICE, "EMBEDDING_DEVICE", "embeddings", "embeddings-cpu")
    return encoder_device


# uses the batch of the settings, otherwise a bigger
# one on the gpu and a smaller one on the cpu
def choose_batch_size():
    if config.EMBEDDING_BATCH_SIZE > 0:
        return config.EMBEDDING_BATCH_SIZE
    if choose_encoder_device().startswith("cuda"):
        return 64
    return 16


# loads the embedding model only once
def load_encoder():
    global encoder
    if encoder is not None:
        return encoder

    from sentence_transformers import SentenceTransformer

    name = config.EMBEDDING_MODEL
    where = choose_encoder_device()
    arguments = {"device": where}

    # a name that is not a folder comes from the cache,
    # I only go to the internet when it is not there
    if not os.path.isdir(name):
        config.MODEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        arguments["cache_folder"] = str(config.MODEL_CACHE_DIR)
        if local_models.is_model_downloaded(name):
            arguments["local_files_only"] = True
        else:
            console.show_info(f"Downloading the embedding model '{name}'…")

    encoder = SentenceTransformer(name, **arguments)
    console.show_detail(f"Embedding model '{name}' ready on '{where}'.")
    return encoder


# removes the encoder from memory and from the gpu
def unload_encoder():
    global encoder
    if encoder is None:
        return

    import gc

    del encoder
    encoder = None
    gc.collect()
    local_models.empty_gpu_cache()

    console.show_detail("Embedding model unloaded from memory.")


# checks if the error came from a full gpu
def is_out_of_memory(error):
    if error.__class__.__name__ == "OutOfMemoryError":
        return True
    return "out of memory" in str(error).lower()


# keeps the encoder on the cpu for the rest of the run
# something outside this process owns the vram, trying
# the gpu again would only fail again, and the cpu is
# slow but never stops the run
def fall_back_to_cpu():
    global encoder_device

    unload_encoder()
    encoder_device = "cpu"
    local_models.empty_gpu_cache()


# turns the texts into normalized vectors, making the batch
# smaller and then moving to the cpu when the gpu gets full
def encode_texts(texts, prefix=""):
    import numpy

    # adds the prefix to each text
    if prefix:
        prefixed = []
        for text in texts:
            prefixed.append(prefix + text)
        texts = prefixed

    batch_size = choose_batch_size()

    # loop until the encoding works
    while True:
        model = load_encoder()
        try:
            vectors = model.encode(
                texts,
                batch_size=batch_size,
                show_progress_bar=False,
                normalize_embeddings=True,
            )
            break
        except Exception as error:
            if not is_out_of_memory(error):
                raise

            # tries again with a batch four times smaller
            if batch_size > SMALLEST_BATCH_SIZE:
                batch_size = max(SMALLEST_BATCH_SIZE, batch_size // 4)
                console.show_warning(
                    f"The GPU ran out of memory while embedding; retrying in batches of "
                    f"{batch_size}.")
                unload_encoder()
                local_models.empty_gpu_cache()
                continue

            # not even one text fits, moves to the cpu
            if choose_encoder_device().startswith("cuda"):
                console.show_warning(
                    "The GPU ran out of memory while embedding even one text at a time; "
                    "the embedding model will run on the CPU for the rest of this run.")
                fall_back_to_cpu()
                batch_size = choose_batch_size()
                continue

            raise

    return numpy.asarray(vectors, dtype=numpy.float32)


# encodes the texts that will be searched
def encode_documents(texts):
    return encode_texts(texts)


# encodes the questions, with the prefix the model expects
def encode_queries(texts):
    return encode_texts(texts, prefix=config.EMBEDDING_QUERY_PREFIX)


# joins the compared fields of a relation in one text
def build_relation_text(relation):
    parts = []
    for field in COMPARED_FIELDS:
        value = relation.get(field, "")
        if value and value.strip():
            parts.append(value.strip())
    return " ".join(parts)


# builds the cosine similarity between every pair of relations
# the vectors are normalized, so the product is the cosine
def build_similarity_matrix(relations):
    texts = []
    for relation in relations:
        texts.append(build_relation_text(relation))

    vectors = encode_documents(texts)
    return vectors @ vectors.T
