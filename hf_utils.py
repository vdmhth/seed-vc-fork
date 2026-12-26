import os
from huggingface_hub import hf_hub_download


def local_asset(repo_id, filename=None):
    """Path of a file (or the whole repo folder) under $SEEDVC_ASSETS/<repo_id>, or None.

    Set SEEDVC_ASSETS to run without internet from plain files instead of a hub cache."""
    root = os.environ.get("SEEDVC_ASSETS")
    if not root:
        return None
    path = os.path.join(root, *repo_id.split("/"), *(filename.split("/") if filename else ()))
    if not os.path.exists(path):
        raise FileNotFoundError(f"SEEDVC_ASSETS is set but {path} does not exist")
    return path


def model_name_or_dir(repo_id):
    """For from_pretrained(): the local folder when SEEDVC_ASSETS is set, else the hub name."""
    return local_asset(repo_id) or repo_id


def _fetch(repo_id, filename):
    return local_asset(repo_id, filename) or hf_hub_download(
        repo_id=repo_id, filename=filename, cache_dir="./checkpoints")


def load_custom_model_from_hf(repo_id, model_filename="pytorch_model.bin", config_filename=None):
    if not os.environ.get("SEEDVC_ASSETS"):
        os.makedirs("./checkpoints", exist_ok=True)
    model_path = _fetch(repo_id, model_filename)
    if config_filename is None:
        return model_path
    return model_path, _fetch(repo_id, config_filename)
