import os
import shutil
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from tqdm.auto import tqdm

DEFAULT_MODELS_DIR = "/content/models" if os.path.exists("/content") else os.path.abspath("./models")
DEFAULT_CACHE_DIR = "/content/hf_cache_yue2" if os.path.exists("/content") else os.path.abspath("./hf_cache_yue2")

DEFAULT_ASSETS = {
    "yue2_wheel": {
        "repo_id": "m-a-p/YuE2-3B",
        "filename": "yue2_infer-0.1.5-py3-none-any.whl",
        "type": "file",
        "subdir": "wheels",
    },
    "yue2": {
        "repo_id": "m-a-p/YuE2-3B",
        "type": "snapshot",
        "subdir": "YuE2-3B",
    },
    "sheetsage2": {
        "repo_id": "m-a-p/SheetSage2",
        "type": "snapshot",
        "subdir": "SheetSage2",
    },
    "lora_metal": {
        "repo_id": "ntc-ai/yue2-particle-sliders",
        "filename": "metal_v2_distilled_rank8_comfyui.safetensors",
        "type": "file",
        "subdir": "loras",
    },
    "lora_v9": {
        "repo_id": "Mothersuperior/yue2-mothersuperior-realaudio-tokenizer-v4",
        "filename": "nar_lora_joint_v9_comfyui.safetensors",
        "type": "file",
        "subdir": "loras",
    },
    "industrial_ar": {
        "repo_id": "monsterovich/yue2-industrial-rock-lora",
        "filename": "adapter-ar-179/adapter_model.safetensors",
        "local_name": "industrial_rock_ar_179.safetensors",
        "type": "file",
        "subdir": "loras",
    },
    "industrial_nar": {
        "repo_id": "monsterovich/yue2-industrial-rock-lora",
        "filename": "adapter-nar-179-v2/adapter_model.safetensors",
        "local_name": "industrial_rock_nar_179_v2.safetensors",
        "type": "file",
        "subdir": "loras",
    },
}


def download_asset(
    repo_id: str,
    filename: str,
    target_dir: str,
    cache_dir: str = DEFAULT_CACHE_DIR,
    local_name: str | None = None,
    on_progress=None,
) -> str:
    """Download a single file from Hugging Face Hub and link/copy it into target_dir."""
    os.makedirs(target_dir, exist_ok=True)
    os.makedirs(cache_dir, exist_ok=True)
    dst_name = local_name or os.path.basename(filename)
    dst_path = os.path.join(target_dir, dst_name)

    if os.path.exists(dst_path) and os.path.getsize(dst_path) > 0:
        if on_progress:
            on_progress(1.0, f"Cache siap: {dst_name}")
        return dst_path

    if on_progress:
        on_progress(0.2, f"Mengunduh {dst_name}...")

    downloaded = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        local_dir=cache_dir,
    )

    if os.path.abspath(downloaded) != os.path.abspath(dst_path):
        if os.path.exists(dst_path) or os.path.islink(dst_path):
            os.remove(dst_path)
        try:
            os.symlink(downloaded, dst_path)
        except OSError:
            shutil.copy2(downloaded, dst_path)

    if on_progress:
        on_progress(1.0, f"Selesai: {dst_name}")
    return dst_path


def download_snapshot(
    repo_id: str,
    target_dir: str,
    hf_token: str | None = None,
    on_progress=None,
) -> str:
    """Download a full Hugging Face model repository snapshot into target_dir."""
    os.makedirs(target_dir, exist_ok=True)
    if on_progress:
        on_progress(0.2, f"Mengunduh repo {repo_id}...")

    path = snapshot_download(
        repo_id=repo_id,
        local_dir=target_dir,
        token=hf_token or os.environ.get("HF_TOKEN"),
    )

    if on_progress:
        on_progress(1.0, f"Selesai: {repo_id}")
    return path


def download_bundle(
    models_dir: str = DEFAULT_MODELS_DIR,
    selected_keys: list[str] | None = None,
    hf_token: str | None = None,
    cell_bar: bool = True,
    on_step=None,
) -> dict[str, str]:
    """Download selected YuE2, SheetSage2, wheel, and LoRA assets."""
    if hf_token:
        os.environ["HF_TOKEN"] = hf_token

    keys = selected_keys or ["yue2_wheel", "yue2", "sheetsage2", "lora_metal", "lora_v9", "industrial_ar", "industrial_nar"]
    results = {}
    api = HfApi(token=hf_token or os.environ.get("HF_TOKEN"))

    iterator = tqdm(keys, desc="Download Assets", disable=not cell_bar)
    total = max(1, len(keys))

    for idx, key in enumerate(iterator, start=1):
        if key not in DEFAULT_ASSETS:
            raise KeyError(f"Asset key '{key}' tidak dikenal. Pilihan: {list(DEFAULT_ASSETS.keys())}")

        spec = DEFAULT_ASSETS[key]
        target_dir = os.path.join(models_dir, spec["subdir"])

        if spec.get("type") == "snapshot":
            iterator.set_postfix_str(f"repo:{spec['repo_id']}")
            if on_step:
                on_step((idx - 0.5) / total, f"Downloading {spec['repo_id']}...")
            path = download_snapshot(
                repo_id=spec["repo_id"],
                target_dir=target_dir,
                hf_token=hf_token,
            )
            results[key] = path
            if on_step:
                on_step(idx / total, f"Selesai: {spec['repo_id']}")
            continue

        local_name = spec.get("local_name") or os.path.basename(spec["filename"])
        dst_path = os.path.join(target_dir, local_name)
        if os.path.exists(dst_path) and os.path.getsize(dst_path) > 0:
            results[key] = dst_path
            iterator.set_postfix_str(f"cache:{local_name}")
            if on_step:
                on_step(idx / total, f"Cache siap: {local_name}")
            continue

        filename = spec["filename"]
        try:
            files = api.list_repo_files(repo_id=spec["repo_id"])
            if filename not in files:
                folder_prefix = os.path.dirname(filename)
                base_name = os.path.basename(filename)
                stem = base_name.replace(".safetensors", "").replace(".whl", "")
                cand = None
                if folder_prefix:
                    cand = next(
                        (f for f in files if f.startswith(folder_prefix + "/") and f.endswith(".safetensors")),
                        None,
                    )
                if not cand:
                    cand = next((f for f in files if os.path.basename(f) == base_name), None)
                if not cand:
                    cand = next((f for f in files if stem in f), None)
                if not cand and "metal" in stem:
                    cand = next(
                        (f for f in files if "metal" in f.lower() and "distilled" in f.lower() and f.endswith(".safetensors")),
                        None,
                    )
                if cand:
                    filename = cand
        except Exception:
            pass

        iterator.set_postfix_str(f"dl:{os.path.basename(filename)}")
        if on_step:
            on_step((idx - 0.5) / total, f"Downloading {os.path.basename(filename)}...")

        path = download_asset(
            repo_id=spec["repo_id"],
            filename=filename,
            target_dir=target_dir,
            local_name=local_name,
        )
        results[key] = path
        if on_step:
            on_step(idx / total, f"Selesai: {os.path.basename(path)}")

    return results
