import os
import shutil
from huggingface_hub import hf_hub_download, HfApi
from tqdm.auto import tqdm

DEFAULT_ASSETS = {
    "ckpt": {
        "repo_id": "Mothersuperior/yue2-3b-bf16",  # sesuaikan jika pakai mirror/repo lokal
        "filename": "yue2_3b_bf16.safetensors",
        "subdir": "models/checkpoints",
    },
    "encoder": {
        "repo_id": "Mothersuperior/sheetsage2-bf16",  # sesuaikan jika pakai repo lokal
        "filename": "sheetsage2_bf16.safetensors",
        "subdir": "models/audio_encoders",
    },
    "lora_v9": {
        "repo_id": "Mothersuperior/yue2-mothersuperior-realaudio-tokenizer-v4",
        "filename": "nar_lora_joint_v9_comfyui.safetensors",
        "subdir": "models/loras",
    },
    "lora_v4": {
        "repo_id": "Mothersuperior/yue2-mothersuperior-realaudio-tokenizer-v4",
        "filename": "nar_lora_joint_v4_comfyui.safetensors",
        "subdir": "models/loras",
    },
}


def download_asset(
    repo_id: str,
    filename: str,
    target_dir: str,
    cache_dir: str = "/content/hf_cache_yue2",
    local_name: str | None = None,
    on_progress=None,
) -> str:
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


def download_bundle(
    comfy_dir: str = "/content/ComfyUI",
    selected_keys: list[str] | None = None,
    hf_token: str | None = None,
    cell_bar: bool = True,
    on_step=None,
) -> dict[str, str]:
    if hf_token:
        os.environ["HF_TOKEN"] = hf_token

    keys = selected_keys or ["lora_v9"]
    results = {}
    api = HfApi(token=hf_token or os.environ.get("HF_TOKEN"))

    iterator = tqdm(keys, desc="Download Assets", disable=not cell_bar)
    total = max(1, len(keys))

    for idx, key in enumerate(iterator, start=1):
        spec = DEFAULT_ASSETS[key]
        target_dir = os.path.join(comfy_dir, spec["subdir"])
        dst_path = os.path.join(target_dir, os.path.basename(spec["filename"]))

        if os.path.exists(dst_path) and os.path.getsize(dst_path) > 0:
            results[key] = dst_path
            iterator.set_postfix_str(f"cache:{os.path.basename(dst_path)}")
            if on_step:
                on_step(idx / total, f"Cache siap: {os.path.basename(dst_path)}")
            continue

        # Cari file yang cocok jika repo punya beberapa varian
        filename = spec["filename"]
        try:
            files = api.list_repo_files(repo_id=spec["repo_id"])
            if filename not in files:
                stem = filename.replace(".safetensors", "")
                cand = next((f for f in files if stem in f and f.endswith(".safetensors")), None)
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
            local_name=os.path.basename(spec["filename"]),
        )
        results[key] = path
        if on_step:
            on_step(idx / total, f"Selesai: {os.path.basename(path)}")

    return results
