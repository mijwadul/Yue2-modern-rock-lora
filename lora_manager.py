import os
from safetensors import safe_open


def scan_loras(lora_dir: str) -> list[str]:
    if not os.path.exists(lora_dir):
        return []
    found = []
    for root, _, files in os.walk(lora_dir):
        for fn in files:
            if fn.endswith(".safetensors"):
                found.append(os.path.relpath(os.path.join(root, fn), lora_dir))
    return sorted(set(found))


def audit_lora_keys(lora_path: str) -> dict:
    if not os.path.exists(lora_path):
        return {"exists": False, "total": 0, "prefixes": [], "nar_skipped_hint": False, "sample": []}

    with safe_open(lora_path, framework="pt", device="cpu") as f:
        keys = list(f.keys())

    prefixes = sorted({k.split(".")[0] for k in keys})
    nar_hint = any(("nar_self_attn" in k or "nar_mlp" in k or "vae2llm" in k) for k in keys)
    return {
        "exists": True,
        "total": len(keys),
        "prefixes": prefixes,
        "nar_skipped_hint": nar_hint,
        "sample": keys[:8],
    }


def resolve_lora_chain(
    lora_dir: str,
    lora1_name: str | None,
    lora1_model_str: float,
    lora1_clip_str: float,
    lora2_name: str | None,
    lora2_model_str: float,
    lora2_clip_str: float,
) -> dict:
    chain = []
    warnings = []

    for slot, name, m_str, c_str in [
        ("lora1", lora1_name, float(lora1_model_str), float(lora1_clip_str)),
        ("lora2", lora2_name, float(lora2_model_str), float(lora2_clip_str)),
    ]:
        if not name or name == "None" or (m_str == 0.0 and c_str == 0.0):
            continue
        path = os.path.join(lora_dir, name)
        audit = audit_lora_keys(path)
        chain.append({"slot": slot, "name": name, "path": path, "model": m_str, "clip": c_str, "audit": audit})
        if not audit["exists"]:
            warnings.append(f"⚠️ {slot}: file '{name}' tidak ditemukan.")
        elif audit["nar_skipped_hint"]:
            warnings.append(f"⚠️ {slot} ({name}): terdeteksi key NAR/VAE rawan 'lora key not loaded' di ComfyUI.")

    total_model = sum(item["model"] for item in chain)
    if total_model > 1.05:
        warnings.append(f"⚠️ Total bobot MODEL={total_model:.2f} (>1.05), rawan muddy/clipping.")

    return {"chain": chain, "warnings": warnings}
