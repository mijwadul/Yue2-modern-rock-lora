import os
import re
from safetensors import safe_open


def scan_loras(lora_dir: str) -> list[str]:
    """Return sorted relative paths of .safetensors LoRA files in lora_dir."""
    if not os.path.exists(lora_dir):
        return []
    found = []
    for root, _, files in os.walk(lora_dir):
        for fn in files:
            if fn.endswith(".safetensors"):
                found.append(os.path.relpath(os.path.join(root, fn), lora_dir))
    return sorted(set(found))


def audit_lora_keys(lora_path: str) -> dict:
    """Inspect keys inside a LoRA safetensors file."""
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


def _collect_torch_modules(root_obj) -> dict[str, object]:
    """Collect all named PyTorch submodules from a pipeline or nn.Module."""
    import torch.nn as nn

    modules = {}
    visited = set()

    def _visit(obj, prefix: str = "", depth: int = 0):
        if depth > 4:
            return
        obj_id = id(obj)
        if obj_id in visited:
            return
        visited.add(obj_id)

        if isinstance(obj, nn.Module):
            for name, mod in obj.named_modules():
                if hasattr(mod, "weight") and mod.weight is not None:
                    full_name = f"{prefix}.{name}".strip(".") if prefix else name
                    modules[full_name] = mod
            return

        if isinstance(obj, dict):
            for k, v in obj.items():
                if isinstance(k, str):
                    _visit(v, f"{prefix}.{k}".strip(".") if prefix else k, depth + 1)
            return

        if isinstance(obj, (list, tuple)):
            for i, v in enumerate(obj):
                _visit(v, f"{prefix}.{i}".strip(".") if prefix else str(i), depth + 1)
            return

        for attr in dir(obj):
            if attr.startswith("__"):
                continue
            try:
                val = getattr(obj, attr)
            except Exception:
                continue
            if callable(val) and not isinstance(val, nn.Module):
                continue
            _visit(val, f"{prefix}.{attr}".strip(".") if prefix else attr, depth + 1)

    _visit(root_obj)
    return modules


def _normalize_lora_key(raw_base: str) -> str:
    """Normalize ComfyUI/Kohya/PEFT LoRA base key for module suffix matching."""
    cleaned = raw_base
    for prefix in (
        "base_model.model.",
        "text_encoders.",
        "text_encoder.",
        "diffusion_model.",
        "model.",
        "transformer.",
        "lora_unet_",
        "lora_te_",
    ):
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix) :]
    return cleaned.lstrip(".")


def _build_module_lookup(modules: dict[str, object]) -> dict[str, list[tuple[str, object]]]:
    """Index modules by exact name and normalized underscore/dot variants."""
    exact = {}
    for full_name, mod in modules.items():
        exact[full_name] = mod
        exact[full_name.replace(".", "_")] = mod
    return exact


def _find_target_module(base_key: str, modules: dict[str, object], lookup: dict[str, object]):
    norm = _normalize_lora_key(base_key)
    if norm in lookup:
        return lookup[norm]

    norm_dots = norm.replace("_", ".")
    if norm_dots in lookup:
        return lookup[norm_dots]

    # Suffix match against full module names
    candidates = [
        mod
        for full_name, mod in modules.items()
        if full_name == norm
        or full_name.endswith(f".{norm}")
        or full_name.replace(".", "_") == norm
        or full_name.replace(".", "_").endswith(f"_{norm}")
    ]
    return candidates[0] if len(candidates) == 1 else None


def _resolve_split_targets(base_key: str, modules: dict[str, object], lookup: dict[str, object]):
    """Resolve fused ComfyUI keys (qkv_proj, gate_up_proj) to split PyTorch submodules."""
    norm = _normalize_lora_key(base_key)
    for fused_suffix, split_suffixes in (
        ("qkv_proj", ("q_proj", "k_proj", "v_proj")),
        ("gate_up_proj", ("gate_proj", "up_proj")),
    ):
        if norm.endswith(f".{fused_suffix}") or norm.endswith(f"_{fused_suffix}"):
            prefix = norm[: -len(fused_suffix)]
            targets = []
            for s in split_suffixes:
                t = _find_target_module(prefix + s, modules, lookup)
                if t is None or not hasattr(t, "weight") or t.weight is None:
                    return None
                targets.append(t)
            return targets
    return None


def apply_lora_to_pipeline(pipe, lora_path: str, strength: float = 1.0) -> tuple[list[tuple[object, object]], dict]:
    """Patch matching PyTorch Linear/Conv modules in pipe with a LoRA safetensors file."""
    import torch

    if not lora_path or not os.path.exists(lora_path) or float(strength) == 0.0:
        return [], {"matched": 0, "skipped": 0, "total_pairs": 0}

    tensors = {}
    with safe_open(lora_path, framework="pt", device="cpu") as f:
        for k in f.keys():
            tensors[k] = f.get_tensor(k)

    pairs: dict[str, dict[str, object]] = {}
    for key, tensor in tensors.items():
        m = re.match(r"^(.*)\.(lora_down|lora_up|lora_A|lora_B|alpha)(?:\.weight)?$", key)
        if not m:
            continue
        base, kind = m.group(1), m.group(2)
        entry = pairs.setdefault(base, {})
        if kind in ("lora_down", "lora_A"):
            entry["down"] = tensor
        elif kind in ("lora_up", "lora_B"):
            entry["up"] = tensor
        elif kind == "alpha":
            entry["alpha"] = float(tensor.item()) if tensor.numel() == 1 else float(tensor.mean().item())

    modules = _collect_torch_modules(pipe)
    lookup = _build_module_lookup(modules)

    patches = []
    matched = 0
    skipped = 0

    with torch.no_grad():
        for base_key, pair in pairs.items():
            if "down" not in pair or "up" not in pair:
                skipped += 1
                continue

            mod = _find_target_module(base_key, modules, lookup)
            split_mods = None if mod is not None else _resolve_split_targets(base_key, modules, lookup)
            if mod is None and split_mods is None:
                skipped += 1
                continue

            down = pair["down"]
            up = pair["up"]
            rank = down.shape[0]
            alpha = pair.get("alpha", float(rank))
            scale = (alpha / max(1, rank)) * float(strength)

            ref_w = mod.weight.data if mod is not None else split_mods[0].weight.data
            down_t = down.to(device=ref_w.device, dtype=torch.float32)
            up_t = up.to(device=ref_w.device, dtype=torch.float32)

            if down_t.ndim == 2 and up_t.ndim == 2:
                delta = (up_t @ down_t) * scale
            elif down_t.ndim == 4 and up_t.ndim == 4:
                delta = torch.einsum("oi...,ij...->oj...", up_t, down_t) * scale
            else:
                delta = torch.matmul(up_t.reshape(up_t.shape[0], -1), down_t.reshape(down_t.shape[0], -1)) * scale

            if mod is not None:
                w = mod.weight.data
                if delta.shape != w.shape:
                    skipped += 1
                    continue
                delta_cast = delta.to(dtype=w.dtype)
                w.add_(delta_cast)
                patches.append((mod, delta_cast))
                matched += 1
            else:
                total_out = sum(m.weight.data.shape[0] for m in split_mods)
                if delta.shape[0] != total_out or any(delta.shape[1:] != m.weight.data.shape[1:] for m in split_mods):
                    skipped += 1
                    continue
                offset = 0
                for sub_mod in split_mods:
                    w = sub_mod.weight.data
                    out_dim = w.shape[0]
                    sub_delta = delta[offset : offset + out_dim].to(device=w.device, dtype=w.dtype)
                    w.add_(sub_delta)
                    patches.append((sub_mod, sub_delta))
                    offset += out_dim
                matched += 1

    debug_sample = ""
    if matched == 0:
        lora_sample = [_normalize_lora_key(k) for k in list(pairs.keys())[:3]]
        mod_sample = list(modules.keys())[:5]
        pipe_attrs = [a for a in dir(pipe) if not a.startswith("__")][:20]
        debug_sample = f"modules={len(modules)} pipe_attrs={pipe_attrs} sample_mods={mod_sample} sample_lora={lora_sample}"

    return patches, {"matched": matched, "skipped": skipped, "total_pairs": len(pairs), "debug_sample": debug_sample}


def restore_lora_patches(patches: list[tuple[object, object]]) -> None:
    """Revert previously applied LoRA weight deltas in-place."""
    import torch

    if not patches:
        return
    with torch.no_grad():
        for mod, delta in patches:
            if hasattr(mod, "weight") and mod.weight is not None:
                mod.weight.data.sub_(delta.to(device=mod.weight.device, dtype=mod.weight.dtype))
