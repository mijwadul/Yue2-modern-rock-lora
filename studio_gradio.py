import glob
import inspect
import os
import random
import re
import socket
import subprocess
import time
import gradio as gr

from downloader import DEFAULT_ASSETS, DEFAULT_MODELS_DIR, download_asset
from lora_manager import apply_lora_to_pipeline, restore_lora_patches, scan_loras
from stems_splitter import split_stems

MODELS_DIR = DEFAULT_MODELS_DIR
YUE2_DIR = os.path.join(MODELS_DIR, "YuE2-3B")
SHEETSAGE_DIR = os.path.join(MODELS_DIR, "SheetSage2")
LORA_DIR = os.path.join(MODELS_DIR, "loras")
OUTPUT_DIR = "/content/outputs" if os.path.exists("/content") else os.path.abspath("./outputs")
STEM_DIR = os.path.join(OUTPUT_DIR, "stems")
STARTUP_LORA_AUDIT: list[str] = []

DEFAULT_STYLE = (
    "live band studio recording, human male rock tenor vocal with natural breath and dynamic chest voice, "
    "high-gain tube-amplified distorted electric guitars, palm-muted heavy metal riffs, "
    "live acoustic metal drum kit with punchy snare and crisp cymbals, driving bass guitar, raw analog studio mix"
)

DEFAULT_LYRICS = """[verse]
Seperti bintang di langit
Begitu cinta kita

[chorus]
Patahkanlah sayapku
Saat aku mencoba"""

_YUE2_PIPE = None
_YUE2_LOW_VRAM = None
_YUE2_VAE = None
_SHEETSAGE_MODEL = None


def normalize_lyrics(text: str) -> str:
    cleaned = re.sub(r"\[([^\]]+)\]", lambda m: f"\n[{m.group(1).strip().lower()}]\n", text or "")
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


def _get_device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def _get_sheetsage():
    global _SHEETSAGE_MODEL
    if _SHEETSAGE_MODEL is not None:
        return _SHEETSAGE_MODEL

    from transformers import AutoModel

    src = SHEETSAGE_DIR if os.path.exists(os.path.join(SHEETSAGE_DIR, "config.json")) else "m-a-p/SheetSage2"
    _SHEETSAGE_MODEL = AutoModel.from_pretrained(src, trust_remote_code=True).eval().to(_get_device())
    return _SHEETSAGE_MODEL


def _get_yue2(low_vram: bool = False, vae_id: str = "Mothersuperior/YuE2-Vae-merge-0.666"):
    global _YUE2_PIPE, _YUE2_LOW_VRAM, _YUE2_VAE
    if _YUE2_PIPE is not None and _YUE2_LOW_VRAM == low_vram and _YUE2_VAE == vae_id:
        return _YUE2_PIPE

    from yue2 import YuE2Pipeline

    src = YUE2_DIR if os.path.exists(os.path.join(YUE2_DIR, "config.json")) else "m-a-p/YuE2-3B"
    kwargs = {"device": _get_device()}
    try:
        sig = inspect.signature(YuE2Pipeline.from_pretrained)
        if "low_vram" in sig.parameters:
            kwargs["low_vram"] = low_vram
        if "vae" in sig.parameters and vae_id:
            kwargs["vae"] = vae_id
    except Exception:
        pass

    _YUE2_PIPE = YuE2Pipeline.from_pretrained(src, **kwargs)
    if hasattr(_YUE2_PIPE, "__enter__"):
        try:
            _YUE2_PIPE.__enter__()
        except Exception:
            pass
    _YUE2_LOW_VRAM = low_vram
    _YUE2_VAE = vae_id
    return _YUE2_PIPE


def _resolve_lora_path(lora_choice: str, progress) -> str | None:
    if not lora_choice or lora_choice == "None":
        return None
    if lora_choice in DEFAULT_ASSETS:
        from downloader import download_bundle

        spec = DEFAULT_ASSETS[lora_choice]
        local_name = spec.get("local_name") or os.path.basename(spec["filename"])
        progress(0.12, desc=f"Memeriksa/mengunduh {local_name}...")
        res = download_bundle(
            models_dir=MODELS_DIR,
            selected_keys=[lora_choice],
            cell_bar=False,
        )
        return res.get(lora_choice)
    candidate = os.path.join(LORA_DIR, lora_choice)
    return candidate if os.path.exists(candidate) else None


def _build_pipe_kwargs(
    pipe,
    style: str,
    lyrics: str,
    cot: str,
    abc_text: str,
    seed: int,
    max_duration: int,
    steps: int,
    cfg_scale: float,
    temperature: float,
) -> dict:
    """Map UI parameters to only the keyword arguments accepted by YuE2Pipeline.__call__."""
    sig = inspect.signature(pipe.__call__)
    params = sig.parameters
    accepts_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())

    # YuE2Pipeline.__call__ often forwards **kwargs into SongRequest(**kwargs)
    song_req_params = None
    try:
        import sys
        import yue2  # noqa: F401

        for mod_name, mod in list(sys.modules.items()):
            if mod_name.startswith("yue2") and mod is not None and hasattr(mod, "SongRequest"):
                sr_cls = getattr(mod, "SongRequest")
                sr_sig = inspect.signature(sr_cls.__init__)
                sr_params = sr_sig.parameters
                if not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sr_params.values()):
                    song_req_params = set(sr_params.keys()) - {"self"}
                break
    except Exception:
        pass

    candidates = {
        "style": style,
        "lyrics": lyrics,
        "cot": cot,
        "seed": seed,
        "temperature": float(temperature),
    }
    if abc_text:
        candidates["abc"] = abc_text

    # Map common parameter aliases cleanly
    alias_groups = [
        (("max_duration", "duration", "seconds"), int(max_duration)),
        (("cfg_scale", "guidance_scale", "cfg"), float(cfg_scale)),
        (("steps", "num_inference_steps"), int(steps)),
    ]
    allowed = song_req_params if song_req_params is not None else (None if accepts_varkw else set(params.keys()))

    for keys, val in alias_groups:
        for k in keys:
            if allowed is None or k in allowed:
                candidates[k] = val
                break

    if allowed is None:
        return candidates
    return {k: v for k, v in candidates.items() if k in allowed}


def _make_mp3_preview(audio_path: str | None) -> str | None:
    """Create a lightweight 192k MP3 preview for fast Gradio browser playback."""
    if not audio_path or not os.path.exists(audio_path):
        return audio_path
    if audio_path.lower().endswith(".mp3"):
        return audio_path

    mp3_path = os.path.splitext(audio_path)[0] + "_preview.mp3"
    try:
        res = subprocess.run(
            ["ffmpeg", "-y", "-i", audio_path, "-vn", "-b:a", "192k", mp3_path],
            capture_output=True,
        )
        if res.returncode == 0 and os.path.exists(mp3_path) and os.path.getsize(mp3_path) > 0:
            return mp3_path
    except OSError:
        pass
    return audio_path


def generate_song(
    audio_path,
    vae_id,
    lora1_choice,
    lora1_strength,
    lora2_choice,
    lora2_strength,
    lyrics,
    style,
    abc_mode,
    abc_override,
    max_duration,
    steps,
    cfg_scale,
    temperature,
    seed,
    randomize_seed,
    low_vram,
    progress=gr.Progress(track_tqdm=True),
):
    import torch

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    logs = list(STARTUP_LORA_AUDIT)
    active_seed = random.randint(1, 2147483647) if randomize_seed else int(seed)
    run_tag = f"run_{active_seed}_{int(time.time())}"
    run_dir = os.path.join(OUTPUT_DIR, run_tag)
    os.makedirs(run_dir, exist_ok=True)

    abc_text = (abc_override or "").strip()
    if not abc_text and audio_path and os.path.exists(audio_path):
        progress(0.08, desc="Transkripsi audio referensi dengan SheetSage2...")
        try:
            ss_model = _get_sheetsage()
            ss_dir = os.path.join(run_dir, "sheetsage")
            ss_out = ss_model.transcribe(audio_path, output_dir=ss_dir)
            if isinstance(ss_out, dict):
                abc_text = (ss_out.get("abc") or "").strip()
            elif isinstance(ss_out, str):
                abc_text = ss_out.strip()
            if not abc_text:
                ss_abc_file = os.path.join(ss_dir, "score.abc")
                if os.path.exists(ss_abc_file):
                    with open(ss_abc_file, "r", encoding="utf-8", errors="replace") as f:
                        abc_text = f.read().strip()
            logs.append(f"✅ SheetSage2 ABC extracted ({len(abc_text)} chars)")
        except Exception as e:
            logs.append(f"⚠️ SheetSage2 gagal ({e}), lanjut tanpa ABC referensi.")

    selected_loras = []
    for slot_label, choice, strength in (
        ("LoRA 1 (Music)", lora1_choice, lora1_strength),
        ("LoRA 2 (Sound)", lora2_choice, lora2_strength),
    ):
        if choice != "None" and float(strength) > 0:
            path = _resolve_lora_path(choice, progress)
            if path:
                selected_loras.append((slot_label, path, float(strength)))

    progress(0.25, desc="Memuat YuE2Pipeline (native Python)...")
    pipe = _get_yue2(low_vram=bool(low_vram), vae_id=vae_id)

    if selected_loras and getattr(pipe, "_model", None) is None and hasattr(pipe, "_load_model"):
        progress(0.28, desc="Memuat bobot model YuE2 untuk LoRA...")
        pipe._load_model()

    patches = []
    for slot_label, lora_path, strength in selected_loras:
        progress(0.32, desc=f"Memasang {slot_label}: {os.path.basename(lora_path)}...")
        slot_patches, lora_info = apply_lora_to_pipeline(pipe, lora_path, strength)
        patches.extend(slot_patches)
        logs.append(
            f"{slot_label}: {os.path.basename(lora_path)} (strength={strength}, "
            f"matched={lora_info['matched']}/{lora_info['total_pairs']}, skipped={lora_info['skipped']})"
        )
        if lora_info["matched"] == 0 and lora_info.get("debug_sample"):
            logs.append(f"  ℹ️ Debug LoRA: {lora_info['debug_sample']}")

    progress(0.4, desc="Menjalankan inferensi YuE2 native...")
    t0 = time.time()
    torch.manual_seed(active_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(active_seed)

    try:
        pipe_kwargs = _build_pipe_kwargs(
            pipe=pipe,
            style=style,
            lyrics=normalize_lyrics(lyrics),
            cot=abc_mode,
            abc_text=abc_text,
            seed=active_seed,
            max_duration=max_duration,
            steps=steps,
            cfg_scale=cfg_scale,
            temperature=temperature,
        )
        if hasattr(pipe, "generation_config") and pipe.generation_config is not None:
            import dataclasses

            gen_cfg = pipe.generation_config
            sem = getattr(gen_cfg, "semantic", None)
            new_sem = sem
            if sem is not None:
                sem_keys = (
                    [f.name for f in dataclasses.fields(sem)]
                    if dataclasses.is_dataclass(sem)
                    else (list(vars(sem).keys()) if hasattr(sem, "__dict__") else [])
                )
                logs.append(f"⚙️ semantic fields: {sem_keys[:15]}")
                sem_updates = {}
                if "temperature" in sem_keys:
                    sem_updates["temperature"] = float(temperature)
                if "max_duration" in sem_keys:
                    sem_updates["max_duration"] = int(max_duration)
                elif "duration" in sem_keys:
                    sem_updates["duration"] = int(max_duration)
                elif "max_new_tokens" in sem_keys:
                    sem_updates["max_new_tokens"] = int(max_duration) * 25
                elif "max_tokens" in sem_keys:
                    sem_updates["max_tokens"] = int(max_duration) * 25

                if sem_updates:
                    if dataclasses.is_dataclass(sem):
                        new_sem = dataclasses.replace(sem, **sem_updates)
                    else:
                        for k, v in sem_updates.items():
                            setattr(sem, k, v)

            cfg_updates = {}
            if hasattr(gen_cfg, "ode_steps"):
                cfg_updates["ode_steps"] = int(steps)
            if new_sem is not sem:
                cfg_updates["semantic"] = new_sem

            if cfg_updates:
                try:
                    if dataclasses.is_dataclass(gen_cfg):
                        pipe.generation_config = dataclasses.replace(gen_cfg, **cfg_updates)
                    else:
                        for k, v in cfg_updates.items():
                            setattr(gen_cfg, k, v)
                except Exception as cfg_err:
                    logs.append(f"⚠️ generation_config read-only ({cfg_err})")
        logs.append(f"⚙️ Pipe kwargs terkirim: {sorted(pipe_kwargs.keys())}")
        song = pipe(**pipe_kwargs)
    except Exception as e:
        logs.append(f"❌ Inferensi gagal: {e}")
        yield None, None, abc_text, "\n".join(logs)
        return
    finally:
        restore_lora_patches(list(reversed(patches)))

    logs.append(f"✅ Render selesai ({round(time.time() - t0, 1)}s) | Seed: {active_seed}")

    progress(0.85, desc="Menyimpan hasil audio & skor...")
    if hasattr(song, "save_artifacts"):
        song.save_artifacts(run_dir)

    lossless_audio = None
    for ext in ("flac", "wav", "mp3"):
        matches = glob.glob(os.path.join(run_dir, "**", f"*.{ext}"), recursive=True)
        if matches:
            lossless_audio = matches[0]
            break

    player_audio = None
    if lossless_audio and os.path.exists(lossless_audio):
        size_mb = os.path.getsize(lossless_audio) / (1024 * 1024)
        logs.append(f"🎵 Audio lossless: {os.path.basename(lossless_audio)} ({size_mb:.2f} MB)")
        progress(0.92, desc="Membuat preview MP3 untuk player...")
        player_audio = _make_mp3_preview(lossless_audio)
        if player_audio and player_audio != lossless_audio:
            p_mb = os.path.getsize(player_audio) / (1024 * 1024)
            logs.append(f"🎧 Preview player: {os.path.basename(player_audio)} ({p_mb:.2f} MB)")
    else:
        found_files = os.listdir(run_dir) if os.path.exists(run_dir) else []
        logs.append(f"⚠️ File audio tidak ditemukan di {run_dir}. Isi folder: {found_files}")

    score_path = os.path.join(run_dir, "score.abc")
    if os.path.exists(score_path):
        with open(score_path, "r", encoding="utf-8", errors="replace") as f:
            abc_text = f.read()

    progress(1.0, desc="Selesai!")
    yield player_audio, lossless_audio, abc_text, "\n".join(logs)


def run_stem_split(lossless_path, preview_path, stem_engine, current_log="", progress=gr.Progress(track_tqdm=True)):
    """Optional post-generation stem splitting triggered separately from the UI."""
    logs = [current_log] if current_log else []
    audio_path = lossless_path if (lossless_path and os.path.exists(lossless_path)) else preview_path
    if not audio_path or not os.path.exists(audio_path):
        logs.append("⚠️ Generate lagu terlebih dahulu sebelum memisahkan stem.")
        return [], None, "\n".join(logs)

    progress(0.15, desc=f"Memisahkan stem ({stem_engine})...")
    tag = f"stems_{int(time.time())}"
    try:
        stems, stem_zip = split_stems(audio_path, STEM_DIR, tag, stem_engine)
        logs.append(f"✅ Stem split selesai ({stem_engine}): {len(stems)} file")
    except Exception as e:
        logs.append(f"❌ Stem split gagal: {e}")
        return [], None, "\n".join(logs)

    progress(1.0, desc="Stem siap!")
    return stems, stem_zip, "\n".join(logs)


def _on_audio_uploaded(audio_path):
    if audio_path and os.path.exists(audio_path):
        size_mb = os.path.getsize(audio_path) / (1024 * 1024)
        return f"✅ Audio referensi siap: `{os.path.basename(audio_path)}` ({size_mb:.2f} MB)"
    return "ℹ️ Belum ada audio referensi (opsional)."


def _on_audio_cleared():
    return "ℹ️ Audio referensi dihapus."


def find_free_port(start: int = 7860, end: int = 7900):
    for p in range(start, end):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            if s.connect_ex(("127.0.0.1", p)) != 0:
                return p
    return None


def launch_ui(share: bool = True, prevent_thread_lock: bool = False):
    try:
        gr.close_all()
    except Exception:
        pass

    for p in range(7860, 7866):
        try:
            subprocess.call(["fuser", "-k", f"{p}/tcp"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except OSError:
            pass

    local_loras = scan_loras(LORA_DIR)
    preset_files = {
        "metal_v2_distilled_rank8_comfyui.safetensors",
        "nar_lora_joint_v9_comfyui.safetensors",
        "industrial_rock_ar_179.safetensors",
        "industrial_rock_nar_179_v2.safetensors",
    }
    extra_loras = [l for l in local_loras if os.path.basename(l) not in preset_files]
    lora1_choices = ["None", "lora_metal", "industrial_ar"] + extra_loras
    lora2_choices = ["None", "lora_v9", "industrial_nar"] + extra_loras

    with gr.Blocks(title="YuE2 Studio (Native Python)") as demo:
        gr.Markdown("## 🎸 YuE2 Studio (Native Python + SheetSage2 + Dual LoRA + Auto Stems)")
        with gr.Row():
            with gr.Column():
                audio_in = gr.Audio(label="Audio Referensi (Opsional untuk Cover)", type="filepath")
                audio_status = gr.Markdown("ℹ️ Belum ada audio referensi (opsional).")
                with gr.Row():
                    lora1_dd = gr.Dropdown(label="LoRA 1 (Music / AR)", choices=lora1_choices, value="lora_metal")
                    lora1_sl = gr.Slider(label="LoRA 1 Strength", minimum=0.0, maximum=1.5, step=0.05, value=0.75)
                with gr.Row():
                    lora2_dd = gr.Dropdown(label="LoRA 2 (Sound / NAR)", choices=lora2_choices, value="lora_v9")
                    lora2_sl = gr.Slider(label="LoRA 2 Strength", minimum=0.0, maximum=1.5, step=0.05, value=1.0)
                style_tb = gr.Textbox(label="Style Prompt", lines=3, value=DEFAULT_STYLE)
                lyrics_tb = gr.Textbox(label="Lyrics", lines=8, value=DEFAULT_LYRICS)
            with gr.Column():
                vae_dd = gr.Dropdown(
                    label="VAE Decoder",
                    choices=[
                        ("Blend 0.666 (Saran Real Audio v9)", "Mothersuperior/YuE2-Vae-merge-0.666"),
                        ("Standard Official (Paling Bersih)", "m-a-p/YuE2-Vae"),
                    ],
                    value="Mothersuperior/YuE2-Vae-merge-0.666",
                )
                abc_mode = gr.Radio(label="CoT / ABC Mode", choices=["full", "melody", "off"], value="melody")
                abc_ov = gr.Textbox(label="ABC Override (Opsional)", lines=3)
                max_dur = gr.Slider(label="Max Duration (s)", minimum=30, maximum=300, step=10, value=90)
                steps = gr.Slider(label="Steps", minimum=12, maximum=50, step=1, value=32)
                cfg = gr.Slider(label="CFG Scale", minimum=1.0, maximum=2.5, step=0.1, value=1.0)
                temp = gr.Slider(label="Temperature", minimum=0.4, maximum=1.3, step=0.05, value=0.85)
                with gr.Row():
                    seed = gr.Number(label="Seed", value=77, precision=0)
                    rand_seed = gr.Checkbox(label="Randomize Seed", value=False)
                    low_vram = gr.Checkbox(label="Low VRAM", value=True)
                btn = gr.Button("🚀 Generate Song (Native Python)", variant="primary")

        audio_out = gr.Audio(label="Player Audio (Preview MP3 Ringan)", type="filepath")
        audio_dl = gr.File(label="Download Audio Lossless (FLAC)")
        abc_out = gr.Textbox(label="ABC Output", lines=5)
        log_out = gr.Textbox(label="Status / Log", lines=8)

        gr.Markdown("### 🎛️ Pemisahan Stem (Opsional — Jalankan Setelah Generate)")
        with gr.Row():
            stem_dd = gr.Dropdown(
                label="Stem Split Engine",
                choices=["htdemucs_6s", "htdemucs_ft", "audio_separator_vocals"],
                value="htdemucs_6s",
            )
            stem_btn = gr.Button("🎛️ Split Stems (Hingga 6 Stem)")
        stems_out = gr.File(label="Stem Files", file_count="multiple")
        zip_out = gr.File(label="Paket ZIP Stems")

        audio_in.upload(_on_audio_uploaded, inputs=[audio_in], outputs=[audio_status])
        audio_in.clear(_on_audio_cleared, outputs=[audio_status])

        btn.click(
            generate_song,
            inputs=[
                audio_in,
                vae_dd,
                lora1_dd,
                lora1_sl,
                lora2_dd,
                lora2_sl,
                lyrics_tb,
                style_tb,
                abc_mode,
                abc_ov,
                max_dur,
                steps,
                cfg,
                temp,
                seed,
                rand_seed,
                low_vram,
            ],
            outputs=[audio_out, audio_dl, abc_out, log_out],
        )

        stem_btn.click(
            run_stem_split,
            inputs=[audio_dl, audio_out, stem_dd, log_out],
            outputs=[stems_out, zip_out, log_out],
        )

    demo.launch(
        share=share,
        server_name="0.0.0.0",
        server_port=find_free_port(),
        prevent_thread_lock=prevent_thread_lock,
        allowed_paths=[OUTPUT_DIR, STEM_DIR, MODELS_DIR],
    )
