import os
import re
import json
import time
import uuid
import glob
import socket
import random
import shutil
import subprocess
import urllib.request
import urllib.error
import websocket
import gradio as gr

from downloader import DEFAULT_ASSETS, download_asset
from stems_splitter import split_stems

COMFY_DIR = "/content/ComfyUI"
CKPT_DIR = f"{COMFY_DIR}/models/checkpoints"
LORA_DIR = f"{COMFY_DIR}/models/loras"
ENC_DIR = f"{COMFY_DIR}/models/audio_encoders"
INPUT_DIR = f"{COMFY_DIR}/input"
OUTPUT_DIR = f"{COMFY_DIR}/output"
STEM_DIR = f"{OUTPUT_DIR}/stems"
SERVER_LOG = "/content/comfy_server.log"

DEFAULT_STYLE = (
    "organic live band studio recording, human male rock tenor vocal with natural breath and dynamic chest voice, "
    "minimal vocal processing, live acoustic drum kit with punchy snare and warm cymbals, "
    "dual tube-amplified distorted rhythm guitars, driving bass, warm analog mix, power metal arrangement"
)

DEFAULT_LYRICS = """[verse]
Seperti bintang di langit
Begitu cinta kita

[chorus]
Patahkanlah sayapku
Saat aku mencoba"""


def list_files(folder: str, fallback: list[str]):
    if not os.path.exists(folder):
        return fallback
    found = sorted([f for f in os.listdir(folder) if f.endswith(".safetensors")])
    return found or fallback


def normalize_lyrics(text: str) -> str:
    cleaned = re.sub(r"\[([^\]]+)\]", lambda m: f"\n[{m.group(1).strip().lower()}]\n", text or "")
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


def stage_audio(audio_path: str) -> str:
    if audio_path and os.path.exists(audio_path):
        base = re.sub(r"[^A-Za-z0-9._-]", "_", os.path.basename(audio_path))
        dst = os.path.join(INPUT_DIR, base)
        if os.path.abspath(audio_path) != os.path.abspath(dst):
            shutil.copy2(audio_path, dst)
        return base
    raise FileNotFoundError("Unggah audio referensi terlebih dahulu.")


def tail_warnings(offset: int) -> list[str]:
    if not os.path.exists(SERVER_LOG):
        return []
    with open(SERVER_LOG, "r", errors="replace") as f:
        f.seek(max(0, offset))
        text = f.read()
    notes = []
    nl = sum(1 for l in text.splitlines() if "lora key not loaded" in l.lower())
    if nl:
        notes.append(f"⚠️ {nl} lora key not loaded")
    if "token budget" in text.lower():
        notes.append("⚠️ Semantic reached token budget before end token")
    return notes


def generate_and_split(
    audio_path,
    ckpt_name,
    enc_name,
    lora_asset_key,
    lora_strength,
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
    audio_format,
    prefix,
    stem_engine,
    progress=gr.Progress(track_tqdm=True),
):
    logs = []
    progress(0.05, desc="Menyiapkan audio referensi...")
    try:
        ref_name = stage_audio(audio_path)
    except Exception as e:
        yield None, "", f"❌ {e}", [], None
        return

    lora_file = None
    if lora_asset_key != "None" and float(lora_strength) > 0:
        spec = DEFAULT_ASSETS[lora_asset_key]
        progress(0.15, desc=f"Memeriksa/mengunduh {spec['filename']}...")
        download_asset(
            repo_id=spec["repo_id"],
            filename=spec["filename"],
            target_dir=LORA_DIR,
            on_progress=lambda p, msg: progress(0.15 + 0.15 * p, desc=msg),
        )
        lora_file = spec["filename"]
        logs.append(f"LoRA aktif: {lora_file} ({lora_strength})")

    object_info = json.loads(urllib.request.urlopen("http://127.0.0.1:8188/object_info", timeout=10).read())
    available = set(object_info.keys())
    active_seed = random.randint(1, 2147483647) if randomize_seed else int(seed)

    model_ref = ["15", 0]
    extra_nodes = {}
    if lora_file and "LoraLoaderModelOnly" in available:
        extra_nodes["60"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"model": model_ref, "lora_name": lora_file, "strength_model": float(lora_strength)},
        }
        model_ref = ["60", 0]

    abc_ref = abc_override.strip() if (abc_override or "").strip() else ["19", 0]
    save_node = (
        {"class_type": "SaveAudioAdvanced", "inputs": {"audio": ["17", 0], "filename_prefix": prefix, "format": audio_format}}
        if "SaveAudioAdvanced" in available
        else {"class_type": "SaveAudio", "inputs": {"audio": ["17", 0], "filename_prefix": prefix}}
    )

    workflow = {
        "15": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": ckpt_name}},
        **extra_nodes,
        "18": {"class_type": "AudioEncoderLoader", "inputs": {"audio_encoder_name": enc_name}},
        "20": {"class_type": "LoadAudio", "inputs": {"audio": ref_name}},
        "19": {"class_type": "SheetSage2AudioToABC", "inputs": {"audio_encoder": ["18", 0], "audio": ["20", 0], "mode": abc_mode}},
        "22": {
            "class_type": "YuE2GenerateMusic",
            "inputs": {
                "clip": ["15", 1],
                "style": style,
                "lyrics": normalize_lyrics(lyrics),
                "abc": abc_ref,
                "seed": active_seed,
                "mode": "full",
                "max_duration": int(max_duration),
                "temperature": float(temperature),
                "top_p": 0.96,
                "top_k": 120,
                "repetition_penalty": 1.2,
                "cfg_scale": float(cfg_scale),
            },
        },
        "18_neg": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["22", 0]}},
        "5": {"class_type": "EmptyYuE2LatentAudio", "inputs": {"seconds": ["22", 1], "batch_size": 1}},
        "8": {
            "class_type": "KSampler",
            "inputs": {
                "model": model_ref,
                "positive": ["22", 0],
                "negative": ["18_neg", 0],
                "latent_image": ["5", 0],
                "seed": active_seed,
                "steps": int(steps),
                "cfg": 1.0,
                "sampler_name": "euler",
                "scheduler": "sgm_uniform",
                "denoise": 1.0,
            },
        },
        "17": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["8", 0], "vae": ["15", 2]}},
        "10": save_node,
    }

    offset = os.path.getsize(SERVER_LOG) if os.path.exists(SERVER_LOG) else 0
    client_id = str(uuid.uuid4())
    ws = websocket.WebSocket()
    ws.connect(f"ws://127.0.0.1:8188/ws?clientId={client_id}")

    req = urllib.request.Request(
        "http://127.0.0.1:8188/prompt",
        data=json.dumps({"prompt": workflow, "client_id": client_id}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    prompt_id = json.loads(urllib.request.urlopen(req).read())["prompt_id"]
    logs.append(f"Task: {prompt_id} | Seed: {active_seed}")
    progress(0.35, desc="Sampling YuE2...")

    t0 = time.time()
    failed = False
    while True:
        msg = ws.recv()
        if isinstance(msg, str):
            ev = json.loads(msg)
            et = ev.get("type")
            ed = ev.get("data", {})
            if et == "progress":
                val, mx = ed.get("value", 0), max(1, ed.get("max", 1))
                progress(0.35 + 0.45 * (val / mx), desc=f"Sampling {val}/{mx}")
            elif et == "execution_error":
                logs.append(f"❌ Node {ed.get('node_id')}: {ed.get('exception_message')}")
                failed = True
                break
            elif et == "executing" and ed.get("node") is None and ed.get("prompt_id") == prompt_id:
                logs.append(f"✅ Render selesai ({round(time.time() - t0, 1)}s)")
                break
    ws.close()
    logs.extend(tail_warnings(offset))

    if failed:
        yield None, "", "\n".join(logs), [], None
        return

    hist = json.loads(urllib.request.urlopen(f"http://127.0.0.1:8188/history/{prompt_id}").read())
    outputs = hist.get(prompt_id, {}).get("outputs", {})

    abc_text = ""
    out_audio = None
    for out in outputs.values():
        if "abc" in out:
            abc_text = "\n".join(out["abc"]) if isinstance(out["abc"], list) else str(out["abc"])
        if "audio" in out:
            info = out["audio"][0]
            cand = os.path.join(OUTPUT_DIR, info.get("subfolder", ""), info["filename"])
            if os.path.exists(cand):
                out_audio = cand

    if not out_audio:
        matches = glob.glob(os.path.join(OUTPUT_DIR, "**", f"*.{audio_format}"), recursive=True)
        if matches:
            out_audio = max(matches, key=os.path.getmtime)

    stems, stem_zip = [], None
    if out_audio and stem_engine != "none":
        progress(0.85, desc=f"Splitting stems ({stem_engine})...")
        tag = f"run_{active_seed}_{int(time.time())}"
        stems, stem_zip = split_stems(out_audio, STEM_DIR, tag, stem_engine)
        logs.append(f"✅ Stems: {len(stems)} file")

    progress(1.0, desc="Selesai!")
    yield out_audio, abc_text, "\n".join(logs), stems, stem_zip


def find_free_port(start=7860, end=7900):
    for p in range(start, end):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            if s.connect_ex(("127.0.0.1", p)) != 0:
                return p
    return None


def launch_ui():
    try:
        gr.close_all()
    except Exception:
        pass

    for p in range(7860, 7866):
        subprocess.call(["fuser", "-k", f"{p}/tcp"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    ckpts = list_files(CKPT_DIR, ["yue2_3b_bf16.safetensors"])
    encs = list_files(ENC_DIR, ["sheetsage2_bf16.safetensors"])

    with gr.Blocks(title="YuE2 Studio") as demo:
        gr.Markdown("## 🎸 YuE2 Studio (GitHub Repo + Progress + Auto Stems)")
        with gr.Row():
            with gr.Column():
                audio_in = gr.Audio(label="Audio Referensi", type="filepath")
                ckpt_dd = gr.Dropdown(label="Checkpoint", choices=ckpts, value=ckpts[0])
                enc_dd = gr.Dropdown(label="Audio Encoder", choices=encs, value=encs[0])
                lora_dd = gr.Dropdown(label="LoRA Preset", choices=["None", "lora_v9", "lora_v4"], value="lora_v9")
                lora_sl = gr.Slider(label="LoRA Strength", minimum=0.0, maximum=1.2, step=0.05, value=0.65)
                style_tb = gr.Textbox(label="Style Prompt", lines=3, value=DEFAULT_STYLE)
                lyrics_tb = gr.Textbox(label="Lyrics", lines=8, value=DEFAULT_LYRICS)
            with gr.Column():
                abc_mode = gr.Radio(label="ABC Mode", choices=["melody", "full"], value="melody")
                abc_ov = gr.Textbox(label="ABC Override (Opsional)", lines=3)
                max_dur = gr.Slider(label="Max Duration (s)", minimum=30, maximum=300, step=10, value=90)
                steps = gr.Slider(label="Steps", minimum=12, maximum=50, step=1, value=32)
                cfg = gr.Slider(label="CFG Scale", minimum=1.0, maximum=2.5, step=0.1, value=1.3)
                temp = gr.Slider(label="Temperature", minimum=0.4, maximum=1.3, step=0.05, value=0.95)
                with gr.Row():
                    seed = gr.Number(label="Seed", value=77, precision=0)
                    rand_seed = gr.Checkbox(label="Randomize Seed", value=False)
                with gr.Row():
                    fmt = gr.Dropdown(label="Format", choices=["flac", "wav", "mp3"], value="flac")
                    prefix = gr.Textbox(label="Prefix", value="audio/YuE2_Cover")
                stem_dd = gr.Dropdown(label="Auto Stem Split", choices=["htdemucs_ft", "audio_separator_vocals", "none"], value="htdemucs_ft")
                btn = gr.Button("🚀 Generate + Stem Split", variant="primary")

        audio_out = gr.Audio(label="Hasil Audio", type="filepath")
        stems_out = gr.File(label="Stem Files", file_count="multiple")
        zip_out = gr.File(label="Paket ZIP Stems")
        abc_out = gr.Textbox(label="ABC Output", lines=5)
        log_out = gr.Textbox(label="Status / Log", lines=8)

        btn.click(
            generate_and_split,
            inputs=[audio_in, ckpt_dd, enc_dd, lora_dd, lora_sl, lyrics_tb, style_tb, abc_mode, abc_ov, max_dur, steps, cfg, temp, seed, rand_seed, fmt, prefix, stem_dd],
            outputs=[audio_out, abc_out, log_out, stems_out, zip_out],
        )

    demo.launch(share=True, server_name="0.0.0.0", server_port=find_free_port(), prevent_thread_lock=True)
