import os
import sys
import argparse
import subprocess
from tqdm.auto import tqdm

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)


def install_requirements(req_path: str, quiet: bool = True) -> None:
    if not os.path.exists(req_path):
        return
    cmd = [sys.executable, "-m", "pip", "install", "-r", req_path]
    if quiet:
        cmd.insert(4, "-q")
    subprocess.run(cmd, check=True)


def run_lora_audit(lora_dir: str) -> list[str]:
    notes = []
    try:
        import lora_manager
    except ImportError:
        return ["⚠️ lora_manager.py tidak ditemukan, audit dilewati."]

    files = lora_manager.scan_loras(lora_dir)
    if not files:
        return [f"ℹ️ Belum ada file .safetensors di {lora_dir}."]

    for rel_name in files:
        full_path = os.path.join(lora_dir, rel_name)
        info = lora_manager.audit_lora_keys(full_path)
        flag = " [NAR/VAE rawan skip]" if info.get("nar_skipped_hint") else ""
        notes.append(f"• {rel_name}: {info.get('total', 0)} keys, prefix={info.get('prefixes')}{flag}")
    return notes


def main() -> None:
    parser = argparse.ArgumentParser(description="YuE2 Studio Runner")
    parser.add_argument("--comfy-dir", default="/content/ComfyUI")
    parser.add_argument(
        "--assets",
        nargs="*",
        default=["lora_v9", "lora_v4"],
        help="Key asset di downloader.DEFAULT_ASSETS (mis. ckpt encoder lora_v9 lora_v4)",
    )
    parser.add_argument("--hf-token", default="")
    parser.add_argument("--skip-pip", action="store_true")
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--skip-lora-audit", action="store_true")
    parser.add_argument("--quiet-pip", action="store_true")
    args = parser.parse_args()

    lora_dir = os.path.join(args.comfy_dir, "models", "loras")
    audit_notes = []

    phases = [
        ("Install dependencies", not args.skip_pip),
        ("Download model & LoRA", not args.skip_download),
        ("Audit LoRA keys", not args.skip_lora_audit),
        ("Launch Gradio Studio", True),
    ]

    bar = tqdm(phases, desc="YuE2 Pipeline", unit="stage")
    for label, enabled in bar:
        bar.set_postfix_str(label)
        if not enabled:
            continue

        if label == "Install dependencies":
            install_requirements(os.path.join(REPO_DIR, "requirements.txt"), quiet=args.quiet_pip)

        elif label == "Download model & LoRA":
            import downloader

            downloader.download_bundle(
                comfy_dir=args.comfy_dir,
                selected_keys=args.assets,
                hf_token=args.hf_token or None,
                cell_bar=True,
            )

        elif label == "Audit LoRA keys":
            audit_notes = run_lora_audit(lora_dir)
            for line in audit_notes:
                print(line)

        elif label == "Launch Gradio Studio":
            import studio_gradio

            studio_gradio.COMFY_DIR = args.comfy_dir
            studio_gradio.CKPT_DIR = f"{args.comfy_dir}/models/checkpoints"
            studio_gradio.LORA_DIR = lora_dir
            studio_gradio.ENC_DIR = f"{args.comfy_dir}/models/audio_encoders"
            studio_gradio.INPUT_DIR = f"{args.comfy_dir}/input"
            studio_gradio.OUTPUT_DIR = f"{args.comfy_dir}/output"
            studio_gradio.STEM_DIR = f"{args.comfy_dir}/output/stems"
            studio_gradio.STARTUP_LORA_AUDIT = audit_notes
            studio_gradio.launch_ui()

    bar.close()


if __name__ == "__main__":
    main()
