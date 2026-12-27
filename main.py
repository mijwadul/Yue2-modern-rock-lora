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
    parser.add_argument("--quiet-pip", action="store_true")
    args = parser.parse_args()

    phases = [
        ("Install dependencies", not args.skip_pip),
        ("Download model & LoRA", not args.skip_download),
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

        elif label == "Launch Gradio Studio":
            import studio_gradio

            studio_gradio.COMFY_DIR = args.comfy_dir
            studio_gradio.CKPT_DIR = f"{args.comfy_dir}/models/checkpoints"
            studio_gradio.LORA_DIR = f"{args.comfy_dir}/models/loras"
            studio_gradio.ENC_DIR = f"{args.comfy_dir}/models/audio_encoders"
            studio_gradio.INPUT_DIR = f"{args.comfy_dir}/input"
            studio_gradio.OUTPUT_DIR = f"{args.comfy_dir}/output"
            studio_gradio.STEM_DIR = f"{args.comfy_dir}/output/stems"
            studio_gradio.launch_ui()

    bar.close()


if __name__ == "__main__":
    main()
