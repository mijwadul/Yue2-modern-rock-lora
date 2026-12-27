import argparse
import os
import subprocess
import sys
from tqdm.auto import tqdm

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)


def install_requirements(req_path: str, quiet: bool = True) -> None:
    if not os.path.exists(req_path):
        return
    cmd = [sys.executable, "-m", "pip", "install"]
    if quiet:
        cmd.append("-q")
    cmd.extend(["-r", req_path])
    subprocess.run(cmd, check=True)


def install_yue2_wheel(models_dir: str, hf_token: str | None = None, quiet: bool = True) -> None:
    try:
        import yue2  # noqa: F401
        return
    except ImportError:
        pass

    import downloader

    downloaded = downloader.download_bundle(
        models_dir=models_dir,
        selected_keys=["yue2_wheel"],
        hf_token=hf_token,
        cell_bar=False,
    )
    wheel_path = downloaded["yue2_wheel"]
    cmd = [sys.executable, "-m", "pip", "install"]
    if quiet:
        cmd.append("-q")
    cmd.append(wheel_path)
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
        flag = " [NAR/VAE keys]" if info.get("nar_skipped_hint") else ""
        notes.append(f"• {rel_name}: {info.get('total', 0)} keys, prefix={info.get('prefixes')}{flag}")
    return notes


def main() -> None:
    default_models_dir = "/content/models" if os.path.exists("/content") else os.path.abspath("./models")

    parser = argparse.ArgumentParser(description="YuE2 Studio Native Python Runner")
    parser.add_argument("--models-dir", default=default_models_dir)
    parser.add_argument(
        "--assets",
        nargs="*",
        default=["yue2_wheel", "yue2", "sheetsage2", "lora_metal", "lora_v9"],
        help="Key asset di downloader.DEFAULT_ASSETS (yue2_wheel, yue2, sheetsage2, lora_metal, lora_v9)",
    )
    parser.add_argument("--hf-token", default="")
    parser.add_argument("--skip-pip", action="store_true")
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--skip-lora-audit", action="store_true")
    parser.add_argument("--quiet-pip", action="store_true")
    parser.add_argument("--no-share", action="store_true")
    parser.add_argument("--non-blocking", action="store_true")
    args = parser.parse_args()

    lora_dir = os.path.join(args.models_dir, "loras")
    output_dir = "/content/outputs" if os.path.exists("/content") else os.path.abspath("./outputs")
    audit_notes = []

    phases = [
        ("Install dependencies", not args.skip_pip),
        ("Download YuE2 & LoRA", not args.skip_download),
        ("Audit LoRA keys", not args.skip_lora_audit),
        ("Launch Gradio Studio", True),
    ]

    bar = tqdm(phases, desc="YuE2 Native Pipeline", unit="stage")
    for label, enabled in bar:
        bar.set_postfix_str(label)
        if not enabled:
            continue

        if label == "Install dependencies":
            install_requirements(os.path.join(REPO_DIR, "requirements.txt"), quiet=args.quiet_pip)
            install_yue2_wheel(
                models_dir=args.models_dir,
                hf_token=args.hf_token or None,
                quiet=args.quiet_pip,
            )
            # Ensure broken torchvision (e.g. cu130 mismatch with torch 2.10.0) doesn't break transformers PreTrainedModel
            probe = subprocess.run([sys.executable, "-c", "import torchvision"], capture_output=True)
            if probe.returncode != 0:
                subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "torchvision"], check=False)

            # Ensure torchaudio matches installed torch (e.g. torch 2.10.0+cu128) so SheetSage2 can load
            probe_ta = subprocess.run([sys.executable, "-c", "import torchaudio"], capture_output=True)
            if probe_ta.returncode != 0:
                ver_res = subprocess.run(
                    [sys.executable, "-c", "import torch; print(torch.__version__)"],
                    capture_output=True,
                    text=True,
                )
                torch_ver = ver_res.stdout.strip()
                base_ver = torch_ver.split("+")[0] if torch_ver else "2.10.0"
                cmd_ta = [sys.executable, "-m", "pip", "install", "-q", f"torchaudio=={base_ver}"]
                if "+cu" in torch_ver:
                    cuda_tag = torch_ver.split("+")[1]
                    cmd_ta.extend(["--index-url", f"https://download.pytorch.org/whl/{cuda_tag}"])
                subprocess.run(cmd_ta, check=False)

        elif label == "Download YuE2 & LoRA":
            import downloader

            download_keys = [k for k in args.assets if k != "yue2_wheel"]
            if download_keys:
                downloader.download_bundle(
                    models_dir=args.models_dir,
                    selected_keys=download_keys,
                    hf_token=args.hf_token or None,
                    cell_bar=True,
                )

        elif label == "Audit LoRA keys":
            audit_notes = run_lora_audit(lora_dir)
            for line in audit_notes:
                print(line)

        elif label == "Launch Gradio Studio":
            import studio_gradio

            studio_gradio.MODELS_DIR = args.models_dir
            studio_gradio.YUE2_DIR = os.path.join(args.models_dir, "YuE2-3B")
            studio_gradio.SHEETSAGE_DIR = os.path.join(args.models_dir, "SheetSage2")
            studio_gradio.LORA_DIR = lora_dir
            studio_gradio.OUTPUT_DIR = output_dir
            studio_gradio.STEM_DIR = os.path.join(output_dir, "stems")
            studio_gradio.STARTUP_LORA_AUDIT = audit_notes
            studio_gradio.launch_ui(
                share=not args.no_share,
                prevent_thread_lock=args.non_blocking,
            )

    bar.close()


if __name__ == "__main__":
    main()
