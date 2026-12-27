import os
import zipfile
import subprocess


def ensure_engine(engine: str) -> None:
    if engine in ("htdemucs_ft", "htdemucs_6s"):
        try:
            import demucs  # noqa: F401
        except Exception:
            subprocess.check_call(["pip", "install", "-q", "demucs"])
    elif engine == "audio_separator_vocals":
        try:
            from audio_separator.separator import Separator  # noqa: F401
        except Exception:
            subprocess.check_call(["pip", "install", "-q", "audio-separator[gpu]"])


def split_stems(audio_path: str, out_dir: str, run_tag: str, engine: str = "htdemucs_ft"):
    if not audio_path or not os.path.exists(audio_path) or engine == "none":
        return [], None

    ensure_engine(engine)
    run_dir = os.path.join(out_dir, run_tag)
    os.makedirs(run_dir, exist_ok=True)
    stem_files = []

    if engine in ("htdemucs_ft", "htdemucs_6s"):
        cmd = ["python", "-m", "demucs", "-n", engine, "--out", run_dir, audio_path]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(res.stderr[-400:])
        for root, _, files in os.walk(run_dir):
            for fn in sorted(files):
                if fn.lower().endswith((".wav", ".flac", ".mp3")):
                    stem_files.append(os.path.join(root, fn))
    elif engine == "audio_separator_vocals":
        from audio_separator.separator import Separator
        sep = Separator(output_dir=run_dir)
        sep.load_model()
        produced = sep.separate(audio_path)
        for p in produced:
            full = p if os.path.isabs(p) else os.path.join(run_dir, p)
            if os.path.exists(full):
                stem_files.append(full)

    zip_path = None
    if stem_files:
        zip_path = os.path.join(out_dir, f"{run_tag}_stems.zip")
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for sf in stem_files:
                zf.write(sf, arcname=os.path.basename(sf))

    return stem_files, zip_path
