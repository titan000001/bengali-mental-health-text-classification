"""Shared paths, model provenance, and commands for the team workflow."""
from pathlib import Path
import argparse
import hashlib
import importlib.metadata
import json
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
CONFIG = json.loads((ROOT / "project_config.json").read_text(encoding="utf-8"))


def configured_path(key):
    return (ROOT / CONFIG[key]).resolve()


DATA_PATH = configured_path("dataset")
MODEL_PATH = configured_path("model")
REPORT_DIR = configured_path("reports")
METADATA_PATH = MODEL_PATH.with_suffix(".metadata.json")


def digest(path):
    path = Path(path)
    hasher = hashlib.sha256()
    files = sorted(p for p in path.rglob("*") if p.is_file()) if path.is_dir() else [path]
    for item in files:
        if path.is_dir():
            hasher.update(item.relative_to(path).as_posix().encode("utf-8") + b"\0")
        with item.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                hasher.update(chunk)
    return hasher.hexdigest()


def training_inputs():
    return {
        "dataset_sha256": digest(DATA_PATH),
        "training_code_sha256": digest(ROOT / "train_baseline.py"),
        "model_code_sha256": digest(ROOT / "banglabert_model.py"),
        "workflow_code_sha256": digest(ROOT / "project.py"),
        "config_sha256": digest(ROOT / "project_config.json"),
        "packages": {
            name: importlib.metadata.version(name)
            for name in ("scikit-learn", "numpy", "scipy", "pandas", "openpyxl",
                         "torch", "transformers", "tokenizers", "safetensors", "normalizer")
        },
    }


def model_status():
    if not MODEL_PATH.exists():
        return False, "No trained model found."
    if not DATA_PATH.is_file():
        return False, f"Dataset missing: {DATA_PATH}"
    try:
        saved = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
        if saved.get("inputs") != training_inputs():
            return False, "Dataset, training code, configuration, or packages changed."
        if saved.get("model_sha256") != digest(MODEL_PATH):
            return False, "Model artifact changed since training."
    except (OSError, ValueError, KeyError, TypeError, importlib.metadata.PackageNotFoundError) as exc:
        return False, f"Model provenance unavailable: {exc}"
    return True, "Model matches the dataset, training code, and installed packages."


def write_metadata(inputs):
    if inputs != training_inputs():
        raise RuntimeError("Training inputs changed during training. Run training again.")
    METADATA_PATH.write_text(json.dumps({
        "inputs": inputs, "model_sha256": digest(MODEL_PATH)
    }, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run", "train", "analyze", "check"))
    args = parser.parse_args()
    try:
        if args.command == "check":
            subprocess.run([sys.executable, "-m", "pip", "check"], check=True)
            from train_baseline import clean_bmhd
            import pandas as pd
            _, audit = clean_bmhd(pd.read_excel(DATA_PATH))
            print(f"Workbook valid: {audit['raw_rows']} raw / {audit['clean_rows']} cleaned rows")
            valid, reason = model_status()
            print(reason)
            return 0 if valid else 1
        if args.command == "train":
            from train_baseline import main as train
            train()
        elif args.command == "analyze":
            valid, reason = model_status()
            if not valid:
                raise ValueError(reason + " Run train_windows.bat first.")
            from analyze_errors import main as analyze
            analyze()
        else:
            valid, reason = model_status()
            if not valid:
                if not DATA_PATH.is_file():
                    raise FileNotFoundError(f"Place your workbook at {DATA_PATH} before launching.")
                print(reason + " Fine-tuning BanglaBERT (first run requires internet; CPU training can be slow)...", flush=True)
                from train_baseline import main as train
                train()
            return subprocess.call([
                sys.executable, "-m", "streamlit", "run", str(ROOT / "app.py"),
                "--server.address=127.0.0.1",
            ], cwd=ROOT)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
