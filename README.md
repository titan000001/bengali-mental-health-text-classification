<div align="center">

# Bengali mental-health text classification

**BanglaBERT fine-tuning on BMHD for a Windows student team.**

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Windows x64](https://img.shields.io/badge/Windows-x64-0078D4)
![Streamlit](https://img.shields.io/badge/Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Research prototype](https://img.shields.io/badge/Status-research_prototype-087F8C)

</div>

> **Research demonstration only.** Outputs are BMHD dataset categories, not diagnoses,
> clinical risk estimates, or evidence that a writer has a condition. Avoid identifiable text.

## Start on Windows

**Requires Windows 10/11 x64, Python 3.12 x64 with the Python launcher, and internet
for the first setup.** Install Python from [python.org](https://www.python.org/downloads/windows/).
Newer Python releases may not support the locked scientific packages.

1. Clone this repository or download its ZIP and extract it to a writable folder.
2. Obtain the original workbook from the dataset authors/team and put it at `data/BMHD.xlsx`.
3. Double-click **`run_demo_windows.bat`**.

The launcher prepares `.venv`, installs locked packages, trains when needed, and opens
the local Streamlit demo. The first run downloads `csebuetnlp/banglabert` and fine-tunes
it on BMHD. This can take hours on CPU; a compatible GPU is recommended. Later launches
reuse the environment and matching model. No terminal activation is required.
If the browser does not open, visit **http://localhost:8501**. Stop the app with Ctrl+C.

The workbook, trained model, and generated reports are intentionally excluded from Git.
Obtain data under its authors' terms; this repository does not grant dataset rights.

## Commands

Run these from the project folder in PowerShell, or use the double-click batch files.

| Task | Command |
|---|---|
| Install/check dependencies | `setup_windows.bat` |
| Prepare model and launch | `run_demo_windows.bat` |
| Force training and evaluation | `train_windows.bat` |
| Validate workbook and artifact | `powershell -NoProfile -ExecutionPolicy Bypass -File scripts/bootstrap.ps1 -Action check` |
| Export held-out prediction errors | `powershell -NoProfile -ExecutionPolicy Bypass -File scripts/bootstrap.ps1 -Action analyze` |
| Run regression tests | `powershell -NoProfile -ExecutionPolicy Bypass -File scripts/bootstrap.ps1 -Action test` |

The per-command execution-policy flag applies only to that PowerShell process; no
machine-wide policy is changed. On institution-managed computers, follow local policy.
Setup never downloads or installs Python automatically, and preserves an incompatible
existing `.venv` under a uniquely named `.venv-backup-*` folder.

## Updating the dataset or model

Edit **`project_config.json`** to change the workbook, model output, or report folder.
Relative paths resolve from the project directory, including when launched elsewhere.
The workbook must contain nonempty `Mental_State`, `Bengali_Description`, and
`English_Description` columns. BanglaBERT trains on Bengali text only.

The selected checkpoint is [csebuetnlp/banglabert](https://huggingface.co/csebuetnlp/banglabert),
an ELECTRA discriminator, not an already trained mental-health classifier. Training adds
a sequence-classification head and fine-tunes all weights on the BMHD training split.
The authors' pinned Bengali normalizer is applied before tokenization in both training
and inference. `training` in `project_config.json` defaults to an RTX 3050 with 4 GB
VRAM: 3 epochs, batch size 1, maximum token length 128, and learning rate 2e-5.
FP16 on CUDA and gradient checkpointing reduce GPU memory use. Gradients accumulate
over 8 batches before each optimizer update (effective batch size 8; the final group
may be smaller). Long inputs are truncated, so this setting can affect accuracy.
The held-out 20% is used only for final evaluation, not training or checkpoint selection.

Fine-tuned weights and tokenizer are saved to `models/bmhd_banglabert/`; new reports
go to `reports/banglabert/`. Existing SVM artifacts/reports are left untouched.
Inference loads only local fine-tuned files, not the untrained classification head.
The Windows launcher detects `nvidia-smi`, installs CUDA PyTorch from
`requirements-gpu.txt` when needed, and verifies GPU access before training.
The CUDA runtime is bundled in the wheel; a separate CUDA Toolkit is unnecessary.
For manual setup, install `requirements-lock.txt` followed by `requirements-gpu.txt`.
Keep the laptop plugged in and close GPU-heavy programs while training. If memory is
still insufficient, reduce `max_length` to 96 or 64. A short trial is needed to confirm
memory fit and estimate runtime; no measured training-time estimate is available yet.
The model card lists **CC BY-NC-SA 4.0**; review its terms and cite the model and
normalizer papers before distributing or using derived models.

Replace the workbook or change `train_baseline.py` to update preprocessing, features,
classifier, or split settings. The launcher compares SHA-256 fingerprints of the data,
training/workflow source, configuration, and scientific package versions against a
local model metadata file. It retrains when they differ. Model artifact changes also
invalidate the fingerprint. Keep model-specific wording in `app.py` aligned with changes.

Error analysis evaluates the **saved model** against its reproducible held-out split,
so exported errors correspond to the demo artifact. Class-logit gaps are not calibrated
probabilities or clinical risk estimates. Load only trusted model artifacts.

## Historical SVM baseline and evaluation

**The scores below are from the previous SVM, not BanglaBERT.** BanglaBERT has not yet
been trained/evaluated in this migration. Its scores will be written to
`reports/banglabert/baseline_results.json` after training; improvement is not guaranteed.

| Configuration | Accuracy | Macro-F1 | Weighted-F1 |
|---|---:|---:|---:|
| Word TF-IDF + Linear SVM | 62.33% | 62.20% | 62.11% |
| Word + character TF-IDF + Linear SVM | **69.80%** | **69.97%** | **69.79%** |

Reference run on the current workbook: 10,672 raw rows, 10,643 retained, 11 categories.
Six conflicting normalized-text groups (12 rows) are removed completely; 17 remaining
same-label duplicate rows are removed. The split is stratified 80/20, seed 42.
Word features use 1–2 grams; character features use 2–5 grams; classifier is `LinearSVC(C=1.0)`.
Metrics describe one held-out row-level split, not clinical performance. Future data/model
changes may produce different numbers; inspect freshly generated `reports/baseline_results.json`.

Limitations: Bengali descriptions are translated; natural Bengali and Banglish performance
is unverified. User-level splitting is unavailable. External validation, annotation review,
and the proposed hard-negative experiment remain research work.

## Project map

```text
app.py                     Local classification demo
project.py                 Commands, shared paths, model provenance
project_config.json        Dataset and artifact locations
train_baseline.py          Cleaning, BanglaBERT fine-tuning, evaluation
banglabert_model.py        Normalization, training loop, local inference
analyze_errors.py          Saved-model held-out error exports
scripts/bootstrap.ps1      Supported Python and environment setup
requirements-lock.txt      Windows baseline pins plus transformer dependencies
tests/                     Synthetic tests; no private workbook needed
.github/workflows/         Windows CI
data/ models/ reports/     Local research inputs and generated outputs
```

## Troubleshooting

| Symptom | Action |
|---|---|
| Python 3.12 not found | Install Python 3.12 x64 with its Python launcher; retry. |
| Package installation fails | Check internet/proxy access to PyPI. The launcher stops on errors; retry after fixing access. |
| Environment has conflicting packages | Close the demo, rename `.venv`, and rerun setup. |
| Workbook missing/columns invalid | Check `project_config.json` and the three required column names. |
| Model out of date | Close the demo and relaunch with `run_demo_windows.bat`. |
| Port 8501 already in use | Close the previous demo terminal before launching again. |
| Paths contain spaces | Batch launchers handle quoting and select their own project folder. |

Run the test command before sharing changes. GitHub Actions tests the locked dependencies
and synthetic cleaning, pipeline serialization, provenance, and missing-model UI behavior
on Windows. See [CONTRIBUTING.md](CONTRIBUTING.md) for branch and dependency-update guidance.

## Team

- **MD. Tawhidul Islam** — research coordination and model experiments
- **Sumona Khatun** — dataset inspection and preprocessing
- **Mahfuza Islam Mim** — annotation coordination and documentation

Public visibility does not imply a software license. The team has not assigned a license
yet; dataset licensing is separate. The app does not save submitted text to disk.
Before making this repository public, confirm every listed contributor agrees to public
source release and review Git history for any previously committed private workbook,
predictions, credentials, or generated model. `.gitignore` cannot remove data from history.
