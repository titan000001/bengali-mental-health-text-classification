<div align="center">

# Bengali mental-health text classification

**A reproducible BMHD research baseline for a Windows student team.**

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
the local Streamlit demo. Initial setup/training takes a few minutes; later launches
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
`English_Description` columns. The baseline trains on Bengali text only.

Replace the workbook or change `train_baseline.py` to update preprocessing, features,
classifier, or split settings. The launcher compares SHA-256 fingerprints of the data,
training/workflow source, configuration, and scientific package versions against a
local model metadata file. It retrains when they differ. Model artifact changes also
invalidate the fingerprint. Keep model-specific wording in `app.py` aligned with changes.

Error analysis evaluates the **saved model** against its reproducible held-out split,
so exported errors correspond to the demo artifact. SVM score margins are not probabilities.
Only load trusted joblib artifacts; model deserialization can execute code.

## Baseline and evaluation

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
train_baseline.py          Cleaning, feature comparison, evaluation
analyze_errors.py          Saved-model held-out error exports
scripts/bootstrap.ps1      Supported Python and environment setup
requirements-lock.txt      Exact tested Windows dependency versions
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
