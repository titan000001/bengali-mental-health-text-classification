# Bengali mental-health text classification

A local research demo that classifies Bengali text into the 11 categories in the reference BMHD dataset. It compares Logistic Regression and Linear SVM using the same TF-IDF feature settings. The results describe dataset categories. Use synthetic text for demonstrations and keep clinical diagnosis and risk assessment outside the scope of the project.

## Run it on Windows

1. Install Python 3.12 x64 with the Windows Python launcher enabled. The first setup needs internet access to install dependencies.
2. Obtain the BMHD workbook through the team or dataset authors and save it as `data/BMHD.xlsx`. The workbook's terms are separate from the source code.
3. Double-click `run_demo_windows.bat`. The launcher prepares the environment, trains on CPU if needed, and starts the app at [localhost:8501](http://localhost:8501).
4. Select a classifier and try this synthetic sample. Submit again with the other classifier to compare. Stop the app with Ctrl+C in its terminal.

> আজ আবহাওয়া খুব সুন্দর। বাইরে হাঁটতে ভালো লাগছে।

From PowerShell in the project root:

| Task | Command |
|---|---|
| Launch the demo | `.\run_demo_windows.bat` |
| Prepare the environment only | `.\setup_windows.bat` |
| Retrain and regenerate evaluation reports | `.\train_windows.bat` |
| Validate the workbook and saved model | `powershell -NoProfile -ExecutionPolicy Bypass -File scripts/bootstrap.ps1 -Action check` |
| Export held-out predictions and errors | `powershell -NoProfile -ExecutionPolicy Bypass -File scripts/bootstrap.ps1 -Action analyze` |
| Run synthetic regression tests | `powershell -NoProfile -ExecutionPolicy Bypass -File scripts/bootstrap.ps1 -Action test` |

If setup cannot find Python, check that `py -3.12` selects a 64-bit installation. If the workbook is missing, check its configured path and column names. For a stale bundle, close the demo and relaunch it to retrain. If port 8501 is busy, close the previous demo. The execution policy flag applies only to the PowerShell process started by the command.

## How it works

1. **Validate and clean.** The workbook needs nonblank `Mental_State`, `Bengali_Description`, and `English_Description` columns. Whitespace-normalized Bengali text identifies duplicates. Cleaning drops every row from groups with conflicting labels and keeps one row per group with a consistent label. The model uses Bengali descriptions as input and mental-state categories as labels.
2. **Split and fit.** Both models use the same stratified 80/20 split with seed 42. Word unigrams and bigrams and character sequences of length 2–5 within word boundaries are converted to sparse TF-IDF features. Each pipeline fits its vectorizers using only the training rows, then fits its classifier. Both classifiers use `C=1.0`.
3. **Evaluate and save.** Held-out predictions produce accuracy, macro-F1, weighted F1, per-class metrics, and confusion matrices. Macro-F1 gives each category equal weight. Training saves both fitted pipelines in one joblib bundle with metadata that fingerprints the workbook, training code, workflow code, configuration, relevant package versions, and model bytes.
4. **Predict in the demo.** At launch, `project.py` checks the bundle and retrains if inputs or artifacts have changed. Streamlit loads the verified bundle and uses the selected pipeline to transform the submitted text. The app asks for another sample if the text is too short or has no recognized features. The app does not write submitted text to disk.
5. **Inspect errors.** The analyze command verifies the bundle, rebuilds the same held-out split, and writes predictions, misclassifications, and a separate export for Depression/Suicidal Thought confusions.

## Project map

| Path | Responsibility |
|---|---|
| [app.py](app.py) | Streamlit model selection, input form, and prediction display. |
| [project.py](project.py) | Command dispatcher and shared paths, model names, and provenance checks. |
| [project_config.json](project_config.json) | Workbook, model, and report paths. Relative paths resolve from the project root. |
| [bmhd/train.py](bmhd/train.py) | `clean_bmhd`, `split_data`, feature and classifier construction, training, and evaluation. |
| [bmhd/analyze.py](bmhd/analyze.py) | Error exports from the saved models on the held-out split. |
| [bmhd/__init__.py](bmhd/__init__.py) | Marks the training and analysis code as a Python package. |
| [scripts/bootstrap.ps1](scripts/bootstrap.ps1) and root `.bat` files | Windows setup and launch. The bootstrap creates `.venv/`, installs locked packages, and dispatches commands. The batch files provide shortcuts for setup, training, and the demo. |
| [requirements.txt](requirements.txt) and [requirements-lock.txt](requirements-lock.txt) | Direct dependencies and the pinned environment used by setup and CI. |
| [tests/test_workflow.py](tests/test_workflow.py) and [.github/workflows/checks.yml](.github/workflows/checks.yml) | Synthetic tests and the Windows CI job. No private workbook is needed. |
| [.streamlit/config.toml](.streamlit/config.toml) | Streamlit runtime settings. |
| `data/`, `models/`, `reports/` | Local workbook, generated bundles and provenance, and evaluation outputs. |
| [.gitignore](.gitignore) and [.gitattributes](.gitattributes) | Git exclusions and line-ending settings. |

Training writes `model_comparison.csv`, `dataset_audit.json`, `baseline_results.json`, and `split_manifest.csv` under `reports/baselines/`. Find per-class metrics and confusion matrices in its `logistic/` and `svm/` folders. The analyze command adds row-level exports in those same folders. Keep workbooks and text exports local, and load joblib bundles only from trusted sources.

## Reference results and next steps

The reference workbook had 10,672 rows. Cleaning removed 12 rows with conflicting labels and 17 same-label duplicates, leaving 8,514 training rows and 2,129 held-out rows.

| Model | Accuracy | Macro-F1 | Weighted F1 |
|---|---:|---:|---:|
| Logistic Regression | 69.99% | 70.05% | 69.90% |
| Linear SVM | 69.80% | 69.97% | 69.79% |

The two models performed similarly on this split. Depression and Suicidal Thought had the lowest F1 scores for both. The dataset contains Bengali translations of English posts, and the split is by row because writer identifiers are unavailable. Performance on naturally written Bengali and Banglish remains unmeasured.

To continue the work, change paths in `project_config.json`, model or data logic in `bmhd/train.py`, report logic in `bmhd/analyze.py`, and interface behavior in `app.py`. Run the synthetic tests before sharing changes. For model experiments, retrain and compare aggregate and per-class results on the same split. When dependencies change, update the direct requirements and regenerate the lock in a clean Python 3.12 environment. Run tests and retrain with the updated lock.

Project team: MD. Tawhidul Islam, Sumona Khatun, and Mahfuza Islam Mim. The team has yet to assign a software license.
