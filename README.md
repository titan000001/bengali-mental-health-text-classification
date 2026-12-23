# Bengali mental-health text classification

**BanglaBERT fine-tuning on BMHD for a Windows student team.**

This project fine-tunes `csebuetnlp/banglabert` with a sequence-classification head to classify Bengali text into the 11 categories in the reference BMHD dataset. Historical TF-IDF Logistic Regression and Linear SVM builders remain in `bmhd/train.py` for comparison. Predictions describe dataset categories only; keep clinical diagnosis and risk assessment outside the scope of the project.

## Run it on Windows

1. Install Python 3.12 x64 with the Windows Python launcher enabled. The first setup needs internet access to install dependencies.
2. Obtain the BMHD workbook through the team or dataset authors and save it as `data/BMHD.xlsx`. The workbook's terms are separate from the source code.
3. Double-click `run_demo_windows.bat`. The launcher prepares `.venv`, installs locked packages, fine-tunes when needed, and opens the local Streamlit demo at [localhost:8501](http://localhost:8501).
   The first run downloads `csebuetnlp/banglabert` and fine-tunes it on BMHD. This can take hours on CPU; a compatible GPU is recommended. Later launches reuse the environment and matching model. No terminal activation is required.
4. Try a synthetic Bengali sample such as `আমি আজ শান্ত ও ভালো অনুভব করছি।` Stop the app with Ctrl+C in its terminal.

From PowerShell in the project root:

| Task | Command |
|---|---|
| Launch the demo | `.\run_demo_windows.bat` |
| Prepare the environment only | `.\setup_windows.bat` |
| Retrain and regenerate evaluation reports | `.\train_windows.bat` |
| Validate the workbook and saved model | `powershell -NoProfile -ExecutionPolicy Bypass -File scripts/bootstrap.ps1 -Action check` |
| Export held-out predictions and errors | `powershell -NoProfile -ExecutionPolicy Bypass -File scripts/bootstrap.ps1 -Action analyze` |
| Run synthetic regression tests | `powershell -NoProfile -ExecutionPolicy Bypass -File scripts/bootstrap.ps1 -Action test` |

If setup cannot find Python, check that `py -3.12` selects a 64-bit installation. If the workbook is missing, check its configured path and column names. For a stale model, close the demo and relaunch it to retrain. If port 8501 is busy, close the previous demo.

## Model and training configuration

The selected checkpoint is [csebuetnlp/banglabert](https://huggingface.co/csebuetnlp/banglabert), an ELECTRA discriminator, not an already trained mental-health classifier. Training adds a sequence-classification head and fine-tunes all weights on the BMHD training split. The authors' pinned Bengali normalizer is applied before tokenization in both training and inference.

`project_config.json` selects settings for an RTX 3050 with 4 GB VRAM:

- 8 maximum epochs with early stopping (patience 2) on a 10% stratified validation split carved from the training rows
- Effective batch size 8 (physical batch 8, gradient accumulation 1), maximum token length 256
- Learning rate 2e-5 with cosine decay and 10% linear warmup, label smoothing 0.05, FP16 on CUDA
- Gradient checkpointing disabled because the measured peak fits in 4 GB VRAM; if memory is insufficient, lower `max_length` or enable `gradient_checkpointing`
- Head+tail truncation keeps the beginning and end of long inputs
- After validation selects the best epoch, the model is refit on all training rows for that many epochs, then evaluated once on the held-out 20% test split

On the reference RTX 3050 Laptop (4 GB) run, validation ran 7 epochs in about 43 minutes and the final 5-epoch refit plus test evaluation took about 35 minutes. Peak VRAM was about 3.1 GiB reserved while training with batch size 8 and length 256.

Fine-tuned weights and tokenizer are saved to `models/bmhd_banglabert/`; reports go to `reports/banglabert/`. The old baseline joblib artifacts, if present, are historical and untouched. Inference loads only local fine-tuned files, not the untrained classification head.

The Windows launcher detects `nvidia-smi`, installs CUDA PyTorch from `requirements-gpu.txt` when needed, and verifies GPU access before training. The CUDA runtime is bundled in the wheel; a separate CUDA Toolkit is unnecessary. For manual setup, install `requirements-lock.txt` followed by `requirements-gpu.txt`. Keep the laptop plugged in and close GPU-heavy programs while training. The model card lists **CC BY-NC-SA 4.0**; review its terms and cite the model and normalizer papers before distributing or using derived models.

## How it works

1. **Validate and clean.** The workbook needs nonblank `Mental_State`, `Bengali_Description`, and `English_Description` columns. Whitespace-normalized Bengali text identifies duplicates. Cleaning drops every row from groups with conflicting labels and keeps one row per group with a consistent label. BanglaBERT trains on Bengali descriptions only.
2. **Split and fine-tune.** Data uses a stratified 80/20 split with seed 42. When `validation_size` is positive, 10% of the training split is held out for checkpoint selection; the test split is never used for training or epoch selection. The authors' normalizer runs before tokenization, and long inputs keep their start and end tokens.
3. **Evaluate and save.** Held-out predictions produce accuracy, macro-F1, weighted F1, per-class metrics, and confusion matrices. Training saves fine-tuned weights and tokenizer in a model directory with metadata that fingerprints the workbook, training code, model code, workflow code, configuration, relevant package versions, and all model-directory file bytes.
4. **Predict in the demo.** At launch, `project.py` checks the saved model and retrains if inputs or artifacts have changed. Streamlit loads the verified local model and classifies normalized text. The app does not write submitted text to disk.
5. **Inspect errors.** The analyze command verifies the model, rebuilds the same held-out split, and writes predictions (with class-logit gaps, not calibrated probabilities), misclassifications, and a separate export for Depression/Suicidal Thought confusions.

## Reference results and limitations

The reference workbook had 10,672 rows. Cleaning removed 12 rows with conflicting labels and 17 same-label duplicates, leaving 8,514 training rows and 2,129 held-out test rows.

The validated training recipe selected epoch 5 on the 852-row validation split (validation accuracy 76.88%, macro-F1 77.18%; early-stopped at epoch 7). After refitting on all 8,514 training rows, the final model scored:

| Model | Accuracy | Macro-F1 | Weighted F1 |
|---|---:|---:|---:|
| **Fine-tuned BanglaBERT** | **73.79%** | **73.91%** | **73.82%** |
| Historical TF-IDF Logistic Regression | 69.99% | 70.05% | 69.90% |
| Historical TF-IDF Linear SVM | 69.80% | 69.97% | 69.79% |

Validation trace (10% of the training split, 852 rows):

| Epoch | Train loss | Val accuracy | Val macro-F1 |
|---:|---:|---:|---:|
| 1 | 2.0226 | 62.56% | 61.75% |
| 2 | 1.2049 | 70.19% | 71.16% |
| 3 | 0.9014 | 73.94% | 74.59% |
| 4 | 0.7249 | 75.35% | 75.46% |
| **5** | **0.5873** | **76.88%** | **77.18%** |
| 6 | 0.4935 | 76.53% | 76.78% |
| 7 | 0.4393 | 76.53% | 76.64% |

Per-class held-out test metrics for the final refitted model:

| Category | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Addiction | 0.761 | 0.788 | 0.774 | 198 |
| Alcoholism | 0.855 | 0.829 | 0.842 | 199 |
| Anxiety | 0.744 | 0.740 | 0.742 | 204 |
| Asperger's | 0.702 | 0.742 | 0.722 | 159 |
| Bipolar | 0.770 | 0.688 | 0.727 | 205 |
| Borderline Personality | 0.693 | 0.652 | 0.672 | 204 |
| Depression | 0.535 | 0.529 | 0.532 | 204 |
| Neutral | 0.944 | 0.944 | 0.944 | 198 |
| Schizophrenia | 0.783 | 0.776 | 0.779 | 205 |
| Self Harm | 0.737 | 0.772 | 0.754 | 149 |
| Suicidal Thought | 0.611 | 0.676 | 0.642 | 204 |

The BanglaBERT result uses the same test split but a validation-selected recipe; the TF-IDF rows are historical reference baselines. Depression (F1 0.532) and Suicidal Thought (F1 0.642) remain the hardest categories, and Depression is most often confused with Suicidal Thought. The test set has 2,129 rows, so differences under roughly one percentage point should be treated cautiously. The dataset contains Bengali translations of English posts and the split is by row because writer identifiers are unavailable; performance on naturally written Bengali and Banglish remains unmeasured.

## Project map

| Path | Responsibility |
|---|---|
| [app.py](app.py) | Streamlit BanglaBERT demo, input form, and prediction display. |
| [project.py](project.py) | Command dispatcher and shared paths, model names, and provenance checks. |
| [project_config.json](project_config.json) | Workbook, model, report, pretrained checkpoint, and training settings. Relative paths resolve from the project root. |
| [bmhd/train.py](bmhd/train.py) | `clean_bmhd`, `split_data`, historical TF-IDF builders, BanglaBERT validation/refit workflow, and report writing. |
| [bmhd/banglabert_model.py](bmhd/banglabert_model.py) | Normalization, head+tail tokenization, training scheduler/early stopping, and local-only inference. |
| [bmhd/analyze.py](bmhd/analyze.py) | Error exports from the saved model on the held-out split. |
| [bmhd/__init__.py](bmhd/__init__.py) | Marks the training and analysis code as a Python package. |
| [scripts/bootstrap.ps1](scripts/bootstrap.ps1) and root `.bat` files | Windows setup and launch, including CUDA PyTorch detection. |
| [requirements.txt](requirements.txt), [requirements-lock.txt](requirements-lock.txt), [requirements-gpu.txt](requirements-gpu.txt) | Direct dependencies, locked environment, and optional CUDA wheels. |
| [tests/test_workflow.py](tests/test_workflow.py) and [.github/workflows/checks.yml](.github/workflows/checks.yml) | Synthetic tests and the Windows CI job. No private workbook is needed. |
| `data/`, `models/`, `reports/` | Local workbook, generated model artifacts and provenance, and evaluation outputs. |
| [.gitignore](.gitignore) and [.gitattributes](.gitattributes) | Git exclusions and line-ending settings. |

Generated model artifacts and report files are excluded from Git: `models/bmhd_banglabert/`, `models/*.metadata.json`, `reports/banglabert/`, and CSV/JSON/PNG outputs under `reports/`. Keep workbooks and text exports local.

## Next steps

For further work, tune recipe changes only on a validation split rather than repeatedly against the held-out test set. Promising directions include class weighting or logit adjustment for the hardest categories, chunk aggregation for long inputs, multi-seed ensembles, and comparing other multilingual encoders on the same split. When dependencies change, update the direct requirements and regenerate the lock in a clean Python 3.12 environment. Run tests and retrain with the updated lock.

Project team: MD. Tawhidul Islam, Sumona Khatun, and Mahfuza Islam Mim. The team has yet to assign a software license.
