# Team workflow

1. Clone the repository or download and extract its ZIP.
2. Install Python 3.12 x64 with its Windows Python launcher.
3. Obtain BMHD.xlsx through the team's approved dataset source and place it in `data/`.
4. Double-click `run_demo_windows.bat`. First launch installs dependencies and trains.
5. Make changes on a feature branch. Run the synthetic tests before opening a pull request:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/bootstrap.ps1 -Action test
```

Use `-Action check` to validate your real workbook and model provenance. Use `-Action analyze`
to export errors from the saved model's held-out split. These row-level reports stay local.

To change the dataset or artifact location, edit `project_config.json`. To change features,
classifier, cleaning, or split policy, edit `train_baseline.py` and update tests/docs together.
The next launcher run detects those changes and retrains. Keep the app's explanatory text
aligned with any new model family or dataset schema.

`requirements.txt` lists direct dependencies; Windows setup uses `requirements-lock.txt`.
Update both deliberately in a Python 3.12 environment, regenerate the lock with
`python -m pip freeze`, run the tests, retrain, and compare metrics before merging.
Do not hand-edit a local model's provenance to bypass retraining.

Never commit workbooks, trained artifacts, credentials, submitted texts, or row-level
prediction exports. The public repository has no assigned software license yet; agree
on one with the team before granting reuse rights. Dataset terms are separate.
