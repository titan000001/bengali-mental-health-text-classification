"""Recreate the held-out split and export saved BanglaBERT prediction errors."""
import numpy as np
import pandas as pd

from project import DATA_PATH, MODEL_PATH, REPORT_DIR, model_status
from .banglabert_model import load_model
from .train import clean_bmhd, split_data


def main():
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}. Place BMHD.xlsx in data first.")

    valid, reason = model_status()
    if not valid:
        raise ValueError(reason + " Run train_windows.bat first.")

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    clean, _ = clean_bmhd(pd.read_excel(DATA_PATH))
    _, X_test, _, y_test = split_data(clean)
    model = load_model(MODEL_PATH)
    print("Evaluating saved BanglaBERT on the matching held-out split...")
    scores = model.decision_function(X_test)
    predictions = model.classes_[scores.argmax(axis=1)]

    rows = pd.DataFrame({
        "cleaned_row_index": X_test.index,
        "text": X_test.to_numpy(),
        "actual_label": y_test.to_numpy(),
        "predicted_label": predictions,
    })
    rows["correct"] = rows["actual_label"].to_numpy() == predictions
    # Class logits are not calibrated probabilities or clinical risk scores.
    if scores.ndim == 1:
        rows["top_score_margin"] = 2 * np.abs(scores)
    else:
        top_two = np.partition(scores, -2, axis=1)[:, -2:]
        rows["top_score_margin"] = top_two.max(axis=1) - top_two.min(axis=1)

    errors = rows.loc[~rows["correct"]].copy()
    target_pair = {"Depression", "Suicidal Thought"}
    pair = errors.loc[
        errors["actual_label"].isin(target_pair)
        & errors["predicted_label"].isin(target_pair)
    ].copy()
    for filename, frame in (
        ("test_set_predictions.csv", rows),
        ("misclassified_examples.csv", errors),
        ("depression_suicidal_confusions.csv", pair),
    ):
        frame.to_csv(REPORT_DIR / filename, index=False, encoding="utf-8-sig")
    print(f"Saved BanglaBERT: {len(errors)} errors, including {len(pair)} "
          "Depression/Suicidal Thought confusions.")
    print("Reminder: top_score_margin is a class-logit gap, not a probability.")


if __name__ == "__main__":
    main()
