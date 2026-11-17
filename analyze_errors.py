"""Recreate the BMHD baseline split and export test-set prediction errors.

Run from the project root with the project's virtual environment activated:
    python analyze_errors.py

The script uses the same cleaning, stratified split, and word + character
TF-IDF LinearSVC configuration as train_baseline.py.
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from train_baseline import DATA_PATH, REPORT_DIR, clean_bmhd, TEST_SIZE, RANDOM_STATE
from project import MODEL_PATH, model_status


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}\n"
            "Place BMHD.xlsx in the project's data folder first."
        )

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    raw = pd.read_excel(DATA_PATH)
    clean, _ = clean_bmhd(raw)

    X = clean["Bengali_Description"]
    y = clean["Mental_State"]
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    valid, reason = model_status()
    if not valid:
        raise ValueError(reason + " Run train_windows.bat first.")
    model = joblib.load(MODEL_PATH)
    print("Evaluating the saved baseline on the matching held-out split...")
    predictions = model.predict(X_test)

    test_rows = clean.loc[X_test.index, ["Mental_State", "Bengali_Description"]].copy()
    test_rows.insert(0, "cleaned_row_index", X_test.index)
    test_rows.rename(
        columns={
            "Mental_State": "actual_label",
            "Bengali_Description": "text",
        },
        inplace=True,
    )
    test_rows["predicted_label"] = predictions
    test_rows["correct"] = test_rows["actual_label"].to_numpy() == predictions

    # LinearSVC decision scores are margins, not calibrated probabilities.
    scores = model.decision_function(X_test)
    if scores.ndim == 1:
        test_rows["top_score_margin"] = 2 * np.abs(scores)
    else:
        top_two = np.partition(scores, -2, axis=1)[:, -2:]
        test_rows["top_score_margin"] = top_two.max(axis=1) - top_two.min(axis=1)

    all_path = REPORT_DIR / "test_set_predictions.csv"
    errors_path = REPORT_DIR / "misclassified_examples.csv"
    pair_path = REPORT_DIR / "depression_suicidal_confusions.csv"

    test_rows.to_csv(all_path, index=False, encoding="utf-8-sig")
    errors = test_rows.loc[~test_rows["correct"]].copy()
    errors.to_csv(errors_path, index=False, encoding="utf-8-sig")

    target_pair = {"Depression", "Suicidal Thought"}
    pair_errors = errors.loc[
        errors["actual_label"].isin(target_pair)
        & errors["predicted_label"].isin(target_pair)
    ].copy()
    pair_errors.to_csv(pair_path, index=False, encoding="utf-8-sig")

    print("\nError analysis exports created:")
    print(f"  All test predictions: {all_path}")
    print(f"  All misclassified examples: {errors_path} ({len(errors)} rows)")
    print(f"  Depression/Suicidal Thought confusions: {pair_path} ({len(pair_errors)} rows)")
    print("\nReminder: top_score_margin is an SVM score margin, not a probability.")


if __name__ == "__main__":
    main()
