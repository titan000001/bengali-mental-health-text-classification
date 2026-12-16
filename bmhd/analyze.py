"""Export held-out errors for both saved TF-IDF classifiers."""
import joblib
import pandas as pd

from project import DATA_PATH, MODEL_PATH, REPORT_DIR, MODEL_NAMES, model_status
from .train import clean_bmhd, split_data


def main():
    valid, reason = model_status()
    if not valid:
        raise ValueError(reason + " Run train_windows.bat first.")

    clean, _ = clean_bmhd(pd.read_excel(DATA_PATH))
    _, X_test, _, y_test = split_data(clean)
    models = joblib.load(MODEL_PATH)
    target_pair = {"Depression", "Suicidal Thought"}
    for key, name in MODEL_NAMES.items():
        predictions = models[key].predict(X_test)
        rows = pd.DataFrame({
            "cleaned_row_index": X_test.index,
            "text": X_test.to_numpy(),
            "actual_label": y_test.to_numpy(),
            "predicted_label": predictions,
        })
        rows["correct"] = rows["actual_label"] == rows["predicted_label"]
        errors = rows.loc[~rows["correct"]]
        pair = errors.loc[errors["actual_label"].isin(target_pair)
                          & errors["predicted_label"].isin(target_pair)]
        folder = REPORT_DIR / key
        folder.mkdir(parents=True, exist_ok=True)
        for filename, frame in (
            ("test_set_predictions.csv", rows),
            ("misclassified_examples.csv", errors),
            ("depression_suicidal_confusions.csv", pair),
        ):
            frame.to_csv(folder / filename, index=False, encoding="utf-8-sig")
        print(f"{name}: {len(errors)} errors, including {len(pair)} Depression/Suicidal Thought confusions.")


if __name__ == "__main__":
    main()
