"""Train and evaluate BanglaBERT on BMHD; retain historical TF-IDF builders."""
import json
import time

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from project import CONFIG, DATA_PATH, MODEL_PATH, REPORT_DIR, training_inputs, write_metadata
from .banglabert_model import fit_model

MODEL_DIR = MODEL_PATH.parent
RANDOM_STATE = 42
TEST_SIZE = 0.20
REQUIRED_COLUMNS = ["Mental_State", "Bengali_Description", "English_Description"]


def clean_bmhd(df: pd.DataFrame):
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")
    if df[REQUIRED_COLUMNS].isna().any().any():
        raise ValueError("Missing values found in required columns. Review before training.")

    data = df[REQUIRED_COLUMNS].copy()
    for col in REQUIRED_COLUMNS:
        data[col] = data[col].astype(str).str.strip()
    if data[REQUIRED_COLUMNS].eq("").any().any():
        raise ValueError("Blank values found in required columns. Review before training.")
    if data.empty:
        raise ValueError("The dataset has no rows.")

    normalized_text = data["Bengali_Description"].str.replace(r"\s+", " ", regex=True).str.strip()
    grouped = pd.DataFrame(
        {"normalized_text": normalized_text, "label": data["Mental_State"]}
    ).groupby("normalized_text")["label"].agg(n_labels="nunique", count="size")

    conflicting_texts = set(grouped.index[grouped["n_labels"] > 1])
    conflict_mask = normalized_text.isin(conflicting_texts)
    conflict_rows_removed = int(conflict_mask.sum())

    data = data.loc[~conflict_mask].copy()
    data["_normalized_text"] = (
        data["Bengali_Description"].str.replace(r"\s+", " ", regex=True).str.strip()
    )
    before_dedup = len(data)
    data = data.drop_duplicates(subset="_normalized_text").drop(columns="_normalized_text")
    same_label_duplicate_rows_removed = before_dedup - len(data)
    data = data.reset_index(drop=True)

    audit = {
        "raw_rows": int(len(df)),
        "clean_rows": int(len(data)),
        "conflicting_text_groups": int(len(conflicting_texts)),
        "rows_removed_due_to_conflicting_labels": conflict_rows_removed,
        "same_label_duplicate_rows_removed": int(same_label_duplicate_rows_removed),
        "class_counts_after_cleaning": {
            str(k): int(v) for k, v in data["Mental_State"].value_counts().to_dict().items()
        },
        "input_column": "Bengali_Description",
        "duplicate_policy": (
            "Remove all rows for normalized Bengali texts assigned more than one label; "
            "then keep one row for each remaining normalized Bengali text."
        ),
    }
    return data, audit


def build_features(include_character_ngrams: bool = True):
    transformers = [
        (
            "word_tfidf",
            TfidfVectorizer(
                analyzer="word",
                ngram_range=(1, 2),
                min_df=2,
                max_df=0.98,
                sublinear_tf=True,
                max_features=120_000,
            ),
        )
    ]
    if include_character_ngrams:
        transformers.append(
            (
                "char_tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(2, 5),
                    min_df=2,
                    sublinear_tf=True,
                    max_features=180_000,
                ),
            )
        )
    return FeatureUnion(transformers)


def build_model(kind="svm"):
    classifiers = {
        "logistic": LogisticRegression(C=1.0, max_iter=1000, random_state=RANDOM_STATE),
        "svm": LinearSVC(C=1.0, random_state=RANDOM_STATE),
    }
    return Pipeline([("features", build_features()), ("classifier", classifiers[kind])])


def split_data(clean):
    return train_test_split(
        clean["Bengali_Description"], clean["Mental_State"],
        test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=clean["Mental_State"],
    )


def main():
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Place the BMHD workbook at {DATA_PATH} before training.")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    inputs = training_inputs()
    clean, audit = clean_bmhd(pd.read_excel(DATA_PATH))
    X_train, X_test, y_train, y_test = split_data(clean)

    labels = sorted(clean["Mental_State"].unique())
    experiment_rows = []
    model_reports = {}
    final_model = None
    validation_summary = None
    settings = CONFIG["training"]
    validation_size = float(settings.get("validation_size", 0.0) or 0.0)

    for experiment_name in ["BanglaBERT fine-tuned on BMHD"]:
        model = None
        work_started = time.time()
        if validation_size > 0:
            X_fit, X_val, y_fit, y_val = train_test_split(
                X_train, y_train, test_size=validation_size,
                random_state=RANDOM_STATE, stratify=y_train,
            )
            validation_started = time.time()
            validation_model = fit_model(X_fit, y_fit, validation=(X_val, y_val))
            validation_seconds = round(time.time() - validation_started, 2)
            best_epochs = int(validation_model.best_epoch)
            validation_summary = {
                "fit_rows": int(len(X_fit)),
                "validation_rows": int(len(X_val)),
                "selection_metric": settings.get("selection_metric", "macro_f1"),
                "best_epoch": best_epochs,
                "best_val_score": validation_model.best_val_macro_f1,
                "epochs": validation_model.training_history,
                "seconds": validation_seconds,
            }
            print(f"Validation finished in {validation_seconds}s; best epoch: {best_epochs}; "
                  f"best val {validation_summary['selection_metric']}: "
                  f"{validation_model.best_val_macro_f1:.4f}", flush=True)
            if settings.get("refit_full_train", True):
                original_epochs = settings["epochs"]
                settings["epochs"] = best_epochs
                print(f"Refitting best checkpoint recipe on all {len(X_train)} training rows "
                      f"for {best_epochs} epochs...", flush=True)
                try:
                    model = fit_model(X_train, y_train)
                finally:
                    settings["epochs"] = original_epochs
            else:
                model = validation_model
        else:
            model = fit_model(X_train, y_train)

        predictions = model.predict(X_test)
        elapsed = round(time.time() - work_started, 2)
        report = classification_report(
            y_test, predictions, labels=labels, output_dict=True, zero_division=0
        )
        accuracy = float(accuracy_score(y_test, predictions))
        macro_f1 = float(f1_score(y_test, predictions, average="macro"))
        weighted_f1 = float(f1_score(y_test, predictions, average="weighted"))
        experiment_rows.append(
            {
                "experiment": experiment_name,
                "classifier": "csebuetnlp/banglabert + sequence classification head",
                "accuracy": accuracy,
                "macro_f1": macro_f1,
                "weighted_f1": weighted_f1,
                "training_and_evaluation_seconds": elapsed,
            }
        )
        model_reports[experiment_name] = {
            "accuracy": accuracy,
            "macro_f1": macro_f1,
            "weighted_f1": weighted_f1,
            "classification_report": report,
        }
        final_model = model
        final_predictions = predictions
        final_report = report
        final_elapsed = elapsed

    pd.DataFrame(experiment_rows).to_csv(REPORT_DIR / "feature_comparison.csv", index=False)
    results = {
        "selected_model": "csebuetnlp/banglabert fine-tuned on BMHD",
        "input_column": "Bengali_Description",
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
        "stratified_split": True,
        "training_config": dict(settings),
        "validation": validation_summary,
        "experiments": model_reports,
        "selected_model_results": {
            "accuracy": accuracy,
            "macro_f1": macro_f1,
            "weighted_f1": weighted_f1,
            "training_and_evaluation_seconds": final_elapsed,
            "labels": labels,
            "classification_report": final_report,
            "confusion_matrix": confusion_matrix(y_test, final_predictions, labels=labels).tolist(),
        },
    }
    final_model.save(MODEL_PATH)
    (REPORT_DIR / "dataset_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (REPORT_DIR / "baseline_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    class_rows = []
    for label in labels:
        row = final_report[label]
        class_rows.append(
            {
                "label": label,
                "precision": row["precision"],
                "recall": row["recall"],
                "f1_score": row["f1-score"],
                "support": int(row["support"]),
            }
        )
    pd.DataFrame(class_rows).to_csv(REPORT_DIR / "per_class_metrics.csv", index=False)
    pd.DataFrame(
        confusion_matrix(y_test, final_predictions, labels=labels), index=labels, columns=labels
    ).to_csv(REPORT_DIR / "confusion_matrix.csv")
    train_indices = set(X_train.index)
    clean["split"] = ["train" if i in train_indices else "test" for i in clean.index]
    clean[["Mental_State", "split"]].to_csv(REPORT_DIR / "split_manifest.csv", index=False)
    write_metadata(inputs)

    print("BMHD BanglaBERT fine-tuning complete")
    print(f"Raw rows: {audit['raw_rows']}")
    print(f"Clean rows: {audit['clean_rows']}")
    print(f"Conflicting text groups removed: {audit['conflicting_text_groups']}")
    print(f"Accuracy: {results['selected_model_results']['accuracy']:.4f}")
    print(f"Macro-F1: {results['selected_model_results']['macro_f1']:.4f}")
    print(f"Weighted-F1: {results['selected_model_results']['weighted_f1']:.4f}")
    print(pd.DataFrame(experiment_rows).to_string(index=False))
    print(f"Model saved to: {MODEL_PATH}")


if __name__ == "__main__":
    main()
