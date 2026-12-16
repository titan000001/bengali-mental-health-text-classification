"""Train and evaluate two sparse TF-IDF baselines on BMHD."""
import json
import time
from tempfile import TemporaryDirectory

import joblib
from threadpoolctl import threadpool_limits

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from project import DATA_PATH, MODEL_PATH, REPORT_DIR, MODEL_NAMES, training_inputs, write_metadata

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

    inputs = training_inputs()
    clean, audit = clean_bmhd(pd.read_excel(DATA_PATH))
    X_train, X_test, y_train, y_test = split_data(clean)
    labels = sorted(clean["Mental_State"].unique())
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    models, summaries = {}, []
    results = {
        "inputs": inputs,
        "dataset_audit": audit,
        "split": {"train_rows": len(X_train), "test_rows": len(X_test),
                  "test_size": TEST_SIZE, "random_state": RANDOM_STATE,
                  "stratified": True},
        "experiments": {},
    }

    for key, name in MODEL_NAMES.items():
        print(f"Training {name}...", flush=True)
        started = time.perf_counter()
        model = build_model(key)
        with threadpool_limits(limits=1):
            model.fit(X_train, y_train)
            predictions = model.predict(X_test)
        report = classification_report(
            y_test, predictions, labels=labels, output_dict=True, zero_division=0
        )
        matrix = confusion_matrix(y_test, predictions, labels=labels)
        summary = {
            "model": name,
            "accuracy": float(accuracy_score(y_test, predictions)),
            "macro_f1": float(f1_score(y_test, predictions, average="macro")),
            "weighted_f1": float(f1_score(y_test, predictions, average="weighted")),
            "training_and_evaluation_seconds": round(time.perf_counter() - started, 2),
        }
        models[key] = model
        summaries.append(summary)
        results["experiments"][key] = {
            **summary, "classification_report": report,
            "labels": labels, "confusion_matrix": matrix.tolist(),
        }
        folder = REPORT_DIR / key
        folder.mkdir(exist_ok=True)
        pd.DataFrame([{"label": label, **report[label]} for label in labels]).to_csv(
            folder / "per_class_metrics.csv", index=False
        )
        pd.DataFrame(matrix, index=labels, columns=labels).to_csv(folder / "confusion_matrix.csv")

    pd.DataFrame(summaries).to_csv(REPORT_DIR / "model_comparison.csv", index=False)
    (REPORT_DIR / "dataset_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    (REPORT_DIR / "baseline_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    manifest = clean[["Mental_State"]].assign(split="train")
    manifest.loc[X_test.index, "split"] = "test"
    manifest.to_csv(REPORT_DIR / "split_manifest.csv", index_label="cleaned_row_index")

    with TemporaryDirectory(dir=MODEL_DIR) as temp:
        candidate = MODEL_DIR / temp / MODEL_PATH.name
        joblib.dump(models, candidate)
        candidate.replace(MODEL_PATH)
    write_metadata(inputs)
    print(pd.DataFrame(summaries).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
