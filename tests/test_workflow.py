"""Synthetic fixtures only: no workbook or saved artifact required in CI."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import joblib
import pandas as pd

import project
from bmhd.train import build_model, clean_bmhd


def frame(rows):
    return pd.DataFrame(rows, columns=["Mental_State", "Bengali_Description", "English_Description"])


class CleaningTests(unittest.TestCase):
    def test_removes_entire_conflicts_and_normalized_duplicates(self):
        data, audit = clean_bmhd(frame([
            ("A", "একই   লেখা", "one"), ("B", "একই লেখা", "two"),
            ("A", "অন্য লেখা", "three"), ("A", " অন্য লেখা ", "four"),
            ("B", "নতুন লেখা", "five"),
        ]))
        self.assertEqual(len(data), 2)
        self.assertEqual(audit["rows_removed_due_to_conflicting_labels"], 2)
        self.assertEqual(audit["same_label_duplicate_rows_removed"], 1)

    def test_invalid_workbooks_are_rejected(self):
        for invalid in (pd.DataFrame(), frame([]), frame([("A", "  ", "x")]),
                        frame([("A", None, "x")])):
            with self.subTest(shape=invalid.shape), self.assertRaises(ValueError):
                clean_bmhd(invalid)

    def test_pipeline_trains_and_serializes_on_synthetic_text(self):
        texts = ["শান্ত ভালো দিন", "শান্ত ভালো সকাল", "শান্ত সুন্দর দিন", "শান্ত সুন্দর সকাল",
                 "চিন্তা অস্থির রাত", "চিন্তা অস্থির মন", "চিন্তা কঠিন রাত", "চিন্তা কঠিন মন"]
        models = {key: build_model(key).fit(texts, ["A"] * 4 + ["B"] * 4)
                  for key in project.MODEL_NAMES}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.joblib"
            joblib.dump(models, path)
            for key, model in joblib.load(path).items():
                with self.subTest(model=key):
                    self.assertEqual(list(model.predict([texts[0], texts[-1]])), ["A", "B"])


class ProvenanceTests(unittest.TestCase):
    def test_detects_dataset_code_packages_and_model_changes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            dataset, model, metadata = (root / name for name in ("data.xlsx", "model.joblib", "meta.json"))
            for path in (dataset, model):
                path.write_bytes(b"original")
            (root / "bmhd").mkdir()
            for name in ("bmhd/train.py", "project.py", "project_config.json"):
                (root / name).write_text("original", encoding="utf-8")
            with patch.multiple(project, ROOT=root, DATA_PATH=dataset, MODEL_PATH=model, METADATA_PATH=metadata), patch.object(project.importlib.metadata, "version", return_value="test-version"):
                project.write_metadata(project.training_inputs())
                self.assertTrue(project.model_status()[0])
                for path in (dataset, root / "bmhd" / "train.py", root / "project.py", root / "project_config.json", model):
                    original = path.read_bytes()
                    path.write_bytes(b"changed")
                    self.assertFalse(project.model_status()[0], path.name)
                    path.write_bytes(original)
                with patch.object(project.importlib.metadata, "version", return_value="changed"):
                    self.assertFalse(project.model_status()[0])
                metadata.write_text("invalid json", encoding="utf-8")
                self.assertFalse(project.model_status()[0])


class AppTests(unittest.TestCase):
    def test_missing_artifact_shows_actionable_error(self):
        from streamlit.testing.v1 import AppTest
        with patch.object(project, "MODEL_PATH", Path("nonexistent-model.joblib")):
            app = AppTest.from_file(str(project.ROOT / "app.py"), default_timeout=20).run()
        self.assertFalse(app.exception)
        self.assertTrue(app.error)
        self.assertIn("run_demo_windows.bat", app.error[0].value)


if __name__ == "__main__":
    unittest.main()
