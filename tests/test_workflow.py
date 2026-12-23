"""Synthetic fixtures only: no workbook or saved artifact required in CI."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, MagicMock

import joblib
import pandas as pd

import project
from bmhd import banglabert_model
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
            for name in ("bmhd/train.py", "bmhd/banglabert_model.py", "project.py", "project_config.json"):
                (root / name).write_text("original", encoding="utf-8")
            with patch.multiple(project, ROOT=root, DATA_PATH=dataset, MODEL_PATH=model, METADATA_PATH=metadata), patch.object(project.importlib.metadata, "version", return_value="test-version"):
                project.write_metadata(project.training_inputs())
                self.assertTrue(project.model_status()[0])
                for path in (dataset, root / "bmhd" / "train.py", root / "bmhd" / "banglabert_model.py",
                             root / "project.py", root / "project_config.json", model):
                    original = path.read_bytes()
                    path.write_bytes(b"changed")
                    self.assertFalse(project.model_status()[0], path.name)
                    path.write_bytes(original)
                with patch.object(project.importlib.metadata, "version", return_value="changed"):
                    self.assertFalse(project.model_status()[0])
                metadata.write_text("invalid json", encoding="utf-8")
                self.assertFalse(project.model_status()[0])


class BanglaBertTests(unittest.TestCase):
    def test_training_accumulates_and_flushes_partial_batch(self):
        import torch
        from transformers import BatchEncoding, ElectraConfig, ElectraForSequenceClassification

        model = ElectraForSequenceClassification(ElectraConfig(
            vocab_size=32, embedding_size=8, hidden_size=8, num_hidden_layers=1,
            num_attention_heads=2, intermediate_size=16, num_labels=2,
        ))
        tokenizer = MagicMock(side_effect=lambda texts, **kwargs: BatchEncoding({
            "input_ids": torch.tensor([[2, 5, 3]] * len(texts)),
            "attention_mask": torch.ones(len(texts), 3, dtype=torch.long),
        }))
        settings = {"epochs": 1, "batch_size": 1, "max_length": 128,
                    "learning_rate": 2e-5, "gradient_accumulation_steps": 8,
                    "mixed_precision": True, "gradient_checkpointing": True,
                    "scheduler": "none", "seed": 42}
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
        before = model.classifier.out_proj.weight.detach().clone()
        with patch.dict(banglabert_model.CONFIG, {"training": settings}), \
             patch("transformers.AutoTokenizer.from_pretrained", return_value=tokenizer), \
             patch("transformers.AutoModelForSequenceClassification.from_pretrained", return_value=model), \
             patch.object(banglabert_model, "normalize_texts", side_effect=list), \
             patch("torch.cuda.is_available", return_value=False), \
             patch("torch.optim.AdamW", return_value=optimizer), \
             patch.object(optimizer, "step", wraps=optimizer.step) as step:
            classifier = banglabert_model.fit_model(["text"] * 10, ["A", "B"] * 5)
        self.assertEqual(step.call_count, 2)
        self.assertFalse(torch.equal(before, model.classifier.out_proj.weight))
        self.assertFalse(classifier.model.training)
        self.assertTrue(model.is_gradient_checkpointing)

    def test_head_tail_truncation_keeps_both_ends(self):
        class DummyTokenizer:
            def __call__(self, texts, **kwargs):
                return {"input_ids": [[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]] * len(texts)}

        trimmed = banglabert_model._encode_head_tail(DummyTokenizer(), ["x"], 6)
        self.assertEqual(trimmed, [[1, 2, 3, 8, 9, 10]])

    def test_directory_digest_detects_weights_and_tokenizer_changes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "model.safetensors").write_bytes(b"weights")
            before = project.digest(root)
            (root / "tokenizer.json").write_bytes(b"tokenizer")
            self.assertNotEqual(before, project.digest(root))
            before = project.digest(root)
            (root / "model.safetensors").write_bytes(b"changed")
            self.assertNotEqual(before, project.digest(root))

    def test_normalizer_is_used_for_every_text(self):
        normalizer = MagicMock()
        normalizer.normalize.side_effect = lambda text: text.strip()
        with patch.dict("sys.modules", {"normalizer": normalizer}):
            self.assertEqual(banglabert_model.normalize_texts([" বাংলা ", " লেখা "]), ["বাংলা", "লেখা"])
        self.assertEqual(normalizer.normalize.call_count, 2)

    def test_local_loader_and_label_mapping(self):
        transformers = MagicMock()
        model = transformers.AutoModelForSequenceClassification.from_pretrained.return_value
        model.config.num_labels = 2
        model.config.id2label = {0: "A", 1: "B"}
        model.config.bmhd_max_length = 128
        model.config.bmhd_batch_size = 4
        with patch.dict("sys.modules", {"transformers": transformers}):
            classifier = banglabert_model.load_model("local-model")
        transformers.AutoModelForSequenceClassification.from_pretrained.assert_called_once_with(
            "local-model", local_files_only=True,
        )
        transformers.AutoTokenizer.from_pretrained.assert_called_once_with(
            "local-model", local_files_only=True,
        )
        import numpy as np
        with patch.object(classifier, "decision_function", return_value=np.array([[1., 3.], [4., 2.]])):
            self.assertEqual(list(classifier.predict(["এক", "দুই"])), ["B", "A"])
        self.assertEqual(classifier.max_length, 128)
        classifier.save("output")
        model.save_pretrained.assert_called_once_with("output", safe_serialization=True)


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
