# Local model artifacts

Training writes `bmhd_banglabert/` with fine-tuned safetensors weights, model
configuration, and tokenizer files, plus `bmhd_banglabert.metadata.json` beside it.
These artifacts are excluded from Git. Inference uses only this local fine-tuned
checkpoint. The old `bmhd_linear_svm.joblib`, if present, is a historical artifact.

The metadata binds the model to the workbook, training/workflow source, configuration,
and scientific package versions. The launcher retrains when these inputs change.
The artifact digest covers all files in the saved model directory, including the tokenizer.
