# Local model artifacts

Training writes the configured joblib artifact and a matching `.metadata.json` file here.
Both are excluded from Git. Only load joblib artifacts produced locally or received from a trusted team member: joblib loading executes Python code.

The metadata binds the model to the workbook, training/workflow source, configuration,
and scientific package versions. The launcher retrains when these inputs change.
