# Monday progress checkpoint — 16 November 2026

**Student:** MD. Tawhidul Islam
**Project:** Bengali Mental-Health Text Classification using NLP and Machine Learning

## Completed

- Obtained and inspected the BMHD Excel workbook (10,672 rows; three columns).
- Confirmed the 11 existing dataset categories and their class distribution.
- Found 23 repeated normalized Bengali-text groups, including six groups with conflicting labels.
- Removed all rows in the six conflicting groups and removed repeated same-label entries, leaving 10,643 records.
- Trained a first baseline using word- and character-level TF-IDF features with Linear SVM.
- Evaluated using a stratified 80/20 split (random state 42).
- Saved a baseline model, class-level metrics, confusion matrix, and split manifest.
- Prepared a Streamlit demonstration interface.

## Preliminary baseline

| Metric | Result |
|---|---:|
| Accuracy | 69.80% |
| Macro-F1 | 69.97% |
| Weighted-F1 | 69.79% |

## Important limitations

- The model predicts BMHD dataset categories, not clinical diagnoses.
- The Bengali text is translated; performance on naturally written Bengali/Banglish is not established.
- A row-level split was used because user identifiers are unavailable.
- The external hard-negative dataset and annotation protocol remain to be verified.
- The full baseline and error exports have been reproduced locally. The Windows launcher and synthetic regression suite are verified on Python 3.12; other team machines still need a first-run check.

## Immediate next steps

1. Reproduce the baseline on a team member's computer.
2. Launch and test the local Streamlit interface using non-identifying sample text.
3. Review the confusion matrix and misclassified examples without publishing sensitive text.
4. Inspect an external Bangla negative-sentiment dataset and draft the annotation guide.
5. Conduct a small annotation pilot only after all team members understand the categories.
