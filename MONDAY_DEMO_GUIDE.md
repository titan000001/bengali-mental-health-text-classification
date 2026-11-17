# Monday demonstration guide

## What to show (5–7 minutes)

1. Open `PROJECT_STATUS.md` and explain that the BMHD workbook has 10,672 records and 11 dataset categories.
2. Show `reports/dataset_audit.json` or the progress report: six duplicated Bengali-text groups had conflicting labels, so all 12 rows in those groups were excluded; 17 same-label duplicate rows were also removed. The baseline uses 10,643 records.
3. Show `reports/feature_comparison.csv`: compare word-only TF-IDF with word + character TF-IDF using the same Linear SVM and same 80/20 stratified split.
4. Launch the Streamlit interface and enter the three synthetic examples below.
5. Explain the limitations: BMHD Bengali text is translated from English Reddit posts; labels are dataset categories, not diagnoses; external validation and the hard-negative experiment are still pending.

## Windows setup

1. Extract the ZIP.
2. Copy `BMHD.xlsx` into `data`.
3. Open Command Prompt in the extracted project folder.
4. Run:

```bat
run_demo_windows.bat
```

The launcher installs locked dependencies and automatically trains if the model is absent or its recorded inputs changed. Install Python 3.12 x64 with the Python launcher first.

## Synthetic demo inputs

These are newly written examples, not copied from the dataset. They are for testing the interface only; do not treat the predicted output as ground truth.

- `আজ আবহাওয়া খুব সুন্দর। বাইরে হাঁটতে ভালো লাগছে।`
- `আজ বিশ্ববিদ্যালয়ে ক্লাস ছিল এবং পরে বন্ধুদের সঙ্গে দেখা করেছি।`
- `আমি দীর্ঘদিন ধরে উদ্বেগ অনুভব করছি এবং প্রতিদিন খুব দুশ্চিন্তা হচ্ছে।`

## Suggested explanation to the instructor

"We inspected the BMHD dataset and built an initial 11-category Bengali text classifier. We identified repeated text entries, including six text groups with conflicting labels, and excluded those before the first experiment. Using the same stratified 80/20 split, we compared word-level TF-IDF with word-plus-character TF-IDF under Linear SVM. Adding character n-grams improved accuracy from 62.33% to 69.80% and macro-F1 from 62.20% to 69.97%. The next step is error analysis and external validation. We are treating the broader false-positive robustness question as a separate research experiment, not as something already demonstrated by this baseline."

## Important

- Do not call the output a diagnosis.
- Do not paste real people's identifiable or sensitive text into a classroom demonstration.
- Do not claim the research gap is proven yet.
- The current model is trained on translated Bengali text; Banglish performance has not been tested.
