import streamlit as st
from project import MODEL_PATH, METADATA_PATH, model_status
from banglabert_model import load_model as load_banglabert

st.set_page_config(
    page_title="Bengali Text Classification Prototype",
    page_icon="📝",
    layout="centered",
)

@st.cache_resource(max_entries=1)
def load_model(path, modified_ns):
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}. Run `python train_baseline.py` first."
        )
    return load_banglabert(path)

st.title("Bengali mental-health text classification")
st.caption("Academic prototype • BMHD dataset • Fine-tuned BanglaBERT")

st.warning(
    "Research demonstration only. The predicted label represents a category in the "
    "BMHD dataset; it is not a clinical diagnosis or an assessment of a person's health. "
    "Do not enter names or personally identifying information."
)

try:
    valid, reason = model_status()
    if not valid:
        st.error(reason + " Close this app and run run_demo_windows.bat to prepare the current model.")
        st.stop()
    model = load_model(str(MODEL_PATH), METADATA_PATH.stat().st_mtime_ns)
except Exception as exc:
    st.error(f"Could not load the model: {exc}")
    st.stop()

st.markdown("### Enter Bengali text")
text = st.text_area(
    "Text to classify",
    height=180,
    placeholder="এখানে বাংলা লেখা লিখুন...",
    help="BanglaBERT is fine-tuned on Bengali_Description. Text is normalized and truncated to the configured token limit. Banglish performance is unverified.",
)

if st.button("Classify text", type="primary", width="stretch", key="classify"):
    cleaned = text.strip()
    if len(cleaned) < 3:
        st.info("Please enter a longer text sample.")
    else:
        prediction = model.predict([cleaned])[0]
        st.success(f"Predicted dataset category: **{prediction}**")
        st.caption(
            "This is a model prediction against the dataset's existing labels. "
            "It should not be interpreted as a diagnosis, a risk score, or evidence "
            "that the writer has the condition named by the label."
        )

with st.expander("About this prototype"):
    st.write(
        "The model fine-tunes csebuetnlp/banglabert with a sequence-classification head "
        "on Bengali text from the BMHD spreadsheet, using the authors' normalizer. "
        "It is an academic research prototype, not a clinical tool."
    )
    st.write(
        "The prototype does not save submitted text. Predictions and performance "
        "must be evaluated further before any broader use."
    )
