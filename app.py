import streamlit as st

from project import METADATA_PATH, MODEL_PATH, model_status
from bmhd.banglabert_model import load_model as load_banglabert

st.set_page_config(page_title="Bengali text classification", layout="centered")


@st.cache_resource(max_entries=1)
def load_model(path, metadata_modified_ns):
    valid, reason = model_status()
    if not valid:
        raise ValueError(reason)
    return load_banglabert(path)


st.title("Bengali mental-health text classification")
st.caption("BMHD research demo · Fine-tuned BanglaBERT")
st.warning(
    "Outputs describe BMHD dataset categories and are for research demonstrations. "
    "Do not use them for diagnosis or risk assessment. Use synthetic text without identifying details."
)

try:
    metadata_mtime = METADATA_PATH.stat().st_mtime_ns if METADATA_PATH.exists() else 0
    model = load_model(str(MODEL_PATH), metadata_mtime)
except Exception as exc:
    st.error(f"Could not load BanglaBERT. Run run_demo_windows.bat to prepare it. {exc}")
    st.stop()

with st.form("classification"):
    sample = st.text_area("Bengali text", height=180, max_chars=10000)
    submitted = st.form_submit_button("Classify text", type="primary", width="stretch")

if submitted:
    text = sample.strip()
    if len(text) < 3:
        st.info("Enter a longer Bengali text sample.")
    else:
        prediction = model.predict([text])[0]
        st.success(f"Predicted dataset category: {prediction}")

with st.expander("About this prototype"):
    st.write(
        "The model fine-tunes csebuetnlp/banglabert with a sequence-classification head "
        "on Bengali descriptions from the BMHD workbook, using the authors' normalizer. "
        "Long inputs are truncated at the configured token limit using the start and end of the text."
    )
    st.write(
        "The prototype does not save submitted text. Predictions and performance describe "
        "dataset categories only and are not a diagnosis or risk assessment."
    )
