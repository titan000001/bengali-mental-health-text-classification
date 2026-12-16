import joblib
import streamlit as st

from project import MODEL_NAMES, MODEL_PATH, METADATA_PATH, model_status

st.set_page_config(page_title="Bengali text classification", layout="centered")


@st.cache_resource(max_entries=1)
def load_baselines(model_modified_ns, metadata_modified_ns):
    valid, reason = model_status()
    if not valid:
        raise ValueError(reason)
    return joblib.load(MODEL_PATH)


st.title("Bengali mental-health text classification")
st.caption("BMHD research demo · TF-IDF baselines")
st.warning(
    "Outputs describe BMHD dataset categories and are for research demonstrations. "
    "Do not use them for diagnosis or risk assessment. Use synthetic text without identifying details."
)

try:
    models = load_baselines(MODEL_PATH.stat().st_mtime_ns, METADATA_PATH.stat().st_mtime_ns)
except Exception as exc:
    st.error(f"Could not load the baselines. Run run_demo_windows.bat to prepare them. {exc}")
    st.stop()

with st.form("classification"):
    kind = st.selectbox("Model", options=list(MODEL_NAMES), format_func=MODEL_NAMES.get)
    sample = st.text_area("Bengali text", height=180, max_chars=10000)
    submitted = st.form_submit_button("Classify text", type="primary", width="stretch")

if submitted:
    text = sample.strip()
    if len(text) < 3:
        st.info("Enter a longer Bengali text sample.")
    else:
        model = models[kind]
        features = model.named_steps["features"].transform([text])
        if features.nnz == 0:
            st.info("The selected model recognized none of the text features. Try a different Bengali sample.")
        else:
            prediction = model.named_steps["classifier"].predict(features)[0]
            st.success(f"Predicted dataset category: {prediction}")
