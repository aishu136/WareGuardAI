import streamlit as st
import requests
import io

st.set_page_config(page_title="WareGuardAI", layout="centered")
st.title("📦 WareGuardAI — Kaggle + YOLOv8 + LangGraph")

with st.expander("📥 Download a Kaggle dataset"):
    ds = st.text_input("Kaggle dataset slug", value="zoya77/warehouse-delivery-box-detection-dataset")
    if st.button("Download & Index (docs only)"):
        try:
            r = requests.post("http://localhost:8000/kaggle/download", data={"dataset_slug": ds}, timeout=120)
            if r.ok:
                st.success(r.json())
            else:
                st.error(r.json())
        except Exception as e:
            st.error(str(e))

st.subheader("🔍 Analyze an image")
provider = st.selectbox("Model provider", ["huggingface", "bedrock"])
uploaded = st.file_uploader("Upload an image (jpg/png)", type=["jpg", "jpeg", "png"])

if uploaded:
    st.image(uploaded, caption="Uploaded", use_column_width=True)
    if st.button("Run pipeline"):
        files = {"file": (uploaded.name, uploaded.getvalue())}
        data = {"model_provider": provider}
        try:
            r = requests.post("http://localhost:8000/process", files=files, data=data, timeout=180)
            if r.headers.get("content-type","").startswith("application/json"):
                js = r.json()
                if r.ok:
                    st.success("Processed ✅")
                    st.write("**Detections**", js.get("detections"))
                    st.write("**Summary**", js.get("reasoning",{}).get("summary"))
                    st.write("**Similar Context**")
                    st.code(js.get("reasoning",{}).get("context") or "None")
                    st.write("**Reasoning**", js.get("reasoning",{}).get("reason"))
                    st.write("**Actions**", js.get("reasoning",{}).get("actions"))
                else:
                    st.error(js)
            else:
                st.error(f"Non-JSON from server:\n{r.text[:800]}")
        except Exception as e:
            st.error(str(e))
