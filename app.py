import os
import io
import urllib.request
import torch
import streamlit as st
from PIL import Image
import tempfile

from classify import load_model, transform_image, predict_image

# Load once at startup
model, xgb_model = load_model()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
class_names = ['all', 'hem']

st.set_page_config(page_title="Leukemia Classifier", layout="centered")
st.title("🧬 Leukemia Classification (ALL vs HEM)")
st.markdown(
    "Use any of these paths: upload local image, or classify an image from a GitHub raw URL."
)

# --- Input mode selection ---
mode = st.radio("Choose input mode", ["Upload image", "GitHub raw image URL"])

if "selected_image_bytes" not in st.session_state:
    st.session_state.selected_image_bytes = None
    st.session_state.selected_image_name = ""
    st.session_state.selected_image_source = ""

if mode == "Upload image":
    uploaded = st.file_uploader("Choose an image", type=["bmp", "png", "jpg", "jpeg"])
    if uploaded is not None:
        st.session_state.selected_image_bytes = uploaded.getvalue()
        st.session_state.selected_image_name = getattr(uploaded, "name", "uploaded")
        st.session_state.selected_image_source = "upload"

# elif mode == "Browse local folder":
#     folder = st.text_input("Enter local folder path containing images", value="C:/Users/ponjo/Videos/CNMC_2019/test")
#     if folder:
#         if os.path.isdir(folder):
#             images = [f for f in sorted(os.listdir(folder)) if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp"))]
#             if len(images) == 0:
#                 st.warning("No image files found in this folder.")
#             else:
#                 sel = st.selectbox("Choose an image", images)
#                 if sel:
#                     path = os.path.join(folder, sel)
#                     with open(path, "rb") as f:
#                         st.session_state.selected_image_bytes = f.read()
#                     st.session_state.selected_image_name = sel
#                     st.session_state.selected_image_source = path
#         else:
#             st.error("Folder does not exist. Please enter an existing local folder path.")

else:
    st.markdown("[Open GitHub folder with raw images](https://github.com/ponjose004/Leukemia-Classification/blob/main/test_data/){:target=\"_blank\"}")
    st.markdown("#### How to copy raw image link:\n1) Open the GitHub folder link.\n2) Click an image file.\n3) Click **Raw**.\n4) Copy the URL from the browser address bar.\n5) Paste it below and press **Load from URL**.")
    raw_url = st.text_input("Enter GitHub raw image URL", value="https://raw.githubusercontent.com/<user>/<repo>/main/path/to/image.png")
    if st.button("Load from URL"):
        try:
            with urllib.request.urlopen(raw_url) as resp:
                st.session_state.selected_image_bytes = resp.read()
            st.session_state.selected_image_name = os.path.basename(raw_url)
            st.session_state.selected_image_source = raw_url
            st.success("✅ Image loaded successfully from GitHub raw URL.")
        except Exception as e:
            st.error(f"Could not load image from URL: {e}")

selected_image = None
if st.session_state.selected_image_bytes is not None:
    try:
        selected_image = Image.open(io.BytesIO(st.session_state.selected_image_bytes)).convert("RGB")
        st.image(selected_image, caption=st.session_state.selected_image_name, use_column_width=True)
        if st.session_state.selected_image_source:
            st.write(f"📍 Source: `{st.session_state.selected_image_source}`")
    except Exception as e:
        st.error(f"Failed to decode selected image: {e}")
        st.session_state.selected_image_bytes = None

if selected_image is not None:
    if st.button("Classify Selected Image"):
        try:
            st.write("🔍 Running inference…")
            pred = predict_image(selected_image, model, xgb_model, transform_image(), device, class_names)
            st.success(f"✅ Prediction: **{pred.upper()}**")
        except Exception:
            import traceback
            st.error("🚨 Oops, something went wrong during classification!")
            st.code(traceback.format_exc())

st.markdown("---")
st.markdown("### Deployment options (free)")
st.markdown(
    "1) **Streamlit Cloud**: Connect your GitHub repo and deploy.\n2) **Hugging Face Spaces (Streamlit)**: push to repo and run."
)
st.markdown(
    "If your app references local folders, use `st.file_uploader` or GitHub raw URLs for remote files on hosted services"
)
