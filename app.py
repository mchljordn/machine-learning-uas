"""Demo Streamlit: skrining dini disleksia dari tulisan tangan.
Membandingkan prediksi MobileNetV2 dan EfficientNetB0 (fine-tuned) berdampingan.
Jalankan: streamlit run app.py
"""
import os
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image, ImageOps
from preprocess import preprocess_letter

CLASSES = ["Corrected", "Normal", "Reversal"]
HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = {  # nama tampilan -> file TorchScript hasil finetune.ipynb
    "MobileNetV2": "model_mobilenet_v2.pt",
    "EfficientNetB0": "model_efficientnet_b0.pt",
}


@st.cache_resource
def load_model(filename):
    return torch.jit.load(os.path.join(HERE, filename), map_location="cpu").eval()


st.set_page_config(page_title="Skrining Disleksia", layout="wide")
st.title("Skrining Dini Disleksia dari Tulisan Tangan")
st.caption("Upload gambar satu huruf. Dua model memprediksi Normal / Reversal / Corrected secara berdampingan.")
st.warning("Alat bantu skrining per huruf, bukan alat diagnosis. Diagnosis disleksia tetap oleh tenaga profesional.")

missing = [f for f in MODELS.values() if not os.path.exists(os.path.join(HERE, f))]
if missing:
    st.error(f"File model belum ada: {', '.join(missing)}. Jalankan dulu finetune.ipynb sampai selesai.")
    st.stop()

file = st.file_uploader("Gambar huruf", type=["png", "jpg", "jpeg"])

if file:
    img = Image.open(file)
    mode = st.radio("Pra-pemrosesan", ["Otomatis (foto kertas: crop huruf)", "Lama (resize langsung)"], horizontal=True)
    if mode.startswith("Otomatis"):
        try:
            arr = preprocess_letter(img)  # 28x28 float [0,1], putih di hitam
        except ValueError:
            st.error("Huruf tidak ditemukan di gambar. Coba foto lebih dekat dan kontras.")
            st.stop()
        small = Image.fromarray((arr * 255).astype(np.uint8))
        x = torch.from_numpy(arr).view(1, 1, 28, 28)
    else:
        img = img.convert("L")
        if np.asarray(img).mean() > 127:
            img = ImageOps.invert(img)
        small = img.resize((28, 28))
        x = torch.from_numpy(np.asarray(small, dtype=np.float32) / 255).view(1, 1, 28, 28)

    probs = {}
    with torch.no_grad():
        for name, filename in MODELS.items():
            probs[name] = torch.softmax(load_model(filename)(x), 1)[0].numpy()

    col_img, *cols = st.columns([1] + [2] * len(MODELS))
    col_img.image(small.resize((140, 140), Image.NEAREST), caption="Input 28x28")
    for col, (name, p) in zip(cols, probs.items()):
        col.subheader(name)
        col.metric("Prediksi", CLASSES[int(p.argmax())], f"{p.max():.1%}")
        col.bar_chart(pd.DataFrame({"probabilitas": p}, index=CLASSES))

    preds = {name: CLASSES[int(p.argmax())] for name, p in probs.items()}
    if len(set(preds.values())) == 1:
        st.success(f"Kedua model sepakat: **{next(iter(preds.values()))}**")
    else:
        st.info("Kedua model berbeda pendapat: " + ", ".join(f"{n} → **{c}**" for n, c in preds.items()))
