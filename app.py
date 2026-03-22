# ===============================
# app.py - Glaucoma Detection Dashboard (PyTorch, IDSC2026)
# ===============================

import streamlit as st
import torch
import torch.nn as nn
import numpy as np
from PIL import Image

# ===============================
# 1. Page Configuration
# ===============================
st.set_page_config(
    page_title="Four Piece - Glaucoma Detection IDSC2026",
    layout="wide",
    page_icon="🩺"
)

st.markdown("<h1 style='text-align: center; color: teal;'>Four Piece - Glaucoma Detection Dashboard</h1>", unsafe_allow_html=True)
st.markdown("<h3 style='text-align: center; color: gray;'>International Data Science Challenge 2026 (IDSC2026)</h3>", unsafe_allow_html=True)
st.write("---")
st.markdown("### Retinal Fundus Image Screening")
st.write("Upload a retinal fundus image, and the trained CNN model will predict whether it is **Glaucoma** or **Normal**. Confidence score is also displayed.")

# ===============================
# 2. Define CNN Model (same as training)
# ===============================
class CNNModel(nn.Module):
    def __init__(self):
        super(CNNModel, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128*28*28, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 1)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

# ===============================
# 3. Load Model
# ===============================
@st.cache_resource
def load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CNNModel().to(device)
    model.load_state_dict(torch.load("glaucoma_cnn_model.pth", map_location=device))
    model.eval()
    return model, device

model, device = load_model()

# ===============================
# 4. Preprocess Image
# ===============================
def preprocess_image(image: Image.Image):
    image = image.convert("RGB")
    image = image.resize((224, 224))
    img_array = np.array(image) / 255.0
    img_array = np.transpose(img_array, (2,0,1))  # HWC -> CHW
    tensor = torch.tensor(img_array, dtype=torch.float32).unsqueeze(0).to(device)
    return tensor

# ===============================
# 5. Prediction UI
# ===============================
uploaded_file = st.file_uploader("Upload a retinal image", type=["jpg","jpeg","png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    col1, col2 = st.columns([1,1])
    
    with col1:
        st.image(image, caption="Uploaded Retinal Image", use_container_width=True)
    
    with col2:
        input_tensor = preprocess_image(image)
        with torch.no_grad():
            output = model(input_tensor)
            prob = torch.sigmoid(output).item()
        
        label = "Glaucoma" if prob > 0.5 else "Normal"
        confidence = prob if prob > 0.5 else 1 - prob
        
        # Display prediction
        st.subheader("Prediction Result")
        st.success(f"Predicted Class: {label}")
        st.write(f"Confidence Score: {confidence:.4f}")
        st.progress(int(confidence*100))
        st.write(f"Raw Model Output: {prob:.4f}")
        st.info("This dashboard is for educational and research demonstration only.")
        
# ===============================
# 6. Footer
# ===============================
st.markdown("---")
st.markdown("<p style='text-align:center; color:gray;'>Powered by Four Piece | IDSC2026 | Glaucoma Detection using CNN & PyTorch</p>", unsafe_allow_html=True)