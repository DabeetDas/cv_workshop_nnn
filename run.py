import streamlit as st
from streamlit_drawable_canvas import st_canvas
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image

# -----------------------
# 1️⃣ Define your model architecture
# -----------------------
# ⚠️ This must match exactly what you used during training.
# Example: simple CNN for MNIST digits

class NeuralNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1,32,kernel_size=(3,3))
        self.pool1 = nn.MaxPool2d(kernel_size=(2,2))
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=(3,3))
        self.pool2 = nn.MaxPool2d(kernel_size=(2,2))
        self.fc1 = nn.Linear(64 * 5 * 5, 128)
        self.fc2 = nn.Linear(128, 10)
    
    def forward(self,x):
        x = F.relu(self.conv1(x))
        x = self.pool1(x)
        x = F.relu(self.conv2(x))
        x = self.pool2(x)
        x = torch.flatten(x,1)
        x = F.relu(self.fc1(x))
        # The output of this layer will be softmaxed for final prediction
        x = self.fc2(x) 
        return x

# -----------------------
# 2️⃣ Load trained model weights
# -----------------------
# (Assuming "best_model.pth" is in the same directory)
try:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = NeuralNetwork().to(device)
    model.load_state_dict(torch.load("best_model.pth", map_location=device))
    model.eval()
except FileNotFoundError:
    st.error("Model weights file (best_model.pth) not found. Please make sure it's in the same directory.")
    st.stop()
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()


# -----------------------
# 3️⃣ Streamlit UI & Drawing Logic
# -----------------------
st.set_page_config(page_title="Digit Recognizer", page_icon="✏️", layout="centered")

# Adopting UI layout from the new example
st.title('My Digit Recognizer (PyTorch)')
st.markdown('''
Try to write a digit!
''')

# Adopting SIZE and Draw/Delete switch from the new example
SIZE = 192
mode = st.checkbox("Draw (or Delete)?", True)

# Create the canvas using the new size and drawing mode logic
canvas_result = st_canvas(
    fill_color='#000000',
    stroke_width=25, # Keeping the thicker stroke for better model performance
    stroke_color='#FFFFFF',
    background_color='#000000',
    width=SIZE,
    height=SIZE,
    drawing_mode="freedraw" if mode else "transform",
    key='canvas',
)

# Initialize variables to be used in the Predict button logic
tensor = None
probabilities = None
pred_class = None

if canvas_result.image_data is not None:
    # Get the image data from the canvas
    img_data = canvas_result.image_data

    # 1. Convert RGBA to Grayscale and resize to 28x28
    img = Image.fromarray((img_data[:, :, 0:3]).astype(np.uint8))
    img = img.convert('L').resize((28, 28)) # 'L' is grayscale
    arr = np.array(img)

    # 2. Normalize 28x28 array to 0-1 for model input and display
    arr_normalized_0_1 = arr / 255.0
    
    # --- Prepare array for display (Rescaled 28x28) ---
    # We use PIL/Numpy to resize the 28x28 normalized array back up to SIZE for the preview.
    # This mimics the effect of the cv2.resize with INTER_NEAREST.
    display_img_28 = Image.fromarray((arr_normalized_0_1 * 255).astype(np.uint8), mode='L')
    display_img_192 = display_img_28.resize((SIZE, SIZE), resample=Image.NEAREST)
    display_arr_192 = np.array(display_img_192) / 255.0

    st.write('Model Input (28x28 Rescaled)')
    # Use the 0-1 normalized, rescaled array for display
    st.image(display_arr_192, clamp=True) 

    # --- Prepare tensor for prediction (PyTorch Logic) ---
    # Apply model normalization (mean and std dev)
    arr_for_model = (arr_normalized_0_1 - 0.1307) / 0.3081
    
    # Add batch + channel dimensions (B, C, H, W)
    tensor = torch.tensor(arr_for_model, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)


if st.button('Predict'):
    if tensor is not None:
        # Predict (PyTorch Logic)
        try:
            with torch.no_grad():
                output = model(tensor)
                # Apply Softmax to get probabilities (since it's not in the forward pass)
                probabilities = F.softmax(output, dim=1).cpu().numpy().flatten()
                pred_class = np.argmax(probabilities)

            st.write(f'result: {pred_class}')
            # Show bar chart (Adopting Keras bar chart logic, using PyTorch output)
            # The bar chart is automatically labeled 0-9 by Streamlit
            st.bar_chart(probabilities)

        except Exception as e:
            st.error(f"An error occurred during prediction: {e}")
            
    else:
        st.warning("Please draw a digit first and ensure the canvas has data.")