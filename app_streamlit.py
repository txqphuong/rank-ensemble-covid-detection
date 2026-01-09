"""
Streamlit App for COVID-19 Detection from CT Scans
Using Fuzzy Integral-based CNN Ensemble
"""

import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np
import os
import sugeno_integral

# Page configuration
st.set_page_config(
    page_title="COVID-19 CT Scan Detection",
    page_icon="🩺",
    layout="wide"
)

# Constants
CLASSES = ['COVID', 'Non-COVID']
MEAN = np.array([0.485, 0.456, 0.406])
STD = np.array([0.229, 0.224, 0.225])
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# Model configurations
MODEL_CONFIGS = {
    'Kaggle_vgg11': {
        'name': 'VGG11-BN',
        'model_fn': models.vgg11_bn,
        'classifier_attr': 'classifier',
        'is_linear': True
    },
    'Kaggle_googlenet': {
        'name': 'GoogLeNet',
        'model_fn': models.googlenet,
        'classifier_attr': 'fc',
        'is_linear': True
    },
    'Kaggle_squeezenet': {
        'name': 'SqueezeNet',
        'model_fn': models.squeezenet1_1,
        'classifier_attr': 'classifier',
        'is_linear': False
    },
    'Kaggle_wideresnet': {
        'name': 'WideResNet-50-2',
        'model_fn': models.wide_resnet50_2,
        'classifier_attr': 'fc',
        'is_linear': True
    }
}

@st.cache_resource
def load_model(model_name, num_classes=2):
    """Load a trained model"""
    config = MODEL_CONFIGS[model_name]

    # Load pretrained model architecture
    # GoogLeNet: set aux_logits=False to match saved weights
    if model_name == 'Kaggle_googlenet':
        model = config['model_fn'](pretrained=False, aux_logits=False)
    else:
        model = config['model_fn'](pretrained=False)

    # Modify classifier for binary classification
    if config['is_linear']:
        if config['classifier_attr'] == 'classifier':
            if isinstance(model.classifier, nn.Sequential):
                # VGG11
                num_ftrs = model.classifier[0].in_features
                model.classifier = nn.Linear(num_ftrs, num_classes)
            else:
                # Other models
                num_ftrs = model.classifier.in_features
                model.classifier = nn.Linear(num_ftrs, num_classes)
        else:
            # GoogLeNet, WideResNet
            num_ftrs = model.fc.in_features
            model.fc = nn.Linear(num_ftrs, num_classes)
    else:
        # SqueezeNet
        model.classifier[1] = nn.Conv2d(512, num_classes, kernel_size=(1,1), stride=(1,1))

    # Load trained weights
    weights_path = os.path.join('model', 'weights', f'{model_name}.pth')

    if not os.path.exists(weights_path):
        st.error(f"Model weights not found: {weights_path}")
        st.info("Please train the model first using: python main.py --data_directory dataset --epochs 100")
        return None

    model.load_state_dict(torch.load(weights_path, map_location=DEVICE))
    model = model.to(DEVICE)
    model.eval()

    return model

def preprocess_image(image):
    """Preprocess image for model input"""
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD)
    ])

    # Convert to RGB if needed
    if image.mode != 'RGB':
        image = image.convert('RGB')

    # Transform and add batch dimension
    image_tensor = transform(image).unsqueeze(0)
    return image_tensor.to(DEVICE)

def predict_single_model(model, image_tensor):
    """Get prediction from a single model"""
    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        prediction = torch.argmax(probabilities, dim=1)

    return prediction.item(), probabilities.cpu().numpy()[0]

def predict_ensemble(models, image_tensor):
    """Get prediction from ensemble using Sugeno Integral"""
    all_probs = []

    # Get probabilities from each model
    for model in models.values():
        if model is not None:
            with torch.no_grad():
                outputs = model(image_tensor)
                probabilities = torch.nn.functional.softmax(outputs, dim=1)
                all_probs.append(probabilities.cpu().numpy()[0])

    if len(all_probs) < 4:
        st.error("Not all models are available for ensemble prediction")
        return None, None

    # Apply Sugeno Integral
    ensemble_probs = np.zeros(2)
    for class_idx in range(2):
        # Get probabilities for this class from all models
        class_probs = np.array([probs[class_idx] for probs in all_probs])

        # Fuzzy measure from the paper
        measure = np.array([1.5, 1.5, 0.01, 1.2])

        # Apply Sugeno fuzzy integral
        ensemble_probs[class_idx] = sugeno_integral.sugeno_fuzzy_integral_generalized(
            class_probs, measure
        )

    prediction = np.argmax(ensemble_probs)
    return prediction, ensemble_probs

# Main UI
st.title("🩺 COVID-19 Detection from CT Scans")
st.markdown("### Using Fuzzy Integral-based CNN Ensemble")

# Sidebar
st.sidebar.header("Settings")
prediction_mode = st.sidebar.radio(
    "Prediction Mode",
    ["Single Model", "Ensemble (4 Models)"],
    help="Single model is faster, ensemble is more accurate"
)

if prediction_mode == "Single Model":
    selected_model = st.sidebar.selectbox(
        "Select Model",
        list(MODEL_CONFIGS.keys()),
        format_func=lambda x: MODEL_CONFIGS[x]['name']
    )

# File uploader
uploaded_file = st.file_uploader(
    "Upload CT Scan Image",
    type=['png', 'jpg', 'jpeg'],
    help="Upload a chest CT scan image for COVID-19 detection"
)

if uploaded_file is not None:
    # Display uploaded image
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Uploaded CT Scan")
        image = Image.open(uploaded_file)
        st.image(image, use_container_width=True)

    with col2:
        st.subheader("Prediction Results")

        # Preprocess image
        with st.spinner("Processing image..."):
            image_tensor = preprocess_image(image)

        # Make prediction
        if prediction_mode == "Single Model":
            with st.spinner(f"Running {MODEL_CONFIGS[selected_model]['name']}..."):
                model = load_model(selected_model)

                if model is not None:
                    prediction, probabilities = predict_single_model(model, image_tensor)

                    # Display results
                    st.markdown(f"**Model:** {MODEL_CONFIGS[selected_model]['name']}")
                    st.markdown(f"**Prediction:** :red[**{CLASSES[prediction]}**]")

                    # Show probabilities
                    st.progress(float(probabilities[prediction]))
                    st.markdown(f"**Confidence:** {probabilities[prediction]*100:.2f}%")

                    # Detailed probabilities
                    with st.expander("Show detailed probabilities"):
                        for i, class_name in enumerate(CLASSES):
                            st.write(f"{class_name}: {probabilities[i]*100:.2f}%")

        else:  # Ensemble mode
            with st.spinner("Loading all models..."):
                models = {}
                progress_bar = st.progress(0)

                for idx, model_name in enumerate(MODEL_CONFIGS.keys()):
                    models[model_name] = load_model(model_name)
                    progress_bar.progress((idx + 1) / len(MODEL_CONFIGS))

                progress_bar.empty()

            with st.spinner("Running ensemble prediction with Sugeno Integral..."):
                prediction, probabilities = predict_ensemble(models, image_tensor)

                if prediction is not None:
                    # Display results
                    st.markdown("**Method:** Fuzzy Integral Ensemble (4 Models)")
                    st.markdown(f"**Prediction:** :red[**{CLASSES[prediction]}**]")

                    # Show probabilities
                    st.progress(float(probabilities[prediction]))
                    st.markdown(f"**Confidence:** {probabilities[prediction]*100:.2f}%")

                    # Detailed probabilities
                    with st.expander("Show detailed probabilities"):
                        for i, class_name in enumerate(CLASSES):
                            st.write(f"{class_name}: {probabilities[i]*100:.2f}%")

                    # Show individual model predictions
                    with st.expander("Show individual model predictions"):
                        for model_name, model in models.items():
                            if model is not None:
                                _, probs = predict_single_model(model, image_tensor)
                                pred = np.argmax(probs)
                                st.write(f"**{MODEL_CONFIGS[model_name]['name']}:** {CLASSES[pred]} ({probs[pred]*100:.2f}%)")

# Information section
with st.expander("ℹ️ About this application"):
    st.markdown("""
    This application implements the COVID-19 detection method described in:

    **"COVID-19 detection from lung CT-Scans using a fuzzy integral-based CNN ensemble"**
    _Kundu et al., Computers in Biology and Medicine, 2021_

    ### Models Used:
    - **VGG11-BN**: Deep convolutional network with batch normalization
    - **GoogLeNet**: Inception-based architecture
    - **SqueezeNet**: Lightweight CNN with fire modules
    - **WideResNet-50-2**: Wide residual network

    ### Ensemble Method:
    The Sugeno Fuzzy Integral is used to combine predictions from all four models,
    providing more robust and accurate predictions than individual models.

    ### Usage:
    1. Upload a chest CT scan image
    2. Choose prediction mode (single model or ensemble)
    3. View the prediction results with confidence scores
    """)

# Footer
st.markdown("---")
st.markdown("Built with Streamlit | Powered by PyTorch")
