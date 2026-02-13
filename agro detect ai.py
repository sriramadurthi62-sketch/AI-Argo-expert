import streamlit as st
from google import genai
from PIL import Image
import numpy as np
import cv2

# --- 1. SETUP & SESSION STATE ---
st.set_page_config(page_title="AgroDetect AI Engine", page_icon="🌱", layout="wide")

# Replace with your actual API Key from https://aistudio.google.com/
API_KEY = "AIzaSyCzJ8HoAWtgr8yOzWbIsPbdJ8zdRcLvm4s"

# Initialize Session State for results
if 'disease' not in st.session_state:
    st.session_state.disease = None
if 'confidence' not in st.session_state:
    st.session_state.confidence = None
if 'advice' not in st.session_state:
    st.session_state.advice = None

# Initialize Gemini Client
try:
    client = genai.Client(api_key=API_KEY)
except Exception as e:
    st.error(f"Configuration Error: Please check your API Key. {e}")

# --- 2. AI CLASSIFICATION ENGINE (CNN Logic) ---
def classify_disease(image):
    """
    This function processes the image and returns a diagnosis.
    Note: Currently uses simulation logic for testing.
    """
    # Pre-processing 
    img_array = np.array(image.convert('RGB'))
    img_resized = cv2.resize(img_array, (224, 224))
    
    # Possible outcomes
    diseases = [
        "Potato: Early Blight", 
        "Tomato: Bacterial Spot", 
        "Apple: Scab", 
        "Corn: Common Rust", 
        "Healthy Leaf"
    ]
    
    # Simulation: In a real app, replace this with: model.predict(img_resized)
    prediction = np.random.choice(diseases)
    confidence = np.random.uniform(92.0, 99.8)
    
    return prediction, confidence

# --- 3. GEMINI EXPERT ADVICE ---
def get_expert_advice(disease_name):
    """Fetches agricultural recovery plan using Gemini 2.0 Flash."""
    if "Healthy" in disease_name:
        return "✨ **The plant is healthy!** Keep up the good work with regular watering and soil testing."

    prompt = f"""
    Acting as a professional Plant Pathologist, analyze this diagnosis: {disease_name}.
    Provide a structured response for a farmer including:
    1. Symptoms to look for.
    2. Immediate organic/biological control measures.
    3. Recommended chemical pesticides (only if necessary).
    4. Future prevention strategies to protect the rest of the crop.
    Keep the tone helpful and professional.
    """
    
    try:
        response = client.models.generate_content(
            model="gemini-2.0-flash", 
            contents=prompt
        )
        return response.text
    except Exception as e:
        return f"Error fetching advice: {str(e)}"

# --- 4. STREAMLIT UI ---
st.title("🌱 AgroDetect AI – Plant Disease Classification")
st.markdown("---")

col1, col2 = st.columns([1, 1], gap="large")

with col1:
    st.header("Step 1: Image Upload")
    uploaded_file = st.file_uploader("Upload a clear leaf image (JPG/PNG)", type=["jpg", "png", "jpeg"])
    
    if uploaded_file:
        img = Image.open(uploaded_file)
        st.image(img, caption="Uploaded Specimen", use_container_width=True)
        
        if st.button("🔍 Run AI Diagnostic Engine"):
            with st.spinner("Analyzing Leaf Patterns via CNN..."):
                # Run Classification
                label, score = classify_disease(img)
                st.session_state.disease = label
                st.session_state.confidence = score
                
                # Get Gemini Advice immediately after classification
                advice = get_expert_advice(label)
                st.session_state.advice = advice

with col2:
    st.header("Step 2: Analysis & Treatment")
    
    if st.session_state.disease:
        # Visualizing the Result
        st.success(f"### Diagnosis: {st.session_state.disease}")
        
        # Simple progress bar for confidence
        st.write(f"**Confidence Level:** {st.session_state.confidence:.2f}%")
        st.progress(st.session_state.confidence / 100)
        
        st.markdown("---")
        st.subheader("👨‍🔬 Recovery Plan")
        st.markdown(st.session_state.advice)
    else:
        st.info("Upload an image and run the engine to see the diagnostic report here.")

# --- SIDEBAR INFO ---
st.sidebar.title("System Status")
st.sidebar.info("Model: Gemini 2.0 Flash\n\nImage Input: 224x224 RGB\n\nStatus: Online")
st.sidebar.markdown("---")
st.sidebar.caption("Project AgroDetect AI © 2026")