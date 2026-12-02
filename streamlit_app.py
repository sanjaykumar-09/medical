import streamlit as st
import requests
from PIL import Image
import io

st.set_page_config(
    page_title="Pneumonia Detection Dashboard",
    page_icon="🏥",
    layout="centered"
)

st.title("🏥 Chest X-Ray Pneumonia Analyzer")
st.write("Upload a patient's chest X-ray image to run a diagnostic prediction via our deep learning classifier model.")

# Input API Endpoint URL
api_url = st.text_input(
    "Render API Base URL:",
    value="https://medical-pneumonia-api.onrender.com"  # Replace with actual deployment URL
)

uploaded_file = st.file_uploader("Choose a Chest X-Ray Image...", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Chest X-Ray Image", use_container_width=True)
    
    if st.button("Run Diagnostic Analysis", type="primary"):
        with st.spinner("Analyzing image via Deep Learning API..."):
            # Convert image to bytes
            img_byte_arr = io.BytesIO()
            image.save(img_byte_arr, format='JPEG')
            img_byte_arr = img_byte_arr.getvalue()
            
            try:
                files = {'file': ('image.jpg', img_byte_arr, 'image/jpeg')}
                response = requests.post(f"{api_url}/predict", files=files)
                
                if response.status_code == 200:
                    result = response.json()
                    prediction = result.get('prediction', 'Unknown')
                    confidence = result.get('confidence', 0.0) * 100
                    
                    st.success("Analysis Completed Successfully!")
                    
                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric(label="Diagnostic Result", value=prediction)
                    with col2:
                        st.metric(label="Confidence Score", value=f"{confidence:.2f}%")
                        
                    if prediction == "PNEUMONIA":
                        st.warning("⚠️ High probability of consolidation detected. Clinical correlation is advised.")
                    else:
                        st.info("✅ Radiograph displays standard baseline lung inflation without significant consolidation.")
                else:
                    st.error(f"Server Error ({response.status_code}): {response.text}")
            except Exception as e:
                st.error(f"Failed to connect to the model API: {str(e)}")
