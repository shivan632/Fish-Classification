# app.py - Fish Classification Dashboard with Dynamic CSS
import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np
import os
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime

# Fish class information dictionary
FISH_CLASS_INFO = {
    'Betta': {
        'description': 'Also known as Siamese fighting fish, characterized by vibrant colors and long flowing fins.',
        'examples': ['Halfmoon Betta', 'Crowntail Betta', 'Plakat Betta'],
        'habitat': 'Freshwater, Southeast Asia'
    },
    'Clownfish': {
        'description': 'Bright orange with white stripes, famous for their symbiotic relationship with sea anemones.',
        'examples': ['Ocellaris Clownfish', 'Percula Clownfish', 'Maroon Clownfish'],
        'habitat': 'Saltwater, Coral Reefs'
    },
    'Goldfish': {
        'description': 'Popular freshwater aquarium fish with many varieties, originating from selective breeding of Prussian carp.',
        'examples': ['Common Goldfish', 'Comet Goldfish', 'Fantail Goldfish'],
        'habitat': 'Freshwater, Domestic Aquariums'
    },
    'Oscar': {
        'description': 'Large, intelligent cichlids known for their dog-like personality and territorial behavior.',
        'examples': ['Tiger Oscar', 'Albino Oscar', 'Red Oscar'],
        'habitat': 'Freshwater, Amazon Basin'
    },
    'Pufferfish': {
        'description': 'Can inflate themselves when threatened, many species contain tetrodotoxin making them poisonous.',
        'examples': ['Green Spotted Puffer', 'Dwarf Puffer', 'Mbu Puffer'],
        'habitat': 'Both freshwater and saltwater'
    }
}

# Custom CSS for dynamic styling
st.markdown("""
<style>
    /* Main container styling */
    .main {
        margin-bottom: 10px;
        background-color: gray;
        padding: 2rem;
        border-radius: 10px;
        bosrder: 1px solid black;
    }
    
    /* Card styling for predictions */
    .prediction-card {
        background: gray;
        border-radius: 10px;
        padding: 1.5rem;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        margin-bottom: 1rem;
        transition: transform 0.3s ease;
    }
    
    .prediction-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 6px 12px rgba(0, 0, 0, 0.15);
    }
    
    /* Dynamic progress bars */
    .progress-container {
        margin: 1rem 0;
    }
    
    /* Responsive image styling */
    .fish-image {
        border-radius: 8px;
        transition: transform 0.3s ease;
    }
    
    .fish-image:hover {
        transform: scale(1.02);
    }
    
    /* Chart container */
    .chart-container {
        background-color: gray;
        color: white;
        border-radius: 10px;
        padding: 1rem;
        margin-top: 1rem;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
    }
    
    /* Responsive table */
    .history-table {
        width: 100%;
        border-collapse: collapse;
    }
    
    .history-table th, .history-table td {
        padding: 12px 15px;
        text-align: left;
        border-bottom: 1px solid #ddd;
    }
    
    /* Animation for loading */
    @keyframes fadeIn {
        from { opacity: 0; }
        to { opacity: 1; }
    }
    
    .fade-in {
        animation: fadeIn 0.5s ease-in;
    }
</style>
""", unsafe_allow_html=True)

class FishClassificationApp:
    def __init__(self, model_path):
        try:
            if not os.path.exists(model_path):
                raise FileNotFoundError(f"Model file not found at: {model_path}")
            
            with st.spinner('Loading classification model...'):
                self.model = tf.keras.models.load_model(model_path)
                self.class_names = list(FISH_CLASS_INFO.keys())
            st.success("Model loaded successfully!")
            
            if 'prediction_history' not in st.session_state:
                st.session_state.prediction_history = []
                
        except Exception as e:
            st.error(f"Model loading failed: {str(e)}")
            st.stop()

    def preprocess_image(self, image):
        """Standard image preprocessing for model input"""
        img = image.resize((224, 224))
        img_array = tf.keras.preprocessing.image.img_to_array(img)
        img_array = tf.expand_dims(img_array, 0) / 255.0
        return img_array
        
    def predict(self, image):
        """Make prediction with full probability distribution"""
        processed_image = self.preprocess_image(image)
        predictions = self.model.predict(processed_image, verbose=0)[0]
        predicted_class = self.class_names[np.argmax(predictions)]
        confidence = np.max(predictions) * 100
        return predicted_class, confidence, predictions

    def display_class_info(self, selected_class):
        """Display detailed information about a fish class"""
        info = FISH_CLASS_INFO[selected_class]
        with st.expander(f"ℹ️ About {selected_class} Fish", expanded=True):
            st.markdown(f"**Description**: {info['description']}")
            st.markdown(f"**Habitat**: {info['habitat']}")
            st.markdown("**Common Varieties**:")
            for example in info['examples']:
                st.markdown(f"- {example}")
            
            # Safely try to display example image
            try:
                img_path = f"images/{selected_class.lower()}_example.jpg"
                if os.path.exists(img_path):
                    st.image(img_path, 
                            caption=f"Example of {selected_class}", 
                            width=300,
                            use_column_width=True,
                            output_format="JPEG",
                            clamp=True)
                else:
                    st.warning(f"Example image not found at: {img_path}")
            except Exception as e:
                st.warning(f"Couldn't load example image: {str(e)}")

    def show_prediction_history(self):
        """Display historical predictions with chart"""
        if not st.session_state.prediction_history:
            return
            
        st.markdown("""
        <div class="chart-container fade-in">
            <h3>📊 Prediction History</h3>
        </div>
        """, unsafe_allow_html=True)
        
        try:
            # Create dataframe from history
            history_df = pd.DataFrame(
                st.session_state.prediction_history,
                columns=['Timestamp', 'Predicted Class', 'Confidence']
            )
            
            # Convert confidence to float
            history_df['ConfidenceValue'] = history_df['Confidence'].str.replace('%', '').astype(float)
            
            # Display table with custom styling
            st.markdown("""
            <div class="fade-in">
                <h4>Recent Predictions</h4>
            </div>
            """, unsafe_allow_html=True)
            
            st.dataframe(
                history_df[['Timestamp', 'Predicted Class', 'Confidence']]
                .style
                .highlight_max(axis=0, subset=['Confidence'], color='#90EE90')
                .highlight_min(axis=0, subset=['Confidence'], color='#FFCCCB'),
                height=200,
                use_container_width=True
            )
            
            # Create confidence trend chart
            st.markdown("""
            <div class="chart-container fade-in">
                <h4>Confidence Trend Over Time</h4>
            </div>
            """, unsafe_allow_html=True)
            
            fig, ax = plt.subplots(figsize=(10, 4))
            ax.plot(
                pd.to_datetime(history_df['Timestamp']), 
                history_df['ConfidenceValue'],
                marker='o',
                linestyle='-',
                color='#4CAF50',
                linewidth=2
            )
            
            ax.set_title('Prediction Confidence Over Time', pad=20)
            ax.set_ylabel('Confidence (%)')
            ax.set_xlabel('Time')
            ax.grid(True, linestyle='--', alpha=0.3)
            ax.set_ylim(0, 105)
            
            # Rotate x-axis labels for better readability
            plt.xticks(rotation=45)
            plt.tight_layout()
            
            st.pyplot(fig)
            
        except Exception as e:
            st.error(f"Error displaying history: {str(e)}")

    def run(self):
        # Main dashboard layout - wide mode
        st.set_page_config(
            page_title="Fish Species Classifier", 
            page_icon="🐠", 
            layout="wide",
            initial_sidebar_state="expanded"
        )
        
        # Header with dynamic styling
        st.markdown("""
        <div class="main fade-in">
            <h1 style="background-color: gray;">🐠 Advanced Fish Species Classifier</h1>
            <p style="background-color: gray;">Upload an image of a fish to classify its species</p>
        </div>
        """, unsafe_allow_html=True)
        
        # Sidebar with model info
        with st.sidebar:
            st.markdown("""
            <div style="padding: 1rem; border-radius: 10px; background: #f8f9fa;">
                <h2 style="color: #2c3e50;">Fish Classification Model</h2>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown("""
            <div style="margin-top: 1rem;">
                <h4>Model Capabilities</h4>
                <ul>
                    <li>Identifies 5 fish species</li>
                    <li>Provides confidence scores</li>
                    <li>Shows prediction history</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown("""
            <div style="margin-top: 1rem;">
                <h4>Supported Classes</h4>
                <ol>
            """ + 
            "".join([f"<li>{name}</li>" for name in self.class_names]) +
            """
                </ol>
            </div>
            """, unsafe_allow_html=True)
            
            if st.button("Clear Prediction History", key="clear_btn"):
                st.session_state.prediction_history = []
                st.success("History cleared!")
        
        # Main content area
        col1, col2 = st.columns([1, 1], gap="large")
        
        with col1:
            st.markdown("""
            <div class="prediction-card fade-in">
                <h3>Upload Fish Image</h3>
            </div>
            """, unsafe_allow_html=True)
            
            uploaded_file = st.file_uploader(
                "Choose a fish image...", 
                type=["jpg", "jpeg", "png"],
                key="file_uploader"
            )
            
            if uploaded_file is not None:
                try:
                    image = Image.open(uploaded_file)
                    st.image(image, 
                            caption='Uploaded Image', 
                            use_column_width=True,
                            output_format="JPEG",
                            clamp=True)
                    
                    with st.spinner('Analyzing fish species...'):
                        predicted_class, confidence, predictions = self.predict(image)
                    
                    # Record prediction
                    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                    st.session_state.prediction_history.append(
                        [timestamp, predicted_class, f"{confidence:.2f}%"]
                    )
                    
                    # Display results in card
                    st.markdown(f"""
                    <div class="prediction-card fade-in">
                        <h3>Prediction Results</h3>
                        <div style="margin: 1rem 0;">
                            <p><strong>Predicted Species:</strong> {predicted_class}</p>
                            <p><strong>Confidence:</strong> {confidence:.2f}%</p>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                    
                except Exception as e:
                    st.error(f"Error processing image: {str(e)}")
        
        with col2:
            if uploaded_file is not None:
                # Display class information in styled card
                st.markdown("""
                <div class="prediction-card fade-in">
                    <h3>Species Information</h3>
                </div>
                """, unsafe_allow_html=True)
                try:
                    self.display_class_info(predicted_class)
                except Exception as e:
                    st.error(f"Error displaying class info: {str(e)}")
        
        # Prediction history section (full width below)
        self.show_prediction_history()

if __name__ == "__main__":
    # Configuration
    MODEL_PATH = 'fish_classifier.h5'  # Update this path as needed
    
    # Verify model exists
    if not os.path.exists(MODEL_PATH):
        st.error(f"❌ Model file not found at: {MODEL_PATH}")
        st.info("""
        Please ensure you've:
        1. Trained the model using train_fish_classifier.py
        2. Placed the model file in the correct directory
        3. Created an 'images' folder with example fish images
        """)
        st.stop()
    
    # Run the app
    app = FishClassificationApp(MODEL_PATH)
    app.run()