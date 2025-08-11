import streamlit as st
import pickle
import pandas as pd
import numpy as np
import os
from pathlib import Path
import plotly.graph_objects as go
import plotly.express as px

# Page configuration
st.set_page_config(
    page_title="Diabetes Prediction App",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Constants
MODEL_PATH = "./models"
MODEL_FILE = "best_diabetes_model_decision_tree.pkl"
SCALER_FILE = "diabetes_scaler.pkl"
METADATA_FILE = "model_metadata.pkl"

# Cache the model loading to improve performance
@st.cache_resource
def load_model_components():
    """Load the model, scaler, and metadata"""
    try:
        # Load model
        with open(os.path.join(MODEL_PATH, MODEL_FILE), 'rb') as f:
            model = pickle.load(f)
        
        # Load scaler
        with open(os.path.join(MODEL_PATH, SCALER_FILE), 'rb') as f:
            scaler = pickle.load(f)
        
        # Load metadata
        with open(os.path.join(MODEL_PATH, METADATA_FILE), 'rb') as f:
            metadata = pickle.load(f)
        
        return model, scaler, metadata, None
    
    except FileNotFoundError as e:
        error_msg = f"Model file not found: {e}"
        return None, None, None, error_msg
    except Exception as e:
        error_msg = f"Error loading model: {e}"
        return None, None, None, error_msg

def create_feature_inputs(metadata):
    """Create input widgets based on model features"""
    st.sidebar.header("📊 Patient Information")
    st.sidebar.markdown("*Enter values manually using your keyboard*")
    
    # Common diabetes prediction features with reasonable defaults
    # Adjust these based on your actual model features
    features = {}
    
    # If metadata contains feature info, use it; otherwise use defaults
    if metadata and 'features' in metadata:
        feature_names = metadata['features']
    else:
        # Default common features for diabetes prediction
        feature_names = [
            'Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
            'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age'
        ]
    
    # Create text inputs for each feature
    for feature in feature_names:
        if feature.lower() == 'pregnancies':
            value = st.sidebar.text_input(
                "Number of Pregnancies", 
                value="1",
                placeholder="e.g., 1",
                help="Number of times pregnant (typically 0-17)"
            )
            try:
                features[feature] = int(value) if value else 0
            except ValueError:
                st.sidebar.error(f"Please enter a valid number for {feature}")
                features[feature] = 0
                
        elif feature.lower() == 'glucose':
            value = st.sidebar.text_input(
                "Glucose Level (mg/dL)", 
                value="120",
                placeholder="e.g., 120",
                help="Plasma glucose concentration after 2 hours in an oral glucose tolerance test (0-200 mg/dL)"
            )
            try:
                features[feature] = float(value) if value else 0.0
            except ValueError:
                st.sidebar.error(f"Please enter a valid number for {feature}")
                features[feature] = 0.0
                
        elif feature.lower() == 'bloodpressure':
            value = st.sidebar.text_input(
                "Blood Pressure (mmHg)", 
                value="70",
                placeholder="e.g., 70",
                help="Diastolic blood pressure (0-122 mmHg)"
            )
            try:
                features[feature] = float(value) if value else 0.0
            except ValueError:
                st.sidebar.error(f"Please enter a valid number for {feature}")
                features[feature] = 0.0
                
        elif feature.lower() == 'skinthickness':
            value = st.sidebar.text_input(
                "Skin Thickness (mm)", 
                value="20",
                placeholder="e.g., 20",
                help="Triceps skin fold thickness (0-100 mm)"
            )
            try:
                features[feature] = float(value) if value else 0.0
            except ValueError:
                st.sidebar.error(f"Please enter a valid number for {feature}")
                features[feature] = 0.0
                
        elif feature.lower() == 'insulin':
            value = st.sidebar.text_input(
                "Insulin (μU/mL)", 
                value="80",
                placeholder="e.g., 80",
                help="2-Hour serum insulin (0-846 μU/mL)"
            )
            try:
                features[feature] = float(value) if value else 0.0
            except ValueError:
                st.sidebar.error(f"Please enter a valid number for {feature}")
                features[feature] = 0.0
                
        elif feature.lower() == 'bmi':
            value = st.sidebar.text_input(
                "BMI (kg/m²)", 
                value="25.0",
                placeholder="e.g., 25.0",
                help="Body mass index (0.0-67.1 kg/m²)"
            )
            try:
                features[feature] = float(value) if value else 0.0
            except ValueError:
                st.sidebar.error(f"Please enter a valid number for {feature}")
                features[feature] = 0.0
                
        elif feature.lower() == 'diabetespedigreefunction':
            value = st.sidebar.text_input(
                "Diabetes Pedigree Function", 
                value="0.5",
                placeholder="e.g., 0.5",
                help="Diabetes pedigree function - genetic predisposition (0.0-2.5)"
            )
            try:
                features[feature] = float(value) if value else 0.0
            except ValueError:
                st.sidebar.error(f"Please enter a valid number for {feature}")
                features[feature] = 0.0
                
        elif feature.lower() == 'age':
            value = st.sidebar.text_input(
                "Age (years)", 
                value="30",
                placeholder="e.g., 30",
                help="Age in years (21-81)"
            )
            try:
                features[feature] = int(value) if value else 0
            except ValueError:
                st.sidebar.error(f"Please enter a valid number for {feature}")
                features[feature] = 0
        else:
            # Generic input for unknown features
            value = st.sidebar.text_input(
                f"{feature}", 
                value="0.0",
                placeholder="Enter value",
                help=f"Enter value for {feature}"
            )
            try:
                features[feature] = float(value) if value else 0.0
            except ValueError:
                st.sidebar.error(f"Please enter a valid number for {feature}")
                features[feature] = 0.0
    
    return features

def make_prediction(model, scaler, features):
    """Make prediction using the loaded model"""
    try:
        # Convert features to DataFrame
        feature_df = pd.DataFrame([features])
        
        # Scale the features
        scaled_features = scaler.transform(feature_df)
        
        # Make prediction
        prediction = model.predict(scaled_features)[0]
        prediction_proba = model.predict_proba(scaled_features)[0]
        
        return prediction, prediction_proba
    
    except Exception as e:
        st.error(f"Error making prediction: {e}")
        return None, None

def display_results(prediction, prediction_proba):
    """Display prediction results with visualizations"""
    col1, col2 = st.columns([1, 1])
    
    with col1:
        # Prediction result
        if prediction == 1:
            st.error("🚨 HIGH RISK: Diabetes Detected")
            st.markdown("""
            **Recommendation:** Please consult with a healthcare professional immediately 
            for proper diagnosis and treatment planning.
            """)
        else:
            st.success("✅ LOW RISK: No Diabetes Detected")
            st.markdown("""
            **Recommendation:** Continue maintaining a healthy lifestyle with regular 
            check-ups and monitoring.
            """)
    
    with col2:
        # Probability visualization
        fig = go.Figure(data=[
            go.Bar(
                x=['No Diabetes', 'Diabetes'],
                y=[prediction_proba[0] * 100, prediction_proba[1] * 100],
                marker_color=['green', 'red'],
                text=[f'{prediction_proba[0]:.1%}', f'{prediction_proba[1]:.1%}'],
                textposition='auto',
            )
        ])
        
        fig.update_layout(
            title="Prediction Probability",
            xaxis_title="Outcome",
            yaxis_title="Probability (%)",
            showlegend=False,
            height=400
        )
        
        st.plotly_chart(fig, use_container_width=True)

def display_feature_importance(features):
    """Display feature values as a radar chart"""
    if len(features) > 3:  # Only show if we have enough features
        # Normalize feature values for radar chart (0-1 scale)
        normalized_features = {}
        for key, value in features.items():
            if key.lower() == 'glucose':
                normalized_features[key] = min(value / 200, 1.0)
            elif key.lower() == 'bmi':
                normalized_features[key] = min(value / 50, 1.0)
            elif key.lower() == 'age':
                normalized_features[key] = min(value / 100, 1.0)
            elif key.lower() == 'bloodpressure':
                normalized_features[key] = min(value / 150, 1.0)
            else:
                # Generic normalization
                normalized_features[key] = min(abs(value) / 100, 1.0)
        
        fig = go.Figure()
        
        fig.add_trace(go.Scatterpolar(
            r=list(normalized_features.values()),
            theta=list(normalized_features.keys()),
            fill='toself',
            name='Patient Values'
        ))
        
        fig.update_layout(
            polar=dict(
                radialaxis=dict(
                    visible=True,
                    range=[0, 1]
                )),
            showlegend=True,
            title="Patient Feature Profile",
            height=500
        )
        
        st.plotly_chart(fig, use_container_width=True)

def main():
    """Main application function"""
    # Header
    st.title("🏥 Diabetes Prediction Application")
    st.markdown("""
    This application uses a machine learning model to predict the likelihood of diabetes 
    based on various health indicators. Please enter the patient information in the sidebar.
    """)
    
    # Load model components
    model, scaler, metadata, error = load_model_components()
    
    if error:
        st.error(f"Failed to load model: {error}")
        st.markdown("""
        Please ensure that the following files exist in the `./models` directory:
        - `best_diabetes_model_decision_tree.pkl`
        - `diabetes_scaler.pkl`
        - `model_metadata.pkl`
        """)
        return
    
    # Display model info
    with st.expander("ℹ️ Model Information", expanded=False):
        st.info("**Model Type:** Decision Tree Classifier")
        if metadata:
            if 'accuracy' in metadata:
                st.metric("Model Accuracy", f"{metadata['accuracy']:.2%}")
            if 'features' in metadata:
                st.write("**Features used:**", ", ".join(metadata['features']))
    
    # Get user inputs
    features = create_feature_inputs(metadata)
    
    # Prediction button
    if st.sidebar.button("🔮 Predict Diabetes Risk", type="primary"):
        with st.spinner("Making prediction..."):
            prediction, prediction_proba = make_prediction(model, scaler, features)
            
            if prediction is not None:
                # Display results
                display_results(prediction, prediction_proba)
                
                # Show feature profile
                st.subheader("📈 Patient Feature Analysis")
                display_feature_importance(features)
                
                # Additional information
                with st.expander("🔍 Understanding Your Results", expanded=False):
                    st.markdown("""
                    **Important Notes:**
                    - This prediction is based on a machine learning model and should not replace professional medical advice
                    - Always consult with a healthcare professional for proper diagnosis and treatment
                    - Regular health check-ups and lifestyle modifications are important for diabetes prevention
                    
                    **Risk Factors for Diabetes:**
                    - High glucose levels
                    - High BMI (Body Mass Index)
                    - Family history of diabetes
                    - Age (risk increases with age)
                    - High blood pressure
                    - Sedentary lifestyle
                    """)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center'>
        <p><small>⚠️ This tool is for educational purposes only and should not replace professional medical advice.</small></p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()