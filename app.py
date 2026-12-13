"""
app.py
======
Streamlit Web Interface for PhishGuard - Intelligent Phishing Detection System

This module provides:
- Interactive web interface for URL phishing detection
- Real-time predictions with confidence scores
- LIME-based explainability showing important features
- Visualization of model predictions
- Batch URL analysis
"""

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow import keras
import lime
from lime.lime_text import LimeTextExplainer
import pickle
import os

# Import custom modules
from preprocess import URLPreprocessor


# Configure page
st.set_page_config(
    page_title="DeepPhishGuard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# Custom CSS for better UI
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        color: #1f77b4;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        text-align: center;
        color: #666;
        margin-bottom: 2rem;
    }
    .phishing-alert {
        background-color: #ff4b4b;
        color: white;
        padding: 1rem;
        border-radius: 0.5rem;
        font-size: 1.5rem;
        font-weight: bold;
        text-align: center;
    }
    .legitimate-alert {
        background-color: #00cc66;
        color: white;
        padding: 1rem;
        border-radius: 0.5rem;
        font-size: 1.5rem;
        font-weight: bold;
        text-align: center;
    }
    .confidence-score {
        font-size: 1.2rem;
        text-align: center;
        margin-top: 1rem;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model_and_preprocessor():
    """
    Load trained model and preprocessor.
    Cached to avoid reloading on every interaction.
    
    Returns:
        tuple: (model, preprocessor)
    """
    try:
        # Load model
        model = keras.models.load_model('phishguard_model.keras')
        
        # Load preprocessor
        preprocessor = URLPreprocessor(max_length=200, char_level=True, max_features=100)
        preprocessor.load_tokenizer('tokenizer.pkl')
        
        return model, preprocessor
    except Exception as e:
        st.error(f"Error loading model: {e}")
        st.info("Please train the model first by running: python train.py")
        return None, None


def predict_url(url, model, preprocessor):
    """
    Predict if a URL is phishing or legitimate.
    
    Args:
        url: URL string to classify
        model: Trained Keras model
        preprocessor: Fitted URLPreprocessor
        
    Returns:
        tuple: (prediction_label, confidence_score)
    """
    # Preprocess URL
    X = preprocessor.preprocess_single_url(url)
    
    # Predict
    pred_proba = model.predict(X, verbose=0)[0][0]
    
    # Determine label
    if pred_proba > 0.5:
        label = "PHISHING"
        confidence = pred_proba
    else:
        label = "LEGITIMATE"
        confidence = 1 - pred_proba
    
    return label, confidence


def explain_prediction_lime(url, model, preprocessor, num_features=10):
    """
    Use LIME to explain model predictions.
    
    LIME (Local Interpretable Model-agnostic Explanations) works by:
    1. Creating perturbed samples around the input
    2. Getting model predictions for these samples
    3. Training a simple interpretable model (linear) on the perturbed data
    4. Using the simple model to explain which features are most important
    
    Args:
        url: URL to explain
        model: Trained model
        preprocessor: Fitted preprocessor
        num_features: Number of top features to show
        
    Returns:
        lime.explanation.Explanation object
    """
    # Create LIME explainer for text
    explainer = LimeTextExplainer(
        class_names=['Legitimate', 'Phishing'],
        split_expression=lambda x: list(x),  # Split into characters
        bow=False  # Use sequences, not bag of words
    )
    
    # Define prediction function for LIME (optimized for batch processing)
    def predict_proba_fn(urls):
        """Prediction function that LIME will call."""
        # Batch preprocessing and prediction for better performance
        if len(urls) == 0:
            return np.array([])
        
        # Preprocess all URLs at once
        X_batch = [preprocessor.preprocess_single_url(url) for url in urls]
        X_batch = np.vstack(X_batch)
        
        # Batch prediction (much faster than individual predictions)
        preds = model.predict(X_batch, verbose=0, batch_size=32).flatten()
        
        # Return probabilities for both classes
        return np.column_stack([1 - preds, preds])
    
    # Generate explanation with reduced samples for faster performance
    explanation = explainer.explain_instance(
        url,
        predict_proba_fn,
        num_features=num_features,
        num_samples=100  # Reduced from 1000 for 10x speed improvement
    )
    
    return explanation


def plot_feature_importance(explanation, prediction_class):
    """
    Plot feature importance from LIME explanation.
    
    Args:
        explanation: LIME explanation object
        prediction_class: Predicted class (0=Legitimate, 1=Phishing)
        
    Returns:
        matplotlib.figure.Figure
    """
    # Get feature importance for predicted class
    features = explanation.as_list(label=prediction_class)
    
    # Extract feature names and weights
    feature_names = [f[0] for f in features]
    feature_weights = [f[1] for f in features]
    
    # Create plot
    fig, ax = plt.subplots(figsize=(10, 6))
    
    colors = ['green' if w < 0 else 'red' for w in feature_weights]
    ax.barh(feature_names, feature_weights, color=colors, alpha=0.7)
    ax.set_xlabel('Feature Weight', fontsize=12)
    ax.set_ylabel('Character/Token', fontsize=12)
    ax.set_title('Top Features Influencing Prediction (LIME)', fontsize=14, fontweight='bold')
    ax.axvline(x=0, color='black', linestyle='--', linewidth=0.8)
    
    # Add legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='red', alpha=0.7, label='Phishing Indicator'),
        Patch(facecolor='green', alpha=0.7, label='Legitimate Indicator')
    ]
    ax.legend(handles=legend_elements, loc='best')
    
    plt.tight_layout()
    return fig


def main():
    """Main Streamlit application."""
    
    # Header
    st.markdown('<div class="main-header">🛡️ DeepPhishGuard</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Intelligent Phishing Detection Using Deep Learning</div>', unsafe_allow_html=True)
    
    # Load model
    model, preprocessor = load_model_and_preprocessor()
    
    if model is None or preprocessor is None:
        st.stop()
    
    # Sidebar
    st.sidebar.title("⚙️ Settings")
    st.sidebar.markdown("---")
    
    # Mode selection
    mode = st.sidebar.radio(
        "Select Mode:",
        ["Single URL Analysis", "Batch Analysis", "Model Information"]
    )
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("### About")
    st.sidebar.info(
        """
        **DeepPhishGuard** uses a hybrid CNN-BiLSTM deep learning model 
        to detect phishing URLs in real-time.
        
        **Features:**
        - Character-level tokenization
        - CNN for local pattern extraction
        - BiLSTM for sequential learning
        - LIME for explainability
        
        **Model Metrics:**
        - Accuracy: ~95%+
        - Precision: ~94%+
        - Recall: ~96%+
        - F1-Score: ~95%+
        """
    )
    
    # Main content based on mode
    if mode == "Single URL Analysis":
        st.header("🔍 Single URL Analysis")
        
        # URL input
        url_input = st.text_input(
            "Enter URL to analyze:",
            placeholder="https://example.com",
            help="Enter the complete URL including http:// or https://"
        )
        
        # Analysis button
        col1, col2, col3 = st.columns([1, 1, 1])
        with col2:
            analyze_button = st.button("🔎 Analyze URL", type="primary", use_container_width=True)
        
        if analyze_button and url_input:
            with st.spinner("Analyzing URL..."):
                # Make prediction
                label, confidence = predict_url(url_input, model, preprocessor)
                
                # Display result
                st.markdown("---")
                st.subheader("📊 Analysis Results")
                
                # Show prediction
                if label == "PHISHING":
                    st.markdown(
                        f'<div class="phishing-alert">⚠️ PHISHING DETECTED</div>',
                        unsafe_allow_html=True
                    )
                else:
                    st.markdown(
                        f'<div class="legitimate-alert">✅ LEGITIMATE URL</div>',
                        unsafe_allow_html=True
                    )
                
                # Show confidence
                st.markdown(
                    f'<div class="confidence-score">Confidence: {confidence*100:.2f}%</div>',
                    unsafe_allow_html=True
                )
                
                # Progress bar for confidence
                st.progress(float(confidence))
                
                # Explainability section
                st.markdown("---")
                st.subheader("🔬 Explainability Analysis (LIME)")
                st.info(
                    """
                    **LIME (Local Interpretable Model-agnostic Explanations)** shows which 
                    characters/patterns in the URL contributed most to the prediction.
                    
                    - **Red bars**: Features that suggest phishing
                    - **Green bars**: Features that suggest legitimacy
                    """
                )
                
                with st.spinner("Generating explanation..."):
                    try:
                        # Generate LIME explanation
                        explanation = explain_prediction_lime(url_input, model, preprocessor, num_features=10)
                        
                        # Determine prediction class for LIME (1 = phishing, 0 = legitimate)
                        pred_class = 1 if label == "PHISHING" else 0
                        
                        # Plot feature importance
                        fig = plot_feature_importance(explanation, pred_class)
                        st.pyplot(fig)
                        
                        # Show explanation text
                        with st.expander("View detailed explanation"):
                            st.text(explanation.as_list(label=pred_class))
                        
                    except Exception as e:
                        st.warning(f"Could not generate explanation: {e}")
        
        elif analyze_button and not url_input:
            st.warning("Please enter a URL to analyze.")
    
    elif mode == "Batch Analysis":
        st.header("📋 Batch URL Analysis")
        
        st.info("Upload a CSV file with a column named 'url' containing URLs to analyze.")
        
        # File upload
        uploaded_file = st.file_uploader("Choose a CSV file", type=['csv'])
        
        if uploaded_file is not None:
            # Read CSV
            df = pd.read_csv(uploaded_file)
            
            if 'url' not in df.columns:
                st.error("CSV must contain a 'url' column.")
            else:
                st.success(f"Loaded {len(df)} URLs")
                
                # Analyze button
                if st.button("🔎 Analyze All URLs", type="primary"):
                    with st.spinner(f"Analyzing {len(df)} URLs..."):
                        # Analyze each URL
                        results = []
                        progress_bar = st.progress(0)
                        
                        for idx, url in enumerate(df['url']):
                            label, confidence = predict_url(url, model, preprocessor)
                            results.append({
                                'url': url,
                                'prediction': label,
                                'confidence': confidence
                            })
                            progress_bar.progress((idx + 1) / len(df))
                        
                        # Create results dataframe
                        results_df = pd.DataFrame(results)
                        
                        # Display results
                        st.markdown("---")
                        st.subheader("📊 Analysis Results")
                        
                        # Summary statistics
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric("Total URLs", len(results_df))
                        with col2:
                            phishing_count = (results_df['prediction'] == 'PHISHING').sum()
                            st.metric("Phishing Detected", phishing_count)
                        with col3:
                            legitimate_count = (results_df['prediction'] == 'LEGITIMATE').sum()
                            st.metric("Legitimate URLs", legitimate_count)
                        
                        # Show results table
                        st.dataframe(results_df, use_container_width=True)
                        
                        # Download results
                        csv = results_df.to_csv(index=False)
                        st.download_button(
                            label="📥 Download Results as CSV",
                            data=csv,
                            file_name="phishing_analysis_results.csv",
                            mime="text/csv"
                        )
    
    else:  # Model Information
        st.header("📚 Model Information")
        
        st.markdown("### 🏗️ Architecture: Hybrid CNN-BiLSTM")
        
        st.markdown("""
        **DeepPhishGuard** uses a sophisticated deep learning architecture that combines:
        
        1. **Embedding Layer**
           - Converts characters into dense vector representations
           - Learns semantic meanings of URL components
        
        2. **Convolutional Neural Network (CNN)**
           - Multiple filter sizes (3, 4, 5) for n-gram pattern extraction
           - Captures local features like "http", "login", special character patterns
           - Parallel processing for efficiency
        
        3. **Bidirectional LSTM (BiLSTM)**
           - Processes sequences in both forward and backward directions
           - Captures long-range dependencies and context
           - Understands sequential relationships in URLs
        
        4. **Dense Layers**
           - Fully connected layers for final classification
           - Combines CNN and LSTM features
           - Binary output (phishing/legitimate)
        """)
        
        st.markdown("---")
        st.markdown("### 🎯 Why CNN-BiLSTM? (vs Traditional ML)")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### ❌ Traditional ML Limitations")
            st.markdown("""
            - **Manual Feature Engineering**: Requires explicit feature extraction
            - **Limited Pattern Recognition**: Cannot capture complex sequential patterns
            - **Fixed Features**: Cannot adapt to new phishing techniques
            - **No Context Understanding**: Treats features independently
            - **Examples**: Random Forest, SVM, Logistic Regression
            """)
        
        with col2:
            st.markdown("#### ✅ Deep Learning Advantages")
            st.markdown("""
            - **Automatic Feature Learning**: Learns patterns directly from URLs
            - **Hierarchical Features**: Extracts both low and high-level features
            - **Sequential Understanding**: Captures context and order
            - **Adaptive**: Can generalize to unseen phishing patterns
            - **Robust**: Better handling of variable-length URLs
            """)
        
        st.markdown("---")
        st.markdown("### 📊 Performance Metrics")
        
        # Load metrics if available
        if os.path.exists('evaluation_metrics.csv'):
            metrics_df = pd.read_csv('evaluation_metrics.csv')
            
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Accuracy", f"{metrics_df['accuracy'].values[0]:.4f}")
            with col2:
                st.metric("Precision", f"{metrics_df['precision'].values[0]:.4f}")
            with col3:
                st.metric("Recall", f"{metrics_df['recall'].values[0]:.4f}")
            with col4:
                st.metric("F1-Score", f"{metrics_df['f1_score'].values[0]:.4f}")
        else:
            st.info("Train the model to see performance metrics.")
        
        st.markdown("---")
        st.markdown("### 🔬 Explainability with LIME")
        
        st.markdown("""
        **LIME (Local Interpretable Model-agnostic Explanations)** helps us understand:
        
        - Which characters/patterns influenced the prediction
        - Why the model classified a URL as phishing or legitimate
        - Model transparency and trustworthiness
        
        LIME works by:
        1. Creating variations of the input URL
        2. Getting predictions for these variations
        3. Training a simple interpretable model
        4. Identifying most important features
        """)
        
        st.markdown("---")
        st.markdown("### 💡 Tips for Best Results")
        
        st.markdown("""
        1. **Always include the protocol** (http:// or https://)
        2. **Use complete URLs** including domain and path
        3. **Check the confidence score** - higher confidence = more certain prediction
        4. **Review LIME explanations** to understand why a URL was flagged
        5. **Use batch analysis** for multiple URLs efficiently
        """)


if __name__ == '__main__':
    main()
