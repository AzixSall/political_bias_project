import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from peft import PeftModel
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import json
import asyncio
import aiohttp
from typing import Dict, Any
import time

# ---------------------------
# Configuration
# ---------------------------
MODEL_DIR = "opt125m-bias-classifier"  # Your saved model directory
MAX_LENGTH = 512

# Label mappings (same as training)
label2id = {"Liberal": 0, "Conservative": 1, "Neutral": 2}
id2label = {v: k for k, v in label2id.items()}

class PoliticalBiasClassifier:
    def __init__(self, model_dir):
        """Initialize the classifier using the same logic as your working script"""
        self.model_dir = model_dir
        self.tokenizer = None
        self.model = None
        self.device = None
        
    @st.cache_resource
    def load_model(_self):
        """Load model using exact same logic as your working inference script"""
        try:
            with st.spinner("Loading trained model and tokenizer..."):
                # Identical loading to your working script
                _self.tokenizer = AutoTokenizer.from_pretrained(_self.model_dir)
                _self.model = AutoModelForSequenceClassification.from_pretrained(
                    _self.model_dir,
                    num_labels=len(label2id),
                    id2label=id2label,
                    label2id=label2id,
                    device_map="auto"
                )
                
                # Get the device the model is on
                _self.device = next(_self.model.parameters()).device
                st.success(f"✅ Model loaded on device: {_self.device}")
                
                # Set model to evaluation mode
                _self.model.eval()
                
                return True
                
        except Exception as e:
            st.error(f"❌ Error loading model: {str(e)}")
            return False
    
    def predict_bias(self, text: str) -> Dict[str, Any]:
        """
        Predict bias for a single text input - identical to your working script
        """
        if self.model is None or self.tokenizer is None:
            return {"error": "Model not loaded"}
        
        try:
            # Tokenize input
            inputs = self.tokenizer(
                text, 
                return_tensors="pt", 
                truncation=True, 
                max_length=MAX_LENGTH,
                padding=True
            )
            
            # Move to correct device
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = self.model(**inputs)
                predictions = torch.nn.functional.softmax(outputs.logits, dim=-1)
                predicted_class_id = predictions.argmax().item()
                predicted_label = id2label[predicted_class_id]
                confidence = predictions[0][predicted_class_id].item()
                
                # Get all class probabilities
                all_probs = {id2label[i]: predictions[0][i].item() 
                            for i in range(len(id2label))}
            
            return {
                'predicted_label': predicted_label,
                'confidence': confidence,
                'all_probabilities': all_probs,
                'is_biased': predicted_label != 'Neutral'
            }
            
        except Exception as e:
            return {"error": f"Prediction error: {str(e)}"}

async def call_claude_api(prompt: str, max_tokens: int = 400) -> str:
    """Make async call to Claude API"""
    try:
        async with aiohttp.ClientSession() as session:
            async with session.post(
                "https://api.anthropic.com/v1/messages",
                headers={
                    "Content-Type": "application/json",
                    "anthropic-version": "2023-06-01",
                    "x-api-key": st.secrets.get("ANTHROPIC_API_KEY", "your-api-key-here")
                },
                json={
                    "model": "claude-sonnet-4-20250514",
                    "max_tokens": max_tokens,
                    "messages": [{"role": "user", "content": prompt}]
                }
            ) as response:
                if response.status == 200:
                    data = await response.json()
                    return data['content'][0]['text']
                else:
                    return f"API Error: {response.status}"
    except Exception as e:
        return f"Error calling Claude API: {str(e)}"

def call_claude_api_sync(prompt: str, max_tokens: int = 400) -> str:
    """Synchronous wrapper for Claude API call"""
    try:
        # For Streamlit, we'll use requests instead of aiohttp for simplicity
        headers = {
            "Content-Type": "application/json",
            "anthropic-version": "2023-06-01",
            "x-api-key": st.secrets.get("ANTHROPIC_API_KEY", "your-api-key-here")
        }
        
        data = {
            "model": "claude-sonnet-4-20250514",
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt}]
        }
        
        response = requests.post(
            "https://api.anthropic.com/v1/messages",
            headers=headers,
            json=data,
            timeout=30
        )
        
        if response.status_code == 200:
            return response.json()['content'][0]['text']
        else:
            return f"API Error {response.status_code}: {response.text}"
            
    except requests.exceptions.Timeout:
        return "Error: API request timed out. Please try again."
    except requests.exceptions.RequestException as e:
        return f"Error calling Claude API: {str(e)}"
    except Exception as e:
        return f"Unexpected error: {str(e)}"

def generate_claude_explanation(text: str, predicted_label: str, confidence: float) -> str:
    """Generate explanation using Claude API"""
    if predicted_label == "Neutral":
        return "This text appears neutral and doesn't show clear political bias."
    
    prompt = f"""Analyze this text and explain why it shows {predicted_label.lower()} political bias:

Text: "{text}"

Classification: {predicted_label} (confidence: {confidence:.1%})

Please provide a clear, concise explanation covering:
1. What specific words, phrases, or concepts indicate {predicted_label.lower()} bias
2. What underlying political values or ideologies are reflected
3. How the language or framing reveals political leaning

Keep the explanation factual and educational, around 2-3 sentences."""

    return call_claude_api_sync(prompt, max_tokens=300)

def generate_claude_neutralization(text: str, predicted_label: str) -> str:
    """Generate neutralized version using Claude API"""
    if predicted_label == "Neutral":
        return text
    
    prompt = f"""Please rewrite this text to remove political bias and make it neutral while preserving the core information:

Original text: "{text}"
Current bias: {predicted_label}

Guidelines for neutralization:
- Use objective, factual language
- Remove emotionally charged words
- Present information without advocacy
- Use conditional language where appropriate ("may", "could", "might")
- Avoid absolute statements
- Present multiple perspectives if relevant

Provide only the neutralized version without additional commentary."""

    return call_claude_api_sync(prompt, max_tokens=250)

def create_probability_chart(probabilities: Dict[str, float]) -> go.Figure:
    """Create probability visualization"""
    labels = list(probabilities.keys())
    values = list(probabilities.values())
    colors = ['#ff6b6b', '#4ecdc4', '#45b7d1']  # Red, Teal, Blue
    
    fig = go.Figure(data=[
        go.Bar(
            x=labels,
            y=values,
            marker_color=colors,
            text=[f'{v:.1%}' for v in values],
            textposition='auto',
        )
    ])
    
    fig.update_layout(
        title="Classification Probability Distribution",
        xaxis_title="Political Category",
        yaxis_title="Probability",
        yaxis=dict(tickformat='.0%', range=[0, 1]),
        height=400,
        font=dict(size=12),
        showlegend=False
    )
    
    return fig

# ---------------------------
# Main Streamlit Interface
# ---------------------------
def main():
    st.set_page_config(
        page_title="Political Bias Analyzer AI",
        page_icon="🗳️",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # Main title
    st.title("🗳️ Political Bias Analyzer with AI")
    st.markdown("*Detect, explain, and neutralize political bias in text using artificial intelligence*")
    
    # Sidebar with information
    with st.sidebar:
        st.header("ℹ️ About This Tool")
        st.markdown("""
        **🎯 Main Features:**
        - 🔍 **Automatic classification** of political bias
        - 💭 **AI-powered explanations** using Claude API
        - 🔄 **Intelligent neutralization** of biased text
        - 📊 **Interactive visualizations** of probabilities
        - ✅ **Automatic verification** of neutralization
        """)
        
        st.header("📖 How to Use")
        st.markdown("""
        1. **Enter your text** in the main text area
        2. **Choose analysis options** you want
        3. **Click "Analyze Text"** to get results
        4. **Review explanations** and neutralized version
        """)
        
        st.header("🏷️ Categories Detected")
        st.markdown("""
        - **🔴 Liberal** : Progressive/left-leaning ideologies
        - **🔵 Conservative** : Traditional/right-leaning ideologies  
        - **🟢 Neutral** : No political bias detected
        """)
        
        st.header("🔧 API Settings")
        api_mode = st.radio(
            "Explanation & Neutralization Mode:",
            ["Claude AI (Recommended)"],
            help="Claude AI provides better explanations but requires API key"
        )
        
        if api_mode == "Claude AI (Recommended)":
            if "ANTHROPIC_API_KEY" not in st.secrets:
                st.warning("⚠️ Add your Anthropic API key to `.streamlit/secrets.toml` for Claude AI features")
                st.code('ANTHROPIC_API_KEY = "your-api-key-here"')
    
    # Initialize classifier
    if 'classifier' not in st.session_state:
        st.session_state.classifier = PoliticalBiasClassifier(MODEL_DIR)
        # Load model
        if not st.session_state.classifier.load_model():
            st.error("❌ Unable to load model. Please check the model path.")
            st.stop()
    
    # Main interface with columns
    col_main, col_options = st.columns([3, 1])
    
    with col_main:
        st.header("📝 Text Input for Analysis")
        
        # Main input area
        text_input = st.text_area(
            "Enter text to analyze:",
            height=120,
            placeholder="Enter the text you want to analyze for political bias detection...",
            key="main_text_input"
        )
        
        # Predefined examples
        # st.subheader("💡 Example Texts to Test")
        # examples = {
        #     "🔴 Liberal Example": "The government should increase spending on social programs to reduce inequality and ensure healthcare is a universal right for all citizens.",
        #     "🔵 Conservative Example": "Lower taxes will stimulate economic growth and allow businesses to innovate, as free market capitalism drives prosperity.",
        #     "🌍 Climate Text": "Climate change requires immediate government action and comprehensive regulation to protect our environment for future generations.",
        #     "💼 Economic Text": "Free market capitalism promotes competition and efficiency, enabling entrepreneurs to create jobs and drive innovation in the private sector.",
        #     "🟢 Neutral Text": "The meeting is scheduled for 2 PM in the conference room and will last approximately one hour."
        # }
        
        # cols_examples = st.columns(len(examples))
        # for i, (name, example) in enumerate(examples.items()):
        #     with cols_examples[i]:
        #         if st.button(name, key=f"example_{i}", help=f"Click to use: {example[:50]}..."):
        #             st.session_state.main_text_input = example
        #             st.rerun()
    
    with col_options:
        st.header("⚙️ Analysis Options")
        
        # Configurable options
        show_probabilities = st.checkbox("📊 Show all probabilities", value=True)
        show_chart = st.checkbox("📈 Show probability chart", value=True) 
        generate_explanation = st.checkbox("💭 Generate explanation", value=True)
        generate_neutralization = st.checkbox("🔄 Propose neutralization", value=True)
    
    # Main analysis button
    st.markdown("---")
    if st.button("🔍 **ANALYZE TEXT**", type="primary", use_container_width=True):
        if not text_input.strip():
            st.warning("⚠️ Please enter text to analyze before proceeding.")
            st.stop()
        
        # Progress tracking
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        # Step 1: Classification
        status_text.text("🔍 Classifying text...")
        progress_bar.progress(20)
        
        results = st.session_state.classifier.predict_bias(text_input)
        
        if "error" in results:
            st.error(f"❌ {results['error']}")
            st.stop()
        
        progress_bar.progress(40)
        
        # Display main results
        st.header("📊 Analysis Results")
        
        # Main metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            color_emoji = "🔴" if results['predicted_label'] == "Liberal" else "🔵" if results['predicted_label'] == "Conservative" else "🟢"
            st.metric(
                "Classification",
                f"{color_emoji} {results['predicted_label']}",
            )
        
        with col2:
            st.metric(
                "Confidence",
                f"{results['confidence']:.1%}",
            )
        
        with col3:
            bias_status = "Biased" if results['is_biased'] else "Neutral" 
            st.metric(
                "Status",
                bias_status,
            )
        
        with col4:
            # Neutrality score (inverse of confidence if biased)
            neutrality_score = (1 - results['confidence']) if results['is_biased'] else results['confidence']
            st.metric(
                "Neutrality Score",
                f"{neutrality_score:.1%}"
            )
        
        progress_bar.progress(60)
        
        # Detailed probabilities
        if show_probabilities:
            st.subheader("📈 Detailed Probabilities by Category")
            prob_df = pd.DataFrame([
                {
                    'Category': f"{['🔴','🔵','🟢'][i]} {label}",
                    'Probability': f"{prob:.3f}",
                    'Percentage': f"{prob:.1%}",
                    'Level': "★★★" if prob > 0.6 else "★★☆" if prob > 0.3 else "★☆☆"
                }
                for i, (label, prob) in enumerate(results['all_probabilities'].items())
            ])
            st.dataframe(prob_df, use_container_width=True, hide_index=True)
        
        # Probability chart
        if show_chart:
            st.subheader("📊 Probability Visualization")
            fig = create_probability_chart(results['all_probabilities'])
            st.plotly_chart(fig, use_container_width=True)
        
        progress_bar.progress(80)
        
        # Explanation for biased texts
        if generate_explanation:
            st.subheader("💭 Explanation of Classification")
            status_text.text("💭 Generating explanation...")
            
            # Use Claude API or local explanation based on user choice
            use_claude = api_mode == "Claude AI (Recommended)" and "ANTHROPIC_API_KEY" in st.secrets
            
            if use_claude:
                with st.spinner("🤖 Generating AI explanation with Claude..."):
                    explanation = generate_claude_explanation(
                        text_input, 
                        results['predicted_label'], 
                        results['confidence']
                    )
            else:
                explanation = generate_local_explanation(
                    text_input, 
                    results['predicted_label'], 
                    results['confidence']
                )
            
            if results['is_biased']:
                st.markdown(f"""
                <div style="padding: 1rem; border-left: 4px solid #ff6b6b; background-color: #fff5f5; border-radius: 0.5rem;">
                {explanation}
                </div>
                """, unsafe_allow_html=True)
            else:
                st.success(f"✅ {explanation}")
        
        # Neutralization for biased texts
        if generate_neutralization and results['is_biased']:
            st.subheader("🔄 Text Neutralization")
            status_text.text("🔄 Generating neutralized version...")
            
            # Use Claude API or local neutralization based on user choice
            use_claude = api_mode == "Claude AI (Recommended)" and "ANTHROPIC_API_KEY" in st.secrets
            
            if use_claude:
                with st.spinner("🤖 Generating neutralized version with Claude..."):
                    neutralized_text = generate_claude_neutralization(text_input, results['predicted_label'])
            else:
                neutralized_text = generate_local_neutralization(text_input, results['predicted_label'])
            
            # Side-by-side display
            col_original, col_neutralized = st.columns(2)
            
            with col_original:
                st.markdown("**📝 Original Text:**")
                st.text_area("", value=text_input, height=120, disabled=True, key="original_display")
            
            with col_neutralized:
                st.markdown("**✨ Neutralized Version:**")
                st.text_area("", value=neutralized_text, height=120, disabled=True, key="neutralized_display")
            
            # Verification of neutralization
            st.subheader("✅ Neutralization Verification")
            status_text.text("✅ Verifying neutralization...")
            
            neutralized_results = st.session_state.classifier.predict_bias(neutralized_text)
            
            if "error" not in neutralized_results:
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric(
                        "New Classification",
                        f"{'🟢' if not neutralized_results['is_biased'] else '⚠️'} {neutralized_results['predicted_label']}"
                    )
                
                with col2:
                    st.metric(
                        "New Confidence",
                        f"{neutralized_results['confidence']:.1%}",
                        delta=f"{neutralized_results['confidence'] - results['confidence']:.1%}"
                    )
                
                with col3:
                    neutralization_success = not neutralized_results['is_biased']
                    st.metric(
                        "Neutralization",
                        "✅ Success" if neutralization_success else "⚠️ Partial",
                        delta="Success" if neutralization_success else "Needs improvement"
                    )
                
                # Visual before/after comparison
                if show_chart:
                    st.subheader("📊 Before/After Neutralization Comparison")
                    
                    col_before, col_after = st.columns(2)
                    
                    with col_before:
                        st.markdown("**📊 Before Neutralization**")
                        fig1 = create_probability_chart(results['all_probabilities'])
                        fig1.update_layout(height=300, title="Original Distribution")
                        st.plotly_chart(fig1, use_container_width=True)
                    
                    with col_after:
                        st.markdown("**📊 After Neutralization**")
                        fig2 = create_probability_chart(neutralized_results['all_probabilities'])
                        fig2.update_layout(height=300, title="Neutralized Distribution")
                        st.plotly_chart(fig2, use_container_width=True)
                
                # Summary of improvement
                if neutralization_success:
                    st.success("🎉 **Excellent neutralization!** The text is now classified as neutral.")
                else:
                    st.warning("⚠️ **Partial neutralization.** The text still shows some bias but has improved.")
            
        elif not results['is_biased']:
            st.success("✅ **This text is already considered neutral** - no neutralization needed!")
        
        # Finalization
        progress_bar.progress(100)
        status_text.text("✅ Analysis complete!")
        
        # Clean up interface after brief delay
        time.sleep(1)
        progress_bar.empty()
        status_text.empty()
    
    # Informational footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #666; font-size: 0.9em;">
    🤖 <strong>Political Bias Analyzer AI</strong> | 
    Built with Streamlit, Transformers & Claude API | 
    <em>Results are for analysis and educational purposes</em>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()