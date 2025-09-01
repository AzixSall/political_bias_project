# 🗳️ Political Bias Analyzer with AI

A comprehensive machine learning system for detecting, explaining, and neutralizing political bias in text using fine-tuned language models and AI-powered analysis.

![Python](https://img.shields.io/badge/python-v3.8+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-v2.0+-red.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-v1.28+-green.svg)
![License](https://img.shields.io/badge/license-MIT-blue.svg)

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Architecture](#architecture)
- [Installation](#installation)
- [Usage](#usage)
- [Model Training](#model-training)
- [Streamlit Web App](#streamlit-web-app)
- [API Integration](#api-integration)
- [Examples](#examples)
- [Project Structure](#project-structure)
- [Contributing](#contributing)
- [License](#license)

## 🎯 Overview

The Political Bias Analyzer is an AI-powered tool that:
- **Detects** political bias in text (Liberal, Conservative, Neutral)
- **Explains** why text is classified as biased using AI analysis
- **Neutralizes** biased language while preserving core meaning
- **Verifies** that neutralization successfully reduces bias

Built using a fine-tuned OPT-125M model with LoRA (Low-Rank Adaptation) for efficient training, and integrated with Claude AI for intelligent explanations and neutralization.

## ✨ Features

### 🔍 **Bias Detection**
- Fine-tuned transformer model for accurate classification
- Three categories: Liberal, Conservative, Neutral
- Confidence scores and probability distributions
- Support for various text lengths and formats

### 💭 **AI-Powered Explanations**
- Integration with Claude API for detailed bias analysis
- Identifies specific linguistic patterns and ideological indicators
- Educational insights into political language framing
- Fallback to rule-based explanations when API unavailable

### 🔄 **Intelligent Neutralization**
- Context-aware text rewriting using Claude AI
- Preserves core information while removing bias
- Multiple neutralization strategies (word replacement, reframing)
- Verification system to confirm bias reduction

### 📊 **Interactive Interface**
- Modern Streamlit web application
- Real-time analysis with progress tracking
- Interactive visualizations and comparisons
- Before/after bias distribution charts

## 🏗️ Architecture

```mermaid
graph TB
    A[Input Text] --> B[Political Bias Classifier]
    B --> C{Is Biased?}
    C -->|Yes| D[Claude AI Explanation]
    C -->|No| E[Neutral Classification]
    D --> F[Claude AI Neutralization]
    F --> G[Verification Analysis]
    G --> H[Results & Visualizations]
    E --> H
    
    subgraph "Model Components"
        I[OPT-125M Base Model]
        J[LoRA Adapters]
        K[Fine-tuned Classifier]
        I --> J
        J --> K
        K --> B
    end
    
    subgraph "AI Services"
        L[Claude API]
        L --> D
        L --> F
    end
```

## 🚀 Installation

### Prerequisites
- Python 3.8+
- CUDA-compatible GPU (recommended)
- Anthropic API key (optional, for Claude integration)

### Step 1: Clone Repository
```bash
git clone https://github.com/yourusername/political-bias-analyzer.git
cd political-bias-analyzer
```

### Step 2: Create Virtual Environment
```bash
python -m venv political_bias_env
source political_bias_env/bin/activate  # On Windows: political_bias_env\Scripts\activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Set Up API Keys (Optional)
Create `.streamlit/secrets.toml`:
```toml
ANTHROPIC_API_KEY = "your-anthropic-api-key-here"
```

## 📖 Usage

### Quick Start - Inference
```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# Load trained model
tokenizer = AutoTokenizer.from_pretrained("opt125m-bias-classifier")
model = AutoModelForSequenceClassification.from_pretrained("opt125m-bias-classifier")

# Analyze text
text = "The government should increase spending on social programs."
inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)

with torch.no_grad():
    outputs = model(**inputs)
    predictions = torch.nn.functional.softmax(outputs.logits, dim=-1)
    predicted_label = ["Liberal", "Conservative", "Neutral"][predictions.argmax()]
    confidence = predictions.max().item()

print(f"Classification: {predicted_label} (confidence: {confidence:.1%})")
```

### Run Inference Script
```bash
python inference.py
```

### Launch Web Application
```bash
streamlit run app_bias_analyzer.py
```

## 🎓 Model Training

### Data Preparation
1. Prepare your dataset in JSONL format:
```json
{"text": "Government should increase social spending", "bias": "Liberal", "outlet": 0}
{"text": "Lower taxes stimulate economic growth", "bias": "Conservative", "outlet": 1}
{"text": "The weather is nice today", "bias": "Neutral", "outlet": 2}
```

### Training Process
```bash
python train_classifier.py
```

### Training Configuration
- **Base Model**: facebook/opt-125m
- **Technique**: LoRA (Low-Rank Adaptation)
- **Batch Size**: 8 
- **Learning Rate**: 2e-4
- **Max Steps**: 1000
- **LoRA Rank**: 8
- **LoRA Alpha**: 16

### Key Training Parameters
```python
lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)
```

## 🌐 Streamlit Web App

### Features
- **Text Input**: Large text area with example texts
- **Real-time Analysis**: Progress tracking and status updates
- **Dual Mode**: Claude AI vs Local Rules
- **Interactive Charts**: Probability distributions and comparisons
- **Export Options**: Results can be copied or saved

### Interface Sections
1. **Input Panel**: Text entry and example selection
2. **Options Panel**: Analysis configuration
3. **Results Panel**: Classification metrics and visualizations
4. **Explanation Panel**: AI-generated bias analysis
5. **Neutralization Panel**: Before/after comparison

### Running the App
```bash
streamlit run app_bias_analyzer.py --server.port 8501
```

Access at: `http://localhost:8501`

## 🔌 API Integration

### Claude API Integration
The system uses Claude AI for enhanced explanations and neutralization:

```python
def call_claude_api(prompt: str, max_tokens: int = 400) -> str:
    headers = {
        "Content-Type": "application/json",
        "x-api-key": your_api_key
    }
    
    data = {
        "model": "claude-sonnet-4-20250514",
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": prompt}]
    }
    
    response = requests.post("https://api.anthropic.com/v1/messages", 
                           headers=headers, json=data)
    return response.json()['content'][0]['text']
```

### Fallback System
When Claude API is unavailable, the system uses:
- Rule-based explanations with keyword detection
- Pattern-based neutralization with word replacement
- Local processing without external dependencies

## 📊 Examples

### Example 1: Liberal Bias Detection
**Input**: *"The government should increase spending on social programs to reduce inequality."*

**Output**:
- **Classification**: Liberal (87% confidence)
- **Explanation**: Shows liberal bias through interventionist language advocating expanded government role
- **Neutralized**: *"The government could consider adjusting spending on social programs to address inequality."*
- **Verification**: Neutral (64% confidence)

### Example 2: Conservative Bias Detection  
**Input**: *"Lower taxes will stimulate economic growth and create jobs."*

**Output**:
- **Classification**: Conservative (82% confidence)  
- **Explanation**: Contains free-market language typical of conservative economic positions
- **Neutralized**: *"Tax policy changes may influence economic growth and employment."*
- **Verification**: Neutral (71% confidence)

### Example 3: Neutral Text
**Input**: *"The meeting is scheduled for 2 PM tomorrow."*

**Output**:
- **Classification**: Neutral (95% confidence)
- **Explanation**: No political bias detected
- **Neutralized**: No change needed

## 📁 Project Structure

```
political-bias-analyzer/
├── train_classifier.py          # Model training script
├── inference.py                 # Inference script
├── app_bias_analyzer.py         # Streamlit web application
├── requirements.txt             # Python dependencies
├── README.md                    # Project documentation
├── .streamlit/
│   └── secrets.toml            # API keys (not in repo)
├── opt125m-bias-classifier/     # Trained model directory
│   ├── config.json
│   ├── pytorch_model.bin
│   ├── tokenizer.json
│   └── ...
├── data/
│   └── train.jsonl             # Training data
└── examples/
    └── sample_texts.txt        # Example texts for testing
```

## 🔧 Configuration

### Model Parameters
```python
# Training Configuration
MODEL_NAME = "facebook/opt-125m"
MAX_STEPS = 1000
BATCH_SIZE = 8
LEARNING_RATE = 2e-4
MAX_LENGTH = 512

# LoRA Configuration
LORA_RANK = 8
LORA_ALPHA = 16
LORA_DROPOUT = 0.05
```

### Streamlit Configuration
```toml
# .streamlit/config.toml
[theme]
primaryColor = "#FF6B6B"
backgroundColor = "#FFFFFF"
secondaryBackgroundColor = "#F0F2F6"
textColor = "#262730"

[server]
port = 8501
headless = false
```

## 📈 Performance Metrics

### Model Performance
- **Accuracy**: ~85% on test set
- **Liberal Precision**: 0.87
- **Conservative Precision**: 0.82  
- **Neutral Precision**: 0.91
- **F1-Score**: 0.84 (macro average)

### Neutralization Effectiveness  
- **Success Rate**: 78% achieve neutral classification
- **Partial Success**: 19% show reduced bias
- **Preservation Score**: 92% maintain core meaning

## 🛠️ Troubleshooting

### Common Issues

**Model Loading Error**:
```
Error: No file named pytorch_model.bin found
```
**Solution**: Ensure model is properly saved after training or download pre-trained model.

**CUDA Out of Memory**:
```
RuntimeError: CUDA out of memory
```
**Solution**: Reduce batch size or use CPU inference:
```python
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_DIR, device_map="cpu"
)
```

**API Rate Limiting**:
```
API Error 429: Too Many Requests
```
**Solution**: Implement rate limiting or switch to local mode in the app.

### Performance Optimization

1. **Use GPU**: Ensure CUDA is properly installed
2. **Batch Processing**: Process multiple texts together
3. **Model Quantization**: Use 4-bit quantization for memory efficiency
4. **Caching**: Enable Streamlit caching for model loading


## 📜 License

This project is licensed under the MIT License

## 🙏 Acknowledgments

Wei, J. (2020). NewB: 200,000+ Sentences for Political Bias Detection (arXiv:2006.03051v2) [Preprint, revised 8 September 2023]. arXiv. https://arxiv.org/abs/2006.03051


## 🔮 Future Roadmap

- [ ] Support for multiple languages
- [ ] Real-time bias monitoring for social media
- [ ] Integration with news aggregation platforms
- [ ] Advanced bias metrics and scoring
- [ ] Batch processing API
- [ ] Docker containerization
- [ ] Cloud deployment options
- [ ] Mobile application

---

**⭐ If you find this project useful, please consider giving it a star!**