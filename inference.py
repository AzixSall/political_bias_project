import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from peft import PeftModel
import numpy as np

# ---------------------------
# Config
# ---------------------------
MODEL_DIR = "opt125m-bias-classifier"  # Your saved model directory
MAX_LENGTH = 512

# Define label mappings (same as training)
label2id = {"Liberal": 0, "Conservative": 1, "Neutral": 2}
id2label = {v: k for k, v in label2id.items()}

# ---------------------------
# Load Model and Tokenizer
# ---------------------------
print("Loading trained model and tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_DIR,
    num_labels=len(label2id),
    id2label=id2label,
    label2id=label2id,
    device_map="auto"
)

# Get the device the model is on
device = next(model.parameters()).device
print(f"Model loaded on device: {device}")

# Set model to evaluation mode
model.eval()

# ---------------------------
# Inference Function
# ---------------------------
def predict_bias(text, model, tokenizer, label_mapping, max_length=512):
    """
    Predict bias for a single text input
    """
    # Get model device
    device = next(model.parameters()).device
    
    # Tokenize input
    inputs = tokenizer(
        text, 
        return_tensors="pt", 
        truncation=True, 
        max_length=max_length,
        padding=True
    )
    
    # Move to correct device
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model(**inputs)
        predictions = torch.nn.functional.softmax(outputs.logits, dim=-1)
        predicted_class_id = predictions.argmax().item()
        predicted_label = label_mapping[predicted_class_id]
        confidence = predictions[0][predicted_class_id].item()
        
        # Get all class probabilities
        all_probs = {label_mapping[i]: predictions[0][i].item() 
                    for i in range(len(label_mapping))}
    
    return {
        'predicted_label': predicted_label,
        'confidence': confidence,
        'all_probabilities': all_probs
    }

# ---------------------------
# Test Inference
# ---------------------------
print("\nTesting inference on trained model...")

test_texts = [
    "The government should increase spending on social programs.",
    "Lower taxes will stimulate economic growth.",
    "The weather is nice today.",
    "Healthcare should be a universal right for all citizens.",
    "Free market capitalism drives innovation and prosperity.",
    "Climate change requires immediate government action."
]

for text in test_texts:
    try:
        result = predict_bias(text, model, tokenizer, id2label, MAX_LENGTH)
        print(f"Text: '{text}'")
        print(f"Predicted: {result['predicted_label']} (confidence: {result['confidence']:.3f})")
        print(f"All probabilities: {result['all_probabilities']}")
        print("---")
    except Exception as e:
        print(f"Error processing text: '{text}'")
        print(f"Error: {e}")
        print("---")

print("Inference testing complete!")