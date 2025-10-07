#!/usr/bin/env python3
"""
Demo script to test the medical image classifier without Streamlit
"""

from PIL import Image
import numpy as np
from model import MedicalImageClassifier

def main():
    print("🏥 Medical Image Classifier Demo")
    print("=" * 40)
    
    # Load the trained model
    print("Loading trained model...")
    try:
        model = MedicalImageClassifier.load('medical_classifier.joblib')
        print("✅ Model loaded successfully!")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return
    
    # Test with sample images
    print("\nTesting with sample images...")
    
    # Test normal image
    normal_img_path = 'data/normal/normal_0.jpg'
    if os.path.exists(normal_img_path):
        img = Image.open(normal_img_path)
        prediction, confidence = model.predict(img)
        print(f"Normal image prediction: {prediction} (confidence: {max(confidence):.2%})")
    
    # Test abnormal image
    abnormal_img_path = 'data/abnormal/abnormal_0.jpg'
    if os.path.exists(abnormal_img_path):
        img = Image.open(abnormal_img_path)
        prediction, confidence = model.predict(img)
        print(f"Abnormal image prediction: {prediction} (confidence: {max(confidence):.2%})")
    
    print("\n✅ Demo completed successfully!")
    print("\nTo run the full Streamlit app:")
    print("streamlit run app_new.py")

if __name__ == "__main__":
    import os
    main()