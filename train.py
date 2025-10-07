import os
import argparse
import numpy as np
from model import MedicalImageClassifier
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from tqdm import tqdm

def load_dataset(data_dir):
    """Load dataset with progress tracking"""
    print("Loading dataset...")
    images = []
    labels = []
    class_names = sorted(os.listdir(data_dir))
    
    for class_name in class_names:
        if class_name.startswith('.'):  # Skip hidden files like .DS_Store
            continue
        class_dir = os.path.join(data_dir, class_name)
        if not os.path.isdir(class_dir):
            continue
            
        print(f"Loading {class_name} images...")
        for filename in tqdm(os.listdir(class_dir)):
            if filename.endswith(('.png', '.jpg', '.jpeg')):
                img_path = os.path.join(class_dir, filename)
                img = Image.open(img_path)
                # Convert to RGB if needed
                if img.mode == 'RGBA':
                    img = img.convert('RGB')
                # Resize for faster processing
                img = img.resize((224, 224), Image.LANCZOS)
                images.append(img)  # Keep as PIL Image
                labels.append(0 if class_name == 'normal' else 1)
    
    valid_classes = [c for c in class_names if not c.startswith('.')]
    print(f"Found {len(images)} images in {len(valid_classes)} classes: {valid_classes}")
    return images, np.array(labels), valid_classes

def plot_confusion_matrix(y_true, y_pred, class_names):
    """Plot confusion matrix with better visualization"""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names,
                yticklabels=class_names)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.close()

def main():
    parser = argparse.ArgumentParser(description='Train medical image classifier')
    parser.add_argument('--data_dir', type=str, required=True,
                        help='Path to the data directory')
    parser.add_argument('--model_save_path', type=str, default='medical_classifier.joblib',
                        help='Path to save the trained model')
    args = parser.parse_args()
    
    # Load dataset
    X, y, class_names = load_dataset(args.data_dir)
    
    # Initialize and train model
    print("Training model...")
    model = MedicalImageClassifier()
    model.train(X, y)
    
    # Evaluate model
    print("Evaluating model...")
    y_pred = []
    for img in tqdm(X):
        pred, _ = model.predict(img)
        y_pred.append(0 if pred == 'normal' else 1)
    
    # Print classification report
    print("\nClassification Report:")
    print(classification_report(y, y_pred, target_names=class_names))
    
    # Plot and save confusion matrix
    plot_confusion_matrix(y, y_pred, class_names)
    print("Confusion matrix saved as 'confusion_matrix.png'")
    
    # Save model
    model.save(args.model_save_path)
    print(f"Model saved to {args.model_save_path}")

if __name__ == "__main__":
    main() 