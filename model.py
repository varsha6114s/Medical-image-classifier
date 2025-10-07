import numpy as np
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import joblib
import os
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

class MedicalImageClassifier:
    def __init__(self):
        self.model = RandomForestClassifier(n_estimators=50, max_depth=10, random_state=42)
        self.scaler = StandardScaler()
        self.feature_size = 100  # Reduced feature size for faster processing
    
    def extract_features(self, image):
        """Extract features from the image without caching"""
        # Convert to grayscale if needed
        if image.mode != 'L':
            image = image.convert('L')
        
        # Convert to numpy array
        img_array = np.array(image)
        
        # Extract basic statistical features
        features = []
        
        # Mean and standard deviation
        features.extend([np.mean(img_array), np.std(img_array)])
        
        # Histogram features
        hist, _ = np.histogram(img_array.flatten(), bins=10, range=(0, 256))
        features.extend(hist)
        
        # Edge features (simple gradient)
        grad_x = np.gradient(img_array, axis=0)
        grad_y = np.gradient(img_array, axis=1)
        features.extend([np.mean(np.abs(grad_x)), np.mean(np.abs(grad_y))])
        
        # Texture features (local binary patterns)
        texture = np.zeros_like(img_array)
        for i in range(1, img_array.shape[0]-1):
            for j in range(1, img_array.shape[1]-1):
                center = img_array[i,j]
                pattern = 0
                pattern |= (img_array[i-1,j-1] > center) << 0
                pattern |= (img_array[i-1,j] > center) << 1
                pattern |= (img_array[i-1,j+1] > center) << 2
                pattern |= (img_array[i,j+1] > center) << 3
                pattern |= (img_array[i+1,j+1] > center) << 4
                pattern |= (img_array[i+1,j] > center) << 5
                pattern |= (img_array[i+1,j-1] > center) << 6
                pattern |= (img_array[i,j-1] > center) << 7
                texture[i,j] = pattern
        
        features.extend([np.mean(texture), np.std(texture)])
        
        # Pad or truncate features to match feature_size
        if len(features) < self.feature_size:
            features.extend([0] * (self.feature_size - len(features)))
        else:
            features = features[:self.feature_size]
        
        return np.array(features)
    
    def train(self, X, y):
        """Train the model"""
        # Extract features
        X_features = np.array([self.extract_features(img) for img in X])
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X_features)
        
        # Train model
        self.model.fit(X_scaled, y)
        
        return self
    
    def predict(self, image):
        """Make prediction for a single image"""
        # Convert numpy array to PIL Image if needed
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image.astype('uint8'))
        
        # Extract features
        features = self.extract_features(image)
        
        # Scale features
        features_scaled = self.scaler.transform(features.reshape(1, -1))
        
        # Make prediction
        prediction_num = self.model.predict(features_scaled)[0]
        probabilities = self.model.predict_proba(features_scaled)[0]
        
        # Convert numeric prediction to string
        prediction = 'normal' if prediction_num == 0 else 'abnormal'
        
        return prediction, probabilities
    
    def save(self, path):
        """Save the model"""
        joblib.dump({
            'model': self.model,
            'scaler': self.scaler,
            'feature_size': self.feature_size
        }, path)
    
    @classmethod
    def load(cls, path):
        """Load the model"""
        data = joblib.load(path)
        classifier = cls()
        classifier.model = data['model']
        classifier.scaler = data['scaler']
        classifier.feature_size = data['feature_size']
        return classifier 