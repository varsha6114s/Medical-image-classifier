#!/usr/bin/env python3
"""
Setup script for Medical Image Classification System
"""

import subprocess
import sys
import os

def install_requirements():
    """Install required packages"""
    print("Installing required packages...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✅ Requirements installed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Error installing requirements: {e}")
        return False

def create_sample_data():
    """Create sample medical images"""
    print("Creating sample medical images...")
    try:
        subprocess.check_call([sys.executable, "create_sample_images.py"])
        print("✅ Sample images created successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Error creating sample images: {e}")
        return False

def train_model():
    """Train the medical image classifier"""
    print("Training the medical image classifier...")
    try:
        subprocess.check_call([sys.executable, "train.py", "--data_dir", "data"])
        print("✅ Model trained successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Error training model: {e}")
        return False

def test_system():
    """Test the complete system"""
    print("Testing the system...")
    try:
        subprocess.check_call([sys.executable, "demo.py"])
        print("✅ System test completed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Error testing system: {e}")
        return False

def main():
    """Main setup function"""
    print("🏥 Medical Image Classification System Setup")
    print("=" * 50)
    
    steps = [
        ("Installing requirements", install_requirements),
        ("Creating sample data", create_sample_data),
        ("Training model", train_model),
        ("Testing system", test_system)
    ]
    
    for step_name, step_func in steps:
        print(f"\n📋 {step_name}...")
        if not step_func():
            print(f"❌ Setup failed at: {step_name}")
            sys.exit(1)
    
    print("\n🎉 Setup completed successfully!")
    print("\nTo run the application:")
    print("streamlit run app_new.py")
    print("\nThen open your browser to: http://localhost:8501")

if __name__ == "__main__":
    main()