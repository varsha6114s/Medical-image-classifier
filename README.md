# Medical Image Classification System

A machine learning-based system for automated classification of medical images using scikit-learn and Streamlit.

## Features

- 🏥 Medical image classification (normal vs abnormal)
- 📊 Interactive visualization of predictions
- 📈 Performance metrics and model information
- 🔄 Training interface for custom datasets
- 📱 Modern and responsive UI

## Tech Stack

- Python 3.x
- scikit-learn
- Streamlit
- NumPy
- PIL (Pillow)
- Plotly
- Pandas
- Seaborn

## Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/medical-image-classifier.git
cd medical-image-classifier
```

2. Run the automated setup:
```bash
python3 setup.py
```

Or install manually:
```bash
pip install -r requirements.txt
python3 create_sample_images.py
python3 train.py --data_dir data
```

## Usage

1. Run the Streamlit app:
```bash
streamlit run app_new.py
```

2. Open your browser and navigate to:
```
http://localhost:8501
```

## Project Structure

```
medical-image-classifier/
├── app_new.py                    # Main Streamlit application
├── app.py                        # Alternative Streamlit app (with more features)
├── model.py                      # Machine learning model implementation
├── train.py                      # Training script
├── create_sample_images.py       # Generate sample medical images
├── demo.py                       # Command-line demo
├── setup.py                      # Automated setup script
├── requirements.txt              # Project dependencies
├── medical_classifier.joblib     # Trained model file
├── confusion_matrix.png          # Model performance visualization
├── data/                         # Training data directory
│   ├── normal/                   # Normal medical images
│   └── abnormal/                 # Abnormal medical images
└── README.md                     # Project documentation
```

## How to Use

1. **Predict**: Upload a medical image to get a classification
2. **History**: View past predictions and confidence trends
3. **Model Info**: Check model performance and architecture
4. **Train**: Upload your own dataset to train a new model

## Deployment

The application can be deployed on:
- Streamlit Cloud
- Heroku
- AWS
- Google Cloud Platform

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Portfolio Integration

To add this project to your portfolio:

1. Create a new project section in your portfolio
2. Include:
   - Project title and description
   - Key features
   - Technologies used
   - GitHub repository link
   - Live demo link (if deployed)
   - Screenshots of the application
3. Highlight your role and contributions
4. Add any relevant metrics or achievements

## Contact

Your Name - your.email@example.com

Project Link: [https://github.com/yourusername/medical-image-classifier](https://github.com/yourusername/medical-image-classifier) 