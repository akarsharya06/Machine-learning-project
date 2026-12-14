# 🌱 Soil Type Classification Project

A machine learning project for classifying soil types based on chemical and physical properties.

## 📋 Project Overview

This project implements an end-to-end machine learning pipeline to classify soil types (Clay, Loam, Sandy, Silt, Peat) based on various soil parameters including pH, nutrient levels, moisture content, and color values.

## 🎯 Objectives

1. Build a classification model to predict soil types
2. Achieve high accuracy (>95%) in soil type prediction
3. Identify the most important features for soil classification
4. Provide a deployable model for real-world use

## 🗂️ Project Structure

```
soil-classification/
├── data/
│   ├── raw/                    # Raw dataset (soil_data.csv)
│   └── processed/              # Preprocessed data (future use)
├── src/
│   ├── data/                   # Data generation scripts
│   │   └── generate_dataset.py # Synthetic dataset generator
│   ├── models/                 # Model training and prediction
│   │   ├── train_model.py      # Model training script
│   │   └── predict.py          # Prediction utilities
│   ├── features/               # Feature engineering (future use)
│   └── visualization/          # Visualization tools (future use)
├── notebooks/                  # Jupyter notebooks
│   ├── 01_exploratory_analysis.ipynb
│   └── 02_model_training.ipynb
├── models/                     # Saved models
│   └── best_model.joblib       # Trained Random Forest model
├── reports/
│   └── final_report.md         # Project documentation
├── requirements.txt            # Python dependencies
├── run_all.bat                 # Complete pipeline script
└── README.md                   # This file
```

## 📊 Features Used

### Input Features (12 total):
- **pH** - Soil acidity/alkalinity (3.0 - 9.0)
- **organic_matter** - Organic content percentage (0-20%)
- **nitrogen** - Nitrogen content (ppm)
- **phosphorus** - Phosphorus content (ppm)
- **potassium** - Potassium content (ppm)
- **moisture** - Moisture content percentage (0-60%)
- **sand** - Sand percentage (textural component)
- **silt** - Silt percentage (textural component)
- **clay** - Clay percentage (textural component)
- **L** - Lightness (CIELAB color space)
- **a** - Red-green (CIELAB color space)
- **b** - Yellow-blue (CIELAB color space)

### Target Variable:
- **soil_type** - One of 5 types: Clay, Loam, Sandy, Silt, Peat

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run Complete Pipeline

**On Windows:**
```bash
run_all.bat
```

**Manually:**
```bash
python src/data/generate_dataset.py
python src/models/train_model.py
```

### 3. Make Predictions

```python
from src.models.predict import load_model, predict_soil_type

# Load the trained model
model_data = load_model('models/best_model.joblib')

# New soil sample
sample = {
    'pH': 6.5,
    'organic_matter': 4.5,
    'nitrogen': 32,
    'phosphorus': 18,
    'potassium': 175,
    'moisture': 28,
    'sand': 38,
    'silt': 42,
    'clay': 20,
    'L': 54,
    'a': 29,
    'b': 38
}

# Predict soil type
soil_type, confidence = predict_soil_type(model_data, sample)
print(f"Predicted: {soil_type} ({confidence:.1%})")
```

## 📈 Model Performance

| Model | Test Accuracy |
|-------|--------------|
| **Random Forest** (Best) | >95% |
| Gradient Boosting | ~93% |
| SVM (RBF Kernel) | ~90% |
| K-Nearest Neighbors | ~87% |

### Best Model: Random Forest Classifier
- **Algorithm**: Ensemble of decision trees
- **Hyperparameters**: 100 estimators
- **Feature Scaling**: StandardScaler
- **Cross-validation**: 5-fold CV

## 🔬 Methodology

1. **Data Generation**: Created 1000 synthetic samples (200 per soil type)
2. **Preprocessing**: Feature scaling, label encoding
3. **Model Training**: Multiple algorithms compared
4. **Evaluation**: Accuracy, confusion matrix, cross-validation
5. **Feature Importance**: Random Forest feature importance analysis

## 📝 Key Findings

1. **Clay soils** are characterized by:
   - High clay content (~60%)
   - Neutral to slightly alkaline pH (~7.0)
   - Moderate organic matter (~3.5%)

2. **Sandy soils** are characterized by:
   - High sand content (~80%)
   - Acidic pH (~6.0)
   - Low organic matter (~1.5%)

3. **Peat soils** are characterized by:
   - Very high organic matter (~15%)
   - Acidic pH (~5.0)
   - High clay content

4. **Most important features** for classification:
   - Clay content
   - Sand percentage
   - Organic matter
   - pH level

## 📊 Visualizations

The Jupyter notebooks include:
- Soil type distribution charts
- Correlation heatmaps
- Feature distributions by soil type
- Model performance comparison
- Confusion matrices

## 🔧 Technical Details

- **Language**: Python 3.x
- **Libraries**: scikit-learn, pandas, numpy, matplotlib, seaborn
- **Model Format**: joblib (pickle-based serialization)
- **Cross-platform**: Works on Windows, macOS, Linux

## 📚 References

- Dataset inspired by standard soil science parameters
- Soil classification based on USDA soil texture triangle

## 👨‍💻 Author

BTech 4th Year Student - Machine Learning Project

## 📜 License

Educational project - Free to use for learning purposes.