"""
Predict soil type for new soil samples.
"""

import joblib
import pandas as pd
import numpy as np
import os

def load_model(filepath):
    """Load trained model and preprocessing objects."""
    model_data = joblib.load(filepath)
    return model_data

def predict_soil_type(model_data, sample):
    """
    Predict soil type for a single sample.

    Parameters:
    -----------
    model_data : dict
        Dictionary containing model, label_encoder, and feature_names
    sample : dict
        Dictionary with soil parameters (keys must match training features)

    Returns:
    --------
    str : Predicted soil type
    float : Prediction probability
    """
    model = model_data['model']
    le = model_data['label_encoder']
    feature_names = model_data['feature_names']

    # Create DataFrame from sample
    sample_df = pd.DataFrame([sample])[feature_names]

    # Make prediction
    prediction = model.predict(sample_df)[0]
    probabilities = model.predict_proba(sample_df)[0]

    # Get predicted class name
    soil_type = le.inverse_transform([prediction])[0]
    confidence = max(probabilities)

    return soil_type, confidence, probabilities

def predict_batch(model_data, samples_df):
    """
    Predict soil types for multiple samples.

    Parameters:
    -----------
    model_data : dict
        Dictionary containing model, label_encoder, and feature_names
    samples_df : DataFrame
        DataFrame with soil parameters

    Returns:
    --------
    list : List of tuples (predicted_type, confidence)
    """
    model = model_data['model']
    le = model_data['label_encoder']
    feature_names = model_data['feature_names']

    # Ensure correct column order
    samples_df = samples_df[feature_names]

    # Make predictions
    predictions = model.predict(samples_df)
    probabilities = model.predict_proba(samples_df)

    results = []
    for pred, probs in zip(predictions, probabilities):
        soil_type = le.inverse_transform([pred])[0]
        confidence = max(probs)
        results.append((soil_type, confidence))

    return results

def main():
    """Example usage of the prediction function."""
    # Load trained model
    model_data = load_model(os.path.join('..', 'models', 'best_model.joblib'))

    # Example soil sample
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
    soil_type, confidence, probs = predict_soil_type(model_data, sample)

    print(f"Predicted Soil Type: {soil_type}")
    print(f"Confidence: {confidence:.2%}")

    return soil_type

if __name__ == "__main__":
    main()