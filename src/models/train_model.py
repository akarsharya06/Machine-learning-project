"""
Train soil type classification models.
"""

import pandas as pd
import numpy as np
import joblib
import os
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.pipeline import Pipeline
import warnings
warnings.filterwarnings('ignore')

def load_data(filepath):
    """Load and preprocess the soil dataset."""
    df = pd.read_csv(filepath)
    print(f"Loaded dataset with shape: {df.shape}")
    return df

def prepare_features(df):
    """Prepare features and target variable."""
    # Separate features and target
    X = df.drop('soil_type', axis=1)
    y = df['soil_type']

    # Encode target labels
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    print(f"Features shape: {X.shape}")
    print(f"Classes: {le.classes_}")
    print(f"Encoded classes: {np.unique(y_encoded)}")

    return X, y_encoded, le

def train_and_evaluate_models(X, y, feature_names):
    """Train multiple models and evaluate their performance."""
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"Training set size: {X_train.shape[0]}")
    print(f"Test set size: {X_test.shape[0]}")

    # Define models
    models = {
        'Random Forest': Pipeline([
            ('scaler', StandardScaler()),
            ('classifier', RandomForestClassifier(n_estimators=100, random_state=42))
        ]),
        'SVM': Pipeline([
            ('scaler', StandardScaler()),
            ('classifier', SVC(kernel='rbf', random_state=42))
        ]),
        'KNN': Pipeline([
            ('scaler', StandardScaler()),
            ('classifier', KNeighborsClassifier(n_neighbors=5))
        ]),
        'Gradient Boosting': Pipeline([
            ('scaler', StandardScaler()),
            ('classifier', GradientBoostingClassifier(n_estimators=100, random_state=42))
        ])
    }

    results = {}

    for name, model in models.items():
        print(f"\n{'='*50}")
        print(f"Training {name}...")

        # Train model
        model.fit(X_train, y_train)

        # Cross-validation
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')
        print(f"Cross-validation accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")

        # Test set evaluation
        y_pred = model.predict(X_test)
        test_accuracy = accuracy_score(y_test, y_pred)
        print(f"Test accuracy: {test_accuracy:.4f}")

        results[name] = {
            'model': model,
            'cv_score': cv_scores.mean(),
            'test_accuracy': test_accuracy,
            'y_test': y_test,
            'y_pred': y_pred
        }

    return results, X_train, X_test, y_train, y_test

def select_best_model(results, label_encoder):
    """Select the best performing model."""
    best_model_name = max(results.keys(), key=lambda k: results[k]['test_accuracy'])
    best_result = results[best_model_name]

    print(f"\n{'='*50}")
    print(f"Best Model: {best_model_name}")
    print(f"Test Accuracy: {best_result['test_accuracy']:.4f}")

    return best_model_name, best_result

def save_model(model, label_encoder, feature_names, filepath):
    """Save the trained model and preprocessing objects."""
    model_data = {
        'model': model,
        'label_encoder': label_encoder,
        'feature_names': feature_names
    }
    joblib.dump(model_data, filepath)
    print(f"Model saved to {filepath}")

def main():
    """Main training pipeline."""
    # Load data
    df = load_data(os.path.join('..', 'data', 'raw', 'soil_data.csv'))

    # Prepare features
    X, y, label_encoder = prepare_features(df)
    feature_names = X.columns.tolist()

    # Train and evaluate models
    results, X_train, X_test, y_train, y_test = train_and_evaluate_models(X, y, feature_names)

    # Select best model
    best_model_name, best_result = select_best_model(results, label_encoder)

    # Print detailed classification report for best model
    print(f"\n{'='*50}")
    print(f"Classification Report - {best_model_name}")
    print(classification_report(best_result['y_test'], best_result['y_pred'],
                                target_names=label_encoder.classes_))

    # Print confusion matrix
    print(f"\nConfusion Matrix - {best_model_name}")
    cm = confusion_matrix(best_result['y_test'], best_result['y_pred'])
    print(pd.DataFrame(cm, index=label_encoder.classes_, columns=label_encoder.classes_))

    # Save best model
    save_model(best_result['model'], label_encoder, feature_names, os.path.join('..', 'models', 'best_model.joblib'))

    return best_result['model'], label_encoder

if __name__ == "__main__":
    model, le = main()