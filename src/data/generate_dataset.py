"""
Generate synthetic soil dataset for classification project.
This creates realistic soil type data for learning purposes.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import yaml

# Set random seed for reproducibility
np.random.seed(42)

# Define soil types with their characteristic properties
SOIL_TYPES = {
    'Clay': {
        'pH_mean': 7.0, 'pH_std': 0.5,
        'organic_matter_mean': 3.5, 'organic_matter_std': 1.0,
        'nitrogen_mean': 25, 'nitrogen_std': 8,
        'phosphorus_mean': 15, 'phosphorus_std': 5,
        'potassium_mean': 150, 'potassium_std': 40,
        'moisture_mean': 35, 'moisture_std': 5,
        'sand_mean': 10, 'sand_std': 3,
        'silt_mean': 30, 'silt_std': 5,
        'clay_mean': 60, 'clay_std': 8,
        'L_mean': 45, 'L_std': 5,
        'a_mean': 25, 'a_std': 8,
        'b_mean': 30, 'b_std': 6
    },
    'Loam': {
        'pH_mean': 6.5, 'pH_std': 0.4,
        'organic_matter_mean': 5.0, 'organic_matter_std': 1.5,
        'nitrogen_mean': 30, 'nitrogen_std': 10,
        'phosphorus_mean': 20, 'phosphorus_std': 7,
        'potassium_mean': 180, 'potassium_std': 50,
        'moisture_mean': 30, 'moisture_std': 6,
        'sand_mean': 40, 'sand_std': 10,
        'silt_mean': 40, 'silt_std': 8,
        'clay_mean': 20, 'clay_std': 5,
        'L_mean': 55, 'L_std': 6,
        'a_mean': 30, 'a_std': 10,
        'b_mean': 40, 'b_std': 8
    },
    'Sandy': {
        'pH_mean': 6.0, 'pH_std': 0.6,
        'organic_matter_mean': 1.5, 'organic_matter_std': 0.5,
        'nitrogen_mean': 15, 'nitrogen_std': 5,
        'phosphorus_mean': 10, 'phosphorus_std': 3,
        'potassium_mean': 80, 'potassium_std': 20,
        'moisture_mean': 20, 'moisture_std': 4,
        'sand_mean': 80, 'sand_std': 5,
        'silt_mean': 15, 'silt_std': 4,
        'clay_mean': 5, 'clay_std': 2,
        'L_mean': 70, 'L_std': 8,
        'a_mean': 20, 'a_std': 6,
        'b_mean': 25, 'b_std': 5
    },
    'Silt': {
        'pH_mean': 6.8, 'pH_std': 0.4,
        'organic_matter_mean': 4.0, 'organic_matter_std': 1.2,
        'nitrogen_mean': 28, 'nitrogen_std': 9,
        'phosphorus_mean': 18, 'phosphorus_std': 6,
        'potassium_mean': 160, 'potassium_std': 45,
        'moisture_mean': 32, 'moisture_std': 5,
        'sand_mean': 20, 'sand_std': 5,
        'silt_mean': 70, 'silt_std': 8,
        'clay_mean': 10, 'clay_std': 3,
        'L_mean': 60, 'L_std': 7,
        'a_mean': 28, 'a_std': 7,
        'b_mean': 35, 'b_std': 6
    },
    'Peat': {
        'pH_mean': 5.0, 'pH_std': 0.8,
        'organic_matter_mean': 15.0, 'organic_matter_std': 3.0,
        'nitrogen_mean': 50, 'nitrogen_std': 15,
        'phosphorus_mean': 25, 'phosphorus_std': 8,
        'potassium_mean': 200, 'potassium_std': 60,
        'moisture_mean': 60, 'moisture_std': 10,
        'sand_mean': 5, 'sand_std': 2,
        'silt_mean': 10, 'silt_std': 3,
        'clay_mean': 85, 'clay_std': 10,
        'L_mean': 85, 'L_std': 5,
        'a_mean': 55, 'a_std': 12,
        'b_mean': 60, 'b_std': 10
    }
}

def generate_soil_data(n_samples_per_type=200):
    """Generate synthetic soil dataset."""
    data = []

    for soil_type, properties in SOIL_TYPES.items():
        for _ in range(n_samples_per_type):
            sample = {
                'soil_type': soil_type,
                'pH': max(3.0, min(9.0, np.random.normal(properties['pH_mean'], properties['pH_std']))),
                'organic_matter': max(0, min(20, np.random.normal(properties['organic_matter_mean'], properties['organic_matter_std']))),
                'nitrogen': max(0, min(100, np.random.normal(properties['nitrogen_mean'], properties['nitrogen_std']))),
                'phosphorus': max(0, min(50, np.random.normal(properties['phosphorus_mean'], properties['phosphorus_std']))),
                'potassium': max(0, min(300, np.random.normal(properties['potassium_mean'], properties['potassium_std']))),
                'moisture': max(0, min(60, np.random.normal(properties['moisture_mean'], properties['moisture_std']))),
                'sand': max(0, min(100, np.random.normal(properties['sand_mean'], properties['sand_std']))),
                'silt': max(0, min(100, np.random.normal(properties['silt_mean'], properties['silt_std']))),
                'clay': max(0, min(100, np.random.normal(properties['clay_mean'], properties['clay_std']))),
                'L': max(0, min(100, np.random.normal(properties['L_mean'], properties['L_std']))),
                'a': max(-128, min(127, np.random.normal(properties['a_mean'], properties['a_std']))),
                'b': max(-128, min(127, np.random.normal(properties['b_mean'], properties['b_std'])))
            }
            # Ensure texture percentages sum to ~100
            total = sample['sand'] + sample['silt'] + sample['clay']
            if total > 0:
                sample['sand'] = (sample['sand'] / total) * 100
                sample['silt'] = (sample['silt'] / total) * 100
                sample['clay'] = 100 - sample['sand'] - sample['silt']

            data.append(sample)

    df = pd.DataFrame(data)
    # Shuffle the data
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    return df

def main():
    """Generate and save the dataset."""
    print("Generating synthetic soil dataset...")

    # Generate dataset
    df = generate_soil_data(n_samples_per_type=200)

    # Save to CSV
    import os
    output_path = os.path.join('..', 'data', 'raw', 'soil_data.csv')
    df.to_csv(output_path, index=False)
    print(f"Dataset saved to {output_path}")
    print(f"Dataset shape: {df.shape}")
    print(f"\nSoil type distribution:\n{df['soil_type'].value_counts()}")

    # Print some statistics
    print(f"\nNumerical features summary:")
    print(df.describe().round(2))

    return df

if __name__ == "__main__":
    df = main()