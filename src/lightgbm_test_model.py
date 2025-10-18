import os
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
import lightgbm as lgb

# Set up paths
# For model (in amazon ml directory)
MODEL_BASE_DIR = Path(r'C:\Users\msi\Desktop\amazon ml')  # Direct path to amazon ml directory
MODEL_PATH = MODEL_BASE_DIR / 'model_outputs' / 'lightgbm_model.pkl'

# For features (in student_resource directory)
FEATURES_BASE_DIR = Path(__file__).parent  # Current directory for feature files
CLIP_EMBEDDINGS_PATH = FEATURES_BASE_DIR / 'clip_embeddings' / 'clip_features_test_first_25k.npz'
COMBINED_FEATURES_PATH = FEATURES_BASE_DIR / 'combined_features' / 'combined_features_test_first_25k_filtered.npy'

# Output directory (in student_resource directory)
OUTPUT_DIR = FEATURES_BASE_DIR / 'predictions'

def load_test_data():
    """Load and prepare test features"""
    print("Loading test data...")
    
    # Load CLIP embeddings
    print("Loading CLIP embeddings...")
    with np.load(CLIP_EMBEDDINGS_PATH) as data:
        clip_embeddings = data['features'] if 'features' in data else data[data.files[0]]
    
    # Load combined features
    print("Loading combined features...")
    combined_features = np.load(COMBINED_FEATURES_PATH)
    
    # Ensure both arrays are 2D
    if clip_embeddings.ndim == 1:
        clip_embeddings = clip_embeddings.reshape(-1, 1)
    if combined_features.ndim == 1:
        combined_features = combined_features.reshape(-1, 1)
    
    print(f"CLIP embeddings shape: {clip_embeddings.shape}")
    print(f"Combined features shape: {combined_features.shape}")
    
    # Check if the number of samples match
    if len(clip_embeddings) != len(combined_features):
        print(f"Warning: Number of samples doesn't match! CLIP: {len(clip_embeddings)}, Combined: {len(combined_features)}")
        # Use the smaller number of samples
        min_samples = min(len(clip_embeddings), len(combined_features))
        clip_embeddings = clip_embeddings[:min_samples]
        combined_features = combined_features[:min_samples]
        print(f"Using first {min_samples} samples from both datasets")
    
    # Combine features
    X_test = np.hstack([clip_embeddings, combined_features])
    print(f"Final test features shape: {X_test.shape}")
    
    return X_test

def load_model():
    """Load the trained LightGBM model"""
    print(f"\nLoading model from {MODEL_PATH}...")
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found at {MODEL_PATH}")
    return joblib.load(MODEL_PATH)

def save_predictions(predictions, output_dir):
    """Save predictions to test_out.csv in the current directory"""
    output_path = Path('test_out.csv')
    
    # Create a DataFrame with predictions
    results = pd.DataFrame({
        'sample_id': range(len(predictions)),
        'price': predictions
    })
    
    # Save to CSV
    results.to_csv(output_path, index=False)
    print(f"\nPredictions saved to {output_path.absolute()}")
    return output_path

def main():
    # Load test data
    X_test = load_test_data()
    
    # Load model
    model = load_model()
    
    # Make predictions
    print("\nMaking predictions...")
    predictions = model.predict(X_test)
    
    # Ensure no negative predictions
    predictions = np.maximum(predictions, 0)
    
    print(f"Generated {len(predictions)} predictions")
    print(f"Predictions stats - Min: {predictions.min():.2f}, "
          f"Max: {predictions.max():.2f}, Mean: {predictions.mean():.2f}")
    
    # Save predictions
    save_predictions(predictions, OUTPUT_DIR)
    print("\nInference completed successfully!")

if __name__ == "__main__":
    main()
