"""
Combined Features Extractor for Test Data

This script processes test product catalog data to create combined numerical and text-based features.
It performs the following operations:
1. Loads test data from a CSV file
2. Cleans and preprocesses text data
3. Generates text embeddings using SentenceTransformer
4. Extracts numerical features like pack size, weight, and count from text
5. Normalizes numerical features
6. Combines text embeddings and numerical features
7. Saves the combined features and text embeddings to numpy array files

Input: dataset/test.csv (expected to have 'catalog_content' column)
Outputs: 
- combined_features_test.npy (combined features)
- text_embeddings_test.npy (text embeddings only)
"""

import pandas as pd
import re
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()  # Convert to lowercase
    text = re.sub(r'\b(ounce|oz\b)', 'oz', text)
    text = re.sub(r'[^a-z0-9\s\.]', '', text)  # Remove symbols, keep letters, numbers, spaces, dots
    return text.strip()

def extract_numerical_features(text):
    # Default values if not found
    pack_size = 1.0
    weight_oz = 0.0
    count = 1.0

    # Look for "pack of X"
    pack_match = re.search(r'pack of (\d+\.?\d*)', text)
    if pack_match:
        pack_size = float(pack_match.group(1))

    # Look for "X oz"
    weight_match = re.search(r'(\d+\.?\d*)\s*oz', text)
    if weight_match:
        weight_oz = float(weight_match.group(1))
    
    # Look for "X count"
    count_match = re.search(r'(\d+)\s*count', text)
    if count_match:
        count = float(count_match.group(1))
        if pack_match is None:  # only if pack size was not found
            pack_size = count
    
    return [pack_size, weight_oz, count]

def main():
    print("="*80)
    print("Starting feature extraction for test data...")
    print("="*80)
    
    # Load and preprocess test data
    print("\n[1/4] Loading and preprocessing data...")
    df = pd.read_csv('dataset/test.csv')
    df['cleaned_content'] = df['catalog_content'].apply(clean_text)
    
    # Generate text embeddings
    print("\n[2/4] Generating text embeddings...")
    model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
    corpus = df['cleaned_content'].tolist()
    
    # Generate embeddings in batches with progress bar
    batch_size = 32
    embeddings = []
    for i in tqdm(range(0, len(corpus), batch_size), 
                 desc="Generating embeddings", 
                 unit="batch",
                 bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}{postfix}]"):
        batch = corpus[i:i + batch_size]
        batch_embeddings = model.encode(batch, show_progress_bar=False, convert_to_numpy=True)
        embeddings.extend(batch_embeddings)
    
    text_embeddings = np.array(embeddings)
    print(f"✓ Text embeddings shape: {text_embeddings.shape}")
    
    # Save text embeddings
    np.save('text_embeddings_test.npy', text_embeddings)
    print("✓ Saved text embeddings to 'text_embeddings_test.npy'")
    
    # Extract numerical features
    print("\n[3/4] Extracting numerical features...")
    numerical_features = np.array(df['cleaned_content'].apply(extract_numerical_features).tolist())
    print(f"✓ Numerical features shape: {numerical_features.shape}")
    
    # Normalize numerical features
    print("\n[4/4] Normalizing and combining features...")
    scaler = StandardScaler()
    numerical_features_scaled = scaler.fit_transform(numerical_features)
    
    # Combine features
    combined_features = np.hstack((text_embeddings, numerical_features_scaled))
    print(f"✓ Combined features shape: {combined_features.shape}")
    
    # Save the combined features
    np.save('combined_features_test.npy', combined_features)
    
    print("\n" + "="*80)
    print("Feature extraction completed successfully!")
    print("✓ Combined features saved to 'combined_features_test.npy'")
    print("✓ Text embeddings saved to 'text_embeddings_test.npy'")
    print("="*80)

if __name__ == "__main__":
    main()