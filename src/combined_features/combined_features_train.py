"""
Combined Features Extractor for Product Data

This script processes product catalog data to create combined numerical and text-based features.
It performs the following operations:
1. Loads product data from a CSV file
2. Cleans and preprocesses text data
3. Generates text embeddings using SentenceTransformer
4. Extracts numerical features like pack size, weight, and count from text
5. Normalizes numerical features
6. Combines text embeddings and numerical features
7. Saves the combined features to a numpy array file

Input: dataset/train.csv (expected to have 'catalog_content' column)
Output: combined_features.npy (numpy array containing combined features)
"""

import pandas as pd
import re
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import StandardScaler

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
    # Load and preprocess data
    df = pd.read_csv('dataset/train.csv')
    df['cleaned_content'] = df['catalog_content'].apply(clean_text)
    
    # Generate text embeddings
    model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
    corpus = df['cleaned_content'].tolist()
    
    # Generate embeddings in batches
    batch_size = 32
    embeddings = []
    for i in range(0, len(corpus), batch_size):
        batch = corpus[i:i + batch_size]
        batch_embeddings = model.encode(batch, show_progress_bar=True, convert_to_numpy=True)
        embeddings.extend(batch_embeddings)
        print(f"Processed {min(i + batch_size, len(corpus))}/{len(corpus)} documents")
    
    text_embeddings = np.array(embeddings)
    print(f"Shape of text embeddings: {text_embeddings.shape}")
    
    # Extract numerical features
    numerical_features = np.array(df['cleaned_content'].apply(extract_numerical_features).tolist())
    print("Numerical features shape:", numerical_features.shape)
    
    # Normalize numerical features
    scaler = StandardScaler()
    numerical_features_scaled = scaler.fit_transform(numerical_features)
    
    # Combine features
    combined_features = np.hstack((text_embeddings, numerical_features_scaled))
    print("Combined features shape:", combined_features.shape)
    
    # Save the combined features
    np.save('combined_features_train.npy', combined_features)
    print("Combined features saved to 'combined_features_train.npy'")

if __name__ == "__main__":
    main()
