import os
import sys
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# --- Try to import LightGBM ---
try:
    from lightgbm import LGBMRegressor
except ImportError:
    print("❌ LightGBM not found. Please install it using: pip install lightgbm")
    sys.exit(1)

# ---------- Utility: SMAPE Metric ----------
def smape(y_true, y_pred):
    """Symmetric Mean Absolute Percentage Error (in %)"""
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    diff = np.abs(y_true - y_pred) / np.maximum(denom, 1e-8)
    return np.mean(diff) * 100

# ---------- Main Training Logic ----------
def main():
    # --- Configuration: Hardcoded File Paths ---
    csv_path = r'C:\Users\shrin\Desktop\amazonsolution\day2\day2\train_structured (2)_cleaned_final.csv'
    target_col = "price"
    sent_trans_path = r'C:\Users\shrin\Desktop\amazonsolution\day2\day2\train_structured (2)_cleaned_final_embeddings.npy'
    clip_path = r'C:\Users\shrin\Desktop\amazonsolution\day2\clip_features.npz'
    failed_urls_path = r'C:\Users\shrin\Desktop\amazonsolution\failed_uploads.txt' # Path to the file with failed image URLs
    
    print("--- Configuration ---")
    print(f"Data CSV: {csv_path}")
    print(f"Target Column: {target_col}")
    print(f"Sentence Embeddings: {sent_trans_path}")
    print(f"CLIP Embeddings: {clip_path}")
    print(f"Failed URLs File: {failed_urls_path}")
    print("-" * 21)

    # --- Validate that all files exist ---
    for f in [csv_path, sent_trans_path, clip_path, failed_urls_path]:
        if not os.path.exists(f):
            print(f"❌ Error: File not found -> {f}")
            sys.exit(1)

    # --- 1. Load All Data Sources ---
    print("\n--- 1. Loading data sources... ---")
    try:
        df = pd.read_csv(csv_path)
        print(f"✅ Loaded {len(df)} total records from '{csv_path}'")

        X_text = np.load(sent_trans_path)
        print(f"✅ Loaded Sentence Transformer embeddings with shape: {X_text.shape}")

        clip_data = np.load(clip_path)
        X_image = clip_data['embeddings']
        print(f"✅ Loaded CLIP embeddings with shape: {X_image.shape}")

        with open(failed_urls_path, 'r') as f:
            failed_urls = set(line.strip() for line in f)
        print(f"✅ Loaded {len(failed_urls)} failed image URLs to exclude.")

    except Exception as e:
        print(f"❌ An error occurred while loading data: {e}")
        sys.exit(1)
        
    # --- NEW FIX: Immediately slice to the first 25k records to align all data ---
    print("\n--- Aligning all data to the first 25,000 records... ---")
    num_records_to_process = 25000
    df = df.iloc[:num_records_to_process]
    X_text = X_text[:num_records_to_process]
    print(f"✅ Sliced main DataFrame and text embeddings to {len(df)} records.")

    # --- Filter out records with failed image embeddings from the 25k subset ---
    print("\n--- Filtering out records for failed images... ---")
    if 'image_link' not in df.columns:
        print(f"❌ Error: 'image_link' column not found in '{csv_path}'. This is required for filtering.")
        sys.exit(1)
        
    # Create a boolean mask from the 25k DataFrame
    success_mask = ~df['image_link'].isin(failed_urls)
    
    # Apply the mask to the DataFrame and text embeddings
    df_filtered = df[success_mask].reset_index(drop=True)
    X_text_filtered = X_text[success_mask]
    
    # The CLIP embeddings are already pre-filtered, so they should now match in length
    y = df_filtered[target_col].astype(float)
    
    print(f"✅ Records filtered. Kept {len(df_filtered)} successful records.")

    # --- 2. Validate Data Shapes ---
    print("\n--- 2. Validating final data shapes... ---")
    
    # --- NEW: Safety check to handle off-by-one errors ---
    # Find the smallest size among the three arrays
    min_len = min(len(y), X_text_filtered.shape[0], X_image.shape[0])
    
    if not (len(y) == X_text_filtered.shape[0] == X_image.shape[0]):
        print(f"⚠️ Warning: Data sources have inconsistent lengths after filtering. Trimming all to the smallest size: {min_len}")
        y = y[:min_len]
        X_text_filtered = X_text_filtered[:min_len]
        X_image = X_image[:min_len]

    if not (len(y) == X_text_filtered.shape[0] == X_image.shape[0]):
        print("❌ Error: The number of samples is still inconsistent after trimming!")

    # --- 3. Concatenate Features ---
    print("\n--- 3. Concatenating text and image features... ---")
    X_combined = np.hstack([X_text_filtered, X_image])
    print(f"✅ Combined feature matrix created with shape: {X_combined.shape}")

    # --- 4. Train-Test Split ---
    print("\n--- 4. Splitting data into training and testing sets... ---")
    X_train, X_test, y_train, y_test = train_test_split(
        X_combined, y, test_size=0.15, random_state=42
    )
    print(f"✅ Training set size: {X_train.shape[0]}, Test set size: {X_test.shape[0]}")

    # --- 5. Train LightGBM Model ---
    print("\n--- 5. Training LightGBM Regressor... ---")
    lgbm = LGBMRegressor(n_estimators=1000, learning_rate=0.02, n_jobs=-1, random_state=42)
    lgbm.fit(X_train, y_train)
    print("✅ Model training complete.")

    # --- 6. Evaluate the Model ---
    print("\n--- 6. Evaluating model performance... ---")
    y_pred = lgbm.predict(X_test)

    r2 = r2_score(y_test, y_pred)
    smape_val = smape(y_test.values, y_pred)

    print("\n📊 Evaluation Metrics:")
    print(f"   R²:    {r2:.4f}")
    print(f"   SMAPE: {smape_val:.2f}%")

    # --- 7. Save the Trained Model ---
    model_path = "combined_lgbm_model.pkl"
    joblib.dump(lgbm, model_path)
    print(f"\n💾 Model successfully saved to: {model_path}")

if __name__ == "__main__":
    main()
