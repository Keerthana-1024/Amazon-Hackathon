# predict_prices.py
import os
import sys
import pandas as pd
import numpy as np
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
import joblib

# ---------- Utility: Text Embedding (Re-used from training script) ----------
def get_text_embeddings_in_batches(df, text_cols, embeddings_path, model, batch_size=32):
    """
    Encodes text columns into embeddings, processing in batches and saving progress.
    Resumes from the last completed batch if a partial embeddings file is found.
    """
    all_embeddings = []
    start_index = 0

    if os.path.exists(embeddings_path):
        print(f"✅ Found and loading partial embeddings from: {embeddings_path}")
        all_embeddings = list(np.load(embeddings_path, allow_pickle=True))
        start_index = len(all_embeddings)
        print(f"✅ Resuming encoding from record #{start_index}")

    texts_to_encode = df[text_cols].fillna("").astype(str).apply(
        lambda row: " . ".join(row.values), axis=1
    ).tolist()

    pbar = tqdm(range(start_index, len(texts_to_encode), batch_size), desc="Encoding text in batches")
    
    for i in pbar:
        batch_texts = texts_to_encode[i:i + batch_size]
        if not batch_texts:
            continue
        
        batch_embeddings = model.encode(batch_texts, show_progress_bar=False)
        all_embeddings.extend(batch_embeddings)
        
        np.save(embeddings_path, np.array(all_embeddings))
        pbar.set_postfix({"Saved progress": f"{len(all_embeddings)}/{len(texts_to_encode)}"})

    print(f"\n✅ Finished encoding. Total embeddings: {len(all_embeddings)}")
    return np.array(all_embeddings)


# ---------- Feature Preparation for Prediction (Slightly modified) ----------
def prepare_prediction_features(df, num_cols, text_cols, embeddings_path, id_col="sample_id"):
    """Combine text embeddings + numeric features for prediction."""
    ids = df[id_col].values
    X_num = df[num_cols].fillna(0).values

    print("--- Handling Text Embeddings ---")
    model = SentenceTransformer('all-MiniLM-L6-v2')
    X_text = get_text_embeddings_in_batches(df, text_cols, embeddings_path, model)
    
    X = np.hstack([X_num, X_text])
    print(f"✅ Final feature matrix shape for prediction: {X.shape}")
    return X, ids


# ---------- Main Prediction Logic ----------
def main():
    if len(sys.argv) != 4:
        print("Usage: python predict_prices.py <input_csv_to_predict> <path_to_model.pkl> <path_to_scaler.pkl>")
        sys.exit(1)

    input_csv = sys.argv[1]
    model_path = sys.argv[2]
    scaler_path = sys.argv[3]

    for f in [input_csv, model_path, scaler_path]:
        if not os.path.exists(f):
            print(f"❌ File not found: {f}")
            sys.exit(1)

    print(f"📂 Reading data for prediction from: {input_csv}")
    df = pd.read_csv(input_csv)
    # Using the first 50,000 records as requested
    df = df.head(50000) 
    print(f"✅ Loaded {len(df)} records.")

    # --- Define Features (MUST MATCH a training script) ---
    id_col = "sample_id"
    text_cols_to_use = ["item_name_clean", "bullet_points_clean", "product_description_clean", "unit_clean"]
    text_cols = [col for col in text_cols_to_use if col in df.columns]
    
    # Automatically find numeric columns, excluding the ID
    num_cols = df.select_dtypes(include=np.number).columns.tolist()
    if id_col in num_cols:
        num_cols.remove(id_col)
    
    print(f"📝 Using text columns for embeddings: {text_cols}")
    print(f"🔢 Using numeric columns for features: {num_cols}")

    # --- Prepare Features for the Prediction Data ---
    base = os.path.splitext(input_csv)[0]
    embeddings_path = f"{base}_embeddings.npy"
    X_predict, ids = prepare_prediction_features(df, num_cols, text_cols, embeddings_path, id_col)

    # --- Load the Trained Model and Scaler ---
    print("\n--- Loading saved model and scaler ---")
    try:
        model = joblib.load(model_path)
        scaler = joblib.load(scaler_path)
        print(f"✅ Model loaded from: {model_path}")
        print(f"✅ Scaler loaded from: {scaler_path}")
    except Exception as e:
        print(f"❌ Error loading model/scaler: {e}")
        sys.exit(1)

    # --- Scale the New Data ---
    # IMPORTANT: Use .transform() ONLY. Do NOT use .fit() or .fit_transform()
    # We must apply the *same* scaling that was learned from the training data.
    print("\n--- Scaling prediction features ---")
    X_predict_scaled = scaler.transform(X_predict)
    print("✅ Features scaled successfully.")

    # --- Make Predictions ---
    print("\n🚀 Making predictions...")
    predictions = model.predict(X_predict_scaled)
    print("✅ Predictions generated.")

    # --- Save Results ---
    output_df = pd.DataFrame({
        id_col: ids,
        'predicted_price': predictions
    })
    
    output_path = f"{base}_predictions.csv"
    output_df.to_csv(output_path, index=False)
    print(f"\n💾 Predictions saved to: {output_path}")


if __name__ == "__main__":
    main()