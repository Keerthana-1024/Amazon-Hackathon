import argparse
from pathlib import Path
import time
import joblib
import numpy as np
import pandas as pd
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split

def print_section(title):
    print(f"\n{'='*50}")
    print(f"{title:^50}")
    print(f"{'='*50}")

def smape(y_true, y_pred):
    denominator = (np.abs(y_true) + np.abs(y_pred)) / 2
    denominator = np.where(denominator == 0, 1, denominator)
    return np.mean(np.abs(y_true - y_pred) / denominator) * 100

def encode_texts(model, texts, batch_size, normalize):
    return model.encode(
        texts,
        batch_size=batch_size,
        convert_to_numpy=True,
        show_progress_bar=True,
        normalize_embeddings=normalize,
    )

def train(
    train_path,
    output_dir,
    transformer_name="sentence-transformers/all-MiniLM-L6-v2",
    batch_size=32,
    normalize_embeddings=True,
    regressor_name="ridge",
    ridge_alpha=1.0,
    hist_learning_rate=0.1,
    hist_max_depth=None,
    hist_max_leaf_nodes=31,
    test_size=0.2,
    random_state=42,
    save_train_embeddings=None,
    save_test_embeddings=None,
    test_path=None,
    metrics_path=None,
):
    start_time = time.time()
    print_section("Starting Training Process")
    print(f"Start time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Model: {transformer_name}")
    print(f"Regressor: {regressor_name}")
    
    # Load and prepare data
    print_section("Loading Data")
    print(f"Reading training data from: {train_path}")
    data = pd.read_csv(train_path)
    print(f"Loaded {len(data)} training samples")
    
    texts = data["catalog_content"].fillna("").tolist()
    targets = data["price"].astype(float)
    
    # Encode texts
    print_section("Encoding Text")
    print(f"Loading transformer: {transformer_name}")
    model = SentenceTransformer(transformer_name)
    print("Starting text encoding...")
    all_embeddings = encode_texts(model, texts, batch_size, normalize_embeddings)
    print(f"Encoded {len(all_embeddings)} samples with {all_embeddings.shape[1]} dimensions")
    
    # Split data
    print_section("Splitting Data")
    x_train, x_valid, y_train, y_valid = train_test_split(
        all_embeddings,
        targets,
        test_size=test_size,
        random_state=random_state,
    )
    print(f"Train size: {len(x_train):,} samples")
    print(f"Validation size: {len(x_valid):,} samples")
    
    # Initialize regressor
    print_section("Training Model")
    if regressor_name == "ridge":
        print(f"Training Ridge (alpha={ridge_alpha})...")
        regressor = Ridge(alpha=ridge_alpha)
    elif regressor_name == "hist_gbr":
        print(f"Training HistGradientBoostingRegressor (learning_rate={hist_learning_rate}, "
              f"max_depth={hist_max_depth}, max_leaf_nodes={hist_max_leaf_nodes})...")
        regressor = HistGradientBoostingRegressor(
            learning_rate=hist_learning_rate,
            max_depth=hist_max_depth,
            max_leaf_nodes=hist_max_leaf_nodes,
            random_state=random_state,
        )
    else:
        raise ValueError(f"Unsupported regressor: {regressor_name}")
    
    # Train model
    regressor.fit(x_train, y_train)
    train_time = time.time() - start_time
    print(f"Training completed in {train_time/60:.2f} minutes")
    
    # Evaluate
    predictions = regressor.predict(x_valid)
    score = smape(y_valid.values, predictions)
    print(f"\nValidation SMAPE: {score:.4f}")
    
    # Save artifacts
    print_section("Saving Artifacts")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    model_path = output_dir / f"{regressor_name}_model.joblib"
    joblib.dump(regressor, model_path)
    print(f"Saved model to: {model_path}")
    
    transformer_path = output_dir / "sentence_transformer.joblib"
    joblib.dump(model, transformer_path)
    print(f"Saved transformer to: {transformer_path}")
    
    metadata = {
        "transformer_name": transformer_name,
        "normalize_embeddings": normalize_embeddings,
        "regressor": regressor_name,
        "ridge_alpha": ridge_alpha,
        "hist_learning_rate": hist_learning_rate,
        "hist_max_depth": hist_max_depth,
        "hist_max_leaf_nodes": hist_max_leaf_nodes,
        "smape": float(score),
        "training_time_seconds": train_time,
    }
    
    registry_path = output_dir / "transformer_registry.joblib"
    joblib.dump(metadata, registry_path)
    print(f"Saved metadata to: {registry_path}")
    
    if metrics_path:
        metrics_path = Path(metrics_path)
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([{
            "model": f"{transformer_name}+{regressor_name}",
            "smape": float(score),
            "training_time_minutes": train_time/60,
            "samples_trained": len(x_train),
            "feature_dim": all_embeddings.shape[1]
        }]).to_csv(metrics_path, index=False)
        print(f"Saved metrics to: {metrics_path}")
    
    print_section("Training Complete")
    print(f"Total time: {time.time() - start_time:.2f} seconds")
    print(f"Final Validation SMAPE: {score:.4f}")

def parse_args():
    parser = argparse.ArgumentParser(description="Train a text regression model using sentence transformers")
    parser.add_argument("--train-path", default="dataset/train.csv", help="Path to training data")
    parser.add_argument("--test-path", default="dataset/test.csv", help="Path to test data")
    parser.add_argument("--output-dir", default="src/transformer_artifacts", help="Directory to save model artifacts")
    parser.add_argument("--transformer-name", default="sentence-transformers/all-MiniLM-L6-v2",
                       help="Name of the sentence transformer model")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size for encoding")
    parser.add_argument("--normalize-embeddings", action="store_true", help="Whether to normalize embeddings")
    parser.add_argument("--regressor", choices=["ridge", "hist_gbr"], default="ridge",
                       help="Type of regressor to use")
    parser.add_argument("--ridge-alpha", type=float, default=1.0, help="Alpha parameter for Ridge regression")
    parser.add_argument("--hist-learning-rate", type=float, default=0.1,
                       help="Learning rate for HistGradientBoostingRegressor")
    parser.add_argument("--hist-max-depth", type=int, help="Max depth for HistGradientBoostingRegressor")
    parser.add_argument("--hist-max-leaf-nodes", type=int, default=31,
                       help="Max leaf nodes for HistGradientBoostingRegressor")
    parser.add_argument("--test-size", type=float, default=0.2, help="Proportion of data for validation")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed")
    parser.add_argument("--save-train-embeddings", help="Path to save training embeddings")
    parser.add_argument("--save-test-embeddings", help="Path to save test embeddings")
    parser.add_argument("--metrics-path", help="Path to save metrics CSV")
    return parser.parse_args()

def main():
    args = parse_args()
    train(
        train_path=args.train_path,
        output_dir=args.output_dir,
        transformer_name=args.transformer_name,
        batch_size=args.batch_size,
        normalize_embeddings=args.normalize_embeddings,
        regressor_name=args.regressor,
        ridge_alpha=args.ridge_alpha,
        hist_learning_rate=args.hist_learning_rate,
        hist_max_depth=args.hist_max_depth,
        hist_max_leaf_nodes=args.hist_max_leaf_nodes,
        test_size=args.test_size,
        random_state=args.random_state,
        save_train_embeddings=args.save_train_embeddings,
        save_test_embeddings=args.save_test_embeddings,
        test_path=args.test_path,
        metrics_path=args.metrics_path,
    )

if __name__ == "__main__":
    main()