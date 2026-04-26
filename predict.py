import pandas as pd
import joblib
import os
import logging

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def predict(input_data, model_dir='models'):
    """
    Loads artifacts and makes predictions on new data.
    """
    # Load artifacts
    try:
        scaler = joblib.load(os.path.join(model_dir, 'scaler.pkl'))
        pca = joblib.load(os.path.join(model_dir, 'pca.pkl'))
        model = joblib.load(os.path.join(model_dir, 'mlp_classifier_model.pkl'))
    except FileNotFoundError as e:
        logging.error(f"Required artifact not found: {e}")
        return None

    # Preprocessing
    # Ensure we only use the 200 var_ features and they are in the correct order
    feature_cols = [f'var_{i}' for i in range(200)]
    
    # Check if all features exist
    missing_cols = [col for col in feature_cols if col not in input_data.columns]
    if missing_cols:
        logging.error(f"Input data missing columns: {missing_cols}")
        return None
        
    # Reorder/Select only required features to match training state
    X = input_data[feature_cols]

    # Transform
    scaled_data = scaler.transform(X)
    pca_data = pca.transform(scaled_data)
    
    # Predict
    predictions = model.predict(pca_data)
    probabilities = model.predict_proba(pca_data)
    
    return predictions, probabilities

if __name__ == "__main__":
    # Example usage with first few rows of training data
    DATA_FILE = r"i:\New Download\PRCP-1003-CustTransPred\Data\train(1).csv"
    if os.path.exists(DATA_FILE):
        sample_data = pd.read_csv(DATA_FILE).head(5)
        preds, probs = predict(sample_data)
        if preds is not None:
            print("\nSample Predictions:")
            for i, p in enumerate(preds):
                print(f"Row {i}: Predicted Target={p}, Probabilities={probs[i]}")
    else:
        logging.error(f"Sample data file not found at {DATA_FILE}")
