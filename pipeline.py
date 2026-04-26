import pandas as pd
import numpy as np
import joblib
import os
import logging
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.decomposition import PCA
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score
from imblearn.over_sampling import SMOTE

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def run_pipeline(data_path, model_dir='models'):
    """
    Runs the full ML pipeline: Loading, Preprocessing, Balancing, Training, Evaluation, and Saving.
    """
    if not os.path.exists(model_dir):
        os.makedirs(model_dir)
        logging.info(f"Created directory: {model_dir}")

    # 1. Load Data
    logging.info(f"Loading data from {data_path}...")
    data = pd.read_csv(data_path)
    
    # 2. Preprocessing
    logging.info("Starting preprocessing...")
    
    # Drop ID_code if exists
    if 'ID_code' in data.columns:
        data.drop('ID_code', axis=1, inplace=True)
        logging.info("Dropped 'ID_code' column.")

    # Split features and target
    X = data.drop('target', axis=1)
    y = data['target']
    
    # Feature columns
    feature_cols = X.columns.tolist()

    # 3. Scaling
    logging.info("Scaling features using RobustScaler...")
    scaler = RobustScaler()
    X_scaled = scaler.fit_transform(X)
    joblib.dump(scaler, os.path.join(model_dir, 'scaler.pkl'))
    logging.info("Scaler saved.")

    # 4. PCA
    logging.info("Applying PCA (n_components=175)...")
    pca = PCA(n_components=175)
    X_pca = pca.fit_transform(X_scaled)
    joblib.dump(pca, os.path.join(model_dir, 'pca.pkl'))
    logging.info("PCA model saved.")

    # 5. Handle Class Imbalance with SMOTE
    logging.info("Balancing target column using SMOTE...")
    smote = SMOTE(random_state=42)
    X_sm, y_sm = smote.fit_resample(X_pca, y)
    logging.info(f"SMOTE complete. New shape: {X_sm.shape}")

    # 6. Train/Test Split
    logging.info("Splitting data into train and test sets...")
    X_train, X_test, y_train, y_test = train_test_split(X_sm, y_sm, test_size=0.3, random_state=42)

    # 7. Model Training (MLPClassifier)
    logging.info("Training MLPClassifier...")
    model = MLPClassifier(
        hidden_layer_sizes=(60, 3),
        learning_rate='constant',
        max_iter=100,
        random_state=42
    )
    model.fit(X_train, y_train)
    logging.info("Model training complete.")

    # 8. Evaluation
    logging.info("Evaluating model...")
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)

    train_acc = accuracy_score(y_train, y_pred_train)
    test_acc = accuracy_score(y_test, y_pred_test)
    test_f1 = f1_score(y_test, y_pred_test)

    logging.info(f"Training Accuracy: {train_acc:.4f}")
    logging.info(f"Testing Accuracy: {test_acc:.4f}")
    logging.info(f"Testing F1 Score: {test_f1:.4f}")
    logging.info("\nClassification Report (Test):\n" + classification_report(y_test, y_pred_test))

    # 9. Save Model
    model_path = os.path.join(model_dir, 'mlp_classifier_model.pkl')
    joblib.dump(model, model_path)
    logging.info(f"Model saved to {model_path}")

if __name__ == "__main__":
    DATA_FILE = r"i:\New Download\PRCP-1003-CustTransPred\Data\train(1).csv"
    if os.path.exists(DATA_FILE):
        run_pipeline(DATA_FILE)
    else:
        logging.error(f"Data file not found at {DATA_FILE}")
