# 💰 Customer Transaction Prediction

This project is a machine learning application designed to predict whether a customer will make a specific transaction in the future, regardless of the amount. It uses a Multi-Layer Perceptron (MLP) Classifier with advanced preprocessing techniques to handle high-dimensional data and class imbalance.

## 🚀 Features

- **Automated ML Pipeline**: End-to-end processing from raw data to model evaluation.
- **Robust Preprocessing**: Uses `RobustScaler` and `PCA` (175 components) for dimensionality reduction.
- **Class Imbalance Handling**: Implements `SMOTE` to balance the target classes.
- **Web Interface**: A modern Streamlit dashboard for easy file uploads and instant predictions.
- **Predictive Analytics**: Provides both class predictions and probability scores.

## 🛠️ Tech Stack

- **Language**: Python
- **Machine Learning**: Scikit-learn, Imbalanced-learn
- **Data Handling**: Pandas, Numpy
- **Deployment**: Streamlit
- **Model Storage**: Joblib

## 📁 Project Structure

```text
├── Data/                       # Dataset directory (ignored in git)
├── models/                     # Saved model artifacts (ignored in git)
│   ├── mlp_classifier_model.pkl
│   ├── pca.pkl
│   └── scaler.pkl
├── app.py                      # Streamlit web application
├── pipeline.py                 # Full training pipeline script
├── predict.py                  # Prediction logic for the web app
├── requirements.txt            # Project dependencies
└── .gitignore                  # Git ignore rules
```

## ⚙️ Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/Asif9032/Customer-Transction-Prediction.git
   cd Customer-Transction-Prediction
   ```

2. **Create a virtual environment** (optional but recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## 🖥️ Usage

### Running the Web Application
Launch the Streamlit dashboard to perform interactive predictions:
```bash
streamlit run app.py
```
Simply upload a CSV file containing the features `var_0` through `var_199` to get results.

### Training the Model
If you have the training data and want to re-run the pipeline:
```bash
python pipeline.py
```

## 📊 Model Performance

The model utilizes an **MLP Classifier** with the following architecture:
- **Preprocessing**: Robust Scaling + PCA (175 components)
- **Balancing**: SMOTE (Synthetic Minority Over-sampling Technique)
- **Architecture**: Multi-Layer Perceptron with hidden layers `(60, 3)`

## 📜 License

This project is open-source. Feel free to contribute or use it as a reference.

---
Developed by [Asif9032](https://github.com/Asif9032)
