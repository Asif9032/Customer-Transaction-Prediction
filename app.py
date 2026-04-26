import streamlit as st
import pandas as pd
import os
import joblib
from predict import predict

# Set page config
st.set_page_config(
    page_title="Customer Transaction Prediction",
    page_icon="💰",
    layout="wide"
)

# Title and description
st.title("💰 Customer Transaction Prediction")
st.markdown("""
This application predicts whether a customer will make a specific transaction in the future, 
regardless of the amount of money transacted. 
The model is built using an **MLP (Multi-Layer Perceptron) Classifier** with PCA for dimensionality reduction.
""")

# Sidebar for navigation/info
st.sidebar.header("About")
st.sidebar.info("""
This project is part of a machine learning pipeline for predicting customer transactions.
- **Model:** MLPClassifier
- **Preprocessing:** RobustScaler, PCA (175 components)
- **Class Imbalance:** Handled with SMOTE during training
""")

# Main content
st.header("Upload Data for Prediction")
uploaded_file = st.file_uploader("Choose a CSV file", type="csv")

if uploaded_file is not None:
    # Read the uploaded file
    try:
        data = pd.read_csv(uploaded_file)
        st.write("### Data Preview")
        st.dataframe(data.head())

        # Check if we have the necessary features
        # Assuming the data should have 200 features (var_0 to var_199)
        feature_cols = [f'var_{i}' for i in range(200)]
        missing_cols = [col for col in feature_cols if col not in data.columns]

        if missing_cols:
            st.error(f"Missing columns: {', '.join(missing_cols)}")
        else:
            if st.button("Predict"):
                with st.spinner('Making predictions...'):
                    results = predict(data)
                    
                    if results is not None:
                        preds, probs = results
                        
                        # Prepare results dataframe
                        output_df = data.copy()
                        output_df['Prediction'] = preds
                        output_df['Probability (Class 0)'] = probs[:, 0]
                        output_df['Probability (Class 1)'] = probs[:, 1]
                        
                        st.success("Predictions complete!")
                        
                        # Display summary metrics
                        col1, col2 = st.columns(2)
                        col1.metric("Total Rows", len(preds))
                        col2.metric("Positive Predictions (Class 1)", int(sum(preds)))
                        
                        st.write("### Prediction Results")
                        # Display with color coding for predictions
                        def color_pred(val):
                            color = 'green' if val == 1 else 'red'
                            return f'color: {color}'
                        
                        display_cols = ['ID_code', 'Prediction', 'Probability (Class 1)'] if 'ID_code' in output_df.columns else ['Prediction', 'Probability (Class 1)']
                        st.dataframe(output_df[display_cols].style.applymap(color_pred, subset=['Prediction']))
                        
                        # Show raw data for the first few rows to verify
                        st.write("### Detailed Results (First 10 rows)")
                        st.table(output_df[['ID_code', 'Prediction', 'Probability (Class 1)']].head(10) if 'ID_code' in output_df.columns else output_df[['Prediction', 'Probability (Class 1)']].head(10))
                        
                        # Download button
                        csv = output_df.to_csv(index=False).encode('utf-8')
                        st.download_button(
                            label="Download results as CSV",
                            data=csv,
                            file_name="predictions.csv",
                            mime="text/csv",
                        )
                    else:
                        st.error("Error during prediction. Please check if model artifacts exist.")
    except Exception as e:
        st.error(f"Error reading file: {e}")

else:
    st.info("Please upload a CSV file with the required features (var_0 to var_199).")
    
    # Provide a sample template download or link
    st.markdown("### Sample Input Format")
    st.write("The CSV should contain columns `var_0` through `var_199`. An optional `ID_code` column can also be included.")
