# Sports Score Prediction: Custom Regression Models Using NumPy

**Author:** Hitesh Katariya

## Project Overview
This is my Machine Learning Capstone Project. The objective of this project is to build machine learning regression algorithms **completely from scratch using only NumPy**, rather than relying on pre-built libraries like Scikit-Learn. By doing this, I gained a deep understanding of the underlying mathematics (like Gradient Descent and Variance Reduction) that powers machine learning.

I applied these custom algorithms to a real-world dataset to predict International Football (Soccer) match scores.

## Features & Highlights
- **Real-World Data:** Dynamically fetches the International Football Results dataset.
- **Algorithms Built From Scratch:**
  - Custom Linear Regression (Gradient Descent)
  - Custom Ridge Regression (L2 Penalty)
  - Custom Lasso Regression (Subgradient Descent)
  - Custom Decision Tree Regressor (Recursive Binary Splitting)
- **Deployment Demo:** Includes a fully functional web application built with Streamlit that uses the trained NumPy weights for real-time inference.

## Project Structure
- `sports_score_prediction.ipynb`: The main Jupyter Notebook containing data collection, exploratory data analysis, algorithm implementation, and model evaluation.
- `app.py`: A Streamlit web application serving as a live deployment demo.
- `model_weights.json`: The weights and biases learned by the NumPy Linear Regression model, used for real-time prediction in the app.
- `capstone_report.md`: A detailed analytical report discussing the methodology, stochastic nature of the sport, and model performance.

## How to Run

### 1. Run the Jupyter Notebook
To train the models and generate the weights:
```bash
jupyter notebook sports_score_prediction.ipynb
```

### 2. Run the Deployment Demo
To test the real-time predictions using the Streamlit app:
```bash
pip install streamlit
streamlit run app.py
```