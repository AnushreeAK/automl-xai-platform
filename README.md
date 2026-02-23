# AutoML XAI Platform

A self-contained Explainable AI AutoML web application built with Python and Flask.
Upload any CSV dataset and get automatic machine learning with visual explanations.
No coding required.


# Features

- Upload any CSV dataset
- Automatically detects classification or regression problems
- Cleans and preprocesses data automatically
- Trains 3 machine learning models and picks the best one
- Shows performance metrics and charts
- Global feature importance explains which features matter most
- Local explanations explain individual predictions
- Works completely offline


# How to Run

Install dependencies:

    pip install flask scikit-learn pandas numpy matplotlib

Run the app:

    python automl_app.py

Open your browser and go to:

    http://localhost:5000


# How It Works

1. Upload your CSV file
2. Select the target column you want to predict
3. Click Train and the app will automatically clean your data,
   train multiple models, and pick the best one
4. Explore the results dashboard
5. Use the Local Explanation tool to explain any individual prediction


# Models Used

- Random Forest
- Gradient Boosting
- Logistic Regression (for classification)
- Ridge Regression (for regression)



# Project Structure

    automl_project/
    |-- automl_app.py        (entire app in one file)
    |-- test_dataset.csv     (sample dataset to try)
    |-- .gitignore
    |-- README.md



# Built With

- Flask
- scikit-learn
- pandas
- matplotlib

