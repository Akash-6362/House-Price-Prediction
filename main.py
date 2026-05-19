# =========================================================
# HOUSE PRICE PREDICTION USING MACHINE LEARNING + XAI
# COMPLETE FINAL PROJECT CODE
# =========================================================

# =========================
# IMPORT LIBRARIES
# =========================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# Machine Learning Models
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

# Evaluation Metrics
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# =========================
# CREATE FOLDERS
# =========================

if not os.path.exists("graphs"):
    os.makedirs("graphs")

if not os.path.exists("models"):
    os.makedirs("models")

# =========================
# LOAD DATASET
# =========================

df = pd.read_csv("dataset/Housing.csv")

print("\n===================================================")
print(" DATASET LOADED SUCCESSFULLY")
print("===================================================")

print(df.head())

# =========================
# DATA EXPLORATION
# =========================

print("\n===================================================")
print(" DATASET INFORMATION")
print("===================================================")

print(df.info())

print("\n===================================================")
print(" DATASET SHAPE")
print("===================================================")

print(df.shape)

print("\n===================================================")
print(" NULL VALUES")
print("===================================================")

print(df.isnull().sum())

print("\n===================================================")
print(" STATISTICAL SUMMARY")
print("===================================================")

print(df.describe())

# =========================
# DATA VISUALIZATION
# =========================

# -------------------------------------------------
# 1. PRICE DISTRIBUTION
# -------------------------------------------------

plt.figure(figsize=(8, 5))

sns.histplot(df['price'], kde=True)

plt.title("House Price Distribution")

plt.xlabel("Price")

plt.ylabel("Frequency")

plt.savefig("graphs/price_distribution.png")

plt.show()

# -------------------------------------------------
# 2. AREA VS PRICE
# -------------------------------------------------

plt.figure(figsize=(8, 5))

sns.scatterplot(
    x=df['area'],
    y=df['price']
)

plt.title("Area vs Price")

plt.xlabel("Area")

plt.ylabel("Price")

plt.savefig("graphs/area_vs_price.png")

plt.show()

# -------------------------------------------------
# 3. BEDROOMS VS PRICE
# -------------------------------------------------

plt.figure(figsize=(8, 5))

sns.boxplot(
    x=df['bedrooms'],
    y=df['price']
)

plt.title("Bedrooms vs Price")

plt.savefig("graphs/bedrooms_vs_price.png")

plt.show()

# =========================
# DATA PREPROCESSING
# =========================

# Encode categorical columns

le = LabelEncoder()

categorical_columns = df.select_dtypes(include=['object']).columns

for col in categorical_columns:
    df[col] = le.fit_transform(df[col])

print("\n===================================================")
print(" DATA PREPROCESSING COMPLETED")
print("===================================================")

# -------------------------------------------------
# 4. CORRELATION HEATMAP
# -------------------------------------------------

plt.figure(figsize=(14, 10))

sns.heatmap(
    df.corr(),
    annot=True,
    cmap='coolwarm'
)

plt.title("Correlation Heatmap")

plt.savefig("graphs/correlation_heatmap.png")

plt.show()

# =========================
# FEATURE ENGINEERING
# =========================

df['price_per_area'] = df['price'] / df['area']

print("\n===================================================")
print(" FEATURE ENGINEERING COMPLETED")
print("===================================================")

# =========================
# FEATURE SELECTION
# =========================

X = df.drop('price', axis=1)

y = df['price']

print("\n===================================================")
print(" INPUT FEATURES")
print("===================================================")

print(X.columns)

# =========================
# TRAIN TEST SPLIT
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\n===================================================")
print(" TRAIN TEST SPLIT COMPLETED")
print("===================================================")

# =========================
# MODEL COMPARISON
# =========================

models = {
    "Linear Regression": LinearRegression(),

    "Decision Tree Regressor":
        DecisionTreeRegressor(random_state=42),

    "Random Forest Regressor":
        RandomForestRegressor(
            n_estimators=100,
            random_state=42
        )
}

results = []

print("\n===================================================")
print(" MODEL TRAINING AND EVALUATION")
print("===================================================")

for name, model in models.items():

    print(f"\n{name}")

    print("-" * 50)

    # Train Model
    model.fit(X_train, y_train)

    # Predict
    y_pred = model.predict(X_test)

    # Evaluation Metrics

    mae = mean_absolute_error(y_test, y_pred)

    mse = mean_squared_error(y_test, y_pred)

    rmse = np.sqrt(mse)

    r2 = r2_score(y_test, y_pred)

    accuracy = r2 * 100

    # Save Results

    results.append({
        "Model": name,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2 Score": r2,
        "Accuracy (%)": accuracy
    })

    # Print Results

    print(f"MAE : {mae}")

    print(f"MSE : {mse}")

    print(f"RMSE : {rmse}")

    print(f"R2 Score : {r2}")

    print(f"Accuracy : {accuracy:.2f}%")

# =========================
# RESULTS TABLE
# =========================

results_df = pd.DataFrame(results)

print("\n===================================================")
print(" FINAL MODEL COMPARISON TABLE")
print("===================================================")

print(results_df)

# =========================
# MODEL ACCURACY GRAPH
# =========================

plt.figure(figsize=(10, 6))

sns.barplot(
    x='Model',
    y='Accuracy (%)',
    data=results_df
)

plt.title("Model Accuracy Comparison")

plt.ylabel("Accuracy (%)")

plt.savefig("graphs/model_accuracy_comparison.png")

plt.show()

# =========================
# BEST MODEL SELECTION
# =========================

best_model_name = results_df.loc[
    results_df['Accuracy (%)'].idxmax(),
    'Model'
]

print("\n===================================================")
print(" BEST MODEL")
print("===================================================")

print(f"Best Model : {best_model_name}")

# =========================
# SELECT BEST MODEL
# =========================

if best_model_name == "Linear Regression":

    final_model = LinearRegression()

elif best_model_name == "Decision Tree Regressor":

    final_model = DecisionTreeRegressor(
        random_state=42
    )

else:

    final_model = RandomForestRegressor(
        n_estimators=100,
        random_state=42
    )

# =========================
# TRAIN BEST MODEL
# =========================

final_model.fit(X_train, y_train)

# Predict Again

final_predictions = final_model.predict(X_test)

# =========================
# FEATURE IMPORTANCE
# =========================

# Only for tree models

if best_model_name != "Linear Regression":

    importance = final_model.feature_importances_

    feature_importance = pd.DataFrame({
        'Feature': X.columns,
        'Importance': importance
    })

    feature_importance = feature_importance.sort_values(
        by='Importance',
        ascending=False
    )

    print("\n===================================================")
    print(" FEATURE IMPORTANCE")
    print("===================================================")

    print(feature_importance)

    # Feature Importance Graph

    plt.figure(figsize=(10, 6))

    sns.barplot(
        x='Importance',
        y='Feature',
        data=feature_importance
    )

    plt.title("Feature Importance")

    plt.savefig("graphs/feature_importance.png")

    plt.show()

# =========================
# EXPLAINABLE AI (SHAP)
# =========================

print("\n===================================================")
print(" SHAP ANALYSIS")
print("===================================================")

# SHAP works best with tree models

if best_model_name != "Linear Regression":

    # Create SHAP Explainer

    explainer = shap.TreeExplainer(final_model)

    # Calculate SHAP Values

    shap_values = explainer.shap_values(X_test)

    # -------------------------------------------------
    # SHAP SUMMARY PLOT
    # -------------------------------------------------

    shap.summary_plot(
        shap_values,
        X_test,
        show=False
    )

    plt.savefig("graphs/shap_summary_plot.png")

    plt.show()

    # -------------------------------------------------
    # SHAP BAR PLOT
    # -------------------------------------------------

    shap.summary_plot(
        shap_values,
        X_test,
        plot_type="bar",
        show=False
    )

    plt.savefig("graphs/shap_bar_plot.png")

    plt.show()

    # -------------------------------------------------
    # SHAP FORCE PLOT
    # -------------------------------------------------

    shap.initjs()

    force_plot = shap.force_plot(
        explainer.expected_value,
        shap_values[0],
        X_test.iloc[0]
    )

    print("\nSHAP Force Plot Generated Successfully")

else:

    print("SHAP analysis skipped for Linear Regression")

# =========================
# SAVE MODEL
# =========================

joblib.dump(
    final_model,
    "models/house_price_prediction_model.pkl"
)

print("\n===================================================")
print(" MODEL SAVED SUCCESSFULLY")
print("===================================================")

# =========================
# FINAL CONCLUSION
# =========================

print("\n===================================================")
print(" PROJECT COMPLETED SUCCESSFULLY")
print("===================================================")

print(f"""
Best Model Selected : {best_model_name}

The project successfully predicts house prices
using Machine Learning algorithms.

Explainable AI using SHAP was implemented
to explain model predictions and feature impact.

All graphs, evaluation metrics, and SHAP
visualizations were generated successfully.
""")