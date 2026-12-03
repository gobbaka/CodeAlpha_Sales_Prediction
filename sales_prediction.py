"""
Sales Prediction using Machine Learning
CodeAlpha Data Science Internship - Task
"""

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def main():
    os.makedirs("images", exist_ok=True)

    # 1. Load dataset and drop index column if present
    df = pd.read_csv("Sales.csv")
    if "Unnamed: 0" in df.columns:
        df = df.drop("Unnamed: 0", axis=1)

    print("Dataset Shape:", df.shape)
    print("Missing Values:\n", df.isnull().sum())
    df.fillna(df.mean(numeric_only=True), inplace=True)

    # 2. Exploratory Data Analysis (EDA)
    plt.figure(figsize=(7, 5))
    sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig("images/heatmap.png", dpi=150)
    plt.close()

    pair = sns.pairplot(df)
    pair.fig.suptitle("Pairplot of Advertising Channels vs Sales", y=1.02)
    pair.savefig("images/pairplot.png", dpi=150)
    plt.close()

    # 3. Feature Selection & Train-Test Split
    X = df.drop("Sales", axis=1)
    y = df["Sales"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 4. Model Training
    model = LinearRegression()
    model.fit(X_train, y_train)

    # 5. Model Evaluation
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    print(f"MAE:  {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R2 Score: {r2:.4f}")

    # 6. Diagnostic Visualizations
    plt.figure(figsize=(6, 5))
    plt.scatter(y_test, y_pred, alpha=0.8, color="royalblue")
    min_val, max_val = min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())
    plt.plot([min_val, max_val], [min_val, max_val], "r--", lw=2)
    plt.xlabel("Actual Sales")
    plt.ylabel("Predicted Sales")
    plt.title("Actual vs Predicted Sales")
    plt.tight_layout()
    plt.savefig("images/actual_vs_predicted.png", dpi=150)
    plt.close()

    errors = y_test - y_pred
    plt.figure(figsize=(7, 5))
    sns.histplot(errors, bins=20, kde=True, color="teal")
    plt.title("Prediction Error Distribution")
    plt.xlabel("Prediction Error")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig("images/error_distribution.png", dpi=150)
    plt.close()

    importance = pd.DataFrame({
        "Feature": X.columns,
        "Coefficient": model.coef_,
    }).sort_values(by="Coefficient", ascending=False)

    plt.figure(figsize=(7, 4))
    sns.barplot(x="Coefficient", y="Feature", data=importance, palette="viridis", hue="Feature", legend=False)
    plt.title("Feature Importance for Sales Prediction")
    plt.tight_layout()
    plt.savefig("images/feature_importance.png", dpi=150)
    plt.close()

    # 7. Save Model & Sample Prediction
    joblib.dump(model, "sales_prediction_model.pkl")
    sample = pd.DataFrame([[230.1, 37.8, 69.2]], columns=X.columns)
    predicted_sales = model.predict(sample)[0]
    print(f"Sample Prediction (TV=230.1, Radio=37.8, Newspaper=69.2): {predicted_sales:.2f}")


if __name__ == "__main__":
    main()
