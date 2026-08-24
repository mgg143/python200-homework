# ==============================================================================
# warmup_02.py - Core ML Concepts & Scikit-Learn Practice
# ==============================================================================

# (This code and these comments were created with the help of Google Gemini
# 3.6 Flash around 8/24/26. The AI was instructed to produce beginner-friendly explanations
# that could be used as a learning resource for students new to Python and
# machine learning.)

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.model_selection import train_test_split

# Ensure output directory exists
if not os.path.exists("outputs"):
    os.makedirs("outputs")


# ==============================================================================
# --- scikit-learn API ---
# ==============================================================================

# scikit-learn Question 1
print("=== scikit-learn Question 1 ===")

years = np.array([1, 2, 3, 5, 7, 10]).reshape(-1, 1)
salary = np.array([45000, 50000, 60000, 75000, 90000, 120000])

model = LinearRegression()
model.fit(years, salary)

test_years = np.array([[4], [8]])
predictions = model.predict(test_years)

print(f"Slope (model.coef_[0]):         ${model.coef_[0]:.2f} per year of experience")
print(f"Intercept (model.intercept_):     ${model.intercept_:.2f} base salary")
print(f"Predicted Salary (4 yrs exp):     ${predictions[0]:.2f}")
print(f"Predicted Salary (8 yrs exp):     ${predictions[1]:.2f}\n")


# scikit-learn Question 2
print("=== scikit-learn Question 2 ===")

x = np.array([10, 20, 30, 40, 50])
print(f"Original 1D array shape: {x.shape}")

x_2d = x.reshape(-1, 1)
print(f"Reshaped 2D array shape: {x_2d.shape}\n")

# Commentary Q2:
# scikit-learn expects the feature matrix X to be a 2D array of shape (n_samples, n_features).
# This design maintains a uniform API where rows always represent individual samples and columns 
# represent features, even when predicting from a single feature (1 column).


# scikit-learn Question 3
print("=== scikit-learn Question 3 ===")

X_clusters, _ = make_blobs(n_samples=120, centers=3, cluster_std=0.8, random_state=7)

kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
labels = kmeans.fit_predict(X_clusters)

print("Cluster Centers (kmeans.cluster_centers_):")
print(kmeans.cluster_centers_)
print(f"Points per cluster (np.bincount(labels)): {np.bincount(labels).tolist()}\n")

plt.figure(figsize=(8, 6))
plt.scatter(X_clusters[:, 0], X_clusters[:, 1], c=labels, cmap="viridis", alpha=0.8)
plt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1], 
            color="black", marker="X", s=200, label="Cluster Centers")
plt.title("K-Means Synthetic Clusters")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.5)
plt.savefig("outputs/kmeans_clusters.png")
plt.close()

print("Saved plot to outputs/kmeans_clusters.png\n")


# ==============================================================================
# --- Linear Regression Walkthrough ---
# ==============================================================================

np.random.seed(42)
num_patients = 100
age = np.random.randint(20, 65, num_patients).astype(float)
smoker = np.random.randint(0, 2, num_patients).astype(float)
cost = 200 * age + 15000 * smoker + np.random.normal(0, 3000, num_patients)


# Linear Regression Question 1
print("=== Linear Regression Question 1 ===")

plt.figure(figsize=(8, 6))
plt.scatter(age, cost, c=smoker, cmap="coolwarm", edgecolors="k", alpha=0.8)
plt.title("Medical Cost vs Age")
plt.xlabel("Age")
plt.ylabel("Annual Medical Cost ($)")
cbar = plt.colorbar(ticks=[0, 1])
cbar.set_ticklabels(["Non-Smoker", "Smoker"])
plt.grid(True, linestyle="--", alpha=0.5)
plt.savefig("outputs/cost_vs_age.png")
plt.close()

# Commentary LR Q1:
# The scatter plot shows two distinct parallel bands of data points separated by a gap of roughly $15,000.
# The lower cluster represents non-smokers (blue), while the upper cluster represents smokers (red).
# Within both clusters, costs increase linearly with age. This indicates that smoker status is a 
# dominant binary offset factor on medical costs.

print("Saved plot to outputs/cost_vs_age.png\n")


# Linear Regression Question 2
print("=== Linear Regression Question 2 ===")

X_age = age.reshape(-1, 1)

X_train_age, X_test_age, y_train_age, y_test_age = train_test_split(
    X_age, cost, test_size=0.20, random_state=42
)

print(f"X_train_age shape: {X_train_age.shape}")
print(f"X_test_age shape:  {X_test_age.shape}")
print(f"y_train_age shape: {y_train_age.shape}")
print(f"y_test_age shape:  {y_test_age.shape}\n")


# Linear Regression Question 3
print("=== Linear Regression Question 3 ===")

model_age = LinearRegression()
model_age.fit(X_train_age, y_train_age)

y_pred_age = model_age.predict(X_test_age)
rmse_age = np.sqrt(np.mean((y_pred_age - y_test_age) ** 2))
r2_age = model_age.score(X_test_age, y_test_age)

print(f"Slope (Age coef):   ${model_age.coef_[0]:.2f}")
print(f"Intercept:          ${model_age.intercept_:.2f}")
print(f"Test RMSE:          ${rmse_age:.2f}")
print(f"Test R²:            {r2_age:.4f}\n")

# Commentary LR Q3:
# Slope Interpretation: On average, each additional year of age increases predicted annual medical cost 
# by $196.58 when ignoring smoking status. However, because smoking status is omitted, this single-feature 
# model struggles to make accurate predictions (R² = 0.0695, RMSE = $6519.60).


# Linear Regression Question 4
print("=== Linear Regression Question 4 ===")

X_full = np.column_stack([age, smoker])

X_train_full, X_test_full, y_train_full, y_test_full = train_test_split(
    X_full, cost, test_size=0.20, random_state=42
)

model_full = LinearRegression()
model_full.fit(X_train_full, y_train_full)

y_pred_full = model_full.predict(X_test_full)
rmse_full = np.sqrt(np.mean((y_pred_full - y_test_full) ** 2))
r2_full = model_full.score(X_test_full, y_test_full)

print(f"Single-feature (age) Test R²: {r2_age:.4f}")
print(f"Two-feature model Test R²:    {r2_full:.4f}")
print(f"age coefficient:              ${model_full.coef_[0]:.2f}")
print(f"smoker coefficient:           ${model_full.coef_[1]:.2f}\n")

# Commentary LR Q4:
# Adding the smoker flag dramatically improves model performance, raising test R² from 0.0695 to 0.7737.
# Practical Meaning of Smoker Coefficient: Being a smoker increases expected annual medical costs by 
# $14538.04 compared to a non-smoker of the exact same age.


# Linear Regression Question 5
print("=== Linear Regression Question 5 ===")

plt.figure(figsize=(7, 7))
plt.scatter(y_pred_full, y_test_full, color="purple", alpha=0.7, edgecolors="k")

min_val = min(min(y_pred_full), min(y_test_full))
max_val = max(max(y_pred_full), max(y_test_full))
plt.plot([min_val, max_val], [min_val, max_val], "r--", linewidth=2, label="Predicted = Actual")

plt.title("Predicted vs Actual")
plt.xlabel("Predicted Cost ($)")
plt.ylabel("Actual Cost ($)")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.5)
plt.savefig("outputs/predicted_vs_actual_cost.png")
plt.close()

# Commentary LR Q5:
# - Points above the red diagonal line represent UNDERPREDICTIONS: the patient's actual medical cost 
#   was higher than what the model predicted.
# - Points below the red diagonal line represent OVERPREDICTIONS: the patient's actual medical cost 
#   was lower than what the model predicted.

print("Saved plot to outputs/predicted_vs_actual_cost.png")