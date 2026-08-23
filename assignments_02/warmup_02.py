# ==============================================================================
# warmup_02.py - Core ML Concepts & Scikit-Learn Practice
# ==============================================================================

# (This code and these comments were created with the help of Google Gemini
# 3.6 Flash around 8/26/26. The AI was instructed to produce beginner-friendly explanations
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

# Q1
print("=== scikit-learn Question 1 ===")

# Create sample data: experience in years (reshaped to 2D) and salary
years = np.array([1, 2, 3, 5, 7, 10]).reshape(-1, 1)
salary = np.array([45000, 50000, 60000, 75000, 90000, 120000])

# Instantiate, fit, and predict
model = LinearRegression()
model.fit(years, salary)

test_years = np.array([[4], [8]])
predictions = model.predict(test_years)

print(f"Model Slope (model.coef_[0]):     ${model.coef_[0]:.2f} per year of experience")
print(f"Model Intercept (model.intercept_): ${model.intercept_:.2f} base salary")
print(f"Predicted Salary for 4 years exp:  ${predictions[0]:.2f}")
print(f"Predicted Salary for 8 years exp:  ${predictions[1]:.2f}\n")

# Commentary Q1:
# - Slope (model.coef_[0]): Represents the estimated salary increase for each additional year of experience.
# - Intercept (model.intercept_): Represents the baseline starting salary for zero years of experience.


# Q2
print("=== scikit-learn Question 2 ===")

x = np.array([10, 20, 30, 40, 50])
print(f"Original 1D array shape: {x.shape}")

x_2d = x.reshape(-1, 1)
print(f"Reshaped 2D array shape: {x_2d.shape}\n")

# Commentary Q2:
# scikit-learn requires feature matrix X to be 2D with shape (n_samples, n_features). 
# Reshaping with .reshape(-1, 1) ensures scikit-learn treats a 1D array as a single feature 
# across multiple samples rather than an ambiguous 1D vector.


# Q3
print("=== scikit-learn Question 3 ===")

# Generate synthetic dataset with 3 clusters
X_clusters, _ = make_blobs(n_samples=120, centers=3, cluster_std=0.8, random_state=42)

# Fit KMeans
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
labels = kmeans.fit_predict(X_clusters)

print("Cluster Centers (kmeans.cluster_centers_):")
print(kmeans.cluster_centers_)
print(f"Points per cluster (np.bincount(labels)): {np.bincount(labels).tolist()}")

# Plot clusters and centroids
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
# --- Linear Regression ---
# ==============================================================================

# Data Setup (Shared across Linear Regression Questions)
np.random.seed(42)
num_patients = 100
age = np.random.randint(20, 65, num_patients).astype(float)
smoker = np.random.randint(0, 2, num_patients).astype(float)
cost = 200 * age + 15000 * smoker + np.random.normal(0, 3000, num_patients)


# Q1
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

print("Saved plot to outputs/cost_vs_age.png\n")

# Commentary Q1:
# The scatter plot reveals two distinct parallel bands: smokers (upper band) and non-smokers (lower band).
# Medical costs increase steadily with age for both groups, but smoking adds a massive baseline cost increase.


# Q2
print("=== Linear Regression Question 2 ===")

X_age = age.reshape(-1, 1)

X_train_age, X_test_age, y_train_age, y_test_age = train_test_split(
    X_age, cost, test_size=0.20, random_state=42
)

print(f"X_train shape: {X_train_age.shape}")
print(f"X_test shape:  {X_test_age.shape}")
print(f"y_train shape: {y_train_age.shape}")
print(f"y_test shape:  {y_test_age.shape}\n")


# Q3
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

# Commentary Q3:
# The slope represents the predicted increase in medical costs for each additional year of age.
# Evaluating age alone results in a low R² because the model attempts to fit a single trendline 
# through two distinct sub-populations (smokers vs. non-smokers).


# Q4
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

print(f"Full Model Test R²: {r2_full:.4f}")
print(f"age coefficient:    {model_full.coef_[0]:.2f}")
print(f"smoker coefficient: {model_full.coef_[1]:.2f}\n")

# Commentary Q4:
# Adding 'smoker' as a second feature drastically improves the model performance.
# The smoker coefficient indicates the estimated added annual medical cost associated with smoking, 
# holding age constant.


# Q5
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
plt.savefig("outputs/warmup_predicted_vs_actual.png")
plt.close()

print("Saved plot to outputs/warmup_predicted_vs_actual.png")

# Commentary Q5:
# - Points above the diagonal line mean Actual > Predicted (underestimation).
# - Points below the diagonal line mean Actual < Predicted (overestimation).
# - Points directly on the line represent accurate predictions.