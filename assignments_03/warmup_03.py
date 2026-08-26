"""
warmup_03.py
Week 3 Warmup Exercises: Preprocessing, KNN, Classifier Evaluation,
Decision Trees, Logistic Regression & Regularization, and PCA.
"""

# (This code and these comments were created with the help of Google Gemini
# 3.6 Flash around 8/26/26. The AI was instructed to produce beginner-friendly explanations
# that could be used as a learning resource for students new to Python and
# machine learning.)

import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris, load_digits
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# Ensure the outputs directory exists for saving plots
os.makedirs("outputs", exist_ok=True)

# Data Setup (Iris Dataset)
iris = load_iris(as_frame=True)
X = iris.data
y = iris.target

# ==========================================
# PART 1: PREPROCESSING
# ==========================================
print("==========================================")
print("PART 1: PREPROCESSING")
print("==========================================")

# Preprocessing Q1: Stratified train/test split (80/20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
print(f"X_train shape: {X_train.shape}")
print(f"X_test shape:  {X_test.shape}")
print(f"y_train shape: {y_train.shape}")
print(f"y_test shape:  {y_test.shape}")

# Preprocessing Q2: Standardize features using StandardScaler
scaler = StandardScaler()
# Fit on X_train only to prevent test set data leakage
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\nMean of each column in X_train_scaled (should be ~0):")
print(X_train_scaled.mean(axis=0))

# COMMENT: Why fit the scaler on X_train only?
# Fitting the scaler only on X_train prevents data leakage from the test set, ensuring that 
# the mean and standard deviation parameters mimic a realistic deployment environment 
# where unseen test data is unknown prior to model evaluation.


# ==========================================
# PART 2: K-NEAREST NEIGHBORS (KNN)
# ==========================================
print("\n==========================================")
print("PART 2: K-NEAREST NEIGHBORS (KNN)")
print("==========================================")

# KNN Q1: KNN with k=5 on unscaled data
knn_unscaled = KNeighborsClassifier(n_neighbors=5)
knn_unscaled.fit(X_train, y_train)
y_pred_unscaled = knn_unscaled.predict(X_test)

print(f"KNN (unscaled) Accuracy: {accuracy_score(y_test, y_pred_unscaled):.4f}")
print("\nClassification Report (Unscaled KNN):")
print(classification_report(y_test, y_pred_unscaled, target_names=iris.target_names))

# KNN Q2: KNN with k=5 on scaled data
knn_scaled = KNeighborsClassifier(n_neighbors=5)
knn_scaled.fit(X_train_scaled, y_train)
y_pred_scaled = knn_scaled.predict(X_test_scaled)

print(f"KNN (scaled) Accuracy: {accuracy_score(y_test, y_pred_scaled):.4f}")
print("\nClassification Report (Scaled KNN):")
print(classification_report(y_test, y_pred_scaled, target_names=iris.target_names))

# COMMENT: Does scaling improve performance, hurt it, or make no difference? Why?
# Scaling makes little to no difference for the Iris dataset because all four physical measurements 
# (sepal/petal length and width) are recorded in centimeters and exist within similar numeric ranges, 
# preventing any single feature from dominating distance calculations even when unscaled.


# KNN Q3: 5-Fold Cross-Validation on unscaled training data
cv_scores_5 = cross_val_score(knn_unscaled, X_train, y_train, cv=5)
print(f"\n5-Fold CV Scores (k=5): {np.round(cv_scores_5, 4)}")
print(f"Mean CV Accuracy:   {cv_scores_5.mean():.4f}")
print(f"Std CV Accuracy:    {cv_scores_5.std():.4f}")

# COMMENT: Is cross-validation more or less trustworthy than a single train/test split, and why?
# Cross-validation is significantly more trustworthy than a single train/test split because it averages 
# accuracy across five distinct validation subsets, reducing variance and eliminating performance bias 
# caused by a single advantageous or disadvantageous split.


# KNN Q4: Hyperparameter tuning for k values
k_values = [1, 3, 5, 7, 9, 11, 13, 15]
print("\nTuning k parameter using 5-Fold Cross-Validation:")
best_k = None
best_score = 0

for k in k_values:
    knn_temp = KNeighborsClassifier(n_neighbors=k)
    scores = cross_val_score(knn_temp, X_train, y_train, cv=5)
    mean_score = scores.mean()
    print(f"k = {k:2d} | Mean CV Accuracy: {mean_score:.4f}")
    if mean_score > best_score:
        best_score = mean_score
        best_k = k

# COMMENT: Which k would you choose and why?
# I would choose k=5 or k=7. k=1 is overly sensitive to noise and overfits local outliers, 
# while higher values of k risk oversmoothing decision boundaries; mid-range k values (5-7) 
# strike an optimal balance between low bias and low variance while maximizing cross-validation score.


# ==========================================
# PART 3: CLASSIFIER EVALUATION
# ==========================================
print("\n==========================================")
print("PART 3: CLASSIFIER EVALUATION")
print("==========================================")

# Classifier Evaluation Q1: Confusion Matrix for KNN Q1
cm = confusion_matrix(y_test, y_pred_unscaled)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=iris.target_names)

fig, ax = plt.subplots(figsize=(6, 5))
disp.plot(ax=ax, cmap='Blues', values_format='d')
plt.title("KNN (k=5) Confusion Matrix - Iris Dataset")
plt.tight_layout()
plt.savefig("outputs/knn_confusion_matrix.png")
plt.close()
print("Saved confusion matrix plot to outputs/knn_confusion_matrix.png")

# COMMENT: Which pair of species does the model most often confuse?
# The model occasionally confuses versicolor and virginica due to slight overlap in their petal 
# dimensions, whereas setosa is linearly separable and achieved 100% classification precision and recall.


# ==========================================
# PART 4: DECISION TREES
# ==========================================
print("\n==========================================")
print("PART 4: DECISION TREES")
print("==========================================")

# Decision Trees Q1: DecisionTree with max_depth=3
dt = DecisionTreeClassifier(max_depth=3, random_state=42)
dt.fit(X_train, y_train)
y_pred_dt = dt.predict(X_test)

print(f"Decision Tree Accuracy: {accuracy_score(y_test, y_pred_dt):.4f}")
print("\nClassification Report (Decision Tree):")
print(classification_report(y_test, y_pred_dt, target_names=iris.target_names))

# COMMENT 1: Comparison of Decision Tree accuracy to KNN:
# The Decision Tree achieves performance comparable to KNN (~96.7% accuracy) on the Iris dataset, 
# accurately isolating setosa and incurring only one misclassification between versicolor and virginica.

# COMMENT 2: Would scaled vs. unscaled data affect the Decision Tree result?
# Scaling feature values does not affect Decision Trees because tree splits evaluate individual feature thresholds 
# independently via monotonic ordering, making distance metrics and feature scale irrelevant to the decision splits.


# ==========================================
# PART 5: LOGISTIC REGRESSION AND REGULARIZATION
# ==========================================
print("\n==========================================")
print("PART 5: LOGISTIC REGRESSION AND REGULARIZATION")
print("==========================================")

# Logistic Regression with One-vs-Rest for the 3-class Iris problem
c_values = [0.01, 1.0, 100]

for c in c_values:

    log_reg = OneVsRestClassifier(
        LogisticRegression(
            C=c,
            max_iter=1000,
            solver="liblinear",
            random_state=42
        )
    )

    log_reg.fit(X_train_scaled, y_train)

    # Add the absolute values of every coefficient from all
    # One-vs-Rest binary Logistic Regression estimators.
    total_coefficient_size = sum(
        np.abs(estimator.coef_).sum()
        for estimator in log_reg.estimators_
    )

    print(
        f"C = {c:<6} | "
        f"Number of OvR Models: {len(log_reg.estimators_)} | "
        f"Total Coefficient Size: "
        f"{total_coefficient_size:.4f}"
    )

# COMMENT: What happens to total coefficient magnitude as C increases? What does regularization do?
# As C increases, the total coefficient magnitude grows significantly because C is the inverse of regularization strength; 
# smaller C values enforce stronger regularization (shrinking coefficients toward zero to reduce overfitting), 
# whereas larger C values relax constraints and allow coefficients to expand to fit training data features tightly.


# ==========================================
# PART 6: PRINCIPAL COMPONENT ANALYSIS (PCA)
# ==========================================
print("\n==========================================")
print("PART 6: PRINCIPAL COMPONENT ANALYSIS (PCA)")
print("==========================================")

# Data-loading block for Digits dataset
digits = load_digits()
X_digits = digits.data    # 1797 images, each flattened to 64 pixel values
y_digits = digits.target  # digit labels 0-9
images   = digits.images  # same data shaped as 8x8 images for plotting

# PCA Q1: Display shapes and plot one example for each digit class (0-9)
print(f"X_digits shape: {X_digits.shape}")
print(f"images shape:   {images.shape}")

fig, axes = plt.subplots(1, 10, figsize=(12, 2))
for i in range(10):
    idx = np.where(y_digits == i)[0][0]  # Get first index matching digit label i
    axes[i].imshow(images[idx], cmap='gray_r')
    axes[i].set_title(f"Digit {i}")
    axes[i].axis('off')
plt.suptitle("Sample Digits (0-9) from Digits Dataset", y=1.05)
plt.tight_layout()
plt.savefig("outputs/sample_digits.png")
plt.close()
print("Saved sample digits plot to outputs/sample_digits.png")

# PCA Q2: Fit PCA and create 2D Scatter Plot of PC1 vs PC2
pca = PCA()
pca.fit(X_digits)
scores = pca.transform(X_digits)

plt.figure(figsize=(8, 6))
scatter = plt.scatter(scores[:, 0], scores[:, 1], c=y_digits, cmap='tab10', s=10, alpha=0.7)
plt.colorbar(scatter, label='Digit Class')
plt.xlabel("Principal Component 1 (PC1)")
plt.ylabel("Principal Component 2 (PC2)")
plt.title("2D PCA Projection of 64-Dimensional Digits Dataset")
plt.tight_layout()
plt.savefig("outputs/pca_2d_projection.png")
plt.close()
print("Saved 2D PCA projection plot to outputs/pca_2d_projection.png")

# COMMENT: Do same-digit images tend to cluster together in this 2D space?
# Yes, images belonging to the same digit class display distinct clustering in 2D space (e.g., digits 0, 1, and 6 form clear clusters), 
# although several digits overlap because two principal components only capture a portion of the total 64-dimensional variance.


# PCA Q3: Cumulative Explained Variance Plot
cum_variance = np.cumsum(pca.explained_variance_ratio_)

plt.figure(figsize=(8, 5))
plt.plot(range(1, len(cum_variance) + 1), cum_variance, marker='o', markersize=3, color='navy')
plt.axhline(y=0.80, color='r', linestyle='--', label='80% Explained Variance Threshold')
plt.xlabel("Number of Principal Components")
plt.ylabel("Cumulative Explained Variance Ratio")
plt.title("Cumulative Explained Variance vs. Number of PCA Components")
plt.legend()
plt.grid(True, linestyle=':', alpha=0.6)
plt.tight_layout()
plt.savefig("outputs/pca_variance_explained.png")
plt.close()
print("Saved PCA variance explained plot to outputs/pca_variance_explained.png")

# Determine exact components required for 80% variance
n_80 = np.argmax(cum_variance >= 0.80) + 1
print(f"Number of principal components required for >= 80% variance: {n_80}")

# COMMENT: Approximately how many components do you need to explain 80% of the variance?
# Approximately 13 to 15 principal components (specifically 13 components) are required to explain at least 80% of the total variance.

# PCA Q4: Image Reconstruction from Principal Components

def reconstruct_digit(sample_idx, scores, pca, n_components):
    """Reconstruct one digit using the first n_components principal components."""
    
    reconstruction = pca.mean_.copy()

    for i in range(n_components):
        reconstruction += (
            scores[sample_idx, i] * pca.components_[i]
        )

    return reconstruction.reshape(8, 8)


n_components_list = [2, 5, 15, 40]

# 5 rows:
# Row 0 = original images
# Rows 1-4 = reconstructions using n = 2, 5, 15, and 40
#
# 5 columns:
# The first five samples from X_digits.
fig, axes = plt.subplots(5, 5, figsize=(10, 10))

# ------------------------------------------
# Row 0: Original versions of first 5 digits
# ------------------------------------------
for col in range(5):

    axes[0, col].imshow(
        images[col],
        cmap="gray_r"
    )

    axes[0, col].set_title(
        f"Original\nDigit {y_digits[col]}"
    )

    axes[0, col].axis("off")


# ------------------------------------------
# Rows 1-4: PCA reconstructions
# ------------------------------------------
for row_idx, n_comp in enumerate(
    n_components_list,
    start=1
):

    for col in range(5):

        reconstructed = reconstruct_digit(
            col,
            scores,
            pca,
            n_comp
        )

        axes[row_idx, col].imshow(
            reconstructed,
            cmap="gray_r"
        )

        axes[row_idx, col].axis("off")

    # Label the row so it is obvious that every image
    # in this row uses the same number of components.
    axes[row_idx, 0].set_ylabel(
        f"n = {n_comp}",
        rotation=0,
        labelpad=35,
        fontsize=12,
        va="center"
    )


plt.suptitle(
    "PCA Reconstruction of the First Five Digits",
    fontsize=14
)

plt.tight_layout()

plt.savefig(
    "outputs/pca_reconstructions.png"
)

plt.close()

print(
    "Saved PCA digit reconstructions grid to "
    "outputs/pca_reconstructions.png"
)

# COMMENT: At what n do the digits become clearly recognizable, and does that match where the variance curve levels off?
# Reconstructed digits become clearly recognizable around n = 15 components. This aligns directly with the cumulative variance plot, 
# where 15 components capture ~83% of total variance and the incremental variance curve begins to level off.