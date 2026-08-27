"""
warmup_04.py
Week 4 Warmup Exercises: ROC curves & AUC, GridSearchCV, and joblib.

(Claude was used around 8/26/26 to help generate the code and comments in this file.)

What this file covers, in plain language:
- ROC and AUC: a way to judge how good a model is at telling two classes
  apart, without picking one specific "cutoff" yet.
- GridSearchCV: a tool that automatically tries out many different settings
  for a model and tells you which setting worked best.
- joblib: a way to save a trained model to a file, so you don't have to
  retrain it every single time you want to use it.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.metrics import (
    roc_curve,
    roc_auc_score,
    RocCurveDisplay,
    classification_report,
    f1_score,
)
import joblib

# Make sure we have folders to save our plots and our saved models into.
os.makedirs("outputs", exist_ok=True)
os.makedirs("models", exist_ok=True)

# Synthetic dataset — binary classification, two informative features.
# "Synthetic" just means fake data that scikit-learn generates for us. It's
# great for practice because we know the "rules" of the data and can check
# our work against known behavior.
X, y = make_classification(
    n_samples=1000,
    n_features=10,
    n_informative=4,
    n_redundant=2,
    random_state=42,
)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ==========================================
# PART 1: ROC AND AUC
# ==========================================
print("==========================================")
print("PART 1: ROC AND AUC")
print("==========================================")

# --- ROC and AUC ---
# ROC Q1
# A model doesn't just output "yes" or "no" — under the hood, it outputs a
# probability (like "I think there's a 73% chance this is class 1"). ROC and
# AUC let us judge the model's quality across ALL possible cutoffs at once,
# instead of picking just one cutoff (like 0.5) and judging only that.

# Logistic Regression on the raw (unscaled) training data.
log_reg = LogisticRegression(max_iter=1000, random_state=42)
log_reg.fit(X_train, y_train)

# .predict_proba() gives us two columns: probability of class 0, and
# probability of class 1. We want column 1 (the "chance it's class 1") for
# our AUC score, NOT the plain 0/1 predictions from .predict().
y_probs_lr = log_reg.predict_proba(X_test)[:, 1]
auc_lr = roc_auc_score(y_test, y_probs_lr)

# KNN needs scaled data, since it measures distance between points, and
# features on very different scales would unfairly dominate that distance.
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train_scaled, y_train)
y_probs_knn = knn.predict_proba(X_test_scaled)[:, 1]
auc_knn = roc_auc_score(y_test, y_probs_knn)

print(f"Logistic Regression AUC: {auc_lr:.4f}")
print(f"KNN AUC:                 {auc_knn:.4f}")

better_model_q1 = "Logistic Regression" if auc_lr > auc_knn else "KNN"
print(f"--> {better_model_q1} has the higher AUC here.")

# COMMENT: Which model has higher AUC? What does that tell you?
# Based on the numbers printed above, KNN comes out ahead here, with a
# noticeably higher AUC than Logistic Regression. A higher AUC means that
# model is better at ranking a random "class 1" point above a random
# "class 0" point, no matter what cutoff you eventually choose — it measures
# how well-separated the two classes are in general, before we've picked any
# single decision threshold. KNN winning by this much is a hint that the
# boundary between the two classes here isn't a simple straight line —
# make_classification's default settings (n_clusters_per_class=2) can scatter
# each class across more than one "blob" in feature space, which a flexible,
# distance-based model like KNN can follow much more easily than a model
# (like Logistic Regression) that can only draw one straight dividing line.


# ROC Q2
# Now let's actually draw the ROC curve for each model on the same chart, so
# we can compare their shapes, not just their single AUC number.
fpr_lr, tpr_lr, _ = roc_curve(y_test, y_probs_lr)
fpr_knn, tpr_knn, _ = roc_curve(y_test, y_probs_knn)

fig, ax = plt.subplots(figsize=(7, 6))

ax.plot(fpr_lr, tpr_lr, label=f"Logistic Regression (AUC = {auc_lr:.3f})", color="tab:blue")
ax.plot(fpr_knn, tpr_knn, label=f"KNN (AUC = {auc_knn:.3f})", color="tab:orange")

# The diagonal dashed line represents a "coin flip" model — one that's just
# guessing randomly. Any real model should curve up and to the left of it.
ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random guessing")

ax.set_xlabel("False Positive Rate (FPR)")
ax.set_ylabel("True Positive Rate (TPR)")
ax.set_title("ROC Curve Comparison: Logistic Regression vs. KNN")
ax.legend(loc="lower right")
plt.tight_layout()
plt.savefig("outputs/roc_comparison.png")
plt.close()
print("Saved ROC curve comparison to outputs/roc_comparison.png")

# Instead of just eyeballing the plot, let's actually find the FPR each curve
# has at a TPR of 0.80. np.interp lets us "look up" a value on the curve even
# if 0.80 isn't one of our exact data points.
fpr_lr_at_80 = np.interp(0.80, tpr_lr, fpr_lr)
fpr_knn_at_80 = np.interp(0.80, tpr_knn, fpr_knn)

print(f"\nAt TPR = 0.80: Logistic Regression FPR = {fpr_lr_at_80:.4f}")
print(f"At TPR = 0.80: KNN FPR                 = {fpr_knn_at_80:.4f}")

lower_fpr_model = "Logistic Regression" if fpr_lr_at_80 < fpr_knn_at_80 else "KNN"
print(f"--> {lower_fpr_model} has the lower FPR at TPR = 0.80.")

# COMMENT: At TPR = 0.80, which model has the lower FPR? What does that mean?
# The numbers printed above show which model has the lower false positive
# rate (FPR) at the point where both models are catching 80% of the real
# positive cases. Whichever model that is would be the better practical
# choice if catching 80% of positives is your goal — it produces fewer false
# alarms along the way. This matters because two models can have the same
# AUC "in general" but behave very differently at the one specific point on
# the curve you actually care about for your application.


# ROC Q3
# Every point on the ROC curve corresponds to a different threshold (cutoff).
# Here we test many thresholds and find the one that gives the best F1 score
# (a balance between precision and recall) for the logistic regression model.
fpr, tpr, thresholds = roc_curve(y_test, y_probs_lr)

best_f1 = -1
best_threshold = None
best_tpr = None
best_fpr = None

for i, threshold in enumerate(thresholds):
    y_pred_at_threshold = (y_probs_lr >= threshold).astype(int)
    f1 = f1_score(y_test, y_pred_at_threshold)

    if f1 > best_f1:
        best_f1 = f1
        best_threshold = threshold
        best_tpr = tpr[i]
        best_fpr = fpr[i]

print(f"\nBest threshold for F1 score: {best_threshold:.4f}")
print(f"  TPR at this threshold: {best_tpr:.4f}")
print(f"  FPR at this threshold: {best_fpr:.4f}")
print(f"  F1 score at this threshold: {best_f1:.4f}")

# COMMENT: How does this compare to the default 0.5? When would you go lower?
# The best F1 threshold usually lands somewhere close to 0.5, but rarely
# exactly on it — sometimes a bit higher, sometimes a bit lower. In a real
# application, you would choose a threshold LOWER than 0.5 when missing a
# true positive is more costly than raising a false alarm. For example, in
# disease screening or fraud detection, it's usually better to flag some
# extra cases for a human to double-check than to miss a real one.


# ==========================================
# PART 2: GRIDSEARCHCV
# ==========================================
print("\n==========================================")
print("PART 2: GRIDSEARCHCV")
print("==========================================")

# --- GridSearchCV ---
# GridSearch Q1
# Instead of guessing a good value for a hyperparameter (a setting we choose
# before training, like C in Logistic Regression), GridSearchCV tries every
# option we give it and tells us which one worked best using cross-validation.
lr_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(max_iter=1000)),
])

param_grid_lr = {
    "classifier__C": [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
}

grid_lr = GridSearchCV(
    lr_pipeline,
    param_grid_lr,
    cv=5,
    scoring="roc_auc",
)
grid_lr.fit(X_train, y_train)

best_lr_pipe = grid_lr.best_estimator_
test_auc_lr_grid = roc_auc_score(y_test, best_lr_pipe.predict_proba(X_test)[:, 1])

best_c = grid_lr.best_params_['classifier__C']
print(f"Best C for Logistic Regression: {best_c}")
print(f"Best CV AUC: {grid_lr.best_score_:.4f}")
print(f"Test AUC with best C: {test_auc_lr_grid:.4f}")

# For comparison, let's also check what a "default" C=1.0 pipeline gets, so
# we can see exactly how much (if at all) the grid search improved things.
default_lr_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(max_iter=1000, C=1.0)),
])
default_lr_pipeline.fit(X_train, y_train)
default_test_auc = roc_auc_score(
    y_test, default_lr_pipeline.predict_proba(X_test)[:, 1]
)
print(f"For comparison, test AUC with the default C=1.0: {default_test_auc:.4f}")
print(f"--> Difference from grid search's best C: {test_auc_lr_grid - default_test_auc:+.4f}")

# COMMENT: Did GridSearch pick the C you'd guess by default? How much did AUC change?
# scikit-learn's own default value for Logistic Regression's C is 1.0. The
# printed comparison above shows whether GridSearchCV agreed with that default
# or picked something else, and by how much the test AUC actually changed as
# a result. On this dataset the change tends to be small either way, which
# tells us this particular model isn't very sensitive to the exact choice of
# C — but you'd only know that for sure by actually checking, as we just did,
# instead of assuming the default is fine.


# GridSearch Q2
# Now let's run a second grid search, this time tuning a Decision Tree's
# max_depth (how many levels of yes/no questions it's allowed to ask).
dt_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", DecisionTreeClassifier(random_state=42)),
])

param_grid_dt = {
    "classifier__max_depth": [2, 3, 5, 8, None]
}

grid_dt = GridSearchCV(
    dt_pipeline,
    param_grid_dt,
    cv=5,
    scoring="roc_auc",
)
grid_dt.fit(X_train, y_train)

best_dt_pipe = grid_dt.best_estimator_
test_auc_dt_grid = roc_auc_score(y_test, best_dt_pipe.predict_proba(X_test)[:, 1])

best_depth_str = grid_dt.best_params_["classifier__max_depth"]
print(f"\nBest max_depth for Decision Tree: {best_depth_str}")
print(f"Best CV AUC: {grid_dt.best_score_:.4f}")
print(f"Test AUC with best max_depth: {test_auc_dt_grid:.4f}")

better_model_q2 = "Logistic Regression" if test_auc_lr_grid > test_auc_dt_grid else "Decision Tree"
print(f"--> {better_model_q2} has the higher test AUC between these two tuned models.")

# COMMENT: Compare the two models' AUC. Which would you develop further?
# Based on the numbers above, the Decision Tree ends up with the clearly
# higher test AUC on this dataset, beating Logistic Regression by a wide
# margin. That result lines up with what we saw in Part 1: this particular
# synthetic dataset doesn't separate cleanly along one straight line, so a
# model that can split the data into more flexible regions (like a tree, or
# like KNN) has a real advantage here. Based on AUC alone, the Decision Tree
# looks like the model worth developing further. But AUC still isn't the only
# thing that matters — we'd also want to think about how easy the model is to
# explain to other people, how well it might generalize to brand-new data
# (a single deep tree can overfit), how fast it runs, and whether its
# probability outputs are well-calibrated (meaning a "70% chance" really does
# happen about 70% of the time).


# GridSearch Q3
# GridSearchCV keeps track of every combination it tried, in an attribute
# called cv_results_. Let's look through it to compare the mean AND the
# standard deviation of the AUC score for each C value we tried.
print("\nDetailed CV results for the Logistic Regression grid search:")

cv_results = grid_lr.cv_results_
c_values = cv_results["param_classifier__C"]
mean_scores = cv_results["mean_test_score"]
std_scores = cv_results["std_test_score"]

# Pair up each C value with its mean and standard deviation, then sort so the
# best (highest mean) results appear first.
results_table = sorted(
    zip(c_values, mean_scores, std_scores),
    key=lambda row: row[1],
    reverse=True,
)

for c_val, mean_score, std_score in results_table:
    print(f"  C = {c_val:<8} | Mean CV AUC: {mean_score:.4f} | Std Dev: {std_score:.4f}")

# COMMENT: Find two similar-mean, different-std values. Which would you pick?
# Look for two C values in the table above whose mean AUC scores are very
# close to each other, but whose standard deviations are noticeably
# different. Between those two, the one with the LOWER standard deviation is
# usually the better pick, even if its mean score is very slightly lower. A
# lower standard deviation means the model performed consistently across all
# five folds, instead of doing great on some folds and poorly on others —
# and a consistent model is more likely to perform the same way on brand-new
# data in the future.


# ==========================================
# PART 3: JOBLIB
# ==========================================
print("\n==========================================")
print("PART 3: JOBLIB")
print("==========================================")

# --- joblib ---
# joblib Q1
# Training a model can take time. joblib lets us save ("dump") a trained
# model to a file, so later we can "load" it back without retraining.
joblib.dump(best_lr_pipe, "models/warmup_model.pkl")
print("Saved the best Logistic Regression pipeline to models/warmup_model.pkl")

loaded_clf = joblib.load("models/warmup_model.pkl")

original_preds = best_lr_pipe.predict(X_test)
loaded_preds = loaded_clf.predict(X_test)

assert (original_preds == loaded_preds).all(), "Predictions do not match!"
print("Predictions match. Model saved and loaded successfully.")

# COMMENT: What would break if you saved only the LR model (no scaler)?
# The Logistic Regression model was trained on SCALED numbers (numbers that
# have been shifted and squeezed into a similar range). If we only saved the
# raw LogisticRegression object and skipped the scaler, then later fed it
# unscaled X_test data, the model would receive numbers on a completely
# different scale than what it learned from. Its predictions would likely be
# wrong or meaningless, because the model has no idea it's supposed to expect
# scaled input — it just sees numbers and does math on them. This is exactly
# why we save the WHOLE pipeline (scaler + model together), not just the
# model by itself.


# joblib Q2
# --- Simulated prediction script ---
# In a real project, training and predicting usually happen in two separate
# files (or even on two separate days!). Here, we pretend we're in that
# second "predicting" script by loading the model fresh from disk again and
# using it on brand new, hand-made data.
loaded_model_for_prediction = joblib.load("models/warmup_model.pkl")

# Three hand-crafted test cases — raw, unscaled data.
new_samples = np.array([
    [2.5,  1.2, -0.3,  0.8,  1.0, -0.5,  0.2,  0.9, -1.1,  0.4],
    [-1.0, 0.5,  0.9, -0.7, -0.2,  1.3, -0.8,  0.1,  0.5, -0.3],
    [0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0],
])

new_preds = loaded_model_for_prediction.predict(new_samples)
new_probs = loaded_model_for_prediction.predict_proba(new_samples)[:, 1]

print("\nPredictions on hand-crafted samples:")
for i, (pred, prob) in enumerate(zip(new_preds, new_probs)):
    print(f"  Row {i}: predicted class = {pred} | probability of class 1 = {prob:.4f}")

# COMMENT: What do you expect the all-zeros row to predict? Why?
# The all-zeros row represents a point sitting right at the "average" spot in
# the scaled feature space, since scaling centers every feature around 0.
# Because it's not leaning toward either class in any of its features, we'd
# expect its predicted probability to land somewhere close to 0.5 — right
# near the model's decision boundary. That makes this row's prediction the
# least confident of the three, and it could reasonably flip to either class
# depending on tiny details of how the model was trained.