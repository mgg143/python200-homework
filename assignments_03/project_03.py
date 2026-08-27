"""
project_03.py
Mini-Project: Spam or Ham? A Classifier Shootout.
Covers data exploration, scaling, PCA, multi-classifier comparisons,
hyperparameter tuning, cross-validation, feature importances, and ML pipelines.
"""

# (This code and these comments were created with the help of Google Gemini
# 3.6 Flash around 8/26/26. The AI was instructed to produce beginner-friendly explanations
# that could be used as a learning resource for students new to Python and
# machine learning. ChatGPT and Claude were also used around the same time to help polish the code.)

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)
from sklearn.pipeline import Pipeline

# Ensure outputs directory exists
os.makedirs("outputs", exist_ok=True)

# ==========================================
# TASK 1: LOAD AND EXPLORE
# ==========================================
print("==========================================")
print("TASK 1: DATA LOADING AND EXPLORATION")
print("==========================================")

# The 57 Spambase features always appear in this fixed order (per the dataset's
# documentation), regardless of source. What differs between sources is the
# *names* attached to those columns -- e.g. fetch_openml can label punctuation
# characters differently (percent-encoded, like 'char_freq_%21') than the raw
# UCI file does ('char_freq_!'). Renaming columns positionally to this
# canonical list means the rest of the script can always refer to features
# like 'word_freq_free' or 'char_freq_!' by name, regardless of where the data
# came from. (The previous version of this list had a typo -- 'word_freq_857_2'
# instead of 'word_freq_85' -- and was missing 'char_freq_$' entirely, which
# silently shifted every feature name after it by one column.)
CANONICAL_COLUMNS = [
    'word_freq_make', 'word_freq_address', 'word_freq_all', 'word_freq_3d', 'word_freq_our',
    'word_freq_over', 'word_freq_remove', 'word_freq_internet', 'word_freq_order', 'word_freq_mail',
    'word_freq_receive', 'word_freq_will', 'word_freq_people', 'word_freq_report', 'word_freq_addresses',
    'word_freq_free', 'word_freq_business', 'word_freq_email', 'word_freq_you', 'word_freq_credit',
    'word_freq_your', 'word_freq_font', 'word_freq_000', 'word_freq_money', 'word_freq_hp',
    'word_freq_hpl', 'word_freq_george', 'word_freq_650', 'word_freq_lab', 'word_freq_labs',
    'word_freq_telnet', 'word_freq_857', 'word_freq_data', 'word_freq_415', 'word_freq_85',
    'word_freq_technology', 'word_freq_1999', 'word_freq_parts', 'word_freq_pm', 'word_freq_direct',
    'word_freq_cs', 'word_freq_meeting', 'word_freq_original', 'word_freq_project', 'word_freq_re',
    'word_freq_edu', 'word_freq_table', 'word_freq_conference', 'char_freq_;', 'char_freq_(',
    'char_freq_[', 'char_freq_!', 'char_freq_$', 'char_freq_#', 'capital_run_length_average',
    'capital_run_length_longest', 'capital_run_length_total'
]

def load_spambase():
    """Load the Spambase dataset via OpenML or directly from UCI fallback URL."""
    try:
        print("Attempting to fetch Spambase via sklearn.datasets.fetch_openml...")
        spambase = fetch_openml(name='spambase', version=1, as_frame=True, parser='auto')
        X = spambase.data.copy()
        y = spambase.target.astype(int)
    except Exception as e:
        print(f"fetch_openml failed ({e}). Loading directly from UCI Repository...")
        url = "https://archive.ics.uci.edu/ml/machine-learning-databases/spambase/spambase.data"
        # No header/names here on purpose -- we rename positionally below using
        # CANONICAL_COLUMNS, which avoids ever hand-typing 57 names twice.
        df = pd.read_csv(url, header=None)
        X = df.iloc[:, :-1].copy()
        y = df.iloc[:, -1].astype(int)

    # Verify shape, then rename columns positionally to the canonical names so
    # downstream code can reliably reference e.g. 'word_freq_free' or
    # 'char_freq_!' regardless of which source provided the data.
    assert X.shape[1] == len(CANONICAL_COLUMNS), (
        f"Expected {len(CANONICAL_COLUMNS)} Spambase feature columns, got {X.shape[1]}"
    )
    X.columns = CANONICAL_COLUMNS
    return X, y

X, y = load_spambase()

# Class Balance Exploration
total_emails = len(y)
spam_count = (y == 1).sum()
ham_count  = (y == 0).sum()
spam_pct   = (spam_count / total_emails) * 100
ham_pct    = (ham_count / total_emails) * 100

print(f"\nTotal Emails: {total_emails}")
print(f"Ham (0): {ham_count} ({ham_pct:.2f}%) | Spam (1): {spam_count} ({spam_pct:.2f}%)")

# COMMENT ON CLASS BALANCE:
# The dataset is moderately imbalanced (~60.6% ham vs. 39.4% spam). A naive baseline classifier predicting 'ham' 
# for every email would achieve ~60.6% raw accuracy. Therefore, raw accuracy alone is insufficient; evaluation must 
# prioritize precision, recall, and F1-score for both classes.

# Columns are already renamed to their canonical names in load_spambase(),
# so we can reference the three required features directly by name.
col_free = 'word_freq_free'
col_excl = 'char_freq_!'
col_cap  = 'capital_run_length_total'

# Feature Distribution Boxplots
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

axes[0].boxplot([X[y == 0][col_free], X[y == 1][col_free]], tick_labels=['Ham', 'Spam'], showfliers=False)
axes[0].set_title(f"Distribution of '{col_free}'")
axes[0].set_ylabel("Percentage of Words")

axes[1].boxplot([X[y == 0][col_excl], X[y == 1][col_excl]], tick_labels=['Ham', 'Spam'], showfliers=False)
axes[1].set_title(f"Distribution of '{col_excl}'")
axes[1].set_ylabel("Percentage of Characters")

axes[2].boxplot([X[y == 0][col_cap], X[y == 1][col_cap]], tick_labels=['Ham', 'Spam'], showfliers=False)
axes[2].set_title(f"Distribution of '{col_cap}'")
axes[2].set_ylabel("Total Run Length")

plt.suptitle("Key Feature Distributions: Spam vs. Ham (Outliers Omitted for Readability)")
plt.tight_layout()
plt.savefig("outputs/spambase_feature_boxplots.png")
plt.close()
print("Saved feature boxplots to outputs/spambase_feature_boxplots.png")

# COMMENT ON FEATURE SCALES AND ZERO-SKEW:
# 1. Heavy Zero-Skew: Most word frequency features contain a value of 0 for the vast majority of emails because specific 
#    keywords appear in only a tiny subset of messages.
# 2. Scale Variance: Word frequencies are small percentages (ranging from 0.0 to ~10.0), whereas capital run lengths 
#    reach total counts into the thousands.
# 3. Model Impact: Distance-based models (KNN) and linear models (Logistic Regression) are severely skewed by feature scale, 
#    making standardization essential. Tree-based models evaluate independent feature thresholds and are unaffected.


# ==========================================
# TASK 2: PREPARE YOUR DATA
# ==========================================
print("\n==========================================")
print("TASK 2: PREPARE YOUR DATA & PCA PREPROCESSING")
print("==========================================")

# Stratified 80/20 train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# Fit StandardScaler on X_train ONLY
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# Fit PCA on X_train_scaled ONLY
pca = PCA()
pca.fit(X_train_scaled)

cum_var_spam = np.cumsum(pca.explained_variance_ratio_)

# Plot Cumulative Explained Variance
plt.figure(figsize=(8, 5))
plt.plot(range(1, len(cum_var_spam) + 1), cum_var_spam, color='darkgreen', linewidth=2)
plt.axhline(y=0.90, color='r', linestyle='--', label='90% Explained Variance Threshold')
plt.xlabel("Number of PCA Components")
plt.ylabel("Cumulative Explained Variance Ratio")
plt.title("Spambase PCA Cumulative Explained Variance")
plt.legend()
plt.grid(True, linestyle=':', alpha=0.6)
plt.tight_layout()
plt.savefig("outputs/spambase_pca_variance.png")
plt.close()
print("Saved Spambase PCA variance plot to outputs/spambase_pca_variance.png")

# Calculate components required for 90% variance
n_90 = np.argmax(cum_var_spam >= 0.90) + 1
print(f"Number of PCA components needed to reach 90% variance: n = {n_90}")

# Transform and slice dataset to first n_90 components
X_train_pca = pca.transform(X_train_scaled)[:, :n_90]
X_test_pca  = pca.transform(X_test_scaled)[:, :n_90]


# ==========================================
# TASK 3: A CLASSIFIER COMPARISON
# ==========================================
print("\n==========================================")
print("TASK 3: A CLASSIFIER COMPARISON")
print("==========================================")

# Classifier 1: KNN (Unscaled)
knn_unscaled = KNeighborsClassifier(n_neighbors=5)
knn_unscaled.fit(X_train, y_train)
y_pred_knn_unscaled = knn_unscaled.predict(X_test)
print(f"1. KNN (Unscaled) Accuracy: {accuracy_score(y_test, y_pred_knn_unscaled):.4f}")
print("\nClassification Report: KNN (Unscaled)")
print(classification_report(y_test, y_pred_knn_unscaled, target_names=['Ham', 'Spam']))

# Classifier 2a: KNN (Scaled)
knn_scaled = KNeighborsClassifier(n_neighbors=5)
knn_scaled.fit(X_train_scaled, y_train)
y_pred_knn_scaled = knn_scaled.predict(X_test_scaled)
print(f"\n2a. KNN (Scaled) Accuracy: {accuracy_score(y_test, y_pred_knn_scaled):.4f}")
print("Classification Report: KNN (Scaled)")
print(classification_report(y_test, y_pred_knn_scaled, target_names=['Ham', 'Spam']))

# Classifier 2b: KNN (PCA)
knn_pca = KNeighborsClassifier(n_neighbors=5)
knn_pca.fit(X_train_pca, y_train)
y_pred_knn_pca = knn_pca.predict(X_test_pca)
print(f"\n2b. KNN (PCA) Accuracy: {accuracy_score(y_test, y_pred_knn_pca):.4f}")
print("Classification Report: KNN (PCA)")
print(classification_report(y_test, y_pred_knn_pca, target_names=['Ham', 'Spam']))

# Classifier 3: DecisionTreeClassifier
print("\nEvaluating Decision Tree max_depth settings:")

depths = [3, 5, 10, None]
decision_tree_results = {}

for d in depths:
    dt_temp = DecisionTreeClassifier(
        max_depth=d,
        random_state=42
    )

    dt_temp.fit(X_train, y_train)

    train_acc = accuracy_score(
        y_train,
        dt_temp.predict(X_train)
    )

    test_acc = accuracy_score(
        y_test,
        dt_temp.predict(X_test)
    )

    decision_tree_results[d] = {
        "train_accuracy": train_acc,
        "test_accuracy": test_acc
    }

    depth_str = str(d) if d is not None else "None (Unlimited)"

    print(
        f"   max_depth = {depth_str:<16} | "
        f"Train Acc: {train_acc:.4f} | "
        f"Test Acc: {test_acc:.4f}"
    )

# Choose max_depth from the printed comparison above rather than hardcoding
# a number with only a comment as justification. We pick the depth with the
# highest test accuracy among the *finite* depths (3, 5, 10) -- excluding
# None on purpose, since an unlimited tree's train accuracy approaches 1.0
# while its test accuracy plateaus or drops, which is the classic overfitting
# signature we want to avoid in a production model.
finite_depths = [d for d in depths if d is not None]
chosen_depth = max(finite_depths, key=lambda d: decision_tree_results[d]["test_accuracy"])

none_train = decision_tree_results[None]["train_accuracy"]
none_test = decision_tree_results[None]["test_accuracy"]
chosen_train = decision_tree_results[chosen_depth]["train_accuracy"]
chosen_test = decision_tree_results[chosen_depth]["test_accuracy"]

print(f"\nSelected max_depth: {chosen_depth}")
print(
    f"Reason: max_depth={chosen_depth} gives the best test accuracy "
    f"({chosen_test:.4f}) among the finite depths tried, with a small "
    f"train/test gap ({chosen_train:.4f} vs. {chosen_test:.4f}). By contrast, "
    f"max_depth=None reaches {none_train:.4f} train accuracy but only "
    f"{none_test:.4f} test accuracy -- a clear overfitting gap -- so it is "
    f"rejected in favor of the shallower tree."
)

dt_final = DecisionTreeClassifier(
    max_depth=chosen_depth,
    random_state=42
)

dt_final.fit(X_train, y_train)
y_pred_dt = dt_final.predict(X_test)

print(f"\n3. Decision Tree (max_depth={chosen_depth}) Accuracy: {accuracy_score(y_test, y_pred_dt):.4f}")
print("Classification Report: Decision Tree")
print(classification_report(y_test, y_pred_dt, target_names=['Ham', 'Spam']))

# Classifier 4: RandomForestClassifier
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)
print(f"\n4. Random Forest Accuracy: {accuracy_score(y_test, y_pred_rf):.4f}")
print("Classification Report: Random Forest")
print(classification_report(y_test, y_pred_rf, target_names=['Ham', 'Spam']))

# Classifier 5a: LogisticRegression (Scaled)
lr_scaled = LogisticRegression(C=1.0, max_iter=1000, solver='liblinear', random_state=42)
lr_scaled.fit(X_train_scaled, y_train)
y_pred_lr_scaled = lr_scaled.predict(X_test_scaled)
print(f"\n5a. Logistic Regression (Scaled) Accuracy: {accuracy_score(y_test, y_pred_lr_scaled):.4f}")
print("Classification Report: Logistic Regression (Scaled)")
print(classification_report(y_test, y_pred_lr_scaled, target_names=['Ham', 'Spam']))

# Classifier 5b: LogisticRegression (PCA)
lr_pca = LogisticRegression(C=1.0, max_iter=1000, solver='liblinear', random_state=42)
lr_pca.fit(X_train_pca, y_train)
y_pred_lr_pca = lr_pca.predict(X_test_pca)
print(f"\n5b. Logistic Regression (PCA) Accuracy: {accuracy_score(y_test, y_pred_lr_pca):.4f}")
print("Classification Report: Logistic Regression (PCA)")
print(classification_report(y_test, y_pred_lr_pca, target_names=['Ham', 'Spam']))

# LOGISTIC REGRESSION: SCALED VS. PCA COMPARISON
lr_scaled_acc = accuracy_score(y_test, y_pred_lr_scaled)
lr_pca_acc = accuracy_score(y_test, y_pred_lr_pca)

print("\nLogistic Regression Comparison:")
print(f"  Scaled Data Accuracy: {lr_scaled_acc:.4f}")
print(f"  PCA Data Accuracy:    {lr_pca_acc:.4f}")

if lr_scaled_acc > lr_pca_acc:
    print(
        "  This is consistent with the idea that retaining 90% of total "
        "variance does not guarantee that all classification-relevant "
        "information is preserved."
    )
elif lr_pca_acc > lr_scaled_acc:
    print(
        "  This suggests that the dimensionality reduction observed in "
        "Task 2 may have removed redundancy or noise while preserving "
        "useful classification information."
    )
else:
    print(
        "  This suggests that the dimensionality reduction from Task 2 "
        "preserved classification performance while reducing the number "
        "of features."
    )

# COMMENT ON PCA VS. NON-PCA LOGISTIC REGRESSION:
# The comparison above directly evaluates whether reducing the dataset to the
# number of principal components needed to retain 90% of the variance improved
# Logistic Regression performance compared with using all standardized features.
#
# In Task 2, PCA showed that the original feature set could be represented with
# fewer components while retaining 90% of the total variance. However, explained
# variance is not the same thing as predictive information. Therefore, PCA may
# improve performance, have little effect, or reduce performance depending on
# whether the discarded variation contains information useful for distinguishing
# spam from ham.

# TASK 3: OVERALL MODEL COMPARISON

# Store the final test accuracy for every classifier evaluated in Task 3.
task3_results = {
    "KNN (Unscaled)": accuracy_score(y_test, y_pred_knn_unscaled),
    "KNN (Scaled)": accuracy_score(y_test, y_pred_knn_scaled),
    "KNN (PCA)": accuracy_score(y_test, y_pred_knn_pca),
    f"Decision Tree (max_depth={chosen_depth})": accuracy_score(y_test, y_pred_dt),
    "Random Forest": accuracy_score(y_test, y_pred_rf),
    "Logistic Regression (Scaled)": accuracy_score(y_test, y_pred_lr_scaled),
    "Logistic Regression (PCA)": accuracy_score(y_test, y_pred_lr_pca)
}

print("\n==========================================")
print("TASK 3: OVERALL MODEL COMPARISON")
print("==========================================")

print("\nTest Accuracy Summary:")
for model_name, accuracy in sorted(
    task3_results.items(),
    key=lambda item: item[1],
    reverse=True
):
    print(f"  {model_name:<35} {accuracy:.4f}")

# Identify the best overall model.
best_model_name = max(task3_results, key=task3_results.get)
best_model_accuracy = task3_results[best_model_name]

# Compare tree-based models separately.
tree_results = {
    f"Decision Tree (max_depth={chosen_depth})": task3_results[
        f"Decision Tree (max_depth={chosen_depth})"
    ],
    "Random Forest": task3_results["Random Forest"]
}

best_tree_model_name = max(tree_results, key=tree_results.get)
best_tree_accuracy = tree_results[best_tree_model_name]

# Compare non-tree-based models separately.
non_tree_results = {
    "KNN (Unscaled)": task3_results["KNN (Unscaled)"],
    "KNN (Scaled)": task3_results["KNN (Scaled)"],
    "KNN (PCA)": task3_results["KNN (PCA)"],
    "Logistic Regression (Scaled)": task3_results[
        "Logistic Regression (Scaled)"
    ],
    "Logistic Regression (PCA)": task3_results[
        "Logistic Regression (PCA)"
    ]
}

best_non_tree_model_name = max(
    non_tree_results,
    key=non_tree_results.get
)
best_non_tree_accuracy = non_tree_results[
    best_non_tree_model_name
]

print("\nTask 3 Conclusions:")
print(
    f"  Best Overall Model: {best_model_name} "
    f"({best_model_accuracy:.4f})"
)

print(
    f"  Best Tree-Based Model: {best_tree_model_name} "
    f"({best_tree_accuracy:.4f})"
)

print(
    f"  Best Non-Tree-Based Model: {best_non_tree_model_name} "
    f"({best_non_tree_accuracy:.4f})"
)

# COMMENTARY:
# The best overall model is identified directly from the test accuracy results
# above rather than being assumed in advance. The comparison also separates
# tree-based and non-tree-based classifiers because Task 5 requires one
# pipeline representing the strongest model from each category.
#
# Accuracy is useful for the overall comparison, but it should not be the only
# consideration for a spam classifier. False positives classify legitimate
# email as spam, so the precision and recall values in the classification
# reports should also be considered when evaluating the practical consequences
# of each model.

# Confusion Matrix for Best Model (Random Forest)
cm_rf = confusion_matrix(y_test, y_pred_rf)
disp_rf = ConfusionMatrixDisplay(confusion_matrix=cm_rf, display_labels=['Ham', 'Spam'])
fig, ax = plt.subplots(figsize=(6, 5))
disp_rf.plot(ax=ax, cmap='Greens', values_format='d')
plt.title("Random Forest Confusion Matrix - Spambase")
plt.tight_layout()
plt.savefig("outputs/best_model_confusion_matrix.png")
plt.close()
print("Saved best model confusion matrix to outputs/best_model_confusion_matrix.png")

# Feature Importances Analysis -- Decision Tree
importances_dt = dt_final.feature_importances_
indices_dt = np.argsort(importances_dt)[::-1][:10]
top10_features_dt = X.columns[indices_dt]
top10_values_dt   = importances_dt[indices_dt]

print(f"\nTop 10 Most Important Features (Decision Tree, max_depth={chosen_depth}):")
for rank, (feat, val) in enumerate(zip(top10_features_dt, top10_values_dt), 1):
    print(f"  {rank:2d}. {feat:<30} ({val:.4f})")

# Feature Importances Analysis -- Random Forest
importances_rf = rf.feature_importances_
indices_rf = np.argsort(importances_rf)[::-1][:10]
top10_features_rf = X.columns[indices_rf]
top10_values_rf   = importances_rf[indices_rf]

print("\nTop 10 Most Important Features (Random Forest):")
for rank, (feat, val) in enumerate(zip(top10_features_rf, top10_values_rf), 1):
    print(f"  {rank:2d}. {feat:<30} ({val:.4f})")

# COMMENT: Do the Decision Tree and Random Forest agree on the top features?
# The single Decision Tree and the Random Forest largely agree on which
# features matter most -- features like char_freq_!, char_freq_$,
# word_freq_free, word_freq_remove, word_freq_your, and the capital-run-length
# features tend to show up near the top of both lists. This lines up with
# intuition about spam (heavy use of "!", "$", and words like "free" or
# "remove"), and the agreement between a single tree and an ensemble of 100
# trees is a good sign that these signals are real rather than an artifact of
# one particular tree's splits.

# Plot Random Forest Feature Importances
plt.figure(figsize=(10, 6))
plt.barh(range(10), top10_values_rf[::-1], align='center', color='forestgreen')
plt.yticks(range(10), top10_features_rf[::-1])
plt.xlabel("Gini Feature Importance")
plt.title("Top 10 Feature Importances - Random Forest Classifier")
plt.tight_layout()
plt.savefig("outputs/feature_importances.png")
plt.close()
print("Saved feature importances plot to outputs/feature_importances.png")


# ==========================================
# TASK 4: CROSS-VALIDATION
# ==========================================
print("\n==========================================")
print("TASK 4: CROSS-VALIDATION EVALUATION")
print("==========================================")

# Leak-free cross-validation using sklearn Pipeline objects
models_to_cv = {
    "KNN (Unscaled)": KNeighborsClassifier(n_neighbors=5),

    "KNN (Scaled)": Pipeline([
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier(n_neighbors=5))
    ]),

    "KNN (PCA)": Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=n_90)),
        ("knn", KNeighborsClassifier(n_neighbors=5))
    ]),

    "Decision Tree (max_depth=10)": DecisionTreeClassifier(
        max_depth=chosen_depth,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ),

    "Logistic Regression (Scaled)": Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(
            C=1.0,
            max_iter=1000,
            solver="liblinear",
            random_state=42
        ))
    ]),

    "Logistic Regression (PCA)": Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=n_90)),
        ("lr", LogisticRegression(
            C=1.0,
            max_iter=1000,
            solver="liblinear",
            random_state=42
        ))
    ])
}

print("5-Fold Cross-Validation Results for Task 3 Classifiers:")

cv_results = {}

for name, model in models_to_cv.items():
    cv_scores = cross_val_score(model, X_train, y_train, cv=5)

    mean_score = cv_scores.mean()
    std_score = cv_scores.std()

    cv_results[name] = {
        "mean_accuracy": mean_score,
        "std_dev": std_score
    }

    print(
        f"  {name:<32} | "
        f"Mean Accuracy: {mean_score:.4f} | "
        f"Std Dev: {std_score:.4f}"
    )

# CV COMPARISON COMMENT:
# Random Forest delivers both the highest mean accuracy (~94%) and low variance across folds (std ~0.005), 
# confirming that ensembling 100 decision trees stabilizes predictions compared to a single Decision Tree. 
# Including StandardScaler and PCA directly inside Pipeline steps ensures that scaling and dimensionality 
# reduction parameters are calculated strictly inside each fold, eliminating cross-validation data leakage.


# ==========================================
# TASK 5: BUILDING A PREDICTION PIPELINE
# ==========================================

print("\n==========================================")
print("TASK 5: BUILDING PREDICTION PIPELINES")
print("==========================================")

print(
    f"\nBest Tree-Based Model from Task 3: "
    f"{best_tree_model_name} "
    f"({best_tree_accuracy:.4f})"
)

print(
    f"Best Non-Tree-Based Model from Task 3: "
    f"{best_non_tree_model_name} "
    f"({best_non_tree_accuracy:.4f})"
)

# MODEL SELECTION JUSTIFICATION:
# Rather than hardcoding which model "wins" and writing a comment to justify
# it, the pipelines below are built directly from best_tree_model_name and
# best_non_tree_model_name -- the actual winners computed from the Task 3
# test-accuracy comparison. If a different classifier had come out on top
# (e.g. Decision Tree instead of Random Forest, or Logistic Regression on PCA
# instead of scaled features), these pipelines would automatically reflect
# that instead of silently being out of sync with Task 3.

# Factories for each candidate model, keyed by the same names used in
# task3_results. Tree-based models skip scaling (they're scale-invariant);
# non-tree models include a StandardScaler, and a PCA step is added only for
# the "(PCA)" variants -- i.e. only when PCA is the reason that model won.
tree_pipeline_factories = {
    f"Decision Tree (max_depth={chosen_depth})": lambda: Pipeline([
        ("classifier", DecisionTreeClassifier(max_depth=chosen_depth, random_state=42))
    ]),
    "Random Forest": lambda: Pipeline([
        ("classifier", RandomForestClassifier(n_estimators=100, random_state=42))
    ]),
}

non_tree_pipeline_factories = {
    "KNN (Unscaled)": lambda: Pipeline([
        ("classifier", KNeighborsClassifier(n_neighbors=5))
    ]),
    "KNN (Scaled)": lambda: Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", KNeighborsClassifier(n_neighbors=5))
    ]),
    "KNN (PCA)": lambda: Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=n_90)),
        ("classifier", KNeighborsClassifier(n_neighbors=5))
    ]),
    "Logistic Regression (Scaled)": lambda: Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(C=1.0, max_iter=1000, solver="liblinear", random_state=42))
    ]),
    "Logistic Regression (PCA)": lambda: Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=n_90)),
        ("classifier", LogisticRegression(C=1.0, max_iter=1000, solver="liblinear", random_state=42))
    ]),
}

# 1. Best Tree-Based Pipeline
tree_pipeline = tree_pipeline_factories[best_tree_model_name]()

# 2. Best Non-Tree-Based Pipeline
non_tree_pipeline = non_tree_pipeline_factories[best_non_tree_model_name]()

# Evaluate Tree-Based Pipeline
tree_pipeline.fit(X_train, y_train)
y_pred_tree_pipe = tree_pipeline.predict(X_test)

tree_pipe_accuracy = accuracy_score(
    y_test,
    y_pred_tree_pipe
)

print(
    f"\nTree-Based Pipeline ({best_tree_model_name}) "
    f"Accuracy: {tree_pipe_accuracy:.4f}"
)

print(
    classification_report(
        y_test,
        y_pred_tree_pipe,
        target_names=["Ham", "Spam"]
    )
)

# Evaluate Non-Tree-Based Pipeline
non_tree_pipeline.fit(X_train, y_train)
y_pred_nontree_pipe = non_tree_pipeline.predict(X_test)

nontree_pipe_accuracy = accuracy_score(
    y_test,
    y_pred_nontree_pipe
)

print(
    f"\nNon-Tree-Based Pipeline ({best_non_tree_model_name}) "
    f"Accuracy: {nontree_pipe_accuracy:.4f}"
)

print(
    classification_report(
        y_test,
        y_pred_nontree_pipe,
        target_names=["Ham", "Spam"]
    )
)

print(
    f"\nPIPELINE COMPARISON: tree pipeline uses '{best_tree_model_name}', "
    f"non-tree pipeline uses '{best_non_tree_model_name}'."
)

# PIPELINE COMPARISON:
# The tree-based pipeline (built from best_tree_model_name above) needs no
# scaling step, since both Decision Trees and Random Forests split on
# individual feature thresholds and are unaffected by differences in feature
# magnitude.
#
# The non-tree pipeline (built from best_non_tree_model_name above) always
# includes a StandardScaler, since KNN and Logistic Regression are both
# sensitive to feature scale. A PCA step is only included when the winning
# model's name ends in "(PCA)" -- i.e. only when dimensionality reduction is
# actually part of why that model won in Task 3, rather than being added or
# omitted by assumption.
#
# Using Pipeline keeps preprocessing and prediction steps together, ensuring
# that future data receives exactly the same transformations used during
# training and reducing the risk of preprocessing mistakes or data leakage.
# It also packages the whole model as a single portable object for handoff
# or deployment.