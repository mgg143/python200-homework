# ==============================================================================
# warmup_02.py - Foundational Machine Learning & Regression Exercises
# ==============================================================================
#
# (This code and the comments were generated with the help of Google Gemini 3.5 Flash around 7/13/26. It was instructed
# to provide beginner-friendly explanations and include comments in the code, so that this file could be used as a learning 
# resource for students new to Python and data science. ChatGPT was then used to make the comments a little more beginner-friendly and to 
# add some additional context on 7/24/26.)
#
# This script covers core patterns in scikit-learn (create -> fit -> predict),
# matrix shapes, K-Means clustering, and multi-variable linear regression.
#
# It also introduces some of the basic ideas you'll use throughout this course.
# You'll learn how to:
#
# • Build simple machine learning models with scikit-learn
# • Make predictions using linear regression
# • Group similar data using K-Means clustering
# • Split data into training and testing sets
# • Visualize data with graphs
#
# The comments throughout this file are written for beginners. They explain
# both what the code is doing and why we are doing it.
#
# ==============================================================================

import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.model_selection import train_test_split

# --- Environment Safety Management ---
# Create an "outputs" folder if it doesn't already exist.
#
# Later in this program we'll save several graphs as image files.
# If the folder doesn't exist, Python would raise an error.
# This check makes sure the program can always save those files successfully.

if not os.path.exists("outputs"):
    os.makedirs("outputs")

# ==============================================================================
# SECTION 1: The scikit-learn API
# ==============================================================================
# Most machine learning models in scikit-learn follow the same basic workflow:
#
#   1. Create the model.
#   2. Fit (train) the model using data.
#   3. Use the trained model to make predictions.
#
# Once you learn this pattern, you'll notice that many different machine
# learning algorithms work in almost exactly the same way.
# ==============================================================================

print("=" * 80)
print("SECTION 1: THE SCIKIT-LEARN API")
print("=" * 80)

# --- scikit-learn Question 1 ---
# ------------------------------------------------------------------------------
# In this example, we want the computer to learn the relationship between
# years of work experience and annual salary.
#
# After learning from the examples we provide, the model will estimate the
# salary for someone with 4 years of experience and someone with 8 years.
# ------------------------------------------------------------------------------
print("\n--- Q1: Core Create -> Fit -> Predict Workflow ---")

# Step 1:
# Create our training data.
#
# The "years" array is our input (also called a feature).
# Each row represents one employee.
#
# We use .reshape(-1, 1) because scikit-learn expects the feature data to
# be arranged as a table with rows and columns, even when there is only one
# column of information.
years = np.array([1, 2, 3, 5, 7, 10]).reshape(-1, 1)  # Reshaped to 2D matrix

# The "salary" array contains the correct answers that match each employee.
# These are the values the model will learn to predict.
salary = np.array([45000, 50000, 60000, 75000, 90000, 120000])  # 1D Target array

# Step 2:
# Create an empty Linear Regression model.
#
# At this point the model has not learned anything yet.
model_simple = LinearRegression()

# Step 3:
# Train ("fit") the model using our known examples.
#
# During this step, the model calculates the line that best fits the data.
model_simple.fit(years, salary)

# Step 4:
# Create two new examples that the model has never seen before.
#
# We'll ask the model to estimate the salaries for these employees.
test_years = np.array([4, 8]).reshape(-1, 1)

# Ask the trained model to make predictions.
predictions = model_simple.predict(test_years)

# Step 5:
# Display what the model learned.
#
# The slope tells us how much salary changes for each additional year
# of experience.
#
# The intercept is where the regression line crosses the y-axis.
#
# Finally, we print the predicted salaries.

print(f"Calculated Model Slope (Beta 1 Coefficient): {model_simple.coef_[0]:.2f}")
print(f"Calculated Model Intercept (Beta 0 Constant): ${model_simple.intercept_:.2f}")
print(f"Predicted Annual Salary for 4 Years Experience: ${predictions[0]:.2f}")
print(f"Predicted Annual Salary for 8 Years Experience: ${predictions[1]:.2f}")


# --- scikit-learn Question 2 ---
# ------------------------------------------------------------------------------
# This question demonstrates why scikit-learn wants feature data to be stored
# as a two-dimensional table instead of a simple one-dimensional list.
# ------------------------------------------------------------------------------
print("\n--- Q2: Array Dimensionality Inspections ---")

x_1d = np.array([10, 20, 30, 40, 50])

# The shape tells us how many dimensions the array has.
# A one-dimensional array only stores a single list of values.
print(f"Original 1D Feature Array Shape Vector: {x_1d.shape}")

# Convert the array into a table with one column.
#
# The "-1" tells NumPy to automatically figure out how many rows are needed.
# The "1" tells NumPy that we want exactly one column.
x_2d = x_1d.reshape(-1, 1)

print(f"Transformed 2D Feature Matrix Shape:     {x_2d.shape}")


# Why does scikit-learn require a 2D array?
#
# Machine learning models are designed to work with many features at once.
#
# Think of each row as one person (or one observation), and each column as
# one characteristic about that person, such as age, income, or education.
#
# Even if you only have one feature today, using a 2D format keeps the data
# organized in a consistent way that also works for larger datasets later.

# --- scikit-learn Question 3 ---
# -----------------------------------------------------------------------------
# K-Means clustering is different from linear regression.
#
# Linear regression learns how to predict a number (such as salary or cost).
#
# K-Means does something different—it looks for groups of similar data points
# without being told what those groups are ahead of time.
#
# Imagine dropping 120 identical marbles onto a table. They naturally form three piles. 
# Without anyone telling the computer where the piles are, K-Means #tries to discover the three 
# groups simply by looking at which marbles are close to one another.
# ------------------------------------------------------------------------------
print("\n--- Q3: Unsupervised K-Means Clustering Workflow ---")

# Step 1:
# Create a practice dataset.
#
# "make_blobs()" generates random points that naturally form several groups.
#
# We are asking it to create:
# • 120 total points
# • 3 natural clusters
# • A little random variation so the data looks realistic
#
# This gives us a dataset that's perfect for practicing clustering.
X_clusters, _ = make_blobs(n_samples=120, centers=3, cluster_std=0.8, random_state=7)

# Step 2:
# Create a K-Means model.
#
# We tell the algorithm to look for exactly three clusters.
#
# "random_state" ensures that we get the same result every time we run the
# program, making our work reproducible.
kmeans = KMeans(n_clusters=3, random_state=42)

# Step 3:
# Train the clustering model and immediately assign every point to one of the
# discovered clusters.
#
# Unlike linear regression, there are no "correct answers" provided.
# K-Means simply looks at where the points are located and groups nearby points
# together.
cluster_labels = kmeans.fit_predict(X_clusters)

# Step 4:
# Display what the algorithm discovered.
#
# The cluster centers represent the "middle" of each group of points.
#
# np.bincount() counts how many points were assigned to each cluster so we can
# see whether the groups are roughly the same size.
print("Discovered Geometric Cluster Centers Matrix Coordinates:")
print(kmeans.cluster_centers_)
print(f"Data Distribution Count Across Discovered Segments: {np.bincount(cluster_labels)}")

# Step 5:
# Draw a picture of the results.
#
# Each point is colored according to the cluster that K-Means assigned it to.
#
# The large black X marks the center of each discovered cluster.
#
# Visualizations like this help us quickly see whether the algorithm grouped
# the data the way we expected.
plt.figure(figsize=(8, 6))
plt.scatter(X_clusters[:, 0], X_clusters[:, 1], c=cluster_labels, cmap="viridis", s=40, alpha=0.8, label="Classified Nodes")
plt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1], color="black", marker="X", s=200, label="Cluster Centroids")
plt.title("K-Means Synthetic Cluster Analysis Mapping", fontsize=12, fontweight="bold")
plt.xlabel("Coordinate Axis X Feature 1")
plt.ylabel("Coordinate Axis Y Feature 2")
plt.legend(loc="upper left")
plt.grid(True, linestyle="--", alpha=0.4)
plt.savefig("outputs/kmeans_clusters.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved visualization file to: outputs/kmeans_clusters.png")


# ==============================================================================
# SECTION 2: Linear Regression Deep-Dive
# ==============================================================================
#
# In this section we'll build several linear regression models.
#
# We'll begin with a simple model that uses only one feature (age) to predict
# medical costs.
#
# Then we'll improve the model by giving it additional information—in this case,
# whether the patient is a smoker.
#
# Along the way we'll learn how to:
#
# • Split data into training and testing sets
# • Measure prediction accuracy
# • Interpret regression coefficients
# • Compare simple and more complex models
# ==============================================================================

print("\n" + "=" * 80)
print("SECTION 2: LINEAR REGRESSION PROJECTS")
print("=" * 80)

# --- Synthetic Data Preparation Block ---
# ------------------------------------------------------------------------------
# Create a practice dataset.
#
# Instead of collecting real medical records, we'll generate realistic-looking
# data using NumPy.
#
# Every patient has:
#
# • an age
# • a smoker flag (0 = non-smoker, 1 = smoker)
# • a yearly medical cost
#
# The medical cost is influenced by both age and smoking status, plus a little
# random variation ("noise") so the data resembles the real world more closely.
# ------------------------------------------------------------------------------
np.random.seed(42)
num_patients = 100
age = np.random.randint(20, 65, num_patients).astype(float)
smoker = np.random.randint(0, 2, num_patients).astype(float)
# Generate baseline cost targets containing Gaussian noise distribution variances
cost = 200 * age + 15000 * smoker + np.random.normal(0, 3000, num_patients)


# --- Linear Regression Question 1 ---
#
# Before building a machine learning model, it's always a good idea to look at
# the data first.
#
# A scatter plot lets us see whether any obvious patterns exist.
#
# Here we'll plot:
#
# x-axis  → Age
# y-axis  → Medical Cost
#
# The points are colored by smoker status so we can see whether smokers and
# non-smokers behave differently.
# ------------------------------------------------------------------------------
print("\n--- Q1: Visual Exploratory Cost Diagnostics ---")

plt.figure(figsize=(8, 6))
plt.scatter(age, cost, c=smoker, cmap="coolwarm", s=50, alpha=0.85, edgecolors="k")
plt.title("Medical Annual Cost Matrix Profile vs. Patient Age Groupings", fontsize=12, fontweight="bold")
plt.xlabel("Patient Monitored Age (Years)")
plt.ylabel("Annual Insurance Premium Cost ($)")
cbar = plt.colorbar(ticks=[0, 1])
cbar.set_ticklabels(["Non-Smoker (0)", "Smoker (1)"])
plt.grid(True, linestyle="--", alpha=0.5)
plt.savefig("outputs/cost_vs_age.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved visualization file to: outputs/cost_vs_age.png")

# What do we notice?
#
# The graph shows two clear groups of points.
#
# Both groups trend upward as age increases, meaning older patients generally
# have higher medical costs.
#
# However, the smoker group sits much higher than the non-smoker group.
#
# This suggests that smoking has a very large effect on medical costs and will
# probably be an important feature for our regression model.


# --- Linear Regression Question 2 ---
#
# Before we build a machine learning model, we need to divide our data into
# two groups:
#
#   • Training data - used to teach the model.
#   • Testing data  - used to see how well the model performs on new data.
#
# Why not train and test on the same data?
#
# Imagine studying for a test by memorizing the answer key. You might get a
# perfect score on the practice questions, but that doesn't prove you'll do
# well on new questions you've never seen before.
#
# Machine learning works the same way. We want to know whether the model can
# make accurate predictions for data it has never seen before.
#
# We'll use 80% of the data for training and the remaining 20% for testing.
# ------------------------------------------------------------------------------
print("\n--- Q2: Single-Feature Evaluation Splitting Step ---")

X_age_2d = age.reshape(-1, 1)
X_train_age, X_test_age, y_train_age, y_test_age = train_test_split(
    X_age_2d, cost, test_size=0.20, random_state=42
)

print(f"Training Feature Matrix Array Shape (X_train): {X_train_age.shape}")
print(f"Testing Feature Matrix Array Shape  (X_test):  {X_test_age.shape}")
print(f"Training Target Profile Length      (y_train): {y_train_age.shape}")
print(f"Testing Target Profile Length       (y_test):  {y_test_age.shape}")


# --- Linear Regression Question 3 ---
# Now we'll build our first regression model using only one feature:
#
#     Age
#
# The model will try to predict a person's yearly medical cost using age alone.
#
# After training the model, we'll evaluate how well it performs using two
# common measurements:
#
# RMSE (Root Mean Squared Error)
# --------------------------------
# RMSE tells us, on average, how far our predictions are from the real values.
#
# Example:
#
# If RMSE = $3,000
#
# then the model is usually off by about $3,000.
#
# Smaller RMSE values mean better predictions.
#
#
# R² (R-squared)
# --------------------------------
# R² measures how much of the variation in the data is explained by the model.
#
# It ranges roughly from 0 to 1.
#
#     R² ≈ 0.0   → The model explains almost nothing.
#
#     R² ≈ 0.5   → The model explains about half of the variation.
#
#     R² ≈ 1.0   → The model explains the data extremely well.
#
# Together, RMSE and R² help us judge whether our model is useful.
# ------------------------------------------------------------------------------
print("\n--- Q3: Isolated Single-Feature Model Evaluation ---")

model_age_only = LinearRegression()
model_age_only.fit(X_train_age, y_train_age)

y_pred_age = model_age_only.predict(X_test_age)
rmse_age = np.sqrt(np.mean((y_pred_age - y_test_age) ** 2))
r2_age = model_age_only.score(X_test_age, y_test_age)

print(f"Single-Feature Slope (Age Coefficient Value):   {model_age_only.coef_[0]:.3f}")
print(f"Single-Feature Line Y-Intercept Intersection:    ${model_age_only.intercept_:.2f}")
print(f"Single-Feature Root Mean Squared Error (RMSE):  ${rmse_age:.2f}")
print(f"Single-Feature Test Variance Score (R-Squared): {r2_age:.4f}")

# What does the slope mean?
#
# The slope tells us how much the predicted medical cost changes when age
# increases by one year.
#
# For example, if the slope is about $267, the model predicts that each
# additional year of age increases annual medical costs by about $267.
#
# Notice that this model only knows a person's age.
#
# It does NOT know whether the person smokes.
#
# Since smokers generally have much higher medical costs, the model is trying
# to fit one line through two different groups of patients.
#
# Because it is missing important information, we expect its predictions to be
# less accurate than they could be.


# --- Linear Regression Question 4 ---
#
# So far our model has only used one feature:
#
#     Age
#
# But we know from the scatter plot that smoking has a huge impact on medical
# costs.
#
# This time we'll give the model TWO pieces of information:
#
#     • Age
#     • Smoker status
#
# The model should now be able to make much better predictions because it has
# more information to work with.
# ------------------------------------------------------------------------------
print("\n--- Q4: Multi-Variable Integrated Model Expansion ---")

# Step 1:
# Combine the two feature arrays into one table.
#
# Each row represents one patient.
#
# Column 1 = Age
# Column 2 = Smoker (0 or 1)
X_full = np.column_stack([age, smoker])

# Step 2: 
# Split the new two-feature dataset into training and testing sets,
# just as we did before.
X_train_f, X_test_f, y_train_f, y_test_f = train_test_split(
    X_full, cost, test_size=0.20, random_state=42
)

# Step 3:
# Create and train another Linear Regression model.
#
# The only difference is that this model now uses TWO features instead of one.
model_full = LinearRegression()
model_full.fit(X_train_f, y_train_f)

# Step 4:
# Measure how well the new model performs.
#
# We'll compare this R² score with the previous model to see whether adding
# smoker status improved the predictions.

r2_full = model_full.score(X_test_f, y_test_f)
print(f"Multi-Variable Test Variance Score (R-Squared): {r2_full:.4f}")
print(f"Isolated Age Slope Factor Component:            {model_full.coef_[0]:+.3f}")
print(f"Isolated Smoker Slope Factor Component:         {model_full.coef_[1]:+.3f}")

# # What do these coefficients tell us?
#
# The age coefficient tells us how medical costs change as a person gets older,
# assuming smoker status stays the same.
#
# The smoker coefficient tells us how much extra medical cost is associated
# with being a smoker, assuming the two patients are the same age.
#
# If adding smoker status greatly improves the R² score, that tells us smoking
# is an important predictor and should definitely be included in the model.
#
# In terms of our results:
# Adding the smoker flag dramatically boosted the R² score from ~0.10 to a near-perfect 
# 0.96. This proves that smoker status is critical for explaining medical costs. 
# In practical terms, the smoker coefficient (~15,417) tells us that if you take 
# two patients of the exact same age, the smoker is expected to cost roughly $15,417 
# more per year than the non-smoker.


# --- Linear Regression Question 5 ---
# ------------------------------------------------------------------------------
# Question 5
#
# One of the best ways to evaluate a regression model is with a
# Predicted vs. Actual graph.
#
# Each point represents one patient from the test set.
#
#     x-axis = Predicted medical cost
#     y-axis = Actual medical cost
#
# If the model were perfect, every point would fall exactly on the diagonal
# line because every prediction would match the true value.
#
# The farther a point is from the diagonal, the larger the prediction error.
# ------------------------------------------------------------------------------
print("\n--- Q5: Residual Error Alignment Visualization Step ---")

y_pred_test_full = model_full.predict(X_test_f)

plt.figure(figsize=(7, 7))
plt.scatter(y_pred_test_full, y_test_f, color="purple", s=60, alpha=0.75, edgecolors="k", label="Test Evaluations")

# Find the smallest and largest medical costs so we can draw a diagonal
# "perfect prediction" reference line across the graph.
ideal_axis_bounds = [min(cost), max(cost)]
plt.plot(ideal_axis_bounds, ideal_axis_bounds, color="red", linestyle="--", linewidth=2, label="Perfect Model Line")

plt.title("Multi-Variable Model: Predicted Value Metrics vs. Actual Cost Outputs", fontsize=11, fontweight="bold")
plt.xlabel("Machine Learning Target Predictions Vector ($)")
plt.ylabel("Verified Ground-Truth System Values ($)")
plt.legend(loc="upper left")
plt.grid(True, linestyle=":", alpha=0.6)
plt.savefig("outputs/predicted_vs_actual.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved visualization file to: outputs/predicted_vs_actual.png")

# DIAGNOSTIC INTERPRETATION COMMENTARY:
# How do we read this graph?
#
# A point ABOVE the diagonal means:
#
#     Actual cost > Predicted cost
#
# In other words, the model predicted a value that was too low.
# The model underestimated the patient's medical cost.
#
# A point BELOW the diagonal means:
#
#     Predicted cost > Actual cost
#
# In this case, the model predicted a value that was too high.
# The model overestimated the patient's medical cost.
#
# The closer the points cluster around the diagonal, the more accurate the
# model's predictions are overall.