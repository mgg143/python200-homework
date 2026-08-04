# ==============================================================================
# project_02.py - Predicting Student Math Performance
# ==============================================================================
#
# In this project we'll build several machine learning models that predict a
# student's final math grade (G3).
#
# We'll start by exploring the dataset and cleaning it.
#
# Then we'll build a simple regression model, improve it by adding more
# features, and evaluate how well it predicts student performance.
#
# Throughout the project, the comments explain not only what the code is doing,
# but also why each step is important.
#
# (This code and these comments were created with the help of Google Gemini
# 3.5 Flash around 7/13/26. The AI was instructed to produce beginner-friendly explanations
# that could be used as a learning resource for students new to Python and
# machine learning. ChatGPT was then used to make the comments less technical and more accessible around 7/24/26.)
# ==============================================================================

# ------------------------------------------------------------------------------
# Before writing any code, the assignment asks us to open the CSV file in a
# plain text editor.
#
# Doing this lets us see how the file is organized.
#
# We notice three important things:
#
# 1. The values are separated by semicolons (;) instead of commas.
#
# 2. Text values are surrounded by quotation marks, while numbers are not.
#
# 3. The grade columns (G1, G2, and G3) appear near the end of each row.
#
# Because the file uses semicolons instead of commas, we must tell pandas to
# use:
#
#     sep=";"
#
# when we call pd.read_csv().
# ------------------------------------------------------------------------------

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

# Create the "outputs" folder if it doesn't already exist.
#
# We'll save several graphs during this project.
# Creating the folder ahead of time prevents errors when Python tries to save
# those image files.
if not os.path.exists("outputs"):
    os.makedirs("outputs")

# ==============================================================================
# TASK 1: Load and Explore the Dataset
# ==============================================================================
#
# Before building a machine learning model, it's important to understand the
# data we're working with.
#
# In this section we'll:
#
# • Load the dataset.
# • Look at the first few rows.
# • Check the data types.
# • Visualize the distribution of the final grades.
# ==============================================================================
print("=" * 80)
print("TASK 1: DATASET INGESTION & STRUCTURAL AUDITING")
print("=" * 80)

# Load the dataset.
#
# Because the file uses semicolons instead of commas, we include sep=";" so
# pandas knows how to separate each column correctly.
df_raw = pd.read_csv("student_performance_math.csv", sep=";")

print(f"Loaded Raw Source Matrix Dimensions: {df_raw.shape[0]} Rows x {df_raw.shape[1]} Columns\n")
print("--- First 5 Dataset Records Preview ---")
print(df_raw.head())
print("\n--- Internal Storage Data Type Specifications ---")
print(df_raw.dtypes)

# Draw a histogram showing how the final grades (G3) are distributed.
#
# A histogram helps us see whether most students earned similar grades or
# whether the grades are spread out across many different values.
#
# We should also notice that some students received a grade of 0.
# Those students will become important during the data cleaning step.
plt.figure(figsize=(8, 5))
plt.hist(df_raw["G3"], bins=21, range=(0, 20), color="skyblue", edgecolor="black", rwidth=0.85)
plt.title("Distribution of Final Math Grades (G3) - Raw Dataset", fontsize=12, fontweight="bold")
plt.xlabel("Final Academic Achievement Grade Value Scale (0 - 20)")
plt.ylabel("Registered Student Frequency Population Count")
plt.xticks(range(0, 21))
plt.grid(axis="y", linestyle="--", alpha=0.5)
plt.savefig("outputs/g3_distribution.png", dpi=150, bbox_inches="tight")
plt.close()
print("\nSaved histogram asset tracking to: outputs/g3_distribution.png")


# ==============================================================================
# TASK 2: Preprocess the Data
# ==============================================================================
print("\n" + "=" * 80)
print("TASK 2: PREPROCESSING DATA & ANOMALY FILTERING")
print("=" * 80)

# Why are we removing students with G3 = 0?
#
# According to the assignment, a final grade of 0 usually does not mean the
# student failed the exam.
#
# Instead, it usually means the student did not take the final exam at all.
#
# If we leave these rows in the dataset, the model might incorrectly learn that
# background characteristics (such as study habits or absences) directly cause
# a student's grade to become zero.
#
# Removing these rows allows the model to focus only on students who actually
# completed the final exam.

df_clean = df_raw[df_raw["G3"] > 0].copy()
print(f"Dataset Row Inventory Count Prior to Clean: {df_raw.shape[0]}")
print(f"Dataset Row Inventory Count After Filtering: {df_clean.shape[0]}")
print(f"Successfully Pruned {df_raw.shape[0] - df_clean.shape[0]} Absentee Zero-Score Rows.")

# Machine learning models work with numbers, not words.
#
# These columns currently contain "yes" and "no".
#
# We'll convert them into:
#
#     yes → 1
#     no  → 0
#
# so the regression model can use them.
binary_yes_no_cols = ["schoolsup", "internet", "higher", "activities"]
for col in binary_yes_no_cols:
    df_clean[col] = df_clean[col].map({"yes": 1, "no": 0})

# Do the same conversion for the student's sex.
#
# We'll use:
#
#     F → 0
#     M → 1
#
# The numbers are simply labels for the model.
# They do not imply that one category is "better" than the other.
df_clean["sex"] = df_clean["sex"].map({"F": 0, "M": 1})

# Calculate the correlation between absences and the final grade.
#
# We'll calculate it twice:
#
# • once using the original dataset
# • once after removing the G3 = 0 rows
#
# Comparing these two values helps us understand how those missing-exam
# students affect the overall relationship.
corr_raw = df_raw["absences"].corr(df_raw["G3"])
corr_clean = df_clean["absences"].corr(df_clean["G3"])
print(f"\nPearson Correlation (Absences vs G3) - Unfiltered Raw Data: {corr_raw:+.4f}")
print(f"Pearson Correlation (Absences vs G3) - Clean Filtered Data:   {corr_clean:+.4f}")

# What changed?
#
# Before filtering, the correlation is very weak. (-0.05)
#
# That's because students who skipped the final exam received a G3 of 0, even
# though many of them did not necessarily have extremely high absence counts.
#
# Mixing those students together with everyone else hides the real trend.
#
# After removing them, we can see a clearer negative relationship: 
#
# Students who miss more classes generally earn lower final grades.
# (Correlation = -0.21)


# ==============================================================================
# TASK 3: Exploratory Data Analysis (EDA)
# ==============================================================================
#
# Now that our data has been cleaned, it's time to explore it.
#
# Exploratory Data Analysis (often shortened to EDA) is the process of looking
# for patterns before building a machine learning model.
#
# We want to answer questions like:
#
# • Which features seem most related to the final grade?
# • Which features appear to have very little effect?
# • Are there any surprising relationships?
#
# Understanding the data first helps us build better models later.
# ==============================================================================
print("\n" + "=" * 80)
print("TASK 3: EXPLORATORY DATA METRICS ANALYSIS (EDA)")
print("=" * 80)

# Correlation can only be calculated using numbers.
#
# Some columns still contain text values, so we'll temporarily select only the
# numeric columns before calculating the correlations.
numeric_df = df_clean.select_dtypes(include=[np.number])
g3_correlations = numeric_df.corr()["G3"].drop("G3").sort_values()

print("Calculated Pearson Feature Inter-Correlations Relative to Target G3 Metric:")
for feature_name, correlation_metric in g3_correlations.items():
    print(f"  {feature_name:12s}: {correlation_metric:+.4f}")

# --------------------------------------------------------------------------
# Visualization 1
#
# Earlier we found that "failures" has one of the strongest relationships with
# the final grade.
#
# This bar chart shows the average final grade for students who had:
#
# • 0 previous failures
# • 1 previous failure
# • 2 previous failures
# • 3 previous failures
#
# Looking at averages makes the overall trend easier to see.
# --------------------------------------------------------------------------
plt.figure(figsize=(7, 5))
mean_g3_by_fail = df_clean.groupby("failures")["G3"].mean()
plt.bar(mean_g3_by_fail.index, mean_g3_by_fail.values, color="salmon", edgecolor="black", width=0.5)
plt.title("Impact Analysis: Historical Failures vs. Average Final Math Grade", fontsize=11, fontweight="bold")
plt.xlabel("Count of Prior Class Failures (0 - 3 Range)")
plt.ylabel("Average Resulting Final Grade Out (G3)")
plt.xticks(mean_g3_by_fail.index)
plt.grid(axis="y", linestyle=":", alpha=0.6)
plt.savefig("outputs/eda_failures_vs_g3.png", dpi=150, bbox_inches="tight")
plt.close()

# What do we notice?
#
# Students with no previous failures earn the highest average grades.
#
# As the number of previous failures increases, the average final grade
# steadily decreases.
#
# This supports the correlation we calculated earlier and suggests that
# previous failures are an important predictor of future performance.

# --------------------------------------------------------------------------
# Visualization 2
#
# This box plot lets us compare the distribution of final grades for different
# amounts of weekly study time.
#
# Unlike a bar chart, a box plot shows:
#
# • the middle of the data
# • how spread out the grades are
# • unusually high or low values (outliers)
#
# This gives us a better picture of how study habits relate to performance.
# --------------------------------------------------------------------------

plt.figure(figsize=(7, 5))
box_data = [df_clean[df_clean["studytime"] == i]["G3"] for i in range(1, 5)]
plt.boxplot(box_data, patch_artist=True, boxprops=dict(facecolor="lightgreen", color="black"))
plt.title("Impact Analysis: Weekly Study Hours vs. Final Grade Distribution", fontsize=11, fontweight="bold")
plt.xlabel("Study Time Cohort (1: <2 hrs, 2: 2-5 hrs, 3: 5-10 hrs, 4: >10 hrs)")
plt.ylabel("Final Grade Score Spectrum (G3)")
plt.xticks(range(1, 5), ["<2 hrs", "2-5 hrs", "5-10 hrs", ">10 hrs"])
plt.grid(axis="y", linestyle=":", alpha=0.6)
plt.savefig("outputs/eda_studytime_vs_g3.png", dpi=150, bbox_inches="tight")
plt.close()

print("\nSaved custom exploratory analysis visual graphs into the 'outputs/' folder.")

# What do we notice?
#
# Students who study more generally tend to earn higher grades.
#
# However, there is still a lot of overlap between the groups.
#
# This tells us that study time matters, but it is only one factor among many
# that influence a student's final grade.


# ==============================================================================
# TASK 4: Build a Baseline Model
# ==============================================================================
#
# A baseline model is our starting point.
#
# Instead of using lots of information, we'll begin with only one feature:
#
#     failures
#
# This gives us something to compare against later.
#
# If adding more features improves the model, we'll be able to measure exactly
# how much improvement they provide.
# ==============================================================================

# --------------------------------------------------------------------------
# What is a "feature"?
#
# A feature is simply a piece of information (an input variable) that the
# model uses to make predictions.
#
# Think of a feature as a clue the model can use when making a decision.
#
# Examples from this project include:
#
# • failures (number of previous class failures)
# • studytime (weekly study time)
# • absences (number of missed classes)
# • sex
#
# Our goal is to choose features that help the model make accurate predictions.
# --------------------------------------------------------------------------

print("\n" + "=" * 80)
print("TASK 4: BASELINE ISOLATED MODEL DEVELOPMENT")
print("=" * 80)

# Choose our data.
#
# X contains the feature(s) used to make predictions.
#
# y contains the correct answers that we're trying to predict.

X_baseline = df_clean[["failures"]].values
y_target = df_clean["G3"].values

# Split the data into training and testing sets.
#
# The model learns from the training data.
#
# The testing data is kept separate so we can measure how well the model
# predicts students it has never seen before.

X_train_b, X_test_b, y_train_b, y_test_b = train_test_split(
    X_baseline, y_target, test_size=0.20, random_state=42
)

# random_state makes the random split repeatable.
#
# Without it, every run of the program would choose a slightly different
# training and testing set, which could produce slightly different results.
#
# Using the same random_state lets everyone reproduce the same experiment.

# Create and train the baseline regression model.
#
# Remember:
#
# Before calling fit(), the model has not learned anything.
#
# After fit(), the model has learned the mathematical relationship between
# previous failures and the final grade.

# Think of the model as a new employee.

# Before fit():
# The employee has never seen the data.

# During fit():
# The employee studies the examples.

# After fit():
# The employee can make predictions for new examples.

model_baseline = LinearRegression()
model_baseline.fit(X_train_b, y_train_b)

y_pred_b = model_baseline.predict(X_test_b)
rmse_b = np.sqrt(np.mean((y_pred_b - y_test_b) ** 2))
r2_b = model_baseline.score(X_test_b, y_test_b)

print(f"Baseline Single-Feature Slope (Failures Factor): {model_baseline.coef_[0]:.3f}")
print(f"Baseline Calculated Intercept Constant Value:    {model_baseline.intercept_:.2f}")
print(f"Baseline Model Test Set Prediction RMSE Error:   {rmse_b:.3f}")
print(f"Baseline Model Explained Test Variance (R²):     {r2_b:.4f}")

# How should we interpret these numbers?
#
# The slope tells us how much the predicted final grade changes for each
# additional previous failure.
#
# A negative slope means that more previous failures are associated with lower
# predicted grades.
#
# RMSE tells us the model's typical prediction error.
#
# Since grades are measured on a 0–20 scale, an RMSE of about 2.4 means the
# model is usually within about two to three grade points of the correct
# answer.
#
# The R² score reminds us that previous failures are helpful, but they do not
# explain everything about a student's performance.
#
# Many other factors still influence the final grade.


# ==============================================================================
# TASK 5: Build a More Complete Model
# ==============================================================================
#
# Our baseline model only used one feature.
#
# Now we'll give the model much more information about each student.
#
# The hope is that combining several useful features will produce more accurate
# predictions than relying on previous failures alone.
#
# This is called multiple linear regression because the model uses several
# input features instead of just one.
# ==============================================================================

print("\n" + "=" * 80)
print("TASK 5: MULTI-VARIABLE INTEGRATED MODEL ARCHITECTURE")
print("=" * 80)

# Select the features we'll use.
#
# Each of these columns describes something about the student's background,
# education, or behavior.
#
# Together they form the information the model will use when making
# predictions.

feature_cols = ["failures", "Medu", "Fedu", "studytime", "higher", "schoolsup", 
                "internet", "sex", "freetime", "activities", "traveltime"]

X_full = df_clean[feature_cols].values
y_full = df_clean["G3"].values

# Split the data exactly as we did before.
#
# Using the same random_state makes our results reproducible.

X_train_f, X_test_f, y_train_f, y_test_f = train_test_split(
    X_full, y_full, test_size=0.20, random_state=42
)

# Create and train a new regression model.
#
# This model learns from all of the selected features at the same time.

model_full = LinearRegression()
model_full.fit(X_train_f, y_train_f)

# Evaluate the finished model.
#
# We'll measure:
#
# • Training R²
# • Testing R²
# • RMSE
#
# Comparing the training and testing scores helps us see whether the model
# generalizes well or whether it has begun memorizing the training data
# (called overfitting).

train_r2_f = model_full.score(X_train_f, y_train_f)
test_r2_f = model_full.score(X_test_f, y_test_f)
y_pred_test_f = model_full.predict(X_test_f)
rmse_test_f = np.sqrt(np.mean((y_pred_test_f - y_test_f) ** 2))

print(f"Full Model Explained Training Variance (R²): {train_r2_f:.4f}")
print(f"Full Model Explained Testing Variance (R²):  {test_r2_f:.4f}")
print(f"Full Model Test Set Prediction RMSE Error:   {rmse_test_f:.3f}\n")

# Each coefficient tells us how much the prediction changes when one feature
# increases by one unit, while all of the other features stay the same.
#
# Positive coefficient:
#     increases the prediction
#
# Negative coefficient:
#     decreases the prediction
#
# Larger coefficients generally have a stronger influence on the prediction,
# although the units of the features also matter.

print("Extracted Coefficient Values Across Multi-Variable Features Matrix:")
for name, coef in zip(feature_cols, model_full.coef_):
    print(f"  {name:12s}: {coef:+.3f}")
  

# How should we interpret the coefficients here?
#
# Each coefficient tells us how the predicted grade changes when that feature
# increases by one unit, assuming all the other features stay the same.
#
# Positive coefficients increase the predicted grade.
#
# Negative coefficients decrease the predicted grade.
#
# One interesting result is the positive coefficient for "sex".
#
# This does NOT mean being male causes higher grades.
#
# Instead, it tells us that within this particular dataset, male students
# tended to score slightly higher after accounting for the other variables.
#
# This is an observation about this dataset, not proof of cause and effect.

# Comparing the training and testing R² scores is an important step.
#
# If the two numbers are very similar, the model is probably generalizing well
# to new students.
#
# If the training score were much higher than the testing score, that would be
# a warning sign that the model had memorized the training data instead of
# learning general patterns.
#
# Fortunately, these scores are fairly close, suggesting that the model is
# behaving reasonably well.

# If this model were used in a real school, we might simplify it by removing
# features that contribute very little to the predictions.
#
# Simpler models are often easier to understand, easier to maintain, and
# require less information to collect from students.
#
# Keeping only the strongest predictors can make the model more practical
# without sacrificing much accuracy.


# ==============================================================================
# TASK 6: Compare Predictions to the Real Grades
# ==============================================================================
#
# Numbers like RMSE and R² tell us how well a model performs, but graphs often
# make the results much easier to understand.
#
# In this graph, we'll compare the model's predicted grades with the students'
# actual grades.
#
# If the predictions are very accurate, the points should fall close to a
# diagonal line.
#
# The farther a point is from the diagonal, the larger the prediction error.
# ==============================================================================
print("\n" + "=" * 80)
print("TASK 6: FINAL MODEL EVALUATION & STRATEGIC SUMMARY")
print("=" * 80)

# Create a scatter plot.
#
# Each point represents one student from the testing dataset.
#
# X-axis = Predicted final grade
# Y-axis = Actual final grade
#
# If a point falls directly on the diagonal line, the prediction was perfect.

plt.figure(figsize=(7, 7))
plt.scatter(y_pred_test_f, y_test_f, color="dodgerblue", s=60, alpha=0.75, edgecolors="k", label="Student Test Records")

# Find the smallest and largest grades so we can draw a "perfect prediction"
# reference line across the graph.

ideal_line = [df_clean["G3"].min(), df_clean["G3"].max()]
plt.plot(ideal_line, ideal_line, color="darkorange", linestyle="--", linewidth=2, label="Perfect Alignment Reference")

plt.title("Full Model: Predicted Grade Output vs. Ground-Truth Actual Performance", fontsize=11, fontweight="bold")
plt.xlabel("Model Predicted Math Grade Output (ŷ - Scale 0-20)")
plt.ylabel("Actual Verified Student Performance Grade (y - Scale 0-20)")
plt.legend(loc="upper left")
plt.grid(True, linestyle=":", alpha=0.6)
plt.savefig("outputs/predicted_vs_actual.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved performance valuation graph to: outputs/predicted_vs_actual.png")

# How do we read this graph?
#
# Imagine following the diagonal line from the lower-left corner to the
# upper-right corner.
#
# Every point on that line represents a perfect prediction because the
# predicted grade exactly matches the student's actual grade.
#
# Points ABOVE the line:
#
#     Actual grade > Predicted grade
#
# The model predicted too low.
#
# Points BELOW the line:
#
#     Predicted grade > Actual grade
#
# The model predicted too high.
#
# Overall, the closer the points cluster around the diagonal, the better the
# model is performing.

# ==============================================================================
# EXECUTIVE SUMMARY
# ==============================================================================
#
# Here's what we learned from this project:
#
# 1. Cleaning the data mattered.
#
#    Removing students who never took the final exam (G3 = 0) allowed the
#    regression model to focus on students with meaningful final grades.
#
#
# 2. Previous failures are important.
#
#    Students with more previous failures generally earned lower final grades.
#
#
# 3. Using multiple features improves predictions.
#
#    A model that considers several characteristics usually performs better
#    than one that relies on only a single feature.
#
#
# 4. The model generalized reasonably well.
#
#    The training and testing R² scores were fairly similar, suggesting the
#    model learned useful patterns instead of simply memorizing the training
#    data.
#
#
# 5. Machine learning finds relationships—it does not prove causes.
#
#    For example, even if a feature has a large coefficient, that does not mean
#    the feature causes a student's grade to change.
#
#    It only means that the feature is associated with changes in the grades
#    within this particular dataset.
# ==============================================================================

# --------------------------------------------------------------------------
# A note about feature selection
#
# One of the biggest decisions in machine learning is choosing which features
# to include.
#
# More features do NOT automatically produce a better model.
#
# Helpful features improve predictions.
#
# Irrelevant features can add noise and sometimes even make predictions worse.
#
# One of the goals of data science is discovering which pieces of information
# truly help explain the target we're trying to predict.
# --------------------------------------------------------------------------

# ==============================================================================
# BONUS: The Power of G1
# ==============================================================================
#
# G1 is the student's first grading-period score.
#
# Intuitively, we might expect a student's earlier grade to be one of the best
# predictors of their final grade.
#
# In this section we'll test that idea.
#
# We'll build a new model that includes G1 as one of the input features and
# compare its performance with the previous model.
#
# If the performance improves dramatically, it tells us that a student's
# earlier performance contains a great deal of information about how they will
# finish the course.
# ==============================================================================

print("\n" + "=" * 80)
print("PROJECT BONUS SEGMENT: PARSING THE POWER OF LATE INDICATORS (G1)")
print("=" * 80)

# Add G1 to our list of input features.
#
# Everything else stays the same.
#
# This allows us to measure exactly how much predictive power the first grading
# period contributes.

feature_cols_with_g1 = feature_cols + ["G1"]

X_g1 = df_clean[feature_cols_with_g1].values
y_g1 = df_clean["G3"].values

X_train_g1, X_test_g1, y_train_g1, y_test_g1 = train_test_split(
    X_g1, y_g1, test_size=0.20, random_state=42
)

# Evaluate the new model using the same measurements as before.
#
# Keeping the evaluation process the same allows us to make a fair comparison
# between the two models.

model_g1 = LinearRegression()
model_g1.fit(X_train_g1, y_train_g1)
test_r2_g1 = model_g1.score(X_test_g1, y_test_g1)

print(f"Expanded Model with G1 - Test Variance Score (R²): {test_r2_g1:.4f}")

# What happened?
#
# The model's R² score increased dramatically after adding G1.
#
# This tells us that a student's first grading-period score is one of the
# strongest predictors of their final grade.
#
# This result also makes intuitive sense.
#
# Students who perform well early in the course often continue performing
# well, while students who struggle early frequently continue to struggle
# unless something changes.
print("=" * 80)

# --------------------------------------------------------------------------
# Interpreting the G1 Model
#
# The model's R² score improves dramatically after adding G1, showing that a
# student's first grading-period grade is a very strong predictor of their
# final grade (G3).
#
# However, this does NOT mean that earning a high G1 causes a student to earn
# a high G3. Instead, G1 is likely acting as an indicator of many underlying
# factors, such as study habits, attendance, prior knowledge, motivation, and
# family support. The model identifies a strong relationship, but it cannot
# prove cause and effect.
#
# This model could be useful for identifying students who may struggle later in
# the course. If a student's G1 score is much lower than expected, educators
# could use that information to provide extra tutoring, academic support, or
# other interventions before the final grade is determined.
#
# One limitation, however, is that G1 is not available at the beginning of the
# course. If educators want to identify at-risk students earlier, they would
# need to build a model using information that is available before the first
# grading period, such as attendance, previous academic performance, study
# habits, family support, or other background factors.
# --------------------------------------------------------------------------