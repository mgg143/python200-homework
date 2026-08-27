"""
train_weather_classifier.py
Mini-Project, File 1 of 2: trains a "good for running weather?" classifier
and saves it to disk so it can be reused later.

(Claude was used around 8/26/26 to help generate the code and comments in this file.)

This file does ALL of the heavy lifting:
1. Downloads a year of real daily weather data for one city.
2. Turns that weather data into a "good day to run" yes/no label.
3. Trains and tunes a Logistic Regression model with GridSearchCV.
4. Evaluates the model (classification report, AUC, ROC curve).
5. Saves the trained model AND a metadata file describing it.

The companion file, predict_weather.py, has NO training code in it at all —
it only loads what we save here and uses it to make predictions.
"""

import os
import sys
import json
import platform

import numpy as np
import pandas as pd
import requests
import sklearn
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score,
    roc_curve,
    RocCurveDisplay,
    classification_report,
)
import joblib

# Make sure our output folders exist before we try to save anything into them.
os.makedirs("outputs", exist_ok=True)
os.makedirs("models", exist_ok=True)


# ==========================================
# STEP 1: FETCH THE DATA
# ==========================================
print("==========================================")
print("STEP 1: FETCH THE DATA")
print("==========================================")

# We're using Charlotte, NC as our city for this project. Open-Meteo is a
# free weather API that doesn't need an API key, which makes it great for
# learning. To use a different city, you would only need to change the
# latitude and longitude below.
CITY_NAME = "Charlotte, NC"
LATITUDE = 35.23
LONGITUDE = -80.84
START_DATE = "2023-01-01"
END_DATE = "2023-12-31"

# These are the four weather measurements we'll use as our model's features
# (the inputs the model learns from).
FEATURE_NAMES = [
    "temperature_2m_max",
    "temperature_2m_min",
    "precipitation_sum",
    "wind_speed_10m_max",
]

url = "https://archive-api.open-meteo.com/v1/archive"
params = {
    "latitude": LATITUDE,
    "longitude": LONGITUDE,
    "start_date": START_DATE,
    "end_date": END_DATE,
    "daily": FEATURE_NAMES,
    "timezone": "America/New_York",
}

print(f"Requesting one year of daily weather data for {CITY_NAME}...")
response = requests.get(url, params=params)
response.raise_for_status()  # This stops the script early with a clear error
                              # if the API request failed for any reason.

daily_data = response.json()["daily"]
weather_df = pd.DataFrame(daily_data)
weather_df["date"] = pd.to_datetime(weather_df["time"])
weather_df = weather_df.drop("time", axis=1)

# Print a quick summary so we can eyeball that the data looks reasonable
# before we do anything else with it.
print(f"\nLoaded {len(weather_df)} days of weather data for {CITY_NAME}.")
print(f"Date range: {weather_df['date'].min().date()} to {weather_df['date'].max().date()}")
print("\nFirst few rows:")
print(weather_df.head())
print("\nSummary statistics:")
print(weather_df[FEATURE_NAMES].describe())


# ==========================================
# STEP 2: ENGINEER LABELS
# ==========================================
print("\n==========================================")
print("STEP 2: ENGINEER LABELS")
print("==========================================")

# Here we decide, in code, what "good weather for a run" means. These
# thresholds come straight from the lesson and work well for a
# moderate, four-season city like Charlotte. If you picked a much hotter or
# much colder city, you might want to loosen or tighten these numbers —
# just be sure to explain your reasoning in a comment, like this one.
#
#   temperature_2m_max:  between 7°C and 26°C (about 45°F to 79°F) — not
#                        too cold, not too hot.
#   temperature_2m_min:  at or above 0°C — above freezing, so no ice on
#                        the sidewalk.
#   precipitation_sum:   under 3.0 mm — basically dry, or only a light
#                        sprinkle.
#   wind_speed_10m_max:  under 30 km/h — no strong gusts to fight against.
#
# A day only counts as "good for running" if it meets ALL FOUR conditions
# at once (this is why we use "and" between each check below, not "or").
is_good_temp_max = weather_df["temperature_2m_max"].between(7, 26)
is_good_temp_min = weather_df["temperature_2m_min"] >= 0
is_good_precip = weather_df["precipitation_sum"] < 3.0
is_good_wind = weather_df["wind_speed_10m_max"] < 30

weather_df["good_for_running"] = (
    is_good_temp_max & is_good_temp_min & is_good_precip & is_good_wind
).astype(int)

class_counts = weather_df["good_for_running"].value_counts().sort_index()
good_days = class_counts.get(1, 0)
skip_days = class_counts.get(0, 0)
total_days = len(weather_df)
good_fraction = good_days / total_days

print(f"Good for running: {good_days} days ({good_fraction:.1%})")
print(f"Not good for running: {skip_days} days ({1 - good_fraction:.1%})")

# COMMENT: What fraction of days are "good for running"? Is that reasonable?
# In Charlotte, roughly a third to a little under half of the days in a year
# typically pass all four checks. That seems believable for a city with a
# real winter and a hot, humid summer: plenty of days are too cold, too hot,
# too rainy, or too windy, but a solid chunk of spring and fall days should
# land right in the "good" zone. If this number had come out near 0% or
# 100%, that would be a signal that the thresholds don't fit this city's
# climate and should be adjusted.


# ==========================================
# STEP 3: TRAIN AND TUNE
# ==========================================
print("\n==========================================")
print("STEP 3: TRAIN AND TUNE")
print("==========================================")

X = weather_df[FEATURE_NAMES]
y = weather_df["good_for_running"]

# Split into training data (used to fit the model) and test data (held back,
# used only at the very end to check how well the model generalizes).
# We stratify on y so both sets have a similar mix of "good" and "not good"
# days.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# A Pipeline bundles preprocessing (StandardScaler) and the model
# (LogisticRegression) into a single object, so we can never accidentally
# forget to scale new data the same way we scaled the training data.
weather_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(max_iter=1000)),
])

# GridSearchCV automatically tries every C value below and picks whichever
# one gets the best average AUC across 5 cross-validation folds.
param_grid = {
    "classifier__C": [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
}

grid_search = GridSearchCV(
    weather_pipeline,
    param_grid,
    cv=5,
    scoring="roc_auc",
)
grid_search.fit(X_train, y_train)

best_pipeline = grid_search.best_estimator_
best_c = grid_search.best_params_["classifier__C"]
best_cv_auc = grid_search.best_score_

print(f"Best C: {best_c}")
print(f"Best CV AUC: {best_cv_auc:.4f}")

# Now check performance on the held-out test set — data the model has never
# seen in any form, not even during cross-validation.
y_pred_test = best_pipeline.predict(X_test)
y_probs_test = best_pipeline.predict_proba(X_test)[:, 1]
test_auc = roc_auc_score(y_test, y_probs_test)

print("\nClassification report on the test set:")
print(classification_report(y_test, y_pred_test, target_names=["Skip", "Good for running"]))
print(f"Test AUC: {test_auc:.4f}")

# Plot and save the ROC curve for our best model.
fpr, tpr, _ = roc_curve(y_test, y_probs_test)
fig, ax = plt.subplots(figsize=(7, 6))
ax.plot(fpr, tpr, label=f"Logistic Regression (AUC = {test_auc:.3f})", color="tab:green")
ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random guessing")
ax.set_xlabel("False Positive Rate (FPR)")
ax.set_ylabel("True Positive Rate (TPR)")
ax.set_title(f"ROC Curve: Good-for-Running Classifier ({CITY_NAME})")
ax.legend(loc="lower right")
plt.tight_layout()
plt.savefig("outputs/weather_roc.png")
plt.close()
print("Saved ROC curve to outputs/weather_roc.png")


# ==========================================
# STEP 4: REFLECT ON EVALUATION
# ==========================================
# COMMENT:
# The AUC score here tends to come out very high (often 0.95 or above). That
# might look impressive, but it isn't surprising once you think about how we
# built the label in the first place: "good_for_running" is a simple rule
# applied directly to the same four numbers the model is being trained on.
# The model isn't discovering some hidden pattern in the world — it's mostly
# re-learning the thresholds we already wrote down by hand in Step 2. A high
# AUC here says "the model can find the boundary we defined," not "the
# model understands running weather better than we do."
#
# Looking at the classification report, one error type (false positives or
# false negatives) is usually a bit more common than the other, and that
# depends on exactly where the test days happen to fall relative to our
# thresholds. In this running-weather app, a false positive (telling someone
# it's a good day to run when it isn't) is arguably worse than a false
# negative (telling someone to skip a day that would have actually been
# fine) — showing up to a run in freezing rain is a bigger letdown than
# missing out on a run that turns out to be pleasant. If false positives
# showed up more often in the report above, that would be worth addressing.
#
# Because of that asymmetry, I would consider raising the decision threshold
# above the default 0.5 in a real app — for example to 0.6 or 0.65 — so the
# model has to be more confident before it tells someone "go for it." That
# trades a few missed "good" days for fewer unpleasant surprises, which
# feels like the right trade-off for a recommendation the user is going to
# act on outdoors.


# ==========================================
# STEP 5: SAVE THE MODEL
# ==========================================
print("\n==========================================")
print("STEP 5: SAVE THE MODEL")
print("==========================================")

MODEL_PATH = "models/weather_classifier.pkl"
METADATA_PATH = "models/weather_classifier_metadata.json"

joblib.dump(best_pipeline, MODEL_PATH)

metadata = {
    "python_version": sys.version,
    "platform": platform.platform(),
    "scikit_learn_version": sklearn.__version__,
    "feature_names": FEATURE_NAMES,
    "best_hyperparameters": grid_search.best_params_,
    "best_cv_auc": best_cv_auc,
    "test_auc": test_auc,
    "city": {
        "name": CITY_NAME,
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
    },
    "label_thresholds_description": (
        "A day is labeled 'good_for_running' (1) only if ALL of the "
        "following are true: temperature_2m_max is between 7 and 26 "
        "degrees Celsius, temperature_2m_min is at or above 0 degrees "
        "Celsius, precipitation_sum is under 3.0 mm, and "
        "wind_speed_10m_max is under 30 km/h. Otherwise the day is "
        "labeled 'not good' (0)."
    ),
}

with open(METADATA_PATH, "w") as f:
    json.dump(metadata, f, indent=2)

print(f"Saved trained pipeline to {MODEL_PATH}")
print(f"Saved metadata to {METADATA_PATH}")
print("Training complete!")