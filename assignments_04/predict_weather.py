"""
predict_weather.py
Mini-Project, File 2 of 2: loads the trained "good for running weather?"
model and uses it to make predictions on brand-new data.

(Claude was used around 8/26/26 to help generate the code and comments in this file.)

Important: this file has NO training code in it. No .fit(), no
GridSearchCV, no downloading data from the weather API. It only loads what
train_weather_classifier.py already saved to disk, the same way a real
production app would load a model that was trained ahead of time.
"""

import json

import pandas as pd
import joblib

MODEL_PATH = "models/weather_classifier.pkl"
METADATA_PATH = "models/weather_classifier_metadata.json"


# ==========================================
# TASK 1: LOAD AND VERIFY
# ==========================================
print("==========================================")
print("TASK 1: LOAD AND VERIFY")
print("==========================================")

try:
    model = joblib.load(MODEL_PATH)
    with open(METADATA_PATH) as f:
        metadata = json.load(f)
except FileNotFoundError as e:
    # See the comment in Task 3, question 2 below for more on why this
    # error message matters.
    raise FileNotFoundError(
        "Could not find the saved model or metadata file. Did you run "
        "train_weather_classifier.py first? That script needs to run "
        "before this one, since it creates the files this script loads."
    ) from e

print(f"City: {metadata['city']['name']} "
      f"(lat={metadata['city']['latitude']}, lon={metadata['city']['longitude']})")
print(f"Features the model expects, in order: {metadata['feature_names']}")
print(f"Test AUC reported during training: {metadata['test_auc']:.4f}")
print(f"Best hyperparameters found during training: {metadata['best_hyperparameters']}")


# ==========================================
# TASK 2: PREDICT ON NEW DATA
# ==========================================
print("\n==========================================")
print("TASK 2: PREDICT ON NEW DATA")
print("==========================================")

# We build a small table of made-up days to test the model on. Using
# metadata["feature_names"] to name our columns (instead of retyping the
# names by hand) guarantees our columns line up exactly with what the model
# was trained on, in the exact same order.
feature_names = metadata["feature_names"]

hypothetical_days = pd.DataFrame(
    [
        # A calm, mild, dry spring day -- should be a clear "good" day.
        [18.0, 9.0, 0.0, 10.0],
        # A freezing, windy, snowy winter day -- should be a clear "skip" day.
        [-2.0, -8.0, 6.0, 35.0],
        # A hot, humid, rainy summer afternoon -- should also be "skip".
        [33.0, 24.0, 12.0, 18.0],
        # A pleasant, mild autumn day with a light breeze -- another "good" day.
        [20.0, 12.0, 0.5, 14.0],
        # A borderline day: right at the edge of a couple of our thresholds.
        [26.5, 1.0, 2.8, 28.0],
    ],
    columns=feature_names,
)

# .predict() gives us the 0/1 label; .predict_proba() gives us the
# underlying confidence behind that label. Column 1 is "probability the day
# is good for running."
predicted_labels = model.predict(hypothetical_days)
predicted_probs = model.predict_proba(hypothetical_days)[:, 1]

print("\nPredictions for each hypothetical day:\n")
for i in range(len(hypothetical_days)):
    row = hypothetical_days.iloc[i]
    label = "Good for running" if predicted_labels[i] == 1 else "Skip"
    prob = predicted_probs[i]

    print(f"Day {i + 1}:")
    for feature in feature_names:
        print(f"    {feature}: {row[feature]}")
    print(f"    --> Prediction: {label}")
    print(f"    --> Confidence (probability of 'good'): {prob:.4f}")
    print()


# ==========================================
# TASK 3: REFLECT
# ==========================================
# COMMENT 1: Look at the borderline day. Confident or uncertain? How would
# you handle a day where the model says 0.52?
# The fifth day above (26.5°C high, only 1.0°C low, close to the wind and
# precipitation limits) was built on purpose to sit near several of our
# thresholds at once. Its predicted probability usually lands somewhere in
# the middle range rather than close to 0 or 1, which means the model is
# genuinely uncertain about this one -- it isn't confidently saying "good"
# or "skip." For a real day where the model says something like 0.52, I
# wouldn't treat that as a firm yes. Instead, I'd show the user a softer
# message like "borderline -- check conditions before you head out" rather
# than a flat "go" or "don't go," since a 52% probability is barely
# different from a coin flip.
#
# COMMENT 2: What would break if predict_weather.py ran before
# train_weather_classifier.py?
# This script would immediately fail with a FileNotFoundError, because
# models/weather_classifier.pkl and models/weather_classifier_metadata.json
# wouldn't exist yet -- there'd be nothing to load. That's exactly why the
# try/except block above catches that error and re-raises it with a plainer,
# friendlier message ("did you run train_weather_classifier.py first?")
# instead of just letting the raw, sometimes cryptic FileNotFoundError
# bubble straight up to the user.
#
# COMMENT 3: What would need to change to run this daily on tomorrow's
# forecast?
# Right now, Task 2 predicts on five days we typed in by hand. To run this
# daily on a real forecast, we would swap that hand-typed DataFrame for a
# call to Open-Meteo's forecast endpoint (instead of the archive endpoint
# used during training), request tomorrow's date, and map the response's
# temperature/precipitation/wind fields onto the same four feature columns
# the model expects. We'd also want the whole script to be run automatically
# once a day -- for example with a scheduled task or a cloud cron job --
# instead of a person manually running it each morning. No model retraining
# would be needed for this; the whole point of saving the model in Step 5 of
# training is that we can reuse it, unchanged, on new data whenever we like.