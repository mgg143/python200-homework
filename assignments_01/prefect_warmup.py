"""
prefect_warmup.py
-----------------
Pipeline Question 2: the same three-function pipeline from warmup_01.py
(Pipeline Question 1), rebuilt using Prefect instead of plain Python functions.

Prefect turns ordinary functions into trackable, observable "tasks" and groups
them into a "flow." The actual logic (the math/pandas code) doesn't change at
all -- we're just wrapping it with decorators so Prefect can monitor, log, and
(if needed) retry each step.

Run this file directly with:
    python prefect_warmup.py

NOTE: this file assumes the `prefect` package is already installed (it should
have been installed earlier via `uv pip install -r requirements.txt`). If you
get a "No module named prefect" error, run:
    uv pip install prefect

Code and comments generated with Claude Sonnet 5 (medium) around 7/10/2026
(Claude was instructed to provide as beginner-friendly explanations as possible, and to include comments in the code, so that this file could be used as a learning resource for students new to Python and data science.)
"""

import numpy as np
import pandas as pd
from prefect import task, flow, get_run_logger


# ============================================================
# Step 1: create_series (turn a raw NumPy array into a named pandas Series)
# ============================================================
@task
def create_series(arr):
    """
    Take a NumPy array and wrap it in a pandas Series named 'values'.

    The @task decorator above turns this ordinary function into a Prefect
    "task" -- Prefect will now track when it starts, when it finishes, and
    whether it succeeded or failed, without us writing any extra code for that.
    """
    logger = get_run_logger()
    logger.info(f"Creating a pandas Series from an array of {len(arr)} values.")
    return pd.Series(arr, name="values")


# ============================================================
# Step 2: clean_data (remove missing values)
# ============================================================
@task
def clean_data(series):
    """Remove any missing (NaN) values from the Series using .dropna()."""
    logger = get_run_logger()
    cleaned = series.dropna()
    num_removed = len(series) - len(cleaned)
    logger.info(f"Removed {num_removed} missing value(s); {len(cleaned)} values remain.")
    return cleaned


# ============================================================
# Step 3: summarize_data (compute summary statistics)
# ============================================================
@task
def summarize_data(series):
    """
    Take a cleaned Series and return a dictionary of summary statistics:
    mean, median, standard deviation, and mode.
    """
    logger = get_run_logger()
    summary = {
        "mean": series.mean(),
        "median": series.median(),
        "std": series.std(),
        "mode": series.mode()[0],  # [0] grabs the first value if there's a tie
    }
    logger.info(f"Computed summary statistics: {summary}")
    return summary


# ============================================================
# The flow: coordinates the three tasks above, in order.
# ============================================================
# Note: the assignment's own instructions show this flow being called as
# `pipeline_flow()` at the bottom of the file, so we're naming the flow
# function `pipeline_flow` to match that exactly (rather than `data_pipeline`,
# which was the plain-Python version's name in warmup_01.py).
@flow
def pipeline_flow():
    """
    The full Prefect flow: creates the array, then runs it through the three
    tasks above in sequence (create -> clean -> summarize), and returns the
    final summary dictionary.
    """
    logger = get_run_logger()

    # Same sample data (with missing values) as Pipeline Question 1, so the
    # results here should match what we got in the plain-Python version.
    arr = np.array(
        [12.0, 15.0, np.nan, 14.0, 10.0, np.nan, 18.0, 14.0, 16.0, 22.0, np.nan, 13.0]
    )

    raw_series = create_series(arr)
    cleaned_series = clean_data(raw_series)
    summary = summarize_data(cleaned_series)

    logger.info(f"Pipeline finished. Final summary: {summary}")
    return summary


# This block only runs when you execute this file directly with
# `python prefect_warmup.py` (as opposed to importing it from another file).
if __name__ == "__main__":
    pipeline_flow()


# ============================================================
# Reflection questions (Pipeline Question 2)
# ============================================================
#
# Q: This pipeline is simple -- just three small functions on a handful of
#    numbers. Why might Prefect be more overhead than it's worth here?
#
# A: For a pipeline this small and fast, Prefect adds real overhead without
#    much payoff: there's extra setup (decorators, imports, understanding
#    Prefect's execution model), and the pipeline runs so quickly and
#    reliably on such a tiny, clean, in-memory array that there's essentially
#    nothing to retry, schedule, or monitor. Plain Python functions, like in
#    warmup_01.py, do the same job with less code and less to learn.
#
# Q: Describe some realistic scenarios where a framework like Prefect could
#    still be useful, even if the pipeline logic itself stays simple.
#
# A: Prefect earns its keep once a pipeline has to run *unattended* and
#    *reliably* in the real world, rather than just once on a laptop. For
#    example: a pipeline that runs automatically every night against a live
#    database that occasionally times out (Prefect's automatic retries handle
#    that gracefully); a pipeline whose failures need to alert a real team
#    (Prefect's dashboard and notifications make that visible instead of
#    silently failing); or a pipeline that's one small piece of a much larger
#    system with many steps, where being able to see exactly which step
#    failed, when, and why (through Prefect's logs and UI) saves a lot of
#    debugging time, even if any single step's logic is simple on its own.
#
# (Feel free to revise these answers in your own words before submitting --
# your mentors want to see YOUR thought process, not just a generic answer.)
# [Michael: I'm happy with Claude's answers here, so I'm leaving them as-is for now. (2026-07-12)]
