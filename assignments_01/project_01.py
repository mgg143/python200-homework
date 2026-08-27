"""
project_01.py
--------------
Part 2 Mini-Project: World Happiness Pipeline.

This file builds an end-to-end Prefect pipeline that:
  1. Loads and merges 10 years (2015-2024) of World Happiness Report data
  2. Computes descriptive statistics
  3. Creates and saves four visualizations
  4. Runs hypothesis tests (including a pre/post-pandemic comparison)
  5. Runs correlation tests with a multiple-comparisons (Bonferroni) correction
  6. Logs a plain-language summary of the key findings

Run this file directly with:
    python project_01.py

IMPORTANT PATH ASSUMPTION:
This script assumes your `python200-homework` repo and the course's
`python-200-v1` repo sit right next to each other in the same folder, like this:

    GitHub/
      python-200-v1/          <-- the course repo (has the data)
      python200-homework/      <-- this repo
        assignments_01/
          project_01.py        <-- this file

If your folders are arranged differently, just update the DATA_DIR line below
to point at wherever your `happiness_project` data folder actually lives.

Code and comments generated with Claude Sonnet 5 (medium) around 7/10/2026
(Claude was instructed to provide as beginner-friendly explanations as possible, and to include comments in the code, so that this file could be used as a learning resource for students new to Python and data science.)
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr, ttest_ind
from prefect import task, flow, get_run_logger


# ============================================================
# Paths (figured out relative to THIS file, so it works no matter
# what folder you happen to run the command from)
# ============================================================

# Path(__file__) is the path to this script itself. .resolve() turns it into
# a full, unambiguous path. .parent walks up one folder level at a time.
THIS_FILE = Path(__file__).resolve()
ASSIGNMENT_DIR = THIS_FILE.parent                  # .../python200-homework/assignments_01
HOMEWORK_REPO_ROOT = ASSIGNMENT_DIR.parent          # .../python200-homework
GITHUB_FOLDER = HOMEWORK_REPO_ROOT.parent           # .../GitHub

# Where the raw yearly CSV files live (inside the COURSE repo, not this one).
DATA_DIR = GITHUB_FOLDER / "python-200-v1" / "assignments" / "resources" / "happiness_project"

# Where this script should save its own outputs (inside THIS repo).
OUTPUT_DIR = ASSIGNMENT_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)  # create it if it doesn't already exist

# The years we have data for.
YEARS = list(range(2015, 2025))  # 2015, 2016, ..., 2024 (10 years)

# The raw column names in each CSV, and what we're renaming them to.
# We rename to short, lowercase, underscore-separated names because they're
# much easier to type and read in code than the original spaced-out names.
#
# IMPORTANT QUIRK DISCOVERED BY INSPECTING THE RAW FILES:
# the course's dataset renamed its happiness-score column partway through the
# 10 years it covers -- 2015 through 2023 call it "Happiness score", while
# 2024 alone calls the exact same kind of value "Ladder score". Both map to
# the same standardized "happiness_score" column below, so every year lines
# up correctly once merged, regardless of which original name its file used.
COLUMN_RENAME_MAP = {
    "Ranking": "ranking",
    "Country": "country",
    "Regional indicator": "region",
    "Happiness score": "happiness_score",   # used in 2015-2023
    "Ladder score": "happiness_score",      # used in 2024
    "GDP per capita": "gdp_per_capita",
    "Social support": "social_support",
    "Healthy life expectancy": "healthy_life_expectancy",
    "Freedom to make life choices": "freedom",
    "Generosity": "generosity",
    "Perceptions of corruption": "corruption",
}

# The numeric columns we'll treat as "explanatory variables" when looking
# for correlations with happiness_score (this excludes 'ranking', since
# ranking is just a re-statement of the happiness score itself, not an
# independent factor that might explain it).
EXPLANATORY_VARS = [
    "gdp_per_capita",
    "social_support",
    "healthy_life_expectancy",
    "freedom",
    "generosity",
    "corruption",
]


# ============================================================
# Task 1: Load and merge all 10 years of data
# ============================================================
@task(retries=3, retry_delay_seconds=2)
def load_all_years():
    """
    Load all 10 yearly CSV files into one combined DataFrame.

    retries=3, retry_delay_seconds=2 means: if this task fails (for example,
    because of a temporary file-system hiccup), Prefect will automatically
    try again up to 3 times, waiting 2 seconds between attempts, before
    giving up. This is exactly the kind of "flaky I/O" scenario retries
    are meant for.
    """
    logger = get_run_logger()
    all_years_dfs = []  # we'll collect one DataFrame per year in this list

    for year in YEARS:
        file_path = DATA_DIR / f"world_happiness_{year}.csv"
        logger.info(f"Loading {file_path.name}...")

        # sep=';' -- columns in this file are separated by semicolons, not commas.
        # decimal=',' -- decimal numbers use a comma (e.g. "1,721" means 1.721),
        # not a period, which is the quirk we found by inspecting the raw file
        # in a plain text editor before writing any code.
        year_df = pd.read_csv(file_path, sep=";", decimal=",")

        # Rename the columns to our shorter, easier-to-code-with names.
        year_df = year_df.rename(columns=COLUMN_RENAME_MAP)

        # The raw file has no "year" column at all -- but once we combine all
        # 10 years into one big table, we need some way to tell rows from
        # different years apart. We add that column ourselves, right here,
        # using the year we already know from the filename.
        year_df["year"] = year

        all_years_dfs.append(year_df)

    # pd.concat stacks all the yearly DataFrames on top of each other into one
    # big DataFrame. ignore_index=True renumbers the rows 0, 1, 2, ... instead
    # of restarting from 0 within each year (which would create duplicate
    # index labels).
    merged_df = pd.concat(all_years_dfs, ignore_index=True)

    output_path = OUTPUT_DIR / "merged_happiness.csv"
    merged_df.to_csv(output_path, index=False)
    logger.info(
        f"Merged {len(YEARS)} years into one DataFrame with {len(merged_df)} "
        f"total rows. Saved to {output_path}"
    )

    return merged_df


# ============================================================
# Task 2: Descriptive statistics
# ============================================================
@task
def descriptive_statistics(df):
    """Compute and log overall, per-year, and per-region descriptive stats."""
    logger = get_run_logger()

    overall_mean = df["happiness_score"].mean()
    overall_median = df["happiness_score"].median()
    overall_std = df["happiness_score"].std()
    logger.info(
        f"Overall happiness_score -- mean: {overall_mean:.3f}, "
        f"median: {overall_median:.3f}, std: {overall_std:.3f}"
    )

    mean_by_year = df.groupby("year")["happiness_score"].mean()
    logger.info(f"Mean happiness_score by year:\n{mean_by_year}")

    mean_by_region = df.groupby("region")["happiness_score"].mean().sort_values(ascending=False)
    logger.info(f"Mean happiness_score by region (highest to lowest):\n{mean_by_region}")

    # We return mean_by_region so later tasks (visualizations, the summary
    # report) can reuse it instead of re-computing it from scratch.
    return mean_by_region


# ============================================================
# Task 3: Visual exploration
# ============================================================
@task
def create_visualizations(df):
    """Create and save the four required plots into the outputs/ folder."""
    logger = get_run_logger()

    # --- Histogram of all happiness scores, across all years ---
    plt.figure()
    plt.hist(df["happiness_score"], bins=20)
    plt.title("Distribution of Happiness Scores (All Years)")
    plt.xlabel("Happiness Score")
    plt.ylabel("Frequency")
    hist_path = OUTPUT_DIR / "happiness_histogram.png"
    plt.savefig(hist_path)
    plt.close()  # close the figure to free up memory before making the next one
    logger.info(f"Saved histogram to {hist_path}")

    # --- Boxplot comparing happiness score distributions across years ---
    plt.figure(figsize=(10, 6))
    sns.boxplot(data=df, x="year", y="happiness_score")
    plt.title("Happiness Score by Year")
    plt.xlabel("Year")
    plt.ylabel("Happiness Score")
    by_year_path = OUTPUT_DIR / "happiness_by_year.png"
    plt.savefig(by_year_path)
    plt.close()
    logger.info(f"Saved year-by-year boxplot to {by_year_path}")

    # --- Scatter plot: GDP per capita vs. happiness score ---
    plt.figure()
    plt.scatter(df["gdp_per_capita"], df["happiness_score"], alpha=0.4)
    plt.title("GDP per Capita vs. Happiness Score")
    plt.xlabel("GDP per Capita")
    plt.ylabel("Happiness Score")
    gdp_path = OUTPUT_DIR / "gdp_vs_happiness.png"
    plt.savefig(gdp_path)
    plt.close()
    logger.info(f"Saved GDP-vs-happiness scatter plot to {gdp_path}")

    # --- Correlation heatmap across all numeric columns ---
    numeric_df = df.select_dtypes(include=[np.number])
    corr_matrix = numeric_df.corr()
    plt.figure(figsize=(9, 7))
    sns.heatmap(corr_matrix, annot=True, fmt=".2f")
    plt.title("Correlation Heatmap (All Numeric Columns)")
    plt.tight_layout()
    heatmap_path = OUTPUT_DIR / "correlation_heatmap.png"
    plt.savefig(heatmap_path)
    plt.close()
    logger.info(f"Saved correlation heatmap to {heatmap_path}")


# ============================================================
# Task 4: Hypothesis testing
# ============================================================
@task
def hypothesis_testing(df, mean_by_region):
    """
    Test 1: did happiness change from just before the pandemic (2019) to
    just after it began (2020)?
    Test 2 (of our choice): compare the highest-mean-happiness region against
    the lowest-mean-happiness region, using the regional means we already
    computed in descriptive_statistics -- rather than hardcoding two region
    names, we pick them dynamically based on what the actual data shows.
    """
    logger = get_run_logger()

    # --- Test 1: 2019 vs 2020 ---
    scores_2019 = df.loc[df["year"] == 2019, "happiness_score"]
    scores_2020 = df.loc[df["year"] == 2020, "happiness_score"]

    t_stat_pandemic, p_value_pandemic = ttest_ind(scores_2019, scores_2020)
    mean_2019 = scores_2019.mean()
    mean_2020 = scores_2020.mean()

    alpha = 0.05
    if p_value_pandemic < alpha:
        pandemic_conclusion = (
            f"There WAS a statistically significant difference in happiness "
            f"between 2019 (mean={mean_2019:.3f}) and 2020 (mean={mean_2020:.3f}) "
            f"at alpha=0.05 (p={p_value_pandemic:.5f})."
        )
    else:
        pandemic_conclusion = (
            f"There was NOT a statistically significant difference in happiness "
            f"between 2019 (mean={mean_2019:.3f}) and 2020 (mean={mean_2020:.3f}) "
            f"at alpha=0.05 (p={p_value_pandemic:.5f}) -- global happiness, on "
            f"average, doesn't show a clear shift in this very first pandemic year."
        )

    logger.info(
        f"2019 vs 2020 t-test -- t={t_stat_pandemic:.3f}, p={p_value_pandemic:.5f}, "
        f"mean_2019={mean_2019:.3f}, mean_2020={mean_2020:.3f}"
    )
    logger.info(pandemic_conclusion)

    # --- Test 2: highest-mean region vs. lowest-mean region ---
    highest_region = mean_by_region.index[0]
    lowest_region = mean_by_region.index[-1]

    highest_region_scores = df.loc[df["region"] == highest_region, "happiness_score"]
    lowest_region_scores = df.loc[df["region"] == lowest_region, "happiness_score"]

    t_stat_region, p_value_region = ttest_ind(highest_region_scores, lowest_region_scores)
    logger.info(
        f"Region comparison -- '{highest_region}' (mean={highest_region_scores.mean():.3f}) "
        f"vs. '{lowest_region}' (mean={lowest_region_scores.mean():.3f}): "
        f"t={t_stat_region:.3f}, p={p_value_region:.5f}"
    )

    return {
        "pandemic_t_stat": t_stat_pandemic,
        "pandemic_p_value": p_value_pandemic,
        "pandemic_mean_2019": mean_2019,
        "pandemic_mean_2020": mean_2020,
        "pandemic_conclusion": pandemic_conclusion,
    }


# ============================================================
# Task 5: Correlation + multiple comparisons (Bonferroni correction)
# ============================================================
@task
def correlation_analysis(df):
    """
    For each explanatory variable, compute its Pearson correlation with
    happiness_score, then apply a Bonferroni correction to account for the
    fact that we're running several tests at once (see the big comment below
    for why that correction matters).
    """
    logger = get_run_logger()

    results = {}  # will map variable name -> (correlation, p_value)

    for var in EXPLANATORY_VARS:
        # .dropna() on just these two columns together ensures we only compare
        # rows where BOTH values are present, in case of any missing data.
        paired = df[[var, "happiness_score"]].dropna()
        corr, p_value = pearsonr(paired[var], paired["happiness_score"])
        results[var] = (corr, p_value)
        logger.info(f"{var}: correlation={corr:.3f}, p={p_value:.6f}")

    # --- The multiple comparisons problem, and the Bonferroni correction ---
    # Every individual test carries a 5% chance of a "false positive" (finding
    # a relationship that isn't really there) at alpha=0.05. That's an
    # acceptable risk for ONE test. But here we're running 6 separate tests
    # at once, so those small risks stack up -- by chance alone, we'd expect
    # roughly 0.3 false positives just from running 6 tests, even if none of
    # the real-world relationships existed at all.
    # The Bonferroni correction is a simple, conservative fix: divide alpha by
    # the number of tests, and only treat a result as significant if its
    # p-value is below that stricter, adjusted threshold.
    num_tests = len(EXPLANATORY_VARS)
    adjusted_alpha = 0.05 / num_tests
    logger.info(f"Number of correlation tests run: {num_tests}")
    logger.info(f"Original alpha: 0.05 | Bonferroni-adjusted alpha: {adjusted_alpha:.5f}")

    for var, (corr, p_value) in results.items():
        significant_original = p_value < 0.05
        significant_adjusted = p_value < adjusted_alpha
        logger.info(
            f"{var}: significant at alpha=0.05? {significant_original} | "
            f"significant after Bonferroni correction? {significant_adjusted}"
        )

    return {"results": results, "adjusted_alpha": adjusted_alpha}


# ============================================================
# Task 6: Summary report
# ============================================================
@task
def summary_report(df, mean_by_region, hypothesis_results, correlation_results):
    """Log a final, human-readable summary of the whole pipeline's findings."""
    logger = get_run_logger()

    total_countries = df["country"].nunique()
    total_years = df["year"].nunique()
    logger.info(f"SUMMARY: analyzed {total_countries} countries across {total_years} years.")

    top_3_regions = mean_by_region.head(3)
    bottom_3_regions = mean_by_region.tail(3)
    logger.info(f"SUMMARY: top 3 happiest regions on average:\n{top_3_regions}")
    logger.info(f"SUMMARY: bottom 3 least-happy regions on average:\n{bottom_3_regions}")

    logger.info(f"SUMMARY: {hypothesis_results['pandemic_conclusion']}")

    # Find whichever explanatory variable has the strongest correlation
    # (by absolute value) among those that survived the Bonferroni correction.
    results = correlation_results["results"]
    adjusted_alpha = correlation_results["adjusted_alpha"]
    significant_after_correction = {
        var: corr_p for var, corr_p in results.items() if corr_p[1] < adjusted_alpha
    }

    if significant_after_correction:
        strongest_var = max(
            significant_after_correction,
            key=lambda v: abs(significant_after_correction[v][0]),
        )
        strongest_corr = significant_after_correction[strongest_var][0]
        logger.info(
            f"SUMMARY: the variable most strongly correlated with happiness_score "
            f"after the Bonferroni correction is '{strongest_var}' "
            f"(correlation={strongest_corr:.3f})."
        )
    else:
        logger.info(
            "SUMMARY: no explanatory variable's correlation with happiness_score "
            "survived the Bonferroni correction."
        )


# ============================================================
# The flow: runs all six tasks above, in order
# ============================================================
@flow
def happiness_pipeline():
    """The full World Happiness pipeline, from raw files to a final summary."""
    logger = get_run_logger()
    logger.info("Starting the World Happiness pipeline...")

    merged_df = load_all_years()
    mean_by_region = descriptive_statistics(merged_df)
    create_visualizations(merged_df)
    hypothesis_results = hypothesis_testing(merged_df, mean_by_region)
    correlation_results = correlation_analysis(merged_df)
    summary_report(merged_df, mean_by_region, hypothesis_results, correlation_results)

    logger.info("Pipeline complete!")


if __name__ == "__main__":
    happiness_pipeline()