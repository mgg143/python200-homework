"""
warmup_01.py
------------
Week 1 warmup exercises for Python 200.

This single file works through a review of:
  - Pandas
  - NumPy
  - Matplotlib
  - Descriptive statistics
  - Hypothesis testing
  - Correlation
  - A simple, hand-built (non-Prefect) data pipeline

Every section below is clearly marked with a comment banner (like "--- Pandas ---")
and every individual question is labeled (like "# Pandas Q1") so it's easy to find
each answer and match it back to the assignment instructions.

NOTE ON THE MATPLOTLIB WINDOWS:
Several questions below call plt.show(). When you run this file from the terminal
with `python warmup_01.py`, each plt.show() will open a new window and PAUSE the
script until you close that window. That's expected -- just close each plot window
as it appears, and the script will continue to the next question.

Code and comments generated with Claude Sonnet 5 (medium) around 7/10/2026
(Claude was instructed to provide as beginner-friendly explanations as possible, and to include comments in the code, so that this file could be used as a learning resource for students new to Python and data science.)
"""

# ============================================================
# Imports
# ============================================================
# We import everything up front, at the top of the file, which is the normal
# Python convention -- it makes it easy to see at a glance what libraries this
# file depends on.
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import pearsonr
import statistics  # built into Python -- used below for calculating the "mode"


# ============================================================
# --- Pandas ---
# ============================================================

# Pandas Q1: create the DataFrame, then print first 3 rows, shape, and dtypes.
print("=" * 60)
print("PANDAS Q1")
print("=" * 60)

data = {
    "name":   ["Alice", "Bob", "Carol", "David", "Eve"],
    "grade":  [85, 72, 90, 68, 95],
    "city":   ["Boston", "Austin", "Boston", "Denver", "Austin"],
    "passed": [True, True, True, False, True]
}
df = pd.DataFrame(data)

# .head(3) returns just the first 3 rows of the DataFrame as a preview.
print("First three rows:")
print(df.head(3))

# .shape returns a tuple of (number_of_rows, number_of_columns).
print(f"\nShape (rows, columns): {df.shape}")

# .dtypes tells us what kind of data pandas thinks is in each column
# (e.g. whole numbers, text, True/False values).
print(f"\nData types of each column:\n{df.dtypes}")


# Pandas Q2: filter to students who passed AND have a grade above 80.
print("\n" + "=" * 60)
print("PANDAS Q2")
print("=" * 60)

# Inside the square brackets, we combine two conditions with "&" (meaning AND).
# Each condition on its own produces a column of True/False values; combining
# them with & keeps only the rows where BOTH conditions are True.
# Each condition needs its own parentheses when combined this way in pandas.
passed_and_above_80 = df[(df["passed"] == True) & (df["grade"] > 80)]
print(passed_and_above_80)


# Pandas Q3: add a "grade_curved" column (original grade + 5 points).
print("\n" + "=" * 60)
print("PANDAS Q3")
print("=" * 60)

df["grade_curved"] = df["grade"] + 5
print(df)


# Pandas Q4: add a "name_upper" column using the .str accessor.
print("\n" + "=" * 60)
print("PANDAS Q4")
print("=" * 60)

# The .str accessor lets us apply normal Python string methods (like .upper())
# to an entire column of text at once, instead of writing a loop ourselves.
df["name_upper"] = df["name"].str.upper()
print(df[["name", "name_upper"]])


# Pandas Q5: group by "city" and compute the mean grade per city.
print("\n" + "=" * 60)
print("PANDAS Q5")
print("=" * 60)

# .groupby("city") splits the DataFrame into one mini-DataFrame per unique city,
# and ["grade"].mean() then averages the grade column within each of those groups.
mean_grade_by_city = df.groupby("city")["grade"].mean()
print(mean_grade_by_city)


# Pandas Q6: replace "Austin" with "Houston" in the "city" column.
print("\n" + "=" * 60)
print("PANDAS Q6")
print("=" * 60)

df["city"] = df["city"].replace("Austin", "Houston")
print(df[["name", "city"]])


# Pandas Q7: sort by "grade" descending, print the top 3 rows.
print("\n" + "=" * 60)
print("PANDAS Q7")
print("=" * 60)

# ascending=False means highest grade first.
top_3_by_grade = df.sort_values("grade", ascending=False).head(3)
print(top_3_by_grade)


# ============================================================
# --- NumPy ---
# ============================================================

# NumPy Q1: 1D array, print shape, dtype, ndim.
print("\n" + "=" * 60)
print("NUMPY Q1")
print("=" * 60)

arr_1d = np.array([10, 20, 30, 40, 50])
print(f"Shape: {arr_1d.shape}")  # (5,) means "5 elements, one dimension"
print(f"Dtype: {arr_1d.dtype}")  # the type of number stored (e.g. int64)
print(f"Ndim:  {arr_1d.ndim}")   # number of dimensions (1 = a simple list-like array)


# NumPy Q2: 2D array, print shape and size.
print("\n" + "=" * 60)
print("NUMPY Q2")
print("=" * 60)

arr_2d = np.array([[1, 2, 3],
                    [4, 5, 6],
                    [7, 8, 9]])
print(f"Shape: {arr_2d.shape}")  # (3, 3) means 3 rows, 3 columns
print(f"Size:  {arr_2d.size}")   # total number of individual elements (3*3 = 9)


# NumPy Q3: slice out the top-left 2x2 block.
print("\n" + "=" * 60)
print("NUMPY Q3")
print("=" * 60)

# [:2, :2] means "rows 0 up to (but not including) 2, columns 0 up to (but not
# including) 2" -- i.e. the top-left 2x2 corner of the array.
top_left_2x2 = arr_2d[:2, :2]
print(top_left_2x2)  # expected: [[1, 2], [4, 5]]


# NumPy Q4: 3x4 array of zeros, 2x5 array of ones.
print("\n" + "=" * 60)
print("NUMPY Q4")
print("=" * 60)

zeros_array = np.zeros((3, 4))
ones_array = np.ones((2, 5))
print("Zeros array (3x4):")
print(zeros_array)
print("\nOnes array (2x5):")
print(ones_array)


# NumPy Q5: np.arange(0, 50, 5) -- print array, shape, mean, sum, std.
print("\n" + "=" * 60)
print("NUMPY Q5")
print("=" * 60)

# np.arange(start, stop, step) counts from 0 up to (but NOT including) 50,
# in steps of 5: so we expect [0, 5, 10, 15, 20, 25, 30, 35, 40, 45].
arange_array = np.arange(0, 50, 5)
print(f"Array: {arange_array}")
print(f"Shape: {arange_array.shape}")
print(f"Mean:  {arange_array.mean()}")
print(f"Sum:   {arange_array.sum()}")
print(f"Std:   {arange_array.std()}")


# NumPy Q6: 200 random values from a normal distribution (mean 0, std 1).
print("\n" + "=" * 60)
print("NUMPY Q6")
print("=" * 60)

random_normal = np.random.normal(0, 1, 200)
print(f"Mean of sample: {random_normal.mean():.4f}")  # should be close to 0
print(f"Std of sample:  {random_normal.std():.4f}")   # should be close to 1
# Note: because these are RANDOM values, the mean/std won't be *exactly* 0 and 1
# every time you run this -- they'll just be close, since we only sampled 200
# points instead of an infinite number.


# ============================================================
# --- Matplotlib ---
# ============================================================

# Matplotlib Q1: line plot of x vs y (squares).
print("\n" + "=" * 60)
print("MATPLOTLIB Q1 -- close the plot window to continue")
print("=" * 60)

x = [0, 1, 2, 3, 4, 5]
y = [0, 1, 4, 9, 16, 25]

plt.figure()          # start a new, blank figure
plt.plot(x, y)         # draw a line through the (x, y) points
plt.title("Squares")
plt.xlabel("x")
plt.ylabel("y")
plt.show()             # display the figure (this line pauses the script until closed)


# Matplotlib Q2: bar plot of subject scores.
print("\n" + "=" * 60)
print("MATPLOTLIB Q2 -- close the plot window to continue")
print("=" * 60)

subjects = ["Math", "Science", "English", "History"]
scores = [88, 92, 75, 83]

plt.figure()
plt.bar(subjects, scores)
plt.title("Subject Scores")
plt.xlabel("Subject")
plt.ylabel("Score")
plt.show()


# Matplotlib Q3: scatter plot of two datasets on the same figure.
print("\n" + "=" * 60)
print("MATPLOTLIB Q3 -- close the plot window to continue")
print("=" * 60)

x1, y1 = [1, 2, 3, 4, 5], [2, 4, 5, 4, 5]
x2, y2 = [1, 2, 3, 4, 5], [5, 4, 3, 2, 1]

plt.figure()
# "label=" gives each series a name that will show up in the legend.
plt.scatter(x1, y1, color="blue", label="Series 1")
plt.scatter(x2, y2, color="red", label="Series 2")
plt.xlabel("x")
plt.ylabel("y")
plt.legend()  # displays the little box that maps colors to labels
plt.show()


# Matplotlib Q4: 1 row x 2 subplots -- line plot (left), bar plot (right).
print("\n" + "=" * 60)
print("MATPLOTLIB Q4 -- close the plot window to continue")
print("=" * 60)

# plt.subplots(1, 2) creates one figure containing a 1x2 grid of "axes"
# (an "axes" is matplotlib's term for a single individual plot area).
fig, axes = plt.subplots(1, 2)

axes[0].plot(x, y)  # x, y are re-used from Matplotlib Q1
axes[0].set_title("Squares (line)")

axes[1].bar(subjects, scores)  # subjects, scores re-used from Matplotlib Q2
axes[1].set_title("Subject Scores (bar)")

plt.tight_layout()  # automatically adds spacing so titles/labels don't overlap
plt.show()


# ============================================================
# --- Descriptive Statistics ---
# ============================================================

# Descriptive Stats Q1: mean, median, variance, standard deviation.
print("\n" + "=" * 60)
print("DESCRIPTIVE STATS Q1")
print("=" * 60)

stats_data = [12, 15, 14, 10, 18, 22, 13, 16, 14, 15]

# Note: NumPy's np.var()/np.std() calculate the *population* variance/std by
# default (dividing by N), which is what the assignment is asking us to compute
# here using NumPy directly.
print(f"Mean:     {np.mean(stats_data)}")
print(f"Median:   {np.median(stats_data)}")
print(f"Variance: {np.var(stats_data)}")
print(f"Std Dev:  {np.std(stats_data)}")


# Descriptive Stats Q2: histogram of 500 random normal values.
print("\n" + "=" * 60)
print("DESCRIPTIVE STATS Q2 -- close the plot window to continue")
print("=" * 60)

scores_sample = np.random.normal(65, 10, 500)

plt.figure()
plt.hist(scores_sample, bins=20)
plt.title("Distribution of Scores")
plt.xlabel("Score")
plt.ylabel("Frequency")
plt.show()


# Descriptive Stats Q3: boxplot comparing Group A and Group B.
print("\n" + "=" * 60)
print("DESCRIPTIVE STATS Q3 -- close the plot window to continue")
print("=" * 60)

group_a = [55, 60, 63, 70, 68, 62, 58, 65]
group_b = [75, 80, 78, 90, 85, 79, 82, 88]

plt.figure()
# tick_labels names each box; on some older matplotlib versions this parameter
# is called "labels" instead -- if you get an error here, try labels=[...] instead.
plt.boxplot([group_a, group_b], tick_labels=["Group A", "Group B"])
plt.title("Score Comparison")
plt.show()


# Descriptive Stats Q4: side-by-side boxplots, normal vs. exponential (skewed).
print("\n" + "=" * 60)
print("DESCRIPTIVE STATS Q4 -- close the plot window to continue")
print("=" * 60)

normal_data = np.random.normal(50, 5, 200)
skewed_data = np.random.exponential(10, 200)

plt.figure()
plt.boxplot([normal_data, skewed_data], tick_labels=["Normal", "Exponential"])
plt.title("Distribution Comparison")
plt.show()

# The exponential distribution is the more skewed of the two: normal data is
# symmetric around its center, while exponential data is bunched up near zero
# with a long tail stretching toward larger values. For the (symmetric) normal
# data, the MEAN is a fine measure of central tendency. For the (skewed)
# exponential data, the MEDIAN is more appropriate, because a few very large
# values in the long tail can pull the mean upward in a way that no longer
# represents a "typical" value.


# Descriptive Stats Q5: mean, median, mode of data1 and data2.
print("\n" + "=" * 60)
print("DESCRIPTIVE STATS Q5")
print("=" * 60)

data1 = [10, 12, 12, 16, 18]
data2 = [10, 12, 12, 16, 150]

print("data1:")
print(f"  Mean:   {statistics.mean(data1)}")
print(f"  Median: {statistics.median(data1)}")
print(f"  Mode:   {statistics.mode(data1)}")

print("data2:")
print(f"  Mean:   {statistics.mean(data2)}")
print(f"  Median: {statistics.median(data2)}")
print(f"  Mode:   {statistics.mode(data2)}")

# Why are the median and mean so different for data2?
# The single extreme value (150) is an OUTLIER -- it's far larger than every
# other value in the list. The MEAN is calculated by adding every value together
# and dividing by the count, so one huge outlier can drag the whole average
# upward. The MEDIAN, on the other hand, only cares about which value sits in
# the exact middle once everything is sorted -- it doesn't care how far away
# the other values are, so a single extreme outlier barely affects it at all.


# ============================================================
# --- Hypothesis Testing ---
# ============================================================

# Hypothesis Q1: independent samples t-test.
print("\n" + "=" * 60)
print("HYPOTHESIS Q1")
print("=" * 60)

group_a_scores = [72, 68, 75, 70, 69, 73, 71, 74]
group_b_scores = [80, 85, 78, 83, 82, 86, 79, 84]

# An independent-samples t-test compares the means of two SEPARATE groups
# of people/observations to see if they're significantly different.
t_stat, p_value = stats.ttest_ind(group_a_scores, group_b_scores)
print(f"T-statistic: {t_stat}")
print(f"P-value:     {p_value}")


# Hypothesis Q2: is the result from Q1 significant at alpha = 0.05?
print("\n" + "=" * 60)
print("HYPOTHESIS Q2")
print("=" * 60)

alpha = 0.05
if p_value < alpha:
    print(f"The result IS statistically significant at alpha = {alpha} "
          f"(p = {p_value:.5f}).")
else:
    print(f"The result is NOT statistically significant at alpha = {alpha} "
          f"(p = {p_value:.5f}).")


# Hypothesis Q3: paired t-test (same students, measured twice).
print("\n" + "=" * 60)
print("HYPOTHESIS Q3")
print("=" * 60)

before = [60, 65, 70, 58, 62, 67, 63, 66]
after = [68, 70, 76, 65, 69, 72, 70, 71]

# A PAIRED t-test is used instead of an independent one here because these
# are the SAME people measured twice (before and after), not two separate groups.
t_stat_paired, p_value_paired = stats.ttest_rel(before, after)
print(f"T-statistic: {t_stat_paired}")
print(f"P-value:     {p_value_paired}")


# Hypothesis Q4: one-sample t-test against a fixed benchmark (70).
print("\n" + "=" * 60)
print("HYPOTHESIS Q4")
print("=" * 60)

scores_q4 = [72, 68, 75, 70, 69, 74, 71, 73]

# A one-sample t-test compares a single group's mean against one fixed,
# known value (here, the national benchmark of 70) rather than against
# another group.
t_stat_one_sample, p_value_one_sample = stats.ttest_1samp(scores_q4, 70)
print(f"T-statistic: {t_stat_one_sample}")
print(f"P-value:     {p_value_one_sample}")


# Hypothesis Q5: one-tailed re-run of Q1 (is group_a LESS than group_b?).
print("\n" + "=" * 60)
print("HYPOTHESIS Q5")
print("=" * 60)

# The "alternative" parameter controls the direction of the test.
# alternative="less" tests specifically whether the FIRST group's mean
# is less than the SECOND group's mean (a one-tailed test), rather than
# just "different in either direction" (which is what Q1's default test did).
t_stat_one_tail, p_value_one_tail = stats.ttest_ind(
    group_a_scores, group_b_scores, alternative="less"
)
print(f"P-value (one-tailed, testing group_a < group_b): {p_value_one_tail}")


# Hypothesis Q6: plain-language conclusion for Q1's result.
print("\n" + "=" * 60)
print("HYPOTHESIS Q6")
print("=" * 60)

mean_a = np.mean(group_a_scores)
mean_b = np.mean(group_b_scores)
print(
    f"Group B scored higher on average ({mean_b:.1f}) than Group A "
    f"({mean_a:.1f}), and this difference is large enough (p = {p_value:.5f}, "
    f"which is well below the usual 0.05 cutoff) that it is very unlikely to "
    f"be due to random chance alone. In other words, based on this data, "
    f"there is a real difference between the two groups, not just noise."
)


# ============================================================
# --- Correlation ---
# ============================================================

# Correlation Q1: Pearson correlation between x and y using np.corrcoef().
print("\n" + "=" * 60)
print("CORRELATION Q1")
print("=" * 60)

x_corr1 = [1, 2, 3, 4, 5]
y_corr1 = [2, 4, 6, 8, 10]

# Expectation before running: y is EXACTLY 2 times x for every point (a
# perfect straight-line relationship), so we expect a correlation of
# exactly 1.0 (perfect positive correlation).
corr_matrix = np.corrcoef(x_corr1, y_corr1)
print("Full correlation matrix:")
print(corr_matrix)
print(f"\nCorrelation coefficient (row 0, col 1): {corr_matrix[0, 1]}")


# Correlation Q2: pearsonr() -- correlation coefficient AND p-value.
print("\n" + "=" * 60)
print("CORRELATION Q2")
print("=" * 60)

x_corr2 = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
y_corr2 = [10, 9, 7, 8, 6, 5, 3, 4, 2, 1]

corr_coefficient, corr_p_value = pearsonr(x_corr2, y_corr2)
print(f"Correlation coefficient: {corr_coefficient}")
print(f"P-value:                 {corr_p_value}")


# Correlation Q3: correlation matrix of a DataFrame using .corr().
print("\n" + "=" * 60)
print("CORRELATION Q3")
print("=" * 60)

people = {
    "height": [160, 165, 170, 175, 180],
    "weight": [55, 60, 65, 72, 80],
    "age": [25, 30, 22, 35, 28]
}
people_df = pd.DataFrame(people)

# .corr() automatically computes the Pearson correlation between every
# pair of numeric columns in the DataFrame.
people_corr_matrix = people_df.corr()
print(people_corr_matrix)


# Correlation Q4: scatter plot of a negative relationship.
print("\n" + "=" * 60)
print("CORRELATION Q4 -- close the plot window to continue")
print("=" * 60)

x_corr4 = [10, 20, 30, 40, 50]
y_corr4 = [90, 75, 60, 45, 30]

plt.figure()
plt.scatter(x_corr4, y_corr4)
plt.title("Negative Correlation")
plt.xlabel("x")
plt.ylabel("y")
plt.show()


# Correlation Q5: heatmap of the Q3 correlation matrix.
print("\n" + "=" * 60)
print("CORRELATION Q5 -- close the plot window to continue")
print("=" * 60)

plt.figure()
# annot=True writes the actual correlation numbers inside each heatmap cell.
sns.heatmap(people_corr_matrix, annot=True)
plt.title("Correlation Heatmap")
plt.show()


# ============================================================
# --- Pipelines (hand-built, no framework) ---
# ============================================================

# Pipeline Q1: a simple three-step data pipeline using plain functions.
print("\n" + "=" * 60)
print("PIPELINE Q1")
print("=" * 60)


def create_series(arr):
    """Take a NumPy array and wrap it in a pandas Series named 'values'."""
    return pd.Series(arr, name="values")


def clean_data(series):
    """Remove any missing (NaN) values from the Series."""
    return series.dropna()


def summarize_data(series):
    """
    Take a cleaned Series and return a dictionary of summary statistics:
    mean, median, standard deviation, and mode.
    """
    return {
        "mean": series.mean(),
        "median": series.median(),
        "std": series.std(),
        # .mode() can return more than one value if there's a tie for most
        # common; [0] just grabs the first one, as the assignment instructs.
        "mode": series.mode()[0],
    }


def data_pipeline(arr):
    """
    Run the full pipeline: turn a raw NumPy array into a cleaned pandas
    Series, then summarize it -- chaining the three functions above in order.
    """
    raw_series = create_series(arr)
    cleaned_series = clean_data(raw_series)
    summary = summarize_data(cleaned_series)
    return summary


pipeline_input = np.array(
    [12.0, 15.0, np.nan, 14.0, 10.0, np.nan, 18.0, 14.0, 16.0, 22.0, np.nan, 13.0]
)

pipeline_result = data_pipeline(pipeline_input)
for key, value in pipeline_result.items():
    print(f"{key}: {value}")

print("\nAll warmup exercises complete!")
