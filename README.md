# Indian Food 101: Sweet, Spicy, and How Long to Cook 🍛

## About the Project

**Indian Food 101: Sweet, Spicy, and How Long to Cook** is an
exploratory data analysis project using an Indian food dataset. The
project studies Indian dishes, ingredients, food categories, regional
information, and preparation and cooking times.

It follows a structured data analysis workflow to understand the
dataset, improve data quality, discover patterns, analyse relationships,
and communicate findings through visualisations.

## Objectives

-   Explore the distribution of Indian dishes and their characteristics.
-   Identify commonly used ingredients.
-   Compare dishes across states and regions.
-   Analyse vegetarian and non-vegetarian food categories.
-   Understand preparation time, cooking time, and total time.
-   Examine the relationship between preparation time and cooking time.
-   Present useful findings through static and interactive charts.

## Dataset

The project uses the **Indian Food 101** dataset.

The analysis uses the relevant fields available in the dataset, such as:

-   Dish name
-   Ingredients
-   State or region
-   Course
-   Diet
-   Preparation time
-   Cooking time

## Project Workflow

### 1. Distribution

-   Examine dataset structure, shape, columns, and data types.
-   Calculate descriptive statistics for numerical columns.
-   Explore the distribution of cooking time, preparation time, course,
    diet, and region.
-   Identify patterns and possible data-quality issues.

### 2. Cleaning

-   Correct data types, including numeric values stored as text.
-   Handle missing values using appropriate methods and document the
    reason for each decision.
-   Remove exact duplicates and review possible near-duplicates.
-   Standardise text by removing extra spaces and inconsistent
    spellings.
-   Check valid ranges and investigate unusual values and outliers.
-   Replace `-1` with `NaN` where it represents missing information.
-   Split the ingredients column into a list.
-   Calculate total time as preparation time plus cooking time.
-   Maintain a cleaning log and compare data profiles before and after
    cleaning.

### 3. Manipulation

-   Calculate the frequency of individual ingredients.
-   Summarise the number of dishes by state or region.
-   Calculate vegetarian and non-vegetarian shares.
-   Create derived columns and grouped summaries.
-   Use aggregation and pivot tables to compare important categories.
-   Save the cleaned and transformed dataset in Parquet format.

### 4. Correlation

-   Calculate Pearson and Spearman correlations for numeric columns.
-   Create correlation heatmaps.
-   Identify the strongest relationships between numeric variables.
-   Analyse preparation time versus cooking time using scatter plots and
    trend lines.
-   Check whether outliers influence the observed relationships.
-   Interpret findings carefully: correlation does not prove causation.

### 5. Visualisation

Create charts that communicate useful findings:

  -----------------------------------------------------------------------
  Chart                               Purpose
  ----------------------------------- -----------------------------------
  Bar chart                           Display the most frequently used
                                      ingredients

  Box plot                            Compare total cooking time by
                                      course

  Map                                 Show the distribution of dishes by
                                      state

  Interactive Plotly chart            Explore data using hover
                                      information and filters

  Small multiples                     Compare selected groups side by
                                      side, where appropriate
  -----------------------------------------------------------------------

All charts should have meaningful titles, labelled axes, readable
values, and suitable scales.

## Tools and Technologies

-   **Python** -- data analysis and processing
-   **Pandas** -- data cleaning and manipulation
-   **NumPy** -- numerical operations
-   **Matplotlib** -- data visualisation
-   **Seaborn** -- statistical charts and heatmaps
-   **Plotly** -- interactive visualisations
-   **Jupyter Notebook** -- analysis environment

## Expected Outcomes

-   A cleaned and structured Indian food dataset.
-   Insights into frequently used ingredients.
-   State-wise or region-wise dish summaries.
-   Vegetarian and non-vegetarian comparisons.
-   Better understanding of preparation and cooking times.
-   Correlation analysis and meaningful visualisations.
-   A processed dataset ready for further analysis.

## Repository

[View the project on
GitHub](https://github.com/Shravanivasu2005/IBM-project--Indian-food-101-sweet-spicy-and-how-long-to-cook)

## Author

**Shravani Vasu Poojary**

**Project:** IBM Data Analysis -- Indian Food 101
