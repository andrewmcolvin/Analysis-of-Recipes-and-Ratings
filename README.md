Author: Andrew Colvin

This analysis of Food.com recipes and ratings was created as a project requirement for UCSD Data Science class DSC80. It looks into whether recipes that are labeled "healthy" actually get rated worse than everything else, and then tries to predict which recipes get the healthy label in the first place.

## Introduction

A lot of people assume that healthy food is a compromise, better for you but not as good. Recipe sites are a nice way to check that with real home cooks. When someone posts a recipe on Food.com they pick tags for it, and one of those tags is `healthy`. Other users can then make the recipe and leave a rating from 1 to 5 stars along with a review.

The data comes from two files scraped from Food.com, covering recipes and reviews posted since 2008:

- **Recipes:** 83,782 rows, one for each recipe.
- **Interactions:** 731,927 rows, one for each user's rating/review of a recipe.

By utilizing this data, my project aims to answer the question: **Do recipes that contributors tag as `healthy` receive lower average ratings than other recipes?**

If the answer is yes, it backs up the "healthy means it tastes worse" stereotype. If not, home cooks are just as happy with healthy recipes. Either way it's useful for anyone writing recipes or deciding what to cook.

The columns that will be utilized are:

- `name`: the name of the recipe.

- `id`: the unique id number for each recipe, shared between the recipes and interactions files.

- `minutes`: the number of minutes it takes to make the recipe.

- `submitted`: the date the recipe was posted.

- `tags`: the Food.com tags the contributor chose for the recipe, including `healthy` and course tags like `desserts` and `main-dish`.

- `nutrition`: calories, then total fat, sugar, sodium, protein, saturated fat, and carbohydrates per serving. Everything except calories is in percent daily value (PDV).

- `n_steps`: the number of steps in the recipe.

- `ingredients`: the list of ingredients.

- `n_ingredients`: the number of ingredients.

- `rating`: the stars (1–5) a user gave the recipe, from the interactions file.

## Data Cleaning and Exploratory Data Analysis
### Data Cleaning

Every row in the interactions file is one user's rating/review of one recipe. I left merged the recipes with the interactions on the recipe id, so that recipes that never received any interactions are still kept. The merged data has 234,429 rows.

Ratings go from 1 to 5 stars, so a rating of 0 is not a real rating. A 0 shows up when a user posts a review without selecting any stars, which is usually a question or a comment rather than an actual rating. Treating those 15,035 zeros as real ratings would drag averages down, so I replaced them with `NaN`.

I then found each recipe's average rating and number of ratings and added them back to the recipes table, which brings it back to one row per recipe, 83,782 rows in total. Recipes that never received a star rating get a `NaN` average; there are 2,609 of these. I worked at the recipe level from here on because my question is about how recipes are rated, and a recipe with 200 reviews shouldn't count 200 times more than a recipe with one.

The `nutrition` column looks like a list but is stored as a string. I converted it to a real list and split it into seven numeric columns: `calories`, `total_fat_pdv`, `sugar_pdv`, `sodium_pdv`, `protein_pdv`, `sat_fat_pdv`, and `carbs_pdv`. `tags`, `ingredients`, and `steps` were also stored as strings of lists, so I converted them to real lists, and converted `submitted` to a datetime.

Contributors choose tags when they submit a recipe, so I created a boolean column `is_healthy` that is `True` when the recipe's tags include `healthy`. 13,730 recipes have it, about 16% of the dataset.

`minutes` and the nutrition columns have some extreme values. I thought they may be errors, but after investigating I found that recipes like homemade liqueurs and vanilla extract really do take months to age. Contributors enter these values themselves, so I kept these rows and used medians wherever the outliers could throw things off.

These are the first five rows of a few columns from my cleaned recipe level dataset:

| name                                 |   minutes |   n_ingredients |   calories | is_healthy   |   avg_rating |   n_ratings |
|:-------------------------------------|----------:|----------------:|-----------:|:-------------|-------------:|------------:|
| 1 brownies in the world    best ever |        40 |               9 |      138.4 | False        |            4 |           1 |
| 1 in canada chocolate chip cookies   |        45 |              11 |      595.1 | False        |            5 |           1 |
| 412 broccoli casserole               |        40 |               9 |      194.8 | False        |            5 |           4 |
| millionaire pound cake               |       120 |               7 |      878.3 | False        |            5 |           1 |
| 2000 meatloaf                        |        90 |              13 |      267   | False        |            5 |           2 |

### Univariate Analysis

My first step was to look at how recipe ratings are distributed, since my whole question depends on them.

<iframe
  src="assets/avg-rating-distribution.html"
  width="820"
  height="470"
  frameborder="0"
  style="display: block; margin: 0 auto; border: 0;"
></iframe>

This univariate histogram shows that average ratings are heavily skewed toward the top of the scale, with most recipes averaging between 4 and 5 stars. About 59% of rated recipes have a perfect 5.0. Because almost every recipe is rated highly, any difference between healthy and other recipes is going to be small.

<br>

---

<br>

Next I looked at cooking time, since it's one of the main things people think about when picking a recipe.

<iframe
  src="assets/cooking-time-distribution.html"
  width="820"
  height="470"
  frameborder="0"
  style="display: block; margin: 0 auto; border: 0;"
></iframe>

The median cooking time is 35 minutes, and 75% of recipes take about an hour or less. I used a log scale because the tail is so long. Roasts and slow-cooker meals take hours, and a few recipes like liqueurs take days or even months.

### Bivariate Analysis

With the overall rating distribution in mind, I wanted to compare healthy and non-healthy recipes directly.

<iframe
  src="assets/rating-ranges-by-healthy.html"
  width="820"
  height="470"
  frameborder="0"
  style="display: block; margin: 0 auto; border: 0;"
></iframe>

This bivariate bar chart shows healthy recipes are slightly less likely to have a perfect 5.0 average (56% vs. 59%) and slightly more likely to land in the lower rating ranges. The gap is small, which is why I test it formally later on.

<br>

---

<br>

I was also curious what the `healthy` tag actually means in practice, so I compared the median nutrition of each group.

<iframe
  src="assets/nutrition-by-healthy.html"
  width="820"
  height="470"
  frameborder="0"
  style="display: block; margin: 0 auto; border: 0;"
></iframe>

This was the most surprising plot in my EDA. Healthy recipes have far less total fat and saturated fat, with a median of 7% of the daily value for fat compared to 23% for other recipes. They also have somewhat less sodium and protein. However, they have more sugar, 33% compared to 22%, and more carbohydrates. On Food.com, "healthy" seems to mean "low-fat" much more than "low-sugar". This ends up coming back in my prediction model and fairness analysis.

<br>

---

<br>

Finally, I checked whether the rating gap could just come from healthy recipes being quicker or slower to make.

<iframe
  src="assets/rating-by-cooking-time.html"
  width="820"
  height="470"
  frameborder="0"
  style="display: block; margin: 0 auto; border: 0;"
></iframe>

Healthy recipes are rated lower than non-healthy recipes in every cooking time range except recipes over 2 hours, where the two groups are tied. The gap is largest for recipes that take 31 to 60 minutes, where healthy recipes average 4.535 stars compared to 4.619. Quick recipes are the highest rated in both groups. This suggests the healthy gap isn't explained by healthy recipes being quicker or slower to make.

### Interesting Aggregates

To see whether the rating gap depends on the type of dish, I tied each recipe to its course using the course tags. Recipes with none of these tags, or with more than one, I left as `NaN` because their course is ambiguous.

| Meal Type   |   Healthy |   Not Healthy |   Difference |   Healthy Recipes |
|:------------|----------:|--------------:|-------------:|------------------:|
| Dessert     |     4.495 |         4.588 |       -0.094 |              1483 |
| Breakfast   |     4.53  |         4.62  |       -0.09  |               654 |
| Main Dish   |     4.512 |         4.595 |       -0.084 |              2587 |
| Soup/Stew   |     4.6   |         4.651 |       -0.051 |               642 |
| Side Dish   |     4.62  |         4.667 |       -0.047 |              1437 |
| Appetizer   |     4.648 |         4.678 |       -0.029 |               487 |
| Salad       |     4.685 |         4.704 |       -0.019 |               434 |
| Bread       |     4.603 |         4.59  |        0.014 |              1168 |
| Beverage    |     4.754 |         4.74  |        0.014 |              1202 |

This table compares the mean rating of healthy and non-healthy recipes within each course. For 7 of the 9 courses, healthy recipes have a slightly lower mean rating, so the overall gap is not just because healthy recipes happen to be a different mix of dishes. The gap is largest for desserts, breakfast, and main dishes, and only bread and beverages show healthy recipes rated slightly higher.

<br>

---

<br>

I also grouped recipes by the year they were submitted to see how the site changed over time.

|   year |   recipes |   healthy_share |   mean_rating |   unrated_share |
|-------:|----------:|----------------:|--------------:|----------------:|
|   2008 |     30745 |           0.174 |         4.599 |           0.024 |
|   2009 |     22547 |           0.166 |         4.624 |           0.028 |
|   2010 |     11902 |           0.167 |         4.64  |           0.032 |
|   2011 |      7573 |           0.159 |         4.678 |           0.031 |
|   2012 |      5187 |           0.131 |         4.67  |           0.04  |
|   2013 |      3792 |           0.13  |         4.657 |           0.041 |
|   2014 |      1049 |           0.143 |         4.605 |           0.063 |
|   2015 |       306 |           0.101 |         4.691 |           0.114 |
|   2016 |       204 |           0.132 |         4.526 |           0.152 |
|   2017 |       288 |           0.118 |         4.475 |           0.25  |
|   2018 |       189 |           0.106 |         4.609 |           0.233 |

Most recipes were posted in 2008–2010, and the site was used much less over time. The share of recipes tagged healthy fell from about 17% to around 11%. The share of recipes with no rating at all rose from about 2% to over 20%, which makes sense since newer recipes have had less time to get rated.

## Assessment of Missingness
### NMAR Analysis

The column `rating` could be NMAR. When someone makes a recipe, whether they bother giving it stars probably depends on what the rating would have been. People who loved a recipe want to give it 5 stars, but people who thought it was just okay often don't care enough to rate it, which could explain the 15,035 reviews that were posted with no stars. We could potentially explain the missing ratings if we knew whether each reviewer actually made the recipe, since some reviews are just questions or comments from people who haven't tried it yet.

### Missingness Dependency

The column with non-trivial missingness in my cleaned dataset is `avg_rating`, since 2,609 recipes never received a star rating. Almost every unrated recipe has exactly one review that was posted without stars, so `avg_rating` ends up missing when a recipe gets very few reviews and none of them include stars. I expected that to depend on things that affect how many people try a recipe, like how long it takes. I decided to look into `avg_rating`'s missingness relationship to `minutes` by grouping recipes by whether `avg_rating` is missing and plotting the cooking time for each group.

<iframe
  src="assets/minutes-by-rating-missingness.html"
  width="820"
  height="470"
  frameborder="0"
  style="display: block; margin: 0 auto; border: 0;"
></iframe>

This histogram shows unrated recipes lean toward longer cooking times, which gives a good indication that the missingness of `avg_rating` may be associated with `minutes`.

Because the columns I tested have extreme outliers, I used the absolute difference in medians as my test statistic. A mean could be pulled around by a single 1,000,000-minute recipe.

### Testing Dependency: Dependent
To test this I performed a permutation test with the following hypotheses:

**Null Hypothesis:** The missingness of `avg_rating` does not depend on `minutes`.

**Alternative Hypothesis:** The missingness of `avg_rating` depends on `minutes`.

**Test Statistic:** Absolute difference in median `minutes` between recipes with and without a missing `avg_rating`.

**Significance Level:** α = 0.05

The observed statistic was a 10 minute difference. The median unrated recipe takes 45 minutes, compared to 35 minutes for rated recipes.

After running a permutation test with 10,000 simulations, I found not a single permutation had a value as extreme as our observed statistic. Meaning the resulting **p-value** was less than 0.0001, much less than our **significance level** of α = 0.05, therefore we *reject the null hypothesis*. The missingness of `avg_rating` appears to depend on `minutes`, so it is likely MAR with respect to cooking time. This might be because fewer people choose to make longer recipes, so they get fewer reviews.

To further visualize the strength of this association we can look at the histogram of simulations with the observed statistic plotted:

<iframe
  src="assets/missingness-minutes-permutation.html"
  width="820"
  height="470"
  frameborder="0"
  style="display: block; margin: 0 auto; border: 0;"
></iframe>

### Testing Dependency: Independent
While the missingness of `avg_rating` depends on `minutes`, there should be columns it does not depend on. I chose `protein_pdv`, the protein per serving. How much protein a recipe has shouldn't change whether people try it and rate it, so the missingness of `avg_rating` should have no association with `protein_pdv`. The medians were already nearly identical, with 17 for unrated recipes and 18 for rated ones.

**Null Hypothesis:** The missingness of `avg_rating` does not depend on `protein_pdv`.

**Alternative Hypothesis:** The missingness of `avg_rating` depends on `protein_pdv`.

**Test Statistic:** Absolute difference in median `protein_pdv` between recipes with and without a missing `avg_rating`.

**Significance Level:** α = 0.05

**Observed Statistic:** A 1 PDV difference between the groups.

After running a permutation test with 10,000 simulations, about half of the shuffled differences were at least as large as the observed statistic. Meaning the resulting **p-value** was about 0.49, which is much greater than our **significance level** of α = 0.05, therefore we *fail to reject the null hypothesis*. There is no evidence that the missingness of `avg_rating` depends on `protein_pdv`.

<iframe
  src="assets/missingness-protein-permutation.html"
  width="820"
  height="470"
  frameborder="0"
  style="display: block; margin: 0 auto; border: 0;"
></iframe>

## Hypothesis Testing

My EDA showed healthy recipes are a little less likely to get a perfect 5.0 and are rated a bit lower in almost every course and cooking time range. The differences were small, so I wanted to test whether the gap is bigger than what random chance would produce. I only used recipes that have a rating, which leaves 13,342 healthy and 67,831 non-healthy recipes.

**Null Hypothesis:** Healthy and non-healthy recipes are rated the same on average, and any difference is due to random chance.

**Alternative Hypothesis:** Healthy recipes have a lower average rating than non-healthy recipes.

**Test Statistic:** Mean `avg_rating` of healthy recipes minus mean `avg_rating` of non-healthy recipes.

**Significance Level:** α = 0.05

I used the difference in means instead of medians because both groups have a median of 5.0, so medians wouldn't show any difference at all. Since my alternative is one-sided, only checking if healthy is lower, I kept the sign of the difference.

Healthy recipes average 4.590 stars and non-healthy recipes average 4.632, an observed difference of −0.042.

After running a permutation test with 10,000 simulations, I found not a single permutation was as low as our observed statistic, so the **p-value** was less than 0.0001, which is less than our **significance level** of α = 0.05, and therefore we *reject the null hypothesis*. The data suggest that healthy recipes tend to be rated lower than other recipes.

Again, plotting the observed statistic on our permutation test to visualize where our observed statistic lands:

<iframe
  src="assets/healthy-rating-permutation.html"
  width="820"
  height="470"
  frameborder="0"
  style="display: block; margin: 0 auto; border: 0;"
></iframe>

## Framing a Prediction Problem

Since the `healthy` tag is the center of this whole project, I set out to predict whether a recipe is tagged `healthy`, using the `is_healthy` column as my response variable. A model that predicts the tag shows what contributors actually treat as healthy, and it could suggest the tag when someone submits a recipe. There are only two outcomes, healthy or not, so this is binary classification.

My model only uses information that's available when the recipe is submitted, which is the nutrition, cooking time, number of steps, and number of ingredients. I left out ratings and reviews because those only come in after the recipe is posted, and the other tags since they're picked at the same time as `healthy`. Some tags, like `low-fat`, would basically give away the answer.

To evaluate my model I used the F1 score, with healthy as the positive class. Only about 16% of recipes are tagged healthy, so accuracy would be misleading. A model that guesses "not healthy" every time gets about 84% accuracy without learning anything. F1 combines precision and recall. Precision is how many of the recipes the model calls healthy really are, and recall is how many of the healthy recipes the model finds. So the model has to actually find healthy recipes to score well.

Before building my models I split the recipes 80/20 into a training set and a test set, keeping the same 16% healthy share in both. Both models train on the same 80% and get tested on the 20% they've never seen.

## Baseline Model
For the baseline model I chose a `RandomForestClassifier` with default settings, built inside an sklearn `Pipeline`. The nutrition columns made logical sense to try and predict healthiness since they tie directly into what the meal actually consists of. I used five features in my baseline model.

Baseline Model Features (type):
- `calories` (quantitative)
- `sugar_pdv` (quantitative)
- `protein_pdv` (quantitative)
- `sodium_pdv` (quantitative)
- `n_ingredients` (quantitative)

All five are quantitative, so there were no ordinal or nominal features to encode.

My baseline model had a test F1 of 0.219, so it barely finds any of the healthy recipes. Its test accuracy was 0.834, which sounds good until you remember that just guessing "not healthy" every time gets about 0.836. It also scored a near perfect F1 of 0.999 on the training data, meaning it mostly memorized the training recipes. Not a good model yet.

## Final Model
For the final model I kept the random forest and added four engineered features plus the rest of the numeric columns. My final model used 14 features.

I calculated each recipe's macros, meaning the share of calories from fat, carbs, protein, and sugar. The raw nutrition columns are per serving, so a big serving of anything looks high in everything, and the shares fix that. I converted the PDVs to grams using the FDA daily values of 78g fat, 50g sugar, 50g protein, and 275g carbs, then to calories, and divided by total calories. My EDA showed that healthy on Food.com mostly means low-fat, so the share of calories from fat should be a strong clue.

I also added the rest of the numeric columns. Fat and saturated fat were the biggest differences between healthy and non-healthy recipes found during EDA, and healthy recipes also had more carbs. I added `n_steps` and `minutes` since how involved a recipe is might say something about what kind of dish it is.

Final Model Features (type):
- `calories` (quantitative)
- `sugar_pdv` (quantitative)
- `protein_pdv` (quantitative)
- `sodium_pdv` (quantitative)
- `n_ingredients` (quantitative)
- `total_fat_pdv` (quantitative)
- `sat_fat_pdv` (quantitative)
- `carbs_pdv` (quantitative)
- `n_steps` (quantitative)
- `minutes` (quantitative)
- fat share of calories (quantitative, engineered)
- sugar share of calories (quantitative, engineered)
- protein share of calories (quantitative, engineered)
- carb share of calories (quantitative, engineered)

<br>

---

<br>

Since the baseline basically memorized the training data, I tuned one hyperparameter, `max_depth`, which limits how deep the trees can grow. Trees that are too shallow miss patterns, and trees that are too deep memorize the training data. I also set `class_weight='balanced'`. Only 16% of recipes are healthy, so without it the trees mostly learn to say "not healthy". `'balanced'` makes mistakes on healthy recipes count more, which helps the model find them.

I used `GridSearchCV` with 3-fold cross-validation on the training set only, scored by F1. The best depth was 15, which isn't at the edge of what I tried since it beat both 10 and 20.

| max_depth | Cross-Validated F1 |
|:--|--:|
| 15 | 0.624 |
| 10 | 0.620 |
| 5 | 0.605 |
| 20 | 0.604 |
| 30 | 0.524 |
| None | 0.496 |

On the same test set as the baseline, F1 went from 0.219 to 0.626 and accuracy went from 0.834 to 0.841. The final model also overfits a lot less than the baseline, with a train F1 of 0.733 compared to 0.626 on test, probably because its trees are capped at a depth of 15.

|               |   Baseline |   Final |
|:--------------|-----------:|--------:|
| Test Accuracy |      0.834 |   0.841 |
| Test F1       |      0.219 |   0.626 |

Most of the improvement comes from recall. The final model finds 81% of the healthy recipes instead of 14%. Precision went up a little too, from 0.48 to 0.51, so it isn't just calling everything healthy.

<iframe
  src="assets/final-model-confusion-matrix.html"
  width="620"
  height="520"
  frameborder="0"
  style="display: block; margin: 0 auto; border: 0;"
></iframe>

The model correctly labels 85% of non-healthy recipes and 81% of healthy ones. The trade-off from balancing the classes is that 15% of non-healthy recipes get called healthy, and since there are so many more non-healthy recipes, those false alarms are why precision is only about 0.51. Some of them might be recipes that really are healthy but the contributor just didn't tag them.

## Fairness Analysis

During EDA I found that healthy mostly means low-fat, not low-sugar, so healthy desserts are still pretty sugary. I wanted to see if that makes my final model worse at spotting healthy desserts than healthy recipes in general. There were 2,499 desserts and 14,258 other recipes in the test set.

**Group X:** Desserts

**Group Y:** All other recipes

**Evaluation Metric:** F1 score, with healthy as the positive class

**Null Hypothesis:** The model is fair. Its F1 for desserts and other recipes is about the same, and any difference is due to random chance.

**Alternative Hypothesis:** The model is unfair. Its F1 is lower for desserts than for other recipes.

**Test Statistic:** F1 (Other Recipes) − F1 (Desserts). Larger values favor the alternative.

**Significance Level:** α = 0.05

The model's F1 is 0.665 for desserts and 0.621 for other recipes, an observed difference of −0.043, so the model actually does a little better on desserts.

After running a permutation test with 10,000 simulations, I found a **p-value** of 0.990, which is much greater than our **significance level** of α = 0.05, and therefore we *fail to reject the null hypothesis*. There's no evidence that my final model does worse for desserts.

I created a visual representation of my analysis by plotting the observed statistic on a histogram of the permutations created during our permutation test.

<iframe
  src="assets/fairness-permutation.html"
  width="820"
  height="470"
  frameborder="0"
  style="display: block; margin: 0 auto; border: 0;"
></iframe>
