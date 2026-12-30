# Retailhigh - Survey Data Analysis (Stage 1: Data Cleaning & EDA)

**Data status:** synthetic demonstration data. Generated with fixed seed 20261201 for reproducibility. Synthetic results are for demonstration only and must not be represented as actual Retailhigh customer research.

## 1. Project and dataset overview
The cleaned dataset contains **10,000 unique responses**. The raw file contained 10,030 rows; 30 duplicate response IDs were removed. The pipeline retains a response when only an individual field is missing or invalid.
The date range is 2026-09-01 to 2026-11-30. Branches represented: 6.
**Customer profile:** median age 38 years; gender counts: Male 4,902, Female 4,585, Prefer not to say 278, Non-binary 200, <NA> 35. Most common visit frequency: Weekly.

## 2. Cleaning performed
Column names were standardised to snake_case; text categories were trimmed and normalised; dates and numeric fields were converted to appropriate types; duplicate response IDs were removed; ages outside 18-100, Likert ratings outside 1-5 and recommendation scores outside 0-10 were set to missing. Age IQR review flagged 21 valid-range values for inspection; they were retained. Missing answers were not imputed. The data-quality JSON records the counts for review.

## 3. Customer satisfaction and recommendation
- **CSAT:** 66.1%, calculated as ratings 4 or 5 divided by 9,927 valid overall-satisfaction responses.
- **Average overall satisfaction:** 3.87/5.
- **NPS:** 24.3, calculated as promoter percentage (scores 9-10) minus detractor percentage (scores 0-6), using 9,945 valid recommendation scores. Passives (7-8) are included in the denominator but not added/subtracted.
- **Dimension ratings:** lowest average: Pricing (3.42/5); highest average: Overall satisfaction (3.87/5).

## 4. Branch comparison
The branch-level output is in `store_metrics.csv`. Compare CSAT and NPS alongside each branch's valid-response counts; small sample sizes can make branch scores less stable.

## 5. Open-text feedback
The text workflow normalises case and whitespace, then applies transparent keyword rules for multi-label themes and a small lexicon for a high-level sentiment indicator. It analysed 9,955 non-missing feedback comments. Themes can overlap, so theme percentages may sum to more than 100%.
The most frequently detected theme was **Staff behaviour** (2,616 mentions; 26.3% of comments). Theme counts and percentages are in `feedback_theme_counts.csv`.
Rule-based sentiment labels: Positive: 5,617, Negative: 2,379, Neutral / mixed: 1,959. These are approximate keyword indicators, not a validated sentiment model.
Frequent words after basic text normalisation: quality (1998), good (1357), items (1291), service (1239), staff (1096), checkout (1041), helpful (1009), prices (988), fresh (987), visit (985).

### Anonymised example comments
- **Product quality (Positive):** "Fresh produce and good-quality items today."
- **Product availability (Negative):** "Several everyday items were out of stock."
- **Pricing and discounts (Positive):** "Prices felt fair and the weekly discounts were useful."
- **Staff behaviour (Neutral / mixed):** "Staff interaction was normal during this visit."
- **Checkout delays (Positive):** "Fast billing with very little waiting."

## 6. Recommended management actions
1. Prioritise improvements to pricing (mean rating 3.42/5). Review branch-level drivers before changing operating procedures.
2. Conduct a focused service review at RH03, which has the lowest observed CSAT (56.7% from 1635 valid ratings). Compare staffing, stock and checkout conditions with stronger branches.
3. Investigate the most frequently mentioned feedback theme, staff behaviour (2616 mentions; 26.3% of comments). Validate individual comments before assigning root causes.
4. Review peak-hour queue management because checkout speed averages 3.48/5. Consider queue monitoring and flexible counter coverage.
5. Review price communication and promotion clarity. Pricing satisfaction averages 3.42/5; test clearer shelf labels and targeted offers before broad price changes.

## 7. Limitations and assumptions
This is a synthetic demonstration dataset, not a statistically representative sample of real customers. The synthetic feedback is templated. The age-validity rule assumes an adult customer survey (18+). Likert coding assumes 1=Very dissatisfied through 5=Very satisfied. NPS and CSAT use separate valid-response denominators. Keyword theme and sentiment classification can miss context, sarcasm, spelling variants or multiple meanings. Correlations are descriptive and do not establish causation.

## 8. Re-run the analysis next month
Place the next month's CSV or Excel file in `data/input/` and run: `python src/retailhigh_pipeline.py --input data/input/next_month.csv`. The pipeline will recreate the cleaned data, metrics, charts, codebook and summary under `outputs/`.