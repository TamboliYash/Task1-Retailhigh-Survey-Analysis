# Retailhigh customer survey analysis

**Task 1 · Data cleaning and exploratory analysis**  
Yash Tamboli

[Analysis notebook](Retailhigh_Survey_Data_Analysis.ipynb) · [Executive summary (PDF)](outputs/retailhigh_eda_summary.pdf) · [Cleaned survey (CSV)](outputs/processed/retailhigh_survey_cleaned.csv)

Which stores need attention first, and what do shoppers mention about their experience? This Python project examines 10,000 survey responses across six retail stores. It combines ratings with written comments to identify issues managers could investigate.

> All survey records and comments are synthetic. The findings demonstrate the analysis method and do not describe actual Retailhigh customers.

## Key findings

| Measure | Result | How to read it |
|---|---:|---|
| Customer satisfaction (CSAT) | 66.1% | 6,565 of 9,927 valid ratings were 4 or 5 out of 5. |
| Net Promoter Score (NPS) | +24.3 | Of 9,945 valid answers, 4,456 were promoters and 2,035 were detractors. |
| Average satisfaction | 3.87/5 | Mean of the valid overall ratings. |
| Written comments | 9,955 | 45 of the 10,000 responses had no comment. |

The measures point to different leaders. RH01 had the highest satisfaction rate (72.1%), while RH04 had the highest recommendation score (+33.8). RH03 ranked last on both measures, with 56.7% satisfaction and an NPS of +9.3.

![Satisfaction and recommendation scores across six stores](outputs/charts/02_store_csat_nps.png)

[Compare all six stores](outputs/store_metrics.csv) · [Review the overall figures](outputs/overall_metrics.json)

## What shoppers mentioned

Staff behaviour appeared in 2,616 comments (26.3%), followed by product quality in 2,089 (21.0%) and pricing and discounts in 1,834 (18.4%). A comment can mention multiple topics. A mention can express praise, criticism or a neutral observation.

![Most frequent themes in written survey comments](outputs/charts/05_feedback_themes.png)

[Read example comments](outputs/feedback_examples.csv) · [See theme counts](outputs/feedback_theme_counts.csv) · [Browse all 14 charts](outputs/charts/)

## Recommendations for a store manager

1. **Review RH03 first.** Compare staffing, product availability and checkout times with RH01 and RH04 during similar trading hours. Ask staff what differs before deciding what to change.
2. **Test clearer prices.** Pricing averaged 3.42 out of 5. Try clearer shelf labels and discount terms in one store and compare the next survey with an unchanged store.
3. **Measure checkout delays.** Checkout speed averaged 3.48 out of 5. Track waiting times during busy periods before changing staff schedules.
4. **Read the comments behind the counts.** Separate positive and negative staff feedback before choosing examples for training.

## Data preparation and scoring

The [raw file](data/input/retailhigh_survey_raw.csv) contains 10,030 rows. The script removes 30 duplicate response IDs and retains 10,000 unique responses. It standardises column names and category labels, checks dates, and marks invalid answers as missing. An unanswered question does not disqualify the entire response.

- **Valid ranges** are 18–100 for age, 1–5 for satisfaction ratings and 0–10 for recommendation scores. The script flags unusual ages within the valid range for review.
- **CSAT** divides the number of overall ratings of 4 or 5 by the number of valid overall ratings.
- **NPS** subtracts the percentage giving 0–6 from the percentage giving 9–10. Ratings of 7–8 remain in the overall count.
- **Feedback analysis** uses keyword rules to group topics and estimate whether comments are positive, negative or neutral/mixed.

[Data dictionary](outputs/codebook.csv) · [Data quality checks](outputs/data_quality_report.json) · [Full written analysis](outputs/eda_summary.md)

## Run the project

Use Python 3.12 and run commands from the folder containing this README. Keep the notebook alongside the `src` and `data` folders. It imports functions from [retailhigh_pipeline.py](src/retailhigh_pipeline.py).

### Run the script

```bash
python -m pip install -r requirements.txt
python src/retailhigh_pipeline.py --input data/input/retailhigh_survey_raw.csv --output outputs/rerun
```

The script writes a new cleaned dataset, charts, summary tables and report to `outputs/rerun/`. Check that the new results show 10,000 unique responses, 66.1% CSAT and +24.3 NPS.

### Explore the notebook

```bash
python -m pip install notebook
python -m notebook Retailhigh_Survey_Data_Analysis.ipynb
```

After installing the project requirements, run the cells in order. The notebook regenerates files in `outputs/`. Work in a copy to preserve the original outputs.

### Repeat the analysis

For a new, approved survey export, compare its columns with the data dictionary. Pass the new file to `--input` and a separate destination to `--output`. Keep confidential customer records and any resulting reports outside a public repository.

## Limitations

The synthetic comments use repeated templates. Keyword rules can miss context, sarcasm and unusual phrasing. Store differences suggest questions for further investigation. This analysis cannot establish what caused those differences or whether a proposed change would improve satisfaction.
