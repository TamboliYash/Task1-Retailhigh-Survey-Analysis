"""Retailhigh synthetic survey analytics pipeline.

This project uses synthetic demonstration data unless a real input file is supplied.
Run from the project root:
    python src/retailhigh_pipeline.py --generate-synthetic
    python src/retailhigh_pipeline.py --input data/input/your_next_month.csv
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "data" / "input" / "retailhigh_survey_raw.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "outputs"
RANDOM_SEED = 20261201
LIKERT_COLUMNS = [
    "product_quality", "product_variety", "pricing_satisfaction",
    "staff_behaviour", "checkout_speed", "store_cleanliness",
    "overall_satisfaction",
]
NUMERIC_COLUMNS = ["customer_age", "recommendation_score"] + LIKERT_COLUMNS
TEXT_COLUMNS = ["store_id", "gender", "visit_frequency", "customer_feedback"]
REQUIRED_COLUMNS = [
    "response_id", "response_date", "store_id", "customer_age", "gender",
    "visit_frequency", *LIKERT_COLUMNS, "recommendation_score", "customer_feedback",
]
DIMENSION_LABELS = {
    "overall_satisfaction": "Overall satisfaction",
    "product_quality": "Product quality",
    "product_variety": "Product variety",
    "pricing_satisfaction": "Pricing",
    "staff_behaviour": "Staff behaviour",
    "checkout_speed": "Checkout speed",
    "store_cleanliness": "Store cleanliness",
}
THEME_KEYWORDS = {
    "Product quality": ["fresh", "quality", "spoiled", "damaged", "stale", "produce", "taste"],
    "Product availability": ["out of stock", "stock", "available", "availability", "missing item", "shelf", "selection", "variety"],
    "Pricing and discounts": ["price", "prices", "pricing", "expensive", "cheap", "discount", "discounts", "offer", "offers", "cost", "value", "fair"],
    "Staff behaviour": ["staff", "cashier", "employee", "employees", "friendly", "rude", "helpful", "unhelpful"],
    "Checkout delays": ["queue", "checkout", "waiting", "wait", "slow", "billing", "counter"],
    "Store cleanliness": ["clean", "dirty", "cleanliness", "floor", "shelf", "tidy", "hygiene"],
    "Customer service": ["customer service", "service desk", "complaint", "issue", "assistance", "resolved", "support"],
    "Overall shopping experience": ["shopping", "experience", "convenient", "pleasant", "frustrating", "overall"],
}
POSITIVE_TERMS = ["good", "great", "excellent", "fresh", "friendly", "helpful", "quick", "fast", "smooth", "clean", "fair", "reasonable", "pleasant", "convenient", "useful", "easy", "satisfied", "well", "available", "tidy", "neat", "polite", "enjoyable", "resolved", "little waiting", "no waiting"]
NEGATIVE_TERMS = ["bad", "poor", "spoiled", "damaged", "stale", "high", "expensive", "unhelpful", "rude", "slow", "long", "waiting", "dirty", "frustrating", "missing", "stockout", "out of stock", "not resolved", "inconsistent"]
STOPWORDS = set("a an and are as at be been but by for from had has have i in is it its of on or our the their them there this to today was were with my me we you your during about some few most very not too much little than then also could would should".split())
LIKERT_TEXT_MAP = {
    "very dissatisfied": 1, "dissatisfied": 2, "neither satisfied nor dissatisfied": 3,
    "neutral": 3, "neither": 3, "satisfied": 4, "very satisfied": 5,
    "strongly disagree": 1, "disagree": 2, "neither agree nor disagree": 3,
    "agree": 4, "strongly agree": 5,
}


def _to_likert(latent: np.ndarray, noise: np.ndarray) -> np.ndarray:
    """Convert a continuous satisfaction tendency to a 1-5 Likert response."""
    return np.clip(np.rint(3.45 + latent + noise), 1, 5).astype(int)


def generate_synthetic_survey(n_rows: int = 10_000, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Generate realistic, explicitly synthetic customer survey rows."""
    if n_rows < 10_000:
        raise ValueError("The project specification requires at least 10,000 generated responses.")
    rng = np.random.default_rng(seed)
    store_ids = np.array(["RH01", "RH02", "RH03", "RH04", "RH05", "RH06"])
    store_effects = {"RH01": 0.22, "RH02": 0.05, "RH03": -0.20, "RH04": 0.15, "RH05": -0.08, "RH06": 0.00}
    stores = rng.choice(store_ids, n_rows, p=[0.19, 0.17, 0.16, 0.18, 0.15, 0.15])
    effect = np.array([store_effects[s] for s in stores])
    age = np.clip(np.rint(rng.normal(38, 13, n_rows)), 18, 78).astype(int)
    gender = rng.choice(["Male", "Female", "Non-binary", "Prefer not to say"], n_rows, p=[0.49, 0.46, 0.02, 0.03])
    visit_freq = rng.choice(["Daily", "Weekly", "Monthly", "First-time"], n_rows, p=[0.12, 0.52, 0.27, 0.09])

    # A shared latent score creates realistic correlation among experience ratings.
    overall_latent = rng.normal(0.12, 0.78, n_rows) + effect
    price_pressure = np.where(age < 30, -0.12, 0.02) + rng.normal(0, 0.22, n_rows)
    quality = _to_likert(overall_latent + 0.10, rng.normal(0, 0.72, n_rows))
    variety = _to_likert(overall_latent - 0.05, rng.normal(0, 0.78, n_rows))
    pricing = _to_likert(overall_latent + price_pressure - 0.12, rng.normal(0, 0.85, n_rows))
    staff = _to_likert(overall_latent + 0.08, rng.normal(0, 0.78, n_rows))
    checkout = _to_likert(overall_latent - 0.08, rng.normal(0, 0.88, n_rows))
    cleanliness = _to_likert(overall_latent + 0.04, rng.normal(0, 0.72, n_rows))
    overall_score = _to_likert((quality + variety + pricing + staff + checkout + cleanliness - 18) / 6 * 0.75 + overall_latent * 0.50, rng.normal(0, 0.52, n_rows))
    promoter_latent = (overall_score - 3) * 1.10 + overall_latent * 0.70 + rng.normal(0, 1.25, n_rows)
    recommendation = np.clip(np.rint(7.1 + promoter_latent), 0, 10).astype(int)

    theme_names = list(THEME_KEYWORDS)
    theme_weights = np.array([0.13, 0.15, 0.17, 0.13, 0.15, 0.10, 0.09, 0.08])
    theme_weights = theme_weights / theme_weights.sum()
    theme_choice = rng.choice(theme_names, n_rows, p=theme_weights)
    theme_to_col = {
        "Product quality": quality,
        "Product availability": variety,
        "Pricing and discounts": pricing,
        "Staff behaviour": staff,
        "Checkout delays": checkout,
        "Store cleanliness": cleanliness,
        "Customer service": staff,
        "Overall shopping experience": overall_score,
    }
    positive_templates = {
        "Product quality": ["Fresh produce and good-quality items today.", "The products were fresh and quality was excellent.", "Good quality groceries and fresh fruit."],
        "Product availability": ["Most items were in stock and easy to find.", "Good product variety and the items I needed were available.", "Shelves were well stocked during my visit."],
        "Pricing and discounts": ["Prices felt fair and the weekly discounts were useful.", "Good value for money and helpful offers.", "The prices were reasonable for the quality."],
        "Staff behaviour": ["Staff were friendly and helpful when I needed assistance.", "The employees were polite and welcoming.", "A staff member helped me quickly and courteously."],
        "Checkout delays": ["Checkout was quick and the queue moved smoothly.", "Fast billing with very little waiting.", "The cashier was quick and checkout was easy."],
        "Store cleanliness": ["The store was clean and the aisles were tidy.", "Clean floors and well-organised shelves.", "The shopping area looked neat and hygienic."],
        "Customer service": ["Customer service handled my question well.", "The service desk was helpful and resolved my issue.", "I received helpful assistance from customer service."],
        "Overall shopping experience": ["Shopping was convenient and pleasant today.", "A good overall shopping experience.", "My visit was easy and enjoyable."],
    }
    negative_templates = {
        "Product quality": ["Some produce did not seem fresh and quality was inconsistent.", "A few items were damaged and the quality was poor.", "The fruit looked stale and product quality needs improvement."],
        "Product availability": ["Several everyday items were out of stock.", "The product I needed was missing from the shelf.", "Some shelves were empty and availability was poor."],
        "Pricing and discounts": ["Prices were high and offers were limited.", "Some products felt expensive for their quality.", "The cost was too high and discounts were unclear."],
        "Staff behaviour": ["Staff seemed unhelpful when I asked for assistance.", "The employee was rude and did not listen.", "Staff behaviour was poor during my visit."],
        "Checkout delays": ["The checkout queue was long and service was slow.", "I spent too much time waiting at the billing counter.", "Checkout was slow because several counters were closed."],
        "Store cleanliness": ["The floor and shelves needed better cleaning.", "The store looked dirty in a few areas.", "Cleanliness was poor near the produce section."],
        "Customer service": ["My issue was not resolved by customer service.", "The service desk was unhelpful and my complaint remained open.", "I waited for assistance but received poor customer service."],
        "Overall shopping experience": ["The shopping experience was frustrating today.", "My visit was inconvenient and below expectations.", "The overall experience was poor and needs improvement."],
    }
    neutral_templates = {
        "Product quality": ["Product quality was acceptable but could be more consistent.", "The groceries were average in quality."],
        "Product availability": ["Some items were available, while a few were missing.", "Product selection was reasonable but not complete."],
        "Pricing and discounts": ["Prices were average compared with other nearby shops.", "The offers were okay, but nothing special."],
        "Staff behaviour": ["Staff interaction was normal during this visit.", "The staff experience was average."],
        "Checkout delays": ["The checkout wait was moderate.", "Billing took an ordinary amount of time."],
        "Store cleanliness": ["The store was reasonably clean.", "Cleanliness was acceptable during my visit."],
        "Customer service": ["Customer service was adequate for my request.", "The service desk response was average."],
        "Overall shopping experience": ["The shopping experience was average overall.", "My visit was okay, with some room for improvement."],
    }
    comments: List[str] = []
    for i, theme in enumerate(theme_choice):
        associated_rating = theme_to_col[theme][i]
        # Lower ratings make a negative comment more likely; higher ratings make a positive comment more likely.
        p_positive = float(np.clip(0.18 + 0.15 * (associated_rating - 1), 0.18, 0.78))
        draw = rng.random()
        if draw < p_positive:
            comment = rng.choice(positive_templates[theme])
        elif draw < p_positive + 0.16:
            comment = rng.choice(neutral_templates[theme])
        else:
            comment = rng.choice(negative_templates[theme])
        if rng.random() < 0.14:
            secondary = rng.choice([t for t in theme_names if t != theme])
            comment += " " + rng.choice(positive_templates[secondary] + negative_templates[secondary])
        comments.append(comment)

    dates = pd.to_datetime("2026-09-01") + pd.to_timedelta(rng.integers(0, 91, n_rows), unit="D")
    df = pd.DataFrame({
        "Response_ID": [f"RH-{i+1:06d}" for i in range(n_rows)],
        "Response_Date": dates,
        "Store_ID": stores,
        "Customer_Age": age,
        "Gender": gender,
        "Visit_Frequency": visit_freq,
        "Product_Quality": quality,
        "Product_Variety": variety,
        "Pricing_Satisfaction": pricing,
        "Staff_Behaviour": staff,
        "Checkout_Speed": checkout,
        "Store_Cleanliness": cleanliness,
        "Overall_Satisfaction": overall_score,
        "Recommendation_Score": recommendation,
        "Customer_Feedback": comments,
    })
    return df


def add_documented_quality_issues(df: pd.DataFrame, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Add small, intentional issues so the cleaning workflow can demonstrate handling them."""
    rng = np.random.default_rng(seed + 1)
    raw = df.copy()
    raw["Response_Date"] = raw["Response_Date"].astype("object")
    # Casing and whitespace inconsistencies in text categories.
    idx = rng.choice(raw.index, size=120, replace=False)
    raw.loc[idx[:40], "Gender"] = raw.loc[idx[:40], "Gender"].astype(str).str.upper()
    raw.loc[idx[40:80], "Visit_Frequency"] = raw.loc[idx[40:80], "Visit_Frequency"].astype(str).str.lower()
    raw.loc[idx[80:], "Store_ID"] = " " + raw.loc[idx[80:], "Store_ID"].astype(str).str.lower() + " "
    # Missing answers: keep rows and leave these values missing after cleaning.
    for col, count in [("Customer_Age", 45), ("Gender", 35), ("Product_Quality", 55), ("Pricing_Satisfaction", 65), ("Overall_Satisfaction", 70), ("Recommendation_Score", 50), ("Customer_Feedback", 45)]:
        chosen = rng.choice(raw.index, size=count, replace=False)
        raw.loc[chosen, col] = np.nan
    # Invalid values, deliberately outside valid survey ranges.
    raw.loc[rng.choice(raw.index, 4, replace=False), "Customer_Age"] = -2
    raw.loc[rng.choice(raw.index, 4, replace=False), "Customer_Age"] = 130
    for col in LIKERT_COLUMNS:
        source_col = "_".join(part.capitalize() for part in col.split("_"))
        raw.loc[rng.choice(raw.index, 2, replace=False), source_col] = 6
        raw.loc[rng.choice(raw.index, 1, replace=False), source_col] = 0
    raw.loc[rng.choice(raw.index, 3, replace=False), "Recommendation_Score"] = 12
    raw.loc[rng.choice(raw.index, 2, replace=False), "Recommendation_Score"] = -1
    # Bad dates are parsed to missing by the cleaning function.
    raw.loc[rng.choice(raw.index, 3, replace=False), "Response_Date"] = "not_a_date"
    # Add 30 exact duplicate rows (same response ID), which should be removed.
    raw = pd.concat([raw, raw.iloc[:30].copy()], ignore_index=True)
    return raw


def standardise_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [re.sub(r"[^a-z0-9]+", "_", str(c).strip().lower()).strip("_") for c in df.columns]
    return df


def clean_survey_data(raw_df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Clean data without dropping whole rows for isolated missing/invalid answers."""
    df = standardise_columns(raw_df)
    missing_columns = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_columns:
        raise ValueError("Input file is missing required columns: " + ", ".join(missing_columns))

    raw_rows = int(len(df))
    duplicate_count = int(df["response_id"].astype(str).duplicated(keep="first").sum())
    df = df.drop_duplicates(subset=["response_id"], keep="first").copy()

    # Date parsing: malformed dates become NaT and remain visible for quality review.
    df["response_date"] = pd.to_datetime(df["response_date"], errors="coerce")

    # Normalise text fields.
    for col in ["store_id", "gender", "visit_frequency", "customer_feedback"]:
        df[col] = df[col].astype("string").str.strip()
        df[col] = df[col].replace({"": pd.NA, "nan": pd.NA, "None": pd.NA, "<NA>": pd.NA})

    df["store_id"] = df["store_id"].str.upper()
    gender_map = {
        "male": "Male", "m": "Male", "female": "Female", "f": "Female",
        "non-binary": "Non-binary", "nonbinary": "Non-binary", "other": "Other",
        "prefer not to say": "Prefer not to say", "prefer_not_to_say": "Prefer not to say",
    }
    df["gender"] = df["gender"].str.lower().map(gender_map).fillna(df["gender"].where(df["gender"].isna(), "Other"))
    freq_map = {
        "daily": "Daily", "every day": "Daily", "weekly": "Weekly", "once a week": "Weekly",
        "monthly": "Monthly", "once a month": "Monthly", "first-time": "First-time", "first time": "First-time",
    }
    df["visit_frequency"] = df["visit_frequency"].str.lower().map(freq_map).fillna(df["visit_frequency"].str.title())

    # Numeric conversion and range validation. Invalid values are set to missing, not guessed.
    invalid_counts: Dict[str, int] = {}
    for col in NUMERIC_COLUMNS:
        if col in LIKERT_COLUMNS:
            text_values = df[col].astype("string").str.strip().str.lower()
            mapped_values = text_values.map(LIKERT_TEXT_MAP)
            numeric_values = pd.to_numeric(df[col], errors="coerce")
            df[col] = numeric_values.fillna(mapped_values)
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        if col == "customer_age":
            invalid = df[col].notna() & ~df[col].between(18, 100)
        elif col == "recommendation_score":
            invalid = df[col].notna() & ~df[col].between(0, 10)
        else:
            invalid = df[col].notna() & ~df[col].between(1, 5)
        invalid_counts[col] = int(invalid.sum())
        df.loc[invalid, col] = np.nan
        # Keep age, Likert and recommendation values nullable numeric.
        df[col] = df[col].astype("float64")

    # Collapse repeated whitespace in free text; keep original meaning and punctuation.
    df["customer_feedback"] = df["customer_feedback"].str.replace(r"\s+", " ", regex=True).str.strip()
    df["customer_feedback"] = df["customer_feedback"].replace("", pd.NA)

    # Keep a visible provenance marker. Never confuse generated responses with actual customer data.
    if "data_origin" not in df.columns:
        df["data_origin"] = "provided_input"
    df["data_origin"] = df["data_origin"].fillna("provided_input")

    # Place consistent column order first, then preserve any extra columns.
    ordered = REQUIRED_COLUMNS + [c for c in df.columns if c not in REQUIRED_COLUMNS]
    df = df[ordered].reset_index(drop=True)

    age_values = df["customer_age"].dropna()
    if len(age_values):
        age_q1, age_q3 = age_values.quantile([0.25, 0.75])
        age_iqr = age_q3 - age_q1
        age_iqr_outliers = int(((age_values < age_q1 - 1.5 * age_iqr) | (age_values > age_q3 + 1.5 * age_iqr)).sum())
    else:
        age_iqr_outliers = 0
    quality = {
        "raw_rows": raw_rows,
        "clean_rows": int(len(df)),
        "duplicate_response_ids_removed": duplicate_count,
        "invalid_values_set_missing": invalid_counts,
        "age_iqr_outliers_flagged_not_removed": age_iqr_outliers,
        "missing_values_after_cleaning": {c: int(v) for c, v in df.isna().sum().items() if int(v) > 0},
        "unique_response_ids": int(df["response_id"].nunique()),
    }
    return df, quality


def clean_feedback(text: object) -> str:
    if pd.isna(text):
        return ""
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def classify_themes(text: str) -> List[str]:
    """Classify a comment into themes; distinguish missing text from uncategorised text."""
    # Missing/blank comments are not feedback themes. Keep their status explicit
    # in feedback_classification.csv, but exclude them from theme frequency counts.
    if not text or not str(text).strip():
        return ["Not available"]

    found = []
    padded = f" {text} "
    for theme, keywords in THEME_KEYWORDS.items():
        if any((kw in text) if " " in kw else (f" {kw} " in padded) for kw in keywords):
            found.append(theme)
    # "Other" is reserved for a real comment that did not match any known theme.
    return found or ["Other / general feedback"]


def classify_sentiment(text: str) -> str:
    if not text:
        return "Not available"
    def has_term(term: str) -> bool:
        if " " in term:
            return term in text
        return re.search(r"\b" + re.escape(term) + r"\b", text) is not None
    pos = sum(1 for term in POSITIVE_TERMS if has_term(term))
    neg = sum(1 for term in NEGATIVE_TERMS if has_term(term))
    # Context guard: phrases such as "little waiting" are positive, not negative.
    if "little waiting" in text or "no waiting" in text:
        neg = max(0, neg - 1)
    if pos > neg:
        return "Positive"
    if neg > pos:
        return "Negative"
    return "Neutral / mixed"


def calculate_metrics(df: pd.DataFrame) -> Tuple[Dict[str, object], pd.DataFrame]:
    score = df["recommendation_score"].dropna()
    total_nps = int(score.shape[0])
    promoters = int((score >= 9).sum())
    passives = int(score.between(7, 8).sum())
    detractors = int((score <= 6).sum())
    nps = ((promoters / total_nps) - (detractors / total_nps)) * 100 if total_nps else np.nan

    sat = df["overall_satisfaction"].dropna()
    total_csat = int(sat.shape[0])
    satisfied = int((sat >= 4).sum())
    csat = (satisfied / total_csat) * 100 if total_csat else np.nan

    overall = {
        "total_cleaned_responses": int(len(df)),
        "valid_recommendation_responses": total_nps,
        "promoters": promoters,
        "passives": passives,
        "detractors": detractors,
        "promoter_pct": promoters / total_nps * 100 if total_nps else np.nan,
        "passive_pct": passives / total_nps * 100 if total_nps else np.nan,
        "detractor_pct": detractors / total_nps * 100 if total_nps else np.nan,
        "nps": nps,
        "valid_overall_satisfaction_responses": total_csat,
        "satisfied_responses": satisfied,
        "csat_pct": csat,
        "average_overall_satisfaction": float(sat.mean()) if total_csat else np.nan,
    }

    rows = []
    for store, g in df.groupby("store_id", dropna=False):
        s = g["recommendation_score"].dropna()
        s_total = len(s)
        s_nps = ((s.ge(9).sum() / s_total) - (s.le(6).sum() / s_total)) * 100 if s_total else np.nan
        o = g["overall_satisfaction"].dropna()
        o_total = len(o)
        o_csat = (o.ge(4).sum() / o_total * 100) if o_total else np.nan
        rows.append({
            "store_id": store,
            "responses": int(len(g)),
            "valid_nps_responses": int(s_total),
            "nps": float(s_nps) if pd.notna(s_nps) else np.nan,
            "valid_csat_responses": int(o_total),
            "csat_pct": float(o_csat) if pd.notna(o_csat) else np.nan,
            "average_satisfaction": float(o.mean()) if o_total else np.nan,
        })
    store_metrics = pd.DataFrame(rows).sort_values("store_id")
    return overall, store_metrics


def build_codebook() -> pd.DataFrame:
    rows = [
        ("response_id", "Unique response identifier", "Text", "Unique ID such as RH-000001", "Not applicable"),
        ("response_date", "Date the survey response was recorded", "Date", "YYYY-MM-DD", "Invalid dates become missing"),
        ("store_id", "Supermarket branch identifier", "Category", "RH01-RH06 in the synthetic example", "Trimmed and standardised to uppercase"),
        ("customer_age", "Customer age in years", "Integer / nullable numeric", "18-100 accepted", "Outside 18-100 becomes missing"),
        ("gender", "Self-reported gender category", "Category", "Male; Female; Non-binary; Other; Prefer not to say", "Text categories standardised"),
        ("visit_frequency", "How often the customer visits", "Category", "Daily; Weekly; Monthly; First-time", "Text categories standardised"),
    ]
    for c in LIKERT_COLUMNS:
        label = c.replace("_", " ").title()
        rows.append((c, label + " satisfaction rating", "Ordinal numeric", "1=Very dissatisfied; 2=Dissatisfied; 3=Neither; 4=Satisfied; 5=Very satisfied", "Only values 1-5 accepted; invalid values become missing"))
    rows.extend([
        ("recommendation_score", "Likelihood to recommend the store", "Integer / nullable numeric", "0-10; 0=Not at all likely; 10=Extremely likely", "Only values 0-10 accepted"),
        ("customer_feedback", "Open-ended customer comment", "Text", "Free text", "Whitespace normalised; missing comments retained as missing"),
        ("data_origin", "Provenance label for the row", "Category", "synthetic or provided_input", "Marks whether data is synthetic or externally supplied"),
    ])
    return pd.DataFrame(rows, columns=["column_name", "description", "data_type", "valid_values_or_codes", "cleaning_rule"])


def _save_chart(path: Path) -> None:
    plt.tight_layout()
    plt.savefig(path, dpi=170, bbox_inches="tight")
    plt.close()


def create_eda_charts(df: pd.DataFrame, store_metrics: pd.DataFrame, theme_counts: pd.DataFrame, feedback_rows: pd.DataFrame, charts_dir: Path) -> List[Path]:
    charts_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", font_scale=0.92)
    paths: List[Path] = []

    fig, ax = plt.subplots(figsize=(8, 4.5))
    order = [1, 2, 3, 4, 5]
    counts = df["overall_satisfaction"].value_counts().reindex(order, fill_value=0)
    ax.bar(counts.index.astype(str), counts.values)
    ax.set(title="Overall customer satisfaction distribution", xlabel="Overall satisfaction (1-5)", ylabel="Number of valid responses")
    p = charts_dir / "01_overall_satisfaction.png"; _save_chart(p); paths.append(p)

    # CSAT is a percentage (0-100); NPS is a points score (-100 to +100).
    # Use separate y-axes so the chart does not imply that both metrics share a unit.
    fig, ax_csat = plt.subplots(figsize=(8, 4.8))
    ax_nps = ax_csat.twinx()
    x = np.arange(len(store_metrics))
    width = 0.36
    bars_csat = ax_csat.bar(
        x - width/2, store_metrics["csat_pct"], width, label="CSAT (%)"
    )
    bars_nps = ax_nps.bar(
        x + width/2, store_metrics["nps"], width, label="NPS (points)"
    )
    ax_csat.set_ylim(0, 100)
    ax_nps.set_ylim(-100, 100)
    ax_nps.axhline(0, linewidth=0.8, color="gray")
    ax_csat.set_xticks(x, store_metrics["store_id"])
    ax_csat.set(
        title="Branch-level CSAT and NPS comparison",
        xlabel="Store branch",
        ylabel="CSAT (%)",
    )
    ax_nps.set_ylabel("NPS (points)")
    ax_csat.legend(
        [bars_csat, bars_nps], ["CSAT (%)", "NPS (points)"], loc="upper left"
    )
    p = charts_dir / "02_store_csat_nps.png"; _save_chart(p); paths.append(p)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    means = df[LIKERT_COLUMNS].mean().sort_values()
    labels = [DIMENSION_LABELS.get(c, c.replace("_", " ").title()) if c in DIMENSION_LABELS else c.replace("_", " ").title() for c in means.index]
    ax.barh(labels, means.values)
    ax.set_xlim(1, 5)
    ax.set(title="Average rating by experience dimension", xlabel="Average rating (1-5)", ylabel="Experience dimension")
    p = charts_dir / "03_dimension_averages.png"; _save_chart(p); paths.append(p)

    corr_cols = LIKERT_COLUMNS + ["recommendation_score"]
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(df[corr_cols].corr(), annot=True, fmt=".2f", cmap="vlag", center=0, vmin=-1, vmax=1, ax=ax)
    ax.set(title="Correlation between satisfaction dimensions and recommendation")
    p = charts_dir / "04_correlation_heatmap.png"; _save_chart(p); paths.append(p)

    fig, ax = plt.subplots(figsize=(8, 4.8))
    if not theme_counts.empty:
        plot_data = theme_counts.sort_values("mentions", ascending=True)
        ax.barh(plot_data["theme"], plot_data["mentions"])
    ax.set(title="Customer feedback themes (multi-label counts)", xlabel="Number of comments mentioning theme", ylabel="Theme")
    p = charts_dir / "05_feedback_themes.png"; _save_chart(p); paths.append(p)

    fig, ax = plt.subplots(figsize=(7, 4))
    sentiment_counts = feedback_rows.loc[feedback_rows["feedback_clean"].ne(""), "feedback_sentiment"].value_counts()
    if len(sentiment_counts):
        ax.bar(sentiment_counts.index.astype(str), sentiment_counts.values)
    ax.set(title="Rule-based feedback sentiment overview", xlabel="Sentiment label", ylabel="Number of comments")
    ax.tick_params(axis="x", rotation=12)
    p = charts_dir / "06_feedback_sentiment.png"; _save_chart(p); paths.append(p)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    freq = df["visit_frequency"].value_counts(dropna=False).sort_values(ascending=False)
    ax.bar(freq.index.astype(str), freq.values)
    ax.set(title="Customer visit frequency", xlabel="Visit frequency", ylabel="Number of responses")
    ax.tick_params(axis="x", rotation=12)
    p = charts_dir / "07_visit_frequency.png"; _save_chart(p); paths.append(p)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    age = df["customer_age"].dropna()
    ax.hist(age, bins=14, edgecolor="white")
    ax.set(title="Customer age distribution", xlabel="Age (years)", ylabel="Number of valid responses")
    p = charts_dir / "08_age_distribution.png"; _save_chart(p); paths.append(p)

    # Donut chart: NPS categories among valid recommendation responses.
    valid_rec = df["recommendation_score"].dropna()
    nps_mix = pd.Series({"Promoters (9-10)": int((valid_rec >= 9).sum()), "Passives (7-8)": int(valid_rec.between(7, 8).sum()), "Detractors (0-6)": int((valid_rec <= 6).sum())})
    fig, ax = plt.subplots(figsize=(6.5, 4.8))
    if nps_mix.sum() > 0:
        ax.pie(nps_mix.values, labels=nps_mix.index, autopct="%1.1f%%", startangle=90, wedgeprops={"width": 0.42})
    ax.set(title="NPS response mix (donut chart)")
    p = charts_dir / "09_nps_mix_donut.png"; _save_chart(p); paths.append(p)

    # Box plots are useful for seeing spread and unusual rating distributions.
    fig, ax = plt.subplots(figsize=(9, 5))
    box_values = [df[c].dropna().values for c in LIKERT_COLUMNS]
    box_labels = [c.replace("_", " ").title().replace("Satisfaction", "Sat.") for c in LIKERT_COLUMNS]
    ax.boxplot(box_values, tick_labels=box_labels, showfliers=True)
    ax.set(title="Spread of Likert satisfaction ratings", xlabel="Survey dimension", ylabel="Rating (1-5)")
    ax.tick_params(axis="x", rotation=25)
    p = charts_dir / "10_likert_boxplots.png"; _save_chart(p); paths.append(p)

    # 100% stacked bars show sentiment composition by branch.
    sentiment_by_store = feedback_rows[feedback_rows["feedback_clean"].ne("")].pivot_table(index="store_id", columns="feedback_sentiment", values="response_id", aggfunc="count", fill_value=0)
    if len(sentiment_by_store):
        sentiment_pct = sentiment_by_store.div(sentiment_by_store.sum(axis=1), axis=0) * 100
        fig, ax = plt.subplots(figsize=(8, 4.8))
        bottom = np.zeros(len(sentiment_pct))
        for col in [c for c in ["Positive", "Neutral / mixed", "Negative"] if c in sentiment_pct.columns]:
            vals = sentiment_pct[col].values
            ax.bar(sentiment_pct.index.astype(str), vals, bottom=bottom, label=col)
            bottom += vals
        ax.set(title="Feedback sentiment mix by store (100% stacked)", xlabel="Store branch", ylabel="Share of classified comments (%)", ylim=(0, 100))
        ax.legend()
        p = charts_dir / "11_store_sentiment_stacked.png"; _save_chart(p); paths.append(p)

    # Histogram and donut both complement the headline NPS result.
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(valid_rec, bins=np.arange(-0.5, 11.5, 1), edgecolor="white")
    ax.set(title="Recommendation score distribution", xlabel="Recommendation score (0-10)", ylabel="Number of valid responses", xticks=range(0, 11))
    p = charts_dir / "12_recommendation_histogram.png"; _save_chart(p); paths.append(p)

    # Donut chart for customer visit mix.
    fig, ax = plt.subplots(figsize=(6.5, 4.8))
    if freq.sum() > 0:
        ax.pie(freq.values, labels=freq.index.astype(str), autopct="%1.1f%%", startangle=90, wedgeprops={"width": 0.42})
    ax.set(title="Customer visit frequency mix")
    p = charts_dir / "13_visit_frequency_donut.png"; _save_chart(p); paths.append(p)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    gender_counts = df["gender"].fillna("Missing").value_counts()
    ax.bar(gender_counts.index.astype(str), gender_counts.values)
    ax.set(title="Respondent gender distribution", xlabel="Gender category", ylabel="Number of responses")
    ax.tick_params(axis="x", rotation=12)
    p = charts_dir / "14_gender_distribution.png"; _save_chart(p); paths.append(p)

    return paths


def analyse_feedback(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.DataFrame]:
    out = df.copy()
    out["feedback_clean"] = out["customer_feedback"].apply(clean_feedback)
    out["feedback_sentiment"] = out["feedback_clean"].apply(classify_sentiment)
    out["feedback_themes"] = out["feedback_clean"].apply(classify_themes)
    comment_rows = out[out["feedback_clean"].ne("")].copy()
    expanded = comment_rows[["response_id", "feedback_themes"]].explode("feedback_themes")
    theme_counts = expanded.groupby("feedback_themes").size().rename("mentions").reset_index().rename(columns={"feedback_themes": "theme"})
    denominator = int(len(comment_rows))
    theme_counts["pct_of_comments"] = theme_counts["mentions"] / denominator * 100 if denominator else np.nan
    sentiment_counts = comment_rows["feedback_sentiment"].value_counts()
    tokens = [token for token in " ".join(comment_rows["feedback_clean"]).split() if token not in STOPWORDS and len(token) > 2]
    word_series = pd.Series(tokens).value_counts().head(25) if tokens else pd.Series(dtype="int64")
    frequent_words = word_series.rename_axis("word").reset_index(name="count")
    return out, theme_counts.sort_values("mentions", ascending=False), sentiment_counts, frequent_words


def build_feedback_examples(feedback_df: pd.DataFrame) -> pd.DataFrame:
    """Select one anonymised representative synthetic/provided comment per detected theme."""
    rows = []
    valid = feedback_df[feedback_df["feedback_clean"].ne("")].copy()
    for theme in list(THEME_KEYWORDS) + ["Other / general feedback"]:
        matches = valid[valid["feedback_themes"].apply(lambda themes: theme in themes)]
        if len(matches):
            # Prefer comments classified under only this theme, avoiding examples that could be misread as another category.
            specific = matches[matches["feedback_themes"].apply(len).eq(1)]
            selected = (specific if len(specific) else matches).iloc[0]
            rows.append({"theme": theme, "sentiment_label": selected["feedback_sentiment"], "example_comment": str(selected["customer_feedback"])})
    return pd.DataFrame(rows, columns=["theme", "sentiment_label", "example_comment"])


def _business_recommendations(df: pd.DataFrame, store_metrics: pd.DataFrame, theme_counts: pd.DataFrame) -> List[str]:
    dim_means = df[LIKERT_COLUMNS].mean().dropna().sort_values()
    recs: List[str] = []
    if len(dim_means):
        low_col = dim_means.index[0]
        low_label = DIMENSION_LABELS.get(low_col, low_col.replace("_", " ").title())
        recs.append(f"Prioritise improvements to {low_label.lower()} (mean rating {dim_means.iloc[0]:.2f}/5). Review branch-level drivers before changing operating procedures.")
    if not store_metrics.empty and store_metrics["csat_pct"].notna().any():
        weakest = store_metrics.loc[store_metrics["csat_pct"].idxmin()]
        recs.append(f"Conduct a focused service review at {weakest['store_id']}, which has the lowest observed CSAT ({weakest['csat_pct']:.1f}% from {int(weakest['valid_csat_responses'])} valid ratings). Compare staffing, stock and checkout conditions with stronger branches.")
    if not theme_counts.empty:
        top = theme_counts.iloc[0]
        recs.append(f"Investigate the most frequently mentioned feedback theme, {top['theme'].lower()} ({int(top['mentions'])} mentions; {top['pct_of_comments']:.1f}% of comments). Validate individual comments before assigning root causes.")
    if "checkout_speed" in df and df["checkout_speed"].notna().any():
        checkout_mean = df["checkout_speed"].mean()
        if checkout_mean < 3.5:
            recs.append(f"Review peak-hour queue management because checkout speed averages {checkout_mean:.2f}/5. Consider queue monitoring and flexible counter coverage.")
        else:
            recs.append(f"Maintain the current checkout process while monitoring peak-time waits; checkout speed averages {checkout_mean:.2f}/5 in this dataset.")
    if "pricing_satisfaction" in df and df["pricing_satisfaction"].notna().any():
        pricing_mean = df["pricing_satisfaction"].mean()
        recs.append(f"Review price communication and promotion clarity. Pricing satisfaction averages {pricing_mean:.2f}/5; test clearer shelf labels and targeted offers before broad price changes.")
    while len(recs) < 5:
        recs.append("Track CSAT, NPS and feedback themes monthly using the same definitions so management can distinguish persistent issues from one-month variation.")
    return recs[:5]


def build_demographic_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    age = df["customer_age"].dropna()
    rows.append({"group": "Customer age", "category": "Median", "count": int(age.notna().sum()), "value": float(age.median()) if len(age) else np.nan})
    for col in ["gender", "visit_frequency"]:
        counts = df[col].fillna("Missing").value_counts(dropna=False)
        total = counts.sum()
        for category, count in counts.items():
            rows.append({"group": col, "category": str(category), "count": int(count), "value": float(count / total * 100) if total else np.nan})
    return pd.DataFrame(rows)


def _make_summary_text(df: pd.DataFrame, quality: Dict[str, object], metrics: Dict[str, object], store_metrics: pd.DataFrame, theme_counts: pd.DataFrame, sentiment_counts: pd.Series, frequent_words: pd.DataFrame, feedback_examples: pd.DataFrame, recommendations: List[str]) -> str:
    origin = "synthetic demonstration data" if (df["data_origin"].astype(str) == "synthetic").all() else "provided input data (check the source before reporting externally)"
    nps_text = f"{metrics['nps']:.1f}" if pd.notna(metrics["nps"]) else "not available"
    csat_text = f"{metrics['csat_pct']:.1f}%" if pd.notna(metrics["csat_pct"]) else "not available"
    avg_text = f"{metrics['average_overall_satisfaction']:.2f}/5" if pd.notna(metrics["average_overall_satisfaction"]) else "not available"
    top_theme = theme_counts.iloc[0] if not theme_counts.empty else None
    dim = df[LIKERT_COLUMNS].mean().sort_values()
    low_dimension = f"{DIMENSION_LABELS.get(dim.index[0], dim.index[0])} ({dim.iloc[0]:.2f}/5)" if len(dim) else "not available"
    high_dimension = f"{DIMENSION_LABELS.get(dim.index[-1], dim.index[-1])} ({dim.iloc[-1]:.2f}/5)" if len(dim) else "not available"
    out = [
        "# Retailhigh - Survey Data Analysis (Stage 1: Data Cleaning & EDA)",
        "",
        f"**Data status:** {origin}. Generated with fixed seed {RANDOM_SEED} for reproducibility. Synthetic results are for demonstration only and must not be represented as actual Retailhigh customer research.",
        "",
        "## 1. Project and dataset overview",
        f"The cleaned dataset contains **{len(df):,} unique responses**. The raw file contained {quality['raw_rows']:,} rows; {quality['duplicate_response_ids_removed']:,} duplicate response IDs were removed. The pipeline retains a response when only an individual field is missing or invalid.",
        f"The date range is {df['response_date'].min().date() if df['response_date'].notna().any() else 'not available'} to {df['response_date'].max().date() if df['response_date'].notna().any() else 'not available'}. Branches represented: {df['store_id'].nunique(dropna=True)}.",
        f"**Customer profile:** median age {df['customer_age'].median():.0f} years; gender counts: " + ", ".join(f"{k} {int(v):,}" for k, v in df["gender"].value_counts(dropna=False).items()) + ". Most common visit frequency: " + str(df["visit_frequency"].mode().iloc[0] if df["visit_frequency"].notna().any() else "not available") + ".",
        "",
        "## 2. Cleaning performed",
        f"Column names were standardised to snake_case; text categories were trimmed and normalised; dates and numeric fields were converted to appropriate types; duplicate response IDs were removed; ages outside 18-100, Likert ratings outside 1-5 and recommendation scores outside 0-10 were set to missing. Age IQR review flagged {quality.get('age_iqr_outliers_flagged_not_removed', 0)} valid-range values for inspection; they were retained. Missing answers were not imputed. The data-quality JSON records the counts for review.",
        "",
        "## 3. Customer satisfaction and recommendation",
        f"- **CSAT:** {csat_text}, calculated as ratings 4 or 5 divided by {metrics['valid_overall_satisfaction_responses']:,} valid overall-satisfaction responses.",
        f"- **Average overall satisfaction:** {avg_text}.",
        f"- **NPS:** {nps_text}, calculated as promoter percentage (scores 9-10) minus detractor percentage (scores 0-6), using {metrics['valid_recommendation_responses']:,} valid recommendation scores. Passives (7-8) are included in the denominator but not added/subtracted.",
        f"- **Dimension ratings:** lowest average: {low_dimension}; highest average: {high_dimension}.",
        "",
        "## 4. Branch comparison",
        "The branch-level output is in `store_metrics.csv`. Compare CSAT and NPS alongside each branch's valid-response counts; small sample sizes can make branch scores less stable.",
        "",
        "## 5. Open-text feedback",
        f"The text workflow normalises case and whitespace, then applies transparent keyword rules for multi-label themes and a small lexicon for a high-level sentiment indicator. It analysed {int(df['customer_feedback'].notna().sum()):,} non-missing feedback comments. Themes can overlap, so theme percentages may sum to more than 100%.",
    ]
    if top_theme is not None:
        out.append(f"The most frequently detected theme was **{top_theme['theme']}** ({int(top_theme['mentions']):,} mentions; {top_theme['pct_of_comments']:.1f}% of comments). Theme counts and percentages are in `feedback_theme_counts.csv`.")
    if len(sentiment_counts):
        out.append("Rule-based sentiment labels: " + ", ".join(f"{k}: {int(v):,}" for k, v in sentiment_counts.items()) + ". These are approximate keyword indicators, not a validated sentiment model.")
    if len(frequent_words):
        out.append("Frequent words after basic text normalisation: " + ", ".join(f"{r.word} ({int(r['count'])})" for _, r in frequent_words.head(10).iterrows()) + ".")
    out.extend(["", "### Anonymised example comments"])
    for _, example in feedback_examples.head(5).iterrows():
        out.append(f"- **{example['theme']} ({example['sentiment_label']}):** \"{example['example_comment']}\"")
    out.extend(["", "## 6. Recommended management actions"])
    out.extend([f"{i}. {r}" for i, r in enumerate(recommendations, start=1)])
    out.extend([
        "",
        "## 7. Limitations and assumptions",
        "This is a synthetic demonstration dataset, not a statistically representative sample of real customers. The synthetic feedback is templated. The age-validity rule assumes an adult customer survey (18+). Likert coding assumes 1=Very dissatisfied through 5=Very satisfied. NPS and CSAT use separate valid-response denominators. Keyword theme and sentiment classification can miss context, sarcasm, spelling variants or multiple meanings. Correlations are descriptive and do not establish causation.",
        "",
        "## 8. Re-run the analysis next month",
        "Place the next month's CSV or Excel file in `data/input/` and run: `python src/retailhigh_pipeline.py --input data/input/next_month.csv`. The pipeline will recreate the cleaned data, metrics, charts, codebook and summary under `outputs/`.",
    ])
    return "\n".join(out)


def create_pdf_report(pdf_path: Path, metrics: Dict[str, object], quality: Dict[str, object], store_metrics: pd.DataFrame, theme_counts: pd.DataFrame, recommendations: List[str], charts_dir: Path, data_origin: str, demographic_summary: pd.DataFrame, feedback_examples: pd.DataFrame) -> None:
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_LEFT
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak, KeepTogether
    from xml.sax.saxutils import escape

    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(pdf_path), pagesize=A4, rightMargin=15*mm, leftMargin=15*mm, topMargin=13*mm, bottomMargin=13*mm)
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="Subtle", parent=styles["Normal"], fontSize=8, leading=10, textColor=colors.HexColor("#536273")))
    styles.add(ParagraphStyle(name="SmallBody", parent=styles["BodyText"], fontSize=8.4, leading=11, spaceAfter=3))
    styles.add(ParagraphStyle(name="Section", parent=styles["Heading2"], fontSize=11, leading=13, textColor=colors.HexColor("#17324D"), spaceBefore=7, spaceAfter=4))
    story = []
    story.append(Paragraph("Retailhigh | Survey Data Analysis", styles["Title"]))
    story.append(Paragraph("Stage 1: Data Cleaning & Exploratory Data Analysis", styles["Heading2"]))
    story.append(Paragraph(f"Data status: <b>{data_origin}</b>. Synthetic results are demonstration-only and are not actual Retailhigh customer responses.", styles["Subtle"]))
    story.append(Spacer(1, 5))

    cards = [
        ["Clean responses", f"{metrics['total_cleaned_responses']:,}"],
        ["CSAT", f"{metrics['csat_pct']:.1f}%" if pd.notna(metrics["csat_pct"]) else "N/A"],
        ["NPS", f"{metrics['nps']:.1f}" if pd.notna(metrics["nps"]) else "N/A"],
        ["Avg. satisfaction", f"{metrics['average_overall_satisfaction']:.2f}/5" if pd.notna(metrics["average_overall_satisfaction"]) else "N/A"],
    ]
    kpi_table = Table([[Paragraph(f"<b>{k}</b><br/><font size=15>{v}</font>", styles["BodyText"]) for k, v in cards]], colWidths=[43*mm]*4)
    kpi_table.setStyle(TableStyle([("BACKGROUND", (0,0), (-1,-1), colors.HexColor("#EEF3F8")), ("BOX", (0,0), (-1,-1), 0.5, colors.HexColor("#D5DEE8")), ("INNERGRID", (0,0), (-1,-1), 0.4, colors.white), ("VALIGN", (0,0), (-1,-1), "MIDDLE"), ("LEFTPADDING", (0,0), (-1,-1), 8), ("TOPPADDING", (0,0), (-1,-1), 7), ("BOTTOMPADDING", (0,0), (-1,-1), 7)]))
    story.append(kpi_table)

    story.append(Paragraph("Dataset and cleaning", styles["Section"]))
    story.append(Paragraph(f"The raw dataset contained {quality['raw_rows']:,} rows. The cleaning step removed {quality['duplicate_response_ids_removed']:,} duplicate response IDs and retained {quality['clean_rows']:,} unique responses. Invalid ages, Likert answers and recommendation scores were converted to missing values; isolated missing answers were not used as a reason to drop an entire response. Numeric validity: age 18-100, Likert 1-5, recommendation 0-10.", styles["SmallBody"]))
    age_row = demographic_summary[(demographic_summary["group"] == "Customer age") & (demographic_summary["category"] == "Median")]
    median_age = float(age_row["value"].iloc[0]) if len(age_row) else np.nan
    gender_rows = demographic_summary[demographic_summary["group"] == "gender"]
    gender_profile = ", ".join(f"{r['category']}: {int(r['count']):,}" for _, r in gender_rows.iterrows())
    visit_rows = demographic_summary[demographic_summary["group"] == "visit_frequency"]
    top_visit = visit_rows.sort_values("count", ascending=False).iloc[0]["category"] if len(visit_rows) else "not available"
    story.append(Paragraph("Customer profile", styles["Section"]))
    story.append(Paragraph(f"Median valid age: {median_age:.0f} years. Gender response counts: {escape(gender_profile)}. Most common visit frequency: {escape(str(top_visit))}.", styles["SmallBody"]))
    story.append(Paragraph("Metric definitions", styles["Section"]))
    story.append(Paragraph(f"CSAT = share of valid overall-satisfaction scores equal to 4 or 5 ({metrics['satisfied_responses']:,}/{metrics['valid_overall_satisfaction_responses']:,}). NPS = promoter share (9-10) minus detractor share (0-6), with {metrics['valid_recommendation_responses']:,} valid recommendation scores; passives (7-8) remain in the denominator.", styles["SmallBody"]))

    story.append(Paragraph("Branch performance", styles["Section"]))
    data = [["Store", "Responses", "Valid CSAT", "CSAT", "Valid NPS", "NPS"]]
    for _, row in store_metrics.iterrows():
        data.append([str(row["store_id"]), f"{int(row['responses']):,}", f"{int(row['valid_csat_responses']):,}", f"{row['csat_pct']:.1f}%" if pd.notna(row['csat_pct']) else "N/A", f"{int(row['valid_nps_responses']):,}", f"{row['nps']:.1f}" if pd.notna(row['nps']) else "N/A"])
    table = Table(data, colWidths=[24*mm, 27*mm, 26*mm, 23*mm, 26*mm, 20*mm], repeatRows=1)
    table.setStyle(TableStyle([("BACKGROUND", (0,0), (-1,0), colors.HexColor("#17324D")), ("TEXTCOLOR", (0,0), (-1,0), colors.white), ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"), ("FONTSIZE", (0,0), (-1,-1), 7.5), ("GRID", (0,0), (-1,-1), 0.35, colors.HexColor("#CFD8E3")), ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, colors.HexColor("#F5F8FB")]), ("ALIGN", (1,1), (-1,-1), "RIGHT"), ("TOPPADDING", (0,0), (-1,-1), 4), ("BOTTOMPADDING", (0,0), (-1,-1), 4)]))
    story.append(table)
    story.append(Spacer(1, 5))
    chart1 = charts_dir / "02_store_csat_nps.png"
    if chart1.exists():
        story.append(Image(str(chart1), width=165*mm, height=88*mm))

    story.append(PageBreak())
    story.append(Paragraph("Customer feedback and actions", styles["Heading1"]))
    story.append(Paragraph("Open-text feedback was cleaned for case and whitespace. Theme matching uses transparent keyword rules and allows one comment to match multiple themes; therefore theme percentages can add to more than 100%. Sentiment is a simple lexicon indicator, not a validated NLP model.", styles["SmallBody"]))
    if not theme_counts.empty:
        theme_data = [["Theme", "Mentions", "% of comments"]]
        for _, row in theme_counts.head(8).iterrows():
            theme_data.append([row["theme"], f"{int(row['mentions']):,}", f"{row['pct_of_comments']:.1f}%"])
        tt = Table(theme_data, colWidths=[82*mm, 35*mm, 35*mm], repeatRows=1)
        tt.setStyle(TableStyle([("BACKGROUND", (0,0), (-1,0), colors.HexColor("#17324D")), ("TEXTCOLOR", (0,0), (-1,0), colors.white), ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"), ("FONTSIZE", (0,0), (-1,-1), 8), ("GRID", (0,0), (-1,-1), 0.35, colors.HexColor("#CFD8E3")), ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, colors.HexColor("#F5F8FB")]), ("TOPPADDING", (0,0), (-1,-1), 4), ("BOTTOMPADDING", (0,0), (-1,-1), 4)]))
        story.append(tt)
    chart2 = charts_dir / "05_feedback_themes.png"
    if chart2.exists():
        story.append(Spacer(1, 4))
        story.append(Image(str(chart2), width=165*mm, height=70*mm))
    if not feedback_examples.empty:
        story.append(Paragraph("Anonymised example comments", styles["Section"]))
        for _, example in feedback_examples.head(3).iterrows():
            example_text = escape(str(example["example_comment"]))
            story.append(Paragraph(f"<b>{escape(str(example['theme']))} ({escape(str(example['sentiment_label']))}):</b> {example_text}", styles["SmallBody"]))
    story.append(Paragraph("Evidence-led recommendations", styles["Section"]))
    for i, rec in enumerate(recommendations, 1):
        story.append(Paragraph(f"{i}. {rec}", styles["SmallBody"]))
    story.append(Paragraph("Limitations", styles["Section"]))
    story.append(Paragraph("The included demonstration data are synthetic and templated. The results must not be presented as real customer findings. Actual management decisions require a real, representative survey. Keyword-based text labels can miss context, sarcasm and spelling variations. Correlation does not establish causation. Store comparisons should be interpreted alongside sample sizes.", styles["SmallBody"]))

    def footer(canvas, doc_obj):
        canvas.saveState()
        canvas.setFont("Helvetica", 7)
        canvas.setFillColor(colors.HexColor("#718096"))
        canvas.drawString(15*mm, 7*mm, "Retailhigh Stage 1 | Synthetic demonstration unless stated otherwise")
        canvas.drawRightString(A4[0]-15*mm, 7*mm, f"Page {doc_obj.page}")
        canvas.restoreState()
    doc.build(story, onFirstPage=footer, onLaterPages=footer)


def run_pipeline(input_path: Path | str, output_dir: Path | str = DEFAULT_OUTPUT) -> Dict[str, object]:
    input_path = Path(input_path)
    output_dir = Path(output_dir)
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    if input_path.suffix.lower() == ".csv":
        raw = pd.read_csv(input_path)
    elif input_path.suffix.lower() in {".xlsx", ".xls"}:
        raw = pd.read_excel(input_path)
    else:
        raise ValueError("Supported input formats are .csv, .xlsx and .xls")

    # Data origin is read from file where available. Synthetic demo file carries this marker.
    if "Data_Origin" in raw.columns:
        raw["Data_Origin"] = raw["Data_Origin"].fillna("provided_input")
    elif "data_origin" not in raw.columns:
        raw["Data_Origin"] = "provided_input"

    clean, quality = clean_survey_data(raw)
    # Preserve the source label; only the provided demonstration CSV is synthetic.
    if "data_origin" in raw.columns or "Data_Origin" in raw.columns:
        source_col = "data_origin" if "data_origin" in raw.columns else "Data_Origin"
        source_label = str(raw[source_col].dropna().iloc[0]) if raw[source_col].notna().any() else "provided_input"
        clean["data_origin"] = source_label
    else:
        clean["data_origin"] = "provided_input"

    output_dir.mkdir(parents=True, exist_ok=True)
    charts_dir = output_dir / "charts"
    processed_dir = output_dir / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    # Codebook and cleaned export.
    codebook = build_codebook()
    codebook.to_csv(output_dir / "codebook.csv", index=False)
    clean.to_csv(processed_dir / "retailhigh_survey_cleaned.csv", index=False)

    metrics, store_metrics = calculate_metrics(clean)
    store_metrics.to_csv(output_dir / "store_metrics.csv", index=False)
    build_demographic_summary(clean).to_csv(output_dir / "demographic_summary.csv", index=False)
    with open(output_dir / "data_quality_report.json", "w", encoding="utf-8") as f:
        json.dump(quality, f, indent=2, default=str)
    with open(output_dir / "overall_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, default=lambda x: None if pd.isna(x) else float(x))

    feedback_df, theme_counts, sentiment_counts, frequent_words = analyse_feedback(clean)
    feedback_examples = build_feedback_examples(feedback_df)
    feedback_examples.to_csv(output_dir / "feedback_examples.csv", index=False)
    theme_counts.to_csv(output_dir / "feedback_theme_counts.csv", index=False)
    sentiment_counts.rename_axis("sentiment").reset_index(name="comments").to_csv(output_dir / "feedback_sentiment_counts.csv", index=False)
    frequent_words.to_csv(output_dir / "frequent_feedback_words.csv", index=False)
    feedback_df[["response_id", "feedback_clean", "feedback_sentiment", "feedback_themes"]].assign(
        feedback_themes=lambda x: x["feedback_themes"].apply(lambda v: "; ".join(v))
    ).to_csv(output_dir / "feedback_classification.csv", index=False)

    recommendations = _business_recommendations(clean, store_metrics, theme_counts)
    demographic_summary = build_demographic_summary(clean)
    chart_paths = create_eda_charts(clean, store_metrics, theme_counts, feedback_df, charts_dir)
    summary = _make_summary_text(clean, quality, metrics, store_metrics, theme_counts, sentiment_counts, frequent_words, feedback_examples, recommendations)
    (output_dir / "eda_summary.md").write_text(summary, encoding="utf-8")
    create_pdf_report(output_dir / "retailhigh_eda_summary.pdf", metrics, quality, store_metrics, theme_counts, recommendations, charts_dir, str(clean["data_origin"].iloc[0]) if len(clean) else "unknown", demographic_summary, feedback_examples)

    # Compact run manifest supports auditability and monthly reruns.
    manifest = {
        "input_file": str(input_path),
        "output_directory": str(output_dir),
        "raw_rows": int(len(raw)),
        "clean_rows": int(len(clean)),
        "data_origin": str(clean["data_origin"].iloc[0]) if len(clean) else "unknown",
        "nps": float(metrics["nps"]) if pd.notna(metrics["nps"]) else None,
        "csat_pct": float(metrics["csat_pct"]) if pd.notna(metrics["csat_pct"]) else None,
        "charts_created": [p.name for p in chart_paths],
    }
    (output_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {"clean": clean, "quality": quality, "metrics": metrics, "store_metrics": store_metrics, "theme_counts": theme_counts, "sentiment_counts": sentiment_counts, "recommendations": recommendations, "manifest": manifest}


def main() -> None:
    parser = argparse.ArgumentParser(description="Retailhigh survey cleaning, EDA and monthly automation pipeline")
    parser.add_argument("--input", type=str, default=str(DEFAULT_INPUT), help="CSV or Excel survey file")
    parser.add_argument("--output", type=str, default=str(DEFAULT_OUTPUT), help="Output folder")
    parser.add_argument("--generate-synthetic", action="store_true", help="Generate 10,000+ synthetic rows with demo data-quality issues before analysis")
    parser.add_argument("--rows", type=int, default=10_000, help="Number of generated synthetic responses (minimum 10,000)")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED, help="Fixed random seed for repeatability")
    args = parser.parse_args()

    input_path = Path(args.input)
    if args.generate_synthetic:
        base = generate_synthetic_survey(args.rows, args.seed)
        raw = add_documented_quality_issues(base, args.seed)
        raw["Data_Origin"] = "synthetic"
        input_path.parent.mkdir(parents=True, exist_ok=True)
        raw.to_csv(input_path, index=False)
        print(f"Generated synthetic raw dataset: {input_path} ({len(raw):,} rows including intentional duplicates)")
    result = run_pipeline(input_path, Path(args.output))
    m = result["metrics"]
    print("\nRetailhigh pipeline completed successfully.")
    print(f"Clean responses: {len(result['clean']):,}")
    print(f"CSAT: {m['csat_pct']:.1f}% (n={m['valid_overall_satisfaction_responses']:,})" if pd.notna(m['csat_pct']) else "CSAT: unavailable")
    print(f"NPS: {m['nps']:.1f} (n={m['valid_recommendation_responses']:,})" if pd.notna(m['nps']) else "NPS: unavailable")
    print(f"Outputs: {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
