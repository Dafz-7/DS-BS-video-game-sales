import os
import re
import numpy as np
import pandas as pd
from fuzzywuzzy import fuzz, process

os.makedirs("data/processed", exist_ok=True)


def normalize_title(title):
    """Lowercase, remove trademark symbols/punctuation, and collapse spaces."""
    if pd.isna(title):
        return ""
    text = str(title).lower()
    text = re.sub(r"[™®©]", "", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def parse_steam_price(price_str):
    """Convert raw Steam price strings (Free, $19.99, Rp 135 999) into USD floats."""
    if pd.isna(price_str):
        return np.nan
    s = str(price_str).strip().lower()
    if not s or "free" in s or "demo" in s:
        return 0.0
    if "rp" in s:
        digits = re.sub(r"[^\d]", "", s)
        return round(float(digits) / 16000.0, 2) if digits else np.nan
    cleaned = re.sub(r"[^\d.]", "", s)
    try:
        return float(cleaned) if cleaned else np.nan
    except ValueError:
        return np.nan


def parse_vg_sales(sales_str):
    """Convert VGChartz sales strings ('20.32m', '500k', 'N/A') to millions float."""
    if pd.isna(sales_str):
        return np.nan
    s = str(sales_str).strip().lower()
    if s in ["", "n/a", "nan", "0.00m"]:
        return np.nan
    if s.endswith("m"):
        num = re.sub(r"[^\d.]", "", s)
        return float(num) if num else np.nan
    if s.endswith("k"):
        num = re.sub(r"[^\d.]", "", s)
        return round(float(num) / 1000.0, 4) if num else np.nan
    num = re.sub(r"[^\d.]", "", s)
    return float(num) if num else np.nan


def parse_vg_score(score_str):
    """Convert VGChartz critic score ('8.5' or 'N/A') to float."""
    if pd.isna(score_str):
        return np.nan
    s = str(score_str).strip().lower()
    if s in ["", "n/a", "nan"]:
        return np.nan
    try:
        return float(s)
    except ValueError:
        return np.nan


def parse_release_year(date_str):
    """Extract 4-digit release year from VGChartz dates like '17th Sep 13'."""
    if pd.isna(date_str):
        return np.nan
    s = str(date_str).strip()
    if not s or s.lower() == "n/a":
        return np.nan
    match_4 = re.search(r"(19\d{2}|20\d{2})", s)
    if match_4:
        return int(match_4.group(1))
    match_2 = re.search(r"\b(\d{2})$", s)
    if match_2:
        yy = int(match_2.group(1))
        return 2000 + yy if yy <= 26 else 1900 + yy
    return np.nan


def clean_steam(path="data/raw/steam_raw_rof.csv"):
    df = pd.read_csv(path)
    print(f"Loaded raw Steam rows: {len(df)}")

    df = df.dropna(subset=["steam_title"]).copy()
    df["clean_title"] = df["steam_title"].apply(normalize_title)
    df = df[df["clean_title"] != ""].drop_duplicates(subset=["clean_title"])

    df["initial_price_usd"] = df["initial_price_raw"].apply(parse_steam_price)
    df["current_price_usd"] = df["current_price_raw"].apply(parse_steam_price)
    df["positive_review_pct"] = pd.to_numeric(df["positive_review_pct"], errors="coerce")
    df["review_count"] = pd.to_numeric(df["review_count"], errors="coerce")
    df["genres"] = df["genres"].fillna("Unknown").replace("", "Unknown")

    keep_cols = [
        "steam_title", "clean_title", "initial_price_usd", "current_price_usd",
        "positive_review_pct", "review_count", "genres"
    ]
    print(f"Cleaned unique Steam titles: {len(df)}")
    return df[keep_cols]


def clean_vgchartz(path="data/raw/vgchartz_raw_ren.csv"):
    df = pd.read_csv(path)
    print(f"Loaded raw VGChartz rows: {len(df)}")

    df = df.dropna(subset=["vg_title"]).copy()
    df["clean_title"] = df["vg_title"].apply(normalize_title)
    df = df[df["clean_title"] != ""]

    df["global_sales_m"] = df["global_sales_raw"].apply(parse_vg_sales)
    df["critic_score"] = df["critic_score_raw"].apply(parse_vg_score)
    df["release_year"] = df["release_date_raw"].apply(parse_release_year)
    df["publisher"] = df["publisher"].replace(["N/A", "", np.nan], "Unknown").fillna("Unknown")
    df["platform"] = df["platform"].replace(["", np.nan], "Unknown").fillna("Unknown")

    # Drop rows missing target variable (global sales) before aggregation
    df = df.dropna(subset=["global_sales_m"])

    # Aggregate multi-platform SKUs into total global sales per unique game title
    agg_df = (
        df.groupby("clean_title", as_index=False)
        .agg(
            vg_title=("vg_title", "first"),
            global_sales_m=("global_sales_m", "sum"),
            platform_count=("platform", "nunique"),
            platforms=("platform", lambda x: ", ".join(sorted(set(x)))),
            publisher=("publisher", "first"),
            critic_score=("critic_score", "mean"),
            release_year=("release_year", "min"),
        )
    )
    agg_df["global_sales_m"] = agg_df["global_sales_m"].round(4)
    agg_df["critic_score"] = agg_df["critic_score"].round(2)

    print(f"Aggregated unique VGChartz titles with valid sales: {len(agg_df)}")
    return agg_df


def fuzzy_merge_datasets(steam_df, vg_df, threshold=85):
    print("\nStarting Entity Resolution (Exact + FuzzyWuzzy matching)...")
    vg_lookup = vg_df.set_index("clean_title").to_dict(orient="index")
    vg_titles = list(vg_lookup.keys())

    # Group VGChartz titles by first letter & approximate length to speed up FuzzyWuzzy
    buckets = {}
    for t in vg_titles:
        first_char = t[0] if t else ""
        buckets.setdefault(first_char, []).append(t)

    matched_rows = []
    exact_count = 0
    fuzzy_count = 0

    for _, s_row in steam_df.iterrows():
        s_clean = s_row["clean_title"]
        matched_key = None
        score = 0

        # Pass 1: Fast exact match on normalized string
        if s_clean in vg_lookup:
            matched_key = s_clean
            score = 100
            exact_count += 1
        else:
            # Pass 2: FuzzyWuzzy token_sort_ratio within same starting character & similar length
            candidates = [
                cand for cand in buckets.get(s_clean[0], [])
                if abs(len(cand) - len(s_clean)) <= 8
            ]
            if candidates:
                best = process.extractOne(s_clean, candidates, scorer=fuzz.token_sort_ratio)
                if best and best[1] >= threshold:
                    matched_key = best[0]
                    score = best[1]
                    fuzzy_count += 1

        if matched_key:
            v_data = vg_lookup[matched_key]
            combined = {
                "game_title": s_row["steam_title"],
                "vg_title": v_data["vg_title"],
                "match_score": score,
                "platform_count": v_data["platform_count"],
                "platforms": v_data["platforms"],
                "publisher": v_data["publisher"],
                "release_year": v_data["release_year"],
                "critic_score": v_data["critic_score"],
                "initial_price_usd": s_row["initial_price_usd"],
                "current_price_usd": s_row["current_price_usd"],
                "positive_review_pct": s_row["positive_review_pct"],
                "review_count": s_row["review_count"],
                "genres": s_row["genres"],
                "global_sales_m": v_data["global_sales_m"],
            }
            matched_rows.append(combined)

    merged_df = pd.DataFrame(matched_rows)
    print(f"Matches found -> Exact: {exact_count} | FuzzyWuzzy (>={threshold}%): {fuzzy_count} | Total: {len(merged_df)}")
    return merged_df


def finalize_dataset(df):
    # Remove duplicate VGChartz matches keeping highest match_score & review_count
    df = df.sort_values(by=["match_score", "review_count"], ascending=False)
    df = df.drop_duplicates(subset=["vg_title"], keep="first").copy()

    # Median imputation for missing numerical features
    num_cols_to_impute = [
        "release_year", "critic_score", "initial_price_usd",
        "current_price_usd", "positive_review_pct", "review_count"
    ]
    for col in num_cols_to_impute:
        median_val = df[col].median()
        df[col] = df[col].fillna(median_val)

    df["release_year"] = df["release_year"].astype(int)

    # Feature Engineering: Discount percentage & Binary Classification Target (Hit > 1.0M)
    df["discount_pct"] = np.where(
        df["initial_price_usd"] > 0,
        ((df["initial_price_usd"] - df["current_price_usd"]) / df["initial_price_usd"]).clip(0, 1).round(4),
        0.0,
    )
    df["hit_status"] = (df["global_sales_m"] > 1.0).astype(int)

    output_path = "data/processed/merged_games_clean.csv"
    df.to_csv(output_path, index=False)

    print("\n================ FINAL MERGED DATASET SUMMARY ================")
    print(f"Final Shape (rows, columns): {df.shape}")
    print(f"Hit Games (>1.0M sales): {df['hit_status'].sum()} | Non-Hit Games: {(df['hit_status'] == 0).sum()}")
    print("\nRemaining Missing Values:")
    print(df.isnull().sum()[df.isnull().sum() > 0])
    print("\nSample 5 Rows:")
    print(df[["game_title", "platform_count", "current_price_usd", "positive_review_pct", "global_sales_m", "hit_status"]].head(5).to_string(index=False))
    print(f"\nSaved cleanly to: {output_path}")


if __name__ == "__main__":
    steam_clean = clean_steam()
    vg_clean = clean_vgchartz()
    merged = fuzzy_merge_datasets(steam_clean, vg_clean, threshold=85)
    finalize_dataset(merged)