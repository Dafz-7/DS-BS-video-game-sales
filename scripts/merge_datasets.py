import os  # library module for filesystem and directory operations
import re  # library module for regex cleaning (titles, prices, sales, dates)
import numpy as np  # library used for np.nan missing values and math
import pandas as pd  # ibrary for loading, cleaning, grouping, and saving CSVs
from fuzzywuzzy import fuzz, process  # Fuzzy string matching to pair Steam and VGChartz titles

# Create the output directory "data/processed" if it does not already exist
os.makedirs("data/processed", exist_ok=True)

# regex: [...], anything inside that bracket means 'NOT'
def normalize_title(title):
    """Lowercase, remove trademark symbols/punctuation, and collapse spaces."""
    # Return empty string if title is missing (NaN)
    if pd.isna(title):
        return ""
    # Convert to lowercase (e.g. "Grand Theft Auto® V" -> "grand theft auto® v")
    text = str(title).lower()
    # Remove trademark and copyright symbols
    text = re.sub(r"[™®©]", "", text)
    # Replace any non-alphanumeric character (punctuation like ":", "-", "'") with a space
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    # Collapse multiple spaces into one and trim leading/trailing spaces
    text = re.sub(r"\s+", " ", text).strip()
    return text


def parse_steam_price(price_str):
    """Convert raw Steam price strings (Free, $19.99, Rp 135 999) into USD floats."""
    # Return NaN if the price value is missing
    if pd.isna(price_str):
        return np.nan
    # Convert to string, trim whitespace, and lowercase
    s = str(price_str).strip().lower()
    # Treat empty strings, "free", or "demo" as 0 (in Rupiah)
    if not s or "free" in s or "demo" in s:
        return 0.0
    # Handle Indonesian Rupiah prices (e.g. "Rp 135 999")
    if "rp" in s:
        # [^\d] means "anything that is NOT a digit" (removes "rp", spaces, dots, commas -> "135999")
        digits = re.sub(r"[^\d]", "", s)
        # Convert IDR to USD (approx. 16,000 IDR = 1 USD) and round to 2 decimals
        # return NaN if no digits
        return round(float(digits) / 16000.0, 2) if digits else np.nan
    # For USD/other currencies, keep only digits and decimal points (e.g. "$19.99" -> "19.99")
    cleaned = re.sub(r"[^\d.]", "", s)
    # Safely convert cleaned string to float (e.g. "19.99" -> 19.99), or NaN if empty/invalid (e.g. ".")
    try:
        return float(cleaned) if cleaned else np.nan
    except ValueError:
        return np.nan


def parse_vg_sales(sales_str):
    """Convert VGChartz sales strings ('20.32m', '500k', 'N/A') to millions float."""
    # Return NaN if the sales value is missing
    if pd.isna(sales_str):
        return np.nan
    # Convert to string, trim whitespace, and lowercase
    s = str(sales_str).strip().lower()
    # Treat empty, "n/a", "nan", or "0.00m" (zero tracked sales) as missing (NaN)
    if s in ["", "n/a", "nan", "0.00m"]:
        return np.nan
    # If ending in "m" (millions, e.g. "20.32m"), strip non-numeric chars and return as float
    if s.endswith("m"):
        # keep only digits and decimal points (e.g. "$19.99" -> "19.99")
        num = re.sub(r"[^\d.]", "", s)
        return float(num) if num else np.nan
    # If ending in "k" (thousands, e.g. "500k"), divide by 1,000 to convert to millions (0.5)
    if s.endswith("k"):
        # keep only digits and decimal points (e.g. "$19.99" -> "19.99")
        num = re.sub(r"[^\d.]", "", s)
        return round(float(num) / 1000.0, 4) if num else np.nan
    # Fallback: if no "m" or "k" suffix, keep only digits/decimal and convert to float
    # keep only digits and decimal points (e.g. "$19.99" -> "19.99")
    num = re.sub(r"[^\d.]", "", s)
    return float(num) if num else np.nan


def parse_vg_score(score_str):
    """Convert VGChartz critic score ('8.5' or 'N/A') to float."""
    # Return NaN if the score value is missing
    if pd.isna(score_str):
        return np.nan
    # Convert to string, trim whitespace, and lowercase
    s = str(score_str).strip().lower()
    # Treat empty, "n/a", or "nan" as missing (NaN)
    if s in ["", "n/a", "nan"]:
        return np.nan
    # Safely convert the score string to float (e.g. "8.5" -> 8.5), or NaN if invalid
    try:
        return float(s)
    except ValueError:
        return np.nan


def parse_release_year(date_str):
    """Extract 4-digit release year from VGChartz dates like '17th Sep 13'."""
    # Return NaN if the date value is missing
    if pd.isna(date_str):
        return np.nan
    # Convert to string and trim whitespace
    s = str(date_str).strip()
    # Return NaN if empty or "N/A"
    if not s or s.lower() == "n/a":
        return np.nan
    # First check if a full 4-digit year (1900–2099) is already in the string:
    # 19\d{2} (1900-1999) OR 20\d{2} (2000-2099), captured in group(1)
    match_4 = re.search(r"(19\d{2}|20\d{2})", s)
    if match_4:
        return int(match_4.group(1))
    # Otherwise, match a 2-digit year at the end (e.g. "13" in "17th Sep 13")
    match_2 = re.search(r"\b(\d{2})$", s)
    if match_2:
        yy = int(match_2.group(1))
        # Convert 2-digit year: less than or equal to 26 will be added by 2000 (e.g. 13 -> 2013), while more than 26 will be added by 1900 (e.g. 98 -> 1998)
        # it is not possible that a game is released in farther than 2026, otherwise that would be illogical.
        return 2000 + yy if yy <= 26 else 1900 + yy
    # Return NaN if no year pattern matched
    return np.nan


def clean_steam(path="data/raw/steam_raw.csv"):
    """Load and clean the raw Steam CSV: normalize titles, parse prices/reviews, and deduplicate."""
    # Load the raw Steam CSV into a pandas DataFrame
    df = pd.read_csv(path)
    print(f"Loaded raw Steam rows: {len(df)}")

    # Drop any rows missing a title; .copy() makes it an independent DataFrame
    # (instead of a slice/view) so adding columns below doesn't trigger SettingWithCopyWarning
    df = df.dropna(subset=["steam_title"]).copy()
    # Create a standardized lowercase title for matching with VGChartz
    df["clean_title"] = df["steam_title"].apply(normalize_title)
    # Remove rows with empty normalized titles, and drop near-duplicates
    # (e.g. "Game: Edition" and "Game™ Edition" both normalize to "game edition")
    df = df[df["clean_title"] != ""].drop_duplicates(subset=["clean_title"])

    # Parse raw price strings (Free, $19.99, Rp 135 999) into USD floats
    df["initial_price_usd"] = df["initial_price_raw"].apply(parse_steam_price)
    df["current_price_usd"] = df["current_price_raw"].apply(parse_steam_price)
    # Ensure review % and review count are numeric (using errors="coerce", invalid values will become NaN)
    df["positive_review_pct"] = pd.to_numeric(df["positive_review_pct"], errors="coerce")
    df["review_count"] = pd.to_numeric(df["review_count"], errors="coerce")
    # Fill missing or empty genres with "Unknown"
    df["genres"] = df["genres"].fillna("Unknown").replace("", "Unknown")

    # Select only the cleaned columns needed for merging
    # initial_price_raw and current_price_raw is discarded
    keep_cols = [
        "steam_title", "clean_title", "initial_price_usd", "current_price_usd",
        "positive_review_pct", "review_count", "genres"
    ]
    print(f"Cleaned unique Steam titles: {len(df)}")
    return df[keep_cols]


def clean_vgchartz(path="data/raw/vgchartz_raw.csv"):
    """Load, clean, and aggregate multi-platform VGChartz rows into one row per unique game."""
    # Load the raw VGChartz CSV into a pandas DataFrame
    df = pd.read_csv(path)
    print(f"Loaded raw VGChartz rows: {len(df)}")

    # Drop rows missing a title; .copy() prevents SettingWithCopyWarning
    df = df.dropna(subset=["vg_title"]).copy()
    # Create a standardized lowercase title for matching with Steam
    df["clean_title"] = df["vg_title"].apply(normalize_title)
    # Keep only rows with a non-empty normalized title
    df = df[df["clean_title"] != ""]

    # Parse raw sales ('20.32m', '500k') into millions float
    df["global_sales_m"] = df["global_sales_raw"].apply(parse_vg_sales)
    # Parse raw critic score ('8.5', 'N/A') into float
    df["critic_score"] = df["critic_score_raw"].apply(parse_vg_score)
    # Extract 4-digit release year from raw date strings (e.g. '17th Sep 13' -> 2013)
    df["release_year"] = df["release_date_raw"].apply(parse_release_year)
    # Replace missing or "N/A" publishers with "Unknown"
    df["publisher"] = df["publisher"].replace(["N/A", "", np.nan], "Unknown").fillna("Unknown")
    # Replace missing or empty platforms with "Unknown"
    df["platform"] = df["platform"].replace(["", np.nan], "Unknown").fillna("Unknown")

    # Drop rows missing the target variable (global_sales_m) before grouping
    df = df.dropna(subset=["global_sales_m"])

    # Group multi-platform rows (e.g. GTA V on PS3, PS4, PC) into one row per unique game
    agg_df = (
        df.groupby("clean_title", as_index=False)
        .agg(
            vg_title=("vg_title", "first"),  # Keep the first original title seen
            global_sales_m=("global_sales_m", "sum"),  # Sum sales across all platforms
            platform_count=("platform", "nunique"),  # Count how many unique platforms it released on
            platforms=("platform", lambda x: ", ".join(sorted(set(x)))),  # Join sorted unique platforms
            publisher=("publisher", "first"),  # Keep the first publisher seen
            critic_score=("critic_score", "mean"),  # Average critic score across platforms
            release_year=("release_year", "min"),  # Earliest release year across platforms
        )
    )
    # Round aggregated sales to 4 decimals and critic score to 2 decimals
    agg_df["global_sales_m"] = agg_df["global_sales_m"].round(4)
    agg_df["critic_score"] = agg_df["critic_score"].round(2)

    print(f"Aggregated unique VGChartz titles with valid sales: {len(agg_df)}")
    return agg_df


def fuzzy_merge_datasets(steam_df, vg_df, threshold=85):
    """Match Steam games to VGChartz games using exact matching first, then FuzzyWuzzy using threshold."""
    print("\nStarting Entity Resolution (Exact + FuzzyWuzzy matching) on process...")
    # Convert vg_df into a dict keyed by clean_title for O(1) exact lookups.
    # Example structure:
    # {
    #     "grand theft auto v": {
    #         "vg_title": "Grand Theft Auto V",
    #         "global_sales_m": 40.91,
    #         "platform_count": 3,
    #         "platforms": "PC, PS3, PS4",
    #         "publisher": "Rockstar Games",
    #         "critic_score": 9.6,
    #         "release_year": 2013,
    #     },
    #     ...
    # }
    vg_lookup = vg_df.set_index("clean_title").to_dict(orient="index")
    # List of all normalized VGChartz titles
    vg_titles = list(vg_lookup.keys())

    # Group VGChartz titles by first letter to speed up FuzzyWuzzy
    # (so we only compare against titles starting with the same letter).
    # Example buckets:
    # {
    #     "g": ["grand theft auto v", "god of war", ...],
    #     "t": ["tetris", "the witcher 3 wild hunt", ...],
    # }
    buckets = {}
    for t in vg_titles:
        first_char = t[0] if t else ""
        buckets.setdefault(first_char, []).append(t)

    # Track matched rows and counts for exact fuzzy matches
    matched_rows = []
    exact_count = 0
    fuzzy_count = 0

    # Loop through each cleaned Steam game row
    for _, s_row in steam_df.iterrows():
        s_clean = s_row["clean_title"]
        matched_key = None
        score = 0

        # Pass 1: Fast exact match on normalized title
        if s_clean in vg_lookup:
            matched_key = s_clean
            score = 100
            exact_count += 1
        else:
            # Pass 2: FuzzyWuzzy token_sort_ratio within same starting character & similar length (more or less 8 chars)
            candidates = [
                cand for cand in buckets.get(s_clean[0], []) if abs(len(cand) - len(s_clean)) <= 8
            ]
            if candidates:
                # Find the single closest candidate as (best_title, score) from 0-100.
                # token_sort_ratio sorts words alphabetically before comparing, so word order doesn't matter
                # in more detail, it does 3 things:
                # 1. splits each title into words (tokens).
                # 2. sorts the word alphabetically.
                # 3. calculates how similar the two sorted strings are (0 to 100).
                # (e.g. "witcher 3 wild hunt" vs "wild hunt witcher 3" is 100% matching)
                best = process.extractOne(s_clean, candidates, scorer=fuzz.token_sort_ratio)
                # Accept the match only if similarity >= threshold (85% avoids false matches)
                if best and best[1] >= threshold:
                    matched_key = best[0]
                    score = best[1]
                    fuzzy_count += 1

        # If either Pass 1 or Pass 2 found a match, combine Steam + VGChartz fields into one row
        if matched_key:
            v_data = vg_lookup[matched_key]
            combined = {
                "game_title": s_row["steam_title"],  # Original Steam title
                "vg_title": v_data["vg_title"],  # Original VGChartz title
                "match_score": score,  # 100 for exact, 85-99 for fuzzy
                "platform_count": v_data["platform_count"],  # Number of platforms from VGChartz
                "platforms": v_data["platforms"],  # Comma-separated platforms
                "publisher": v_data["publisher"],  # Publisher from VGChartz
                "release_year": v_data["release_year"],  # Earliest release year
                "critic_score": v_data["critic_score"],  # Average critic score
                "initial_price_usd": s_row["initial_price_usd"],  # Original Steam price (USD)
                "current_price_usd": s_row["current_price_usd"],  # Current Steam price (USD)
                "positive_review_pct": s_row["positive_review_pct"],  # Steam positive review %
                "review_count": s_row["review_count"],  # Steam total review count
                "genres": s_row["genres"],  # Top 5 Steam genres
                "global_sales_m": v_data["global_sales_m"],  # Total global sales (millions)
            }
            matched_rows.append(combined)

    merged_df = pd.DataFrame(matched_rows)
    print(f"Matches found -> Exact: {exact_count} | FuzzyWuzzy (>={threshold}%): {fuzzy_count} | Total: {len(merged_df)}")
    return merged_df


def finalize_dataset(df):
    """Deduplicate matches, impute missing values with medians, engineer features, and export CSV."""
    # Sort so the highest match_score and review_count come first
    df = df.sort_values(by=["match_score", "review_count"], ascending=False)
    # If multiple Steam games matched the same VGChartz game, keep only the best match
    df = df.drop_duplicates(subset=["vg_title"], keep="first").copy()

    # List of numeric columns where missing (NaN) values will be filled with the column median
    num_cols_to_impute = [
        "release_year", "critic_score", "initial_price_usd",
        "current_price_usd", "positive_review_pct", "review_count"
    ]
    # Replace NaNs in each numeric column with that column's median
    for col in num_cols_to_impute:
        median_val = df[col].median()
        df[col] = df[col].fillna(median_val)

    # Convert release_year from float (e.g. 2013.0) to clean integer (2013)
    df["release_year"] = df["release_year"].astype(int)

    # Feature Engineering:
    # 1. discount_pct: (initial - current) / initial, clipped to [0, 1], or 0.0 if free.
    #    .clip(0, 1) guards against impossible negative/over-100% discounts caused by median imputation
    #    (e.g. if initial_price_usd was NaN and filled with $14.99 while current_price_usd is $39.99, 
    #    it will become negative: -1.67, with .clip(0, 1) that will become 0).
    df["discount_pct"] = np.where(
        df["initial_price_usd"] > 0,
        ((df["initial_price_usd"] - df["current_price_usd"]) / df["initial_price_usd"]).clip(0, 1).round(4),
        0.0,
    )
    # 2. hit_status: binary classification target (1 is equal to or more than 1.0M, while 0 is less than 1.0M)
    df["hit_status"] = (df["global_sales_m"] > 1.0).astype(int)

    # Define output path and save to CSV without DataFrame row index numbers
    output_path = "data/processed/merged_games_clean.csv"
    df.to_csv(output_path, index=False)

    # Print summary statistics and a 5-row preview to the console
    print("\n================ FINAL MERGED DATASET SUMMARY ================")
    print(f"Final Shape (rows, columns): {df.shape}")
    print(f"Hit Games (>1.0M sales): {df['hit_status'].sum()} | Non-Hit Games: {(df['hit_status'] == 0).sum()}")
    print("\nRemaining Missing Values:")
    print(df.isnull().sum()[df.isnull().sum() > 0])
    print("\nSample 5 Rows:")
    print(df[["game_title", "platform_count", "current_price_usd", "positive_review_pct", "global_sales_m", "hit_status"]].head(5).to_string(index=False))
    print(f"\nSaved cleanly to: {output_path}")

# running the file
if __name__ == "__main__":
    steam_clean = clean_steam()
    vg_clean = clean_vgchartz()
    merged = fuzzy_merge_datasets(steam_clean, vg_clean, threshold=85)
    finalize_dataset(merged)