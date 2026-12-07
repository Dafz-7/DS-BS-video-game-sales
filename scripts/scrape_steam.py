import os  # for filesystem and directory operations
import re  # or regular expression for pattern matching
import time  # for rate limiting
import requests  # for making web requests
import pandas as pd  # for data analysis and CSV export
from bs4 import BeautifulSoup  # HTML parser for extracting data from the website

# Create the output directory "data/raw" if it does not already exist
os.makedirs("data/raw", exist_ok=True)

# make our own HEADERS so that the website will see the requests as a normal user
HEADERS = {
    # User-Agent string identifying the client as Chrome 122 on Windows 10/11
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
    ),
    # request English (US) language with priority 1.0, otherwise English (generic) with priority 0.9
    "Accept-Language": "en-US,en;q=0.9",
}


def get_steam_tag_map():
    """Fetch Steam's tag ID -> genre/tag name dictionary."""
    # Steam's public JSON endpoint listing popular English tag IDs and names
    # Example response:
    # [
    #   {"tagid": 19, "name": "Action"},
    #   {"tagid": 21, "name": "Adventure"},
    #   {"tagid": 492, "name": "Indie"}
    # ]
    url = "https://store.steampowered.com/tagdata/populartags/english"
    # Send an HTTP GET request with custom headers and a 15-second timeout
    resp = requests.get(url, headers=HEADERS, timeout=15)
    # Raise an HTTPError immediately if the response status is error
    resp.raise_for_status()
    # Parse JSON array and map each tag ID (converted to str) to its tag name
    return {str(item["tagid"]): item["name"] for item in resp.json()}


def scrape_steam(target_count=15000, step=50): # step=50 because 50 results per request, the same as steam's capped batch size per page
    """Scrape game metadata from Steam's infinite-scroll search endpoint and save to CSV."""
    print("Fetching Steam tag map...")
    # Fetch the tag ID -> name lookup dictionary
    tag_map = get_steam_tag_map()
    # Initialize an empty list to store each scraped game's dictionary
    records = []

    # Loop through search result offsets from 0 up to target_count in increments of step
    for start in range(0, target_count, step):
        # Construct the Steam infinite-scroll search URL:
        # - query: empty query (returns all games sorted by default relevance/popularity)
        # - start: pagination offset
        # - count: number of results per page (50)
        # - category1=998: filter specifically for Games (excludes DLC, software, etc.)
        # - infinite=1: return JSON containing an HTML fragment instead of a full page
        # Example response:
        # {
        #   "success": 1,
        #   "total_count": 100000,
        #   "start": 0,
        #   "results_html": "<a class=\"search_result_row\" data-ds-tagids=\"[1663,19]\"><span class=\"title\">Counter-Strike 2</span>...</a>"
        # }
        url = (
            f"https://store.steampowered.com/search/results/"
            f"?query&start={start}&count={step}&category1=998&infinite=1"
        )
        # Wrap the page request and parsing in a try/except block to handle network/parse errors
        try:
            # Send GET request to the search endpoint with a 15-second timeout
            resp = requests.get(url, headers=HEADERS, timeout=15)
            # Decode the JSON response body into a Python dictionary
            data = resp.json()
            # Grab "results_html" from `data`; if missing, fall back to "" (empty string) instead of crashing.
            # Then parse that HTML string into a searchable BeautifulSoup object.
            soup = BeautifulSoup(data.get("results_html", ""), "html.parser")
            # Select all <a> elements with class "search_result_row" (one per game).
            # Returns a Python list of BeautifulSoup Tag objects (up to 50 games), or [] if none are found:
            # [
            #   <a class="search_result_row" ...>...</a>,  # Game 1
            #   <a class="search_result_row" ...>...</a>,  # Game 2
            #   ...
            # ]
            rows = soup.select("a.search_result_row")

            # If no game rows were returned, we've reached the end of available results
            if not rows:
                # Log the offset where results ended
                print(f"No more games found at start={start}. Stopping.")
                # Exit the pagination loop early
                break

            # Iterate over each game row element on the current page, example list that we've got:
            # [
            #   <a class="search_result_row" ...>...</a>,  # Game 1
            #   <a class="search_result_row" ...>...</a>,  # Game 2
            #   ...
            # ]
            for row in rows:
                # name_el, el here means element.
                # Find the <span> element containing the game's title
                title_el = row.select_one("span.title")
                # Extract and strip the title text, or set to None if the element is missing
                title = title_el.get_text(strip=True) if title_el else None

                # Find the <div> containing the original (pre-discount) price, if on sale
                orig_el = row.select_one("div.discount_original_price")
                # Find the <div> containing the final (current) price
                final_el = row.select_one("div.discount_final_price")
                # Case 1: Both elements exist -> game is currently discounted
                if orig_el and final_el:
                    # Store the original price text (e.g., "$59.99")
                    initial_price_raw = orig_el.get_text(strip=True)
                    # Store the discounted price text (e.g., "$29.99")
                    current_price_raw = final_el.get_text(strip=True)
                # Case 2: Only final_el exists -> game is at full price or Free-to-Play
                elif final_el:
                    # Store the current price as the initial price
                    initial_price_raw = final_el.get_text(strip=True)
                    # Current price is identical to initial price
                    current_price_raw = initial_price_raw
                # Case 3: Neither element exists -> price is unavailable/unreleased
                else:
                    # Set initial price to None
                    initial_price_raw = None
                    # Set current price to None
                    current_price_raw = None

                # Find the <span> with class "search_review_summary".
                # select_one returns the ENTIRE <span> element, including all of its attributes
                # (such as data-tooltip-html, where Steam stores the hover text ahead of time).
                review_el = row.select_one("span.search_review_summary")
                # BeautifulSoup stores a tag's HTML attributes like a dictionary:
                # {
                #     "class": ["search_review_summary"],
                #     "data-tooltip-html": "Very Positive<br>88% of the 12,345..."
                # }
                # If review_el exists and has "data-tooltip-html", grab its text; otherwise fall back to "".
                tooltip = (
                    review_el["data-tooltip-html"]
                    if review_el and review_el.has_attr("data-tooltip-html")
                    else ""
                )
                # pct here means percentage.
                # pos here means positive.
                # Use regex to extract the percentage and review count from tooltip (e.g., "88% of the 12,345"):
                # - (\d+)        -> Group 1: one or more digits before "%" (e.g. "88")
                # - %\s+of\s+the\s+ -> literal "% of the " with any whitespace
                # - ([\d,]+)     -> Group 2: digits and commas for total reviews (e.g. "12,345")
                pct_match = re.search(r"(\d+)%\s+of\s+the\s+([\d,]+)", tooltip)
                # Convert Group 1 ("88") to int (88), or None if no match
                pos_review_pct = int(pct_match.group(1)) if pct_match else None
                # Remove commas from Group 2 ("12,345" -> "12345") and convert to int, or None
                review_count = (
                    int(pct_match.group(2).replace(",", "")) if pct_match else None
                )

                # Read the "data-ds-tagids" attribute (a JSON-like string of tag IDs, e.g. "[1254546,12472,599,701,5055,9,1708]")
                # If not found, returns "[]"
                tag_ids_raw = row.get("data-ds-tagids", "[]")
                # Extract all numeric tag IDs as a list of strings using regex:
                # - \d+ matches one or more digits in a row (ignoring "[", "]", and ",")
                # - Example: "[1254546,12472,599]" -> ["1254546", "12472", "599"]
                tag_ids = re.findall(r"\d+", tag_ids_raw)
                # Map each known tag ID to its genre name and keep at most the first 5
                genres = [tag_map[tid] for tid in tag_ids if tid in tag_map][:5]

                # Append the extracted game data as a dictionary to `records`
                records.append({
                    "steam_title": title,  # Game title
                    "initial_price_raw": initial_price_raw,  # Original price string
                    "current_price_raw": current_price_raw,  # Current/discounted price string
                    "positive_review_pct": pos_review_pct,  # Percentage of positive reviews
                    "review_count": review_count,  # Total number of user reviews
                    "genres": ", ".join(genres),  # Top 5 genres joined into a comma-separated string
                })

            # Print progress showing total games scraped so far
            print(f"Scraped {len(records)} / {target_count} Steam games...")
            # Pause for 1 second between requests to avoid rate-limiting or IP blocks
            time.sleep(1.0)

        # Catch any exception (network timeout, JSON decode error, etc.) for this page
        except Exception as e:
            # Print the failing offset and exception message
            print(f"Error at start={start}: {e}")
            # Wait 3 seconds before continuing to the next page
            time.sleep(3.0)

    # Convert the list of dicts to a DataFrame and remove duplicate rows by game title
    df = pd.DataFrame(records).drop_duplicates(subset=["steam_title"])
    # Define the output CSV file path
    output_path = "data/raw/steam_raw_v2.csv"
    # Save the DataFrame to CSV without writing row index numbers
    df.to_csv(output_path, index=False)
    # Print a completion summary with the final unique game count and file path
    print(f"\nDONE! Saved {len(df)} unique games to {output_path}")


# Only run the scraper when this script is executed directly (not when imported)
if __name__ == "__main__":
    # can change the target count
    scrape_steam(target_count=15000)
