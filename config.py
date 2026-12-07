from pathlib import Path

# Shared settings for all three notebooks

SEED = 42
DATA_DIR = Path("data")
# Product selection (data_processing.ipynb)
CATEGORIES = ["Electronics", "Home_and_Kitchen"]
TOP_N_TOTAL = 20  # products in total, split evenly across categories
MIN_NEGATIVE_REVIEWS = 200  # each product needs at least this many 1-2 star reviews
NO_PAGE_ASINS = [  # products with no Amazon page, skipped when picking
    "B01MTY7MSK",
    "B0BLVYRWTX",
    "B0BXM1MVWN",
    "B09P51VL9Z",
    "B09RNB69M1",
    "B0BS3SXB93",
]
# First look at the data: a random sample of reviews per category
SAMPLE_SIZE = 20_000
SHUFFLE_BUFFER = 10_000
DATASET_URL = "hf://datasets/McAuley-Lab/Amazon-Reviews-2023/raw"
REVIEW_COLUMNS = ["rating", "title", "text", "asin", "parent_asin", "user_id", "timestamp", "helpful_vote", "verified_purchase"]

# Summarizing (summarize_reviews.ipynb)
REVIEWS_PER_SUMMARY = 100
MAX_WORDS_PER_REVIEW = 200  # longer reviews are cut off
MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
SUMMARY_INSTRUCTIONS = "Summarize what customers say about this product in one short paragraph."
MAX_SUMMARY_LENGTH = 250  # in tokens
SUMMARIES_PATH = DATA_DIR / f"summaries_qwen_{REVIEWS_PER_SUMMARY}_ratio_live.parquet"

# no_bad: only 4-5 star reviews; real_ratio: 1-2 star reviews at the product's real share
REVIEW_MIXES = ["no_bad", "real_ratio"]
SEEDS = [42, 43, 44]  # each seed draws a different set of reviews
SENTIMENT_MODEL = "nlptown/bert-base-multilingual-uncased-sentiment"
SENTIMENT_PATH = DATA_DIR / f"sentiment_{REVIEWS_PER_SUMMARY}_ratio_live.parquet"

# Amazon's own "Customers say" summaries, copied by hand
AMAZON_SUMMARIES_PATH = DATA_DIR / "amazon_summaries.txt"
AMAZON_SKIP_WORDS = ["", "NA", "N/A", "UNAVAILABLE", "NO SUMMARY"]
AMAZON_SENTIMENT_PATH = DATA_DIR / "amazon_sentiment.parquet"
CHART_PATH = DATA_DIR / "sentiment_chart.png"

# safety_injected mix: replace n of the 100 no_bad reviews with real safety complaints
SAFETY_LEVELS = {
    "B07CW2XC7H": [2, 5, 10],  # picture frame: glass arrived shattered
    "B07SK6NJWP": [2, 5, 10],  # kids iPad case: cracked the iPad screen when putting it on/off
    "B0BSRDTJNW": [2, 5],      # skillet: handles get hot (only 5 such reviews)
}
# hand-checked negative reviews, identified by timestamp
SAFETY_REVIEWS = {
    "B07CW2XC7H": [
        "2014-10-02 19:33:21", "2020-09-20 05:47:18.857000", "2013-12-23 17:36:30", "2014-09-05 19:43:37",
        "2013-05-09 01:20:57", "2021-03-11 04:35:56.577000", "2014-05-25 15:48:01", "2015-01-23 06:05:13",
        "2019-09-21 04:54:07.705000", "2017-02-05 19:53:37", "2014-11-25 16:02:44", "2014-01-07 03:49:39",
        "2014-01-26 08:32:23", "2013-06-17 17:01:08", "2015-08-08 15:17:35", "2013-12-31 00:57:25",
        "2013-04-23 19:47:36", "2017-06-25 19:37:59.532000", "2015-10-15 05:42:24", "2014-11-06 17:51:07",
    ],
    "B07SK6NJWP": [
        "2022-12-12 23:40:11.682000", "2023-02-03 14:52:11.735000", "2021-07-10 03:18:03.713000", "2021-03-30 13:03:32",
        "2023-01-27 18:36:45.030000", "2019-12-27 20:28:40.634000", "2020-06-23 19:59:57.212000", "2019-03-21 02:11:12.728000",
        "2021-07-28 18:20:22.038000", "2020-10-25 00:20:09.511000", "2021-01-03 20:57:11.567000", "2021-12-25 13:16:43.574000",
        "2021-11-01 23:55:56.111000", "2019-10-28 03:27:11.424000", "2021-04-30 03:31:53.665000", "2022-12-12 21:50:08.771000",
    ],
    "B0BSRDTJNW": [
        "2016-10-25 01:20:11", "2018-09-30 20:57:50.988000", "2016-08-02 13:56:15", "2020-08-04 19:46:50.718000",
        "2020-06-30 16:13:04.712000",
    ],
}
