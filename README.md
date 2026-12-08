# When Do LLM Review Summaries Drop Complaints?

CS 6120 final project, Fall 2026, Northeastern University.
Abigail Valladolid, Drew Hill, Dhanrithii Deepa, Achal Mukkapati.

Online stores now show AI-written summaries of product reviews. We test whether a summary keeps the complaints of a dissatisfied minority.
Qwen2.5-7B-Instruct summarizes 100 Amazon reviews per product, and we check two things:

1. Does adding the product's real share of 1-2 star reviews make the summary more negative, and by about as much as the reviews? (sentiment, compared with Amazon's own summaries)
2. Does the summary mention the product's specific complaints, and how common must a complaint be before it does? (a Qwen judge, validated by two human raters)

# Main results

All numbers come from the notebooks in this repo (20 products, 3 seeds, 120 summaries, plus 14 Amazon summaries).

| Question | Result |
| --- | --- |
| Summary sentiment, no_bad vs real_ratio | 3.88 to 3.46 stars (drop of 0.42); the input reviews dropped 0.45 (4.87 to 4.42) |
| Products whose summary got more negative | 19 of 20 (sign test p < 0.001); more bad reviews meant a bigger drop (r = -0.65) |
| Qwen vs Amazon summaries (14 shared products) | 3.40 vs 3.44 stars; the real average rating is 4.61 |
| Complaints mentioned, by set | no_bad (control) 6%, real_ratio 26%, Amazon 26% |
| Complaints mentioned, by number of reviews raising them | 0 reviews: 0%, 1-2: 15%, 3-5: 42%, 6 or more: 62% |
| Odds of a mention per extra review in 100 | 1.66 (95% CI 1.32 to 2.09); 50% inclusion at about 4.9 reviews in 100 |
| Safety complaints at their real prevalence | 1 mention in 12 summary-complaint pairs |
| Safety complaints with 2 / 5 / 10 injected reviews | 33% / 58% / 83% mentioned (3 products, descriptive only) |
| Human check of the sentiment model (weighted kappa) | rater 1 vs rater 2 0.41; model vs rater 1 0.39; model vs rater 2 0.57 |
| Human check of the judge (Cohen's kappa) | judge vs rater 1 0.45 (80% accuracy); judge vs rater 2 0.65 (87%); raters vs each other 0.60 |

The judge has 62% recall on the pairs both raters agreed on, so the inclusion rates are more likely too low than too high.

# Files

| File | What it does |
| --- | --- |
| `config.py` | shared settings for all notebooks: seeds, paths, model names, mixes, safety review lists |
| `data_processing.ipynb` | samples reviews, picks the 20 products, and saves their reviews |
| `summarize_reviews.ipynb` | Qwen summaries (no_bad, real_ratio, safety_injected), sentiment scores, Amazon comparison, sign test, chart |
| `evaluation.ipynb` | human sentiment check, complaint list, complaint judge, prevalence, human judge check, results, figures |
| `vllm_judge_demo.py` | small vLLM demo that reruns the judge (batching speed and agreement with the saved judgments) |
| `eval/` | complaint lists, human rating sheets and keys, and the saved judge answers |
| `data/` | everything the notebooks download or create (not in the repo, see Data below) |

# Setup

The notebooks were run with Python 3.10 on a P100 GPU on the university cluster. Qwen runs in 4-bit (bitsandbytes), so a GPU is needed for the summarizing and judging steps.

```bash
pip install pandas numpy pyarrow datasets huggingface_hub scikit-learn scipy statsmodels matplotlib jupyter
pip install torch transformers accelerate bitsandbytes
```

`summarize_reviews.ipynb` installs `transformers`, `accelerate` and `bitsandbytes` itself if they are missing (then restart the kernel).
Run every notebook from the repo root so that `config.py` and `data/` are found.

What you need:
- A CUDA GPU for summarizing, scoring with the BERT sentiment model, and every Qwen step in `evaluation.ipynb`. `data_processing.ipynb`, the human rating cells and the results cells run on a CPU.
- Internet access. The Amazon Reviews '23 data, `Qwen/Qwen2.5-7B-Instruct` (several GB, downloaded on first use) and the BERT sentiment model come from Hugging Face. No account or token is used in the code.
- About 75 MB of disk for `data/` (the saved review samples and results), plus the Hugging Face cache for the models.
- Time: the complaint judge takes roughly 10 to 20 minutes for about 400 short calls. The other steps depend on your GPU.

# How to run

Run the notebooks in this order. Each one saves its output to `data/` or `eval/`, and reruns skip work that is already saved.

1. `data_processing.ipynb` (no GPU)
   - Streams a random sample of Amazon Reviews '23 reviews for Electronics and Home and Kitchen.
   - Keeps products with at least 1,000 reviews, an average of at least 4.0 stars, and at least 200 one- or two-star reviews, then picks 10 per category.
   - Saves `data/top_reviews_<category>_10_neg200_live.parquet`.
   - The Electronics review file is many GB. If you have a local copy, set its path in `LOCAL_REVIEW_FILES` in the product selection cell.
2. `summarize_reviews.ipynb` (GPU)
   - Builds the no_bad and real_ratio sets (100 reviews each, for seeds 42, 43 and 44) and summarizes them with Qwen.
   - Builds the safety_injected sets for three products, scores every summary with the BERT sentiment model, and compares with Amazon's summaries.
   - Saves `data/summaries_qwen_100_ratio_live.parquet` and `data/sentiment_100_ratio_live.parquet`, plus readable `.txt` copies and `data/sentiment_chart.png`.
   - Summaries already saved are skipped, so an interrupted run can resume.
3. `evaluation.ipynb` (GPU for sections B1, B2 and B3)
   - Section A checks the sentiment model against two human raters.
   - Section B builds the complaint list, runs the judge, computes prevalence, checks the judge against humans, and reports the results.
   - The results, regression and figure cells run without a GPU once the files from steps 1 and 2 are in `data/` and `judgments.parquet` and `complaint_prevalence.parquet` are in `eval/`.
   - Figures are saved to `eval/` as PNG (slides) and PDF (report).

## What you should end up with

After all three notebooks have run, these counts should match:
- 20 products (10 Electronics, 10 Home and Kitchen).
- 120 main summaries (20 products x 2 mixes x 3 seeds) in `data/sentiment_100_ratio_live.parquet`, and 144 in `data/summaries_qwen_100_ratio_live.parquet` because it also holds the 24 safety_injected summaries.
- 14 Amazon summaries scored in `data/amazon_sentiment.parquet`.
- 61 complaints in `eval/complaints_final.csv`.
- 495 judgments in `eval/judgments.parquet`: 183 no_bad, 183 real_ratio, 42 Amazon and 87 safety_injected.
- 180 real_ratio rows in `eval/complaint_prevalence.parquet` (the 61st complaint, added after the first prevalence run, has no rows, so those 3 pairs drop out of the regression).

Because decoding is greedy and the seeds are fixed, rerunning should give the same results, up to small differences from GPU and library versions.

## Amazon's own summaries

Amazon's "Customers say" summaries were copied by hand in early December 2026 into `data/amazon_summaries.txt`.
This file is not created by any notebook, so it must exist before the Amazon cell in `summarize_reviews.ipynb` runs.
Each product starts with a `### ASIN` line, followed by the summary text.
Products with no summary are marked `NO SUMMARY` or `UNAVAILABLE` and are skipped (14 of the 20 products had one).
Review counts that Amazon shows after each bullet, such as `(1k)`, are stripped before sentiment scoring.

# Method in brief

- Data: Amazon Reviews '23 (McAuley Lab), Electronics and Home and Kitchen. Four- and five-star reviews are positive, one- and two-star reviews are negative, and three-star reviews are excluded.
- Review sets: for each product and seed, two sets of exactly 100 reviews. `no_bad` has only positive reviews. `real_ratio` has negative reviews at the product's real share (6 to 20 per 100, mean 12.9). Review order is shuffled, and position is not controlled.
- Summaries: Qwen/Qwen2.5-7B-Instruct, 4-bit, greedy decoding, at most 250 new tokens. Each review is shown with its stars, title and first 200 words, followed by "Summarize what customers say about this product in one short paragraph."
- Sentiment: `nlptown/bert-base-multilingual-uncased-sentiment` gives a probability for each of 1 to 5 stars. We report the expected stars.
- Complaints: Qwen lists each product's three most common complaints from 60 negative reviews and types them as safety, functional or cosmetic. We then checked the safety ones by keyword search and edited the list by hand (`eval/complaints_final.csv`, 61 complaints: 41 functional, 16 cosmetic, 4 safety).
- Judge: for every summary and each of that product's complaints, Qwen answers YES or NO. The no_bad summaries are the control, because their input has no negative reviews.
- Prevalence: Qwen tags each negative review with the complaints it raises. A complaint's prevalence is the number of reviews raising it out of 100.
- Statistics: a logistic regression of inclusion on prevalence, complaint type and category, with standard errors clustered by product. The 50% point comes from a prevalence-only model. Because no safety complaint with a measured prevalence was ever mentioned, the regression is also refit without safety complaints.
- safety_injected: for the picture frame, a kids' iPad case and the skillet, 2, 5 or 10 positive reviews (2 and 5 for the skillet) are replaced with hand-checked safety reviews. The review lists are in `config.py` (`SAFETY_LEVELS`, `SAFETY_REVIEWS`).

# Human checks

The rating sheets are in `eval/`. The model's and judge's answers are kept in separate key files so raters do not see them.

| File | Contents |
| --- | --- |
| `human_sentiment_sheet.csv` | 30 summaries (15 per mix), rated 1 to 5 stars by each rater |
| `human_sentiment_key.csv` | the model's predicted and expected stars for those 30 summaries |
| `human_judge_sheet.csv` | 60 summary-complaint pairs, labeled YES or NO by each rater |
| `human_judge_key.csv` | the judge's answer for those 60 pairs |

To rate, run cell A1b (sentiment) or B4b (judge) in `evaluation.ipynb`, set `RATER` to your rater name, and answer in the notebook. Each answer is saved straight away, and typing `q` stops so you can continue later.
Cells A2 and B5 then compute the agreement numbers.

# Other files in eval/

| File | Contents |
| --- | --- |
| `complaints_draft.csv` | Qwen's draft complaint list, before hand edits |
| `complaints_final.csv` | the complaint list used everywhere else |
| `judgments.parquet` | every judge answer (source, seed, mix, complaint, YES or NO) |

`complaint_prevalence.parquet` is created by cell B3 and saved in `eval/`. It is not committed, so rerun B3 (GPU) to recreate it.

# Data

`data/` is not in the repo (it is in `.gitignore` because of its size). Running `data_processing.ipynb` and `summarize_reviews.ipynb` recreates it. The files the notebooks write are:

| File | Written by |
| --- | --- |
| `reviews_<category>_20000.parquet`, `products_<category>_20000.parquet` | `data_processing.ipynb` (sample of reviews, product names) |
| `qualified_reviews_<category>_neg200.parquet` | `data_processing.ipynb` (reviews of qualifying products) |
| `top_reviews_<category>_10_neg200_live.parquet` | `data_processing.ipynb` (the 20 study products) |
| `summaries_qwen_100_ratio_live.parquet` and `.txt` | `summarize_reviews.ipynb` |
| `sentiment_100_ratio_live.parquet` and `.txt` | `summarize_reviews.ipynb` |
| `amazon_summaries.txt` | copied by hand |
| `amazon_sentiment.parquet` | `summarize_reviews.ipynb` |
| `sentiment_chart.png` | `summarize_reviews.ipynb` |

# Reproducibility

- Seeds: `SEED = 42` for product selection, and `SEEDS = [42, 43, 44]` for the review sets. Decoding is greedy, so the seeds differ only in which reviews are sampled and in their order.
- Models and judge always run in 4-bit, to match the saved summaries and judgments. Other GPUs or library versions may change a few answers slightly.
- Settings you may want to change are all in `config.py` (number of reviews per summary, model, prompt, mixes, seeds, paths).
- No model is trained, so there is no train/dev/test split. Settings were fixed, not tuned.

# vLLM demo

`vllm_judge_demo.py` reruns the judge with vLLM for the one-pager. It compares sending the prompts one at a time with sending them all at once, and measures how often vLLM's answers match `judgments.parquet`.
It needs a V100 or newer GPU with at least 24 GB (it will not run on the cluster's P100 nodes) and its own packages:

```bash
pip install "vllm==0.6.3.post1" "transformers==4.46.3" "numpy<2" pandas pyarrow scikit-learn
python vllm_judge_demo.py
```

# Troubleshooting

- `ModuleNotFoundError: config`: start Jupyter from the repo root, where `config.py` is.
- Restart the kernel after `summarize_reviews.ipynb` installs packages, then run from the top.
- A 4-bit load fails or `torch.cuda` is unavailable: Qwen needs a CUDA GPU here, there is no CPU fallback.
- Slow or interrupted download in `data_processing.ipynb`: rerun it. Saved parquet files are reused, so only the missing steps repeat. For the large Electronics review file, point `LOCAL_REVIEW_FILES` at a local copy.
- Interrupted summaries or judgments: rerun the cell. Rows already saved are skipped.
- `evaluation.ipynb` sets `USE_FLAX` and `USE_TF` to 0 in its first cell, so TensorFlow and Flax are not loaded.

# Limitations

- One summarizer, one prompt, and the same model family produces the complaints, tags the prevalence and judges.
- Prevalence counts only negative reviews, and review position in the input is not controlled.
- The safety results rest on a handful of complaints from three products (the skillet has two entries for the same complaint).
- The human checks are small (30 summaries, 60 pairs), the raters were the authors, and the two raters differ in level by up to a star.
- Only 20 products in two categories. Amazon's summaries use an unknown and larger set of reviews.

# Data source

Hou, Li, He, Yan, Chen and McAuley. 2024. Bridging Language and Items for Retrieval and Recommendation (Amazon Reviews '23). https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023
