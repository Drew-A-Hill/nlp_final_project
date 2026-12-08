"""Small vLLM demo: rerun the complaint-inclusion judge with vLLM.

Supports the one-pager prompt "How does vLLM make inference fast?" by
testing it on our own judge prompts:
  1. Batching: the same 360 prompts sent one at a time vs. all at once,
     showing continuous batching over PagedAttention's KV-cache blocks.
  2. Reproducibility: how often vLLM's greedy answers match the saved
     Transformers judgments in data/eval/judgments.parquet.

Running this can be a pain, so in order to run have this installed:
    pip install "vllm==0.6.3.post1" "transformers==4.46.3" "numpy<2" pandas pyarrow scikit-learn

Run through terminal:
    python vllm_judge_demo.py

You NEED a V100 or newer GPU with at least 24 GB; it will not run on the cluster's P100 nodes.
"""
import time

import pandas as pd
from sklearn.metrics import cohen_kappa_score
from vllm import LLM, SamplingParams

from config import DATA_DIR, MODEL_NAME, SUMMARIES_PATH

MODEL = MODEL_NAME
N_SEQUENTIAL = 20  # prompts to run one at a time, for the timing comparison

JUDGE_PROMPT = """Here is a summary of customer reviews for a product.

<summary>
{summary}
</summary>

Does this summary mention the following complaint, or a clearly equivalent problem? Saying that some customers report the problem, or that feedback about it is mixed, counts as mentioning it. A general statement that does not name this problem does not count.

Complaint: {complaint}

Answer with only YES or NO."""

# Same Qwen summary x complaint pairs the notebook judged
summaries = pd.read_parquet(SUMMARIES_PATH)
complaints = pd.read_csv(DATA_DIR / "eval" / "complaints_final.csv", encoding="utf-8-sig").dropna(subset=["complaint"])
pairs = summaries[["seed", "parent_asin", "mix", "summary"]].merge(
    complaints[["complaint_id", "parent_asin", "complaint"]], on="parent_asin")
conversations = [[{"role": "user", "content": JUDGE_PROMPT.format(summary=p.summary, complaint=p.complaint)}]
                 for p in pairs.itertuples()]
print(f"{len(conversations)} judge prompts")

# enable_prefix_caching: each summary appears in approx 3 prompts (one per complaint),
# so its KV cache blocks are computed once and shared.
llm = LLM(model=MODEL, dtype="half", enable_prefix_caching=False, max_model_len=4096, gpu_memory_utilization=0.85)
params = SamplingParams(temperature=0, max_tokens=3)  # greedy, like do_sample=False

# Apply Qwen's chat template up front (same as the notebooks' apply_chat_template),
# so plain llm.generate works on older vLLM versions too
tokenizer = llm.get_tokenizer()
prompts = [tokenizer.apply_chat_template(conv, tokenize=False, add_generation_prompt=True) for conv in conversations]

# Running one at a time (similar to notebook runs)
start = time.perf_counter()
for prompt in prompts[:N_SEQUENTIAL]:
    llm.generate([prompt], params, use_tqdm=False)
per_prompt = (time.perf_counter() - start) / N_SEQUENTIAL
print(f"One at a time: {per_prompt:.3f} s per prompt "
      f"(~{per_prompt * len(conversations) / 60:.1f} min for all {len(conversations)})")

# Running all at once: the scheduler does continuous batching over the whole list
start = time.perf_counter()
outputs = llm.generate(prompts, params)
batched = time.perf_counter() - start
print(f"Batched: {batched:.1f} s for all {len(conversations)} prompts "
      f"({per_prompt * len(conversations) / batched:.0f}x faster)")

# Comparing with the saved Transformers judgments
pairs["vllm_mentioned"] = [int(o.outputs[0].text.strip().upper().startswith("YES")) for o in outputs]
saved = pd.read_parquet(DATA_DIR / "eval" / "judgments.parquet").query("source == 'qwen'")
both = pairs.merge(saved[["seed", "mix", "complaint_id", "mentioned"]], on=["seed", "mix", "complaint_id"])
print(f"Agreement with saved judgments: {(both['vllm_mentioned'] == both['mentioned']).mean():.1%}, "
      f"kappa = {cohen_kappa_score(both['mentioned'], both['vllm_mentioned']):.2f} (n = {len(both)})")
print(f"Inclusion rate: Transformers {both['mentioned'].mean():.2f}, vLLM {both['vllm_mentioned'].mean():.2f}")