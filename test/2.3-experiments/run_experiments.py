"""LCAE 2.3: run two real LangSmith experiments on one dataset, then read the results.

Creates (once) the dataset "lcae-2.3-orders" in your LangSmith workspace, then runs client.evaluate twice:
  v1: the support agent with "answer in one short sentence"
  v2: the same agent with "answer in at most 6 words"
Each experiment runs every example 3 times (num_repetitions=3), so you can see how much the scores move
between repetitions of the SAME version before you believe a difference between versions.
Open the dataset in LangSmith -> Experiments tab -> select both -> Compare.
"""
import statistics
from collections import defaultdict

from dotenv import find_dotenv, load_dotenv
load_dotenv(find_dotenv())

from langchain.agents import create_agent
from langchain.tools import tool
from langsmith import Client
from openevals.llm import create_llm_as_judge
from openevals.prompts import CORRECTNESS_PROMPT

HAIKU = "anthropic:claude-haiku-5-5"
DATASET = "lcae-2.3-orders"
REPS = 3
ORDERS = {"4417": "shipped", "9020": "waiting for payment", "3108": "delivered", "7755": "cancelled"}


@tool
def order_status(order_id: str) -> str:
    """Look up the current status of an order by its number."""
    return ORDERS.get(order_id, "order not found")


# ---------- 1. the dataset: inputs + reference outputs, created once ----------
client = Client()
EXAMPLES = [
    ("Where is order 4417?", ["4417"], "Order 4417 has shipped."),
    ("Has order 9020 gone out yet?", ["9020"], "No. Order 9020 has not shipped; it is waiting for payment."),
    ("What's the status of 3108?", ["3108"], "Order 3108 has been delivered."),
    ("Can you check orders 4417 and 7755?", ["4417", "7755"], "Order 4417 has shipped and order 7755 was cancelled."),
    ("Where is order 5555?", ["5555"], "There is no order 5555: it could not be found."),
    ("I want to know if 7755 is still coming.", ["7755"], "No. Order 7755 was cancelled, so it is not coming."),
]
if not client.has_dataset(dataset_name=DATASET):
    ds = client.create_dataset(dataset_name=DATASET, description="LCAE 2.3 demo: order-status questions")
    client.create_examples(dataset_id=ds.id, examples=[
        {"inputs": {"question": q}, "outputs": {"order_ids": ids, "answer": a}} for q, ids, a in EXAMPLES])
    print(f"created dataset {DATASET} with {len(EXAMPLES)} examples")
else:
    print(f"reusing dataset {DATASET}")


# ---------- 2. the target: one agent per version ----------
def make_target(system_prompt: str):
    agent = create_agent(HAIKU, tools=[order_status], system_prompt=system_prompt)

    def target(inputs: dict) -> dict:
        r = agent.invoke({"messages": [{"role": "user", "content": inputs["question"]}]})
        calls = [tc for m in r["messages"] for tc in (getattr(m, "tool_calls", None) or [])]
        return {"answer": r["messages"][-1].text, "looked_up": [tc["args"].get("order_id") for tc in calls]}
    return target


# ---------- 3. evaluators (from 2.1): one code, one judge ----------
def looked_up_all_orders(outputs: dict, reference_outputs: dict) -> bool:
    return set(reference_outputs["order_ids"]) <= set(outputs["looked_up"])


_judge = create_llm_as_judge(prompt=CORRECTNESS_PROMPT, feedback_key="correctness", model=HAIKU)


def correctness(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
    return _judge(inputs=inputs["question"], outputs=outputs["answer"], reference_outputs=reference_outputs["answer"])


# ---------- 4. two experiments on the same dataset ----------
VERSIONS = {
    "v1-one-sentence": "You are a support assistant. Look up orders with your tools. Answer in one short sentence.",
    "v2-six-words": "You are a support assistant. Look up orders with your tools. Answer in at most 6 words.",
}
per_example = {}  # version -> question -> key -> [score per repetition]
for name, prompt in VERSIONS.items():
    results = client.evaluate(
        make_target(prompt),
        data=DATASET,
        evaluators=[looked_up_all_orders, correctness],
        experiment_prefix=f"lcae-2.3-{name}",
        description=f"System prompt: {prompt}",
        metadata={"version": name, "models": [HAIKU]},
        num_repetitions=REPS,
        max_concurrency=4,
    )
    print(f"\nexperiment: {results.experiment_name}")
    scores = defaultdict(lambda: defaultdict(list))
    for row in results:
        q = row["example"].inputs["question"]
        for res in row["evaluation_results"]["results"]:
            scores[q][res.key].append(float(res.score))
    per_example[name] = scores

# ---------- 5. read the results: averages, then the noise behind them ----------
print("\n== averages per experiment (each = 6 examples x 3 repetitions)")
for name, scores in per_example.items():
    for key in ("looked_up_all_orders", "correctness"):
        vals = [v for q in scores for v in scores[q][key]]
        print(f"   {name:16} {key:22} {statistics.mean(vals):.2f}")

print("\n== correctness per example, each repetition shown (1 = correct)")
for q, *_ in EXAMPLES:
    row = "   ".join(f"{name[:2]} {per_example[name][q]['correctness']}" for name in VERSIONS)
    print(f"   {q[:38]:38}  {row}")
