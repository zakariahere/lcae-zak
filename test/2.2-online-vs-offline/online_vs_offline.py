"""LCAE 2.2: offline vs online evaluators, simulated locally so every step is visible.

OFFLINE: a small dataset with reference outputs, run before deploying. Reference-based checks work.
ONLINE:  "production" traffic with no reference outputs. A rule picks runs with a filter and a sampling
         rate, and only reference-free evaluators can score them.
In LangSmith the online part is a rule on a tracing project (Online Evaluators tab); here it is plain Python.
"""
import os
import random
import re

from dotenv import find_dotenv, load_dotenv
load_dotenv(find_dotenv())

from langchain.agents import create_agent
from langchain.tools import tool
from openevals.llm import create_llm_as_judge
from openevals.prompts import CONCISENESS_PROMPT, CORRECTNESS_PROMPT

HAIKU = "anthropic:claude-haiku-5-5"
ORDERS = {"4417": "shipped", "9020": "waiting for payment", "3108": "delivered", "7755": "cancelled"}


@tool
def order_status(order_id: str) -> str:
    """Look up the current status of an order by its number."""
    return ORDERS.get(order_id, "order not found")


agent = create_agent(HAIKU, tools=[order_status],
                     system_prompt="You are a support assistant. Look up orders with your tools. Answer in one short sentence.")


def target(inputs: dict) -> dict:
    r = agent.invoke({"messages": [{"role": "user", "content": inputs["question"]}]})
    calls = [tc for m in r["messages"] for tc in (getattr(m, "tool_calls", None) or [])]
    return {"answer": r["messages"][-1].text, "tool_calls": calls}


# ---------- evaluators ----------
def called_right_tool(outputs: dict, reference_outputs: dict) -> bool:
    """Reference-based (code): needs the expected order id, so it only works offline."""
    return any(tc["name"] == "order_status" and tc["args"].get("order_id") == reference_outputs["order_id"]
               for tc in outputs["tool_calls"])


def mentions_order_id(inputs: dict, outputs: dict) -> dict:
    """Reference-free (code): every order number in the question appears in the answer."""
    ids = re.findall(r"\b\d{4}\b", inputs["question"])
    return {"key": "mentions_order_id", "score": int(all(i in outputs["answer"] for i in ids))}


correctness = create_llm_as_judge(prompt=CORRECTNESS_PROMPT, feedback_key="correctness", model=HAIKU)  # needs a reference
conciseness = create_llm_as_judge(prompt=CONCISENESS_PROMPT, feedback_key="conciseness", model=HAIKU)  # reference-free

print("LangSmith tracing on:", os.environ.get("LANGSMITH_TRACING", "not set"),
      "| project:", os.environ.get("LANGSMITH_PROJECT", "default"))

# ---------- OFFLINE: before deploying, on a dataset with reference outputs ----------
print("\n== OFFLINE: dataset examples have inputs AND reference outputs")
DATASET = [
    ({"question": "Where is order 4417?"}, {"order_id": "4417", "status": "shipped"}),
    ({"question": "Has order 9020 gone out yet?"}, {"order_id": "9020", "status": "waiting for payment"}),
    ({"question": "Can you check order 7755 for me?"}, {"order_id": "7755", "status": "cancelled"}),
]
offline = {"called_right_tool": [], "correctness": []}
for inputs, ref in DATASET:
    out = target(inputs)
    offline["called_right_tool"].append(called_right_tool(out, ref))
    offline["correctness"].append(correctness(inputs=inputs, outputs=out["answer"], reference_outputs=ref["status"])["score"])
    print(f"   {inputs['question']!r:40} -> {out['answer']!r}")
for key, vals in offline.items():
    print(f"   {key:18} {sum(vals)}/{len(vals)}")

# ---------- ONLINE: after deploying, on live traffic with no reference outputs ----------
print("\n== ONLINE: production runs have inputs and outputs only, no reference")
TRAFFIC = [
    "Where's my order 3108?",
    "What are your opening hours?",
    "Order 4417, any news?",
    "Is 9020 paid already?",
    "hi",
    "Check 7755 please",
]
FILTER = "run called order_status"   # LangSmith: a filter on the rule, e.g. runs that invoke a specific tool
SAMPLING_RATE = 0.5                  # LangSmith: 0.5 = evaluate half of the runs that pass the filter
rng = random.Random(7)               # fixed seed so the demo picks the same runs each time

for q in TRAFFIC:
    inputs = {"question": q}
    out = target(inputs)
    if not any(tc["name"] == "order_status" for tc in out["tool_calls"]):
        print(f"   {q!r:32} skipped: does not match filter ({FILTER})")
        continue
    if rng.random() >= SAMPLING_RATE:
        print(f"   {q!r:32} skipped: not sampled (rate {SAMPLING_RATE})")
        continue
    code = mentions_order_id(inputs, out)["score"]
    judge = conciseness(inputs=inputs, outputs=out["answer"])["score"]
    print(f"   {q!r:32} EVALUATED  mentions_order_id={code}  conciseness={judge}  | {out['answer']!r}")

# ---------- Why correctness cannot be an online evaluator ----------
print("\n== A reference-based judge on a production run (no reference_outputs to give it)")
try:
    r = correctness(inputs={"question": "Where's my order 3108?"}, outputs="Order 3108 was delivered.")
    print("   ran anyway, score:", r["score"], "| comment starts:", (r.get("comment") or "")[:160])
except Exception as e:
    print(f"   {type(e).__name__}: {str(e)[:200]}")
