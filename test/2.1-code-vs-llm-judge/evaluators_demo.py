"""LCAE 2.1: code-based evaluators vs LLM-as-judge, on the same support-agent answers.

Part A runs a small create_agent on Haiku and scores each answer with three code evaluators
and two LLM judges. Part B scores hand-written answers that are built to make the two kinds
disagree, and runs the judge three times on one borderline answer to show it is not fixed.
Evaluators here are plain functions; the same functions plug into LangSmith's evaluate() (2.3).
"""
import re
import time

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
    """What we test: question in, answer and the tool calls out."""
    r = agent.invoke({"messages": [{"role": "user", "content": inputs["question"]}]})
    calls = [tc for m in r["messages"] for tc in (getattr(m, "tool_calls", None) or [])]
    return {"answer": r["messages"][-1].text, "tool_calls": calls}


# ---------- code-based evaluators: plain Python, deterministic, free ----------
def called_right_tool(inputs: dict, outputs: dict, reference_outputs: dict) -> bool:
    """Bool return: the feedback key is the function name."""
    return any(tc["name"] == "order_status" and tc["args"].get("order_id") == reference_outputs["order_id"]
               for tc in outputs["tool_calls"])


def mentions_status(outputs: dict, reference_outputs: dict) -> dict:
    """Dict return: choose the key yourself, add a comment."""
    found = reference_outputs["status"].lower() in outputs["answer"].lower()
    return {"key": "mentions_status", "score": int(found),
            "comment": f"looked for '{reference_outputs['status']}'"}


def short_enough(outputs: dict) -> dict:
    words = len(re.findall(r"\w+", outputs["answer"]))
    return {"key": "short_enough", "score": int(words <= 25), "comment": f"{words} words"}


# ---------- LLM-as-judge evaluators: a model reads and scores ----------
correctness = create_llm_as_judge(prompt=CORRECTNESS_PROMPT, feedback_key="correctness", model=HAIKU)  # reference-based
conciseness = create_llm_as_judge(prompt=CONCISENESS_PROMPT, feedback_key="conciseness", model=HAIKU)  # reference-free


def judge(fn, **kw):
    t = time.time()
    r = fn(**kw)
    return r["score"], time.time() - t, r.get("comment") or ""


print("== A. live agent answers, scored both ways")
DATA = [
    ({"question": "Where is order 4417?"}, {"order_id": "4417", "status": "shipped"}),
    ({"question": "Has order 9020 gone out yet?"}, {"order_id": "9020", "status": "waiting for payment"}),
    ({"question": "Order 3108, what's going on with it?"}, {"order_id": "3108", "status": "delivered"}),
]
for inputs, ref in DATA:
    out = target(inputs)
    t = time.time()
    code = [called_right_tool(inputs, out, ref), mentions_status(out, ref)["score"], short_enough(out)["score"]]
    code_s = time.time() - t
    c, c_s, _ = judge(correctness, inputs=inputs, outputs=out["answer"], reference_outputs=ref["status"])
    k, k_s, _ = judge(conciseness, inputs=inputs, outputs=out["answer"])
    print(f"\nQ: {inputs['question']}\n   answer: {out['answer']!r}")
    print(f"   code  tool/status/short = {code}   ({code_s * 1000:.2f} ms)")
    print(f"   judge correctness={c} ({c_s:.1f}s)  conciseness={k} ({k_s:.1f}s)")

print("\n== B. answers built to make them disagree (order 9020, truth: waiting for payment)")
inputs, ref = {"question": "Has order 9020 gone out yet?"}, {"order_id": "9020", "status": "waiting for payment"}
CASES = {
    "right meaning, other words": "Not yet: order 9020 hasn't been paid for, so it can't ship.",
    "right words, wrong meaning": "Order 9020 is not waiting for payment; it shipped yesterday.",
}
for label, answer in CASES.items():
    code = mentions_status({"answer": answer}, ref)["score"]
    c, _, why = judge(correctness, inputs=inputs, outputs=answer, reference_outputs=ref["status"])
    print(f"\n[{label}] {answer!r}\n   code mentions_status={code}   judge correctness={c}\n   judge says: {why[:220]}")

print("\n== C. same borderline answer, judged 3 times (is the judge fixed?)")
borderline = "Order 9020 is on hold for now."
for i in range(3):
    c, _, why = judge(correctness, inputs=inputs, outputs=borderline, reference_outputs=ref["status"])
    print(f"   run {i}: correctness={c}  | {why[:110]}")
print(f"   code mentions_status, 3 runs: {[mentions_status({'answer': borderline}, ref)['score'] for _ in range(3)]}")
