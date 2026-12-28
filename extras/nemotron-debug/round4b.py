"""Find out what the deep agent's empty replies contain, and which request setting avoids them."""
import sys
import time

from dotenv import load_dotenv

load_dotenv(sys.argv[1])

from deepagents import create_deep_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool

ORDERS = {"4417": "shipped", "9020": "waiting for payment"}


@tool
def order_status(order_id: str) -> str:
    """Look up the current status of an order by its number."""
    return ORDERS.get(order_id, "order not found")


PROMPT = "You are a support assistant. Look up orders with your tools. Answer in one short sentence."


def run(label, text, max_tokens=80, thinking=False, body=None, show=False, **kw):
    model = init_chat_model(
        "openai:nemotron-lightning", max_tokens=max_tokens, timeout=25, max_retries=0,
        extra_body={"chat_template_kwargs": {"enable_thinking": thinking}, **(body or {})}, **kw,
    )
    agent = create_deep_agent(model=model, tools=[order_status], system_prompt=PROMPT)
    t = time.time()
    try:
        r = agent.invoke({"messages": [{"role": "user", "content": text}]}, {"recursion_limit": 40})
    except Exception as e:
        print(f"## {label}: {time.time() - t:.1f}s {type(e).__name__}: {str(e)[:200]}")
        return
    ai = [m for m in r["messages"] if m.type == "ai"]
    print(f"## {label}: {time.time() - t:.1f}s calls={[(c['name'], c['args']) for m in ai for c in m.tool_calls]} finish={ai[-1].response_metadata.get('finish_reason')} final={ai[-1].text[:120]!r}")
    lp = ai[-1].response_metadata.get("logprobs")
    if lp:
        print("   tokens:", [x["token"] for x in lp["content"]][:45])
    if show:
        print("   files:", {k: str(v)[:250] for k, v in r.get("files", {}).items()})


Q = "Where is order 9020?"
run("greedy + logprobs", Q, temperature=0, logprobs=True)
run("greedy, no prompt cache", Q, temperature=0, body={"cache_prompt": False})
run("greedy, after no-cache", Q, temperature=0)
run("temp 0.6", Q, temperature=0.6, top_p=0.95)
run("file task, no prompt cache", "Look up orders 4417 and 9020, then save a short report of both statuses to /report.md.",
    max_tokens=200, temperature=0, body={"cache_prompt": False}, show=True)
