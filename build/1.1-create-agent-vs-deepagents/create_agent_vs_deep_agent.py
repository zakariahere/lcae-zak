"""create_agent vs create_deep_agent on Claude Haiku: tokens, model calls, and the virtual /report.md file."""
import os
import time

from dotenv import find_dotenv, load_dotenv

load_dotenv(find_dotenv())

from deepagents import create_deep_agent
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool

ORDERS = {"4417": "shipped", "9020": "waiting for payment"}


@tool
def order_status(order_id: str) -> str:
    """Look up the current status of an order by its number."""
    return ORDERS.get(order_id, "order not found")


PROMPT = "You are a support assistant. Look up orders with your tools. Answer in one short sentence."
model = init_chat_model("anthropic:claude-haiku-5-5", max_tokens=1000, timeout=40, max_retries=1)
TASK = "Look up orders 4417 and 9020, then save a short report of both statuses to /report.md."

for name, make, text in (
    ("create_agent", create_agent, "Where is order 9020?"),
    ("create_deep_agent", create_deep_agent, "Where is order 9020?"),
    ("create_deep_agent, report", create_deep_agent, TASK),
):
    agent = make(model=model, tools=[order_status], system_prompt=PROMPT)
    t = time.time()
    r = agent.invoke({"messages": [{"role": "user", "content": text}]}, {"recursion_limit": 40})
    ai = [m for m in r["messages"] if m.type == "ai"]
    print(f"## {name}: {time.time() - t:.1f}s first input={ai[0].usage_metadata['input_tokens']} total in={sum(m.usage_metadata['input_tokens'] for m in ai)} out={sum(m.usage_metadata['output_tokens'] for m in ai)} model calls={len(ai)}")
    print("   calls:", [c["name"] for m in ai for c in m.tool_calls], "| final:", repr(ai[-1].text[:250]))
    if "files" in r:
        print("   files:", {k: str(v)[:300] for k, v in r["files"].items()})
print("on real disk:", os.path.exists("/report.md"), os.path.exists("report.md"))
