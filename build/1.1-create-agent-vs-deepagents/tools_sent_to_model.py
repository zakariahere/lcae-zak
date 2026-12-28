"""Compare what create_agent and create_deep_agent send to the model, then run the deep agent once."""
import importlib.metadata as md
import inspect
import time

from dotenv import find_dotenv, load_dotenv

load_dotenv(find_dotenv())

from deepagents import create_deep_agent
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_core.callbacks import BaseCallbackHandler

print({p: md.version(p) for p in ("deepagents", "langchain", "langgraph")})
print("params:", list(inspect.signature(create_deep_agent).parameters))

ORDERS = {"4417": "shipped", "9020": "waiting for payment"}


@tool
def order_status(order_id: str) -> str:
    """Look up the current status of an order by its number."""
    return ORDERS.get(order_id, "order not found")


class Spy(BaseCallbackHandler):
    def __init__(self):
        self.tools = None

    def on_chat_model_start(self, serialized, messages, **kw):
        if self.tools is None:
            self.tools = [t.get("name") or t["function"]["name"] for t in kw.get("invocation_params", {}).get("tools", [])]


model = init_chat_model("anthropic:claude-haiku-5-5", max_tokens=1000, timeout=40, max_retries=1)
PROMPT = "You are a support assistant. Look up orders with your tools. Answer in one short sentence."
simple = create_agent(model=model, tools=[order_status], system_prompt=PROMPT)
deep = create_deep_agent(model=model, tools=[order_status], system_prompt=PROMPT)
print("types:", type(simple).__name__, type(deep).__name__)


def run(label, agent, text, show=False):
    spy = Spy()
    t = time.time()
    try:
        r = agent.invoke({"messages": [{"role": "user", "content": text}]}, {"callbacks": [spy], "recursion_limit": 40})
    except Exception as e:
        print(f"## {label}: {time.time() - t:.1f}s {type(e).__name__}: {str(e)[:300]} tools={spy.tools}")
        return
    ai = [m for m in r["messages"] if m.type == "ai"]
    print(f"## {label}: {time.time() - t:.1f}s first input tokens={ai[0].usage_metadata['input_tokens']} model calls={len(ai)} tools={spy.tools}")
    print("   calls:", [c["name"] for m in ai for c in m.tool_calls], "| final:", repr(ai[-1].text[:200]))
    if show:
        print("   files:", {k: str(v)[:200] for k, v in r.get("files", {}).items()})
        print("   todos:", r.get("todos"))


for i in range(2):
    run(f"create_agent #{i}", simple, "Where is order 9020?")
    run(f"create_deep_agent #{i}", deep, "Where is order 9020?")
run("deep, file task", deep, "Look up orders 4417 and 9020, then save a short report of both statuses to /report.md.", show=True)
