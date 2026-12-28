"""4.1 Reading traces: produce ONE trace worth reading, then read it in LangSmith.

A support agent on Haiku answers one question with three tools:
  order_status     fast, returns a status
  carrier_tracking calls a traced helper that FAILS; the tool catches it and answers anyway
  refund_policy    slow on purpose (2 s)
So the trace succeeds overall, but one nested run is red, and one run eats most of the time.
Find the trace in LangSmith by its name "4.1 support agent" or the tag lcae-4.1.
"""

import time

from dotenv import find_dotenv, load_dotenv

load_dotenv(find_dotenv())  # tracing destination comes from .env (LANGSMITH_AGENT_ID)

from langchain.agents import create_agent  # noqa: E402
from langchain.chat_models import init_chat_model  # noqa: E402
from langchain.tools import tool  # noqa: E402
from langchain_core.tracers.langchain import wait_for_all_tracers  # noqa: E402
from langsmith import traceable  # noqa: E402


@tool
def order_status(order_id: str) -> str:
    """Look up the current status of an order by its number."""
    return {"9020": "shipped on 23 December"}.get(order_id, "order not found")


@traceable(name="carrier_api.lookup")  # a plain function, traced as its own child run
def carrier_api_lookup(order_id: str) -> str:
    raise TimeoutError("carrier API did not answer within 3 s")


@tool
def carrier_tracking(order_id: str) -> str:
    """Find which parcel carrier is delivering an order."""
    try:
        return carrier_api_lookup(order_id)
    except TimeoutError:
        return "carrier unknown right now (tracking service unavailable)"


@tool
def refund_policy(order_id: str) -> str:
    """Tell whether an order can still be refunded."""
    time.sleep(2)  # pretend this is a slow internal service
    return "refundable until 22 January"


model = init_chat_model("anthropic:claude-haiku-5-5", max_tokens=300, timeout=60)
agent = create_agent(
    model=model,
    tools=[order_status, carrier_tracking, refund_policy],
    system_prompt="You are a support assistant for an online shop. Use your tools. Answer in two short sentences.",
)

config = {
    "run_name": "4.1 support agent",          # name of the ROOT run
    "tags": ["lcae-4.1"],                     # strings to filter on
    "metadata": {"app_version": "4.1-demo"},  # key-value pairs to filter on
}
question = "Order 9020: where is it, which carrier has it, and can I still get a refund?"

t = time.time()
result = agent.invoke({"messages": [{"role": "user", "content": question}]}, config)
print(f"answer ({time.time() - t:.1f}s): {result['messages'][-1].text}")

wait_for_all_tracers()  # upload the trace before the process exits
print("done: open the trace '4.1 support agent' in LangSmith")
