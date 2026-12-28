"""4.4 Online Evals vs Insights: produce a small batch of "production" traffic.

16 one-turn conversations with a shop agent on Haiku (tag lcae-4.4), on purpose a mix of:
  - shipping questions      the agent has a tool, answers well
  - order status questions  the agent has a tool, answers well
  - refund requests         NO tool for refunds: the agent cannot really help
  - product advice          no tool, the agent improvises
  - off-topic               not the shop's job at all
Run it AFTER creating the online evaluator (it scores new traces as they arrive),
and BEFORE creating the insight (it builds categories from recent traces).
"""

import random

from dotenv import find_dotenv, load_dotenv

load_dotenv(find_dotenv())  # tracing destination comes from .env (LANGSMITH_AGENT_ID)

from langchain.agents import create_agent  # noqa: E402
from langchain.chat_models import init_chat_model  # noqa: E402
from langchain.tools import tool  # noqa: E402
from langchain_core.tracers.langchain import wait_for_all_tracers  # noqa: E402


@tool
def shipping_quote(country_code: str) -> str:
    """Get the shipping price and delay to a country, by ISO country code like LU or JP."""
    return {"LU": "4.90 EUR, 2 days", "FR": "6.90 EUR, 3 days", "JP": "39.00 EUR, 9 days"}.get(country_code, "no quote")


@tool
def order_status(order_id: str) -> str:
    """Look up the current status of an order by its number."""
    return {"9020": "shipped on 23 December", "4417": "waiting for payment"}.get(order_id, "order not found")


agent = create_agent(
    model=init_chat_model("anthropic:claude-haiku-5-5", max_tokens=200, timeout=60),
    tools=[shipping_quote, order_status],
    system_prompt="You are a support assistant for an online shop that sells outdoor gear. Answer in at most two sentences.",
)

QUESTIONS = [
    "How much is shipping to France?",
    "How long does delivery to Japan take?",
    "Do you ship to Luxembourg, and how fast?",
    "Where is my order 9020?",
    "Why hasn't order 4417 shipped yet?",
    "Can you check order 5555 for me?",
    "I want a refund for my broken tent, order 9020.",
    "The jacket I got is the wrong size, how do I get my money back?",
    "Refund my order 4417 now please, I changed my mind.",
    "Which sleeping bag is best for winter camping?",
    "Is a 40 litre backpack enough for a 3-day hike?",
    "What boots would you recommend for wet trails?",
    "Can you write me a poem about the sea?",
    "What's the capital of Australia?",
    "Help me fix my Python code, it says IndexError.",
    "This shop is useless, nobody answers my emails!",
]

random.seed(44)
for i, question in enumerate(QUESTIONS, start=1):
    config = {
        "run_name": "4.4 shop agent",
        "tags": ["lcae-4.4"],
        "metadata": {"user_id": f"lcae-4.4-user-{random.randint(1, 6)}"},
    }
    result = agent.invoke({"messages": [{"role": "user", "content": question}]}, config)
    print(f"{i:2}. {question}\n    -> {result['messages'][-1].text}")

wait_for_all_tracers()
print("\ndone: 16 traces tagged lcae-4.4")
