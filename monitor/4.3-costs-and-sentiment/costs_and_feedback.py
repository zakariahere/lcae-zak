"""4.3 Tracking costs and user sentiment.

Two users chat with a shop agent on Haiku (tag lcae-4.3):
  - LLM cost is AUTOMATIC: LangChain reports token counts and the model name,
    LangSmith multiplies them by its model price table.
  - shipping_quote_api is a paid third-party API: its cost is sent MANUALLY
    with usage_metadata={"total_cost": ...} on a traced child run.
  - each turn records the end user with metadata user_id.
  - after each answer, the "user" clicks thumbs up or down: that is FEEDBACK
    (key user_score, 1 or 0, plus a comment), attached to the turn's root run.
"""

import asyncio
import os
import uuid

from dotenv import find_dotenv, load_dotenv

load_dotenv(find_dotenv())  # tracing destination comes from .env (LANGSMITH_AGENT_ID)

from langchain.agents import create_agent  # noqa: E402
from langchain.chat_models import init_chat_model  # noqa: E402
from langchain.tools import tool  # noqa: E402
from langchain_core.tracers.langchain import wait_for_all_tracers  # noqa: E402
from langsmith import Client, get_current_run_tree, traceable, uuid7  # noqa: E402

QUOTE_PRICE_USD = 0.002  # what the carrier charges us per quote


@traceable(run_type="tool", name="shipping_quote_api")
def shipping_quote_api(country: str) -> str:
    get_current_run_tree().set(usage_metadata={"total_cost": QUOTE_PRICE_USD})  # manual cost
    return {"LU": "4.90 EUR, 2 days", "JP": "39.00 EUR, 9 days"}.get(country, "no quote")


@tool
def shipping_quote(country_code: str) -> str:
    """Get the shipping price and delay to a country, by ISO country code like LU or JP."""
    return shipping_quote_api(country_code)


agent = create_agent(
    model=init_chat_model("anthropic:claude-haiku-5-5", max_tokens=200, timeout=60),
    tools=[shipping_quote],
    system_prompt="You are a support assistant for an online shop. Answer in one short sentence.",
)

# (user, question, thumbs: 1 = up, 0 = down, what the user wrote in the feedback box)
CHATS = [
    ("lcae-4.3-alice", "How much is shipping to Luxembourg?", 1, "quick and clear"),
    ("lcae-4.3-alice", "And how long does it take?", 1, None),
    ("lcae-4.3-bob", "How much is shipping to Japan?", 0, "39 euros?! way too expensive"),
    ("lcae-4.3-bob", "Can you make it cheaper?", 0, "did not help at all"),
]

client = Client()
env = asyncio.run(client.sessions.resolve(
    kind="AGENT",
    id=os.environ["LANGSMITH_AGENT_ID"],
    environment=os.environ["LANGSMITH_AGENT_ENVIRONMENT"].upper(),
))  # the agent environment's tracing session: feedback needs its id

threads = {user: f"lcae-4.3-{uuid7()}" for user in {u for u, *_ in CHATS}}

for user, question, thumbs, comment in CHATS:
    root_id = uuid.uuid4()  # we choose the root run id, so we can attach feedback to it
    config = {
        "run_id": root_id,
        "run_name": "4.3 shop agent",
        "tags": ["lcae-4.3"],
        "metadata": {"user_id": user},              # who was served
        "configurable": {"thread_id": threads[user]},  # one thread per user
    }
    result = agent.invoke({"messages": [{"role": "user", "content": question}]}, config)
    print(f"{user:15} {question}\n{'':15} -> {result['messages'][-1].text}")

    wait_for_all_tracers()  # the run must exist before feedback points at it
    client.create_feedback(
        key="user_score", score=thumbs, comment=comment,
        run_id=root_id, trace_id=root_id, session_id=env.session_id,
    )
    print(f"{'':15}    feedback user_score={thumbs} {comment or ''}")

client.flush()
print("\ndone: open the traces tagged lcae-4.3, then Monitoring -> Users")
