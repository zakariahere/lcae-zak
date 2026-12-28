"""LCAE 2.5: a tiny store-help agent that leaves real traces in LangSmith, ready to become dataset examples.

Run it in your own terminal: YOU are the customer. For each question the agent answers, then you read the
answer and rate it: 1 = thumbs up, 0 = thumbs down. Your rating becomes user feedback on that trace, so in
LangSmith you can filter the bad ones and turn them into dataset examples. The exercise happens in the UI.
"""
import uuid

from dotenv import find_dotenv, load_dotenv
load_dotenv(find_dotenv())   # walks up from this file to the repo's .env, whatever folder you run it from
# .env: LANGSMITH_AGENT_ID + LANGSMITH_AGENT_ENVIRONMENT say where traces land (agent + environment)

from langchain.agents import create_agent
from langchain.tools import tool
from langsmith import Client

INFO = {
    "hours": "Open Monday to Saturday, 9:00 to 18:00. Closed on Sunday.",
    "returns": "Returns are accepted within 30 days with the receipt. Sale items cannot be returned.",
    "shipping": "Shipping is free above 50 EUR. Delivery takes 2 to 4 working days.",
}


@tool
def store_info(topic: str) -> str:
    """Get the store's policy on one topic: hours, returns or shipping."""
    return INFO.get(topic, "no information on that topic")


agent = create_agent("anthropic:claude-haiku-5-5", tools=[store_info],
                     system_prompt="You help customers of a small shop. Answer in one or two sentences.")

SCENARIOS = [
    "Are you open on Sunday?",
    "What time do you close on Saturday?",
    "Can I return a shirt I bought 2 weeks ago?",
    "I bought a jacket on sale, can I bring it back?",
    "How long does delivery take?",
    "Do you price match other shops?",       # the tool has nothing on this
    "Is shipping free for a 30 EUR order?",
    "Do you sell gift cards?",               # the tool has nothing on this either
]

client = Client()
for question in SCENARIOS:
    run_id = uuid.uuid4()                    # we pick the trace id, so we can attach feedback to it
    result = agent.invoke({"messages": [{"role": "user", "content": question}]},
                          config={"run_id": run_id, "tags": ["lcae-2.5-rated"]})   # the tag lets you filter these
    print(f"\nCustomer: {question}\nAgent:    {result['messages'][-1].content}")

    # 1. the agent has answered  2. you read it  3. you rate it, like the thumbs buttons under a chat reply
    thumbs = ""
    while thumbs not in ("0", "1"):
        thumbs = input("Your rating, 1 = thumbs up, 0 = thumbs down: ").strip()
    client.create_feedback(run_id, key="user_thumbs", score=int(thumbs))

client.flush()
print("\nTraces are in LangSmith: agent lca-lc-foundations -> Tracing -> Local, tag lcae-2.5-rated")
