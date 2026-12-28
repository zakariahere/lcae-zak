"""4.2 Grouping traces into threads: the same 3-turn chat, traced three ways.

A  LangGraph agent, ONE thread_id for the whole chat (passed in configurable)
B  the same chat, but a NEW thread_id per turn (a classic bug: the id is made per request)
C  plain @traceable code, thread_id set in metadata on the root function only
Then open LangSmith -> your agent -> Tracing -> the Threads tab, and compare.
Thread ids start with lcae-4.2-, so the Postgres checkpointer rows are easy to find.
"""

import atexit
import os
from contextlib import ExitStack

from dotenv import find_dotenv, load_dotenv

load_dotenv(find_dotenv())  # tracing destination comes from .env (LANGSMITH_AGENT_ID)

from langchain.agents import create_agent  # noqa: E402
from langchain.chat_models import init_chat_model  # noqa: E402
from langchain.tools import tool  # noqa: E402
from langchain_core.tracers.langchain import wait_for_all_tracers  # noqa: E402
from langgraph.checkpoint.postgres import PostgresSaver  # noqa: E402
from langsmith import traceable, uuid7  # noqa: E402
from langsmith.run_trees import get_cached_client  # noqa: E402

_pg = ExitStack()
atexit.register(_pg.close)
checkpointer = _pg.enter_context(PostgresSaver.from_conn_string(os.environ["POSTGRES_URI"]))
checkpointer.setup()


@tool
def order_status(order_id: str) -> str:
    """Look up the current status of an order by its number."""
    return {"9020": "shipped on 23 December"}.get(order_id, "order not found")


agent = create_agent(
    model=init_chat_model("anthropic:claude-haiku-5-5", max_tokens=200, timeout=60),
    tools=[order_status],
    system_prompt="You are a support assistant for an online shop. Answer in one short sentence.",
    checkpointer=checkpointer,  # memory per thread_id, in Postgres
)

TURNS = [
    "Hi, I'm Sam and my order number is 9020.",
    "Where is my order?",
    "What's my name?",
]


def new_thread_id() -> str:
    return f"lcae-4.2-{uuid7()}"  # UUID v7 sorts by time; the prefix marks demo rows


def chat(label: str, thread_ids: list[str]) -> None:
    print(f"\n=== {label}")
    for turn, (text, tid) in enumerate(zip(TURNS, thread_ids), start=1):
        config = {
            "configurable": {"thread_id": tid},  # the ONLY place the thread id is set
            "run_name": f"4.2 {label[0]} turn {turn}",
            "tags": ["lcae-4.2"],
        }
        result = agent.invoke({"messages": [{"role": "user", "content": text}]}, config)
        print(f"  turn {turn} thread={tid[-8:]}  user: {text}")
        print(f"                          agent: {result['messages'][-1].text}")


one = new_thread_id()
chat("A one thread_id for the chat", [one, one, one])
chat("B a new thread_id every turn", [new_thread_id() for _ in TURNS])


# --- C: no LangGraph. thread_id goes in metadata, on the root function only ---
C_THREAD = new_thread_id()


@traceable(name="4.2 C lookup")  # child run: does it get the thread_id too?
def lookup(text: str) -> str:
    return f"looked up: {text[:20]}"


@traceable(name="4.2 C turn", tags=["lcae-4.2"], metadata={"thread_id": C_THREAD})
def plain_turn(text: str) -> str:
    return lookup(text)


print("\n=== C plain @traceable, thread_id on the root only")
for text in TURNS:
    print(" ", plain_turn(text))

wait_for_all_tracers()
get_cached_client().flush()
print(f"\nthreads: A={one[-8:]}  C={C_THREAD[-8:]}  (B made 3 ids)")
print("done: open the Threads tab and filter on tag lcae-4.2")
