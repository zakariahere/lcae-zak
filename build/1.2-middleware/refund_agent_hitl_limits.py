"""Lesson 1.2: refund agent = HITL + ToolCallLimit(thread) + fallback, on Haiku."""
import sys
from dotenv import find_dotenv, load_dotenv
load_dotenv(find_dotenv())

from langchain.agents import create_agent
from langchain.agents.middleware import (
    HumanInTheLoopMiddleware, ModelFallbackMiddleware, ToolCallLimitMiddleware)
from langchain.tools import tool

# --- Postgres checkpointer: threads, checkpoints and interrupts are saved as rows in the app db ---
import atexit, os, time
from contextlib import ExitStack
from langgraph.checkpoint.postgres import PostgresSaver
_pg = ExitStack(); atexit.register(_pg.close)  # keeps the connection open until the script ends
checkpointer = _pg.enter_context(PostgresSaver.from_conn_string(os.environ["POSTGRES_URI"]))
checkpointer.setup()  # creates the tables or runs migrations; a no-op when they are up to date
RUN = f"lcae-1.2-" + time.strftime("%Y%m%d-%H%M%S")  # fresh thread ids each run, so old state never leaks in
print("thread ids start with:", RUN)
# ---------------------------------------------------------------------------------------------------
from langgraph.types import Command

executed = []
HITL = lambda: HumanInTheLoopMiddleware(interrupt_on={"refund_order": {"allowed_decisions": ["approve", "reject"]}})
LIMIT = lambda: ToolCallLimitMiddleware(tool_name="refund_order", thread_limit=2)


@tool
def refund_order(order_id: str) -> str:
    """Refund an order by id."""
    executed.append(order_id)
    return f"Refunded {order_id}"


SWAP = len(sys.argv) > 2


def build(checkpointer):
    return create_agent(
        "anthropic:claude-haiku-5-5",
        tools=[refund_order],
        system_prompt="You are a support agent. Use refund_order when asked. Be brief.",
        middleware=[ModelFallbackMiddleware("anthropic:claude-sonnet-5-6")] + (
            [HITL(), LIMIT()] if not SWAP else [LIMIT(), HITL()]),
        checkpointer=checkpointer,
    )


mode = sys.argv[1] if len(sys.argv) > 1 else "with"
if mode == "without":
    agent = build(None)
    out = agent.invoke({"messages": [{"role": "user", "content": "Refund order A1."}]})
    print("WITHOUT checkpointer: interrupted?", "__interrupt__" in out, "| executed:", executed)
    try:
        agent.invoke(Command(resume={"decisions": [{"type": "approve"}]}))
        print("resume: no error | executed:", executed)
    except Exception as e:
        print(f"resume: {type(e).__name__}: {str(e)[:160]}")
    sys.exit()

agent = build(checkpointer)
cfg = {"configurable": {"thread_id": f"{RUN}-ticket-42"}}
for oid in ("A1", "B2", "C3"):
    out = agent.invoke({"messages": [{"role": "user", "content": f"Refund order {oid}."}]}, cfg)
    if "__interrupt__" in out:
        req = out["__interrupt__"][0].value["action_requests"][0]
        print(f"[{oid}] PAUSED for approval: {req['name']}({req['args']}) -> approving")
        out = agent.invoke(Command(resume={"decisions": [{"type": "approve"}]}), cfg)
    else:
        print(f"[{oid}] no pause")
    print(f"[{oid}] reply: {out['messages'][-1].text[:90]!r}")
print("refunds actually executed:", executed)
