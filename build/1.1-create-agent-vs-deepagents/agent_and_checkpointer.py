"""create_agent basics: one tool, five runs, then memory per thread with a checkpointer."""
import time

from dotenv import find_dotenv, load_dotenv

load_dotenv(find_dotenv())

from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool

# --- Postgres checkpointer: threads, checkpoints and interrupts are saved as rows in the app db ---
import atexit, os, time
from contextlib import ExitStack
from langgraph.checkpoint.postgres import PostgresSaver
_pg = ExitStack(); atexit.register(_pg.close)  # keeps the connection open until the script ends
checkpointer = _pg.enter_context(PostgresSaver.from_conn_string(os.environ["POSTGRES_URI"]))
checkpointer.setup()  # creates the tables or runs migrations; a no-op when they are up to date
RUN = f"lcae-1.1-" + time.strftime("%Y%m%d-%H%M%S")  # fresh thread ids each run, so old state never leaks in
print("thread ids start with:", RUN)
# ---------------------------------------------------------------------------------------------------

ORDERS = {"4417": "shipped", "9020": "waiting for payment"}
calls = []


@tool
def order_status(order_id: str) -> str:
    """Look up the current status of an order by its number."""
    calls.append(order_id)
    return ORDERS.get(order_id, "order not found")


model = init_chat_model("anthropic:claude-haiku-5-5", max_tokens=200, timeout=60)

PROMPT = "You are a support assistant. Look up orders with your tools. Answer in one short sentence."
agent = create_agent(model=model, tools=[order_status], system_prompt=PROMPT)
print("type:", type(agent))

for i in range(5):
    calls.clear()
    t = time.time()
    result = agent.invoke({"messages": [{"role": "user", "content": "Where is order 9020?"}]})
    print(f"\n--- run {i} {time.time() - t:.1f}s tool calls: {calls}")
    for m in result["messages"]:
        print(f"{m.type:6}", repr(m.text), getattr(m, "tool_calls", "") or "")

print("\n=== checkpointer")
agent2 = create_agent(model=model, tools=[order_status], system_prompt=PROMPT, checkpointer=checkpointer)
for i in range(3):
    a = {"configurable": {"thread_id": f"{RUN}-a{i}"}}
    b = {"configurable": {"thread_id": f"{RUN}-b{i}"}}
    agent2.invoke({"messages": [{"role": "user", "content": "My order number is 4417."}]}, a)
    q = {"messages": [{"role": "user", "content": "What is my order number?"}]}
    same = agent2.invoke(q, a)
    other = agent2.invoke(q, b)
    print("same thread: ", len(same["messages"]), repr(same["messages"][-1].text))
    print("other thread:", len(other["messages"]), repr(other["messages"][-1].text))
