"""Lesson 1.3: after Deep Agents summarizes, is the old history gone? (Haiku, tiny trigger)"""
from dotenv import find_dotenv, load_dotenv
load_dotenv(find_dotenv())

from deepagents.backends import StateBackend
from deepagents.middleware.summarization import SummarizationMiddleware
from deepagents.middleware.filesystem import FilesystemMiddleware
from langchain.agents import create_agent

# --- Postgres checkpointer: threads, checkpoints and interrupts are saved as rows in the app db ---
import atexit, os, time
from contextlib import ExitStack
from langgraph.checkpoint.postgres import PostgresSaver
_pg = ExitStack(); atexit.register(_pg.close)  # keeps the connection open until the script ends
checkpointer = _pg.enter_context(PostgresSaver.from_conn_string(os.environ["POSTGRES_URI"]))
checkpointer.setup()  # creates the tables or runs migrations; a no-op when they are up to date
RUN = f"lcae-1.3-" + time.strftime("%Y%m%d-%H%M%S")  # fresh thread ids each run, so old state never leaks in
print("thread ids start with:", RUN)
# ---------------------------------------------------------------------------------------------------

HAIKU = "anthropic:claude-haiku-5-5"
seen = []


class Spy(SummarizationMiddleware.__mro__[1]):  # plain AgentMiddleware, records what the model receives
    def wrap_model_call(self, request, handler):
        seen.append([f"{m.type}:{m.text[:40]}" for m in request.messages])
        return handler(request)


summ = SummarizationMiddleware(model=HAIKU, backend=StateBackend(), trigger=("messages", 6), keep=("messages", 2))
agent = create_agent(HAIKU, tools=[], middleware=[FilesystemMiddleware(backend=StateBackend()), summ, Spy()], checkpointer=checkpointer,
                     system_prompt="Answer in at most 8 words.")
cfg = {"configurable": {"thread_id": f"{RUN}-t1"}}
for q in ["My project is called Falcon.", "It uses Kafka.", "Deadline is March.", "Team of 4.", "What is my project called?"]:
    out = agent.invoke({"messages": [{"role": "user", "content": q}]}, cfg)

print("LAST REPLY:", out["messages"][-1].text)
print("\nWHAT THE MODEL SAW ON THE LAST CALL:")
for s in seen[-1]:
    print("   ", s)
state = agent.get_state(cfg).values
print(f"\nPERSISTED state['messages']: {len(state['messages'])} messages, first = {state['messages'][0].text[:40]!r}")
print("FILES IN STATE:", list(state.get("files", {})))
for path, f in state.get("files", {}).items():
    body = f["content"] if isinstance(f.get("content"), str) else "\n".join(f.get("content", []))
    print(f"\n{path} (first 300 chars):\n{body[:300]}")
