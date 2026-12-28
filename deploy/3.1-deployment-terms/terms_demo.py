"""LCAE 3.1: assistants, threads and runs on a real (local) Agent Server.

Start the server first, in this folder:   langgraph dev --no-browser
It serves the graph from agent.py with the same API a cloud deployment has, at http://127.0.0.1:2024.
"""
from langgraph_sdk import get_sync_client

client = get_sync_client(url="http://127.0.0.1:2024")


def ask(thread_id, assistant, question):
    """One RUN: an assistant, optionally on a thread. thread_id=None means a stateless run."""
    state = client.runs.wait(thread_id, assistant, input={"messages": [{"role": "user", "content": question}]})
    content = state["messages"][-1]["content"]
    if isinstance(content, list):                       # content blocks (thinking + text): keep the text
        content = " ".join(b["text"] for b in content if b.get("type") == "text")
    return content


# 1. ASSISTANTS: the server made a default one for the graph "shop"; we add a second with another config
default = client.assistants.search(graph_id="shop", metadata={"created_by": "system"})[0]   # the server tags its own
print("default assistant:", default["assistant_id"], "| graph:", default["graph_id"], "| name:", default["name"])
pirate = client.assistants.create("shop", context={"tone": "pirate"}, name="pirate shop",
                                  assistant_id="00000000-0000-0000-0000-00000000a002", if_exists="do_nothing")
print("second assistant:", pirate["assistant_id"], "| same graph:", pirate["graph_id"], "| context:", pirate["context"])

# 2. THREAD: a saved conversation. Two runs on it, the second relies on the first
thread = client.threads.create()
print("\nthread:", thread["thread_id"])
print("run 1  ->", ask(thread["thread_id"], "shop", "Are you open on Sunday?"))
print("run 2  ->", ask(thread["thread_id"], "shop", "And on the day before, until when?"))
print("runs on this thread:", len(client.runs.list(thread["thread_id"])),
      "| messages in its state:", len(client.threads.get_state(thread["thread_id"])["values"]["messages"]))

# 3. Same thread, other assistant: same conversation, different configuration
print("run 3 (pirate, same thread) ->", ask(thread["thread_id"], pirate["assistant_id"], "Can I return a sale item?"))

# 4. STATELESS runs: no thread, so nothing is remembered between them
print("\nstateless 1 ->", ask(None, "shop", "Are you open on Sunday?"))
print("stateless 2 ->", ask(None, "shop", "And on the day before, until when?"))
