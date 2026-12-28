"""3.4 Authentication vs authorization, against the local Agent Server on :2024.

Start the server first, in deploy/3.4-auth:  uv run langgraph dev --no-browser
Then run this script. Each step prints the HTTP status or what came back.
"""

import httpx
from langgraph_sdk import get_sync_client

URL = "http://127.0.0.1:2024"


def client(token: str | None):
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    return get_sync_client(url=URL, headers=headers)


def attempt(label: str, fn):
    try:
        result = fn()
        print(f"{label:52} OK   {result}")
        return result
    except httpx.HTTPStatusError as e:
        print(f"{label:52} {e.response.status_code}  {e.response.text[:80]}")


alice, bob, nobody = client("alice-token"), client("bob-token"), client(None)

print("--- 1. no token")
attempt("nobody lists threads", lambda: nobody.threads.search())

print("--- 2. alice (threads:write) creates a thread")
t = attempt("alice creates a thread", lambda: alice.threads.create()["thread_id"])
attempt("alice reads her thread's metadata", lambda: alice.threads.get(t)["metadata"])

print("--- 3. bob (no permissions) tries")
attempt("bob creates a thread", lambda: bob.threads.create())
attempt("bob reads alice's thread", lambda: bob.threads.get(t)["thread_id"])
attempt("bob lists threads", lambda: [x["thread_id"] for x in bob.threads.search()])
attempt("alice lists threads (count)", lambda: len(alice.threads.search()))

print("--- 4. bob's other writes are denied too (deny by default)")
attempt("bob creates an assistant", lambda: bob.assistants.create("notes")["assistant_id"])
attempt("bob starts a stateless run", lambda: bob.runs.wait(None, "notes", input={"messages": [{"role": "user", "content": "hi"}]}))
attempt("alice starts a run on her thread", lambda: alice.runs.wait(t, "notes", input={"messages": [{"role": "user", "content": "hi"}]})["messages"][-1]["content"])

print("--- 5. store: each caller is pinned to their own namespace")
attempt("alice puts a note in ('notes',)", lambda: alice.store.put_item(("notes",), "n1", {"text": "alice's secret"}))
attempt("alice reads it back", lambda: alice.store.get_item(("notes",), "n1")["namespace"])
attempt("bob reads ('alice','notes') n1", lambda: bob.store.get_item(("alice", "notes"), "n1"))
attempt("bob searches ('notes',)", lambda: [i["namespace"] for i in bob.store.search_items(("notes",))["items"]])
attempt("bob puts an item", lambda: bob.store.put_item(("notes",), "n2", {"text": "x"}))
