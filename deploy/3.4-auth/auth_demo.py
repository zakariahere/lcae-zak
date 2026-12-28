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
