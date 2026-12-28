"""Lesson 1.3: context isolation with a Deep Agents subagent. (Haiku)"""
from dotenv import find_dotenv, load_dotenv
load_dotenv(find_dotenv())

from deepagents import create_deep_agent
from langchain.tools import tool
from langchain_core.callbacks import BaseCallbackHandler


@tool
def fetch_ticket(ticket_id: int) -> str:
    """Fetch one support ticket with its full message thread."""
    filler = " ".join(["The customer repeated the same details about their account and order."] * 60)
    return f"Ticket {ticket_id}: {filler} Root cause: {'expired card' if ticket_id % 2 else 'address typo'}."


class Usage(BaseCallbackHandler):
    def __init__(self):
        self.calls = []

    def on_llm_end(self, response, **kw):
        for gen in response.generations:
            for g in gen:
                um = getattr(g.message, "usage_metadata", None)
                if um:
                    self.calls.append(um["input_tokens"])


agent = create_deep_agent(
    model="anthropic:claude-haiku-5-5", tools=[fetch_ticket],
    system_prompt="Delegate ticket research to a subagent with the task tool; never fetch tickets yourself.")
u = Usage()
out = agent.invoke({"messages": [{"role": "user", "content":
    "Find the root cause of tickets 101, 102, 103 and 104, then give me a 1-line summary."}]},
    {"callbacks": [u]})

print("MAIN AGENT'S MESSAGES:")
for m in out["messages"]:
    if m.type == "tool":
        print(f"   tool {m.name:12} -> {len(m.text):5} chars | {m.text[:90]!r}")
    elif m.type == "ai" and m.tool_calls:
        print(f"   ai calls {[t['name'] for t in m.tool_calls]}")
print("FINAL:", out["messages"][-1].text[:150])
main = [m.usage_metadata["input_tokens"] for m in out["messages"] if m.type == "ai" and m.usage_metadata]
print(f"\nmain agent input tokens per call: {main}")
print(f"all model calls (main + subagents): {len(u.calls)} calls, {sum(u.calls)} input tokens")
