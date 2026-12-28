"""Lesson 1.3: a huge tool result, with create_agent vs create_deep_agent. (Haiku)"""
from dotenv import find_dotenv, load_dotenv
load_dotenv(find_dotenv())

from deepagents import create_deep_agent
from langchain.agents import create_agent
from langchain.tools import tool


@tool
def fetch_logs(service: str) -> str:
    """Fetch today's logs for a service."""
    lines = [f"2026-12-23T10:{i // 60 % 60:02d}:{i % 60:02d} INFO order {1000 + i} processed ok in 41ms" for i in range(2000)]
    lines[1500] = "2026-12-23T10:25:00 ERROR order 7731 payment declined by issuer"
    return "\n".join(lines)


Q = {"messages": [{"role": "user", "content": "Fetch the checkout logs and tell me which order failed. One line."}]}

for label, agent in (
    ("create_agent", create_agent("anthropic:claude-haiku-5-5", tools=[fetch_logs])),
    ("create_deep_agent", create_deep_agent(model="anthropic:claude-haiku-5-5", tools=[fetch_logs])),
):
    out = agent.invoke(Q)
    calls = [m.usage_metadata["input_tokens"] for m in out["messages"] if m.type == "ai" and m.usage_metadata]
    print(f"\n== {label}: model calls={len(calls)} input tokens per call={calls} total={sum(calls)}")
    for m in out["messages"]:
        if m.type == "tool":
            print(f"   tool {m.name:10} -> {len(m.text):6} chars | {m.text[:110]!r}")
        elif m.type == "ai" and m.tool_calls:
            print(f"   ai calls {[(t['name'], t['args']) for t in m.tool_calls]}")
    print("   FINAL:", out["messages"][-1].text[:120])
    if "files" in out:
        print("   files in state:", list(out["files"]))
