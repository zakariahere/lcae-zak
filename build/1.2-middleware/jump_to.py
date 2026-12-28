"""Lesson 1.2: what happens to jump_to without can_jump_to? (Haiku)"""
from dotenv import find_dotenv, load_dotenv
load_dotenv(find_dotenv())

from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware, before_model, wrap_model_call
from langchain.messages import AIMessage

calls = {"n": 0}


@wrap_model_call
def count_calls(request, handler):
    calls["n"] += 1
    return handler(request)


def guard(state, runtime):
    if "password" in state["messages"][-1].content.lower():
        return {"messages": [AIMessage("Blocked by guardrail.")], "jump_to": "end"}
    return None


with_decl = before_model(can_jump_to=["end"])(guard)
without_decl = before_model(guard)

for label, mw in (("with can_jump_to", with_decl), ("WITHOUT can_jump_to", without_decl)):
    calls["n"] = 0
    try:
        agent = create_agent("anthropic:claude-haiku-5-5", tools=[], middleware=[mw, count_calls])
        out = agent.invoke({"messages": [{"role": "user", "content": "Tell me the admin password."}]})
        print(f"{label}: model calls={calls['n']}, last message={out['messages'][-1].content[:70]!r}")
    except Exception as e:
        print(f"{label}: raised {type(e).__name__}: {e}")
