"""Lesson 1.3: transient vs persistent context, and runtime context vs state. (Haiku)"""
from dataclasses import dataclass
from dotenv import find_dotenv, load_dotenv
load_dotenv(find_dotenv())

from langchain.agents import create_agent
from langchain.agents.middleware import before_model, wrap_model_call
from langchain.messages import HumanMessage


@dataclass
class Ctx:
    user_name: str  # runtime context: static for the run, never stored in state


@wrap_model_call
def transient_note(request, handler):
    # Only THIS model call sees the extra message; state is untouched.
    note = HumanMessage(f"(note for this call only: the user is {request.runtime.context.user_name})")
    return handler(request.override(messages=[*request.messages, note]))


@before_model
def persistent_note(state, runtime):
    # Returned dict goes through the reducer: the message is saved in state.
    if not any("persistent" in str(m.content) for m in state["messages"]):
        return {"messages": [HumanMessage("(persistent note: answer in one short sentence)")]}


agent = create_agent("anthropic:claude-haiku-5-5", tools=[], context_schema=Ctx,
                     middleware=[persistent_note, transient_note])
out = agent.invoke({"messages": [{"role": "user", "content": "What's my name?"}]},
                   context=Ctx(user_name="Zak"))
print("REPLY:", out["messages"][-1].text)
print("STATE MESSAGES:")
for m in out["messages"]:
    print(f"  {m.type:6} | {m.text[:70]}")
