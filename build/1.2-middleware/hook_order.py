"""Lesson 1.2 code-along: in what order do middleware hooks run? (runs on Claude Haiku)"""
from dotenv import find_dotenv, load_dotenv
load_dotenv(find_dotenv())

from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware
from langchain.tools import tool


@tool
def get_weather(city: str) -> str:
    """Get the weather for a city."""
    return f"Sunny, 21C in {city}"


class Spy(AgentMiddleware):
    """Prints each hook as it runs, tagged with its name."""
    def __init__(self, tag):
        super().__init__()
        self.tag = tag

    @property
    def name(self):  # each middleware instance in one agent needs a unique name
        return f"Spy{self.tag}"

    def before_agent(self, state, runtime):
        print(f"  {self.tag}.before_agent")

    def before_model(self, state, runtime):
        print(f"  {self.tag}.before_model")

    def wrap_model_call(self, request, handler):
        print(f"  {self.tag}.wrap_model_call  -> in")
        response = handler(request)
        print(f"  {self.tag}.wrap_model_call  <- out")
        return response

    def after_model(self, state, runtime):
        print(f"  {self.tag}.after_model")

    def wrap_tool_call(self, request, handler):
        print(f"  {self.tag}.wrap_tool_call   -> {request.tool_call['name']}")
        return handler(request)

    def after_agent(self, state, runtime):
        print(f"  {self.tag}.after_agent")


agent = create_agent(
    model="anthropic:claude-haiku-5-5",
    tools=[get_weather],
    middleware=[Spy("A"), Spy("B")],
)
result = agent.invoke({"messages": [{"role": "user", "content": "Weather in Luxembourg? One short line."}]})
print("FINAL:", result["messages"][-1].content)
