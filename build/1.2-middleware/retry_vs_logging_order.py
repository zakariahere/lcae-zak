"""Lesson 1.2: does the logger see 1 call or 3 when a retry middleware sits next to it? (Haiku)"""
from dotenv import find_dotenv, load_dotenv
load_dotenv(find_dotenv())

from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware


class Logging(AgentMiddleware):
    def wrap_model_call(self, request, handler):
        print("    LOG: model call")
        return handler(request)


class Retry(AgentMiddleware):
    def wrap_model_call(self, request, handler):
        for attempt in range(1, 4):
            try:
                return handler(request)
            except RuntimeError as e:
                print(f"    RETRY: attempt {attempt} failed ({e})")
        raise RuntimeError("gave up")


class Flaky(AgentMiddleware):
    """Innermost: fails the first 2 calls, as if the API returned 529 Overloaded."""
    def __init__(self):
        super().__init__()
        self.calls = 0

    def wrap_model_call(self, request, handler):
        self.calls += 1
        if self.calls <= 2:
            raise RuntimeError("overloaded")
        return handler(request)


for order in (["Logging", "Retry"], ["Retry", "Logging"]):
    mws = {"Logging": Logging(), "Retry": Retry()}
    agent = create_agent("anthropic:claude-haiku-5-5", tools=[],
                         middleware=[mws[n] for n in order] + [Flaky()])
    print(f"middleware={order}")
    agent.invoke({"messages": [{"role": "user", "content": "Say hi in 2 words."}]})
