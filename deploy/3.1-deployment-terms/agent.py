"""LCAE 3.1: the GRAPH. The shop-help agent from 2.5, made configurable so one graph can serve several assistants.

langgraph.json lists this file's `graph`. The Agent Server loads it once at startup and creates a default
assistant for it. The `tone` in the context is what each assistant can set differently.
"""
from dataclasses import dataclass

from langchain.agents import create_agent
from langchain.agents.middleware import ModelRequest, dynamic_prompt
from langchain.tools import tool

INFO = {
    "hours": "Open Monday to Saturday, 9:00 to 18:00. Closed on Sunday.",
    "returns": "Returns are accepted within 30 days with the receipt. Sale items cannot be returned.",
    "gift cards": "Gift cards from 10 to 200 EUR, valid for one year.",
    "shipping": "Shipping is free above 50 EUR. Delivery takes 2 to 4 working days.",
}


@tool
def store_info(topic: str) -> str:
    """Get the store's policy on one topic: hours, returns, shipping or gift cards."""
    return INFO.get(topic, "no information on that topic")


@dataclass
class ShopContext:
    tone: str = "friendly"          # an assistant's configuration sets this; the graph code never changes


@dynamic_prompt
def shop_prompt(request: ModelRequest) -> str:
    ctx = request.runtime.context
    tone = ctx.get("tone", "friendly") if isinstance(ctx, dict) else getattr(ctx, "tone", "friendly")
    return f"You help customers of a small shop. Answer in one or two sentences, in a {tone} tone."


graph = create_agent("anthropic:claude-haiku-5-5", tools=[store_info],
                     context_schema=ShopContext, middleware=[shop_prompt])
