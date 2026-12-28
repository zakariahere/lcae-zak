"""3.2 Multi-region serving: tracing with a key from one region, endpoint of another.

Your key belongs to GCP US. Here we point LANGSMITH_ENDPOINT at GCP EU, like a
teammate whose .env is missing the right endpoint (in reverse). Question: does
the traced code crash, or does it run while the trace goes nowhere?
"""

import os

from dotenv import find_dotenv, load_dotenv

load_dotenv(find_dotenv())
os.environ["LANGSMITH_TRACING"] = "true"
os.environ["LANGSMITH_ENDPOINT"] = "https://eu.api.smith.langchain.com"  # wrong region on purpose
# No LANGSMITH_PROJECT here: .env already names a destination (LANGSMITH_AGENT_ID),
# and setting both makes LangSmith trace nothing.

from langsmith import traceable  # noqa: E402
from langsmith.run_trees import get_cached_client  # noqa: E402


@traceable(name="shop_answer")
def shop_answer(question: str) -> str:
    return "Open Monday to Saturday, 9:00 to 18:00."


print("answer:", shop_answer("Opening hours?"))
print("code finished, now waiting for the trace upload...")
get_cached_client().flush()
print("done")
