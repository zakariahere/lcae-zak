"""3.3 Secret handling: a credential passed as a function argument ends up in the trace.

The key below is FAKE (it only looks like an Anthropic key), so nothing real leaks.
Three traced calls, same function, same fake key:
  1. plain              -> the key is uploaded as-is
  2. LangSmithSecret    -> you mark the value, the SDK masks it before upload
  3. secret anonymizer  -> the SDK detects known key formats and masks them
Then open LangSmith and compare the inputs of the three traces.
"""

from dotenv import find_dotenv, load_dotenv

load_dotenv(find_dotenv())  # tracing destination comes from .env (LANGSMITH_AGENT_ID)

from langsmith import Client, LangSmithSecret, traceable  # noqa: E402
from langsmith.anonymizer import create_secret_anonymizer  # noqa: E402
from langsmith.run_trees import get_cached_client  # noqa: E402

FAKE_KEY = "sk-ant-FAKE0000demo1111not2222a3333real4444key"


def call_weather_api(api_key: str, city: str) -> str:
    return f"Sunny in {city}"


plain = traceable(name="3.3 plain")(call_weather_api)
marked = traceable(name="3.3 LangSmithSecret")(call_weather_api)
redacting_client = Client(anonymizer=create_secret_anonymizer())
anonymized = traceable(name="3.3 anonymizer", client=redacting_client)(call_weather_api)

print("1 plain       :", plain(FAKE_KEY, "Luxembourg"))
print("2 marked      :", marked(LangSmithSecret(FAKE_KEY), "Luxembourg"))
print("3 anonymizer  :", anonymized(FAKE_KEY, "Luxembourg"))

get_cached_client().flush()  # the client calls 1 and 2 use
redacting_client.flush()
print("done: open the three '3.3 ...' traces in LangSmith and look at their inputs")
