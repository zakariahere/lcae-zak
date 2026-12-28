"""3.3 Secret handling: where each redaction tool misses.

A. A FAKE in-house token with no known prefix, sent through the secret anonymizer.
   The preset only knows key formats (sk-ant-, lsv2_pt_, ghp_, ...).
B. A LangSmithSecret put into an f-string to build a header.
   The docs say string construction like f"Bearer {key}" drops the marker.
"""

from dotenv import find_dotenv, load_dotenv

load_dotenv(find_dotenv())

from langsmith import Client, LangSmithSecret, traceable  # noqa: E402
from langsmith.anonymizer import create_secret_anonymizer  # noqa: E402
from langsmith.run_trees import get_cached_client  # noqa: E402

FAKE_INHOUSE_TOKEN = "shop7f3a9c1e5b2d8f4a6c0e"  # fake, no recognisable prefix


def call_inventory(auth: str, item: str) -> str:
    return f"3 x {item} in stock"


def call_vendor(header: str, item: str) -> str:
    return f"{item}: price 12 EUR"


redacting_client = Client(anonymizer=create_secret_anonymizer())
a = traceable(name="3.3 A unknown format", client=redacting_client)(call_inventory)
b = traceable(name="3.3 B f-string")(call_vendor)

print("A:", a(FAKE_INHOUSE_TOKEN, "gift card"))

secret = LangSmithSecret(FAKE_INHOUSE_TOKEN)
print("B:", b(f"Token {secret}", "gift card"))

# C. The fix from the docs: build the string first, then mark the finished value.
c = traceable(name="3.3 C wrap the f-string")(call_vendor)
print("C:", c(LangSmithSecret(f"Token {FAKE_INHOUSE_TOKEN}"), "gift card"))

get_cached_client().flush()
redacting_client.flush()
print("done: open the '3.3 A', '3.3 B' and '3.3 C' traces in LangSmith")
