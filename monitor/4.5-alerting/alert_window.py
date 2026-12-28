"""4.5 Alerting: make a bad few minutes, then read it the way an alert would.

Part 1 sends 12 requests to a "checkout bot" (tag lcae-4.5) within about a minute:
  - every request asks Haiku for a one-line reply            -> Cost
  - a flaky inventory API raises on some requests, uncaught  -> Errors
  - a slow upstream adds 3 s to some requests                -> Latency
  - the user leaves a 1 or 0 score (0 when it failed)        -> Feedback Score
Part 2 reads those root runs back from LangSmith and computes the five alert metrics
(Run Count, Errors count and percent, average Latency, total Cost, average Feedback),
then checks them against example thresholds, as an alert's "Alert When" would.
No alert is created: alerts are configured in the UI (Monitoring -> Alerts -> + Alert).
"""

import asyncio
import os
import random
import time
import uuid
import warnings
from datetime import datetime, timedelta, timezone

from dotenv import find_dotenv, load_dotenv

load_dotenv(find_dotenv())  # tracing destination comes from .env (LANGSMITH_AGENT_ID)

from langchain.chat_models import init_chat_model  # noqa: E402
from langchain_core.tracers.langchain import wait_for_all_tracers  # noqa: E402
from langsmith import Client, traceable  # noqa: E402

warnings.filterwarnings("ignore", message=".*list_runs.*")
model = init_chat_model("anthropic:claude-haiku-5-5", max_tokens=60, timeout=60)


class RateLimitExceeded(Exception):
    pass


@traceable(run_type="tool", name="inventory_api")
def inventory_api(item: str, flaky: bool) -> str:
    if flaky:
        raise RateLimitExceeded("inventory API: 429 Too Many Requests")
    return f"{item}: 3 in stock"


@traceable(name="4.5 checkout bot", tags=["lcae-4.5"])
def checkout_bot(item: str, flaky: bool, slow: bool) -> str:
    stock = inventory_api(item, flaky)  # not caught: the whole request fails
    if slow:
        time.sleep(3)  # slow upstream
    return model.invoke(f"In one short sentence, tell a customer: {stock}").text


client = Client()
env = asyncio.run(client.sessions.resolve(
    kind="AGENT",
    id=os.environ["LANGSMITH_AGENT_ID"],
    environment=os.environ["LANGSMITH_AGENT_ENVIRONMENT"].upper(),
))

random.seed(45)
start = datetime.now(timezone.utc)
print("part 1: 12 requests")
for i in range(12):
    item = random.choice(["tent", "headlamp", "rain jacket", "stove"])
    flaky, slow = random.random() < 0.3, random.random() < 0.3
    run_id = uuid.uuid4()
    try:
        reply = checkout_bot(item, flaky, slow, langsmith_extra={"run_id": run_id})
        score, shown = 1, reply
    except RateLimitExceeded as e:
        score, shown = 0, f"ERROR {e}"
    wait_for_all_tracers()
    client.create_feedback(key="user_score", score=score, run_id=run_id, trace_id=run_id, session_id=env.session_id)
    print(f"  {i + 1:2} {item:12} slow={str(slow):5} -> {shown}")

client.flush()
print("\npart 2: waiting 20 s for ingestion, then reading the window back")
time.sleep(20)
window_min = int((datetime.now(timezone.utc) - start).total_seconds() // 60) + 1
runs = list(client.list_runs(
    project_id=env.session_id, is_root=True,
    filter='and(eq(name, "4.5 checkout bot"), has(tags, "lcae-4.5"))',
    start_time=start - timedelta(seconds=5),
))
errors = [r for r in runs if r.error]
latency = [(r.end_time - r.start_time).total_seconds() for r in runs if r.end_time]
cost = sum(float(r.total_cost or 0) for r in runs)
scores = [f.score for f in client.list_feedback(run_ids=[r.id for r in runs], feedback_key=["user_score"])]
n = len(runs)

metrics = [
    ("Run Count  (total)", n, "<", 20, "volume dropped below expected"),
    ("Errors     (count)", len(errors), ">=", 3, "3 or more failed runs"),
    ("Errors     (percent)", 100 * len(errors) / max(n, 1), ">=", 10, "10% or more of runs failed"),
    ("Latency    (avg s)", sum(latency) / max(len(latency), 1), ">=", 2, "average run 2 s or slower"),
    ("Cost       (total $)", cost, ">=", 0.01, "spent 1 cent or more"),
    ("Feedback   (avg user_score)", sum(scores) / max(len(scores), 1), "<", 0.8, "average satisfaction under 0.8"),
]
ops = {">=": lambda a, b: a >= b, "<": lambda a, b: a < b}
print(f"window: last {window_min} min, {n} root runs, {len(scores)} feedback scores\n")
for name, value, op, threshold, meaning in metrics:
    fired = ops[op](value, threshold)
    print(f"  {name:28} = {value:10.4f}   rule {op} {threshold:<6} -> {'FIRES' if fired else 'quiet'}   ({meaning})")
