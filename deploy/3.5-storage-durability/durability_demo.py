"""3.5 Storage durability: kill the process mid-run, then resume from a NEW process.

    uv run python deploy/3.5-storage-durability/durability_demo.py <exit|async|sync> crash
    uv run python deploy/3.5-storage-durability/durability_demo.py <exit|async|sync> resume

The graph books a trip in 3 steps. In "crash", the process dies (os._exit) inside
step 3, like a worker killed during a deploy. "resume" starts fresh and asks the
checkpointer what survived. Checkpoints go to the local Postgres (POSTGRES_URI),
thread id lcae-3.5-<mode>; the crash run deletes only that thread first.
No model calls.
"""

import operator
import os
import sys
from typing import Annotated, TypedDict

from dotenv import find_dotenv, load_dotenv
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.errors import EmptyInputError
from langgraph.graph import END, START, StateGraph

load_dotenv(find_dotenv())
mode, phase = sys.argv[1], sys.argv[2]
assert mode in ("exit", "async", "sync") and phase in ("crash", "resume")
THREAD = {"configurable": {"thread_id": f"lcae-3.5-{mode}"}}


class Trip(TypedDict):
    done: Annotated[list[str], operator.add]


def book_flight(state: Trip) -> dict:
    print("  running book_flight")
    return {"done": ["flight booked"]}


def book_hotel(state: Trip) -> dict:
    print("  running book_hotel")
    return {"done": ["hotel booked"]}


def charge_card(state: Trip) -> dict:
    print("  running charge_card")
    if phase == "crash":
        print("  *** process killed ***")
        os._exit(1)  # no exception, no cleanup: like a worker that dies
    return {"done": ["card charged"]}


builder = StateGraph(Trip)
builder.add_node(book_flight)
builder.add_node(book_hotel)
builder.add_node(charge_card)
builder.add_edge(START, "book_flight")
builder.add_edge("book_flight", "book_hotel")
builder.add_edge("book_hotel", "charge_card")
builder.add_edge("charge_card", END)

with PostgresSaver.from_conn_string(os.environ["POSTGRES_URI"]) as saver:
    graph = builder.compile(checkpointer=saver)

    if phase == "crash":
        saver.delete_thread(THREAD["configurable"]["thread_id"])
        print(f"durability={mode}: starting the trip")
        graph.invoke({"done": []}, THREAD, durability=mode)

    else:
        saved = list(saver.list(THREAD))
        print(f"durability={mode}: {len(saved)} checkpoint(s) survived the crash")
        if saved:
            print("  last saved state:", graph.get_state(THREAD).values)
        print("resuming with invoke(None):")
        try:
            result = graph.invoke(None, THREAD, durability=mode)
            print("  final state:", result)
        except EmptyInputError:
            print("  EmptyInputError: nothing to resume, the trip must start from zero")
