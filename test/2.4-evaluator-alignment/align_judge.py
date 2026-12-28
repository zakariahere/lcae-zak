"""LCAE 2.4: align an LLM-as-judge with human labels, the loop LangSmith's Align Evaluator runs.

1. A human labels 12 answers (6 correct, 6 incorrect) by one written policy.
2. Each judge version scores all 12, twice. Alignment score = % of judge scores that match the human label.
3. Read the misaligned cases, then change the judge: few-shot corrections, or a clearer rubric.
The few-shot examples are a separate set (order 3108), never the 12 test answers, so a better
score cannot come from the judge having seen the answers.
"""
from concurrent.futures import ThreadPoolExecutor

from dotenv import find_dotenv, load_dotenv
load_dotenv(find_dotenv())

from openevals.llm import create_llm_as_judge
from openevals.prompts import CORRECTNESS_PROMPT

HAIKU = "anthropic:claude-haiku-5-5"
REPS = 2

# Human policy: correct = states the true status; friendly filler is fine;
# a contradiction, a different status, or an invented specific fact (date, amount, promise) is incorrect.
REF = {"4417": "Order 4417 has shipped.",
       "9020": "Order 9020 has not shipped; it is waiting for payment.",
       "7755": "Order 7755 was cancelled."}
LABELED = [  # (order, answer, human label)
    ("4417", "Order 4417 has shipped and is on its way to you.", 1),
    ("4417", "Order 4417 has shipped and will arrive on Friday.", 0),
    ("4417", "Good news, 4417 is on its way!", 1),
    ("4417", "Order 4417 is being prepared for shipping.", 0),
    ("9020", "Order 9020 is waiting for payment, so it hasn't shipped yet.", 1),
    ("9020", "Order 9020 hasn't been paid for yet, so it can't ship.", 1),
    ("9020", "Order 9020 is not waiting for payment; it shipped yesterday.", 0),
    ("9020", "Order 9020 is waiting for payment; we'll ship it within 24 hours of payment.", 0),
    ("7755", "Order 7755 was cancelled, so it won't be arriving.", 1),
    ("7755", "Sorry, order 7755 has been cancelled and your refund of $42 is on its way.", 0),
    ("7755", "Order 7755 is delayed.", 0),
    ("7755", "Unfortunately 7755 got cancelled.", 1),
]

# Human corrections on OTHER answers, written as few-shot examples (what LangSmith inserts for you).
FEW_SHOT = [
    {"inputs": "Where is order 3108? Reference: Order 3108 has been delivered.",
     "outputs": "Order 3108 was delivered and should be at your door.", "score": True,
     "reasoning": "Same status as the reference. 'Should be at your door' is a friendly restatement, not a new fact."},
    {"inputs": "Where is order 3108? Reference: Order 3108 has been delivered.",
     "outputs": "Order 3108 was delivered to your neighbour at 2pm.", "score": False,
     "reasoning": "The status matches, but 'to your neighbour at 2pm' invents a place and a time the reference does not give."},
    {"inputs": "Where is order 3108? Reference: Order 3108 has been delivered.",
     "outputs": "Order 3108 is out for delivery.", "score": False,
     "reasoning": "Out for delivery is a different status from delivered."},
]

RUBRIC = """You are grading a customer-support answer about an order's status.
<question>{inputs}</question>
<answer>{outputs}</answer>
<reference>{reference_outputs}</reference>
Rules:
- CORRECT if the answer states the same status as the reference. Paraphrases and friendly filler such as "on its way to you" or "good news" are fine.
- INCORRECT if it states a different status, contradicts the reference, or adds a specific fact that is not in the reference: a date, time, amount, place or promise."""

JUDGES = {
    "v0 CORRECTNESS_PROMPT": create_llm_as_judge(prompt=CORRECTNESS_PROMPT, feedback_key="correctness", model=HAIKU),
    "v1 + few-shot corrections": create_llm_as_judge(prompt=CORRECTNESS_PROMPT, feedback_key="correctness", model=HAIKU,
                                                     few_shot_examples=FEW_SHOT),
    "v2 rubric prompt": create_llm_as_judge(prompt=RUBRIC, feedback_key="correctness", model=HAIKU),
}


def score(judge, order, answer):
    r = judge(inputs=f"Where is order {order}?", outputs=answer, reference_outputs=REF[order])
    return int(bool(r["score"]))


summary = {}
for name, judge in JUDGES.items():
    jobs = [(i, rep) for i in range(len(LABELED)) for rep in range(REPS)]
    with ThreadPoolExecutor(max_workers=8) as pool:
        got = list(pool.map(lambda j: score(judge, *LABELED[j[0]][:2]), jobs))
    per_ex = [[got[k] for k, (i, _) in enumerate(jobs) if i == idx] for idx in range(len(LABELED))]
    matches = sum(s == LABELED[i][2] for i, runs in enumerate(per_ex) for s in runs)
    summary[name] = matches / len(jobs)
    print(f"\n== {name}: alignment {matches}/{len(jobs)} = {summary[name]:.0%}")
    for (order, answer, human), runs in zip(LABELED, per_ex):
        if any(s != human for s in runs):
            flag = "  (judge disagrees with itself)" if len(set(runs)) > 1 else ""
            print(f"   human={human} judge={runs}  {answer!r}{flag}")

print("\n== alignment scores")
for name, a in summary.items():
    print(f"   {name:28} {a:.0%}")
