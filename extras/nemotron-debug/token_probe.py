"""Catch a blank run on /completion and show the token ids and probabilities it produced. ~60 s cap."""
import json
import sys
import time
import urllib.request

ROOT = sys.argv[1]


def post(path, body, timeout=25):
    req = urllib.request.Request(ROOT + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))


filler = "\n".join(f"Note {i}: shelf {i} holds {i * 7} boxes." for i in range(160))
msgs = [{"role": "user", "content": filler + "\n\nReply with exactly one word: the capital of France."}]
prompt = post("/apply-template", {"messages": msgs, "chat_template_kwargs": {"enable_thinking": False}})["prompt"]
print("prompt tail:", repr(prompt[-80:]))

start, n = time.time(), 0
while time.time() - start < 60:
    n += 1
    d = post("/completion", {"prompt": prompt, "temperature": 0, "n_predict": 12, "cache_prompt": False,
                             "return_tokens": True, "n_probs": 3})
    toks = d.get("tokens", [])
    ok = "Paris" in d["content"]
    print(f"try {n}: {'ok   ' if ok else 'BLANK'} content={d['content']!r} tokens={toks} stop={d.get('stop_type')}", flush=True)
    if not ok:
        for p in d.get("completion_probabilities", [])[:4]:
            print("   ", {k: p.get(k) for k in ("id", "token", "logprob", "prob")},
                  "top:", [(t.get("id"), t.get("token"), t.get("logprob", t.get("prob"))) for t in p.get("top_logprobs", p.get("probs", []))])
        break
tk = post("/detokenize", {"tokens": [0, 1, 2]})
print("detokenize [0,1,2]:", tk)
