"""Can a request switch speculation off? Then: blank rate by prompt length, speculation on vs off. ~60 s cap."""
import json
import sys
import time
import urllib.request

ROOT = sys.argv[1]


def post(path, body, timeout=25):
    req = urllib.request.Request(ROOT + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))


def slot_spec():
    s = json.load(urllib.request.urlopen(ROOT + "/slots", timeout=10))[0]
    return {k: v for k, v in s["params"].items() if k.startswith("speculative")}


def chat(lines, extra):
    filler = "\n".join(f"Note {i}: shelf {i} holds {i * 7} boxes." for i in range(lines))
    body = {
        "model": "nemotron-lightning", "temperature": 0, "max_tokens": 16, "cache_prompt": False,
        "messages": [{"role": "user", "content": filler + "\n\nReply with exactly one word: the capital of France."}],
        "chat_template_kwargs": {"enable_thinking": False}, **extra,
    }
    t = time.time()
    d = post("/v1/chat/completions", body)
    return d["usage"]["prompt_tokens"], d["choices"][0]["message"]["content"], time.time() - t, d.get("timings", {})


start = time.time()
for label, extra in (("default", {}), ("types=none", {"speculative.types": "none"}), ("n_max=0", {"speculative.n_max": 0})):
    p, text, dt, tm = chat(5, extra)
    print(f"{label:11} -> {text!r} {dt:.1f}s draft_n={tm.get('draft_n')} accepted={tm.get('draft_n_accepted')} | slot {slot_spec()}")

results = {}
for rep in range(2):
    for lines in (60, 90, 120, 160, 220):
        for label, extra in (("spec on", {}), ("spec off", {"speculative.types": "none"})):
            if time.time() - start > 75:
                break
            p, text, dt, tm = chat(lines, extra)
            ok = "Paris" in (text or "")
            results.setdefault((label, p), []).append(ok)
            print(f"{label:8} prompt={p:5} {'ok   ' if ok else 'BLANK'} {dt:.1f}s draft_n={tm.get('draft_n')} acc={tm.get('draft_n_accepted')}", flush=True)
print("\nsummary:")
for (label, p), oks in sorted(results.items(), key=lambda x: (x[0][1], x[0][0])):
    print(f"  {label:8} prompt={p:5} ok {sum(oks)}/{len(oks)}")
