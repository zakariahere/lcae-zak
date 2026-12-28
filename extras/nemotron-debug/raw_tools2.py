import json
import sys
import time
import urllib.request

sys.argv = [sys.argv[0], sys.argv[1]]
from dotenv import dotenv_values

base = dotenv_values(sys.argv[1])["OPENAI_BASE_URL"].rstrip("/")
TOOL = {
    "type": "function",
    "function": {
        "name": "order_status",
        "description": "Look up the current status of an order by its number.",
        "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"]},
    },
}


def call(label, max_tokens=80, **extra):
    body = {
        "model": "nemotron-lightning",
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": "You are a support assistant. Look up orders with your tools. Answer in one short sentence."},
            {"role": "user", "content": "Where is order 9020?"},
        ],
        "tools": [TOOL],
        "chat_template_kwargs": {"enable_thinking": False},
        **extra,
    }
    req = urllib.request.Request(base + "/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t = time.time()
    try:
        d = json.load(urllib.request.urlopen(req, timeout=20))
        c = d["choices"][0]
        print(f"## {label}: {time.time() - t:.1f}s finish={c['finish_reason']} out={d['usage']['completion_tokens']} calls={[x['function']['arguments'] for x in c['message'].get('tool_calls') or []]} text={c['message'].get('content')!r}")
        if c.get("logprobs"):
            print("   tokens:", [x["token"] for x in c["logprobs"]["content"]][:80])
    except Exception as e:
        print(f"## {label}: {time.time() - t:.1f}s {type(e).__name__}: {e}")


call("greedy + logprobs", temperature=0, logprobs=True)
for i in range(3):
    call(f"server default temp #{i}")
for i in range(3):
    call(f"temp 0.6 top_p 0.95 #{i}", temperature=0.6, top_p=0.95)
call("greedy, no prompt cache", temperature=0, cache_prompt=False)
call("greedy, parallel_tool_calls=False", temperature=0, parallel_tool_calls=False)
call("greedy, repeat_penalty 1.1", temperature=0, repeat_penalty=1.1)
props = json.load(urllib.request.urlopen(base.removesuffix("/v1") + "/props", timeout=10))
print("build:", props.get("build_info"), "| keys:", list(props))
