import json
import os
import sys
import time
import urllib.request

from dotenv import dotenv_values

base = dotenv_values(sys.argv[1])["OPENAI_BASE_URL"].rstrip("/")
TOOL = {
    "type": "function",
    "function": {
        "name": "order_status",
        "description": "Look up the current status of an order by its number.",
        "parameters": {
            "type": "object",
            "properties": {"order_id": {"type": "string"}},
            "required": ["order_id"],
        },
    },
}


def call(label, thinking, max_tokens, **extra):
    body = {
        "model": "nemotron-lightning",
        "temperature": 0,
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": "You are a support assistant. Look up orders with your tools. Answer in one short sentence."},
            {"role": "user", "content": "Where is order 9020?"},
        ],
        "tools": [TOOL],
        "chat_template_kwargs": {"enable_thinking": thinking},
        **extra,
    }
    req = urllib.request.Request(base + "/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t = time.time()
    try:
        d = json.load(urllib.request.urlopen(req, timeout=40))
        c = d["choices"][0]
        print(f"\n## {label} {time.time() - t:.1f}s finish={c['finish_reason']} out={d['usage']['completion_tokens']}")
        print(json.dumps(c["message"])[:900])
    except Exception as e:
        print(f"\n## {label} {time.time() - t:.1f}s {type(e).__name__}: {e}")


call("thinking off, 200", False, 200)
call("thinking on, 700", True, 700)
call("thinking off, required", False, 200, tool_choice="required")
