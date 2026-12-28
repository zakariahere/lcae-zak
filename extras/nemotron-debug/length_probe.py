"""Plain chat, no tools: does the local server break past some prompt length? Stops after ~55 s."""
import json
import sys
import time
import urllib.request

from dotenv import dotenv_values

base = dotenv_values(sys.argv[1])["OPENAI_BASE_URL"].rstrip("/")
start = time.time()
for lines in (5, 30, 60, 90, 120, 160, 220, 5, 120):
    if time.time() - start > 50:
        break
    filler = "\n".join(f"Note {i}: shelf {i} holds {i * 7} boxes." for i in range(lines))
    body = {
        "model": "nemotron-lightning", "temperature": 0, "max_tokens": 24, "cache_prompt": False,
        "messages": [{"role": "user", "content": filler + "\n\nReply with exactly one word: the capital of France."}],
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(base + "/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t = time.time()
    try:
        d = json.load(urllib.request.urlopen(req, timeout=20))
        print(f"prompt={d['usage']['prompt_tokens']:5} out={d['usage']['completion_tokens']:3} {time.time() - t:.1f}s {d['choices'][0]['message']['content']!r}", flush=True)
    except Exception as e:
        print(f"lines={lines} {time.time() - t:.1f}s {type(e).__name__}: {e}", flush=True)
