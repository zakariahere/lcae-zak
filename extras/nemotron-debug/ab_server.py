"""Start llama-server with one configuration, measure the blank (NaN) rate, stop it.

usage: ab_server.py <label> <extra-env-json> <flags...>
The base flags are the user's own launch line minus the ones under test; the caller adds those.
"""
import json
import os
import random
import subprocess
import sys
import time
import urllib.request

EXE = os.environ.get("LLAMA_EXE", "llama-server")  # path to llama-server, or on PATH
MODEL = os.environ.get("LLAMA_MODEL", "NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-Q6_K_XL.gguf")
PORT = 8085
ROOT = f"http://127.0.0.1:{PORT}"
LOGDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ab-logs")

label, env_json, *flags = sys.argv[1:]
base = [EXE, "-m", MODEL, "-ngl", "999", "-lm", "none", "--jinja", "-np", "1", "-c", "131072",
        "--temp", "1.0", "--top-p", "0.95", "--alias", "nemotron-lightning", "--host", "127.0.0.1", "--port", str(PORT)]
env = {**os.environ, **json.loads(env_json)}
os.makedirs(LOGDIR, exist_ok=True)
log_path = os.path.join(LOGDIR, f"{label}.log")


def post(path, body, timeout=30):
    req = urllib.request.Request(ROOT + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))


def chat(lines):
    filler = "\n".join(f"Note {i}: shelf {i} holds {i * 7} boxes." for i in range(lines))
    d = post("/v1/chat/completions", {
        "model": "nemotron-lightning", "temperature": 0, "max_tokens": 16, "cache_prompt": False,
        "messages": [{"role": "user", "content": filler + "\n\nReply with exactly one word: the capital of France."}],
        "chat_template_kwargs": {"enable_thinking": False},
    })
    return d["usage"]["prompt_tokens"], d["choices"][0]["message"]["content"] or "", d.get("timings", {})


with open(log_path, "w") as log:
    t0 = time.time()
    proc = subprocess.Popen(base + flags, stdout=log, stderr=subprocess.STDOUT, env=env)
    try:
        while True:
            if proc.poll() is not None:
                sys.exit(f"[{label}] server exited with {proc.returncode}; see {log_path}")
            try:
                if json.load(urllib.request.urlopen(ROOT + "/health", timeout=2)).get("status") == "ok":
                    break
            except Exception:
                pass
            if time.time() - t0 > 240:
                sys.exit(f"[{label}] not healthy after 240 s")
            time.sleep(1)
        print(f"[{label}] flags: {' '.join(flags) or '(none)'} env: {env_json} | ready in {time.time() - t0:.0f}s", flush=True)

        plan = [60, 90, 120, 160, 220] * 5
        random.Random(7).shuffle(plan)
        plan = [5, 5] + plan
        stats, drafted, accepted, start = {}, 0, 0, time.time()
        for lines in plan:
            if time.time() - start > 110:
                print(f"[{label}] stopped at the time cap")
                break
            p, text, tm = chat(lines)
            ok = "Paris" in text
            stats.setdefault(p, []).append(ok)
            drafted += tm.get("draft_n") or 0
            accepted += tm.get("draft_n_accepted") or 0
        total = sum(len(v) for v in stats.values())
        blanks = sum(v.count(False) for v in stats.values())
        print(f"[{label}] BLANK {blanks}/{total} | " + " ".join(f"{p}:{v.count(False)}/{len(v)}" for p, v in sorted(stats.items()))
              + f" | drafted {drafted}, accepted {accepted} | {time.time() - start:.0f}s")
    finally:
        proc.terminate()
        try:
            proc.wait(20)
        except subprocess.TimeoutExpired:
            proc.kill()
