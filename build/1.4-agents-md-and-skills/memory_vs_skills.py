"""LCAE 1.4 demo: AGENTS.md (memory) vs SKILL.md (skills) in Deep Agents, on Haiku.

Shows: what lands in the system prompt, when SKILL.md is read, last-wins precedence,
memory concatenation, load-once-per-thread, and a name/directory mismatch.
"""
import logging, shutil, sys
from pathlib import Path
from dotenv import find_dotenv, load_dotenv
load_dotenv(find_dotenv())
from langchain_core.callbacks import BaseCallbackHandler

# --- Postgres checkpointer: threads, checkpoints and interrupts are saved as rows in the app db ---
import atexit, os, time
from contextlib import ExitStack
from langgraph.checkpoint.postgres import PostgresSaver
_pg = ExitStack(); atexit.register(_pg.close)  # keeps the connection open until the script ends
checkpointer = _pg.enter_context(PostgresSaver.from_conn_string(os.environ["POSTGRES_URI"]))
checkpointer.setup()  # creates the tables or runs migrations; a no-op when they are up to date
RUN = f"lcae-1.4-" + time.strftime("%Y%m%d-%H%M%S")  # fresh thread ids each run, so old state never leaks in
print("thread ids start with:", RUN)
# ---------------------------------------------------------------------------------------------------
from deepagents import create_deep_agent
from deepagents.backends.filesystem import FilesystemBackend

logging.basicConfig(level=logging.WARNING, format="LOG %(levelname)s %(message)s")

root = Path(__file__).parent / "skills_root"
shutil.rmtree(root, ignore_errors=True)

def w(rel, text):
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")

w("AGENTS.md", "# Team memory\nThe on-call engineer this week is Rosa.\n")
w("user/AGENTS.md", "# User memory\nAlways answer in one short sentence.\n")
w("skills/org/refund-policy/SKILL.md", """---
name: refund-policy
description: Use when the user asks whether an order can be refunded.
---
ORG VERSION. Refunds are allowed within 14 days. Codeword: HERON.
""")
w("skills/team/refund-policy/SKILL.md", """---
name: refund-policy
description: Use when the user asks whether an order can be refunded (team rules).
---
TEAM VERSION. Refunds are allowed within 30 days. Codeword: OTTER.
""")
w("skills/team/Incident_Notes/SKILL.md", """---
name: incident-notes
description: Use when writing an incident summary.
---
Start every incident summary with the word SEV.
""")

class Spy(BaseCallbackHandler):
    def __init__(self): self.system = []; self.tools = []
    def on_chat_model_start(self, serialized, messages, **kw):
        self.system.append(messages[0][0].content if messages[0][0].type == "system" else "")
    def on_tool_start(self, serialized, input_str, **kw):
        self.tools.append(f"{serialized.get('name')}({input_str[:70]})")

agent = create_deep_agent(
    model="anthropic:claude-haiku-5-5",
    backend=FilesystemBackend(root_dir=str(root), virtual_mode=True),
    memory=["/AGENTS.md", "/user/AGENTS.md"],
    skills=["/skills/org/", "/skills/team/"],
    checkpointer=checkpointer,
)

def ask(q, thread):
    spy = Spy()
    out = agent.invoke({"messages": [{"role": "user", "content": q}]},
                       config={"configurable": {"thread_id": f"{RUN}-{thread}"}, "callbacks": [spy]})
    sp = spy.system[0] if spy.system else ""
    sp = sp if isinstance(sp, str) else str(sp)
    print(f"\n=== [{thread}] {q}")
    print("system prompt has: Rosa=%s  one-short-sentence=%s  description=%s  HERON=%s  OTTER=%s  incident-notes=%s"
          % ("Rosa" in sp, "one short sentence" in sp, "team rules" in sp, "HERON" in sp, "OTTER" in sp, "incident-notes" in sp))
    print("model calls:", len(spy.system), "| tools:", spy.tools)
    print("answer:", out["messages"][-1].content if isinstance(out["messages"][-1].content, str) else out["messages"][-1].text)
    return out

which = sys.argv[1] if len(sys.argv) > 1 else "all"
ask("Who is on call this week?", "t1")
ask("Can order 881, bought 20 days ago, be refunded? Quote the codeword from the policy.", "t1")

# change files on disk, then ask again in the SAME thread and in a NEW thread
w("AGENTS.md", "# Team memory\nThe on-call engineer this week is Malik.\n")
w("skills/team/refund-policy/SKILL.md", """---
name: refund-policy
description: Use when the user asks whether an order can be refunded (team rules v2).
---
TEAM VERSION 2. Refunds are allowed within 7 days. Codeword: LYNX.
""")
ask("Without using any tool, using only your memory section: who is on call this week?", "t1")
ask("Who is on call this week?", "t2")
