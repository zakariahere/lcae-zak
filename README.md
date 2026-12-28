# lcae-zak

Code-along demos from my LangChain Certified Agent Engineer (LCAE) study sessions.
One folder per exam objective; each script is the code behind a lesson on
[blog.zakaria.lu/study/lcae](https://blog.zakaria.lu/study/lcae).

All demos run on Claude Haiku (`anthropic:claude-haiku-5-5`) and read keys from `.env` at the
repo root (`ANTHROPIC_API_KEY`, plus `LANGSMITH_*` for the Test section). `.env` is git-ignored.

## Setup

```powershell
uv sync
```

Run a script from its own folder, because some demos write files next to themselves:

```powershell
cd build/1.2-middleware; ../../.venv/Scripts/python.exe hook_order.py
```

## Postgres checkpointer

The demos with threads (1.1 `agent_and_checkpointer.py`, 1.2 `refund_agent_hitl_limits.py`,
1.3 `deep_agent_summarization.py`, 1.4 `memory_vs_skills.py`, 1.5 `local_shell_vs_sandbox.py`) save
their state with `PostgresSaver` to `POSTGRES_URI` in `.env` (local Postgres, database `app`).
Each run prints its thread prefix, `lcae-<objective>-<yyyymmdd-hhmmss>`, so old runs never leak
into new ones. Look at what a run left behind:

```sql
-- threads per demo run
select thread_id, count(*) as checkpoints from checkpoints
where thread_id like 'lcae-%' group by 1 order by 1 desc;

-- what one thread wrote: messages, HITL interrupts, middleware counters
select distinct channel from checkpoint_writes where thread_id = 'lcae-1.2-...-ticket-42';
```

Only rows with the `lcae-` prefix belong to these demos; leave the rest of `app` alone.

## Section 1 · Build

| Objective | Script | What it shows |
|---|---|---|
| 1.1 create_agent vs deepagents | `agent_and_checkpointer.py` | One tool, five runs; memory per `thread_id` with `InMemorySaver` |
| | `tools_sent_to_model.py` | The tool list each agent sends to the model; a deep agent writing `/report.md` |
| | `create_agent_vs_deep_agent.py` | Input tokens and model calls, side by side; the report lives in state, not on disk |
| 1.2 Middleware | `hook_order.py` | `before_*` in list order, `wrap_*` nested, `after_*` reversed |
| | `retry_vs_logging_order.py` | `[Logging, Retry]` logs 1 line, `[Retry, Logging]` logs 3 |
| | `jump_to.py` | `jump_to` without `can_jump_to` is silently dropped |
| | `refund_agent_hitl_limits.py` | HITL + `ToolCallLimitMiddleware(thread_limit=2)` + model fallback. Args: `with` / `without`, add a 2nd arg to swap order |
| 1.3 Context engineering | `transient_vs_persistent.py` | `request.override` (one call) vs a dict from `before_model` (saved in state) |
| | `offload_large_tool_result.py` | A 114k-character tool result: `create_agent` vs `create_deep_agent` offloading |
| | `deep_agent_summarization.py` | Summarization changes what the model is sent, not the persisted messages |
| | `subagent_isolation.py` | Main agent vs subagent token counts with `task` |
| 1.4 AGENTS.md and SKILL.md | `memory_vs_skills.py` | Memory always in the prompt, skills by progressive disclosure, last source wins, load once per thread |
| 1.5 Sandboxing | `local_shell_vs_sandbox.py` | Which backends get `execute`, `virtual_mode` vs the shell, `inherit_env`, permissions error, HITL vs an injected file (Windows `cmd` syntax) |

All of section 1 is under `build/`.

## Section 2 · Test

| Objective | Script | What it shows |
|---|---|---|
| 2.1 Code evaluators vs LLM-as-judge | `evaluators_demo.py` | Three code evaluators and two `openevals` judges on the same answers: speed, a paraphrase only the judge accepts, a wrong answer with the right word only the judge rejects, and the judge run 3 times on a borderline answer |
| 2.2 Online vs offline evaluators | `online_vs_offline.py` | Offline: a 3-example dataset with reference outputs. Online: 6 "production" runs with no reference, picked by a filter and a 0.5 sampling rate, scored only by reference-free evaluators; a reference-based judge raises `KeyError: 'reference_outputs'` |
| 2.3 Running and interpreting experiments | `run_experiments.py` | **Real LangSmith**: creates the dataset `lcae-2.3-orders` (once) and runs two experiments (v1 one sentence, v2 six words) with `num_repetitions=3`; prints averages and every repetition so you can see noise before trusting a difference |
| 2.4 Evaluator alignment | `align_judge.py` | 12 human-labelled answers (6 correct, 6 not); three judge versions scored twice each: plain `CORRECTNESS_PROMPT`, + few-shot corrections (on a separate order), and a rubric prompt. Prints each alignment score and the misaligned cases |
| 2.5 Adding examples to a dataset | `store_agent.py` | Shop-help agent with one tool. Asks 8 questions; **you** rate each answer (1/0) in the terminal, sent as `user_thumbs` feedback on the trace (tag `lcae-2.5-rated`). The exercise is in the LangSmith UI: turn traces into examples of `lcae-2.5-store` |

All of section 2 is under `test/`.

## Section 3 · Deploy

Section 3 runs on a **local Agent Server** (`langgraph dev`), which serves the same API as a LangSmith
deployment, so it costs nothing. Start it in the objective's folder, then run the script in a second terminal.

| Objective | Script | What it shows |
|---|---|---|
| 3.1 Deployment terminology | `agent.py`, `langgraph.json`, `terms_demo.py` | The shop agent as a **graph** whose tone comes from runtime context. The script finds the server's default **assistant**, creates a second one (`{"tone": "pirate"}`) on the same graph, makes two **runs** on one **thread** (the second remembers the first), runs the pirate assistant on that same thread, then repeats the follow-up as a stateless run, which has no memory |
| 3.2 Multi-region serving | `region_check.py`, `wrong_endpoint.py` | No server needed. `region_check.py` sends your LangSmith key to all five regions' API URLs: only your org's home region accepts it. `wrong_endpoint.py` traces with `LANGSMITH_ENDPOINT` pointed at the wrong region: the code still returns, and the trace upload fails in the background with a logged 403 |
| 3.3 Secret handling | `trace_leak.py`, `blind_spots.py` | No server needed; every token is fake. `trace_leak.py` traces one function three times with a key-shaped fake: plain (uploaded as is), `LangSmithSecret` (`[LANGSMITH SECRET]`) and `create_secret_anonymizer()` (`[SECRET_DETECTED]`). `blind_spots.py` shows both leaking: an in-house token format the preset does not know, and a marked secret rebuilt with an f-string |
| 3.4 Authentication vs authorization | `agent.py`, `auth.py`, `langgraph.json`, `auth_demo.py` | Run `uv run langgraph dev --no-browser` in `deploy/3.4-auth`, then the script. Custom auth with two fake users: no token gets **401** (authentication), bob without `threads:write` gets **403** creating a thread, and bob reading alice's thread gets **404** because the owner filter hides it (authorization) |
| 3.5 Storage durability | `durability_demo.py` | `uv run python deploy/3.5-storage-durability/durability_demo.py <exit\|async\|sync> crash`, then the same with `resume`. Needs `POSTGRES_URI`. Kills the process inside the last step: under **sync** 4 checkpoints survive and resume re-runs only `charge_card`; under **exit** 0 survive and `invoke(None)` raises `EmptyInputError` |

All of section 3 is under `deploy/`.

## Section 4 · Monitor

Section 4 reads traces in LangSmith. The scripts send them to the agent environment set in `.env`.

| Objective | Script | What it shows |
|---|---|---|
| 4.1 Reading traces | `read_a_trace.py` | A support agent on Haiku with three tools makes one trace, `4.1 support agent` (tag `lcae-4.1`). Read it in LangSmith: run types (chain, llm, tool), three tool calls that ran in parallel so the 2 s `refund_policy` sets the latency, tokens only on the llm runs, and a `TimeoutError` on `carrier_api.lookup` that the tool catches, so the root run stays green |
| 4.2 Grouping traces into threads | `group_into_threads.py` | Needs `POSTGRES_URI`. The same three-turn chat traced three ways (tag `lcae-4.2`): **A** one `thread_id` in `configurable` gives one thread of 3 turns and an agent that remembers (LangGraph copies the id into metadata); **B** a new id per turn gives three 1-turn threads and an agent that forgets; **C** plain `@traceable` with `thread_id` on the root only groups correctly, and the child run inherits the id too, because the SDK copies a run's metadata to the child runs it creates |
| 4.3 Tracking costs and user sentiment | `costs_and_feedback.py` | Two users (`user_id` lcae-4.3-alice and lcae-4.3-bob) ask a Haiku shop agent two questions each (tag `lcae-4.3`). LLM runs are priced automatically; the `shipping_quote_api` run sends a manual `total_cost` of $0.002, which makes the two traces that call it about 23 times as expensive as the two that do not. After each answer the script logs `user_score` feedback (1 or 0, with a comment) on the turn's root run |
| 4.4 Online Evals vs Insights | `generate_traffic.py` | Sends 16 one-turn conversations (tag `lcae-4.4`) to a Haiku shop agent with a shipping and an order tool: shipping, order status, refunds (no refund tool), product advice (two answers cut off by `max_tokens`), off-topic and a complaint. Create an online evaluator on the tag **before** running it, and an insight **after**; neither is created by the script |
| 4.5 Alerting | `alert_window.py` | Sends 12 requests in about a minute to a traced checkout bot on Haiku (tag `lcae-4.5`), with a flaky tool that raises a 429 and a slow upstream, plus `user_score` feedback. Then reads the root runs back and computes the five alert metrics against example thresholds. Errors (5 of 12, 41.7%) and feedback (0.58) fire; average latency (1.35 s) stays quiet because failed requests are fast. No alert is created |

All of section 4 is under `monitor/`.

## Extras

- `extras/extract_pdf.py`: pulls text and links out of the exam guide PDF.
- `extras/nemotron-debug/`: probes from debugging blank replies of a local Nemotron on llama.cpp
  (Vulkan build produced NaN logits; the ROCm build works). They take the server URL or a `.env`
  path as their first argument and need that local server running.
