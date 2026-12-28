# lcae-zak

**Code-along demos for the LangChain Certified Agent Engineer (LCAE) exam: 20 objectives, one runnable folder each.**

I studied for the LCAE in public, one exam objective at a time. Every objective got a small, focused
script that makes the idea visible: a hook order printed to the terminal, a trace with a hidden error,
an alert threshold that fires. Each one comes with a lesson on my blog that explains what it shows and
why it matters for the exam.

📚 **Lessons:** [blog.zakaria.lu/study/lcae](https://blog.zakaria.lu/study/lcae)

> Not affiliated with LangChain. The exam itself is described on the
> [LCAE certification page](https://academy.langchain.com/pages/certifications-lcae).

## The exam at a glance

The LCAE follows the Agent Development Lifecycle in four sections of equal weight. This repo mirrors that
layout: one top-level folder per section, one subfolder per objective.

| Section | Weight | Folder | Objectives |
|---|---|---|---|
| 1 · Build | 25% | [`build/`](build/) | create_agent vs Deep Agents, middleware, context engineering, AGENTS.md and skills, sandboxing |
| 2 · Test | 25% | [`test/`](test/) | code vs LLM-as-judge evaluators, online vs offline, experiments, evaluator alignment, datasets |
| 3 · Deploy | 25% | [`deploy/`](deploy/) | deployment terms, multi-region, secrets, authN vs authZ, storage durability |
| 4 · Monitor | 25% | [`monitor/`](monitor/) | reading traces, threads, costs and sentiment, online evals vs Insights, alerting |

There is also a 40-question [mock exam](practice/mock-exam-01.html) with an
[answer key](practice/mock-exam-01-answers.html) in `practice/`. Download and open them in a browser.

## Quick start

You need [uv](https://docs.astral.sh/uv/) and Python 3.12+.

```powershell
git clone https://github.com/zakariahere/lcae-zak; cd lcae-zak; uv sync
```

Create a `.env` at the repo root. It is git-ignored. Which variables you need depends on the section:

| Variable | Used by |
|---|---|
| `ANTHROPIC_API_KEY` | Every demo: they all run on Claude Haiku (`anthropic:claude-haiku-5-5`) |
| `LANGSMITH_API_KEY`, `LANGSMITH_TRACING=true` | Test and Monitor, plus 3.2 and 3.3 |
| `LANGSMITH_AGENT_ID`, `LANGSMITH_AGENT_ENVIRONMENT` | Monitor 4.3 to 4.5 (feedback and run lookups) |
| `POSTGRES_URI` | Demos that persist threads: 1.1 to 1.5, 3.5, 4.2 |

Run a script from its own folder, because some demos write files next to themselves:

```powershell
cd build/1.2-middleware; uv run python hook_order.py
```

### Postgres checkpointer

Demos with threads save their state with `PostgresSaver` to `POSTGRES_URI`. Each run prints its thread
prefix, `lcae-<objective>-<yyyymmdd-hhmmss>`, so old runs never leak into new ones. To look at what a run
left behind:

```sql
-- threads per demo run
select thread_id, count(*) as checkpoints from checkpoints
where thread_id like 'lcae-%' group by 1 order by 1 desc;

-- what one thread wrote: messages, HITL interrupts, middleware counters
select distinct channel from checkpoint_writes where thread_id = 'lcae-1.2-...-ticket-42';
```

Only rows with the `lcae-` prefix belong to these demos.

## Section 1 · Build

| Objective | Script | What it shows |
|---|---|---|
| **1.1** create_agent vs Deep Agents · [lesson](https://blog.zakaria.lu/study/lcae/from-a-chat-model-to-create-agent-and-deep-agents) | `agent_and_checkpointer.py` | One tool, five runs; memory per `thread_id` |
| | `tools_sent_to_model.py` | The tool list each agent sends to the model; a deep agent writing `/report.md` |
| | `create_agent_vs_deep_agent.py` | Input tokens and model calls side by side; the report lives in state, not on disk |
| **1.2** Middleware · [lesson](https://blog.zakaria.lu/study/lcae/middleware-hooks-order-and-the-built-ins) | `hook_order.py` | `before_*` in list order, `wrap_*` nested, `after_*` reversed |
| | `retry_vs_logging_order.py` | `[Logging, Retry]` logs 1 line, `[Retry, Logging]` logs 3 |
| | `jump_to.py` | `jump_to` without `can_jump_to` is silently dropped |
| | `refund_agent_hitl_limits.py` | HITL + `ToolCallLimitMiddleware(thread_limit=2)` + model fallback. Args: `with` / `without`; add a 2nd arg to swap the order |
| **1.3** Context engineering · [lesson](https://blog.zakaria.lu/study/lcae/context-engineering-for-long-running-agents) | `transient_vs_persistent.py` | `request.override` (one call) vs a dict from `before_model` (saved in state) |
| | `offload_large_tool_result.py` | A 114k-character tool result: `create_agent` vs `create_deep_agent` offloading |
| | `deep_agent_summarization.py` | Summarization changes what the model is sent, not the persisted messages |
| | `subagent_isolation.py` | Main agent vs subagent token counts with `task` |
| **1.4** AGENTS.md and SKILL.md · [lesson](https://blog.zakaria.lu/study/lcae/agents-md-and-skill-md-memory-versus-skills-in-deep-agents) | `memory_vs_skills.py` | Memory always in the prompt, skills by progressive disclosure, last source wins, loaded once per thread |
| **1.5** Sandboxing · [lesson](https://blog.zakaria.lu/study/lcae/sandboxing-where-an-agent-s-commands-run) | `local_shell_vs_sandbox.py` | Which backends get `execute`, `virtual_mode` vs the shell, `inherit_env`, a permissions error, HITL vs an injected file (Windows `cmd` syntax) |

## Section 2 · Test

| Objective | Script | What it shows |
|---|---|---|
| **2.1** Code evaluators vs LLM-as-judge · [lesson](https://blog.zakaria.lu/study/lcae/code-based-evaluators-vs-llm-as-judge-wording-versus-meaning) | `evaluators_demo.py` | Three code evaluators and two `openevals` judges on the same answers: a paraphrase only the judge accepts, a wrong answer with the right word only the judge rejects, and one judge run 3 times on a borderline answer |
| **2.2** Online vs offline evaluators · [lesson](https://blog.zakaria.lu/study/lcae/online-vs-offline-evaluators-before-you-ship-and-after) | `online_vs_offline.py` | Offline: a dataset with reference outputs. Online: "production" runs with no reference, picked by a filter and a 0.5 sampling rate; a reference-based judge raises `KeyError: 'reference_outputs'` |
| **2.3** Running experiments · [lesson](https://blog.zakaria.lu/study/lcae/running-and-interpreting-experiments-read-the-noise-before-the-average) | `run_experiments.py` | Creates the dataset `lcae-2.3-orders` and runs two prompt versions with `num_repetitions=3`, printing every repetition so you see the noise before trusting a difference |
| **2.4** Evaluator alignment · [lesson](https://blog.zakaria.lu/study/lcae/evaluator-alignment-make-the-judge-agree-with-you) | `align_judge.py` | 12 human-labelled answers; three judge versions (plain, few-shot corrections, rubric), each scored twice, with alignment scores and the misaligned cases |
| **2.5** Adding examples to a dataset · [lesson](https://blog.zakaria.lu/study/lcae/adding-examples-to-a-dataset-from-a-thumbs-down-to-a-test) | `store_agent.py` | You rate 8 answers (1/0) in the terminal as `user_thumbs` feedback, then turn the traces into examples of `lcae-2.5-store` in the LangSmith UI |

## Section 3 · Deploy

Section 3 runs on a **local Agent Server** (`uv run langgraph dev --no-browser` in the objective's folder),
which serves the same API as a LangSmith deployment and costs nothing. Run the script in a second terminal.

| Objective | Script | What it shows |
|---|---|---|
| **3.1** Deployment terms · [lesson](https://blog.zakaria.lu/study/lcae/deployment-terms-graph-deployment-revision-assistant-thread-run) | `agent.py`, `langgraph.json`, `terms_demo.py` | One **graph**, two **assistants** (default and `{"tone": "pirate"}`), two **runs** on one **thread** that remember each other, and a stateless run that does not |
| **3.2** Multi-region serving · [lesson](https://blog.zakaria.lu/study/lcae/multi-region-serving-one-organization-one-region) | `region_check.py`, `wrong_endpoint.py` | No server. Your key works only in your org's home region; tracing to the wrong region still returns, while the upload fails in the background with a 403 |
| **3.3** Secret handling · [lesson](https://blog.zakaria.lu/study/lcae/secret-handling-where-keys-live-and-how-they-leak-into-traces) | `trace_leak.py`, `blind_spots.py` | No server; every token is fake. Plain vs `LangSmithSecret` vs `create_secret_anonymizer()` in a trace, and two ways a secret still leaks |
| **3.4** AuthN vs AuthZ · [lesson](https://blog.zakaria.lu/study/lcae/authentication-vs-authorization-on-the-agent-server) | `agent.py`, `auth.py`, `langgraph.json`, `auth_demo.py` | Two fake users: no token → **401**, bob without `threads:write` → **403**, bob reading alice's thread → **404**. The global handler denies writes by default, and `@auth.on.store` pins each user to their own store namespace |
| **3.5** Storage durability · [lesson](https://blog.zakaria.lu/study/lcae/storage-durability-what-survives-a-crash) | `durability_demo.py` | `durability_demo.py <exit\|async\|sync> crash`, then `resume`. Under **sync** 4 checkpoints survive and only `charge_card` re-runs; under **exit** none survive and `invoke(None)` raises `EmptyInputError` |

## Section 4 · Monitor

Section 4 sends traces to LangSmith and reads them back.

| Objective | Script | What it shows |
|---|---|---|
| **4.1** Reading traces · [lesson](https://blog.zakaria.lu/study/lcae/reading-traces-runs-trees-and-what-a-green-root-hides) | `read_a_trace.py` | One support-agent trace: run types, three parallel tool calls where the slowest sets the latency, tokens only on llm runs, and a caught `TimeoutError` under a green root |
| **4.2** Grouping traces into threads · [lesson](https://blog.zakaria.lu/study/lcae/grouping-traces-into-threads-one-id-per-conversation) | `group_into_threads.py` | The same 3-turn chat three ways: one `thread_id` (one thread, remembers), a new id per turn (three threads, forgets), and plain `@traceable` with the id on the root, which child runs inherit |
| **4.3** Costs and user sentiment · [lesson](https://blog.zakaria.lu/study/lcae/tracking-costs-and-user-sentiment-what-a-request-costs-and-how-it-felt) | `costs_and_feedback.py` | Two users, automatic LLM pricing plus a manual `total_cost` on a tool run (about 23× the cost), and `user_score` feedback on each turn |
| **4.4** Online evals vs Insights · [lesson](https://blog.zakaria.lu/study/lcae/online-evals-vs-insights-scoring-traces-or-finding-patterns) | `generate_traffic.py` | 16 varied conversations to evaluate and cluster. Create the online evaluator **before** running it and the insight **after**; the script creates neither |
| **4.5** Alerting · [lesson](https://blog.zakaria.lu/study/lcae/alerting-thresholds-on-errors-latency-cost-and-feedback) | `alert_window.py` | 12 requests with a flaky and a slow upstream, then the five alert metrics against example thresholds: errors and feedback fire, latency stays quiet because failures are fast |

## Extras

- `extras/extract_pdf.py`: pulls text and links out of the exam guide PDF.
- `extras/nemotron-debug/`: probes from debugging blank replies of a local Nemotron on llama.cpp (the
  Vulkan build produced NaN logits; the ROCm build works). They need that local server running.

## How this was made

I wrote these demos with Claude as a study partner. Every demo was run and its output read before its
lesson was written, and facts were checked against the LangChain and LangSmith docs as they stood in
December 2026. Versions are pinned in [`pyproject.toml`](pyproject.toml).

## License

[MIT](LICENSE)
