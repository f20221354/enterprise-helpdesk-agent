# Enterprise Helpdesk Workflow Agent

[![CI](https://github.com/f20221354/enterprise-helpdesk-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/f20221354/enterprise-helpdesk-agent/actions/workflows/ci.yml)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/)
[![Live demo](https://img.shields.io/badge/live%20demo-online-brightgreen.svg)](https://enterprise-helpdesk-agent.vercel.app)

An agentic workflow that triages an incoming IT/HR request, retrieves the
relevant company policy from a vector store, drafts a **grounded, cited**
reply, verifies its own work, and **escalates to a human** when it is not
confident enough to answer.

Built with LangGraph, Chroma, and MCP. Runs end to end on a laptop with one
`pip install` and no API key.

### ▶ Try it: <https://enterprise-helpdesk-agent.vercel.app>

The live page runs the real agent — not a recording. Each answer shows the
policy file it cited, the chunks retrieved with their similarity scores, and
the full execution trace. Two of the five example requests escalate instead
of answering, for two different reasons; that is the part worth looking at.

No key is needed to use it: anonymous requests run the deterministic drafter,
so every decision the agent makes — classification, retrieval, citation,
escalation — is exercised either way.

```
                    ┌─────────────────────┐
                    │       START         │
                    └──────────┬──────────┘
                               ▼
                    ┌─────────────────────┐
                    │  classify_request   │  weighted keywords + ticket lookup
                    └──────────┬──────────┘
                               │
             unknown / low confidence / unreadable record
                               ├──────────────────────────────┐
                               ▼                              │
                    ┌─────────────────────┐                   │
                    │   retrieve_policy   │  Chroma + MCP tools
                    └──────────┬──────────┘                   │
                               │                              │
                  no policy match / data missing              │
                               ├──────────────────────────────┤
                               ▼                              │
                    ┌─────────────────────┐                   │
                    │   draft_response    │  template, or Claude
                    └──────────┬──────────┘                   │
                               ▼                              │
                    ┌─────────────────────┐                   │
                    │     self_check      │  6 grounding checks
                    └──────────┬──────────┘                   │
                               │                              │
                 low confidence / ungrounded citation         │
                               ├──────────────────────────────┤
                               ▼                              ▼
                    ┌─────────────────────┐      ┌─────────────────────┐
                    │  finalise_answer    │      │ escalate_to_human   │
                    └──────────┬──────────┘      └──────────┬──────────┘
                               └───────────┬────────────────┘
                                           ▼
                                        ┌──────┐
                                        │ END  │
                                        └──────┘
```

---

## Quick start

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m src.ingest --reset          # build the vector index (one-off)
python -m src.agent --demo --trace    # see every path through the graph
```

Ask it something:

```bash
python -m src.agent "How many weeks of parental leave do I get?" -r E1001
python -m src.agent "Can I bring my dog to the office?"          # escalates
```

Run the tests and the evaluation:

```bash
pytest                     # 194 tests
python eval/run_eval.py    # golden-dataset eval; non-zero exit on regression
```

> **Python 3.11 is recommended.** `chromadb` and the ONNX embedding runtime do
> not yet publish reliable wheels for 3.14.

---

## End to end, with one request

Every number and line below is copied from a real run, not illustrative.

**Input**

```python
run_agent("My VPN client says the certificate expired and I cannot connect",
          requester_id="E1001")
```

**1. `classify_request`** — weighted keyword scoring, no model call

```
it_access: 4.0   (certificate 1.5, vpn 1.5, connect 1.0)
-> it_access, share=1.00, confidence=1.00
```

Scoring is a share of total evidence, not a raw count, so "confident" means
*one category dominated*, not *many words matched*. A request scoring 2.0 for
two categories is deliberately less confident than one scoring 2.0 for one.
The node also resolves any `TKT-` or `E####` id in the text, which both
supplies a category prior and surfaces broken references early.

**2. `retrieve_policy`** — Chroma, 384-dim MiniLM embeddings, cosine

```
vpn_and_remote_access.md | Connection problems    | 0.627
vpn_and_remote_access.md | Requesting VPN access  | 0.474
vpn_and_remote_access.md | Personal devices       | 0.326
vpn_and_remote_access.md | Scope                  | 0.298
```

Chunks whose metadata category matches the classifier are re-ranked up by
`CATEGORY_PRIOR_BOOST`, but the *reported* similarity stays the true cosine
value — otherwise the 0.25 refusal floor would quietly drift. The same node
calls the MCP tools, which resolve `E1001` to Priya Raman, full-time, 69
months' tenure.

**3. `draft_response`** — template, or the model when one is configured

The draft is assembled from retrieved chunks only, and each sentence carries
the file it came from. Irrelevant facts are filtered: the employee's PTO
balance is known here but is not mentioned, because the category is not
`hr_leave`.

**4. `self_check`** — six independent checks

```
has_citations               PASS  1 citation(s)
citations_grounded          PASS  cited == retrieved
draft_is_substantive        PASS  819 chars
retrieval_above_threshold   PASS  best similarity=0.6268
category_agrees_with_policy PASS  classified=it_access top_chunk=it_access
no_tool_failures            PASS  0 failure(s)
-> confidence 0.757
```

`citations_grounded` is the one that matters: it intersects what the draft
cited against what retrieval actually returned, so a fabricated filename is
discarded rather than shown.

**5. `finalise_answer`** — 0.757 clears `MIN_ANSWER_CONFIDENCE` (0.45), so the
reply is sent, citing `vpn_and_remote_access.md`.

### The same machinery refusing

Escalation is not an error path bolted on; it is a conditional edge taken on
the same evidence. Two requests, two different reasons:

```
"Can I bring my dog into the office?"
  classify_request: no keyword evidence -> unknown
  escalate_to_human: -> helpdesk-triage
  reason: Could not determine the request category from the text.

"What is the status of TKT-9999?"
  classify_request: TKT-9999 could not be read
  classify_request: no keyword evidence -> unknown
  escalate_to_human: -> helpdesk-triage
  reason: Referenced records could not be read: ticket TKT-9999: no ticket
          found with id 'TKT-9999'
```

The second is the interesting one. Both end `unknown`, but the router checks
tool failures *first*, so the reason names the broken reference rather than
the classification — a human reading the queue needs to know the ticket does
not exist, not that the classifier was unsure. When escalating, the API omits
the draft entirely, so a client cannot accidentally show a reply the agent
decided was not safe to send.

---

## Architecture

### The graph (`src/graph.py`)

State is a `TypedDict` (`HelpdeskState`). Each node returns a *partial* dict
that LangGraph merges into the running state. Only `trace` uses a reducer
(`operator.add`), so it accumulates into a full audit trail rather than being
overwritten.

| Node | Does | Escalates when |
|---|---|---|
| `classify_request` | Scores the text against weighted keyword sets; resolves any referenced ticket id for extra evidence | category is `unknown`, confidence `< 0.35`, or a referenced record is unreadable |
| `retrieve_policy` | Queries Chroma, re-ranks by category prior, looks up employee/ticket records over the MCP tool layer | nothing clears the `0.25` similarity floor, or a lookup failed |
| `draft_response` | Writes a cited reply (template by default, Claude when a key is present) | — |
| `self_check` | Runs 6 grounding checks and computes final confidence | confidence `< 0.45`, or a citation is missing/fabricated |
| `finalise_answer` | Marks the run answered | — |
| `escalate_to_human` | Routes to the right queue with a reason and the context already gathered | — |

**Why three escalation branches instead of one.** "Confidence is low" and
"data is missing" are different failures that become knowable at different
points. We cannot know the corpus has no answer until after retrieval, and
cannot know the draft is ungrounded until after self-check. Checking only at
the end would mean doing work we already know is pointless, and would lose the
specific reason the human needs.

**Why classification and routing are deterministic.** The LLM only affects
*wording*. Every decision — category, retrieval, escalation — is reproducible,
which is what makes the eval a regression test rather than a weather report.
`self_check` can reject a draft but never edit it; a verifier that can rewrite
tends to rationalise.

### RAG (`src/ingest.py`)

```
data/*.md ─▶ parse front matter ─▶ split on ## headings ─▶ embed ─▶ Chroma
```

- **Heading-aware chunking**, not a fixed character window. Policy documents
  are already written in self-contained sections ("Carryover", "Sick leave"),
  so chunking on those boundaries means a retrieved chunk is a complete
  thought. A blind 500-character window routinely cuts a rule in half and
  strands an exception from the rule it modifies. Oversized sections still get
  a windowed sub-split with overlap.
- **Chunk text is prefixed with `Title > Heading`.** "Carryover" alone is
  ambiguous to an embedder; "Paid Time Off Policy > Carryover" is not.
- **Metadata carries the source filename.** This is the entire basis of
  citation — the retrieval node cannot cite what ingestion did not record.
- **Deterministic chunk ids**, so re-running ingestion upserts instead of
  duplicating.
- **Cosine space**, so `similarity = 1 - distance` is a meaningful 0–1 number
  to threshold against.

Embeddings are `all-MiniLM-L6-v2` running locally via ONNX (~90MB, downloaded
once). No API key, works offline.

#### Two retrieval refinements worth knowing about

**Query expansion from structured context.** "What's happening with TKT-4471?"
contains no searchable policy text. `classify_request` resolves the ticket,
takes its subject line ("VPN disconnects every few minutes"), and appends it to
the retrieval query — which matches the VPN policy precisely.

**Category-aware re-ranking.** "My laptop was stolen" embeds closest to the
*hardware* policy's "Damaged, lost, or stolen equipment" section, even though
it is plainly a security incident. Chunks whose metadata category matches the
classifier's verdict get their ranking score multiplied by 1.15. The reported
`similarity` stays the true cosine value — only the ordering uses the boost, so
the numbers we threshold on remain honest.

Both were found by the eval harness, not by reading the code.

### Grounding guarantees

1. Every drafted reply cites the policy file it used, inline as
   `[filename.md]`.
2. Citations record what the reply **actually drew on**, not everything
   retrieved. Over-citing makes a citation decoration rather than evidence.
3. `self_check` verifies every citation corresponds to a chunk that was really
   retrieved, so a fabricated filename is caught.
4. A missing or ungrounded citation escalates **regardless of confidence**.
5. When nothing clears the relevance floor, the agent refuses and escalates
   instead of answering.
6. On escalation the draft is discarded for the requester but the gathered
   context is kept for the human.

### MCP tools (`src/mcp_server.py`, `src/tools.py`)

`tools.py` is pure, typed data access over mock HR/ITSM records.
`mcp_server.py` adds the three things any tool boundary needs:

- **Auth** that fails closed — a missing token is as fatal as a wrong one, and
  a rejected call never reaches the backend.
- **Bounded exponential backoff**, applied *only* to `TransientToolError`.
  A `RecordNotFoundError` is permanent; retrying it just adds latency.
- **Explicit failure handling** — every call returns a `ToolResult` envelope
  rather than raising. An agent that gets an exception mid-graph crashes; one
  that gets `ToolResult(ok=False, ...)` can decide to escalate.

The guarded functions are plain Python, and the MCP server registers thin
adapters over *those same functions*. So the agent and an external MCP client
exercise identical auth and retry code — there is no second implementation to
drift.

Run it as a real MCP server:

```bash
python -m src.mcp_server     # speaks MCP over stdio
```

Fault injection is built in: any id prefixed `FLAKY-` fails transiently twice
then succeeds, so the retry logic is tested against a real failure rather than
a mock.

---

## The evaluation harness

`eval/golden.jsonl` holds 17 cases. Each has an expected category, an expected
cited policy, and a `should_escalate` boolean. `eval/run_eval.py` runs the
agent over all of them and scores three metrics:

| Metric | Scored over | Threshold |
|---|---|---|
| `category_accuracy` | cases with an expected category | 90% |
| `citation_correctness` | cases with an expected citation | 90% |
| `escalation_correctness` | every case | 100% |

**Why three separate metrics rather than one score.** They fail independently
and have different costs. A wrong category sends a ticket to the wrong team
(annoying). A wrong citation means a confidently wrong answer to an employee
(bad). A missed escalation means the agent guessed where it should have
deferred (worst). Averaging would let a good score on the cheap metric hide a
regression in the expensive one. Escalation gets no slack at all.

**Why thresholds sit below 100%.** A gate pinned to perfect turns every
ordinary improvement into a red build; set too low it never fires. These catch
a real regression while tolerating one borderline retrieval flip.

The harness forces `HELPDESK_DETERMINISTIC=1` before importing the agent, so a
developer's exported API key cannot change the numbers. A diff between two runs
is always a real change.

```bash
python eval/run_eval.py           # human-readable table
python eval/run_eval.py --json    # machine-readable
```

Current: **17/17 cases, all three metrics at 100%.**

---

## Testing

```bash
pytest                              # everything (194 tests)
pytest -m "not integration"         # 157 unit tests; no Chroma, ~1s
```

| File | Covers |
|---|---|
| `tests/test_tools.py` | data layer, auth, retry/backoff, failure envelopes, the MCP surface |
| `tests/test_classifier.py` | keyword scoring, confidence behaviour, ticket-derived evidence |
| `tests/test_escalation.py` | all three routing edges, the self-check node, escalation routing |
| `tests/test_ingest.py` | front matter, chunking, the real corpus |
| `tests/test_graph_integration.py` | end-to-end runs against real Chroma |
| `tests/test_llm.py` | optional model path: gating, degradation, citation verification |
| `tests/test_eval_harness.py` | the eval's own scoring logic, and the golden dataset's validity |

`tests/conftest.py` forces deterministic mode for every test, so a developer
with `ANTHROPIC_API_KEY` exported gets identical results to CI. Backoff sleeps
are injected, not endured.

---

## The optional model path

The agent is fully functional with **no API key**. Set one and
`draft_response` asks a model to word the reply instead of using the template.

### A provider chain, because free tiers run out

Providers are tried **in order**; the first one holding a key is used. If it
fails — rate limit, exhausted quota, outage — the next is tried. If all fail,
the deterministic drafter takes over. Three levels of degradation, so a
request never fails because of a model.

```
groq  ->  openrouter  ->  anthropic  ->  deterministic template
```

```bash
cp .env.example .env
# GROQ_API_KEY=gsk_...          primary
# OPENROUTER_API_KEY=sk-or-...  used when Groq's quota is gone
```

Models live in one table, `DEFAULT_MODELS` in `src/config.py` — one line per
provider, all small/cheap tiers. Override per provider with
`HELPDESK_MODEL_GROQ`; the blanket `HELPDESK_MODEL` applies to all of them,
which only makes sense with a single-provider chain (a Groq model name means
nothing to OpenRouter).

Groq and OpenRouter both speak the OpenAI chat-completions dialect, so they
share one client written against `urllib` — **no new dependency**. Anthropic
keeps its own SDK. `src/llm.py` never raises: every failure returns `None` and
the caller falls back.

Citations from a model draft are parsed back out of the text and intersected
with what was actually retrieved, so a model that invents a filename cannot
get it into the citation list.

### Gating the model on a public deployment

The deployed URL is open so it can be shared. If the model ran for everyone,
a shared link would be an open invitation to drain an API quota. So the token
gates the **model**, not the endpoint:

| Caller | Gets |
|---|---|
| Anyone | The full agent — graph, RAG, citations, escalation — drafted deterministically. Costs only compute. |
| `Authorization: Bearer $HELPDESK_HTTP_TOKEN` | The same, with the reply written by a model. |

This is threaded through as `allow_llm` on the graph state rather than read
from the environment inside the node, because the decision is **per request**
and mutating `os.environ` per request is not safe under concurrency.

---

## CI

`.github/workflows/ci.yml` runs on every push and PR:

1. Install dependencies (pip cache) and restore the cached embedding model
2. `python -m src.ingest --reset` — rebuilds the index, so a malformed policy
   document fails the build rather than a request
3. `pytest -v`
4. `python eval/run_eval.py` — **fails the build** if any metric drops below
   threshold
5. Uploads the JSON eval report as an artifact, even on failure

Python is pinned to 3.11 rather than `3.x` — a CI that silently follows the
newest interpreter will break without a code change.

---

## Deploying to Vercel

**Live:** https://enterprise-helpdesk-agent.vercel.app

`api/index.py` exposes the agent over HTTP using only the standard library (no
web framework — that would be a new dependency for two routes).

```bash
GET  /         # browser page (Accept: text/html), else health JSON
GET  /health   # health JSON always; reports resolved paths and asset presence
POST /         # {"request": "...", "requester_id": "E1001"}
```

`GET /` uses content negotiation rather than a second URL, so one link serves
both audiences: a browser gets the page, `curl` (which sends `Accept: */*`)
gets the health JSON.

### Deploy

```bash
# 1. Build the index (it is git-ignored, but MUST ship with the deployment)
python -m src.ingest --reset

# 2. Stage the embedding model into the bundle (see "The /tmp problem" below)
mkdir -p vendor/onnx_models/all-MiniLM-L6-v2
cp -r ~/.cache/chroma/onnx_models/all-MiniLM-L6-v2/onnx \
      vendor/onnx_models/all-MiniLM-L6-v2/

# 3. Ship it
vercel deploy --prod
```

Required production environment variables:

| Variable | Value | Why |
|---|---|---|
| `HELPDESK_ONNX_MODEL_DIR` | `/var/task/vendor/onnx_models` | Point Chroma at the bundled model instead of `$HOME` |
| `VERCEL_SUPPORT_LARGE_FUNCTIONS` | `1` | Dependencies are ~567MB, far past the 250MB default |

### Three things that actually broke, and why

These are the interesting part. None were obvious from the docs.

**1. Chroma needs a writable database, even to read.**
`PersistentClient` opens SQLite read-write regardless of workload — it writes
WAL files and runs migrations on connect. The deployment bundle at
`/var/task` is read-only, so pointing Chroma at the shipped index failed with
`(code: 8) attempt to write a readonly database`. The fix is in
`api/index.py`: copy the index to `/tmp` once per instance, before any `src`
import. It lives at the serverless boundary deliberately — nothing in `src/`
knows about it, and local behaviour is unchanged.

**2. `/tmp` is not as empty as you think.**
The obvious fix for the model was to let Chroma download it to `/tmp`, the one
writable path. That failed with `OSError: [Errno 28] No space left on device`
— because Vercel also unpacks *dependencies* into `/tmp/_vc_deps`, and 567MB
of chromadb + onnxruntime + kubernetes leaves nowhere near the ~165MB the
model needs (79MB archive plus 86MB extracted). So the model is vendored into
the read-only bundle instead. Reading from `/var/task` is fine; Chroma skips
the download entirely when the files are already present.

**3. Chroma hardcodes the model path to `Path.home()`.**
There is no setting for it. `src/ingest.py` patches the class attribute
`ONNXMiniLM_L6_V2.DOWNLOAD_PATH`, guarded by a `hasattr` check so an upstream
rename fails loudly instead of silently reverting to a read-only path. It must
be the *class*: `DefaultEmbeddingFunction` is a lazy proxy that builds its own
instance internally, so an instance-level override is never seen.

### Other caveats

- **The model is not in git.** `model.onnx` is 86MB; committing it would bloat
  every clone and sit near GitHub's 100MB per-file limit. It is git-ignored and
  vercel-*included*, so it uploads from your working copy. Step 2 above is
  therefore required before a deploy from a fresh clone.
- **`.vercelignore` exists and is load-bearing.** When present, Vercel uses it
  *instead of* `.gitignore`. That is the only reason the git-ignored `.chroma/`
  index ships at all.
- **Updating a policy requires a redeploy**, since the index is built ahead of
  time. That is the honest trade for not running a database.
- **Memory is capped at 2048MB** on the Hobby plan; `vercel.json` requests
  exactly that. Asking for 3008 fails the deploy outright.
- **Python 3.12 in production, 3.11 locally and in CI.** Vercel does not offer
  3.11. The only resolution difference observed was numpy (2.5.5 vs 2.4.6).
- **Auto-deploy on push is not wired up.** The Vercel account and the GitHub
  repo owner are different accounts, so `vercel link` could not connect them.
  Deploys are CLI-only (`vercel deploy --prod`).
- **The deployment is public and unauthenticated.** Vercel Authentication is
  disabled so the URL can be shared. `api/index.py` supports an optional
  `HELPDESK_HTTP_TOKEN` bearer check, currently unset. That is a deliberate
  trade for a shareable demo, and it is safe only while the agent runs its
  deterministic path: with no model key configured, a request costs nothing
  but compute. **Do not set a model API key on this public deployment** — an
  open endpoint that spends money per request is an invitation. Demo the LLM
  path locally instead, or set `HELPDESK_HTTP_TOKEN` first.

## Project layout

```
src/
  config.py       all tunables: model name, thresholds, taxonomy, queues
  tools.py        typed mock HR/ITSM data; raises typed errors
  mcp_server.py   MCP wrappers: auth, retry, ToolResult envelopes
  ingest.py       markdown -> chunks -> embeddings -> Chroma
  graph.py        LangGraph state, nodes, conditional edges
  llm.py          optional Claude drafting; never raises
  agent.py        run_agent() + CLI
data/             8 sample policy documents (fictional "Acme Corp")
eval/             golden.jsonl (17 cases) + run_eval.py
tests/            194 tests
api/index.py      serverless HTTP entrypoint
```

Two files are additions to the structure originally specified:
`src/config.py`, so the model name and thresholds have one home rather than
being scattered, and `src/llm.py`, to keep the optional model path out of the
graph logic.

---

## Verification status

What has actually been executed, and what has not.

**Verified by running it**

- Clean-room `pip install -r requirements.txt` into an empty venv, then
  ingest + full test suite + eval using *only* that venv — so the
  "one `pip install`" claim is proven, not assumed
- `python -m src.ingest --reset` → 45 chunks
- Retrieval relevance: 0.47–0.86 similarity in-domain, 0.07 off-domain
  (which is what the 0.25 refusal floor was set from)
- The MCP server as a **real server**: stdio handshake, `list_tools`,
  `call_tool`, and auth rejection, driven by an actual MCP client
- All graph paths, answered and escalated, via `--demo --trace`
- 194 tests, in 3.8s with no network access
- Eval: 17/17, all three metrics 100%
- The eval **gate** fails correctly: forcing an unreachable threshold exits 1
- The HTTP endpoint: health, answered, escalated, and malformed input, over
  live HTTP with `curl`
- **CI, green on GitHub Actions** (run #1, 57s, Ubuntu + Python 3.11): ingest
  → 45 chunks, tests passed, eval 17/17 at 100%. The uploaded
  `eval-results.json` artifact was downloaded and parsed to confirm it is
  valid JSON, and the `tokenizers<1.0` pin held under a fresh Linux
  dependency resolution

- **Deployed to Vercel and exercised in production** on Python 3.12: health
  check, an answered request (cited, with MCP-resolved employee data), and
  both escalation paths — out-of-scope, and a referenced ticket that does not
  exist. Behaviour matches local exactly. Cold start ≈ 4s.

- **The live model path, against real providers.** Groq drafts and cites
  correctly end to end, in production, through the token gate. OpenRouter
  returns HTTP 429 on the free tier, which exercised the fallback for real
  rather than through a mock. Both default model slugs were confirmed against
  the providers' live `/models` endpoints.

**What going live actually broke**

Worth reading before trusting any test suite. The provider chain passed 184
tests against fakes and then failed three ways on its first real request:

1. Groq returned `403 / error code: 1010` to everything, including
   `GET /models`. That is Cloudflare rejecting urllib's default
   `Python-urllib/3.x` agent — indistinguishable from a bad key unless you
   read the response body. Fixed by sending an ordinary `User-Agent`.
2. Both default model slugs had been retired. `llama-3.1-8b-instant` is gone
   from Groq entirely; the OpenRouter free Llama slug now 404s with *"This
   model is unavailable for free."*
3. Citation parsing was too strict for what models actually emit. See below.

A fourth, found while fixing those: the autouse fixture cleared only
`ANTHROPIC_API_KEY`, written when Anthropic was the whole chain. Once the
chain grew, a test setting a fake `GROQ_API_KEY` left the real
`OPENROUTER_API_KEY` in place behind it, so the chain fell through and
"mocked" tests made live, billable calls. It now clears every key in
`PROVIDER_KEY_ENV`, derived from config so it cannot go stale again.

**A known limit of the small model**

`openai/gpt-oss-20b` does not reliably follow the citation instruction —
roughly one request in three comes back with no citation at all, and is
escalated. That is the intended behaviour, not a defect: an uncited answer is
an ungrounded answer. The fix that was *not* applied is attaching the
retrieved sources automatically when the model cites nothing, which would
manufacture a citation the model never made and reduce the grounding check to
theatre. The honest levers are a stronger model
(`HELPDESK_MODEL_GROQ=openai/gpt-oss-120b`) or a firmer prompt.

Citation parsing itself was loosened, though, and that is a different thing.
Sampling one prompt three times gave `[vpn_and_remote_access.md]` twice and
`[ vpn_and_remote_access.md - Connection problems ]` once. Parsing now finds
bracketed spans and then filenames within them, so headings and labels do not
break it. Grounding is unaffected: the result is still intersected with what
retrieval actually returned, so a fabricated filename is discarded one line
later. Strictness at the parsing step never prevented hallucination — it only
discarded real citations over formatting and escalated good answers, and an
escalation queue full of correct answers is how reviewers learn to ignore it.

**Not verified**

- **The Anthropic leg of the chain.** It is covered by a fake client, and the
  shared OpenAI-compatible leg is now proven live, but no request has gone to
  Anthropic itself.
- **Model slugs rot.** Providers retire them without notice, and a retired
  slug fails as a 404 at request time. The chain absorbs that, but if a
  provider is being skipped, check its live model list before suspecting the
  key.

---

## Design decisions worth defending

**Deterministic core, optional LLM.** The requirement that CI runs the eval
rules out a live model call in the decision path — CI has no key, and model
output varies run to run. Making the LLM affect only *phrasing* means the eval
is a genuine regression test and the agent degrades gracefully when a vendor
has a bad minute.

**Exceptions in the data layer, values at the tool boundary.** `tools.py`
raises typed exceptions because the retry wrapper's correctness depends on
distinguishing "permanent" from "retryable". `mcp_server.py` converts them to
`ToolResult` values because a graph node should be able to handle a dead
backend by escalating, not by crashing.

**A frozen `REFERENCE_DATE`.** All tenure and age arithmetic is relative to a
fixed date. A golden dataset whose expected answers silently change overnight
is worse than no dataset.

**Escalation is a destination, not a flag.** `escalate_to_human` produces a
routed, reasoned handoff carrying the context already gathered. "I escalated"
is useless to an ops team that then has to re-derive what the agent knew. The
reason is ordered most-specific-first, so a request naming a non-existent
ticket is reported as missing data rather than as "unclear" — it is precise and
unanswerable, not confusing.

---

## Credits

Written from scratch for this project; not derived from an existing template or
tutorial. The structure follows the ordinary conventions of the libraries used
— the node/edge/typed-state shape is LangGraph's documented pattern, and the
MCP server follows the `MCPServer` decorator style from the official Python
SDK (`mcp` 2.x, where `FastMCP` was renamed `MCPServer`).

Policy documents are fictional and describe a made-up company ("Acme Corp").
They are written to exercise retrieval — overlapping topics, cross-references,
and deliberate precedence conflicts — not to model any real employer's policy.
