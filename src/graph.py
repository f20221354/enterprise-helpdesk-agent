"""The LangGraph agent: typed state, nodes, and conditional escalation edges.

Flow
----
::

    START
      |
      v
    classify_request ──(unknown / low confidence)──┐
      |                                            |
      v                                            |
    retrieve_policy ──(no policy match /           |
      |                required data missing)──────┤
      v                                            |
    draft_response                                 |
      |                                            |
      v                                            |
    self_check ──────(low confidence /             |
      |               failed grounding check)──────┤
      v                                            v
     END                              escalate_to_human ──> END

Design decisions
----------------
* **Three escalation branches, not one.** The brief asked for a conditional
  edge when "confidence is low or data is missing". Those are two genuinely
  different failures that surface at different points: we cannot know the
  policy is missing until after retrieval, and we cannot know the draft is
  ungrounded until after self-check. Collapsing them into one late check would
  mean doing retrieval and drafting work we already know is pointless, and
  would lose the specific reason the human needs to see.

* **Deterministic classification and routing.** The classifier is a weighted
  keyword scorer, not a model call. Routing decisions stay reproducible, which
  is what makes the golden-dataset eval a regression test rather than a
  weather report. The LLM only ever affects *wording* (see ``llm.py``).

* **``self_check`` cannot rescue a bad answer, only reject it.** It never
  edits the draft. Its single job is to decide whether the draft is safe to
  send. A verifier that can also rewrite tends to rationalise.

* **Escalation is a destination, not a flag.** ``escalate_to_human`` produces a
  routed, reasoned handoff package, because "I escalated" is useless to an ops
  team that then has to re-derive what the agent already knew.
"""

from __future__ import annotations

import operator
import re
from typing import Annotated, Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from src import config, llm
from src.ingest import get_collection
from src.mcp_server import call_lookup_employee_record, call_lookup_ticket_status


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------
class HelpdeskState(TypedDict, total=False):
    """The typed object every node reads from and writes to.

    ``total=False`` so nodes can return *partial* updates -- LangGraph merges
    each node's returned dict into the running state. Only ``trace`` uses a
    reducer (``operator.add``), which appends rather than overwrites so we end
    up with a full audit trail of the path taken.
    """

    # --- input ---
    request_id: str
    requester_id: str | None
    request_text: str

    #: Whether this request may use the real model. Passed through state
    #: rather than read from the environment inside the node, because the
    #: public deployment decides it *per request* (a caller holding the token
    #: gets the model; everyone else gets the deterministic drafter), and
    #: mutating os.environ per request is not safe under concurrency.
    allow_llm: bool

    # --- classify_request ---
    category: str
    category_confidence: float
    category_scores: dict[str, float]

    #: Extra text appended to the retrieval query (e.g. a referenced ticket's
    #: subject line). Set by classify_request, consumed by retrieve_policy.
    query_hints: list[str]

    # --- retrieve_policy ---
    retrieved: list[dict[str, Any]]
    retrieval_confidence: float
    tool_facts: dict[str, Any]
    tool_errors: list[str]

    # --- draft_response ---
    draft: str
    citations: list[str]
    drafted_by: str  # "llm" or "template" -- useful when debugging an eval diff

    # --- self_check ---
    checks: list[dict[str, Any]]
    confidence: float

    # --- terminal ---
    status: Literal["answered", "escalated"]
    escalation_reason: str | None
    escalation_queue: str | None

    # --- audit ---
    trace: Annotated[list[str], operator.add]


# ---------------------------------------------------------------------------
# Node 1: classify_request
# ---------------------------------------------------------------------------
# Weighted keyword model. Weights are coarse on purpose: 2.5 = this word alone
# strongly implies the category, 1.0 = weak supporting evidence. The weights
# encode real policy precedence -- "stolen" outranks "laptop" because the
# security incident policy explicitly takes priority over the hardware ticket.
CATEGORY_KEYWORDS: dict[str, dict[str, float]] = {
    "it_access": {
        "password": 2.0, "passwords": 2.0, "reset my password": 2.5,
        "locked out": 2.5, "lockout": 2.5, "lock out": 2.0,
        "sign in": 1.5, "signin": 1.5, "log in": 1.5, "login": 1.5,
        "sso": 2.0, "mfa": 2.0, "two-factor": 2.0, "second factor": 2.0,
        "vpn": 2.5, "remote access": 2.0, "certificate": 1.5,
        "software": 1.5, "install": 1.5, "licence": 2.0, "license": 2.0,
        "admin rights": 2.0, "administrator access": 2.0,
        "access group": 1.5, "catalogue": 1.0, "catalog": 1.0,
        "account": 1.0, "credentials": 1.0,
    },
    "it_hardware": {
        "laptop": 2.0, "macbook": 2.0, "monitor": 2.0, "screen": 1.0,
        "keyboard": 1.5, "mouse": 1.5, "docking station": 2.0, "dock": 1.0,
        "hardware": 2.0, "equipment": 1.5, "peripheral": 1.5,
        "charger": 1.5, "headset": 1.5, "webcam": 1.5,
        "broken": 1.5, "damaged": 1.5, "replacement": 1.5, "replace": 1.0,
        "refresh": 1.0, "will not boot": 2.0, "wont boot": 2.0,
    },
    "hr_leave": {
        "pto": 2.5, "annual leave": 2.5, "vacation": 2.0, "holiday": 1.5,
        "time off": 2.5, "days off": 2.0, "leave": 1.5,
        "parental": 2.5, "maternity": 2.5, "paternity": 2.5,
        "sick": 2.0, "sick leave": 2.5, "medical certificate": 2.0,
        "carry over": 2.0, "carryover": 2.0, "carried over": 2.0,
        "accrue": 1.5, "accrued": 1.5, "unused days": 2.0,
    },
    "hr_payroll": {
        "payslip": 2.5, "pay slip": 2.5, "payroll": 2.5, "salary": 2.0,
        "paycheck": 2.5, "pay date": 2.0, "underpaid": 2.5, "overpaid": 2.5,
        "reimburse": 2.5, "reimbursement": 2.5, "reimbursed": 2.5,
        "expense": 2.5, "expenses": 2.5, "claim": 1.5, "receipt": 2.0,
        "tax": 1.5, "withholding": 2.0, "bank details": 2.5,
        "per diem": 2.0, "home office": 1.5,
        # Travel spend is governed by the expense policy, so travel vocabulary
        # belongs here rather than forming a category of its own.
        "hotel": 2.0, "travel": 1.5, "flight": 2.0, "per night": 2.0,
        "mileage": 2.0, "business class": 2.0, "economy": 1.5,
    },
    "security_incident": {
        "phishing": 3.0, "phish": 3.0, "suspicious email": 3.0,
        "suspicious link": 2.5, "malware": 3.0, "virus": 2.0,
        "ransomware": 3.0, "breach": 2.5, "hacked": 3.0, "compromised": 2.5,
        "stolen": 2.5, "unauthorised access": 3.0, "unauthorized access": 3.0,
        "scam": 2.0, "security incident": 3.0, "data loss": 2.5,
        "account takeover": 3.0, "remote wipe": 2.0,
        # A lost device is a security incident before it is a hardware ticket.
        # "lost" is weighted below "stolen" because it is a far more ambiguous
        # word in isolation ("lost my password" is an access request).
        "lost": 1.5, "lost device": 2.5, "lost phone": 2.5, "lost laptop": 2.0,
        "security": 1.5, "hotline": 2.0,
    },
}

#: Keyword weight at which we consider the evidence "saturated" -- i.e. enough
#: signal that only the margin between categories still matters.
_EVIDENCE_SATURATION: float = 2.5


#: Inflections a keyword may carry. Deliberately a short, closed set rather
#: than open-ended prefix matching: "install" has to match "installed", but
#: "account" must NOT match "accountant". A bare ``\w*`` suffix would collapse
#: that distinction and quietly mis-classify finance staff as access requests.
_SUFFIXES: str = r"(?:s|es|ed|ing)?"


def score_categories(text: str) -> dict[str, float]:
    """Score every category against the request text.

    Matching is word-boundary anchored, tolerant of common inflections, and
    treats multi-word phrases as phrases.
    """
    lowered = text.lower()
    scores: dict[str, float] = {}

    for category, keywords in CATEGORY_KEYWORDS.items():
        total = 0.0
        for keyword, weight in keywords.items():
            if re.search(rf"\b{re.escape(keyword)}{_SUFFIXES}\b", lowered):
                total += weight
        scores[category] = round(total, 3)

    return scores


#: Weight given to a category inferred from a referenced ticket. Set above
#: ``_EVIDENCE_SATURATION`` because a resolved ticket record is *structured*
#: evidence -- far stronger than any guess made from prose.
_TICKET_REFERENCE_WEIGHT: float = 3.0


def classify_request(state: HelpdeskState) -> dict[str, Any]:
    """Decide what kind of request this is, and how sure we are.

    Two sources of evidence are combined:

    * **Keywords** in the request text, weighted (see ``CATEGORY_KEYWORDS``).
    * **Referenced ticket ids.** "What's happening with TKT-4471?" contains no
      category keywords at all, but the ticket record itself says what area it
      belongs to. Ignoring that would mean escalating a question we can
      actually answer -- and, worse, escalating it with the misleading reason
      "could not determine the category" when the real situation is that the
      category was never in the prose to begin with.

    Resolving the ticket also yields its subject line, which is stashed in
    ``query_hints`` and appended to the retrieval query downstream. That is
    ordinary query expansion: "TKT-4471" matches no policy text, but "VPN
    disconnects every few minutes" matches the VPN policy precisely.

    Confidence blends two independent signals:

    * **share** -- how dominant the winner is over the other categories. Guards
      against a request that reads equally like HR and IT.
    * **evidence** -- how much absolute signal we found. Guards against a
      request that matched exactly one weak keyword and nothing else.

    Multiplying them means *either* weakness drags confidence down, which is
    the conservative behaviour we want in front of an escalation gate.
    """
    text = state["request_text"]
    scores = score_categories(text)

    # --- structural evidence from referenced tickets ---------------------
    query_hints: list[str] = []
    tool_errors: list[str] = []
    trace: list[str] = []

    for raw_id in _TICKET_RE.findall(text):
        ticket_id = raw_id.upper()
        result = call_lookup_ticket_status(ticket_id, token=config.HELPDESK_API_TOKEN)
        if result.ok and result.data:
            ticket_category = result.data["category"]
            if ticket_category in scores:
                scores[ticket_category] += _TICKET_REFERENCE_WEIGHT
            query_hints.append(result.data["subject"])
            trace.append(
                f"classify_request: {ticket_id} resolved -> "
                f"{ticket_category} (+{_TICKET_REFERENCE_WEIGHT})"
            )
        else:
            # A referenced-but-unreadable ticket is the brief's "data is
            # missing" case. Record it; routing escalates with that reason
            # rather than pretending the request was merely unclear.
            tool_errors.append(f"ticket {ticket_id}: {result.error}")
            trace.append(f"classify_request: {ticket_id} could not be read")

    total = sum(scores.values())

    if total == 0.0:
        return {
            "category": "unknown",
            "category_confidence": 0.0,
            "category_scores": scores,
            "query_hints": query_hints,
            "tool_errors": tool_errors,
            "trace": trace + ["classify_request: no keyword evidence -> unknown"],
        }

    best = max(scores, key=lambda c: scores[c])
    best_score = scores[best]

    share = best_score / total
    evidence = min(1.0, best_score / _EVIDENCE_SATURATION)
    confidence = round(share * evidence, 3)

    return {
        "category": best,
        "category_confidence": confidence,
        "category_scores": scores,
        "query_hints": query_hints,
        "tool_errors": tool_errors,
        "trace": trace
        + [
            f"classify_request: {best} "
            f"(score={best_score}, share={share:.2f}, conf={confidence:.2f})"
        ],
    }


def route_after_classify(state: HelpdeskState) -> str:
    """Escalate immediately when we cannot tell what the request even is.

    Retrieving policy for a request we have not understood wastes work and, far
    worse, can surface a confident-looking but irrelevant policy.
    """
    # Checked first so the escalation reason names the real blocker: a ticket
    # we could not read is a data problem, not a comprehension problem.
    if state.get("tool_errors"):
        return "escalate_to_human"
    if state.get("category", "unknown") == "unknown":
        return "escalate_to_human"
    if state.get("category_confidence", 0.0) < config.MIN_CATEGORY_CONFIDENCE:
        return "escalate_to_human"
    return "retrieve_policy"


# ---------------------------------------------------------------------------
# Node 2: retrieve_policy
# ---------------------------------------------------------------------------
_TICKET_RE = re.compile(r"\bTKT-\d+\b", re.IGNORECASE)
_EMPLOYEE_RE = re.compile(r"\bE\d{4}\b")

#: Citations are extracted in two steps: find each bracketed span, then find
#: any policy filenames inside it. One pattern over the whole draft cannot do
#: this safely, because what a model puts in the brackets alongside the
#: filename is not predictable -- sampling the same prompt three times gave
#: "[vpn_and_remote_access.md]" twice and
#: "[ vpn_and_remote_access.md - Connection problems ]" once. Anchoring on the
#: filename rather than on the shape of the whole span absorbs that variation,
#: and also handles several files cited in one bracket.
_BRACKET_RE = re.compile(r"\[([^\]]*)\]")
_POLICY_FILE_RE = re.compile(r"[A-Za-z0-9_.-]+\.md")


def _parse_citations(text: str) -> set[str]:
    """Policy filenames the draft cites, as written -- not yet verified.

    Deliberately permissive: the caller intersects the result with what
    retrieval actually returned, so a hallucinated filename is dropped there.
    Being strict *here* would instead drop real citations over formatting and
    escalate well-grounded answers, which is the worse failure -- it trains
    reviewers to ignore the escalation queue.
    """
    return {
        name
        for span in _BRACKET_RE.findall(text)
        for name in _POLICY_FILE_RE.findall(span)
    }

#: Lazily-opened Chroma handle. Opening the collection loads the ONNX embedder,
#: which is slow, so we do it on first use rather than at import time -- that
#: keeps ``import src.graph`` fast for tests that never touch retrieval.
_collection: Any = None


def _get_collection() -> Any:
    global _collection
    if _collection is None:
        _collection = get_collection()
    return _collection


def _gather_tool_facts(state: HelpdeskState) -> tuple[dict[str, Any], list[str]]:
    """Call the MCP-guarded lookups for any ids mentioned in the request.

    This is where the brief's "data is missing" escalation trigger comes from:
    if the employee references ticket TKT-9999 and no such ticket exists, we
    must not answer as though it does.
    """
    text = state["request_text"]
    facts: dict[str, Any] = {}
    errors: list[str] = []

    for match in _TICKET_RE.findall(text):
        result = call_lookup_ticket_status(match.upper(), token=config.HELPDESK_API_TOKEN)
        if result.ok and result.data:
            facts[f"ticket:{match.upper()}"] = {
                "status": result.data["status"],
                "priority": result.data["priority"],
                "queue": result.data["assigned_queue"],
                "age_days": result.data["age_days"],
                "resolution": result.data.get("resolution"),
            }
        else:
            errors.append(f"ticket {match.upper()}: {result.error}")

    # The requester's own record is looked up when we know who they are, since
    # entitlement questions ("how much leave do I have") are unanswerable
    # without it.
    candidate_ids = set(_EMPLOYEE_RE.findall(text))
    if state.get("requester_id"):
        candidate_ids.add(str(state["requester_id"]).upper())

    for employee_id in sorted(candidate_ids):
        result = call_lookup_employee_record(employee_id, token=config.HELPDESK_API_TOKEN)
        if result.ok and result.data:
            facts[f"employee:{employee_id}"] = {
                "name": result.data["full_name"],
                "employment_type": result.data["employment_type"],
                "tenure_months": result.data["tenure_months"],
                "pto_days_remaining": result.data["pto_days_remaining"],
                "pto_days_accrued": result.data["pto_days_accrued"],
            }
        else:
            errors.append(f"employee {employee_id}: {result.error}")

    return facts, errors


def retrieve_policy(state: HelpdeskState) -> dict[str, Any]:
    """Query Chroma for relevant policy, and look up any referenced records.

    Returns chunks *with their source filename*, which is what makes a grounded
    citation possible downstream. Chunks below
    ``config.MIN_RETRIEVAL_SIMILARITY`` are dropped rather than passed along
    weakly -- a 0.07-similarity chunk is noise, and handing it to a drafter is
    how ungrounded answers get written.

    Note: retrieval is deliberately *not* hard-filtered by the predicted
    category. A borderline misclassification should still be able to find the
    right document; instead, agreement between the classifier and the top
    chunk's category becomes a self-check signal.
    """
    collection = _get_collection()

    # Query expansion: a bare ticket id embeds to nothing useful, but the
    # ticket's subject line ("VPN disconnects every few minutes") embeds
    # straight onto the relevant policy section.
    hints = state.get("query_hints") or []
    query_text = " ".join([state["request_text"], *hints]).strip()

    results = collection.query(
        query_texts=[query_text],
        n_results=config.RETRIEVAL_TOP_K,
    )

    predicted_category = state.get("category", "")
    retrieved: list[dict[str, Any]] = []

    # Chroma returns one list per query; we only ever send one query.
    for document, metadata, distance in zip(
        results["documents"][0], results["metadatas"][0], results["distances"][0]
    ):
        similarity = 1.0 - float(distance)  # valid because the space is cosine
        if similarity < config.MIN_RETRIEVAL_SIMILARITY:
            continue

        # Hybrid score: semantic similarity nudged by the classifier's verdict.
        # `similarity` keeps its true value for thresholding and for display --
        # only the ordering uses the boosted score, so the numbers we report
        # and gate on stay honest.
        matches_category = metadata["category"] == predicted_category
        ranking_score = similarity * (
            1.0 + config.CATEGORY_PRIOR_BOOST if matches_category else 1.0
        )

        retrieved.append(
            {
                "text": document,
                "source": metadata["source"],
                "policy_id": metadata["policy_id"],
                "category": metadata["category"],
                "title": metadata["title"],
                "heading": metadata["heading"],
                "similarity": round(similarity, 4),
                "ranking_score": round(ranking_score, 4),
            }
        )

    retrieved.sort(key=lambda chunk: chunk["ranking_score"], reverse=True)

    confidence = retrieved[0]["similarity"] if retrieved else 0.0
    facts, errors = _gather_tool_facts(state)

    trace = [
        f"retrieve_policy: kept {len(retrieved)}/{config.RETRIEVAL_TOP_K} chunks "
        f"(best similarity={confidence:.2f})"
    ]
    if facts:
        trace.append(f"retrieve_policy: resolved {len(facts)} record(s) via MCP tools")
    if errors:
        trace.append(f"retrieve_policy: {len(errors)} lookup failure(s): {errors}")

    return {
        "retrieved": retrieved,
        "retrieval_confidence": round(float(confidence), 4),
        "tool_facts": facts,
        "tool_errors": errors,
        "trace": trace,
    }


def route_after_retrieval(state: HelpdeskState) -> str:
    """Escalate when the corpus has no answer, or referenced data is missing.

    These are the "refuse rather than guess" cases. There is nothing to ground
    an answer in, so drafting one would mean inventing it.
    """
    if not state.get("retrieved"):
        return "escalate_to_human"
    if state.get("tool_errors"):
        return "escalate_to_human"
    return "draft_response"


# ---------------------------------------------------------------------------
# Node 3: draft_response
# ---------------------------------------------------------------------------
def _summarise_chunk(chunk: dict[str, Any], max_sentences: int = 3) -> str:
    """Pull the leading sentences out of a chunk for the template drafter.

    The chunk text starts with the "Title > Heading" prefix added at ingest
    time, so that line is stripped before summarising.
    """
    body = chunk["text"].split("\n\n", 1)[-1].strip()
    # Split on sentence-ending punctuation followed by whitespace.
    sentences = re.split(r"(?<=[.!?])\s+", body)
    return " ".join(s.strip() for s in sentences[:max_sentences] if s.strip())


def _format_tool_facts(facts: dict[str, Any], category: str = "") -> list[str]:
    """Turn the raw fact dict into employee-readable lines.

    Facts are filtered by relevance, not just availability. We look the
    requester's record up for every request (it is cheap, and we do not know in
    advance whether it is needed), but quoting someone's PTO balance back at
    them in a reply about a VPN ticket is noise that makes the agent look like
    it is padding. Leave entitlements only surface on leave questions.
    """
    lines: list[str] = []
    for key, value in sorted(facts.items()):
        kind, _, identifier = key.partition(":")
        if kind == "employee":
            if category != "hr_leave":
                continue
            lines.append(
                f"Your record ({identifier}): {value['pto_days_remaining']} PTO "
                f"day(s) remaining of {value['pto_days_accrued']} accrued; "
                f"{value['tenure_months']} completed month(s) of service."
            )
        elif kind == "ticket":
            detail = f"Ticket {identifier} is currently '{value['status']}'"
            detail += f" with the {value['queue']} queue"
            detail += f" (opened {value['age_days']} day(s) ago)."
            if value.get("resolution"):
                detail += f" Resolution: {value['resolution']}"
            lines.append(detail)
    return lines


def _template_draft(state: HelpdeskState) -> tuple[str, list[str]]:
    """Deterministic, fully-grounded reply builder.

    Every sentence here is either fixed boilerplate, a quotation from a
    retrieved chunk, or a value returned by a tool. Nothing is generated, so
    nothing can be hallucinated -- which is exactly why this is the default
    path for the eval harness.

    Returns:
        ``(draft_text, sources_actually_used)``. The second element matters:
        citing every chunk we *retrieved* would over-cite, attaching policy
        files the reply never drew on. A citation has to mean "this sentence
        came from here", otherwise it is decoration rather than grounding.
    """
    category_label = config.CATEGORY_LABELS.get(state["category"], "your request")
    retrieved = state["retrieved"]
    used: list[str] = []

    parts: list[str] = [
        f"Thanks for getting in touch. I've looked this up as a "
        f"{category_label} request.",
        "",
    ]

    # The top chunk carries the answer; a second, different-section chunk is
    # included only when it adds something (and is still reasonably relevant).
    primary = retrieved[0]
    parts.append(f"{_summarise_chunk(primary)} [{primary['source']}]")
    used.append(primary["source"])

    for chunk in retrieved[1:]:
        if chunk["heading"] == primary["heading"]:
            continue
        if chunk["similarity"] < config.MIN_RETRIEVAL_SIMILARITY + 0.1:
            continue
        parts.append("")
        parts.append(f"{_summarise_chunk(chunk, max_sentences=2)} [{chunk['source']}]")
        used.append(chunk["source"])
        break

    fact_lines = _format_tool_facts(state.get("tool_facts", {}), state.get("category", ""))
    if fact_lines:
        parts.append("")
        parts.extend(fact_lines)

    sources = sorted(set(used))
    parts.append("")
    parts.append(f"Sources: {', '.join(sources)}")

    return "\n".join(parts), sources


def draft_response(state: HelpdeskState) -> dict[str, Any]:
    """Write the grounded reply, preferring the LLM when it is available.

    Citations record which policy files the reply actually drew on. For the
    template path that is known exactly. For the LLM path we read the inline
    ``[source.md]`` markers back out of the draft and keep only those that
    correspond to chunks we really retrieved -- so a model that invents a
    filename cannot smuggle it into the citation list, and ``self_check``'s
    ``citations_grounded`` test stays meaningful.
    """
    retrieved = state["retrieved"]
    retrieved_sources = {chunk["source"] for chunk in retrieved}

    llm_text = None
    if state.get("allow_llm", True):
        llm_text = llm.draft_with_llm(
            request_text=state["request_text"],
            category_label=config.CATEGORY_LABELS.get(state["category"], "General"),
            chunks=retrieved,
            tool_facts=state.get("tool_facts", {}),
        )

    if llm_text:
        cited = _parse_citations(llm_text)
        # Intersect with reality; fall back to everything retrieved only if the
        # model cited nothing at all (self_check then judges the result).
        grounded = sorted(cited & retrieved_sources)
        return {
            "draft": llm_text,
            "citations": grounded,
            "drafted_by": "llm",
            "trace": [
                f"draft_response: drafted by model, "
                f"{len(grounded)}/{len(cited)} citation(s) verified"
            ],
        }

    draft, citations = _template_draft(state)
    return {
        "draft": draft,
        "citations": citations,
        "drafted_by": "template",
        "trace": ["draft_response: drafted by deterministic template"],
    }


# ---------------------------------------------------------------------------
# Node 4: self_check
# ---------------------------------------------------------------------------
def self_check(state: HelpdeskState) -> dict[str, Any]:
    """Verify the draft is grounded, then compute the final confidence.

    This node never edits the draft. It only decides whether the draft has
    earned the right to be sent. Each check is recorded with a name and a
    pass/fail so that an escalation can explain *which* guarantee failed.
    """
    retrieved = state.get("retrieved", [])
    citations = state.get("citations", [])
    draft = state.get("draft", "")
    retrieved_sources = {chunk["source"] for chunk in retrieved}

    checks: list[dict[str, Any]] = [
        {
            "name": "has_citations",
            "passed": bool(citations),
            "detail": f"{len(citations)} citation(s)",
        },
        {
            "name": "citations_grounded",
            # Every cited file must be one we actually retrieved. This is the
            # check that catches a fabricated source.
            "passed": bool(citations) and set(citations).issubset(retrieved_sources),
            "detail": f"cited={sorted(citations)} retrieved={sorted(retrieved_sources)}",
        },
        {
            "name": "draft_is_substantive",
            "passed": len(draft.strip()) >= 80,
            "detail": f"{len(draft.strip())} chars",
        },
        {
            "name": "retrieval_above_threshold",
            "passed": state.get("retrieval_confidence", 0.0)
            >= config.MIN_RETRIEVAL_SIMILARITY,
            "detail": f"best similarity={state.get('retrieval_confidence', 0.0)}",
        },
        {
            "name": "category_agrees_with_policy",
            # A mismatch means we classified it one way but the best-matching
            # policy belongs to another area. Not fatal on its own, but it
            # should cost confidence.
            "passed": bool(retrieved)
            and retrieved[0]["category"] == state.get("category"),
            "detail": (
                f"classified={state.get('category')} "
                f"top_chunk={retrieved[0]['category'] if retrieved else 'n/a'}"
            ),
        },
        {
            "name": "no_tool_failures",
            "passed": not state.get("tool_errors"),
            "detail": f"{len(state.get('tool_errors', []))} failure(s)",
        },
    ]

    failures = [c for c in checks if not c["passed"]]

    # Blend the two independent confidence signals, then penalise once per
    # failed check. Compounding (rather than subtracting) means several small
    # doubts add up to a decisive "don't send this".
    base = (
        config.WEIGHT_CATEGORY * state.get("category_confidence", 0.0)
        + config.WEIGHT_RETRIEVAL * state.get("retrieval_confidence", 0.0)
    )
    confidence = base * (config.SELF_CHECK_PENALTY ** len(failures))

    return {
        "checks": checks,
        "confidence": round(confidence, 4),
        "trace": [
            f"self_check: {len(checks) - len(failures)}/{len(checks)} passed, "
            f"confidence={confidence:.2f} "
            f"(failed: {[c['name'] for c in failures] or 'none'})"
        ],
    }


def route_after_self_check(state: HelpdeskState) -> str:
    """Final gate. Below the confidence floor, a human gets it instead."""
    if state.get("confidence", 0.0) < config.MIN_ANSWER_CONFIDENCE:
        return "escalate_to_human"

    # Grounding failures are disqualifying regardless of the numeric score: an
    # uncited or wrongly-cited answer must never be auto-sent.
    for check in state.get("checks", []):
        if check["name"] in {"has_citations", "citations_grounded"} and not check["passed"]:
            return "escalate_to_human"

    return "answer"


def finalise_answer(state: HelpdeskState) -> dict[str, Any]:
    """Mark the run as answered. A node (not just an edge) so the terminal
    state is explicit and every successful run has a recorded end point."""
    return {
        "status": "answered",
        "escalation_reason": None,
        "escalation_queue": None,
        "trace": ["finalise_answer: answering the requester directly"],
    }


# ---------------------------------------------------------------------------
# Node 5: escalate_to_human
# ---------------------------------------------------------------------------
def _escalation_reason(state: HelpdeskState) -> str:
    """Explain, in one sentence, why a human is needed.

    Ordered most-specific-first so the reason names the real blocker rather
    than a downstream symptom of it.
    """
    # Data problems are reported ahead of comprehension problems. A request
    # naming a ticket that does not exist is not "unclear" -- it is precise and
    # unanswerable, and telling the human the wrong thing wastes their time.
    if state.get("tool_errors"):
        return "Referenced records could not be read: " + "; ".join(state["tool_errors"])

    if state.get("category", "unknown") == "unknown":
        return "Could not determine the request category from the text."

    if state.get("category_confidence", 0.0) < config.MIN_CATEGORY_CONFIDENCE:
        return (
            f"Request category was ambiguous "
            f"(confidence {state.get('category_confidence', 0.0):.2f} below "
            f"{config.MIN_CATEGORY_CONFIDENCE})."
        )

    if not state.get("retrieved"):
        return (
            "No policy document matched this request above the relevance "
            f"threshold ({config.MIN_RETRIEVAL_SIMILARITY}); refusing to answer "
            "without a grounded source."
        )

    failed = [c["name"] for c in state.get("checks", []) if not c["passed"]]
    if failed:
        return (
            f"Draft failed grounding checks ({', '.join(failed)}); "
            f"final confidence {state.get('confidence', 0.0):.2f}."
        )

    return (
        f"Confidence {state.get('confidence', 0.0):.2f} is below the "
        f"answer threshold ({config.MIN_ANSWER_CONFIDENCE})."
    )


def escalate_to_human(state: HelpdeskState) -> dict[str, Any]:
    """Hand off to a human with everything needed to act.

    The draft is deliberately *discarded* for the requester but the retrieved
    context is kept for the human, so the agent's partial work speeds the
    handoff up instead of being thrown away.
    """
    category = state.get("category", "unknown")
    queue = config.ESCALATION_QUEUES.get(category, config.ESCALATION_QUEUES["unknown"])
    reason = _escalation_reason(state)

    return {
        "status": "escalated",
        "escalation_reason": reason,
        "escalation_queue": queue,
        "trace": [f"escalate_to_human: -> {queue} ({reason})"],
    }


# ---------------------------------------------------------------------------
# Graph assembly
# ---------------------------------------------------------------------------
def build_graph() -> Any:
    """Wire the nodes and edges together and compile the graph.

    Returns a compiled LangGraph app exposing ``.invoke(state)``.
    """
    builder = StateGraph(HelpdeskState)

    builder.add_node("classify_request", classify_request)
    builder.add_node("retrieve_policy", retrieve_policy)
    builder.add_node("draft_response", draft_response)
    builder.add_node("self_check", self_check)
    builder.add_node("finalise_answer", finalise_answer)
    builder.add_node("escalate_to_human", escalate_to_human)

    builder.add_edge(START, "classify_request")

    # Branch 1: we did not understand the request.
    builder.add_conditional_edges(
        "classify_request",
        route_after_classify,
        {
            "retrieve_policy": "retrieve_policy",
            "escalate_to_human": "escalate_to_human",
        },
    )

    # Branch 2: no grounding available, or referenced data is missing.
    builder.add_conditional_edges(
        "retrieve_policy",
        route_after_retrieval,
        {
            "draft_response": "draft_response",
            "escalate_to_human": "escalate_to_human",
        },
    )

    # The one unconditional step in the middle of the chain: every draft is
    # checked, with no way to skip verification.
    builder.add_edge("draft_response", "self_check")

    # Branch 3: the draft exists but is not trustworthy enough to send.
    builder.add_conditional_edges(
        "self_check",
        route_after_self_check,
        {
            "answer": "finalise_answer",
            "escalate_to_human": "escalate_to_human",
        },
    )

    builder.add_edge("finalise_answer", END)
    builder.add_edge("escalate_to_human", END)

    return builder.compile()
