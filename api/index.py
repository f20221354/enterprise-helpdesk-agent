"""HTTP entrypoint for serverless deployment (Vercel Python runtime).

Vercel's Python runtime looks for a ``BaseHTTPRequestHandler`` subclass named
``handler`` in this file and routes requests to it.

Design decisions
----------------
* **No web framework.** FastAPI or Flask would each be a new dependency for
  what is genuinely two routes. The standard library's handler is enough, and
  an unnecessary dependency in a function bundle that is already large (Chroma
  + ONNX + the MiniLM model) is a cost with no return.

* **Read-only at request time.** A serverless filesystem is ephemeral, so the
  Chroma index is built *ahead of* deployment and shipped with the bundle.
  This process only ever queries it. ``HELPDESK_CHROMA_DIR`` points at the
  bundled copy. Updating a policy therefore means a redeploy, which is the
  honest trade for not running a database.

* **The agent is loaded lazily and cached.** Importing it pulls in the ONNX
  embedder, which is the expensive part of a cold start. Keeping it out of
  module import means the process starts fast, and because Vercel's Fluid
  Compute reuses instances across requests, the cost is paid once per instance
  rather than once per request.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import traceback
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Any

# The function's working directory is not guaranteed to be the repo root, so
# make `src` importable explicitly rather than relying on it.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

#: The only writable directory in a Vercel function. Everything the runtime
#: needs to write has to live under here.
WRITABLE_ROOT = Path(os.environ.get("HELPDESK_WRITABLE_ROOT", "/tmp"))


def _prepare_writable_index() -> None:
    """Copy the bundled Chroma index somewhere writable, once per instance.

    Why this is necessary, and why it is *here* rather than in ``src/``:

    Chroma's ``PersistentClient`` opens its SQLite database read-write even
    when every query is a read -- it writes WAL files and runs migrations on
    connect. The deployment bundle (``/var/task``) is read-only, so pointing
    Chroma at the shipped index fails with "attempt to write a readonly
    database". Copying the index to /tmp first is the fix.

    The copy is cheap (the index is well under a megabyte) and happens once
    per instance, not per request, because module import is amortised across
    every request that instance serves.

    This is a deployment concern, not an agent concern, so it lives at the
    serverless boundary. Nothing in ``src/`` knows or cares; locally the
    index is simply used where it sits.
    """
    bundled = REPO_ROOT / ".chroma"
    working = WRITABLE_ROOT / "chroma"

    # Only copy when there is a bundled index and we have not already copied
    # it on this instance.
    if bundled.exists() and not working.exists():
        shutil.copytree(bundled, working)

    if working.exists():
        # src.config reads this at import time, so it must be set before any
        # `from src import ...` runs. All such imports below are deliberately
        # deferred into functions for exactly this reason.
        os.environ["HELPDESK_CHROMA_DIR"] = str(working)


# Runs at module import: once per instance, before any src import.
_prepare_writable_index()

#: Cap on request body size. The agent takes a short help request; anything
#: larger is a mistake or an attack, and reading it would just waste memory.
MAX_BODY_BYTES = 8 * 1024

#: The browser page, embedded rather than shipped as a file.
#:
#: Two reasons. ``vercel.json`` rewrites every path to this function, so a
#: static file under ``public/`` would never be reached. And a loose
#: ``.html`` beside this module is not guaranteed to be bundled, whereas this
#: module certainly is -- a missing page would be a deploy-time surprise.
#:
#: No framework, no CDN, no build step: one file, no external requests. That
#: keeps the function bundle unchanged and means the page cannot break
#: because something third-party moved.
PAGE_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Acme Helpdesk Agent</title>
<style>
  :root {
    --bg: #0f1115; --panel: #171a21; --line: #272b35;
    --text: #e6e8ed; --muted: #9aa1ae; --accent: #6ea8fe;
    --ok: #4ade80; --warn: #fbbf24;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; padding: 2rem 1.25rem; background: var(--bg); color: var(--text);
    font: 15px/1.6 ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif;
  }
  main { max-width: 760px; margin: 0 auto; }
  h1 { font-size: 1.5rem; margin: 0 0 .35rem; }
  .sub { color: var(--muted); margin: 0 0 1.5rem; }
  .sub a { color: var(--accent); }
  fieldset { border: 1px solid var(--line); border-radius: 10px; padding: 1rem; margin: 0 0 1rem; }
  legend { color: var(--muted); font-size: .8rem; padding: 0 .4rem; }
  textarea, input {
    width: 100%; background: var(--panel); color: var(--text);
    border: 1px solid var(--line); border-radius: 8px; padding: .65rem .75rem;
    font: inherit; resize: vertical;
  }
  textarea:focus, input:focus { outline: 2px solid var(--accent); outline-offset: 1px; }
  .row { display: flex; gap: .75rem; flex-wrap: wrap; margin-top: .75rem; }
  .row > div { flex: 1 1 200px; }
  label { display: block; font-size: .8rem; color: var(--muted); margin-bottom: .25rem; }
  .chips { display: flex; gap: .4rem; flex-wrap: wrap; margin-bottom: .75rem; }
  .chip {
    background: var(--panel); border: 1px solid var(--line); color: var(--muted);
    border-radius: 999px; padding: .3rem .7rem; font-size: .8rem; cursor: pointer;
  }
  .chip:hover { border-color: var(--accent); color: var(--text); }
  .chip.demo { border-color: var(--accent); color: var(--accent); font-weight: 600; }
  .demo-video { margin: 0 0 1.5rem; }
  .demo-video video {
    width: 100%; display: block; border: 1px solid var(--line);
    border-radius: 10px; background: #000;
  }
  .demo-video figcaption { color: var(--muted); font-size: .82rem; margin-top: .5rem; }
  .demo-video figcaption b { color: var(--accent); font-weight: 600; }
  .coach {
    display: none; background: rgba(110,168,254,.1); border: 1px solid var(--accent);
    border-radius: 10px; padding: .8rem 1rem; margin-bottom: 1rem; font-size: .92rem;
    /* Sticky so the narration stays on screen once the page scrolls to the
       result. Without it the caption explaining the citation is above the
       fold exactly when the citation appears below it. */
    position: sticky; top: .5rem; z-index: 5;
    backdrop-filter: blur(6px); background-color: rgba(23,26,33,.94);
  }
  .coach.on { display: block; }
  .coach b { color: var(--accent); }
  .coach .skip {
    float: right; background: none; border: 1px solid var(--line); color: var(--muted);
    border-radius: 6px; padding: .15rem .55rem; font: inherit; font-size: .78rem; cursor: pointer;
  }
  .spot { outline: 2px solid var(--accent); outline-offset: 3px; border-radius: 8px; }
  @media (prefers-reduced-motion: reduce) { .spot { outline-style: dashed; } }
  button.go {
    background: var(--accent); color: #0b1020; border: 0; border-radius: 8px;
    padding: .65rem 1.4rem; font: inherit; font-weight: 600; cursor: pointer;
  }
  button.go[disabled] { opacity: .55; cursor: progress; }
  #out { margin-top: 1.5rem; }
  .card { background: var(--panel); border: 1px solid var(--line); border-radius: 10px; padding: 1rem; margin-bottom: .9rem; }
  .badge { display: inline-block; border-radius: 999px; padding: .15rem .6rem; font-size: .75rem; font-weight: 600; }
  .badge.answered { background: rgba(74,222,128,.15); color: var(--ok); }
  .badge.escalated { background: rgba(251,191,36,.15); color: var(--warn); }
  .meta { color: var(--muted); font-size: .82rem; }
  pre.reply { white-space: pre-wrap; word-wrap: break-word; margin: .8rem 0 0; font: inherit; }
  ul { margin: .5rem 0 0; padding-left: 1.1rem; }
  code { background: #0b0d12; border: 1px solid var(--line); border-radius: 4px; padding: .05rem .35rem; font-size: .85em; }
  details { margin-top: .5rem; }
  summary { cursor: pointer; color: var(--muted); font-size: .85rem; }
  footer { margin-top: 2.5rem; color: var(--muted); font-size: .8rem; }
</style>
</head>
<body>
<main>
  <h1>Acme Helpdesk Agent</h1>
  <p class="sub">
    An agent that classifies an IT or HR request, retrieves the relevant
    policy, drafts a grounded reply citing its source &mdash; and escalates to
    a human when it is not confident enough to answer.
    Acme Corp and its policies are fictional.
  </p>

  <figure class="demo-video">
    <video controls preload="none" playsinline poster="/demo-poster.jpg" width="100%">
      <source src="/demo.mp4" type="video/mp4">
      Your browser cannot play this video. Use the
      &ldquo;Show me how it works&rdquo; button below instead.
    </video>
    <figcaption>
      48-second walkthrough. It is a recording of this page, made by driving
      it in a real browser &mdash; or press
      <b>&#9654; Show me how it works</b> below to watch it run live, with
      narration.
    </figcaption>
  </figure>

  <div class="coach" id="coach">
    <button class="skip" id="skip" type="button">Skip</button>
    <button class="skip" id="mute" type="button">&#128266; Voice on</button>
    <span id="coachText"></span>
  </div>

  <div class="chips" id="chips">
    <button class="chip demo" id="playDemo" type="button">&#9654; Show me how it works</button>
  </div>

  <form id="form">
    <fieldset>
      <legend>Request</legend>
      <textarea id="request" rows="3" required
        placeholder="e.g. My VPN keeps dropping every few minutes"></textarea>
      <div class="row">
        <div>
          <label for="requester">Employee ID (optional)</label>
          <input id="requester" placeholder="E1001" autocomplete="off">
        </div>
        <div>
          <label for="token">Token (optional &mdash; enables the model)</label>
          <input id="token" type="password" placeholder="leave blank" autocomplete="off">
        </div>
      </div>
      <div class="row">
        <button class="go" id="go" type="submit">Ask the agent</button>
      </div>
    </fieldset>
  </form>

  <div id="out"></div>

  <footer>
    Without a token the agent uses its deterministic drafter, so the link is
    safe to share &mdash; classification, retrieval, citation and escalation
    all still run. <code>GET /health</code> returns JSON.
  </footer>
</main>

<script>
(function () {
  var EXAMPLES = [
    ["VPN dropping", "My VPN keeps dropping every few minutes", "E1001"],
    ["Parental leave", "How many weeks of parental leave do I get?", "E1001"],
    ["Stolen laptop", "My work laptop was stolen from my car last night", "E1001"],
    ["Out of scope", "Can I bring my dog into the office?", ""],
    ["Unknown ticket", "What is the status of TKT-9999?", ""]
  ];

  var $ = function (id) { return document.getElementById(id); };
  var out = $("out");

  EXAMPLES.forEach(function (ex) {
    var b = document.createElement("button");
    b.type = "button"; b.className = "chip"; b.textContent = ex[0];
    b.onclick = function () { $("request").value = ex[1]; $("requester").value = ex[2]; };
    $("chips").appendChild(b);
  });

  function el(tag, cls, text) {
    var n = document.createElement(tag);
    if (cls) n.className = cls;
    // textContent throughout: the reply is rendered as text, never as HTML.
    if (text !== undefined) n.textContent = text;
    return n;
  }

  function render(d) {
    out.textContent = "";
    var card = el("div", "card");

    var head = el("div");
    head.appendChild(el("span", "badge " + d.status, d.status));
    head.appendChild(el("span", "meta", "  " + (d.category || "unknown") +
      "  \\u00b7  confidence " + Number(d.confidence || 0).toFixed(2)));
    card.appendChild(head);

    if (d.reply) {
      card.appendChild(el("pre", "reply", d.reply));
    } else if (d.escalation) {
      card.appendChild(el("pre", "reply",
        "No reply was sent. Routed to a human.\\n\\nReason: " +
        d.escalation.reason + "\\nQueue: " + d.escalation.queue));
    }
    out.appendChild(card);

    if (d.citations && d.citations.length) {
      var c = el("div", "card");
      c.appendChild(el("div", "meta", "Cited policy"));
      var ul = el("ul");
      d.citations.forEach(function (s) {
        var li = el("li"); li.appendChild(el("code", null, s)); ul.appendChild(li);
      });
      c.appendChild(ul);
      out.appendChild(c);
    }

    if (d.sources && d.sources.length) {
      var s = el("div", "card");
      s.appendChild(el("div", "meta", "Retrieved chunks"));
      var ul2 = el("ul");
      d.sources.forEach(function (x) {
        var li = el("li");
        li.appendChild(el("code", null, x.source));
        li.appendChild(el("span", "meta", "  " + x.heading +
          "  \\u00b7  " + Number(x.similarity).toFixed(2)));
        ul2.appendChild(li);
      });
      s.appendChild(ul2);
      out.appendChild(s);
    }

    if (d.trace && d.trace.length) {
      var det = el("details");
      det.appendChild(el("summary", null, "Execution trace (" + d.trace.length + " steps)"));
      var ul3 = el("ul");
      d.trace.forEach(function (t) { ul3.appendChild(el("li", "meta", t)); });
      det.appendChild(ul3);
      var tc = el("div", "card"); tc.appendChild(det);
      out.appendChild(tc);
    }
  }

  // Returns a promise so the guided demo can wait for a real round trip
  // rather than guessing at a duration. The demo drives the same code path a
  // visitor does -- there is no separate playback mode, so what it shows
  // cannot drift from what the site actually does.
  function ask() {
    var btn = $("go");
    btn.disabled = true; btn.textContent = "Thinking\\u2026";
    out.textContent = "";

    var headers = { "Content-Type": "application/json" };
    var tok = $("token").value.trim();
    if (tok) { headers["Authorization"] = "Bearer " + tok; }

    return fetch("/", {
      method: "POST",
      headers: headers,
      body: JSON.stringify({
        request: $("request").value,
        requester_id: $("requester").value.trim() || null
      })
    })
      .then(function (r) { return r.json(); })
      .then(function (d) {
        if (d.error) {
          out.appendChild(el("div", "card", "Error: " + d.error));
        } else { render(d); }
      })
      .catch(function (err) {
        out.appendChild(el("div", "card", "Request failed: " + err.message));
      })
      .finally(function () {
        btn.disabled = false; btn.textContent = "Ask the agent";
      });
  }

  $("form").onsubmit = function (e) { e.preventDefault(); ask(); };

  /* ---------------------------------------------------------------------
     Guided demo.

     A live walkthrough rather than a recording: it fills the real form and
     calls the real endpoint, so it cannot fall out of step with the code.
     Every wait is abortable, and Skip stops it mid-step and hands the form
     back untouched.
  --------------------------------------------------------------------- */
  var running = false, aborted = false;

  // Each wait is a floor, not a fixed duration: a step ends when both the
  // timer and the narration for it have finished. Without this the captions
  // would race ahead of the voice on a fast machine and lag it on a slow
  // one, and the timings would need retuning every time the copy changed.
  var speechDone = Promise.resolve();

  function wait(ms) {
    var timer = new Promise(function (resolve, reject) {
      var t = setTimeout(function () {
        aborted ? reject(new Error("skip")) : resolve();
      }, ms);
      if (aborted) { clearTimeout(t); reject(new Error("skip")); }
    });
    return Promise.all([timer, speechDone]).then(function () {
      if (aborted) { throw new Error("skip"); }
    });
  }

  /* Narration via the browser's own speech synthesis. No audio file, no
     third-party TTS: nothing to host, nothing to re-record when the copy
     changes, and no outbound request. Speech is started from the visitor's
     click on the play button, which is what browser autoplay policies
     require. Everything degrades silently where the API is absent. */
  var voiceOn = true;
  var speech = window.speechSynthesis || null;
  var usVoice = null;

  function pickVoice() {
    if (!speech) { return; }
    var all = speech.getVoices() || [];
    usVoice =
      all.filter(function (v) { return v.lang === "en-US" && v.localService; })[0] ||
      all.filter(function (v) { return v.lang === "en-US"; })[0] ||
      all.filter(function (v) { return /^en[-_]US/i.test(v.lang); })[0] || null;
  }
  if (speech) {
    pickVoice();
    // Voices load asynchronously in most browsers, so the first call often
    // returns an empty list.
    speech.onvoiceschanged = pickVoice;
  }

  function plain(html) {
    var d = document.createElement("div");
    d.innerHTML = html;
    return d.textContent || "";
  }

  function speak(html) {
    if (!voiceOn || !speech) { speechDone = Promise.resolve(); return; }
    speech.cancel();
    var u = new SpeechSynthesisUtterance(plain(html));
    u.lang = "en-US";
    if (usVoice) { u.voice = usVoice; }
    u.rate = 1.0;
    // Resolve on error and on cancel too, never reject: a step must not hang
    // because a voice failed to load or the visitor hit Skip mid-sentence.
    speechDone = new Promise(function (resolve) {
      u.onend = resolve;
      u.onerror = resolve;
      setTimeout(resolve, 20000);
    });
    speech.speak(u);
  }

  function say(html) {
    $("coach").classList.add("on");
    $("coachText").innerHTML = html;  // demo copy only; never user input
    speak(html);
  }

  function spot(id) {
    [].forEach.call(document.querySelectorAll(".spot"), function (n) {
      n.classList.remove("spot");
    });
    if (id) { $(id).classList.add("spot"); }
  }

  // Typing is visible on purpose: it makes clear the demo is using the same
  // box the visitor will use, rather than replaying something prepared.
  function type(id, text) {
    var node = $(id);
    node.value = "";
    var i = 0;
    return new Promise(function (resolve, reject) {
      (function step() {
        if (aborted) { return reject(new Error("skip")); }
        node.value = text.slice(0, ++i);
        if (i >= text.length) { return resolve(); }
        setTimeout(step, 18);
      })();
    });
  }

  function endDemo(msg) {
    running = false; aborted = false;
    if (speech) { speech.cancel(); }
    spot(null);
    $("playDemo").disabled = false;
    $("playDemo").innerHTML = "\\u25b6 Show me how it works";
    if (msg) { say(msg); } else { $("coach").classList.remove("on"); }
  }

  function runDemo() {
    if (running) { return; }
    running = true; aborted = false;
    $("playDemo").disabled = true;
    $("playDemo").innerHTML = "Playing\\u2026";

    Promise.resolve()
      .then(function () {
        say("This agent handles <b>IT and HR helpdesk requests</b>. It finds the " +
            "relevant company policy, answers from it, and shows you which file " +
            "it used. Watch one request go through.");
        return wait(3800);
      })
      .then(function () {
        spot("request");
        say("<b>Step 1.</b> Describe the problem in plain English, the way you " +
            "would to a colleague.");
        return wait(1600);
      })
      .then(function () {
        return type("request",
          "My VPN client says the certificate expired and I cannot connect");
      })
      .then(function () { return wait(900); })
      .then(function () {
        spot("requester");
        say("<b>Step 2.</b> An employee ID is optional. Given one, the agent looks " +
            "the person up in the HR and ticketing systems and uses what it finds.");
        return wait(2200);
      })
      .then(function () { return type("requester", "E1001"); })
      .then(function () { return wait(900); })
      .then(function () {
        spot("go");
        say("<b>Step 3.</b> Ask. This is a real request to the live agent \\u2014 " +
            "nothing here is pre-recorded.");
        return wait(1800);
      })
      .then(function () { spot(null); return ask(); })
      .then(function () { return wait(1200); })
      .then(function () {
        say("<b>Answered.</b> The badge shows the category it decided on and how " +
            "confident it was. The reply is written only from policy text the " +
            "agent retrieved \\u2014 it is not allowed to answer from general " +
            "knowledge.");
        window.scrollTo({ top: $("out").offsetTop - 20, behavior: "smooth" });
        return wait(4800);
      })
      .then(function () {
        say("<b>Cited policy</b> names the exact file the answer came from, and " +
            "<b>retrieved chunks</b> shows the candidates with their similarity " +
            "scores. That is the audit trail: you can check the answer against " +
            "its source instead of trusting it.");
        return wait(5200);
      })
      .then(function () {
        say("Open <b>execution trace</b> to see every step the agent took, " +
            "including the self-checks it ran on its own draft before sending.");
        return wait(4200);
      })
      .then(function () {
        say("Now the important part \\u2014 what happens when it <b>should not</b> " +
            "answer.");
        return wait(2600);
      })
      .then(function () {
        window.scrollTo({ top: 0, behavior: "smooth" });
        spot("request");
        return type("request", "What is the status of TKT-9999?");
      })
      .then(function () {
        $("requester").value = "";
        spot(null);
        say("That ticket does not exist. A chatbot would invent a status.");
        return wait(2600);
      })
      .then(function () { return ask(); })
      .then(function () { return wait(1200); })
      .then(function () {
        window.scrollTo({ top: $("out").offsetTop - 20, behavior: "smooth" });
        say("<b>Escalated instead.</b> No reply is produced at all \\u2014 the " +
            "agent says why and routes it to a human queue. Refusing to guess is " +
            "the feature, not a failure.");
        return wait(5200);
      })
      .then(function () {
        spot("request");
        endDemo("That is the whole flow. <b>Your turn</b> \\u2014 type a request " +
                "above, or pick one of the examples. Try \\u201ccan I bring my dog " +
                "into the office?\\u201d to see it refuse for a different reason.");
        setTimeout(function () { spot(null); }, 2500);
      })
      .catch(function (e) {
        if (e && e.message === "skip") { endDemo(null); }
        else { endDemo("Demo stopped: " + (e && e.message)); }
      });
  }

  $("playDemo").onclick = runDemo;

  $("skip").onclick = function () {
    if (speech) { speech.cancel(); }
    if (running) { aborted = true; } else { $("coach").classList.remove("on"); }
  };

  $("mute").onclick = function () {
    voiceOn = !voiceOn;
    this.innerHTML = voiceOn ? "\\u{1F50A} Voice on" : "\\u{1F507} Voice off";
    if (!voiceOn && speech) { speech.cancel(); }
  };

  if (!speech) {
    // No synthesis available: hide the control rather than offer a dead one.
    $("mute").style.display = "none";
    voiceOn = false;
  }
})();
</script>
</body>
</html>
"""

#: Optional shared secret. When set, callers must send
#: ``Authorization: Bearer <token>``. Unset means the endpoint is open, which
#: is fine for a local demo and not fine for a public deployment.
HTTP_TOKEN = os.environ.get("HELPDESK_HTTP_TOKEN")

# Cached across invocations on a warm instance.
_run_agent: Any = None


def _get_run_agent() -> Any:
    """Import and cache the agent on first use."""
    global _run_agent
    if _run_agent is None:
        from src.agent import run_agent

        _run_agent = run_agent
    return _run_agent


def _public_state(state: dict[str, Any]) -> dict[str, Any]:
    """Project the internal graph state onto a stable API response.

    Returning the raw state would leak internals (full chunk text, scoring
    weights) and would couple every client to the shape of ``HelpdeskState``.
    This picks the fields a caller actually needs.
    """
    escalated = state.get("status") == "escalated"
    return {
        "request_id": state.get("request_id"),
        "status": state.get("status"),
        "category": state.get("category"),
        "confidence": state.get("confidence"),
        # The reply is omitted entirely when escalating, so a client cannot
        # accidentally show a draft the agent decided was not safe to send.
        "reply": None if escalated else state.get("draft"),
        "citations": state.get("citations", []),
        "escalation": (
            {
                "reason": state.get("escalation_reason"),
                "queue": state.get("escalation_queue"),
            }
            if escalated
            else None
        ),
        "sources": [
            {
                "source": chunk["source"],
                "heading": chunk["heading"],
                "similarity": chunk["similarity"],
            }
            for chunk in state.get("retrieved", [])
        ],
        "trace": state.get("trace", []),
    }


class handler(BaseHTTPRequestHandler):  # noqa: N801 -- Vercel requires this name
    """Two routes: ``GET /`` for health, ``POST /`` to ask the agent."""

    # -- helpers ----------------------------------------------------------
    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, indent=2, default=str).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, status: int, markup: str) -> None:
        body = markup.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _wants_html(self) -> bool:
        """Whether this caller is a browser rather than a script.

        Content negotiation rather than separate URLs, so that one link serves
        both audiences: a person opening it gets the page, and ``curl`` --
        which sends ``Accept: */*`` -- keeps getting the health JSON it got
        before this page existed. ``GET /health`` is always JSON for callers
        that want to be explicit.
        """
        return "text/html" in self.headers.get("Accept", "")

    def _authorised(self) -> bool:
        if not HTTP_TOKEN:
            return True
        header = self.headers.get("Authorization", "")
        return header == f"Bearer {HTTP_TOKEN}"

    def log_message(self, fmt: str, *args: Any) -> None:
        """Log to stderr so entries land in the platform's logs, not stdout."""
        sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

    # -- routes -----------------------------------------------------------
    def do_GET(self) -> None:  # noqa: N802 -- stdlib naming
        """The browser page, or the health check.

        The health check reports whether the index is actually present: a
        deployment whose bundled index is missing would otherwise look healthy
        and escalate every single request, which is a confusing way to
        discover a build problem.
        """
        # NOTE: do not compare against "/" here. vercel.json rewrites every
        # path to /api/index, so that is what this handler actually sees in
        # production -- a check for "/" passes locally and silently serves
        # JSON to browsers once deployed, which is exactly what happened.
        # Health is matched explicitly instead, and anything else asking for
        # HTML gets the page.
        path = self.path.split("?", 1)[0].rstrip("/") or "/"
        wants_health = path.endswith("/health")

        if not wants_health and self._wants_html():
            self._send_html(200, PAGE_HTML)
            return

        from src import config

        index_dir = config.CHROMA_DIR

        # Report where the embedding model is expected and whether it is
        # actually there. Both of this deployment's real failures were
        # filesystem problems (a read-only index, then a full /tmp), and
        # neither was visible from outside -- every request just 500'd. A
        # health check that only says "ok" is not worth having.
        onnx_dir = config.ONNX_MODEL_DIR
        onnx_present = False
        if onnx_dir is not None:
            onnx_present = (onnx_dir / "all-MiniLM-L6-v2" / "onnx" / "model.onnx").exists()

        self._send_json(
            200,
            {
                "service": "acme-helpdesk-agent",
                "status": "ok",
                "llm_providers": config.llm_providers() or ["(none - deterministic)"],
                "llm_requires_token": bool(HTTP_TOKEN),
                "index_path": str(index_dir),
                "index_present": index_dir.exists(),
                "onnx_model_dir": str(onnx_dir) if onnx_dir else "(chroma default)",
                "onnx_model_present": onnx_present,
                "usage": "POST with {\"request\": \"...\", \"requester_id\": \"E1001\"}",
            },
        )

    def do_POST(self) -> None:  # noqa: N802 -- stdlib naming
        # NOTE: the token gates the *model*, not the endpoint.
        #
        # This deployment is deliberately open so the URL can be shared: an
        # anonymous caller gets the full agent running its deterministic
        # drafter, which exercises the graph, RAG, citations and escalation
        # and costs nothing but compute. A caller presenting the token
        # additionally gets a model-written reply.
        #
        # Rejecting anonymous callers outright would make the link
        # unshareable; letting them spend an API quota would make it a
        # liability. Gating the expensive part is the only option that is
        # both shareable and safe.
        allow_llm = self._authorised()

        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            self._send_json(400, {"error": "invalid Content-Length"})
            return

        if length > MAX_BODY_BYTES:
            self._send_json(413, {"error": "request body too large"})
            return

        raw = self.rfile.read(length) if length else b""

        try:
            payload = json.loads(raw or b"{}")
        except json.JSONDecodeError:
            self._send_json(400, {"error": "body must be valid JSON"})
            return

        if not isinstance(payload, dict):
            self._send_json(400, {"error": "body must be a JSON object"})
            return

        request_text = (payload.get("request") or "").strip()
        if not request_text:
            self._send_json(400, {"error": "field 'request' is required"})
            return

        try:
            state = _get_run_agent()(
                request_text,
                requester_id=payload.get("requester_id"),
                allow_llm=allow_llm,
            )
        except Exception:  # noqa: BLE001 -- never leak a stack trace to callers
            traceback.print_exc(file=sys.stderr)
            self._send_json(500, {"error": "agent failed; see server logs"})
            return

        self._send_json(200, _public_state(dict(state)))
