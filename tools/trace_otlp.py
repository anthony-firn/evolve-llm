#!/usr/bin/env python3
"""The assistant's trace (web/trace.mjs: one JSON event per line) as OpenTelemetry spans.

    python3 tools/trace_otlp.py TRACE.jsonl [-o OUT.json] [--task NAME]

Writes one OTLP/JSON ExportTraceServiceRequest on a single line: the body an OTLP/HTTP endpoint
takes at /v1/traces, and a line the Collector's otlpjsonfile receiver reads. Nothing needs to be
running to make it. Each agent run in the file is one trace:

    invoke_agent evolve-llm       the run, from the request to the answer; approvals and
                                  interventions counted, the benchmark's task and score when known
      step N                      one model turn and the tool calls it made
        chat MODEL                the turn: tokens in, cached and out, finish reason, prefill and
                                  decode time
        execute_tool NAME         each call, status ERROR when it failed; each approval asked
                                  while it ran (GitHub or the browser) is a span event

Names follow OpenTelemetry's GenAI semantic conventions (still in Development status) where one
fits (gen_ai.*, error.type), evolve.* otherwise. Span and trace IDs come from a hash of the run, so the same trace gives the same file.
The trace itself never holds the GitHub token or API keys (web/trace.mjs); text is cut at 2,000
characters here.
"""
import argparse
import datetime
import hashlib
import json
from pathlib import Path

CLIP = 2000
PROVIDER = "evolve-llm"  # gen_ai.provider.name: the engine in this repository runs the model
INTERNAL, CLIENT = 1, 3  # span kinds
EPOCH = datetime.datetime(1970, 1, 1, tzinfo=datetime.timezone.utc)


def read(path):
    """The events of a trace file, skipping lines that are not JSON objects."""
    out = []
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        try:
            e = json.loads(raw)
        except ValueError:
            continue
        if isinstance(e, dict) and "type" in e:
            out.append(e)
    return out


def runs(events):
    """Split a trace into agent runs: {start, events, end (None if cut off), before}."""
    out, cur, before = [], None, []
    for e in events:
        t = e["type"]
        if t == "run":
            if cur:
                out.append(cur)
            cur, before = {"start": e, "events": [], "end": None, "before": before}, []
        elif cur is None:
            before.append(e)  # model loads and switches before the run
        elif t == "done":
            cur["end"] = e
            out.append(cur)
            cur = None
        else:
            cur["events"].append(e)
    if cur:
        out.append(cur)
    return out


def steps(run):
    """A run's events by model turn: [{turn, tools: [{call, result, asks}], notes}], and the
    events that came before the first turn."""
    out, early = [], []
    for e in run["events"]:
        t = e["type"]
        if t in ("turn", "turn-error"):
            out.append({"turn": e, "tools": [], "notes": []})
        elif not out:
            early.append(e)
        elif t == "tool":
            out[-1]["tools"].append({"call": e, "result": None, "asks": []})
        elif t in ("result", "ask"):
            open_ = [c for c in out[-1]["tools"] if c["result"] is None and (t == "ask" or c["call"].get("name") == e.get("name"))]
            if not open_:
                out[-1]["notes"].append(e)
            elif t == "ask":
                open_[-1]["asks"].append(e)
            else:
                open_[0]["result"] = e
        else:
            out[-1]["notes"].append(e)  # format repairs (retry) and anything else
    return out, early


def summary(run):
    """Counts for one run, as the benchmark reports them."""
    ev = run["events"]
    turns = [e for e in ev if e["type"] == "turn"]
    asks = [e for e in ev if e["type"] == "ask"]
    computed = [e["computed"] for e in turns if isinstance(e.get("computed"), int)]
    return {
        "turns": len(turns),
        "tool_calls": sum(e["type"] == "tool" for e in ev),
        "failed_calls": sum(e["type"] == "result" and bool(e.get("error")) for e in ev),
        "repairs": sum(e["type"] == "retry" for e in ev),
        "approvals": {"requested": len(asks), "declined": sum(not e.get("allowed") for e in asks)},
        "tokens": {"input": sum(e.get("promptTokens") or 0 for e in turns), "input_computed": sum(computed) if turns and len(computed) == len(turns) else None,
                   "output": sum(e.get("tokens") or 0 for e in turns)},
    }


# ---- OTLP/JSON ----

def ns(iso):
    t = datetime.datetime.fromisoformat(iso.replace("Z", "+00:00"))
    return (t - EPOCH) // datetime.timedelta(microseconds=1) * 1000


def clip(text):
    text = str(text)
    return text if len(text) <= CLIP else text[:CLIP] + f"… ({len(text) - CLIP} more characters)"


def value(v):
    if isinstance(v, bool):
        return {"boolValue": v}
    if isinstance(v, int):
        return {"intValue": str(v)}
    if isinstance(v, float):
        return {"doubleValue": v}
    if isinstance(v, (list, tuple)):
        return {"arrayValue": {"values": [value(x) for x in v]}}
    return {"stringValue": clip(v)}


def attributes(d):
    return [{"key": k, "value": value(v)} for k, v in d.items() if v is not None and v != ""]


def scalars(e):
    """An event's own fields as evolve.* attributes."""
    return {f"evolve.{k}": v for k, v in e.items() if k not in ("type", "time", "seq", "chat") and isinstance(v, (str, int, float, bool))}


def event(e, name=None, attrs=None):
    return {"timeUnixNano": str(ns(e["time"])), "name": name or e["type"], "attributes": attributes(attrs if attrs is not None else scalars(e))}


def span_id(*parts):
    return hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:16]


def run_spans(run, task=None):
    """The spans of one run, root first."""
    start, end = run["start"], run["end"]
    trace_id = hashlib.sha256(f"{start.get('chat')}|{start['time']}|{(task or {}).get('task')}".encode()).hexdigest()[:32]
    model = start.get("model") or "model"
    by_turn, early = steps(run)
    root_id = span_id(trace_id, "root")
    t0 = ns(start["time"])
    spans = []

    def span(sid, parent, name, s, e, attrs, events=(), error=None, error_type=None, kind=INTERNAL):
        if error:
            attrs = {**attrs, "error.type": error_type}
        spans.append({"traceId": trace_id, "spanId": sid, **({"parentSpanId": parent} if parent else {}), "name": name, "kind": kind,
                      "startTimeUnixNano": str(s), "endTimeUnixNano": str(max(s, e)), "attributes": attributes(attrs),
                      **({"events": list(events)} if events else {}), "status": {"code": 2, "message": clip(error)} if error else {}})
        return max(s, e)

    last = max([t0] + [ns(e["time"]) for e in run["events"]])
    for i, st in enumerate(by_turn, 1):
        turn = st["turn"]
        sid = span_id(trace_id, "step", i)
        t_end = ns(turn["time"])
        t_start = max(t0, t_end - int(turn.get("ms") or 0) * 1_000_000)
        nxt = ns(by_turn[i]["turn"]["time"]) - int(by_turn[i]["turn"].get("ms") or 0) * 1_000_000 if i < len(by_turn) else (ns(end["time"]) if end else last)
        cached = turn["promptTokens"] - turn["computed"] if isinstance(turn.get("promptTokens"), int) and isinstance(turn.get("computed"), int) else None
        chat = {"gen_ai.operation.name": "chat", "gen_ai.provider.name": PROVIDER, "gen_ai.request.model": model,
                "gen_ai.usage.input_tokens": turn.get("promptTokens"), "gen_ai.usage.cache_read.input_tokens": cached,
                "gen_ai.usage.output_tokens": turn.get("tokens"), "gen_ai.response.finish_reasons": [turn["reason"]] if turn.get("reason") else None,
                "evolve.prompt.computed_tokens": turn.get("computed"), "evolve.prefill_ms": turn.get("prefillMs") or None,
                "evolve.decode_ms": turn.get("decodeMs") or None}
        if turn.get("text"):
            message = {"role": "assistant", "parts": [{"type": "text", "content": clip(turn["text"])}], **({"finish_reason": turn["reason"]} if turn.get("reason") else {})}
            chat["gen_ai.output.messages"] = json.dumps([message])
        step_end = span(span_id(trace_id, "step", i, "chat"), sid, f"chat {model}", t_start, t_end, chat, error=turn.get("error"), error_type="model_error", kind=CLIENT)
        for j, c in enumerate(st["tools"], 1):
            call, res = c["call"], c["result"]
            c_end = ns(res["time"]) if res else max(ns(call["time"]), min(nxt, last))
            asks = c["asks"]
            attrs = {"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": call.get("name"), "gen_ai.tool.call.arguments": call.get("args"),
                     "gen_ai.tool.call.result": res.get("output") if res else None, "evolve.approvals.requested": len(asks),
                     "evolve.approvals.declined": sum(not a.get("allowed") for a in asks), "evolve.incomplete": True if not res else None}
            evs = [event(a, "approval", {"evolve.approval.question": a.get("question"), "evolve.approval.allowed": bool(a.get("allowed"))}) for a in asks]
            step_end = max(step_end, span(span_id(trace_id, "step", i, "tool", j), sid, f"execute_tool {call.get('name')}", ns(call["time"]), c_end, attrs, evs,
                                          error="the tool returned an error" if res and res.get("error") else None, error_type="tool_error"))
        notes = [event(n, "format_repair", {"evolve.message": n.get("message")}) if n["type"] == "retry" else event(n) for n in st["notes"]]
        step_end = max([step_end] + [ns(n["time"]) for n in st["notes"]])
        span(sid, root_id, f"step {i}", t_start, step_end,
             {"evolve.step": i, "evolve.tool_calls": len(st["tools"]), "evolve.repairs": sum(n["type"] == "retry" for n in st["notes"])},
             notes, error=turn.get("error") if turn["type"] == "turn-error" else None, error_type="model_error")

    s = summary(run)
    declined = s["approvals"]["declined"]
    stopped = bool(end and end.get("stopped"))
    computed = s["tokens"]["input_computed"]
    root = {"gen_ai.operation.name": "invoke_agent", "gen_ai.provider.name": PROVIDER, "gen_ai.agent.name": "evolve-llm", "gen_ai.request.model": model,
            "gen_ai.usage.input_tokens": s["tokens"]["input"], "gen_ai.usage.output_tokens": s["tokens"]["output"],
            "gen_ai.usage.cache_read.input_tokens": s["tokens"]["input"] - computed if computed is not None else None,
            "evolve.prompt.computed_tokens": s["tokens"]["input_computed"], "evolve.question": start.get("question"),
            "evolve.answer": end.get("answer") if end else None, "evolve.turns": s["turns"], "evolve.tool_calls": s["tool_calls"],
            "evolve.failed_calls": s["failed_calls"], "evolve.repairs": s["repairs"],
            "evolve.approvals.requested": s["approvals"]["requested"], "evolve.approvals.declined": declined,
            "evolve.interventions": declined + stopped, "evolve.stopped": stopped, "evolve.incomplete": True if not end else None,
            **{f"evolve.{k}": start.get(k) for k in ("ctx", "thinking", "web", "autonomy", "browser") if k in start}}
    if task:
        root.update({f"evolve.task.{k}" if k != "task" else "evolve.task": v for k, v in task.items()})
    evs = [event(e) for e in run["before"] + early]
    span(root_id, None, "invoke_agent evolve-llm", t0, ns(end["time"]) if end else last, root, evs,
         error=end.get("error") if end else None, error_type="run_error")
    return [spans[-1]] + spans[:-1]


def to_otlp(events, task=None, resource=None):
    """An ExportTraceServiceRequest (as a dict) for every run in `events`. `task`: the
    benchmark's facts about the run (task, kind, ok, detail, wording...), put on each root span."""
    spans = [s for r in runs(events) for s in run_spans(r, task)]
    return {"resourceSpans": [{"resource": {"attributes": attributes({"service.name": "evolve-llm", **(resource or {})})},
                               "scopeSpans": [{"scope": {"name": "evolve-llm/tools/trace_otlp.py", "version": "1"}, "spans": spans}]}]}


def write(path, request):
    Path(path).write_text(json.dumps(request, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trace", type=Path)
    ap.add_argument("-o", "--out", type=Path, help="default: TRACE with .otlp.json")
    ap.add_argument("--task", help="the benchmark task the trace is from")
    a = ap.parse_args()
    request = to_otlp(read(a.trace), {"task": a.task} if a.task else None)
    out = a.out or a.trace.with_suffix(".otlp.json")
    write(out, request)
    n = len(request["resourceSpans"][0]["scopeSpans"][0]["spans"])
    print(f"{out}: {n} spans")


if __name__ == "__main__":
    main()
