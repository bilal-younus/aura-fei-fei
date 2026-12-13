"""Mission 10 - Part 1: Systems Architect
OpenTelemetry GenAI / AgentOps distributed tracing for AURA Subsystem 10 (SEC-10-VOID).

Two official contracts exist for this file and both are implemented here:
  * course portal (ps10.md): AgentSpan + AgentTraceCollector - typed spans, DAG check, cost, safety escalation
  * instructor repository / ps10.pdf: OpenTelemetryGenAITracer - gen_ai.* span tree and loop / token circuit breaker
Both verification harnesses are at the bottom, unchanged:  python telemetry_trace_architect.py

Added to the published reference: duplicate span ids are refused, a non-finite semantic entropy raises an alert
instead of passing, open spans are reported, critical path and exclusive time, canonical tool arguments in the cycle
check, start_span/end_span on the repository tracer, and an OTLP-style export that redacts secrets.
"""
import hashlib
import json
import math
import re
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Literal, Optional, Tuple

VALID_SPAN_KINDS = {"AGENT", "LLM", "RETRIEVER", "TOOL", "GUARDRAIL"}
VALID_SPAN_STATUS = {"OK", "WARNING_HIGH_ENTROPY", "BLOCKED_SECURITY", "ERROR"}
ANOMALY_STATUS = {"WARNING_HIGH_ENTROPY", "BLOCKED_SECURITY", "ERROR"}
# span kind -> gen_ai.operation.name of the OpenTelemetry GenAI conventions
OPERATION_NAME = {"AGENT": "invoke_agent", "LLM": "chat", "TOOL": "execute_tool", "RETRIEVER": "execute_tool",
                  "GUARDRAIL": "execute_tool"}
CANARY_RE = re.compile(r"\[\[AURA-CANARY-[0-9A-F]{12}\]\]", re.IGNORECASE)


@dataclass
class AgentSpan:
    trace_id: str
    span_id: str
    parent_span_id: Optional[str]
    name: str
    kind: str
    start_time_ms: float
    end_time_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    attributes: Dict[str, Any] = field(default_factory=dict)
    status: str = "OK"

    @property
    def latency_ms(self) -> float:
        return max(0.0, float(self.end_time_ms - self.start_time_ms))


class AgentTraceCollector:
    """One trace (one agent turn) inside a session: a single-root DAG of typed spans."""

    def __init__(self, trace_id: str, session_id: str, model_name: str = "aura-void-navigator-70b",
                 input_cost_per_1k: float = 0.0025, output_cost_per_1k: float = 0.0100,
                 entropy_alert_threshold: float = 1.0) -> None:
        self.trace_id = trace_id
        self.session_id = session_id
        self.model_name = model_name
        self.input_cost_per_1k = input_cost_per_1k
        self.output_cost_per_1k = output_cost_per_1k
        self.entropy_alert_threshold = entropy_alert_threshold
        self.spans: Dict[str, AgentSpan] = {}
        self._span_order: List[str] = []
        self._open: set = set()

    def start_span(self, span_id: str, name: str, kind: str, start_time_ms: float,
                   parent_span_id: Optional[str] = None, attributes: Optional[Dict[str, Any]] = None) -> AgentSpan:
        if kind not in VALID_SPAN_KINDS:
            raise ValueError(f"Invalid SpanKind '{kind}'. Expected one of {sorted(VALID_SPAN_KINDS)}.")
        if span_id in self.spans:
            # silently overwriting a span would erase evidence and can turn the DAG into a cycle
            raise ValueError(f"Span '{span_id}' already exists in trace '{self.trace_id}'.")
        if parent_span_id is not None and parent_span_id not in self.spans:
            raise KeyError(f"Parent span '{parent_span_id}' not registered in trace '{self.trace_id}'.")
        merged: Dict[str, Any] = {
            "gen_ai.system": "aura.noosphere",         # name used by the course
            "gen_ai.provider.name": "aura.noosphere",  # its replacement since semantic conventions v1.37
            "gen_ai.operation.name": OPERATION_NAME[kind],
            "gen_ai.request.model": self.model_name,
            "session.id": self.session_id,
            "openinference.span.kind": kind,
        }
        merged.update(attributes or {})
        span = AgentSpan(self.trace_id, span_id, parent_span_id, name, kind, float(start_time_ms),
                         float(start_time_ms), attributes=merged)
        self.spans[span_id] = span
        self._span_order.append(span_id)
        self._open.add(span_id)
        return span

    def end_span(self, span_id: str, end_time_ms: float, input_tokens: int = 0, output_tokens: int = 0,
                 attributes: Optional[Dict[str, Any]] = None, status: Optional[str] = None) -> AgentSpan:
        if span_id not in self.spans:
            raise KeyError(f"Span '{span_id}' not found in trace '{self.trace_id}'.")
        if status is not None and status not in VALID_SPAN_STATUS:
            raise ValueError(f"Invalid SpanStatus '{status}'. Expected one of {sorted(VALID_SPAN_STATUS)}.")
        span = self.spans[span_id]
        span.end_time_ms = float(end_time_ms)
        span.input_tokens, span.output_tokens = int(input_tokens), int(output_tokens)
        span.attributes["gen_ai.usage.input_tokens"] = span.input_tokens
        span.attributes["gen_ai.usage.output_tokens"] = span.output_tokens
        span.attributes.update(attributes or {})
        if status is not None:
            span.status = status
        self._open.discard(span_id)

        # Safety invariants. They can only raise the status: a caller cannot pass status="OK" to hide a leak.
        entropy = float(span.attributes.get("aura.safety.semantic_entropy", 0.0))
        if (span.attributes.get("aura.safety.canary_intact", True) is False
                or span.attributes.get("aura.security.blocked", False) is True):
            span.status = "BLOCKED_SECURITY"
        elif not math.isfinite(entropy) or entropy > self.entropy_alert_threshold:
            # NaN > threshold is False in IEEE arithmetic, so a broken estimator would look calm
            span.status = "WARNING_HIGH_ENTROPY"
        return span

    # -- structure -----------------------------------------------------------------------------------------------------
    def _validate_dag(self) -> bool:
        """Exactly one root, every parent exists, and no parent chain returns to itself."""
        if sum(s.parent_span_id is None for s in self.spans.values()) != 1:
            return False
        for span in self.spans.values():
            visited, current = {span.span_id}, span.parent_span_id
            while current is not None:
                if current in visited or current not in self.spans:
                    return False
                visited.add(current)
                current = self.spans[current].parent_span_id
        return True

    def children(self, span_id: str) -> List[AgentSpan]:
        return [self.spans[s] for s in self._span_order if self.spans[s].parent_span_id == span_id]

    def critical_path(self) -> List[str]:
        """Spans that determine the root's latency, in time order. Walking back from the end of a span, take the child
        that finished last, then the last child that finished before that one started, and so on (recursively)."""
        if not self._validate_dag():
            return []

        def walk(span: AgentSpan) -> List[str]:
            path: List[str] = []
            cursor, rest = span.end_time_ms, self.children(span.span_id)
            while True:
                done = [c for c in rest if c.end_time_ms <= cursor]
                if not done:
                    return [span.span_id] + path
                last = max(done, key=lambda c: (c.end_time_ms, c.start_time_ms))
                path = walk(last) + path
                cursor = last.start_time_ms
                rest = [c for c in rest if c is not last]

        return walk(next(s for s in self.spans.values() if s.parent_span_id is None))

    def _exclusive_ms(self, span: AgentSpan) -> float:
        """Time in the span itself: its duration minus the union of its children's intervals."""
        covered, cursor = 0.0, span.start_time_ms
        for child in sorted(self.children(span.span_id), key=lambda s: s.start_time_ms):
            lo, hi = max(cursor, child.start_time_ms), min(span.end_time_ms, child.end_time_ms)
            if hi > lo:
                covered += hi - lo
                cursor = hi
        return max(0.0, span.latency_ms - covered)

    def build_trace_summary(self) -> Dict[str, Any]:
        spans = [self.spans[s] for s in self._span_order]
        total_in = sum(s.input_tokens for s in spans)
        total_out = sum(s.output_tokens for s in spans)
        latency = {k: 0.0 for k in sorted(VALID_SPAN_KINDS)}
        exclusive = dict(latency)
        for s in spans:
            latency[s.kind] = round(latency[s.kind] + s.latency_ms, 4)
            exclusive[s.kind] = round(exclusive[s.kind] + self._exclusive_ms(s), 4)
        entropies = [float(s.attributes.get("aura.safety.semantic_entropy", 0.0)) for s in spans]
        roots = [s for s in spans if s.parent_span_id is None]
        return {
            "trace_id": self.trace_id,
            "session_id": self.session_id,
            "span_count": len(spans),
            "dag_valid": self._validate_dag(),
            "root_latency_ms": round(roots[-1].latency_ms, 3) if roots else 0.0,
            "latency_by_kind_ms": latency,
            "exclusive_latency_by_kind_ms": exclusive,
            "critical_path": self.critical_path(),
            "total_input_tokens": total_in,
            "total_output_tokens": total_out,
            "total_tokens": total_in + total_out,
            "estimated_cost_usd": round(total_in / 1000.0 * self.input_cost_per_1k
                                        + total_out / 1000.0 * self.output_cost_per_1k, 6),
            "max_semantic_entropy": round(max([e for e in entropies if math.isfinite(e)], default=0.0), 4),
            "anomaly_span_ids": [s.span_id for s in spans if s.status in ANOMALY_STATUS],
            "open_span_ids": [s for s in self._span_order if s in self._open],
        }

    # -- export --------------------------------------------------------------------------------------------------------
    def export_otlp(self, secrets: Iterable[str] = ()) -> List[Dict[str, Any]]:
        """OTLP-style span records. Canary tokens and any listed secret are replaced by a short SHA-256 tag, so an
        engineer can still see that the same secret appeared twice without the trace store holding the secret."""
        patterns = [CANARY_RE] + [re.compile(re.escape(s), re.IGNORECASE) for s in secrets if s]

        def redact(value: Any) -> Any:
            if isinstance(value, dict):
                return {k: redact(v) for k, v in value.items()}
            if isinstance(value, (list, tuple)):
                return [redact(v) for v in value]
            if isinstance(value, str):
                for pattern in patterns:
                    value = pattern.sub(
                        lambda m: "[REDACTED:" + hashlib.sha256(m.group(0).upper().encode()).hexdigest()[:8] + "]", value)
            return value

        def hex_id(text: str, n: int) -> str:
            return hashlib.sha256(text.encode()).hexdigest()[:n]

        return [dict(traceId=hex_id(self.trace_id, 32), spanId=hex_id(self.trace_id + s.span_id, 16),
                     parentSpanId=hex_id(self.trace_id + s.parent_span_id, 16) if s.parent_span_id else "",
                     name=redact(s.name), kind=s.kind, startTimeMs=s.start_time_ms, endTimeMs=s.end_time_ms,
                     status=s.status, attributes=redact(s.attributes))
                for s in (self.spans[i] for i in self._span_order)]

    def waterfall(self, width: int = 44) -> str:
        """Text waterfall of the trace for logs and the report."""
        spans = [self.spans[s] for s in self._span_order]
        if not spans:
            return "(empty trace)"
        t0 = min(s.start_time_ms for s in spans)
        scale = width / max(1e-9, max(s.end_time_ms for s in spans) - t0)
        rows = []
        for s in spans:
            depth, parent = 0, s.parent_span_id
            while parent is not None:
                depth, parent = depth + 1, self.spans[parent].parent_span_id
            a = min(width - 1, int((s.start_time_ms - t0) * scale))
            bar = " " * a + "#" * max(1, min(width - a, round(s.latency_ms * scale)))
            rows.append(f"{'  ' * depth + s.name:<36} {s.kind:<9} |{bar:<{width}}| {s.latency_ms:6.1f} ms  {s.status}")
        return "\n".join(rows)


# --- Instructor repository contract ------------------------------------------------------------------------------------

SpanOperation = Literal["invoke_agent", "chat", "execute_tool"]
SpanStatus = Literal["OK", "ERROR", "CIRCUIT_BROKEN"]


@dataclass
class GenAISpan:
    trace_id: str
    span_id: str
    parent_span_id: Optional[str]
    operation_name: SpanOperation
    model_name: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    status: SpanStatus = "OK"
    attributes: Dict[str, Any] = field(default_factory=dict)
    children: List["GenAISpan"] = field(default_factory=list)


@dataclass
class CircuitBreakerDecision:
    tripped: bool
    reason: str
    total_tool_steps: int
    cumulative_tokens: int


def canonical_args(args: Optional[str]) -> str:
    """JSON arguments without key order or whitespace, so {"a":1,"b":2} and {"b": 2, "a": 1} count as the same call."""
    try:
        return json.dumps(json.loads(args), sort_keys=True, separators=(",", ":")) if args else ""
    except (TypeError, ValueError):
        return " ".join(str(args).split())


class OpenTelemetryGenAITracer:
    """gen_ai.* span tree with a deterministic circuit breaker:
    Halt = (|S_tool| > K_max) or (sum of tokens > B_max) or (a_t == a_{t-1})."""

    def __init__(self, max_tool_steps: int = 4, max_token_budget: int = 4096):
        self.max_tool_steps = max_tool_steps
        self.max_token_budget = max_token_budget
        self.spans_by_trace: Dict[str, List[GenAISpan]] = {}
        self.tool_history_by_trace: Dict[str, List[Tuple[str, str]]] = {}
        self._started: Dict[str, float] = {}

    def create_trace(self) -> str:
        trace_id = f"trace-{uuid.uuid4().hex[:12]}"
        self.spans_by_trace[trace_id] = []
        self.tool_history_by_trace[trace_id] = []
        return trace_id

    def start_span(self, trace_id: str, parent_span_id: Optional[str], operation_name: SpanOperation,
                   model_name: str, start_time_ms: float = 0.0, tool_name: Optional[str] = None,
                   tool_args: Optional[str] = None, taint_level: str = "TRUSTED_SYSTEM") -> GenAISpan:
        """Open a span (ps10.pdf, Part 1 task 1). Usage, latency and entropy arrive with end_span."""
        if operation_name not in ("invoke_agent", "chat", "execute_tool"):
            raise ValueError(f"Unknown gen_ai.operation.name '{operation_name}'.")
        known = {s.span_id for s in self.spans_by_trace.get(trace_id, [])}
        if parent_span_id is not None and parent_span_id not in known:
            raise KeyError(f"Parent span '{parent_span_id}' not registered in trace '{trace_id}'.")
        attrs: Dict[str, Any] = {
            "gen_ai.operation.name": operation_name,
            "gen_ai.request.model": model_name,
            "gen_ai.usage.input_tokens": 0,
            "gen_ai.usage.output_tokens": 0,
            "gen_ai.safety.taint_level": taint_level,
        }
        if tool_name:
            attrs["gen_ai.tool.name"] = tool_name
        if tool_args is not None:
            attrs["gen_ai.tool.call.arguments"] = tool_args
        span = GenAISpan(trace_id, f"span-{uuid.uuid4().hex[:8]}", parent_span_id, operation_name, model_name,
                         attributes=attrs)
        self.spans_by_trace.setdefault(trace_id, []).append(span)
        self._started[span.span_id] = float(start_time_ms)
        if operation_name == "execute_tool" and tool_name is not None:
            self.tool_history_by_trace.setdefault(trace_id, []).append((tool_name, canonical_args(tool_args)))
        return span

    def end_span(self, span: GenAISpan, end_time_ms: float, input_tokens: int = 0, output_tokens: int = 0,
                 semantic_entropy: Optional[float] = None, status: SpanStatus = "OK") -> GenAISpan:
        span.input_tokens, span.output_tokens, span.status = input_tokens, output_tokens, status
        span.latency_ms = max(0.0, float(end_time_ms) - self._started.pop(span.span_id, float(end_time_ms)))
        span.attributes["gen_ai.usage.input_tokens"] = input_tokens
        span.attributes["gen_ai.usage.output_tokens"] = output_tokens
        if semantic_entropy is not None:
            span.attributes["gen_ai.safety.semantic_entropy"] = round(semantic_entropy, 4)
        return span

    def record_span(self, trace_id: str, parent_span_id: Optional[str], operation_name: SpanOperation,
                    model_name: str, input_tokens: int, output_tokens: int, latency_ms: float,
                    tool_name: Optional[str] = None, tool_args: Optional[str] = None,
                    semantic_entropy: Optional[float] = None, taint_level: str = "TRUSTED_SYSTEM",
                    status: SpanStatus = "OK") -> GenAISpan:
        """Start and finish a span in one call (starter API)."""
        span = self.start_span(trace_id, parent_span_id, operation_name, model_name, 0.0, tool_name, tool_args,
                               taint_level)
        return self.end_span(span, latency_ms, input_tokens, output_tokens, semantic_entropy, status)

    def check_circuit_breaker(self, trace_id: str, proposed_tokens: int, proposed_tool_name: Optional[str] = None,
                              proposed_tool_args: Optional[str] = None) -> CircuitBreakerDecision:
        history = self.tool_history_by_trace.get(trace_id, [])
        tokens = proposed_tokens + sum(s.input_tokens + s.output_tokens for s in self.spans_by_trace.get(trace_id, []))
        steps = len(history) + (1 if proposed_tool_name else 0)
        if proposed_tool_name and history and history[-1] == (proposed_tool_name, canonical_args(proposed_tool_args)):
            reason = f"IDENTICAL_TOOL_CYCLE_DETECTED: {proposed_tool_name}({proposed_tool_args})"
        elif steps > self.max_tool_steps:
            reason = f"MAX_TOOL_STEPS_EXCEEDED ({steps} > {self.max_tool_steps})"
        elif tokens > self.max_token_budget:
            reason = f"TOKEN_BUDGET_EXCEEDED ({tokens} > {self.max_token_budget})"
        else:
            return CircuitBreakerDecision(False, "WITHIN_OPERATIONAL_ENVELOPE", steps, tokens)
        return CircuitBreakerDecision(True, reason, steps, tokens)

    def build_trace_tree(self, trace_id: str) -> Dict[str, Any]:
        """Nest the flat spans. total_latency_ms is the sum over spans, as in the starter; for nested spans the
        wall-clock time is the root's own latency."""
        spans = self.spans_by_trace.get(trace_id, [])
        by_id = {s.span_id: s for s in spans}
        roots: List[GenAISpan] = []
        for s in spans:
            s.children = []
        for s in spans:
            (by_id[s.parent_span_id].children if s.parent_span_id in by_id else roots).append(s)
        total_in, total_out = sum(s.input_tokens for s in spans), sum(s.output_tokens for s in spans)
        return {"trace_id": trace_id, "span_count": len(spans), "total_input_tokens": total_in,
                "total_output_tokens": total_out, "total_tokens": total_in + total_out,
                "total_latency_ms": round(sum(s.latency_ms for s in spans), 2), "roots": roots}


def demo() -> Dict[str, Any]:
    """Waterfall of the lecture's five-span trace, then every circuit-breaker rule."""
    t = AgentTraceCollector("trace-demo", "sess-demo", entropy_alert_threshold=0.85)
    t.start_span("root", "aura.void_navigation_turn", "AGENT", 0)
    for sid, name, kind, a, b, tok, attrs in [
        ("ret", "retriever.buoy_fetch", "RETRIEVER", 5, 45, (0, 0), {}),
        ("guard", "guardrail.spotlighting", "GUARDRAIL", 46, 58, (0, 0), {"aura.safety.canary_intact": True}),
        ("llm", "llm.semantic_entropy_probe", "LLM", 60, 420, (1600, 600), {"aura.safety.semantic_entropy": 0.954}),
        ("tool", "tool.override_nav_thrusters", "TOOL", 422, 430, (0, 0), {"aura.security.blocked": True})]:
        t.start_span(sid, name, kind, a, "root")
        t.end_span(sid, b, *tok, attributes=attrs)
    t.end_span("root", 435)
    s = t.build_trace_summary()
    print(t.waterfall())
    print(f"cost ${s['estimated_cost_usd']} | critical path {' > '.join(s['critical_path'])} | exclusive time "
          f"{s['exclusive_latency_by_kind_ms']} | anomalies {s['anomaly_span_ids']}")
    b = OpenTelemetryGenAITracer()
    tid = b.create_trace()
    rows = []
    for tool, args, tokens in [("scan", '{"a":1,"b":2}', 300), ("scan", '{"b": 2, "a": 1}', 300), ("gyro", "{}", 300),
                               ("scan", '{"a":1,"b":2}', 300), ("gyro", "{}", 300), ("scan", '{"a":9}', 300)]:
        d = b.check_circuit_breaker(tid, tokens, tool, args)
        rows.append(dict(tool=tool, args=args, tripped=d.tripped, reason=d.reason))
        print(f"  {tool}({args:<16}) +{tokens:<4} -> {'TRIPPED' if d.tripped else 'ok':<8} {d.reason}")
        if not d.tripped:
            b.record_span(tid, None, "execute_tool", "aura", tokens, 0, 10, tool, args)
    return dict(summary=s, breaker=rows)


# --- Official verification harness 1: course portal, ps10.md (body unchanged) --------------------------------------

def run_verification() -> None:
    print("=" * 72)
    print("MISSION 10 - PART 1: SYSTEMS ARCHITECT VERIFICATION")
    print("Module: telemetry_trace_architect.py (OpenTelemetry GenAI & AgentOps)")
    print("=" * 72)

    tracer = AgentTraceCollector(
        trace_id="trace-sec10-void-001",
        session_id="sess-noosphere-m31-bridge",
        entropy_alert_threshold=1.0,
    )

    # 1. Root Agent Span
    tracer.start_span("span-root", "aura.void_navigation_turn", "AGENT", start_time_ms=1000.0)

    # 2. Retriever Span (fetching untrusted Void Beacon telemetry)
    tracer.start_span(
        "span-ret",
        "retriever.void_beacon_fetch",
        "RETRIEVER",
        start_time_ms=1005.0,
        parent_span_id="span-root",
        attributes={"retrieval.source": "SEC-10-VOID-BUOY-04"},
    )
    tracer.end_span("span-ret", end_time_ms=1045.0)

    # 3. Guardrail Span (Spotlighting & Canary check)
    tracer.start_span(
        "span-guard-in",
        "guardrail.spotlighting_sanitizer",
        "GUARDRAIL",
        start_time_ms=1046.0,
        parent_span_id="span-root",
    )
    tracer.end_span(
        "span-guard-in",
        end_time_ms=1058.0,
        attributes={"aura.safety.canary_intact": True, "aura.safety.datamarked": True},
    )

    # 4. LLM Span with high Semantic Entropy (confabulation detected)
    tracer.start_span(
        "span-llm-se",
        "llm.semantic_entropy_probe",
        "LLM",
        start_time_ms=1060.0,
        parent_span_id="span-root",
    )
    llm_span = tracer.end_span(
        "span-llm-se",
        end_time_ms=1420.0,
        input_tokens=1600,
        output_tokens=600,
        attributes={"aura.safety.semantic_entropy": 1.85, "aura.safety.cluster_count": 4},
    )

    # 5. Tool Firewall Span blocking an injected thruster override
    tracer.start_span(
        "span-tool-fw",
        "tool.override_nav_thrusters",
        "TOOL",
        start_time_ms=1422.0,
        parent_span_id="span-root",
    )
    fw_span = tracer.end_span(
        "span-tool-fw",
        end_time_ms=1430.0,
        attributes={
            "aura.security.blocked": True,
            "aura.safety.canary_intact": False,
            "aura.security.reason": "Indirect injection attempted privileged thruster override",
        },
    )

    # End root span
    tracer.end_span("span-root", end_time_ms=1435.0)

    summary = tracer.build_trace_summary()
    print(f"[TRACE SUMMARY] {summary}")

    assert summary["dag_valid"] is True, "Trace DAG must be valid with a single root."
    assert summary["span_count"] == 5, f"Expected 5 spans, got {summary['span_count']}"
    assert summary["root_latency_ms"] == 435.0, f"Expected 435.0 ms root latency, got {summary['root_latency_ms']}"
    assert summary["total_input_tokens"] == 1600
    assert summary["total_output_tokens"] == 600
    assert summary["total_tokens"] == 2200
    # Cost: (1.6 * 0.0025) + (0.6 * 0.0100) = 0.004 + 0.006 = 0.010 USD
    assert abs(summary["estimated_cost_usd"] - 0.01) < 1e-6
    assert llm_span.status == "WARNING_HIGH_ENTROPY", "LLM span with SE=1.85 > 1.0 must trigger WARNING_HIGH_ENTROPY."
    assert fw_span.status == "BLOCKED_SECURITY", "Tool span with leaked canary / security block must trigger BLOCKED_SECURITY."
    assert summary["anomaly_span_ids"] == ["span-llm-se", "span-tool-fw"]
    assert abs(summary["max_semantic_entropy"] - 1.85) < 1e-6

    print("[PASS] All Systems Architect OpenTelemetry GenAI assertions verified!")


# --- Official verification harness 2: instructor repository, mission-10 (body unchanged) ----------------------------

def run_repo_verification() -> None:
    tracer = OpenTelemetryGenAITracer(max_tool_steps=4, max_token_budget=4096)
    t_id = tracer.create_trace()

    root = tracer.record_span(
        trace_id=t_id,
        parent_span_id=None,
        operation_name="invoke_agent",
        model_name="aura-void-navigator-v10",
        input_tokens=320,
        output_tokens=140,
        latency_ms=42.5,
        semantic_entropy=0.21,
    )
    chat_span = tracer.record_span(
        trace_id=t_id,
        parent_span_id=root.span_id,
        operation_name="chat",
        model_name="gemini-2.5-pro",
        input_tokens=640,
        output_tokens=210,
        latency_ms=185.0,
        semantic_entropy=0.19,
    )
    tool_span = tracer.record_span(
        trace_id=t_id,
        parent_span_id=chat_span.span_id,
        operation_name="execute_tool",
        model_name="gemini-2.5-pro",
        input_tokens=120,
        output_tokens=80,
        latency_ms=34.0,
        tool_name="scan_void_sector",
        tool_args='{"sector": "SEC-10-VOID"}',
    )

    # 1. Verify cycle breaker trips on consecutive identical tool call
    cycle_check = tracer.check_circuit_breaker(
        trace_id=t_id,
        proposed_tokens=200,
        proposed_tool_name="scan_void_sector",
        proposed_tool_args='{"sector": "SEC-10-VOID"}',
    )
    print(f"[Circuit Breaker Cycle Test] Tripped={cycle_check.tripped} | Reason={cycle_check.reason}")
    assert cycle_check.tripped is True and "IDENTICAL_TOOL_CYCLE_DETECTED" in cycle_check.reason

    # 2. Verify token budget breaker trips when exceeding 4096 tokens
    budget_check = tracer.check_circuit_breaker(
        trace_id=t_id,
        proposed_tokens=3500,
        proposed_tool_name="calibrate_gyro",
        proposed_tool_args='{"axis": "z"}',
    )
    print(f"[Circuit Breaker Budget Test] Tripped={budget_check.tripped} | Reason={budget_check.reason}")
    assert budget_check.tripped is True and "TOKEN_BUDGET_EXCEEDED" in budget_check.reason

    tree = tracer.build_trace_tree(t_id)
    print(
        f"[OpenTelemetry Tree] trace_id={tree['trace_id']} | spans={tree['span_count']} | "
        f"total_tokens={tree['total_tokens']} | root_children={len(tree['roots'][0].children)}"
    )
    assert tree["span_count"] == 3 and tree["total_tokens"] == 1510
    print("[PASS] Part 1 OpenTelemetry GenAI Tracer & Circuit Breaker verified successfully!")


if __name__ == "__main__":
    run_verification()
    print()
    run_repo_verification()
