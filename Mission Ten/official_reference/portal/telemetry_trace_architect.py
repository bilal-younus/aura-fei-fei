"""
Mission 10 - Part 1: Systems Architect (Complete Reference & Verification Suite)
Deliverable: telemetry_trace_architect.py
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


VALID_SPAN_KINDS = {"AGENT", "LLM", "RETRIEVER", "TOOL", "GUARDRAIL"}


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
    """
    OpenTelemetry GenAI & AgentOps-compatible distributed trace collector
    for AURA Subsystem 10 (SEC-10-VOID).
    """

    def __init__(
        self,
        trace_id: str,
        session_id: str,
        model_name: str = "aura-void-navigator-70b",
        input_cost_per_1k: float = 0.0025,
        output_cost_per_1k: float = 0.0100,
        entropy_alert_threshold: float = 1.0,
    ) -> None:
        self.trace_id = trace_id
        self.session_id = session_id
        self.model_name = model_name
        self.input_cost_per_1k = input_cost_per_1k
        self.output_cost_per_1k = output_cost_per_1k
        self.entropy_alert_threshold = entropy_alert_threshold
        self.spans: Dict[str, AgentSpan] = {}
        self._span_order: List[str] = []

    def start_span(
        self,
        span_id: str,
        name: str,
        kind: str,
        start_time_ms: float,
        parent_span_id: Optional[str] = None,
        attributes: Optional[Dict[str, Any]] = None,
    ) -> AgentSpan:
        if kind not in VALID_SPAN_KINDS:
            raise ValueError(f"Invalid SpanKind '{kind}'. Expected one of {VALID_SPAN_KINDS}.")
        if parent_span_id is not None and parent_span_id not in self.spans:
            raise KeyError(f"Parent span '{parent_span_id}' not registered in trace '{self.trace_id}'.")

        merged_attrs: Dict[str, Any] = {
            "gen_ai.system": "aura.noosphere",
            "gen_ai.request.model": self.model_name,
            "session.id": self.session_id,
            "openinference.span.kind": kind,
        }
        if attributes:
            merged_attrs.update(attributes)

        span = AgentSpan(
            trace_id=self.trace_id,
            span_id=span_id,
            parent_span_id=parent_span_id,
            name=name,
            kind=kind,
            start_time_ms=float(start_time_ms),
            end_time_ms=float(start_time_ms),
            attributes=merged_attrs,
            status="OK",
        )
        self.spans[span_id] = span
        self._span_order.append(span_id)
        return span

    def end_span(
        self,
        span_id: str,
        end_time_ms: float,
        input_tokens: int = 0,
        output_tokens: int = 0,
        attributes: Optional[Dict[str, Any]] = None,
        status: Optional[str] = None,
    ) -> AgentSpan:
        if span_id not in self.spans:
            raise KeyError(f"Span '{span_id}' not found in trace '{self.trace_id}'.")

        span = self.spans[span_id]
        span.end_time_ms = float(end_time_ms)
        span.input_tokens = int(input_tokens)
        span.output_tokens = int(output_tokens)
        span.attributes["gen_ai.usage.input_tokens"] = span.input_tokens
        span.attributes["gen_ai.usage.output_tokens"] = span.output_tokens

        if attributes:
            span.attributes.update(attributes)

        if status is not None:
            span.status = status

        canary_intact = span.attributes.get("aura.safety.canary_intact", True)
        security_blocked = span.attributes.get("aura.security.blocked", False)
        semantic_entropy = float(span.attributes.get("aura.safety.semantic_entropy", 0.0))

        if canary_intact is False or security_blocked is True:
            span.status = "BLOCKED_SECURITY"
        elif semantic_entropy > self.entropy_alert_threshold:
            span.status = "WARNING_HIGH_ENTROPY"

        return span

    def _validate_dag(self) -> bool:
        if not self.spans:
            return False
        roots = [s for s in self.spans.values() if s.parent_span_id is None]
        if len(roots) != 1:
            return False
        for span in self.spans.values():
            visited = {span.span_id}
            curr = span.parent_span_id
            while curr is not None:
                if curr in visited or curr not in self.spans:
                    return False
                visited.add(curr)
                curr = self.spans[curr].parent_span_id
        return True

    def build_trace_summary(self) -> Dict[str, Any]:
        total_in = sum(s.input_tokens for s in self.spans.values())
        total_out = sum(s.output_tokens for s in self.spans.values())
        cost_usd = (
            (total_in / 1000.0) * self.input_cost_per_1k
            + (total_out / 1000.0) * self.output_cost_per_1k
        )

        latency_by_kind: Dict[str, float] = {k: 0.0 for k in VALID_SPAN_KINDS}
        anomaly_ids: List[str] = []
        max_se = 0.0
        root_latency = 0.0

        for sid in self._span_order:
            s = self.spans[sid]
            latency_by_kind[s.kind] = round(latency_by_kind[s.kind] + s.latency_ms, 4)
            if s.parent_span_id is None:
                root_latency = s.latency_ms
            if s.status in {"WARNING_HIGH_ENTROPY", "BLOCKED_SECURITY", "ERROR"}:
                anomaly_ids.append(s.span_id)
            se_val = float(s.attributes.get("aura.safety.semantic_entropy", 0.0))
            if se_val > max_se:
                max_se = se_val

        return {
            "trace_id": self.trace_id,
            "session_id": self.session_id,
            "span_count": len(self.spans),
            "dag_valid": self._validate_dag(),
            "root_latency_ms": round(root_latency, 3),
            "latency_by_kind_ms": latency_by_kind,
            "total_input_tokens": total_in,
            "total_output_tokens": total_out,
            "total_tokens": total_in + total_out,
            "estimated_cost_usd": round(cost_usd, 6),
            "max_semantic_entropy": round(max_se, 4),
            "anomaly_span_ids": anomaly_ids,
        }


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


if __name__ == "__main__":
    run_verification()
