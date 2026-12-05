"""
USSE Noosphere — Mission 09 (SEC-09-LMC: Large Magellanic Cloud / Tarantula Nebula)
Station Role 1: Systems Architect
Deliverable: adaptive_rag_tpu_router.py

Adaptive RAG complexity router (Jeong et al., NAACL 2024) with a torch_tpu -> cuda -> cpu device probe,
multi-hop query decomposition and a hardware-aware TTFT / token budget against a static multi-hop baseline.
The instructor's verification harness at the bottom is unchanged:
    python adaptive_rag_tpu_router.py
"""

from dataclasses import dataclass
from typing import Dict, List, Literal
import re
import torch

from lmc_environment import (BASE_DECODE_MS, CHUNK_TOKENS, CRAG_EVAL_MS, PREFILL_MS_PER_1K, RETRIEVAL_MS, TOP_K,
                             count_tokens)

# Optional TorchTPU import (available on Google Colab TPU v5e-1 / Kaggle / Cloud TPU VMs)
try:
    import torch_tpu  # type: ignore
    HAS_TORCHTPU = True
except ImportError:
    HAS_TORCHTPU = False


def torch_tpu_available() -> bool:
    """True when torch_tpu has registered an active 'tpu' accelerator.

    The starter called torch.tpu.is_available(); torch_tpu 0.2.0 (Colab, December 2026) refuses that call from user
    code ("internal to TorchTPU ... Use torch.accelerator.is_available() instead"), so we ask torch.accelerator.
    Older PyTorch builds without torch.accelerator simply report no TPU.
    """
    if not HAS_TORCHTPU:
        return False
    acc = getattr(torch, "accelerator", None)
    try:
        if acc is not None and acc.is_available():
            current = acc.current_accelerator()
            return current is not None and current.type == "tpu"
    except Exception:
        return False
    return False

RouteType = Literal["NO_RETRIEVAL", "SINGLE_STEP_RAG", "MULTI_HOP_AGENT"]

# The starter's route literals and the portal's names for the same three routes.
ROUTE_LETTER = {"NO_RETRIEVAL": "A", "SINGLE_STEP_RAG": "B", "MULTI_HOP_AGENT": "C"}
PORTAL_ROUTE_NAME = {"NO_RETRIEVAL": "Route A NO_RETRIEVAL", "SINGLE_STEP_RAG": "Route B SINGLE_HOP_RAG",
                     "MULTI_HOP_AGENT": "Route C MULTI_HOP_AGENTIC"}


@dataclass
class HardwareTelemetry:
    device_type: str
    device_name: str
    dtype: str
    is_tpu_native: bool
    torch_compile_backend: str


@dataclass
class RoutingDecision:
    query: str
    route: RouteType
    complexity_score: float
    planned_hops: int
    sub_queries: List[str]
    estimated_ttft_ms: float
    estimated_token_cost: int
    rationale: str
    device: str = "cpu"
    rerank_pool: int = 0


def get_compute_device() -> torch.device:
    """
    Detects Open-Source TorchTPU ('tpu') first, then 'cuda', then 'cpu'.
    Ensures identical execution across Colab Free TPU v5e-1 and local laptops.
    """
    if torch_tpu_available():
        return torch.device("tpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def get_hardware_telemetry() -> HardwareTelemetry:
    """Returns diagnostic telemetry for AURA Subsystem 09 hardware status."""
    dev = get_compute_device()
    if dev.type == "tpu":
        return HardwareTelemetry(
            device_type="tpu",
            device_name="Google Cloud TPU (torch_tpu OpenXLA/Pallas)",
            dtype="torch.bfloat16",
            is_tpu_native=True,
            torch_compile_backend="tpu",
        )
    elif dev.type == "cuda":
        return HardwareTelemetry(
            device_type="cuda",
            device_name=torch.cuda.get_device_name(0),
            dtype="torch.bfloat16",
            is_tpu_native=False,
            torch_compile_backend="inductor",
        )
    return HardwareTelemetry(
        device_type="cpu",
        device_name="Host CPU (bfloat16 Emulation Fallback)",
        dtype="torch.bfloat16",
        is_tpu_native=False,
        torch_compile_backend="eager",
    )


class AdaptiveRagTpuRouter:
    """
    Adaptive RAG Query Complexity Classifier & Execution Topology Router (Jeong et al., 2024).

    score(q) = entity term + multi-hop term + clause term + temporal term, clipped to [0, 1]:
      entity term   0.25 + 0.10 (min(e, 3) - 1)  if e >= 1 domain entities, else 0
      multi-hop     0.40 for one multi-hop indicator, 0.50 for two or more
      clauses       0.30 (min(c, 3) - 1) for c clauses split on relational connectors
      temporal      0.15 if the query asks for the current / latest state
    Route A if score < tau_param (0.25), Route C if score >= tau_agent (0.70), Route B otherwise.
    """

    MULTI_HOP_INDICATORS = (
        "compare", "contrast", "difference between", "correlate", "both",
        "how does", "impact of", "versus", "vs", "across", "reconcile",
        "before and after", "pre-collapse", "multi-hop", "and determine"
    )
    DOMAIN_ENTITY_INDICATORS = (
        "r136", "sn 1987a", "1987a", "30 doradus", "tarantula", "sanduleak",
        "sec-09-lmc", "lmc", "magellanic", "wolf-rayet", "bfloat16", "torchtpu",
        "aura", "noosphere", "neutrino", "ring"
    )
    TEMPORAL_INDICATORS = ("current", "currently", "latest", "today", "now", "still", "real-time")
    CLAUSE_CONNECTORS = (r"\band determine\b", r"\band compare\b", r"\bwhile\b", r"\bversus\b", r"\bvs\.?(?=\s)",
                         r"\bas well as\b", r"\band how\b", r"\bagainst\b")
    TAU_PARAM = 0.25
    TAU_AGENT = 0.70
    RERANK_POOL = {"tpu": 64, "cuda": 64, "cpu": 16}  # ColBERT candidate pool M, tightened on CPU

    def __init__(self, max_hops: int = 3, device_type: str = ""):
        self.max_hops = max_hops
        self.device = get_compute_device()
        dev = device_type or self.device.type
        self.device_type = dev if dev in RETRIEVAL_MS else "cpu"

    # ------------------------------------------------------------------ features
    @staticmethod
    def _count(indicators, text: str, whole_word: bool) -> List[str]:
        hits = []
        for ind in indicators:
            pattern = r"(?<![\w-])" + re.escape(ind) + (r"(?![\w-])" if whole_word else "")
            if re.search(pattern, text):
                hits.append(ind)
        return hits

    def _primary_clauses(self, query: str) -> List[str]:
        parts = re.split("|".join(self.CLAUSE_CONNECTORS), query, flags=re.IGNORECASE)
        return [p.strip(" ,?.;") for p in parts if len(p.strip(" ,?.;")) > 8]

    def features(self, query: str) -> Dict[str, object]:
        q = query.lower()
        multi = self._count(self.MULTI_HOP_INDICATORS, q, whole_word=True)
        entities = self._count(self.DOMAIN_ENTITY_INDICATORS, q, whole_word=False)
        temporal = self._count(self.TEMPORAL_INDICATORS, q, whole_word=True)
        clauses = len(self._primary_clauses(query)) or 1
        return dict(multi_hits=multi, entity_hits=entities, temporal_hits=temporal, clause_count=clauses)

    def complexity_score(self, query: str) -> float:
        f = self.features(query)
        e, m, c = len(f["entity_hits"]), len(f["multi_hits"]), f["clause_count"]
        score = (0.25 + 0.10 * (min(e, 3) - 1) if e else 0.0) + (0.0 if m == 0 else 0.40 if m == 1 else 0.50)
        score += 0.30 * (min(c, 3) - 1) + (0.15 if f["temporal_hits"] else 0.0)
        return round(min(1.0, max(0.0, score)), 2)

    # ------------------------------------------------------------------ decomposition
    def decompose_multi_hop_query(self, query: str) -> List[str]:
        """
        Split a compositional multi-hop query into bounded atomic sub-queries (<= self.max_hops).

        Hints:
        1. Split on relational/conjunctive connectors such as `and determine`, `and compare`,
           `while`, `versus`, `vs.`, `as well as`, `and how` (case-insensitive).
        2. Strip whitespace and trailing punctuation (` ,?.`), keeping clauses longer than 8 chars.
        3. If <= 1 clause is produced, try a fallback split on `\\band\\b`.
        4. Cap the result at `self.max_hops`; if no split applies, return `[query]`.
        """
        clauses = self._primary_clauses(query)
        if len(clauses) <= 1:
            parts = re.split(r"\band\b", query, flags=re.IGNORECASE)
            clauses = [p.strip(" ,?.;") for p in parts if len(p.strip(" ,?.;")) > 8]
        if len(clauses) <= 1:
            return [query]
        return clauses[: self.max_hops]

    # ------------------------------------------------------------------ latency / token budget
    def estimate_budget(self, query: str, hops: int) -> Dict[str, float]:
        """Modelled TTFT and prompt tokens for `hops` retrieval passes of TOP_K raw chunks on this device."""
        dev = self.device_type
        prompt_tokens = count_tokens(query) + hops * TOP_K * CHUNK_TOKENS
        ttft = BASE_DECODE_MS + hops * (RETRIEVAL_MS[dev] + CRAG_EVAL_MS) + prompt_tokens / 1000 * PREFILL_MS_PER_1K[dev]
        return dict(ttft_ms=round(ttft, 1), tokens=int(prompt_tokens + 64))

    def static_baseline(self, query: str) -> Dict[str, float]:
        """A static multi-hop pipeline always runs max_hops retrieval passes, whatever the query."""
        return self.estimate_budget(query, self.max_hops)

    def route_query(self, query: str) -> RoutingDecision:
        """
        Classify `query` into one of `"NO_RETRIEVAL"`, `"SINGLE_STEP_RAG"`, or `"MULTI_HOP_AGENT"`,
        and return a populated `RoutingDecision`.

        Requirements:
        1. Count matches against `self.MULTI_HOP_INDICATORS` (`multi_hits`) and
           `self.DOMAIN_ENTITY_INDICATORS` (`entity_hits`), plus decomposed clause count.
        2. Compute a bounded `complexity_score` in `[0.0, 1.0]`.
        3. Route selection logic:
           - `"MULTI_HOP_AGENT"`: when `multi_hits >= 1` and (`entity_hits >= 2` or `clause_count >= 2`),
             with `planned_hops` in `[2, self.max_hops]` and decomposed `sub_queries`.
           - `"SINGLE_STEP_RAG"`: when `entity_hits >= 1` (or long domain question), `planned_hops = 1`.
           - `"NO_RETRIEVAL"`: self-contained parametric/math queries, `planned_hops = 0`, `sub_queries = []`.
        4. Estimate TTFT (`estimated_ttft_ms`, scaled by TPU vs. CPU/GPU) and `estimated_token_cost`.
        """
        f = self.features(query)
        score = self.complexity_score(query)
        if score >= self.TAU_AGENT:
            route: RouteType = "MULTI_HOP_AGENT"
            sub_queries = self.decompose_multi_hop_query(query)
            hops = min(self.max_hops, max(2, len(sub_queries)))
        elif score >= self.TAU_PARAM:
            route, sub_queries, hops = "SINGLE_STEP_RAG", [query], 1
        else:
            route, sub_queries, hops = "NO_RETRIEVAL", [], 0
        budget = self.estimate_budget(query, hops)
        rationale = (f"score={score:.2f} (entities={f['entity_hits']}, multi-hop={f['multi_hits']}, "
                     f"clauses={f['clause_count']}, temporal={f['temporal_hits']}); "
                     f"tau_param={self.TAU_PARAM}, tau_agent={self.TAU_AGENT} -> {PORTAL_ROUTE_NAME[route]}")
        return RoutingDecision(query=query, route=route, complexity_score=score, planned_hops=hops,
                               sub_queries=sub_queries, estimated_ttft_ms=budget["ttft_ms"],
                               estimated_token_cost=budget["tokens"], rationale=rationale,
                               device=self.device_type, rerank_pool=self.RERANK_POOL[self.device_type])

    # Names used by the brief and the portal.
    decompose_multihop_query = decompose_multi_hop_query


AdaptiveRAGRouter = AdaptiveRagTpuRouter


def routing_benchmark(queries, device_types=("tpu", "cpu"), max_hops: int = 3) -> Dict[str, dict]:
    """Route every query per device and compare TTFT / tokens with the static max-hop baseline."""
    out = {}
    for dev in device_types:
        router = AdaptiveRagTpuRouter(max_hops=max_hops, device_type=dev)
        rows = []
        for q in queries:
            d = router.route_query(q)
            base = router.static_baseline(q)
            rows.append(dict(query=q, route=ROUTE_LETTER[d.route], score=d.complexity_score, hops=d.planned_hops,
                             sub_queries=d.sub_queries, ttft_ms=d.estimated_ttft_ms, tokens=d.estimated_token_cost,
                             static_ttft_ms=base["ttft_ms"], static_tokens=base["tokens"]))
        tt, st = sum(r["ttft_ms"] for r in rows), sum(r["static_ttft_ms"] for r in rows)
        tk, sk = sum(r["tokens"] for r in rows), sum(r["static_tokens"] for r in rows)
        out[dev] = dict(rows=rows, ttft_saving_pct=round(100 * (1 - tt / st), 1),
                        token_saving_pct=round(100 * (1 - tk / sk), 1), rerank_pool=router.RERANK_POOL[dev])
    return out


def demo():
    from lmc_environment import QUERY_SET
    router = AdaptiveRagTpuRouter(max_hops=3)
    print(f"Thresholds: tau_param = {router.TAU_PARAM}, tau_agent = {router.TAU_AGENT}; max_hops = {router.max_hops}")
    correct = 0
    for lq in QUERY_SET:
        d = router.route_query(lq.query)
        correct += ROUTE_LETTER[d.route] == lq.silver_route
        print(f"  [{ROUTE_LETTER[d.route]} | silver {lq.silver_route}] score={d.complexity_score:.2f} hops={d.planned_hops} "
              f"{lq.query[:70]}")
        if d.route == "MULTI_HOP_AGENT":
            for k, sq in enumerate(d.sub_queries, 1):
                print(f"        sub-query {k}: {sq}")
    print(f"Route agreement with silver labels: {correct}/{len(QUERY_SET)}")
    bench = routing_benchmark([q.query for q in QUERY_SET])
    for dev, b in bench.items():
        print(f"Budget on {dev.upper()} (pool M={b['rerank_pool']}): TTFT saving vs static 3-hop = "
              f"{b['ttft_saving_pct']}%, token saving = {b['token_saving_pct']}%")
        for r in bench[dev]["rows"][:1] + bench[dev]["rows"][3:4] + bench[dev]["rows"][8:9]:
            print(f"    Route {r['route']}: {r['ttft_ms']} ms / {r['tokens']} tok  (static {r['static_ttft_ms']} ms / "
                  f"{r['static_tokens']} tok)")
    return bench


# ==============================================================================
# VERIFICATION HARNESS (DO NOT MODIFY)
# ==============================================================================
if __name__ == "__main__":
    hw = get_hardware_telemetry()
    print(f"[Architect Hardware Check] Device={hw.device_type} ({hw.device_name}) | Backend={hw.torch_compile_backend}")

    router = AdaptiveRagTpuRouter(max_hops=3)
    test_queries = [
        "What is the speed of light c in km/s?",
        "What is the bolometric luminosity of Wolf-Rayet star R136a1 in 30 Doradus?",
        "Compare the pre-collapse progenitor Sanduleak -69 202 with SN 1987A ring kinematics and determine how R136 UV flux ionizes the surrounding LMC filaments.",
    ]
    expected_routes: List[RouteType] = ["NO_RETRIEVAL", "SINGLE_STEP_RAG", "MULTI_HOP_AGENT"]

    for q, exp in zip(test_queries, expected_routes):
        dec = router.route_query(q)
        print(f"Query: {q[:68]}...")
        print(f" -> Route: {dec.route} (score={dec.complexity_score}, hops={dec.planned_hops}, TTFT={dec.estimated_ttft_ms}ms)")
        assert dec.route == exp, f"Expected {exp}, got {dec.route}"

    print("[PASS] Part 1 Adaptive RAG TorchTPU Router verified successfully!")
