"""
USSE Noosphere — Mission 09 (SEC-09-LMC: Large Magellanic Cloud / Tarantula Nebula)
Station Role 3: Data & Payload Specialist
Deliverable: torchtpu_hbm_indexer.py

In-HBM bfloat16 dense + ColBERT late-interaction indexer (MaxSim via torch.einsum("id,mjd->mij") with padding
masks) and an Epistemic Contradiction Resolver that supersedes the 1978 Sanduleak -69 202 catalog with SN 1987A
telemetry: W(c) = alpha * Authority(c) + (1 - alpha) * exp(-lambda (T_curr - T_pub)).
The instructor's verification harness at the bottom is unchanged:
    python torchtpu_hbm_indexer.py
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple
import math
import statistics
import time
import torch
import torch.nn.functional as F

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


def get_compute_device() -> torch.device:
    if torch_tpu_available():
        return torch.device("tpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@dataclass
class EpistemicClaim:
    doc_id: str
    entity: str
    attribute: str
    value: str
    timestamp_year: int
    authority_tier: float  # in [0.0, 1.0], e.g. 1.0 = Primary Observatory Telemetry, 0.4 = Legacy Archive


@dataclass
class ContradictionResolution:
    entity: str
    attribute: str
    winning_doc_id: str
    winning_value: str
    winning_weight: float
    superseded_claims: List[Tuple[str, str, int]]
    audit_explanation: str
    weights: Dict[str, float] = field(default_factory=dict)


def _unit_bf16(x: torch.Tensor) -> torch.Tensor:
    """L2-normalise in float32, then store in bfloat16 (normalising after the cast loses extra precision)."""
    return F.normalize(x.float(), dim=-1).to(torch.bfloat16)


def _masked_maxsim(sim: torch.Tensor, query_mask: Optional[torch.Tensor], doc_mask: Optional[torch.Tensor]) -> torch.Tensor:
    """sim: [M, Q, D_len] -> [M] float32. Padded document tokens never win the max; padded query tokens add 0."""
    sim = sim.float()
    if doc_mask is not None:
        sim = sim.masked_fill(~doc_mask[:, None, :], float("-inf"))
    best = sim.max(dim=-1).values
    best = torch.where(torch.isinf(best), torch.zeros_like(best), best)  # document with no real tokens
    if query_mask is not None:
        best = best * query_mask.to(best.dtype)
    return best.sum(dim=-1)


def colbert_maxsim_bfloat16(
    query_Interaction: torch.Tensor,
    doc_Interaction: torch.Tensor,
    query_mask: Optional[torch.Tensor] = None,
    doc_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Compute batched ColBERT Late-Interaction MaxSim scores in `torch.bfloat16`
    on TorchTPU / CUDA / CPU.

    Args:
        query_Interaction: shape `[B, Q_len, D]` (token embeddings)
        doc_Interaction:   shape `[B, D_len, D]` (token embeddings)
        query_mask / doc_mask: optional bool `[B, Q_len]` / `[B, D_len]`, True for real tokens
    Returns:
        scores: shape `[B]` in `torch.float32`

    Formula:
        MaxSim(Q, D) = sum_{i=1}^{Q_len} max_{j=1}^{D_len} (q_i^T d_j)
    """
    q = _unit_bf16(query_Interaction)
    d = _unit_bf16(doc_Interaction)
    sim = torch.einsum("bid,bjd->bij", q, d)  # [B, Q_len, D_len] on the MXU in bfloat16
    return _masked_maxsim(sim, query_mask, doc_mask)


def maxsim_one_query(q_tokens: torch.Tensor, doc_tokens: torch.Tensor, doc_mask: Optional[torch.Tensor] = None,
                     query_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """One query [Q_len, D] against M documents [M, D_len, D] without copying the query M times:
    S[m, i, j] = einsum("id,mjd->mij"), then masked max over j and sum over i -> [M] float32."""
    sim = torch.einsum("id,mjd->mij", q_tokens, doc_tokens)
    qm = None if query_mask is None else query_mask.unsqueeze(0).expand(doc_tokens.size(0), -1)
    return _masked_maxsim(sim, qm, doc_mask)


class EpistemicContradictionResolver:
    """Groups claims by (entity, attribute); when values disagree, the highest-weight claim wins."""

    def __init__(self, current_year: int = 2026, alpha: float = 0.55, decay_lambda: float = 0.04):
        self.current_year, self.alpha, self.decay_lambda = current_year, alpha, decay_lambda

    def weight(self, claim: EpistemicClaim) -> float:
        age = max(0, self.current_year - claim.timestamp_year)
        return self.alpha * claim.authority_tier + (1 - self.alpha) * math.exp(-self.decay_lambda * age)

    def resolve(self, claims: List[EpistemicClaim]) -> ContradictionResolution:
        if not claims:
            raise ValueError("no claims to resolve")
        ranked = sorted(claims, key=lambda c: (-self.weight(c), -c.timestamp_year, c.doc_id))
        win = ranked[0]
        superseded = [(c.doc_id, c.value, c.timestamp_year) for c in ranked[1:]]
        weights = {c.doc_id: round(self.weight(c), 4) for c in ranked}
        lines = [f"{win.entity} / {win.attribute}: '{win.value}' from {win.doc_id} ({win.timestamp_year}, "
                 f"W={weights[win.doc_id]:.3f}) is authoritative."]
        for doc_id, value, year in superseded:
            lines.append(f"Superseded: '{value}' from {doc_id} ({year}, W={weights[doc_id]:.3f}), kept as history.")
        return ContradictionResolution(entity=win.entity, attribute=win.attribute, winning_doc_id=win.doc_id,
                                       winning_value=win.value, winning_weight=weights[win.doc_id],
                                       superseded_claims=superseded, audit_explanation=" ".join(lines),
                                       weights=weights)

    def resolve_all(self, claims: List[EpistemicClaim]) -> List[ContradictionResolution]:
        """Resolve every (entity, attribute) group whose claims carry more than one distinct value."""
        groups: Dict[Tuple[str, str], List[EpistemicClaim]] = {}
        for c in claims:
            groups.setdefault((c.entity, c.attribute), []).append(c)
        return [self.resolve(g) for g in groups.values() if len({c.value for c in g}) > 1]


class TorchTpuHbmIndexer:
    """
    Hardware-accelerated bfloat16 Late-Interaction Indexer & Epistemic Contradiction Resolver.
    Supports optional torch.compile(backend='tpu') when running on Google Cloud TPU / Colab TPU v5e-1.

    build_index() pins padded document token tensors [M, D_len, D], their padding mask and mean-pooled dense
    vectors [M, D] on the device in bfloat16. search() runs the dense first stage over all documents, then
    ColBERT MaxSim over the top `pool` candidates.
    """

    def __init__(self, use_torch_compile: bool = False):
        self.device = get_compute_device()
        self.scorer_fn = colbert_maxsim_bfloat16
        if use_torch_compile and self.device.type == "tpu":
            self.scorer_fn = torch.compile(colbert_maxsim_bfloat16, backend="tpu")
        self.doc_ids: List[str] = []
        self.doc_tokens: Optional[torch.Tensor] = None
        self.doc_mask: Optional[torch.Tensor] = None
        self.dense: Optional[torch.Tensor] = None

    def rank_documents_maxsim(
        self,
        query_emb: torch.Tensor,
        doc_embs: torch.Tensor,
        doc_ids: List[str],
    ) -> List[Tuple[str, float]]:
        """
        Ranks N candidate documents against a query tensor on active compute device.
        query_emb: [1, Q_len, D] or [Q_len, D]
        doc_embs:  [N, D_len, D]
        """
        if query_emb.dim() == 2:
            query_emb = query_emb.unsqueeze(0)
        n_docs = doc_embs.size(0)
        q_expanded = query_emb.expand(n_docs, -1, -1).to(self.device)
        d_tensor = doc_embs.to(self.device)

        with torch.no_grad():
            scores = self.scorer_fn(q_expanded, d_tensor).cpu().tolist()

        paired = list(zip(doc_ids, [round(float(s), 4) for s in scores]))
        return sorted(paired, key=lambda x: x[1], reverse=True)

    # ------------------------------------------------------------------ in-HBM index
    def build_index(self, doc_ids: Sequence[str], token_mats: Sequence[torch.Tensor]) -> None:
        m, d = len(token_mats), token_mats[0].size(-1)
        max_len = max(t.size(0) for t in token_mats)
        tokens = torch.zeros(m, max_len, d)
        mask = torch.zeros(m, max_len, dtype=torch.bool)
        for i, t in enumerate(token_mats):
            tokens[i, : t.size(0)] = t
            mask[i, : t.size(0)] = True
        self.doc_ids = list(doc_ids)
        self.doc_tokens = _unit_bf16(tokens).masked_fill(~mask[..., None], 0).to(self.device)
        self.doc_mask = mask.to(self.device)
        pooled = (tokens * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
        self.dense = _unit_bf16(pooled).to(self.device)

    def hbm_bytes(self) -> Dict[str, int]:
        n = self.doc_tokens.numel() + self.dense.numel()
        return dict(bfloat16=2 * n, float32=4 * n)

    def search(self, query_tokens: torch.Tensor, k: int = 3, pool: int = 64) -> List[Tuple[str, float, float]]:
        """Returns [(doc_id, maxsim, dense)] for the top-k documents after reranking the dense top-`pool`."""
        q = _unit_bf16(query_tokens).to(self.device)
        q_dense = _unit_bf16(query_tokens.float().mean(0, keepdim=True)).to(self.device)
        with torch.no_grad():
            dense = (self.dense @ q_dense.T).float().squeeze(-1)
            cand = torch.topk(dense, min(pool, dense.numel())).indices
            ms = maxsim_one_query(q, self.doc_tokens[cand], self.doc_mask[cand])
            order = torch.argsort(ms, descending=True)[:k]
        dense_l, ms_l, cand_l = dense.cpu().tolist(), ms.cpu().tolist(), cand.cpu().tolist()
        return [(self.doc_ids[cand_l[i]], round(ms_l[i], 4), round(dense_l[cand_l[i]], 4)) for i in order.cpu().tolist()]

    def resolve_contradictions(
        self,
        claims: List[EpistemicClaim],
        current_year: int = 2026,
        alpha: float = 0.55,
        decay_lambda: float = 0.04,
    ) -> ContradictionResolution:
        """
        Resolve conflicting multi-hop claims about the same `(entity, attribute)` using
        Epistemic Authority Tier and exponential Temporal Recency decay:

            age = max(0, current_year - claim.timestamp_year)
            recency = exp(-decay_lambda * age)
            weight = alpha * claim.authority_tier + (1 - alpha) * recency

        Sort claims descending by `weight`, select the highest-weight claim as winner,
        record all remaining claims in `superseded_claims` as `(doc_id, value, timestamp_year)`,
        and return a `ContradictionResolution`.
        """
        return EpistemicContradictionResolver(current_year, alpha, decay_lambda).resolve(claims)


TorchTPUHBMIndexer = TorchTpuHbmIndexer


# ------------------------------------------------------------------------------ benchmark
def _sync_time(fn, repeats: int) -> Tuple[float, torch.Tensor]:
    out = fn().cpu()  # warm-up (and compile on TPU)
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn().cpu()  # .cpu() forces the device to finish, on any backend
        times.append((time.perf_counter() - t0) * 1000)
    return statistics.median(times), out


def benchmark_maxsim(device: Optional[torch.device] = None, m: int = 64, q_len: int = 32, d_len: int = 128,
                     dim: int = 128, repeats: int = 30, seed: int = 909,
                     compile_backend: Optional[str] = None) -> Dict[str, object]:
    """MaxSim of one query against M documents with ragged lengths: float32 vs bfloat16 latency and agreement."""
    device = device or get_compute_device()
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(q_len, dim, generator=g)
    docs = torch.randn(m, d_len, dim, generator=g)
    docs[: m // 4] += 0.35 * q.repeat(d_len // q_len + 1, 1)[:d_len]  # a quarter of the docs are relevant
    lengths = torch.randint(d_len // 2, d_len + 1, (m,), generator=g)
    mask = torch.arange(d_len)[None, :] < lengths[:, None]
    q32, d32 = F.normalize(q, dim=-1).to(device), F.normalize(docs, dim=-1).to(device)
    q16, d16 = q32.to(torch.bfloat16), d32.to(torch.bfloat16)
    mask = mask.to(device)
    fn = torch.compile(maxsim_one_query, backend=compile_backend) if compile_backend else maxsim_one_query
    with torch.no_grad():
        t32, s32 = _sync_time(lambda: fn(q32, d32, mask), repeats)
        t16, s16 = _sync_time(lambda: fn(q16, d16, mask), repeats)
    top10_32 = set(torch.topk(s32, 10).indices.tolist())
    top10_16 = set(torch.topk(s16, 10).indices.tolist())
    return dict(device=str(device), backend=compile_backend or "eager", m=m, q_len=q_len, d_len=d_len, dim=dim, repeats=repeats,
                float32_ms=round(t32, 3), bfloat16_ms=round(t16, 3), speedup_bf16=round(t32 / t16, 2),
                max_abs_score_diff=round(float((s32 - s16).abs().max()), 4),
                top1_agree=bool(int(s32.argmax()) == int(s16.argmax())), top10_overlap=len(top10_32 & top10_16),
                index_bytes_float32=d32.numel() * 4, index_bytes_bfloat16=d16.numel() * 2)


def padding_mask_check() -> Dict[str, float]:
    """A 2-token document whose tokens point away from the query, zero-padded to 8 tokens."""
    q = F.normalize(torch.ones(4, 16), dim=-1).to(torch.bfloat16)
    doc = torch.zeros(1, 8, 16, dtype=torch.bfloat16)
    doc[0, :2] = -q[0]
    mask = torch.zeros(1, 8, dtype=torch.bool)
    mask[0, :2] = True
    return dict(unmasked=float(maxsim_one_query(q, doc, None)[0]), masked=float(maxsim_one_query(q, doc, mask)[0]))


def to_epistemic_claims(docs) -> List[EpistemicClaim]:
    return [EpistemicClaim(d.doc_id, c.entity, c.attribute, c.value, d.year, d.authority) for d in docs for c in d.claims]


def build_archive_index(docs=None) -> TorchTpuHbmIndexer:
    from lmc_environment import HBM_ARCHIVE, embed_tokens
    docs = HBM_ARCHIVE if docs is None else docs
    indexer = TorchTpuHbmIndexer()
    indexer.build_index([d.doc_id for d in docs], [embed_tokens(d.text) for d in docs])
    return indexer


def demo():
    from lmc_environment import HBM_ARCHIVE, embed_tokens
    indexer = build_archive_index()
    hb = indexer.hbm_bytes()
    print(f"In-HBM index on {indexer.device}: {len(indexer.doc_ids)} docs, token tensor "
          f"{tuple(indexer.doc_tokens.shape)} {indexer.doc_tokens.dtype}, {hb['bfloat16']:,} bytes "
          f"(float32 would be {hb['float32']:,})")
    searches = {}
    for q in ["What is the bolometric luminosity of Wolf-Rayet star R136a1 in 30 Doradus?",
              "What is the current stellar state of Sanduleak -69 202?",
              "How far is Sector SEC-09-LMC from Sol in light-years?"]:
        hits = indexer.search(embed_tokens(q), k=3)
        searches[q] = hits
        print(f"  {q}")
        for rank, (doc_id, ms, dense) in enumerate(hits, 1):
            print(f"     #{rank} {doc_id:<20} MaxSim={ms:6.3f}  dense={dense:+.3f}")

    diff = padding_mask_check()
    print(f"Padding-mask check (short anti-aligned doc padded to 8 tokens): unmasked {diff['unmasked']:+.3f}, "
          f"masked {diff['masked']:+.3f}; padding would otherwise add a free similarity of 0 per query token")

    claims = to_epistemic_claims(HBM_ARCHIVE)
    resolver = EpistemicContradictionResolver()
    print("Contradiction resolution over the archive (alpha = 0.55, lambda = 0.04, T_curr = 2026):")
    resolutions = resolver.resolve_all(claims)
    for r in resolutions:
        print("  " + r.audit_explanation)
    bench = benchmark_maxsim()
    print(f"MaxSim benchmark on {bench['device']} (M={bench['m']}, Q={bench['q_len']}, D_len<={bench['d_len']}, "
          f"d={bench['dim']}): float32 {bench['float32_ms']} ms, bfloat16 {bench['bfloat16_ms']} ms "
          f"(x{bench['speedup_bf16']}); max |diff| {bench['max_abs_score_diff']}, top-1 agree {bench['top1_agree']}, "
          f"top-10 overlap {bench['top10_overlap']}/10; index {bench['index_bytes_bfloat16']:,} B bf16 vs "
          f"{bench['index_bytes_float32']:,} B fp32")
    return dict(searches=searches, resolutions=[r.__dict__ for r in resolutions], benchmark=bench,
                padding_check=diff, hbm_bytes=hb)


# ==============================================================================
# VERIFICATION HARNESS (DO NOT MODIFY)
# ==============================================================================
if __name__ == "__main__":
    torch.manual_seed(42)
    indexer = TorchTpuHbmIndexer(use_torch_compile=False)
    print(f"[Data Specialist] Running bfloat16 ColBERT MaxSim on device: {indexer.device}")

    q_vec = torch.randn(1, 8, 64)
    # Create 3 docs where doc_1 is strongly aligned with q_vec
    d0 = torch.randn(8, 64)
    d1 = q_vec.squeeze(0) + 0.05 * torch.randn(8, 64)
    d2 = torch.randn(8, 64)
    docs_tensor = torch.stack([d0, d1, d2], dim=0)

    ranked = indexer.rank_documents_maxsim(q_vec, docs_tensor, ["DOC_NOISE_0", "DOC_R136_TELEMETRY", "DOC_NOISE_2"])
    print("MaxSim Ranking:", ranked)
    assert ranked[0][0] == "DOC_R136_TELEMETRY"

    # Test SN 1987A vs Sanduleak -69 202 contradiction resolution
    conflicting_claims = [
        EpistemicClaim(
            doc_id="EARTH_CATALOG_1978",
            entity="Sanduleak -69 202",
            attribute="stellar_state",
            value="Intact Luminous Blue Supergiant (LMC)",
            timestamp_year=1978,
            authority_tier=0.60,
        ),
        EpistemicClaim(
            doc_id="NOOSPHERE_LMC_TELEMETRY_2026",
            entity="Sanduleak -69 202",
            attribute="stellar_state",
            value="Collapsed Core-Collapse Supernova Remnant SN 1987A with Equatorial Ring",
            timestamp_year=2026,
            authority_tier=0.98,
        ),
    ]
    res = indexer.resolve_contradictions(conflicting_claims)
    print("[Contradiction Resolver]", res.audit_explanation)
    assert res.winning_doc_id == "NOOSPHERE_LMC_TELEMETRY_2026"
    print("[PASS] Part 3 TorchTPU bfloat16 MaxSim Indexer & Contradiction Resolver verified!")
