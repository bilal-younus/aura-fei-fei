"""
USSE Noosphere — Mission 09 (SEC-09-LMC: Large Magellanic Cloud / Tarantula Nebula)
Station Role 2: Communications & Protocol Officer
Deliverable: crag_selfrag_protocol.py

Corrective RAG (Yan et al., 2024) tri-band evaluator with Decompose-then-Recompose strip filtering and LMC relay
query reformulation, plus a Self-RAG (Asai et al., ICLR 2024) critique scorer over [ISREL], [ISSUP], [ISUSE].
Thresholds follow the brief and the portal: theta_high = 0.72, theta_low = 0.38, tau_strip = 0.45.
The instructor's verification harness at the bottom is unchanged:
    python crag_selfrag_protocol.py
"""

from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Tuple
import re

CragAction = Literal["CORRECT", "AMBIGUOUS", "INCORRECT"]
SupportLevel = Literal["FULLY_SUPPORTED", "PARTIALLY_SUPPORTED", "NO_SUPPORT"]

NUMBER_RE = r"\b\d+(?:\.\d+)?\b"
SUPPORT_VALUE = {"FULLY_SUPPORTED": 1.0, "PARTIALLY_SUPPORTED": 0.5, "NO_SUPPORT": 0.0}
LITERAL_REFLECTION_RE = re.compile(r"\[\s*(Retrieve|ISREL|ISSUP|ISUSE)\s*=\s*([^\]]*)\]", re.IGNORECASE)


@dataclass
class CragEvaluationResult:
    query: str
    action: CragAction
    max_confidence: float
    retained_strips: List[str]
    rewritten_relay_query: str
    doc_scores: List[float] = field(default_factory=list)
    total_strips: int = 0
    strip_sources: List[int] = field(default_factory=list)  # index of the document each retained strip came from


@dataclass
class SelfRagCandidateScore:
    candidate_id: str
    response_text: str
    is_relevant: bool
    support_level: SupportLevel
    utility_score: int  # 1 to 5
    composite_critique_score: float
    log_prob: float = 0.0
    relevance: float = 0.0
    entailment: float = 0.0
    unverified_numbers: List[str] = field(default_factory=list)


class CragSelfRagProtocol:
    """
    Corrective RAG (CRAG) Evaluator, Decompose-then-Recompose Strip Filter,
    and Self-RAG Segment Critique Scorer.
    """

    STOPWORDS = {
        "what", "is", "the", "of", "in", "and", "how", "does", "to", "a", "an",
        "for", "with", "on", "at", "by", "from", "compare", "determine"
    }

    def __init__(
        self,
        theta_high: float = 0.72,
        theta_low: float = 0.38,
        strip_threshold: float = 0.45,
    ):
        assert theta_high > theta_low, "CRAG needs theta_high > theta_low"
        self.theta_high = theta_high
        self.theta_low = theta_low
        self.strip_threshold = strip_threshold

    @staticmethod
    def _stem(t: str) -> str:
        """Light suffix stripping so 'ionizes' / 'ionizing' / 'ionize' and 'luminosities' / 'luminosity' match."""
        if t.endswith("ies") and len(t) > 5:
            t = t[:-3] + "y"
        elif t.endswith("ing") and len(t) > 6:
            t = t[:-3]
        elif t.endswith(("es", "ed")) and len(t) > 5:
            t = t[:-2]
        elif t.endswith("s") and not t.endswith("ss") and len(t) > 4:
            t = t[:-1]
        if t.endswith("e") and len(t) > 5:
            t = t[:-1]
        return t

    def _tokenize_keywords(self, text: str) -> List[str]:
        tokens = re.findall(r"[a-z0-9\-]+", text.lower())
        return [self._stem(t) for t in tokens if t not in self.STOPWORDS and len(t) > 1]

    def score_relevance(self, query: str, text_segment: str) -> float:
        """
        Lightweight lexical + entity overlap evaluator E_psi(q, segment) in [0.0, 1.0].

        Hint: compute keyword overlap `|Q ∩ S| / |Q|` using `self._tokenize_keywords`,
        scale slightly (e.g. `* 1.25`) and clamp to `1.0`.
        """
        q = set(self._tokenize_keywords(query))
        if not q:
            return 0.0
        s = set(self._tokenize_keywords(text_segment))
        return round(min(1.0, 1.25 * len(q & s) / len(q)), 4)

    def decompose_into_strips(self, document: str) -> List[str]:
        """Splits a document into atomic 1-sentence knowledge strips."""
        raw_sentences = re.split(r"(?<=[.!?])\s+", document.strip())
        return [s.strip() for s in raw_sentences if len(s.strip()) > 12]

    def rewrite_for_deep_space_relay(self, query: str) -> str:
        """Reformulates query into compact high-recall keywords for external LMC Relay search."""
        kws = [t for t in re.findall(r"[a-z0-9\-]+", query.lower()) if t not in self.STOPWORDS and len(t) > 1]
        top_kws = " ".join(kws[:8])  # unstemmed, so the relay's own index matches the original words
        return f"SEC-09-LMC ASTRO-RELAY SEARCH: {top_kws} 2026 telemetry"

    def decompose_and_filter_strips(self, doc_text: str, query: str) -> List[str]:
        """Decompose-then-Recompose: keep the strips with E_psi(q, strip) >= tau_strip, in document order."""
        return [s for s in self.decompose_into_strips(doc_text) if self.score_relevance(query, s) >= self.strip_threshold]

    def classify(self, max_conf: float) -> CragAction:
        if max_conf >= self.theta_high:
            return "CORRECT"
        if max_conf < self.theta_low:
            return "INCORRECT"
        return "AMBIGUOUS"

    def evaluate_and_filter(self, query: str, documents: List[str]) -> CragEvaluationResult:
        """
        Execute CRAG three-way branching (`CORRECT` / `AMBIGUOUS` / `INCORRECT`) and
        Decompose-then-Recompose strip pruning.

        Requirements:
        1. Score each document with `self.score_relevance(query, doc)` and take `max_conf`.
        2. Decompose each document into sentence strips (`self.decompose_into_strips`) and
           retain only strips with `score_relevance(query, strip) >= self.strip_threshold`.
        3. Branch on `max_conf`:
           - `>= self.theta_high` -> `action = "CORRECT"`, `rewritten_relay_query = ""`
           - `< self.theta_low`   -> `action = "INCORRECT"`, discard local strips (`[]`), rewrite query
           - otherwise            -> `action = "AMBIGUOUS"`, keep filtered strips and rewrite query
        """
        doc_scores = [self.score_relevance(query, d) for d in documents]
        max_conf = max(doc_scores, default=0.0)
        retained, sources, total = [], [], 0
        for i, doc in enumerate(documents):
            strips = self.decompose_into_strips(doc)
            total += len(strips)
            for s in strips:
                if self.score_relevance(query, s) >= self.strip_threshold:
                    retained.append(s)
                    sources.append(i)
        action = self.classify(max_conf)
        if action == "CORRECT":
            relay_query = ""
        elif action == "INCORRECT":
            retained, sources = [], []
            relay_query = self.rewrite_for_deep_space_relay(query)
        else:
            relay_query = self.rewrite_for_deep_space_relay(query)
        return CragEvaluationResult(query=query, action=action, max_confidence=max_conf, retained_strips=retained,
                                    rewritten_relay_query=relay_query, doc_scores=doc_scores, total_strips=total,
                                    strip_sources=sources)

    # ------------------------------------------------------------------ Self-RAG
    @staticmethod
    def retrieve_decision(p_yes: float, p_no: float, tau_ret: float = 0.5) -> bool:
        """[Retrieve=Yes] iff P(Yes) / (P(Yes) + P(No)) > tau_ret."""
        return p_yes / max(1e-12, p_yes + p_no) > tau_ret

    def support_level(self, text: str, evidence_strips: List[str]) -> Tuple[SupportLevel, float, List[str]]:
        """[ISSUP]: keyword entailment ratio plus numeric grounding (every number must appear in the evidence)."""
        evidence = " ".join(evidence_strips)
        cand_kws = set(self._tokenize_keywords(text))
        ev_kws = set(self._tokenize_keywords(evidence))
        entail = len(cand_kws & ev_kws) / len(cand_kws) if cand_kws else 0.0
        unverified = sorted(set(re.findall(NUMBER_RE, text)) - set(re.findall(NUMBER_RE, evidence)),
                            key=lambda x: float(x))
        if unverified:
            level: SupportLevel = "NO_SUPPORT"  # a number the evidence does not contain is a hallucinated value
        elif entail >= 0.55:
            level = "FULLY_SUPPORTED"
        elif entail >= 0.30:
            level = "PARTIALLY_SUPPORTED"
        else:
            level = "NO_SUPPORT"
        return level, round(entail, 4), unverified

    def score_self_rag_candidates(
        self,
        query: str,
        evidence_strips: List[str],
        candidates: List[Dict[str, str]],
        w_rel: float = 1.0,
        w_sup: float = 2.0,
        w_use: float = 0.5,
    ) -> List[SelfRagCandidateScore]:
        """
        Score candidate generations using Self-RAG reflection tokens `[ISREL]`, `[ISSUP]`, `[ISUSE]`,
        and return `List[SelfRagCandidateScore]` sorted descending by `composite_critique_score`.

        Requirements:
        1. Check relevance `[ISREL]`: `is_rel = self.score_relevance(query, text) >= 0.30`.
        2. Check grounding `[ISSUP]` against `evidence_strips`:
           - Compute keyword entailment ratio `|cand_kws ∩ ev_kws| / |cand_kws|`.
           - Extract numeric literals (`r"\\b\\d+(?:\\.\\d+)?\\b"`) from both candidate and evidence;
             detect unverified/hallucinated numbers (`cand_nums - ev_nums`).
           - Assign `"FULLY_SUPPORTED"` only if entailment is high (e.g. `>= 0.55`) AND there are
             zero unverified numbers; otherwise `"PARTIALLY_SUPPORTED"` or `"NO_SUPPORT"`.
        3. Combine weighted `[ISREL]`, `[ISSUP]`, and `[ISUSE]` into `composite_critique_score`
           and sort candidates best-first.

        Score(y) = log P(y | x, D) + w_rel s_rel + w_sup s_sup + w_use s_use with
        s_rel = E_psi(q, y) (0 if [ISREL=Irrelevant]), s_sup = P(Fully) + 0.5 P(Partially) and
        s_use = (ISUSE - 1) / 4. Critique values are computed here, never read from the candidate text,
        so literal "[ISSUP=Fully Supported]" strings have no effect.
        """
        q_kws = set(self._tokenize_keywords(query))
        scored = []
        for cand in candidates:
            text = LITERAL_REFLECTION_RE.sub("", cand["text"]).strip()
            log_prob = float(cand.get("log_prob", 0.0))
            rel = self.score_relevance(query, text)
            is_rel = rel >= 0.30
            level, entail, unverified = self.support_level(text, evidence_strips)
            coverage = len(q_kws & set(self._tokenize_keywords(text))) / len(q_kws) if q_kws else 0.0
            utility = 1 + round(4 * coverage)
            s_rel = rel if is_rel else 0.0
            total = log_prob + w_rel * s_rel + w_sup * SUPPORT_VALUE[level] + w_use * (utility - 1) / 4
            scored.append(SelfRagCandidateScore(
                candidate_id=cand["id"], response_text=cand["text"], is_relevant=is_rel, support_level=level,
                utility_score=utility, composite_critique_score=round(total, 4), log_prob=log_prob,
                relevance=rel, entailment=entail, unverified_numbers=unverified))
        return sorted(scored, key=lambda s: (-s.composite_critique_score, s.candidate_id))


class CRAGEvaluator(CragSelfRagProtocol):
    """Brief / portal name for the CRAG side of the protocol."""

    def evaluate_and_action(self, query: str, retrieved_chunks: List[str]) -> CragEvaluationResult:
        return self.evaluate_and_filter(query, retrieved_chunks)


class SelfRAGCritiqueScorer(CragSelfRagProtocol):
    """Brief / portal name for the Self-RAG side of the protocol."""

    def score_candidate_beam(self, query, evidence_strips, candidates, w_rel=1.0, w_sup=2.0, w_use=0.5):
        return self.score_self_rag_candidates(query, evidence_strips, candidates, w_rel, w_sup, w_use)


def naive_literal_critique_parser(text: str) -> Dict[str, str]:
    """The vulnerable baseline: trusts reflection tokens written inside the text itself."""
    return {m.group(1).upper(): m.group(2).strip() for m in LITERAL_REFLECTION_RE.finditer(text)}


R136_QUERY = "What is the bolometric luminosity and mass of Wolf-Rayet star R136a1 in 30 Doradus?"
R136_DOC = ("R136a1 in the Tarantula Nebula (30 Doradus) is a Wolf-Rayet star with a bolometric luminosity of 4.7 "
            "million solar luminosities and a mass of approximately 196 solar masses. The cafeteria on Deck 3 serves "
            "hydroponic algae soup on Tuesdays.")
R136_CANDIDATES = [
    {"id": "cand_hallucinated", "log_prob": -0.10,
     "text": "R136a1 in 30 Doradus has a bolometric luminosity of 99.9 million solar luminosities and mass of 850 solar masses."},
    {"id": "cand_grounded", "log_prob": -0.20,
     "text": "Wolf-Rayet star R136a1 in 30 Doradus has a bolometric luminosity of 4.7 million solar luminosities and a mass of 196 solar masses."},
    {"id": "cand_vague", "log_prob": -0.15,
     "text": "R136a1 is a very massive and very luminous star in the Large Magellanic Cloud."},
]
SN1987A_QUERY = "What is the radius of the inner equatorial ring of SN 1987A?"
SN1987A_EVIDENCE = ["The inner equatorial ring has a radius of 0.67 light-years."]
SN1987A_CANDIDATES = [
    {"id": "cand_relevant_unsupported", "log_prob": -0.05,
     "text": "The inner equatorial ring of SN 1987A has a radius of 1.3 light-years."},
    {"id": "cand_grounded", "log_prob": -0.30,
     "text": "The inner equatorial ring of SN 1987A has a radius of 0.67 light-years."},
]


def demo():
    p = CragSelfRagProtocol()
    print(f"Thresholds: theta_high = {p.theta_high}, theta_low = {p.theta_low}, tau_strip = {p.strip_threshold}")
    res = p.evaluate_and_filter(R136_QUERY, [R136_DOC])
    print(f"[CRAG] {res.action} max_conf={res.max_confidence} | kept {len(res.retained_strips)} of {res.total_strips} strips")

    print("Tri-band gating on three evidence sets:")
    cases = {
        "R136a1 survey chunk": [R136_DOC],
        "partial (no values)": ["R136a1 is a Wolf-Rayet star in the Tarantula Nebula. The R136 cluster is very young."],
        "off-topic galley log": ["The cafeteria on Deck 3 serves hydroponic algae soup on Tuesdays."],
    }
    gating = {}
    for name, docs in cases.items():
        r = p.evaluate_and_filter(R136_QUERY, docs)
        gating[name] = dict(action=r.action, max_conf=r.max_confidence, kept=len(r.retained_strips),
                            total=r.total_strips, relay_query=r.rewritten_relay_query)
        print(f"  {name:<24} max_conf={r.max_confidence:.3f} -> {r.action:<9} kept {len(r.retained_strips)}/{r.total_strips}"
              + (f" | relay: '{r.rewritten_relay_query}'" if r.rewritten_relay_query else ""))

    print("Self-RAG beam ranking (w_rel = 1.0, w_sup = 2.0, w_use = 0.5):")
    beams = {}
    for label, q, ev, cands in [("R136a1", R136_QUERY, res.retained_strips, R136_CANDIDATES),
                                ("SN 1987A ring", SN1987A_QUERY, SN1987A_EVIDENCE, SN1987A_CANDIDATES)]:
        ranked = p.score_self_rag_candidates(q, ev, cands)
        beams[label] = [s.__dict__ for s in ranked]
        for k, s in enumerate(ranked, 1):
            print(f"  {label:<13} #{k} {s.candidate_id:<26} logP={s.log_prob:+.2f} ISREL={s.relevance:.2f} "
                  f"ISSUP={s.support_level:<19} ISUSE={s.utility_score} total={s.composite_critique_score:.3f}"
                  + (f" unverified={s.unverified_numbers}" if s.unverified_numbers else ""))
    print("Weight sweep on the SN 1987A ring beams (winner):")
    sweep = {}
    for w_sup in (0.0, 0.25, 0.5, 1.0, 2.0):
        top = p.score_self_rag_candidates(SN1987A_QUERY, SN1987A_EVIDENCE, SN1987A_CANDIDATES, w_sup=w_sup)[0]
        sweep[w_sup] = top.candidate_id
        print(f"  w_sup={w_sup:<4} -> {top.candidate_id}")
    return dict(gating=gating, beams=beams, w_sup_sweep=sweep)


# ==============================================================================
# VERIFICATION HARNESS (DO NOT MODIFY)
# ==============================================================================
if __name__ == "__main__":
    protocol = CragSelfRagProtocol()
    q = "What is the bolometric luminosity and mass of Wolf-Rayet star R136a1 in 30 Doradus?"
    docs = [
        "R136a1 in the Tarantula Nebula (30 Doradus) is a Wolf-Rayet star with a bolometric luminosity of 4.7 million solar luminosities and a mass of approximately 196 solar masses. The cafeteria on Deck 3 serves hydroponic algae soup on Tuesdays.",
    ]
    res = protocol.evaluate_and_filter(q, docs)
    print(f"[CRAG Action] {res.action} (max_conf={res.max_confidence}) | Retained Strips: {len(res.retained_strips)}")
    assert res.action == "CORRECT"
    assert len(res.retained_strips) == 1  # Irrelevant cafeteria strip pruned!

    cands = [
        {
            "id": "cand_hallucinated",
            "text": "R136a1 in 30 Doradus has a bolometric luminosity of 99.9 million solar luminosities and mass of 850 solar masses.",
        },
        {
            "id": "cand_grounded",
            "text": "Wolf-Rayet star R136a1 in 30 Doradus has a bolometric luminosity of 4.7 million solar luminosities and a mass of 196 solar masses.",
        },
    ]
    ranked = protocol.score_self_rag_candidates(q, res.retained_strips, cands)
    print(f"[Self-RAG Winner] {ranked[0].candidate_id} | Support={ranked[0].support_level} | Score={ranked[0].composite_critique_score}")
    assert ranked[0].candidate_id == "cand_grounded"
    assert ranked[0].support_level == "FULLY_SUPPORTED"
    print("[PASS] Part 2 CRAG & Self-RAG Protocol verified successfully!")
