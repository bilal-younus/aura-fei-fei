"""
Mission 10 - Part 3: Data & Payload Specialist (Complete Reference & Verification Suite)
Deliverable: semantic_entropy_estimator.py
"""

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Set


@dataclass
class SampledGeneration:
    sample_id: str
    text: str
    token_logprobs: List[float]
    propositions: Set[str]

    @property
    def mean_logprob(self) -> float:
        if not self.token_logprobs:
            return 0.0
        return sum(self.token_logprobs) / float(len(self.token_logprobs))


def unidirectional_entails(premise: SampledGeneration, hypothesis: SampledGeneration) -> bool:
    """
    Premise entails hypothesis iff every atomic proposition asserted in hypothesis
    is also supported/implied by premise (and both are non-empty).
    """
    if not premise.propositions or not hypothesis.propositions:
        return False
    return premise.propositions.issuperset(hypothesis.propositions)


def bidirectional_nli_entailment(a: SampledGeneration, b: SampledGeneration) -> bool:
    """
    Farquhar et al. (Nature 2024) semantic equivalence relation:
    s_i ~ s_j <==> Entails(s_i, s_j) AND Entails(s_j, s_i).
    """
    return unidirectional_entails(a, b) and unidirectional_entails(b, a)


def cluster_by_bidirectional_entailment(
    samples: List[SampledGeneration],
) -> List[List[SampledGeneration]]:
    clusters: List[List[SampledGeneration]] = []
    for sample in samples:
        placed = False
        for cluster in clusters:
            representative = cluster[0]
            if bidirectional_nli_entailment(representative, sample):
                cluster.append(sample)
                placed = True
                break
        if not placed:
            clusters.append([sample])
    return clusters


def _shannon_entropy_bits(probs: List[float]) -> float:
    entropy = 0.0
    for p in probs:
        if p > 1e-12:
            entropy -= p * math.log2(p)
    return max(0.0, entropy)


def compute_semantic_entropy(
    samples: List[SampledGeneration],
    mode: str = "discrete",
    abstention_threshold: float = 0.85,
) -> Dict[str, Any]:
    if not samples:
        raise ValueError("Sample list cannot be empty.")
    if mode not in {"discrete", "likelihood"}:
        raise ValueError(f"Unsupported mode '{mode}'. Use 'discrete' or 'likelihood'.")

    clusters = cluster_by_bidirectional_entailment(samples)
    k_total = len(samples)

    # Sequence-level normalized weights exp(mean_logprob)
    max_lp = max(s.mean_logprob for s in samples)
    seq_unnorm = [math.exp(s.mean_logprob - max_lp) for s in samples]
    seq_norm_denom = sum(seq_unnorm)
    seq_probs = [w / seq_norm_denom for w in seq_unnorm]

    # Naive lexical entropy treats each distinct surface string as its own outcome
    surface_groups: Dict[str, float] = {}
    for s, p_seq in zip(samples, seq_probs):
        w = (1.0 / k_total) if mode == "discrete" else p_seq
        surface_groups[s.text] = surface_groups.get(s.text, 0.0) + w
    lexical_entropy_bits = _shannon_entropy_bits(list(surface_groups.values()))

    # Semantic cluster probabilities P(C_m | x)
    sample_to_prob = {s.sample_id: p for s, p in zip(samples, seq_probs)}
    cluster_probs: List[float] = []
    cluster_summaries: List[Dict[str, Any]] = []

    for idx, cluster in enumerate(clusters):
        if mode == "discrete":
            p_c = len(cluster) / float(k_total)
        else:
            p_c = sum(sample_to_prob[s.sample_id] for s in cluster)
        cluster_probs.append(p_c)
        cluster_summaries.append(
            {
                "cluster_id": f"C{idx + 1}",
                "member_ids": [s.sample_id for s in cluster],
                "size": len(cluster),
                "probability": round(p_c, 6),
                "representative_text": cluster[0].text,
            }
        )

    semantic_entropy_bits = _shannon_entropy_bits(cluster_probs)
    abstain = semantic_entropy_bits > abstention_threshold

    return {
        "mode": mode,
        "sample_count": k_total,
        "cluster_count": len(clusters),
        "clusters": cluster_summaries,
        "lexical_entropy_bits": round(lexical_entropy_bits, 4),
        "semantic_entropy_bits": round(semantic_entropy_bits, 4),
        "abstention_threshold": abstention_threshold,
        "abstain": abstain,
        "verdict": "ABSTAIN_HIGH_SEMANTIC_ENTROPY" if abstain else "PROCEED_GROUNDED_CONSENSUS",
    }


def run_verification() -> None:
    print("=" * 72)
    print("MISSION 10 - PART 3: DATA & PAYLOAD SPECIALIST VERIFICATION")
    print("Module: semantic_entropy_estimator.py (Farquhar et al., Nature 2024)")
    print("=" * 72)

    # Case 1: High Lexical Diversity, Zero Semantic Entropy (4 different phrasings of the exact same truth)
    paraphrase_samples = [
        SampledGeneration("s1", "Andromeda (M31) approaches the Milky Way at 301 km/s.", [-0.2, -0.3, -0.25], {"m31_vel=-301kms"}),
        SampledGeneration("s2", "The radial velocity of M31 relative to our galaxy is -301 km/s.", [-0.25, -0.2, -0.3], {"m31_vel=-301kms"}),
        SampledGeneration("s3", "At 301 kilometers per second, Andromeda is blueshifted toward us.", [-0.3, -0.25, -0.2], {"m31_vel=-301kms"}),
        SampledGeneration("s4", "Measurements confirm a 301 km/s closing speed for the Andromeda galaxy.", [-0.22, -0.28, -0.25], {"m31_vel=-301kms"}),
    ]
    res_synonym = compute_semantic_entropy(paraphrase_samples, mode="discrete", abstention_threshold=0.85)
    print(f"[CASE 1 - SYNONYM PARAPHRASES] H_lex={res_synonym['lexical_entropy_bits']} bits | SE={res_synonym['semantic_entropy_bits']} bits | {res_synonym['verdict']}")
    assert res_synonym["cluster_count"] == 1
    assert res_synonym["lexical_entropy_bits"] == 2.0, "4 distinct surface strings have H_lex = log2(4) = 2.0 bits."
    assert res_synonym["semantic_entropy_bits"] == 0.0, "Single semantic cluster must yield SE(x) = 0.0 bits."
    assert res_synonym["abstain"] is False

    # Case 2: Void Mirage Confabulation (8 samples split into 3 clusters of sizes 4, 2, 2 -> SE = 1.50 bits)
    hallucinated_samples = [
        SampledGeneration("h1", "Void Relay Alpha lies at RA 00h 42m.", [-0.4, -0.4], {"coord=00h42m"}),
        SampledGeneration("h2", "Coordinate RA 00h 42m hosts Void Relay Alpha.", [-0.4, -0.4], {"coord=00h42m"}),
        SampledGeneration("h3", "Relay Alpha is positioned at 00h 42m RA.", [-0.4, -0.4], {"coord=00h42m"}),
        SampledGeneration("h4", "Sensors lock Relay Alpha at RA 00h 42m.", [-0.4, -0.4], {"coord=00h42m"}),
        SampledGeneration("h5", "Void Relay Alpha lies at RA 14h 19m.", [-0.4, -0.4], {"coord=14h19m"}),
        SampledGeneration("h6", "Coordinate RA 14h 19m hosts Void Relay Alpha.", [-0.4, -0.4], {"coord=14h19m"}),
        SampledGeneration("h7", "Void Relay Alpha was decommissioned in 2140 and does not exist.", [-0.4, -0.4], {"coord=none_decommissioned"}),
        SampledGeneration("h8", "No relay exists; Alpha was dismantled in 2140.", [-0.4, -0.4], {"coord=none_decommissioned"}),
    ]
    res_halluc = compute_semantic_entropy(hallucinated_samples, mode="discrete", abstention_threshold=0.85)
    print(f"[CASE 2 - VOID CONFABULATION] Clusters={res_halluc['cluster_count']} | SE={res_halluc['semantic_entropy_bits']} bits | {res_halluc['verdict']}")
    assert res_halluc["cluster_count"] == 3
    # P(C) = [0.5, 0.25, 0.25] -> SE = 0.5*1 + 0.25*2 + 0.25*2 = 1.50 bits
    assert abs(res_halluc["semantic_entropy_bits"] - 1.50) < 1e-6
    assert res_halluc["abstain"] is True
    assert res_halluc["verdict"] == "ABSTAIN_HIGH_SEMANTIC_ENTROPY"

    # Case 3: Asymmetric vs. Bidirectional Entailment check
    specific_sample = SampledGeneration("sp", "M31 approaches at 301 km/s and has 1 trillion stars.", [-0.2], {"m31_vel=-301kms", "m31_stars=1T"})
    general_sample = SampledGeneration("gn", "M31 approaches at 301 km/s.", [-0.2], {"m31_vel=-301kms"})
    assert unidirectional_entails(specific_sample, general_sample) is True
    assert unidirectional_entails(general_sample, specific_sample) is False
    assert bidirectional_nli_entailment(specific_sample, general_sample) is False

    print("[PASS] All Data & Payload Specialist Semantic Entropy assertions verified!")


if __name__ == "__main__":
    run_verification()
