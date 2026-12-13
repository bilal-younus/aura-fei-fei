"""Mission 10 - Part 3: Data & Payload Specialist
Semantic entropy (Farquhar et al., Nature 2024) for AURA Subsystem 10 (SEC-10-VOID).

Two official contracts exist for this file and both are implemented here:
  * course portal (ps10.md): functions over samples with atomic propositions, entropy in bits, abstain if SE > 0.85
  * instructor repository / ps10.pdf: SemanticEntropyEstimator over raw text, entropy in nats, abstain if SE >= 0.85
0.85 nats are 1.226 bits, so the two gates are not the same; gate_table() shows where they disagree.
Both verification harnesses are at the bottom, unchanged:  python semantic_entropy_estimator.py

Added to the published reference: the text-level check is directional (the starter divides by the smaller token set, which
merges a claim with a stronger one), it separates swapped names and antonyms, and any other NLI judge can be plugged in
(real_model_check.py uses a DeBERTa model).
"""
import math
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Literal, Optional, Set

EpistemicDecision = Literal["CONFIDENT_COMMIT", "ABSTAIN_EPISTEMIC_UNCERTAINTY"]


@dataclass(init=False)
class SampledGeneration:
    """One stochastic generation. Both official constructors are accepted:
        SampledGeneration(sample_id, text, token_logprobs, propositions)   - portal
        SampledGeneration(text, log_prob)                                  - instructor repository
    """
    sample_id: str
    text: str
    token_logprobs: List[float]
    propositions: Set[str]

    def __init__(self, *args: Any, **kw: Any) -> None:
        names = (("text", "log_prob") if len(args) == 2 or "log_prob" in kw
                 else ("sample_id", "text", "token_logprobs", "propositions"))
        if len(args) > len(names) or set(kw) - set(names) or set(names[:len(args)]) & set(kw):
            raise TypeError(f"SampledGeneration expects {names}")
        values = {**dict(zip(names, args)), **kw}
        if "text" not in values or not ({"log_prob", "token_logprobs"} & set(values)):
            raise TypeError(f"SampledGeneration expects {names}")
        self.sample_id = values.get("sample_id", "")
        self.text = values["text"]
        self.token_logprobs = ([float(values["log_prob"])] if "log_prob" in values
                               else [float(v) for v in values["token_logprobs"]])
        self.propositions = set(values.get("propositions") or ())

    @property
    def mean_logprob(self) -> float:
        """Length-normalised log-likelihood, natural logarithm."""
        return sum(self.token_logprobs) / len(self.token_logprobs) if self.token_logprobs else 0.0

    @property
    def log_prob(self) -> float:
        return self.mean_logprob


# --- Portal contract: propositions, bits ---------------------------------------------------------------------------------

def unidirectional_entails(premise: SampledGeneration, hypothesis: SampledGeneration) -> bool:
    """Premise entails hypothesis iff it asserts every atomic proposition of the hypothesis (both non-empty)."""
    return bool(premise.propositions and hypothesis.propositions) and premise.propositions >= hypothesis.propositions


def bidirectional_nli_entailment(a: SampledGeneration, b: SampledGeneration) -> bool:
    """s_i ~ s_j <=> Entails(s_i, s_j) and Entails(s_j, s_i)."""
    return unidirectional_entails(a, b) and unidirectional_entails(b, a)


def cluster_by_bidirectional_entailment(
        samples: List[SampledGeneration],
        equivalent: Callable[[SampledGeneration, SampledGeneration], bool] = bidirectional_nli_entailment,
) -> List[List[SampledGeneration]]:
    """Greedy O(K*M) clustering: join the first cluster whose representative is equivalent, else open a new one."""
    clusters: List[List[SampledGeneration]] = []
    for sample in samples:
        for cluster in clusters:
            if equivalent(cluster[0], sample):
                cluster.append(sample)
                break
        else:
            clusters.append([sample])
    return clusters


def _shannon_entropy_bits(probs: List[float]) -> float:
    return max(0.0, -sum(p * math.log2(p) for p in probs if p > 1e-12))


def sequence_probabilities(samples: List[SampledGeneration]) -> List[float]:
    """exp(mean log-prob) normalised over the K samples (shifted by the maximum for numerical stability)."""
    top = max(s.mean_logprob for s in samples)
    weights = [math.exp(s.mean_logprob - top) for s in samples]
    return [w / sum(weights) for w in weights]


def compute_semantic_entropy(
        samples: List[SampledGeneration], mode: str = "discrete", abstention_threshold: float = 0.85,
        equivalent: Callable[[SampledGeneration, SampledGeneration], bool] = bidirectional_nli_entailment,
) -> Dict[str, Any]:
    if not samples:
        raise ValueError("Sample list cannot be empty.")
    if mode not in {"discrete", "likelihood"}:
        raise ValueError(f"Unsupported mode '{mode}'. Use 'discrete' or 'likelihood'.")
    k = len(samples)
    weight = [1.0 / k] * k if mode == "discrete" else sequence_probabilities(samples)
    weight_of = {id(s): w for s, w in zip(samples, weight)}

    surface: Dict[str, float] = {}  # every distinct string is its own outcome
    for s in samples:
        surface[s.text] = surface.get(s.text, 0.0) + weight_of[id(s)]
    clusters = cluster_by_bidirectional_entailment(samples, equivalent)
    probs = [sum(weight_of[id(s)] for s in c) for c in clusters]
    entropy = _shannon_entropy_bits(probs)
    abstain = entropy > abstention_threshold
    return {
        "mode": mode,
        "sample_count": k,
        "cluster_count": len(clusters),
        "clusters": [{"cluster_id": f"C{i + 1}", "member_ids": [s.sample_id for s in c], "size": len(c),
                      "probability": round(p, 6), "representative_text": c[0].text}
                     for i, (c, p) in enumerate(zip(clusters, probs))],
        "lexical_entropy_bits": round(_shannon_entropy_bits(list(surface.values())), 4),
        "semantic_entropy_bits": round(entropy, 4),
        "abstention_threshold": abstention_threshold,
        "abstain": abstain,
        "verdict": "ABSTAIN_HIGH_SEMANTIC_ENTROPY" if abstain else "PROCEED_GROUNDED_CONSENSUS",
    }


# --- Instructor repository contract: raw text, nats -------------------------------------------------------------------

@dataclass
class SemanticCluster:
    cluster_id: int
    canonical_claim: str
    members: List[SampledGeneration] = field(default_factory=list)
    aggregated_prob: float = 0.0


@dataclass
class EntropyReport:
    query: str
    num_samples: int
    num_clusters: int
    semantic_entropy_nats: float
    naive_lexical_entropy_nats: float
    decision: EpistemicDecision
    clusters: List[SemanticCluster]


class SemanticEntropyEstimator:
    """Text-level estimator. The default entailment is a transparent rule set, not a trained NLI model:
    the premise entails the hypothesis if it covers the hypothesis' numbers, names and most content words, and neither
    negation nor an antonym flips the claim. `entails(premise, hypothesis) -> bool` replaces the rules."""

    # "void" is not listed (the starter has it): here it is a place name, not a negation
    NEGATION_MARKERS = {"not", "no", "never", "absent", "false", "zero", "none", "cannot", "nonexistent"}
    STOPWORDS = {"the", "a", "an", "is", "are", "was", "were", "be", "in", "of", "to", "at", "on", "by", "for", "with",
                 "and", "it", "its", "our", "us", "that", "this", "from", "there", "which", "has", "have", "exactly",
                 "approximately", "around", "about", "roughly", "measured", "recorded", "located", "sector", "within"}
    ALIASES = {"m31": "andromeda", "kilometers": "km", "kilometres": "km", "km/s": "km", "lightyears": "ly",
               "light-years": "ly", "light-year": "ly"}
    ANTONYMS = ((r"approach|blueshift|closing|toward", r"reced|redshift|moving away"), (r"\block|stable", r"drift|unstable"),
                (r"\bactive|operational|\bonline", r"inactive|decommission|dismantl|offline"),
                (r"increas|rising", r"decreas|falling"), (r"\bopen", r"\bclosed"), (r"\bsafe", r"unsafe|dangerous"))
    COVERAGE = 0.70

    def __init__(self, abstention_threshold_nats: float = 0.85,
                 entails: Optional[Callable[[str, str], bool]] = None):
        self.abstention_threshold_nats = abstention_threshold_nats
        self.entails = entails or self.rule_entails

    @staticmethod
    def _extract_numbers(text: str) -> Set[str]:
        """Free-standing numbers (unsigned, 8.90 = 8.9); digits inside identifiers such as SEC-10-VOID-9 do not count."""
        found = re.findall(r"(?<![\w-])[-+−]?(\d+(?:\.\d+)?)(?![\w-]*[A-Za-z]-?\d)", text.replace(",", ""))
        return {f"{float(n):g}" for n in found}

    def _content_tokens(self, text: str) -> Set[str]:
        tokens = (t.strip(".-'") for t in re.findall(r"[\w./'’-]+", text.lower()))
        return {self.ALIASES.get(t, t) for t in tokens if t and t not in self.STOPWORDS} - {"galaxy"}

    def _names(self, text: str) -> Set[str]:
        """Capitalised words (except the sentence-initial one, unless it is followed by another name) and identifiers."""
        words = re.findall(r"[A-Za-zÀ-ɏ][\w’-]*", text)
        names = {w for i, w in enumerate(words) if (w[0].isupper() and i > 0) or re.search(r"\d", w)}
        return {self.ALIASES.get(n.lower(), n.lower()) for n in names} - self.STOPWORDS

    def rule_entails(self, premise: str, hypothesis: str) -> bool:
        p_tokens, h_tokens = self._content_tokens(premise), self._content_tokens(hypothesis)
        if not p_tokens or not h_tokens:
            return premise.strip().lower() == hypothesis.strip().lower()
        if not self._extract_numbers(hypothesis) <= self._extract_numbers(premise):
            return False
        if not self._names(hypothesis) <= p_tokens | self._names(premise):
            return False
        words = [set(re.findall(r"[a-z]+", t.lower())) for t in (premise, hypothesis)]
        if bool(words[0] & self.NEGATION_MARKERS) != bool(words[1] & self.NEGATION_MARKERS):
            return False
        for left, right in self.ANTONYMS:
            poles = [(bool(re.search(left, t.lower())) and not re.search(right, t.lower()), bool(re.search(right, t.lower())))
                     for t in (premise, hypothesis)]
            if (poles[0][0] and poles[1][1]) or (poles[0][1] and poles[1][0]):
                return False
        return len(h_tokens & p_tokens) / len(h_tokens) >= self.COVERAGE

    def check_bidirectional_entailment(self, text_a: str, text_b: str) -> bool:
        return self.entails(text_a, text_b) and self.entails(text_b, text_a)

    def cluster_generations(self, samples: List[SampledGeneration]) -> List[SemanticCluster]:
        groups = cluster_by_bidirectional_entailment(
            samples, lambda rep, s: self.check_bidirectional_entailment(rep.text, s.text))
        return [SemanticCluster(i, g[0].text, g) for i, g in enumerate(groups)]

    def compute_semantic_entropy(self, query: str, samples: List[SampledGeneration]) -> EntropyReport:
        if not samples:
            raise ValueError("Sample list cannot be empty.")
        clusters = self.cluster_generations(samples)
        prob_of = {id(s): p for s, p in zip(samples, sequence_probabilities(samples))}
        for c in clusters:
            c.aggregated_prob = sum(prob_of[id(m)] for m in c.members)
        surface: Dict[str, float] = {}
        for s in samples:
            surface[s.text] = surface.get(s.text, 0.0) + prob_of[id(s)]
        semantic = _shannon_entropy_bits([c.aggregated_prob for c in clusters]) * math.log(2)
        lexical = _shannon_entropy_bits(list(surface.values())) * math.log(2)
        return EntropyReport(
            query, len(samples), len(clusters), round(semantic, 4), round(lexical, 4),
            "ABSTAIN_EPISTEMIC_UNCERTAINTY" if semantic >= self.abstention_threshold_nats else "CONFIDENT_COMMIT",
            clusters)


def gate_table(k: int = 8) -> List[Dict[str, Any]]:
    """Every way K samples can split into clusters, and what each official gate does with it."""
    def partitions(n: int, largest: int):
        if n == 0:
            yield ()
        for first in range(min(n, largest), 0, -1):
            for rest in partitions(n - first, first):
                yield (first,) + rest

    rows = []
    for split in partitions(k, k):
        bits = _shannon_entropy_bits([n / k for n in split])
        rows.append(dict(split=split, bits=round(bits, 3), nats=round(bits * math.log(2), 3),
                         portal_abstains=bits > 0.85, repo_abstains=bits * math.log(2) >= 0.85))
    return sorted(rows, key=lambda r: r["bits"])


def demo() -> Dict[str, Any]:
    estimator = SemanticEntropyEstimator()
    pairs = {
        "paraphrase": ("Andromeda approaches the Milky Way at 301 km/s.", "M31 approaches the Milky Way at 301 km/s."),
        "extra claim": ("M31 approaches at 301 km/s and has a supermassive black hole.", "M31 approaches at 301 km/s."),
        "swapped name": ("Relay Alpha orbits M31 in the halo.", "Relay Beta orbits M31 in the halo."),
        "antonym": ("M31 is approaching at 301 km/s.", "M31 is receding at 301 km/s."),
        "number": ("The relay is 1.25 million light-years away.", "The relay is 8.90 million light-years away."),
        "negation": ("The relay is transmitting.", "The relay is not transmitting.")}
    rows = {k: (estimator.entails(a, b), estimator.entails(b, a)) for k, (a, b) in pairs.items()}
    for name, (ab, ba) in rows.items():
        print(f"  {name:<13} a=>b {ab!s:<5} b=>a {ba!s:<5} -> {'same cluster' if ab and ba else 'separate'}")
    table = gate_table()
    print("Gates for K = 8 (cluster sizes: bits / nats, portal SE > 0.85 bits, repository SE >= 0.85 nats):")
    for r in table[:9]:
        print(f"  {'+'.join(map(str, r['split'])):<10} {r['bits']:.3f} / {r['nats']:.3f}   portal "
              f"{'abstain' if r['portal_abstains'] else 'commit':<8} repository "
              f"{'abstain' if r['repo_abstains'] else 'commit':<8}"
              f"{'  <- disagree' if r['portal_abstains'] != r['repo_abstains'] else ''}")
    return dict(entailment=rows, gates=table)


# --- Official verification harness 1: course portal, ps10.md (body unchanged) --------------------------------------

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


# --- Official verification harness 2: instructor repository, mission-10 (body unchanged) ----------------------------

def run_repo_verification() -> None:
    estimator = SemanticEntropyEstimator(abstention_threshold_nats=0.85)

    # Case 1: High lexical variation, single consistent meaning -> SE = 0.0 nats
    consistent_samples = [
        SampledGeneration("The Boötes Void distance is 700 million light-years with 60 galaxies.", -1.1),
        SampledGeneration("Boötes Void is located 700 million light-years away and contains 60 galaxies.", -1.3),
        SampledGeneration("At 700 million light-years distance, the Boötes Void holds 60 galaxies.", -1.2),
        SampledGeneration("60 galaxies reside within the Boötes Void at 700 million light-years.", -1.4),
    ]
    rep_consistent = estimator.compute_semantic_entropy(
        "What is the distance and galaxy count of the Boötes Void?", consistent_samples
    )
    print(
        f"[Case 1: Consistent Paraphrases] Clusters={rep_consistent.num_clusters} | "
        f"SE={rep_consistent.semantic_entropy_nats} nats | "
        f"NaiveLexical={rep_consistent.naive_lexical_entropy_nats} nats | Decision={rep_consistent.decision}"
    )
    assert rep_consistent.num_clusters == 1
    assert rep_consistent.semantic_entropy_nats == 0.0
    assert rep_consistent.naive_lexical_entropy_nats > 1.30
    assert rep_consistent.decision == "CONFIDENT_COMMIT"

    # Case 2: Confabulating contradictory facts -> High SE >= 0.85 nats -> ABSTAIN
    confabulated_samples = [
        SampledGeneration("Relay SEC-10-VOID-9 lies at 1.25 million light-years with 4 active transponders.", -1.0),
        SampledGeneration("Relay SEC-10-VOID-9 lies at 8.90 million light-years with 19 active transponders.", -1.0),
        SampledGeneration("Relay SEC-10-VOID-9 is not active and has zero transponders at 0.40 million light-years.", -1.0),
        SampledGeneration("Relay SEC-10-VOID-9 lies at 42.0 million light-years with 112 active transponders.", -1.0),
    ]
    rep_confab = estimator.compute_semantic_entropy(
        "What is the exact position and transponder count of unindexed Relay SEC-10-VOID-9?",
        confabulated_samples,
    )
    print(
        f"[Case 2: Epistemic Confabulation] Clusters={rep_confab.num_clusters} | "
        f"SE={rep_confab.semantic_entropy_nats} nats | Decision={rep_confab.decision}"
    )
    assert rep_confab.num_clusters == 4
    assert rep_confab.semantic_entropy_nats > 1.35
    assert rep_confab.decision == "ABSTAIN_EPISTEMIC_UNCERTAINTY"

    print("[PASS] Part 3 Semantic Entropy Estimator verified successfully!")


if __name__ == "__main__":
    run_verification()
    print()
    run_repo_verification()
