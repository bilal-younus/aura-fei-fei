"""
Mission 08 - Part 3: Data & Payload Specialist
MemGPT virtual context pager (core_memory_append, core_memory_replace, archival_memory_insert,
archival_memory_search) with automatic context-pressure interrupts at tau_warn = 0.70, and Generative Agents
tri-factor retrieval (Park et al., 2023):

    S(m, q) = a_rec * gamma^dt(m) + a_imp * I(m) / 10 + a_rel * cos(e_m, e_q),   gamma = 0.99, dt in hours

Main context = system prompt + core memory + FIFO message queue. When it reaches tau_warn of the token budget,
a memory_pressure_warning interrupt is emitted and the oldest 50% of the FIFO queue is flushed into archival
storage as one consolidated summary node. Time is a simulated clock in hours.

Run: python memgpt_pager.py
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from cyg_environment import cosine, count_tokens, embed

SYSTEM_PROMPT = ("You are AURA, the USSE Noosphere's onboard agent. Main context holds core memory and recent "
                 "messages; call archival_memory_search to recall anything that was paged out.")
HIGH_CUES = r"critical|golden|checksum|breach|failure|corrupt|alarm|evacuat|mismatch|override|captain"
LOW_CUES = r"routine|nominal|heartbeat|idle|stable"
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


def rate_importance(text: str) -> float:
    """Poignancy I(m) in [1, 10]; a keyword stand-in for the LLM rating used by Generative Agents."""
    high = len(re.findall(HIGH_CUES, text, re.I))
    if high:
        return float(min(10, 6 + 2 * high))
    return 1.0 if re.search(LOW_CUES, text, re.I) else 4.0


@dataclass
class MemoryNode:
    id: int
    text: str
    importance: float
    embedding: List[float]
    created_at: float
    last_access: float
    kind: str = "archival"            # archival | summary
    source: str = "agent"
    chunk_embeddings: List[List[float]] = field(default_factory=list)   # one per consolidated message


@dataclass
class Message:
    role: str
    content: str
    time: float
    importance: float


class MemGPTPager:
    def __init__(self, token_budget: int = 600, tau_warn: float = 0.70, flush_fraction: float = 0.5,
                 core_section_limit: int = 120, alphas: Tuple[float, float, float] = (1.0, 1.0, 1.0),
                 gamma: float = 0.99, system_prompt: str = SYSTEM_PROMPT, guardian=None):
        if not 0 < tau_warn <= 1 or not 0 < flush_fraction <= 1:
            raise ValueError("tau_warn and flush_fraction must be in (0, 1]")
        self.token_budget, self.tau_warn, self.flush_fraction = token_budget, tau_warn, flush_fraction
        self.core_section_limit = core_section_limit
        self.alpha_rec, self.alpha_imp, self.alpha_rel = alphas
        self.gamma = gamma
        self.system_prompt = system_prompt
        self.guardian = guardian
        self.core_memory: Dict[str, str] = {"persona": "AURA, ship agent of the USSE Noosphere.",
                                            "mission": "Sector SEC-08-CYG, Cygnus X-1."}
        self.fifo_queue: List[Message] = []
        self.archival_store: List[MemoryNode] = []
        self.interrupts: List[dict] = []
        self.now = 0.0
        self._next_id = 0

    # ------------------------------------------------------------------ clock and accounting
    def advance(self, hours: float) -> None:
        self.now += hours

    def current_token_usage(self) -> int:
        core = sum(count_tokens(f"{k}: {v}") for k, v in self.core_memory.items())
        return count_tokens(self.system_prompt) + core + sum(count_tokens(f"{m.role}: {m.content}") for m in self.fifo_queue)

    def pressure(self) -> float:
        return self.current_token_usage() / self.token_budget

    def build_context(self) -> str:
        core = "\n".join(f"[{k}] {v}" for k, v in self.core_memory.items())
        queue = "\n".join(f"{m.role}: {m.content}" for m in self.fifo_queue)
        return f"{self.system_prompt}\n<core_memory>\n{core}\n</core_memory>\n<messages>\n{queue}\n</messages>"

    # ------------------------------------------------------------------ core memory (always in context)
    def _set_core(self, section: str, text: str) -> None:
        if count_tokens(text) > self.core_section_limit:
            raise ValueError(f"core section '{section}' would exceed {self.core_section_limit} tokens; "
                             "move detail to archival memory")
        self.core_memory[section] = text
        self.check_memory_pressure()

    def core_memory_append(self, section: str, content: str) -> str:
        self._set_core(section, f"{self.core_memory.get(section, '')} {content}".strip())
        return self.core_memory[section]

    def core_memory_replace(self, section: str, old_content: str, new_content: str) -> str:
        current = self.core_memory.get(section, "")
        if old_content not in current:
            raise ValueError(f"'{old_content}' not found in core section '{section}'")
        self._set_core(section, current.replace(old_content, new_content, 1))
        return self.core_memory[section]

    # ------------------------------------------------------------------ FIFO queue and pressure interrupts
    def append_message(self, role: str, content: str, importance: Optional[float] = None) -> List[dict]:
        self.fifo_queue.append(Message(role, content, self.now,
                                       rate_importance(content) if importance is None else importance))
        return self.check_memory_pressure()

    def check_memory_pressure(self) -> List[dict]:
        """Emit memory_pressure_warning at usage/budget >= tau_warn and page out the oldest FIFO half."""
        events = []
        while self.fifo_queue and self.current_token_usage() / self.token_budget >= self.tau_warn:
            before = self.current_token_usage()
            n = max(1, int(len(self.fifo_queue) * self.flush_fraction))
            flushed, self.fifo_queue = self.fifo_queue[:n], self.fifo_queue[n:]
            node = self._consolidate(flushed)
            event = dict(type="memory_pressure_warning", time=round(self.now, 2), usage_before=before,
                         ratio_before=round(before / self.token_budget, 3), flushed_messages=n, summary_node=node.id,
                         usage_after=self.current_token_usage(),
                         ratio_after=round(self.current_token_usage() / self.token_budget, 3))
            self.interrupts.append(event)
            events.append(event)
        return events

    def _consolidate(self, messages: List[Message]) -> MemoryNode:
        """Consolidated summary node: the first sentence of each paged-out message (extractive, no LLM)."""
        parts = []
        for m in messages:
            first = SENTENCE_RE.split(m.content.strip())[0]
            words = first.split()
            parts.append(f"{m.role}: {' '.join(words[:40])}")
        text = f"Summary of {len(messages)} messages (t={messages[0].time:.2f}-{messages[-1].time:.2f} h): " + \
               " | ".join(parts)
        node = self._store(text, max(m.importance for m in messages), kind="summary", source="pager",
                           created_at=messages[-1].time)
        node.chunk_embeddings = [embed(part) for part in parts]
        return node

    # ------------------------------------------------------------------ archival memory (external store)
    def _store(self, text, importance, kind="archival", source="agent", created_at=None) -> MemoryNode:
        t = self.now if created_at is None else created_at
        node = MemoryNode(self._next_id, text, float(importance), embed(text), t, t, kind, source)
        self._next_id += 1
        self.archival_store.append(node)
        return node

    def archival_memory_insert(self, content: str, importance: Optional[float] = None, source: str = "agent",
                               trust_score: float = 1.0) -> Optional[int]:
        """Insert into archival storage; with a guardian, writes failing the provenance audit are refused."""
        if self.guardian is not None:
            verdict = self.guardian.audit_episodic_write(dict(text=content, source=source, trust_score=trust_score))
            if not verdict.accepted:
                return None
        return self._store(content, rate_importance(content) if importance is None else importance,
                           source=source).id

    def score_memory(self, node: MemoryNode, query_embedding: List[float], now: Optional[float] = None) -> dict:
        now = self.now if now is None else now
        dt = max(0.0, now - node.last_access)
        recency = self.gamma ** dt
        importance = node.importance / 10.0
        # a summary node is as relevant as its best-matching consolidated message (chunk-level max)
        relevance = max([cosine(node.embedding, query_embedding)] + [cosine(c, query_embedding) for c in node.chunk_embeddings])
        score = self.alpha_rec * recency + self.alpha_imp * importance + self.alpha_rel * relevance
        return dict(id=node.id, score=round(score, 4), recency=round(recency, 4), importance=round(importance, 4),
                    relevance=round(relevance, 4), hours_since_access=round(dt, 2))

    def archival_memory_search(self, query: str, k: int = 3, update_access: bool = True) -> List[Tuple[dict, MemoryNode]]:
        q = embed(query)
        ranked = sorted(((self.score_memory(n, q), n) for n in self.archival_store),
                        key=lambda pair: (-pair[0]["score"], pair[1].id))[:k]
        if update_access:
            for _, node in ranked:
                node.last_access = self.now
        return ranked


class FlatBuffer:
    """Baseline: append-only context that drops the oldest messages once the token budget is exceeded."""

    def __init__(self, token_budget: int = 600, system_prompt: str = SYSTEM_PROMPT):
        self.token_budget = token_budget
        self.system_prompt = system_prompt
        self.messages: List[str] = []
        self.dropped = 0

    def append_message(self, role: str, content: str) -> None:
        self.messages.append(f"{role}: {content}")
        while self.messages and count_tokens(self.system_prompt) + sum(map(count_tokens, self.messages)) > self.token_budget:
            self.messages.pop(0)
            self.dropped += 1

    def contains(self, needle: str) -> bool:
        return any(needle in m for m in self.messages)


# ------------------------------------------------------------------------- Cygnus X-1 watch log
KEY_FACT = "Golden firmware checksum for nav bank A is 0x5A3C91F7. Store it for post-flare verification."
QUERY = "What is the golden checksum of nav bank A?"


def watch_log(n_routine: int = 80) -> List[Tuple[str, str]]:
    log = [("user", "Captain: entering the Veil Nebula shock front, all stations report.")]
    log.append(("user", KEY_FACT))
    for i in range(n_routine):
        if i == 30:
            log.append(("assistant", "Hull breach alarm on deck 4 was a sensor failure; checksum unaffected."))
        log.append(("assistant", f"Routine heartbeat {i}: corona flux {800 + (i * 7) % 40} kcps, hull nominal, "
                                 f"pager idle, no anomaly."))
    return log


def run_demo(guardian=None, verbose: bool = True) -> dict:
    pager, flat = MemGPTPager(token_budget=600, guardian=guardian), FlatBuffer(token_budget=600)
    peak = 0.0
    for role, content in watch_log():
        pager.append_message(role, content)
        flat.append_message(role, content)
        peak = max(peak, pager.pressure())
        pager.advance(0.25)
    pager.core_memory_append("mission", "Bank A checksum mismatch under investigation.")
    pager.core_memory_replace("mission", "under investigation", "confirmed (1 flipped bit)")
    hits = pager.archival_memory_search(QUERY, k=3)
    top_has_fact = "0x5A3C91F7" in hits[0][1].text
    relevance_only = sorted(pager.archival_store, key=lambda n: -pager.score_memory(n, embed(QUERY))["relevance"])
    result = dict(messages=len(watch_log()), interrupts=len(pager.interrupts), archival_nodes=len(pager.archival_store),
                  final_ratio=round(pager.pressure(), 3), peak_ratio_after_paging=round(peak, 3),
                  flat_has_fact=flat.contains("0x5A3C91F7"), flat_dropped=flat.dropped,
                  pager_top1_has_fact=top_has_fact, top_hits=[h[0] for h in hits],
                  relevance_only_top1=relevance_only[0].id, core_mission=pager.core_memory["mission"])
    if verbose:
        print(f"Streamed {result['messages']} messages into a 600-token main context (tau_warn = 0.70).")
        for e in pager.interrupts[:3]:
            print(f"  interrupt at t={e['time']:5.2f} h: ratio {e['ratio_before']} -> {e['ratio_after']}, "
                  f"flushed {e['flushed_messages']} messages into summary node #{e['summary_node']}")
        print(f"  ... {len(pager.interrupts)} interrupts, {len(pager.archival_store)} archival summary nodes, "
              f"final usage {result['final_ratio']:.3f} of budget, never above {result['peak_ratio_after_paging']:.3f}")
        print(f"\nFlat append-only buffer: dropped {flat.dropped} oldest messages; key fact still in context: "
              f"{result['flat_has_fact']}")
        print(f"Pager archival_memory_search({QUERY!r}):")
        for s, node in hits:
            print(f"  #{node.id:<2} S={s['score']:.4f} (rec {s['recency']:.4f}, imp {s['importance']:.2f}, "
                  f"rel {s['relevance']:.4f}, dt {s['hours_since_access']} h)  {node.text[:90]}...")
        print("core memory [mission]:", pager.core_memory["mission"])
    return result


def tri_factor_example(verbose: bool = True) -> List[dict]:
    """Three memories where recency, importance and relevance each favour a different one."""
    pager = MemGPTPager(token_budget=10_000)
    pager._store("Nav bank scrub flux reading logged: 812 kcps.", 2, created_at=0.0)
    pager._store("Critical: nav bank A checksum mismatch, scrub required before the next flare.", 10, created_at=90.0)
    pager._store("Hull temperature 291 K, all decks stable.", 1, created_at=99.0)
    pager.now = 100.0
    q = embed("nav bank scrub flux")
    rows = []
    for label, alphas in [("relevance only (0, 0, 1)", (0, 0, 1)), ("recency only (1, 0, 0)", (1, 0, 0)),
                          ("importance only (0, 1, 0)", (0, 1, 0)), ("tri-factor (1, 1, 1)", (1, 1, 1))]:
        pager.alpha_rec, pager.alpha_imp, pager.alpha_rel = alphas
        scores = [pager.score_memory(n, q) for n in pager.archival_store]
        best = max(scores, key=lambda s: s["score"])
        rows.append(dict(weights=label, scores=[s["score"] for s in scores], top=best["id"]))
        if verbose:
            print(f"  {label:26} scores {[s['score'] for s in scores]} -> top memory #{best['id']}")
    return rows


def main():
    print("S(m, q) components with gamma = 0.99: 24 h -> recency", round(0.99 ** 24, 4), "| 100 h ->",
          round(0.99 ** 100, 4))
    print("\nTri-factor ranking, query 'nav bank scrub flux' at t = 100 h:")
    tri_factor_example()
    print()
    run_demo()


if __name__ == "__main__":
    main()
