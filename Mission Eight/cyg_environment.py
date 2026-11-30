"""
Mission 08 shared fixture - Cygnus X-1 telemetry tools, a token counter and a deterministic text embedding.

No language model or API is called. The tools below stand in for the worker tools a ReWOO planner would call;
their readings are fixed teaching values, not real astrophysical data. The embedding is a signed hashed
bag-of-words, so "relevance" in the memory pager means lexical overlap.

Run: python cyg_environment.py
"""

from __future__ import annotations

import ast
import hashlib
import math
import operator
import re
import threading
import time
from typing import Callable, Dict, List

TOKEN_RE = re.compile(r"\w+|[^\w\s]")
WORD_RE = re.compile(r"[a-z0-9]+")
EMBED_DIM = 256
STOPWORDS = {"a", "an", "the", "is", "are", "was", "of", "for", "to", "in", "on", "and", "or", "at", "by", "with",
             "what", "which", "it", "this", "that", "be", "as", "from", "its", "we", "our", "has", "have"}


def count_tokens(text: str) -> int:
    """Word-and-punctuation token count; a stand-in for a BPE tokenizer."""
    return len(TOKEN_RE.findall(text))


def _stem(word: str) -> str:
    for suffix in ("ing", "es", "ed", "s"):
        if len(word) > 4 and word.endswith(suffix):
            return word[: -len(suffix)]
    return word


def embed(text: str, dim: int = EMBED_DIM) -> List[float]:
    """Signed feature hashing of stemmed content words (deterministic across runs, unlike hash())."""
    vec = [0.0] * dim
    for word in WORD_RE.findall(text.lower()):
        if word in STOPWORDS:
            continue
        digest = hashlib.sha256(_stem(word).encode()).digest()
        index = int.from_bytes(digest[:4], "big") % dim
        vec[index] += 1.0 if digest[4] & 1 else -1.0
    return vec


def cosine(a: List[float], b: List[float]) -> float:
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(y * y for y in b))
    return sum(x * y for x, y in zip(a, b)) / (na * nb) if na and nb else 0.0


# ------------------------------------------------------------------------- safe calculator
_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.Mod: operator.mod}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def safe_arithmetic(expression: str) -> float:
    """Evaluate + - * / ** % on numeric literals only, by walking the AST (never eval)."""
    def walk(node):
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
            right = walk(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 64:
                raise ValueError("exponent too large")
            return _BIN[type(node.op)](walk(node.left), right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
            return _UNARY[type(node.op)](walk(node.operand))
        raise ValueError(f"unsupported expression element: {type(node).__name__}")
    return walk(ast.parse(expression.strip(), mode="eval"))


# ------------------------------------------------------------------------- telemetry fixture
TELEMETRY = {
    "corona_xray_flux": "812",          # kilo-counts per second, hard X-ray band
    "veil_shock_front": "SATURATED",    # detector saturated by the flare
    "veil_shock_backup": "0.37",        # backup magnetometer, shock compression index
    "hull_temperature": "291.4",        # kelvin
}
FIRMWARE = {"nav_bank_A": "0x5A3C91E7", "nav_bank_B": "0x11D0C4A2"}
GOLDEN_FIRMWARE = {"nav_bank_A": "0x5A3C91F7", "nav_bank_B": "0x11D0C4A2"}
UPSET_COEFFICIENT = 5.0e-5               # single-event upsets per hour per Mbit per kcps (teaching value)
BANK_SIZE_MBIT = 8.0


class ToolError(RuntimeError):
    pass


def make_toolbox(latency: float = 0.05) -> Dict[str, Callable[[str], str]]:
    """Worker tools. Each call sleeps `latency` seconds to model I/O, so parallel DAG levels are measurable."""
    calls: List[str] = []
    lock = threading.Lock()

    def tool(name):
        def wrap(fn):
            def run(arg: str) -> str:
                with lock:
                    calls.append(f"{name}[{arg}]")
                time.sleep(latency)
                return fn(arg.strip())
            run.__name__ = name
            return run
        return wrap

    @tool("TelemetryRead")
    def telemetry_read(sensor):
        if sensor not in TELEMETRY:
            raise ToolError(f"unknown sensor '{sensor}'")
        value = TELEMETRY[sensor]
        return f"ERR_SENSOR_SATURATED: {sensor} saturated by X-ray flare" if value == "SATURATED" else value

    @tool("FirmwareChecksum")
    def firmware_checksum(bank):
        return FIRMWARE[bank]

    @tool("ChecksumVerify")
    def checksum_verify(arg):
        bank, observed = [part.strip() for part in arg.split(",")]
        golden = GOLDEN_FIRMWARE[bank]
        diff = int(observed, 16) ^ int(golden, 16)
        if diff == 0:
            return f"MATCH: {bank} equals golden image {golden}"
        bits = [i for i in range(32) if diff >> i & 1]
        return f"MISMATCH: {bank} has {len(bits)} flipped bit(s) at position(s) {bits} vs golden {golden}"

    @tool("BitFlipModel")
    def bit_flip_model(flux):
        rate = float(flux) * UPSET_COEFFICIENT * BANK_SIZE_MBIT
        return f"{rate:.4f}"

    @tool("Calculator")
    def calculator(expression):
        value = safe_arithmetic(expression)
        return f"{value:.4g}"

    tools = {fn.__name__: fn for fn in (telemetry_read, firmware_checksum, checksum_verify, bit_flip_model, calculator)}
    tools["_calls"] = calls          # type: ignore[assignment]  (call log, not a tool)
    return tools


def main():
    tools = make_toolbox(latency=0.0)
    print("count_tokens('Plan: read #E1 = TelemetryRead[corona_xray_flux]') =",
          count_tokens("Plan: read #E1 = TelemetryRead[corona_xray_flux]"))
    print("cosine(golden checksum nav bank, checksum of nav bank A) =",
          round(cosine(embed("golden checksum nav bank"), embed("What is the checksum of nav bank A?")), 4))
    for name, arg in [("TelemetryRead", "corona_xray_flux"), ("TelemetryRead", "veil_shock_front"),
                      ("FirmwareChecksum", "nav_bank_A"), ("ChecksumVerify", "nav_bank_A, 0x5A3C91E7"),
                      ("BitFlipModel", "812"), ("Calculator", "1 / 0.3248")]:
        print(f"  {name}[{arg}] -> {tools[name](arg)}")


if __name__ == "__main__":
    main()
