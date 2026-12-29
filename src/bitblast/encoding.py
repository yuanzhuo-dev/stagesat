"""SMT-LIB2 sanitization, hierarchical bit-band encoding, and model parsing."""

import math
import struct

import numpy as np

from src.utils.sort import Sort
import src.utils.verification as verification

_STRIP_CMDS = frozenset({
    "check-sat",
    "check-sat-assuming",
    "get-model",
    "get-value",
    "get-unsat-core",
    "get-unsat-assumptions",
    "exit",
})


def smt_quote(name: str) -> str:
    if name and all(c.isalnum() or c in "_~!@$%^&*+=<>.?/-" for c in name) and not name[0].isdigit():
        return name
    return f"|{name}|"


def _scan_top_level_sexprs(text: str):
    """Yield (start, end, head, second) spans for top-level SMT-LIB2 commands."""
    n = len(text)
    i = 0
    while i < n:
        c = text[i]
        if c.isspace():
            i += 1
        elif c == ";":
            nl = text.find("\n", i)
            i = n if nl < 0 else nl + 1
        elif c == "(":
            start = i
            depth = 0
            tokens = []
            while i < n:
                ch = text[i]
                if ch == ";":
                    nl = text.find("\n", i)
                    i = n if nl < 0 else nl + 1
                elif ch == '"':
                    i += 1
                    while i < n:
                        if text[i] == '"':
                            if i + 1 < n and text[i + 1] == '"':
                                i += 2
                            else:
                                i += 1
                                break
                        else:
                            i += 1
                elif ch == "|":
                    end_q = text.find("|", i + 1)
                    tok_end = n if end_q < 0 else end_q + 1
                    if depth == 1 and len(tokens) < 2:
                        tokens.append(text[i:tok_end])
                    i = tok_end
                elif ch == "(":
                    depth += 1
                    i += 1
                elif ch == ")":
                    depth -= 1
                    i += 1
                    if depth == 0:
                        head = tokens[0] if tokens else ""
                        second = tokens[1] if len(tokens) > 1 else ""
                        yield start, i, head, second
                        break
                elif ch.isspace():
                    i += 1
                else:
                    tok_start = i
                    while i < n and not text[i].isspace() and text[i] not in "();\"|":
                        i += 1
                    if depth == 1 and len(tokens) < 2:
                        tokens.append(text[tok_start:i])
        else:
            i += 1


def sanitize_smt2(smt_text: str, logic: str | None = None) -> str:
    """Strip status/check/exit commands and optionally override set-logic."""
    out = []
    pos = 0
    saw_logic = False
    for start, end, head, second in _scan_top_level_sexprs(smt_text):
        drop = (
            head in _STRIP_CMDS
            or (head == "set-info" and second == ":status")
            or (head == "set-option" and second == ":print-success")
        )
        if drop:
            out.append(smt_text[pos:start])
            pos = end
        elif head == "set-logic" and logic is not None:
            out.append(smt_text[pos:start])
            out.append(f"(set-logic {logic})")
            saw_logic = True
            pos = end
    out.append(smt_text[pos:])
    cleaned = "".join(out)
    if logic is not None and not saw_logic:
        cleaned = f"(set-logic {logic})\n" + cleaned
    return cleaned


def float_to_ieee_bits(val: float, is_f32: bool) -> tuple[str, str, str]:
    """Return (sign_1b, exp_eb, mant_mb) binary strings for a float value."""
    if is_f32:
        bits = struct.unpack(">I", struct.pack(">f", np.float32(val)))[0]
        return f"{(bits >> 31) & 1:01b}", f"{(bits >> 23) & 0xff:08b}", f"{bits & 0x7fffff:023b}"
    bits = struct.unpack(">Q", struct.pack(">d", float(val)))[0]
    return f"{(bits >> 63) & 1:01b}", f"{(bits >> 52) & 0x7ff:011b}", f"{bits & 0xfffffffffffff:052b}"


def fp_literal_smt2(val: float, is_f32: bool) -> str:
    """Format a Python/NumPy float as an exact SMT-LIB2 FP literal."""
    eb, sb = (8, 24) if is_f32 else (11, 53)
    if math.isnan(val):
        return f"(_ NaN {eb} {sb})"
    if math.isinf(val):
        return f"(_ {'-oo' if val < 0 else '+oo'} {eb} {sb})"
    s, e, m = float_to_ieee_bits(val, is_f32)
    return f"(fp #b{s} #b{e} #b{m})"


def _renamed_to_orig_map(orig_vars) -> dict[str, str]:
    return {renamed: orig_name for orig_name, renamed, _ in orig_vars} if orig_vars else {}


def build_bit_assumptions(
    x_hat,
    orig_vars,
    symbol_table,
    defined_indices=(),
    anchors=None,
    granularity: str = "bands",
    free_low_f32: int = 10,
    free_low_f64: int = 20,
):
    """Build surjective (fp s e m) bindings and MSB->LSB activation literals.

    Returns (setup_lines, lit_meta, var_lits):
      lit_meta[lit] = (var_idx, rank)  (rank 0 = highest confidence / MSB)
      var_lits[var_idx] = [lit_rank0, lit_rank1, ...]
    """
    anchors = anchors or {}
    defined_set = set(defined_indices)
    orig_by_renamed = _renamed_to_orig_map(orig_vars)

    setup_lines = []
    lit_meta = {}
    var_lits = {}

    for idx, (renamed, var_type) in enumerate(symbol_table.items()):
        if idx in defined_set:
            continue
        is_f32 = var_type == Sort.Float32
        eb, mb = (8, 23) if is_f32 else (11, 52)
        qname = smt_quote(orig_by_renamed.get(renamed, renamed))

        if idx in anchors:
            lit = f"__a_{idx}_0"
            setup_lines.append(f"(declare-const {lit} Bool)")
            setup_lines.append(f"(assert (=> {lit} (= {qname} {fp_literal_smt2(float(anchors[idx]), is_f32)})))")
            lit_meta[lit] = (idx, 0)
            var_lits[idx] = [lit]
            continue

        val = float(np.float32(x_hat[idx])) if is_f32 else float(x_hat[idx])
        if not math.isfinite(val):
            continue

        s_bits, e_bits, m_bits = float_to_ieee_bits(val, is_f32)
        s_var, e_var, m_var = f"__s_{idx}", f"__e_{idx}", f"__m_{idx}"
        setup_lines.extend([
            f"(declare-const {s_var} (_ BitVec 1))",
            f"(declare-const {e_var} (_ BitVec {eb}))",
            f"(declare-const {m_var} (_ BitVec {mb}))",
            f"(assert (= {qname} (fp {s_var} {e_var} {m_var})))",
        ])

        free_low = free_low_f32 if is_f32 else free_low_f64
        clauses = []
        if granularity == "perbit":
            clauses.append((s_var, s_bits))
            for b in range(eb - 1, -1, -1):
                clauses.append((f"((_ extract {b} {b}) {e_var})", e_bits[eb - 1 - b]))
            for b in range(mb - 1, free_low - 1, -1):
                clauses.append((f"((_ extract {b} {b}) {m_var})", m_bits[mb - 1 - b]))
        else:  # 4-band hierarchical encoding: sign, exp, mant_hi, mant_mid
            mid = 16 if is_f32 else 36
            clauses.append((s_var, s_bits))
            clauses.append((e_var, e_bits))
            if mb - 1 >= mid:
                clauses.append((f"((_ extract {mb - 1} {mid}) {m_var})", m_bits[: mb - mid]))
            if mid - 1 >= free_low:
                clauses.append((f"((_ extract {mid - 1} {free_low}) {m_var})", m_bits[mb - mid : mb - free_low]))

        lits = []
        for rank, (lhs, bits) in enumerate(clauses):
            lit = f"__a_{idx}_{rank}"
            setup_lines.append(f"(declare-const {lit} Bool)")
            setup_lines.append(f"(assert (=> {lit} (= {lhs} #b{bits})))")
            lit_meta[lit] = (idx, rank)
            lits.append(lit)
        var_lits[idx] = lits

    return setup_lines, lit_meta, var_lits


def _tokenize_sexpr(text: str):
    tokens = []
    n = len(text)
    i = 0
    while i < n:
        c = text[i]
        if c.isspace():
            i += 1
        elif c == ";":
            nl = text.find("\n", i)
            i = n if nl < 0 else nl + 1
        elif c in "()":
            tokens.append(c)
            i += 1
        elif c == "|":
            end = text.find("|", i + 1)
            tokens.append(text[i + 1 : n if end < 0 else end])
            i = n if end < 0 else end + 1
        elif c == '"':
            j = i + 1
            while j < n:
                if text[j] == '"':
                    if j + 1 < n and text[j + 1] == '"':
                        j += 2
                    else:
                        j += 1
                        break
                else:
                    j += 1
            tokens.append(text[i:j])
            i = j
        else:
            j = i
            while j < n and not text[j].isspace() and text[j] not in "();":
                j += 1
            tokens.append(text[i:j])
            i = j
    return tokens


def _parse_sexpr(text: str):
    tokens = _tokenize_sexpr(text)
    stack = [[]]
    for tok in tokens:
        if tok == "(":
            node = []
            stack[-1].append(node)
            stack.append(node)
        elif tok == ")":
            if len(stack) > 1:
                stack.pop()
        else:
            stack[-1].append(tok)
    return stack[0][0] if stack[0] else []


def _bv_node_to_bits(node) -> str:
    if isinstance(node, str):
        if node.startswith("#b"):
            return node[2:]
        if node.startswith("#x"):
            hex_s = node[2:]
            return format(int(hex_s, 16), f"0{4 * len(hex_s)}b")
    elif isinstance(node, list) and len(node) == 3 and node[0] == "_" and node[1].startswith("bv"):
        return format(int(node[1][2:]), f"0{int(node[2])}b")
    raise ValueError(f"Unsupported BitVec literal in model: {node!r}")


def _eval_fp_node(node) -> float:
    if not isinstance(node, list) or not node:
        raise ValueError(f"Unsupported FP literal in model: {node!r}")
    head = node[0]
    if head == "fp" and len(node) == 4:
        bits = _bv_node_to_bits(node[1]) + _bv_node_to_bits(node[2]) + _bv_node_to_bits(node[3])
        if len(bits) == 32:
            return float(struct.unpack(">f", struct.pack(">I", int(bits, 2)))[0])
        if len(bits) == 64:
            return struct.unpack(">d", struct.pack(">Q", int(bits, 2)))[0]
        raise ValueError(f"Unexpected FP width {len(bits)}")
    if head == "_" and len(node) >= 2:
        tag = node[1]
        if tag == "+zero":
            return 0.0
        if tag == "-zero":
            return -0.0
        if tag == "+oo":
            return float("inf")
        if tag == "-oo":
            return float("-inf")
        if tag == "NaN":
            return float("nan")
    if head == "fp.neg" and len(node) == 2:
        return -_eval_fp_node(node[1])
    raise ValueError(f"Unsupported FP term in model: {node!r}")


def parse_cvc5_model(model_sexpr: str, orig_vars, symbol_table) -> np.ndarray:
    """Parse cvc5's (get-model) S-expression into a float64 vector matching symbol_table."""
    tree = _parse_sexpr(model_sexpr)
    entries = tree[1:] if (tree and tree[0] == "model") else tree

    orig_to_renamed = {orig_name: renamed for orig_name, renamed, _ in orig_vars} if orig_vars else {}
    vals_by_renamed = {}
    for item in entries:
        if not (isinstance(item, list) and len(item) == 5 and item[0] == "define-fun"):
            continue
        raw_name = item[1]
        if not isinstance(raw_name, str) or raw_name.startswith("__"):
            continue
        renamed = orig_to_renamed.get(raw_name, verification.rename_var(raw_name))
        if renamed not in symbol_table:
            continue
        vals_by_renamed[renamed] = _eval_fp_node(item[4])

    out = np.zeros(len(symbol_table), dtype=np.float64)
    for idx, (renamed, var_type) in enumerate(symbol_table.items()):
        val = vals_by_renamed.get(renamed, 0.0)
        out[idx] = float(np.float32(val)) if var_type == Sort.Float32 else float(val)
    return out
