"""Chapter 12 checks: speculative decoding and MTP (style v2, 6 Dec 2026).

Every value in Chapter 12 (body, boxes, tables, figures, exercise answers) that is our
own arithmetic is computed and asserted here. Rows: sources/derived/ch12.md.

Inputs are sheet IDs only. Inputs that recompute.INPUTS does not carry are kept in
SHEET, each with its numbers.md ID; ch12_check_sheet() asserts each equals the
numbers.md Value cell. Example inputs used by the text (alpha, k, c) are labeled
as example inputs in the chapter.

USER RULE (6 Dec 2026): no numbers from our own drafter or E6 experiments; only
published numbers and arithmetic on them.
"""
import math
import os
import re

import sys

import recompute as rc

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ch11 as C11  # noqa: E402  (Chapter 11's DeepSeek byte model)

GB = rc.GB
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
S2K = 2048                       # Chapter 3's example context length
B193 = 193                       # Chapter 3's full batch (DER-CH03-SEQ-2K-H100)

# Sheet inputs not in recompute.INPUTS. Values exactly as in numbers.md.
SHEET = {
    "SLO-R1-INT-TPOT": 15,
    "PAP-EAGLE3-SGL-B2": 1.81,
    "PAP-EAGLE3-SGL-B16": 1.48,
    "PAP-EAGLE3-SGL-B64": 1.38,
    "PAP-EAGLE3-BS1-BASE": 158.34,
    "PAP-EAGLE3-BS1": 373.25,
    "PAP-DSV3-MTP-TPS": 1.8,
    "MOD-DSV3-HFTOTAL": 684_489_845_504,
}
RANGES = {"PAP-DSV3-MTP-ACC": (0.85, 0.90)}      # numbers.md: "85–90 | %"
# Proposed row (closing comment block of Chapter 12; MLPerf rules file, local copy
# sources/fulltext/inference_rules.adoc line 381: "|Reasoning (DeepSeek) |max_new_tokens |20000").
PROPOSED_ROWS = {"BEN-MLP-R1-MAXOUT": 20000}

# Proposed rows (closing comment block of the chapter): EAGLE-3 paper, Table 3.
BATCHES = [2, 4, 8, 16, 24, 32, 48, 56, 64]
PROPOSED = {
    "PAP-EAGLE3-SGL-ROW": [1.81, 1.82, 1.62, 1.48, 1.39, 1.32, 1.38, 1.34, 1.38],
    "PAP-EAGLE1-SGL-ROW": [1.40, 1.38, 1.23, 1.02, 0.93, 0.94, 0.88, 0.99, 0.99],
}


def I(key):
    if key in rc.INPUTS:
        return rc.INPUTS[key]
    return SHEET[key]


def _sheet_values():
    vals = {}
    for line in open(os.path.join(ROOT, "sources", "numbers.md"), encoding="utf-8"):
        m = re.match(r"\|\s*((?:HW|MOD|BEN|PAP|SLO|SYS)-[A-Z0-9-]+)\s*\|\s*([^|]+?)\s*\|", line)
        if m:
            vals[m.group(1)] = m.group(2)
    return vals


def ch12_check_sheet():
    """Local SHEET values equal their numbers.md Value cells; the proposed row agrees
    with the three EAGLE-3 batch points that already have IDs; the text's source file says it."""
    vals = _sheet_values()
    for k, v in SHEET.items():
        assert k in vals, k
        assert math.isclose(float(vals[k].replace(",", "")), v, rel_tol=1e-9), (k, vals[k], v)
    assert vals["PAP-DSV3-MTP-ACC"].replace("–", "-") == "85-90"
    row = dict(zip(BATCHES, PROPOSED["PAP-EAGLE3-SGL-ROW"]))
    assert row[2] == I("PAP-EAGLE3-SGL-B2") and row[16] == I("PAP-EAGLE3-SGL-B16")
    assert row[64] == I("PAP-EAGLE3-SGL-B64")
    txt = open(os.path.join(ROOT, "sources", "fulltext", "2503.01840.txt"), encoding="utf-8").read()
    flat = " ".join(txt.split())
    assert "EAGLE 1.40x 1.38x 1.23x 1.02x 0.93x 0.94x 0.88x 0.99x 0.99x" in flat
    assert "EAGLE-3 1.81x 1.82x 1.62x 1.48x 1.39x 1.32x 1.38x 1.34x 1.38x" in flat
    return len(SHEET)


# ---------------------------------------------------------------------------
# Chapter 3's full-batch step (Llama-3.1-8B BF16, one H100, B = 193, 2,048 tokens)
# ---------------------------------------------------------------------------
def _step_b193():
    w = rc.der_pmm_l8b() * rc.BF16 / GB
    kv = B193 * S2K * rc.der_kv_l8b() / GB
    t_mem = (w + kv) / I("HW-H100SXM-BW")                                       # ms
    t_comp = B193 * 2 * rc.der_pmm_l8b() / (I("HW-H100SXM-BF16") * 1e12) * 1e3   # ms
    return w + kv, t_mem, t_comp


def ch12_spare_compute():
    """Chapter 3's full batch, by the frozen step rule (NOTATION, 6 Dec 2026: step = sum of kernels).
    DER-CH12-SPARE-B193 (17.0 ms of the 19.9 ms step with idle tensor cores), DER-CH12-IDLE-SHARE-B193
    (85%), DER-CH12-MM-SPARE-B193 (1.55 ms: the only idle math a verify position can use for free sits
    inside the weight-matmul kernel, 4.48 − 2.93 ms; the rest is inside the attention kernel),
    DER-CH12-TCOMP-B193-K4 (14.6 ms of matmul math at k = 4), DER-CH12-VERIFY-ROOM-B193 (1.5 positions
    per request before the weight matmuls reach their ridge: 295 / 193), DER-CH12-KMAX-B193 (0: no draft
    token rides free), DER-CH12-VERIFY-ROOM-OVL (6.8: the perfect-overlap floor, 19.95 / 2.93),
    DER-CH12-STEP-B193-K1 (21.3 ms) and DER-CH12-STEP-B193-K4 (30.1 ms), DER-CH12-STEP-RATIO-B193-K4
    (1.51x a plain step), DER-CH12-GAIN-B193-K4 (2.2x at alpha 0.8, tau 3.36, draft cost left out)."""
    byt, tm, tc = _step_b193()
    assert round(byt, 1) == 66.8 and round(tm, 1) == 19.9 and round(tc, 2) == 2.93
    spare = tm - tc
    assert round(spare, 1) == 17.0, spare
    idle = 1 - tc / tm
    assert round(idle * 100) == 85, idle
    w = rc.der_pmm_l8b() * rc.BF16 / GB / I("HW-H100SXM-BW")                     # 4.48 ms
    kv = tm - w                                                                   # 15.47 ms
    assert round(w - tc, 2) == 1.55
    assert round(5 * tc, 1) == 14.6
    room = w / tc
    assert round(room, 1) == 1.5, room
    assert max([k for k in range(0, 20) if (k + 1) * tc <= w]) == 0
    assert round(tm / tc, 1) == 6.8                                               # overlap floor only

    def step(k):
        return max((k + 1) * tc, w) + kv                                         # attention stays memory-bound
    assert round(step(1), 1) == 21.3 and round(step(4), 1) == 30.1
    assert round(step(4) / tm, 2) == 1.51
    assert round(tau(0.8, 4) * tm / step(4), 1) == 2.2
    return spare


def ch12_ridge_tokens():
    """Try it 'Room at batch 64': DER-CH12-TOK-B64-K3 (256 tokens), DER-CH12-RIDGE-SHARE-B64-K3 (87%).
    DER-CH12-B-RIDGE-K3 (73.8 requests): B (k + 1) = ridge batch at BF16 with k = 3."""
    ridge = rc.I("HW-H100SXM-BF16") / rc.I("HW-H100SXM-BW")          # FLOP/byte (DER-RIDGE-H100SXM)
    bmax = ridge * rc.BF16 / 2                                         # DER-CH03-BMAX-H100, 295
    assert round(bmax) == 295
    tok = 64 * (3 + 1)
    assert tok == 256
    share = (2 * tok / rc.BF16) / ridge
    assert round(share * 100) == 87, share
    b_ridge = bmax / 4
    assert round(b_ridge, 1) == 73.8 and round(b_ridge) == 74
    return b_ridge


# ---------------------------------------------------------------------------
# Core laws
# ---------------------------------------------------------------------------
def tau(alpha, k):
    return (1 - alpha ** (k + 1)) / (1 - alpha)


def ch12_exactness():
    """Core law worked use, p = (0.6, 0.4), q = (0.9, 0.1): DER-CH12-EXACT-ALPHA (0.7), residual (0, 1),
    output = p. Exercise 3, p = (0.5, 0.5), q = (0.8, 0.2): DER-CH12-EX3-ALPHA (0.7), residual (0, 1)."""
    def run(p, q):
        a = sum(min(x, y) for x, y in zip(p, q))
        res = [max(0.0, x - y) for x, y in zip(p, q)]
        res = [r / sum(res) for r in res]
        out = [min(x, y) + (1 - a) * r for x, y, r in zip(p, q, res)]
        return a, res, out
    a, res, out = run([0.6, 0.4], [0.9, 0.1])
    assert round(a, 6) == 0.7 and res == [0.0, 1.0]
    assert all(math.isclose(o, t) for o, t in zip(out, [0.6, 0.4]))
    a3, res3, out3 = run([0.5, 0.5], [0.8, 0.2])
    assert round(a3, 6) == 0.7 and res3 == [0.0, 1.0]
    assert all(math.isclose(o, t) for o, t in zip(out3, [0.5, 0.5]))
    return a


def ch12_expected_tokens():
    """Core law worked use (example inputs alpha 0.8, k 4, c 0.05): DER-CH12-TAU-A08-K4 (3.36),
    DER-CH12-SPEEDUP-A08-K4 (2.80). MTP check: DER-CH12-MTP-TAU (1.85-1.90).
    Cap at alpha 0.6: DER-CH12-TAU-CAP-A06 (2.5)."""
    t = tau(0.8, 4)
    assert round(t, 2) == 3.36, t
    assert round(t / (1 + 4 * 0.05), 1) == 2.8
    lo, hi = RANGES["PAP-DSV3-MTP-ACC"]
    assert round(tau(lo, 1), 2) == 1.85 and round(tau(hi, 1), 2) == 1.90
    assert tau(lo, 1) > I("PAP-DSV3-MTP-TPS")
    cap = 1 / (1 - 0.6)
    assert round(cap, 2) == 2.5 and all(tau(0.6, k) < cap for k in range(1, 50))
    return t


def ch12_try_draft_length():
    """Try it (example inputs alpha 0.7, c 0.05): DER-CH12-TRY-TAU-K4 (2.77), DER-CH12-TRY-TAU-K8 (3.20),
    DER-CH12-TRY-SPD-K4 (2.31), DER-CH12-TRY-SPD-K8 (2.28)."""
    t4, t8 = tau(0.7, 4), tau(0.7, 8)
    s4, s8 = t4 / (1 + 4 * 0.05), t8 / (1 + 8 * 0.05)
    assert (round(t4, 2), round(t8, 2), round(s4, 2), round(s8, 2)) == (2.77, 3.20, 2.31, 2.28)
    assert s8 < s4
    return s4


def ch12_drift_and_breakeven():
    """Try it 'A quiet loss' (example inputs k 4, c 0.05): alpha 0.8 -> 0.6 gives DER-CH12-DRIFT-TAU (3.36 -> 2.31)
    and DER-CH12-DRIFT-SPD (2.8x -> 1.9x). Break-even draft cost at alpha 0.7, k 4: DER-CH12-BREAKEVEN-C
    (0.44): speed-up = 1 when 1 + 4c = tau. EAGLE-1's lowest point: PAP-EAGLE1-SGL-ROW 0.88x at batch 48."""
    t0, t1 = tau(0.8, 4), tau(0.6, 4)
    s0, s1 = t0 / 1.2, t1 / 1.2
    assert (round(t0, 2), round(t1, 2), round(s0, 1), round(s1, 1)) == (3.36, 2.31, 2.8, 1.9), (t1, s1)
    c = (tau(0.7, 4) - 1) / 4
    assert round(c, 2) == 0.44, c
    row = dict(zip(BATCHES, PROPOSED["PAP-EAGLE1-SGL-ROW"]))
    assert min(row.values()) == 0.88 and row[48] == 0.88
    return s1


def ch12_exercises():
    """DER-CH12-EX1-TAU (2.18): alpha 0.6, k 3. DER-CH12-EX2-SPD (2.4): tau 3.0, step cost 1.25."""
    e1 = tau(0.6, 3)
    assert round(e1, 2) == 2.18, e1
    e2 = 3.0 / 1.25
    assert round(e2, 2) == 2.4
    return e1


# ---------------------------------------------------------------------------
# DeepSeek-V3 / R1
# ---------------------------------------------------------------------------
def moe_bytes(tokens):
    """Chapter 11's byte model (GB per decode step, FP8 checkpoint with LM head and routers in BF16):
    DER-CH11-ALW-DSV3-GB + coverage(tokens) x DER-CH11-ROUT-DSV3-GB, KV left out."""
    return C11.ds_bytes(tokens)


def moe_verify_ratio(batch, positions=2):
    return moe_bytes(positions * batch) / moe_bytes(batch)


def ch12_moe_verify():
    """Chapter 11 byte model. DER-CH12-MOE-COV-2TOK (6.2%), DER-CH12-MOE-B1-2TOK-GB (57.5 GB),
    DER-CH12-MOE-RATIO-B1 (1.53), DER-CH12-MOE-SPD-B1 (1.21-1.25, "about 1.2x"),
    DER-CH12-MOE-PEAK (1.72, near batch 4-5), DER-CH12-MOE-SPD-PEAK (1.07-1.10),
    DER-CH12-MOE-SPD-B256 (1.85-1.90), DER-CH12-MOE-B16-VS-B1 (7.4 = 277.7 / 37.66)."""
    frac = I("MOD-DSV3-ACTEXP") / I("MOD-DSV3-EXPERTS")
    assert round(moe_bytes(1), 2) == 37.66                           # DER-CH03-WREAD-DSV3-FP8
    assert round((1 - (1 - frac) ** 2) * 100, 1) == 6.2
    assert round(moe_bytes(2), 1) == 57.5
    r1 = moe_verify_ratio(1)
    assert round(r1, 2) == 1.53, r1
    lo, hi = RANGES["PAP-DSV3-MTP-ACC"]
    s_lo, s_hi = tau(lo, 1) / r1, tau(hi, 1) / r1
    assert (round(s_lo, 2), round(s_hi, 2)) == (1.21, 1.25), (s_lo, s_hi)
    curve = {b: moe_verify_ratio(b) for b in range(1, 600)}
    bpk = max(curve, key=curve.get)
    assert bpk in (4, 5) and round(curve[bpk], 2) == 1.72 and round(curve[4], 2) == 1.72
    assert (round(tau(lo, 1) / curve[bpk], 2), round(tau(hi, 1) / curve[bpk], 2)) == (1.07, 1.10)
    r256 = curve[256]
    assert round(r256, 3) == 1.000
    assert (round(tau(lo, 1) / r256, 2), round(tau(hi, 1) / r256, 2)) == (1.85, 1.90)
    assert round(moe_bytes(16), 1) == 277.7
    assert round(moe_bytes(16) / moe_bytes(1), 1) == 7.4
    return r1


def ch12_r1_batch_cap():
    """DeepSeek-R1 on eight H200s, Chapter 11's realistic DP-attention layout, by the sum rule with the
    MLA attention kernel compute-bound (Chapter 11, DER-CH11-ATTN-X): every verify position adds its own
    attention math, which no amount of batch hides.
    One token per step: DER-CH11-BMAX-INT-DP8 (33 users within 15 ms). KV room DER-CH11-KVROOM-DP8
    (149.6 GB) holds DER-CH11-SEQ-DP8 (426 sequences), which no longer binds.
    27 ms budget (15 ms x 1.8): DER-CH12-R1-USERS-K1 (298 users with DeepSeek's one draft, two positions),
    DER-CH12-R1-USERS-K3 (149 users if every request verifies MLPerf's four positions and tau stays 1.8),
    DER-CH12-R1-RATIO-K1 (9.0x 33) and DER-CH12-R1-RATIO-K3 (4.5x), DER-CH12-R1-STEP-426-K3 (38.9 ms: the
    old 426-user plan), DER-CH12-R1-TAU-NEEDED (1.8: tau the slowest requests must keep).
    Pooled best case (every weight byte read once): DER-CH11-BMAX-INT (54) to DER-CH12-R1-POOL-K1 (444)
    or DER-CH12-R1-POOL-K3 (222)."""
    n = 8
    b1 = C11.dp_bmax(n, I("SLO-R1-INT-TPOT"))
    assert b1 == 33
    seq = math.floor(C11.dp_room_gb(n) / C11.ds_kvseq_gb())
    assert seq == 426 and round(C11.dp_room_gb(n), 1) == 149.6
    budget = I("SLO-R1-INT-TPOT") * I("PAP-DSV3-MTP-TPS")
    k1 = max(b for b in range(1, seq + 1) if C11.dp_step_ms(b, n, 2) <= budget)
    k3 = max(b for b in range(1, seq + 1) if C11.dp_step_ms(b, n, 4) <= budget)
    assert (k1, k3) == (298, 149), (k1, k3)
    assert round(k1 / b1, 1) == 9.0 and round(k3 / b1, 1) == 4.5
    assert round(C11.dp_step_ms(seq, n, 4), 1) == 38.9 and round(C11.dp_step_ms(seq, n, 2), 1) == 29.7
    need = C11.dp_step_ms(k1, n, 2) / I("SLO-R1-INT-TPOT")
    assert round(need, 1) == 1.8
    # weights stay far below the FP8 ridge; it is the attention kernel that binds
    ridge = I("HW-H200SXM-FP8") / I("HW-H200SXM-BW")
    assert round(ridge) == 412
    pk1 = max(b for b in range(1, 771) if C11.ds_step_ms(b, positions=2) <= budget)
    pk3 = max(b for b in range(1, 771) if C11.ds_step_ms(b, positions=4) <= budget)
    assert max(b for b in range(1, 771) if C11.ds_step_ms(b) <= I("SLO-R1-INT-TPOT")) == 54
    assert (pk1, pk3) == (444, 222), (pk1, pk3)
    return k1


def ch12_moe_attention():
    """Figure 12.4 is weights only. With the MLA attention kernel (compute-bound on an H200) at
    SYS-DS-KVLEN tokens of context, pooled eight H200s: a two-position verify step at batch 256 costs
    DER-CH12-MOE-ATTN-RATIO-B256 (1.14x a plain step), so MTP's net gain settles at
    DER-CH12-MOE-ATTN-SPD-B256 (1.63-1.67x) instead of 1.85-1.90x."""
    r = C11.ds_step_ms(256, positions=2) / C11.ds_step_ms(256)
    lo, hi = RANGES["PAP-DSV3-MTP-ACC"]
    assert round(r, 2) == 1.14
    assert (round(tau(lo, 1) / r, 2), round(tau(hi, 1) / r, 2)) == (1.63, 1.67)
    return r


def ch12_reasoning_cap():
    """Reasoning output length (proposed: BEN-MLP-R1-MAXOUT, MLPerf rules: DeepSeek-R1 max_new_tokens
    20,000, against BEN-MLP-L8B-MAXOUT 128 for Llama-3.1-8B). One answer at the cap:
    DER-CH12-R1-CAP-MIN (5.0 minutes at the 15 ms interactive TPOT), DER-CH12-R1-CAP-KV-GB (1.41 GB of
    MLA cache at 68.6 KiB per token), DER-CH12-R1-CAP-USD (about 0.2 cents, $0.0020, priced at the floor that
    runs at that same 15 ms: Chapter 11's 32 H200s with DP attention, DER-CH11-AGG-INT-DP32 5,567 tokens/s per
    GPU, DER-CH11-COST-INT-DP32 $0.10 per million), DER-CH12-R1-CAP-X (156x a 128-token answer).
    S8 fix (triage M15): the old value, $0.0053, priced the 15 ms answer at the 80 ms server row ($0.26)."""
    cap = PROPOSED_ROWS["BEN-MLP-R1-MAXOUT"]
    mins = cap * I("SLO-R1-INT-TPOT") / 1e3 / 60
    kv = cap * rc.der_kv_dsv3() / GB
    b32 = C11.dp_bmax(32, I("SLO-R1-INT-TPOT"))                       # DER-CH11-BMAX-INT-DP32
    ts = b32 * 1e3 / C11.dp_step_ms(b32, 32) / 32                     # DER-CH11-AGG-INT-DP32
    assert b32 == 2672 and round(ts) == 5567 and round(C11._cost(ts), 2) == 0.10
    usd = cap * I("CONV-GPU-PRICE-2") / (ts * 3600)
    assert mins == 5.0 and round(kv, 2) == 1.41 and round(usd, 4) == 0.0020, (mins, kv, usd)
    assert round(cap / 128) == 156
    # the old mismatch, kept as a check: the 80 ms server row gives $0.0053, 2.6 times as much
    ts_srv = 426 * 1e3 / C11.dp_step_ms(426, 8) / 8                   # DER-CH11-AGG-SRV-DP8
    assert round(cap * I("CONV-GPU-PRICE-2") / (ts_srv * 3600), 4) == 0.0053
    return usd


def ch12_mtp_charge():
    """S8 fix (triage M9): charge the MTP module's own reads. DER-CH12-MTP-STEP-MS (0.35 ms per draft step):
    DER-CH12-MTP-PARAMS (13.46 B) at one byte per parameter (FP8 checkpoint), read once per draft step and
    spread evenly over eight H200s (HW-H200SXM-BW). An estimate: it ignores the BF16 head copy and any
    replication under DP attention. Share of the 27 ms budget: 1.3% for one draft, 3.9% for three.
    Charged against the 27 ms budget on Chapter 11's eight-H200 DP-attention floor:
    DER-CH12-R1-USERS-K1-MTP (281 users, one draft, two positions; was 298 uncharged) and
    DER-CH12-R1-USERS-K3-MTP (124 users, MLPerf's three drafts, four positions; was 149).
    Ratios to the 33-user floor without MTP: DER-CH12-R1-RATIO-K1-MTP (8.5x), DER-CH12-R1-RATIO-K3-MTP (3.8x).
    TPOT-only ceilings."""
    mtp_b = I("MOD-DSV3-HFTOTAL") - rc.der_par_dsv3()
    ms = mtp_b / (8 * I("HW-H200SXM-BW") * 1e12) * 1e3
    assert round(ms, 2) == 0.35, ms
    budget = I("SLO-R1-INT-TPOT") * I("PAP-DSV3-MTP-TPS")
    assert round(ms / budget * 100, 1) == 1.3 and round(3 * ms / budget * 100, 1) == 3.9
    seq = math.floor(C11.dp_room_gb(8) / C11.ds_kvseq_gb())
    k1 = max(b for b in range(1, seq + 1) if C11.dp_step_ms(b, 8, 2) + ms <= budget)
    k3 = max(b for b in range(1, seq + 1) if C11.dp_step_ms(b, 8, 4) + 3 * ms <= budget)
    assert (k1, k3) == (281, 124), (k1, k3)
    b1 = C11.dp_bmax(8, I("SLO-R1-INT-TPOT"))
    assert b1 == 33 and round(k1 / b1, 1) == 8.5 and round(k3 / b1, 1) == 3.8
    return ms


def ch12_long_context_room():
    """Long context at batch 64 (Llama-3.1-8B BF16, one H100), sum rule. DER-CH12-ROOM-B64-SHORT (4.6
    verify positions per request before the weight matmuls reach their ridge: 295 / 64; true at any
    context). Past that room each position costs matmul time, and long context dilutes it:
    DER-CH12-B64-S8K-K4-PCT (1.5%: a five-position verify step at 8,192 tokens of context, 25.4 against
    25.0 ms; attention stays memory-bound, 20 FLOP/byte at five positions) against
    DER-CH12-B64-S512-K4-PCT (6.5% at 512 tokens)."""
    short = rc.I("HW-H100SXM-BF16") / rc.I("HW-H100SXM-BW") / 64
    assert round(short, 1) == 4.6
    pmm, kv = rc.der_pmm_l8b(), rc.der_kv_l8b()
    F, BW = I("HW-H100SXM-BF16") * 1e12, I("HW-H100SXM-BW") * 1e12
    w = pmm * rc.BF16 / BW
    attn = 4 * I("MOD-L8B-LAYERS") * I("MOD-L8B-HEADS") * I("MOD-L8B-HEADDIM")

    def step(b, s_, pos):
        mm = max(b * pos * 2 * pmm / F, w)
        at = max(b * pos * attn * s_ / F, b * s_ * kv / BW)
        return mm + at
    r8 = step(64, 8192, 5) / step(64, 8192, 1)
    r5 = step(64, 512, 5) / step(64, 512, 1)
    assert round((r8 - 1) * 100, 1) == 1.5 and round(step(64, 8192, 1) * 1e3, 1) == 25.0
    assert round(step(64, 8192, 5) * 1e3, 1) == 25.4 and round((r5 - 1) * 100, 1) == 6.5, (r8, r5)
    assert step(64, 8192, 4) == step(64, 8192, 1)                   # four positions ride free
    return r8


def ch12_deepseek_targets():
    """DER-CH12-R1-INT-RATE (66.7 tokens/s per request) from the 15 ms TPOT;
    DER-CH12-R1-STEP-BUDGET (27 ms): 15 ms x 1.8 tokens per step (the 1.8x speed-up bounds tau from below).
    DER-CH12-MTP-PARAMS (13.46 B): HF safetensors total minus the 61-layer main model."""
    rate = 1000 / I("SLO-R1-INT-TPOT")
    assert round(rate, 1) == 66.7
    budget = I("SLO-R1-INT-TPOT") * I("PAP-DSV3-MTP-TPS")
    assert round(budget) == 27
    mtp = (I("MOD-DSV3-HFTOTAL") - rc.der_par_dsv3()) / 1e9
    assert round(mtp, 2) == 13.46, mtp
    return budget


# ---------------------------------------------------------------------------
# Reading the numbers and What it's worth
# ---------------------------------------------------------------------------
def ch12_worth():
    """DER-CH12-B1-RATIO (2.36x): 373.25 / 158.34 tokens/s per request (EAGLE-3 Table 4).
    DER-CH12-COST-B1-BASE ($3.51) and DER-CH12-COST-B1-EAGLE3 ($1.49) per million output tokens at
    $2 per GPU-hour (CONV-GPU-PRICE-2 = SYS-DS-GPUHR-PRICE). DER-CH12-COSTCUT-B2 (45%) and
    DER-CH12-COSTCUT-B64 (28%): 1 - 1 / gain."""
    price = I("SYS-DS-GPUHR-PRICE")
    base, spec = I("PAP-EAGLE3-BS1-BASE"), I("PAP-EAGLE3-BS1")
    assert round(spec / base, 2) == 2.36
    c0 = price / (base * 3600) * 1e6
    c1 = price / (spec * 3600) * 1e6
    assert (round(c0, 2), round(c1, 2)) == (3.51, 1.49), (c0, c1)
    cut2 = 1 - 1 / I("PAP-EAGLE3-SGL-B2")
    cut64 = 1 - 1 / I("PAP-EAGLE3-SGL-B64")
    assert round(cut2 * 100) == 45 and round(cut64 * 100) == 28
    cut1 = 1 - base / spec                                   # DER-CH12-COSTCUT-B1 (58%)
    assert round(cut1 * 100) == 58
    assert round((1 - 1 / 1.5) * 100) == 33                  # DER-CH12-TRY-COSTCUT (Try it, example input 1.5x)
    return c1
