"""Chapter 7 checks: how inference works.

Every derived number in the text, boxes, figures, exercises and answers of
Chapter 7 is computed and asserted here. Rows live in sources/derived/ch07.md
(DER-CH07-*).

Inputs come from rc.I(...) (recompute.INPUTS) or, for sheet rows that are not in
INPUTS, from sheet(ID), which reads the value cell of that row in
sources/numbers.md, so a sheet change shows up here as a failed assert.
NIM_LAT holds the TTFT and ITL columns of NVIDIA's NIM table; throughputs come from the
verified sheet rows BEN-NIM-L8B-H100-FP8-C*.
EXAMPLE holds labeled example inputs (never measurements).
"""
import math
import os
import re

import recompute as rc

GB = 1e9
BF16 = 2.0
_NUMBERS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "sources", "numbers.md")


def sheet(id_: str):
    """Value cell of a numbers.md row. Returns a float, or a (lo, hi) tuple for a range."""
    for line in open(_NUMBERS, encoding="utf-8"):
        if line.startswith(f"| {id_} |"):
            cell = line.split("|")[2].strip().lstrip("~").replace(",", "")
            parts = re.split(r"\s*[–-]\s*", cell)
            vals = [float(p) for p in parts]
            return vals[0] if len(vals) == 1 else tuple(vals)
    raise KeyError(id_)


# NVIDIA NIM 1.8.0, Llama-3.1-8B-Instruct, 1 x H100 80G, fp8 TP1, 1000 in / 1000 out.
# TTFT and ITL (ms) from the same rows; the throughput (output tokens/s for the GPU) is read
# from each sheet row BEN-NIM-L8B-H100-FP8-C<n> (all verified, numbers.md).
NIM_LAT = {1: (19.03, 4.53), 5: (55.87, 4.8), 25: (268.42, 5.84), 50: (414.87, 7.26),
           100: (615.16, 10.04), 150: (885.53, 14.14), 200: (1258.79, 16.02), 250: (1885.04, 19.68)}
S_IN_NIM, S_OUT_NIM = 1000, 1000

EXAMPLE = {
    "little_rate": 40.0,      # requests/s, Core law worked use (example input)
    "little_e2e": 5.0,        # s, mean E2E (example input)
    "worth_load": 100.0,      # requests/s of 1,000-in / 1,000-out traffic (What it's worth)
    "budget_out": 256,        # output tokens, Worked numbers latency budget
    "ex5_rate": 8.0, "ex5_n": 1000, "ex5_good": 930,   # Exercise 5
}


def nim_rows():
    """All eight rows of the H100 FP8 1000/1000 table, sorted by concurrency."""
    rows = {c: (t, i, sheet(f"BEN-NIM-L8B-H100-FP8-C{c}")) for c, (t, i) in NIM_LAT.items()}
    assert rows[1][2] == 220.1 and rows[50][2] == 6514.66 and rows[200][2] == 11553.34
    return dict(sorted(rows.items()))


def e2e_s(ttft_ms, itl_ms, s_out=S_OUT_NIM):
    """E2E = TTFT + (s_out - 1) * TPOT, with the mean ITL standing in for TPOT."""
    return (ttft_ms + (s_out - 1) * itl_ms) / 1000


def _pmm():
    return rc.I("MOD-L8B-PARAMS") - rc.I("MOD-L8B-VOCAB") * rc.I("MOD-L8B-HIDDEN")


def _lmhead():
    return rc.I("MOD-L8B-VOCAB") * rc.I("MOD-L8B-HIDDEN")


def _kv_tok():
    return 2 * rc.I("MOD-L8B-LAYERS") * rc.I("MOD-L8B-KVHEADS") * rc.I("MOD-L8B-HEADDIM") * BF16


def _attn_per_ctx():
    """Attention FLOPs a decode token spends per token of context: 4 L n_h d_h."""
    return 4 * rc.I("MOD-L8B-LAYERS") * rc.I("MOD-L8B-HEADS") * rc.I("MOD-L8B-HEADDIM")


F = lambda: rc.I("HW-H100SXM-BF16") * 1e12          # noqa: E731
BW = lambda: rc.I("HW-H100SXM-BW") * 1e12            # noqa: E731


# ---------------------------------------------------------------------------
# Hook and Introduction: NVIDIA's NIM table
# ---------------------------------------------------------------------------
def ch07_hook_nim():
    """DER-CH07-NIM-TTFT-X (32x: TTFT at 100 streams over one stream),
    DER-CH07-NIM-C100-PERREQ (94 tokens/s per request at 100 streams)."""
    r = nim_rows()
    x = r[100][0] / r[1][0]
    perreq = S_OUT_NIM / e2e_s(r[100][0], r[100][1])
    assert round(x, 1) == 32.3, x
    assert round(perreq) == 94, perreq
    # Chapter 1's 43x (DER-CH01-BATCH-RATIO-NIM) is the same table's throughput ratio
    assert round(r[100][2] / r[1][2]) == 43
    return x


# ---------------------------------------------------------------------------
# The problem: implied per-user rates and DeepSeek's own service speed
# ---------------------------------------------------------------------------
def ch07_problem_rates():
    """DER-CH07-L8B-SRV-RATE (10 tokens/s per request at 100 ms TPOT),
    DER-CH07-R1-INT-RATE (66.7 at 15 ms), DER-CH07-DS-TPOT-HI (50 ms) and
    DER-CH07-DS-TPOT-LO (45.5 ms) from SYS-DS-SPEED (20-22 tokens/s per request)."""
    srv = 1000 / sheet("SLO-L8B-SRV-TPOT")
    r1 = 1000 / sheet("SLO-R1-INT-TPOT")
    lo_rate, hi_rate = sheet("SYS-DS-SPEED")
    ds_hi, ds_lo = 1000 / lo_rate, 1000 / hi_rate
    assert srv == 10 and round(r1, 1) == 66.7
    assert ds_hi == 50 and round(ds_lo, 1) == 45.5
    # DeepSeek's speed passes R1's server TPOT (80 ms) and fails its interactive one (15 ms)
    assert ds_hi < sheet("SLO-R1-SRV-TPOT") and ds_lo > sheet("SLO-R1-INT-TPOT")
    return ds_lo


# ---------------------------------------------------------------------------
# Worked numbers: latency budget, batch 1, 2,048 in, 256 out, BF16, H100
# ---------------------------------------------------------------------------
def budget():
    """DER-CH07-PMM-NOLM (6.98 B), DER-CH07-PREFILL-MM-2K (28.9 ms),
    DER-CH07-PREFILL-ATTN-2K (1.1 ms, causal), DER-CH07-TTFT-FLOOR-2K (30.0 ms),
    DER-CH07-STEP-B1-MEAN (4.57 ms, weights plus mean KV over the 255 steps),
    DER-CH07-E2E-FLOOR (1.19 s), DER-CH07-DECODE-SHARE (97%)."""
    s_in, s_out = 2048, EXAMPLE["budget_out"]
    L, nh, dh = rc.I("MOD-L8B-LAYERS"), rc.I("MOD-L8B-HEADS"), rc.I("MOD-L8B-HEADDIM")
    pmm_nolm = _pmm() - _lmhead()
    t_mm = 2 * pmm_nolm * s_in / F() * 1e3
    t_attn = 2 * L * nh * dh * s_in**2 / F() * 1e3          # causal: half of 4 S^2 n_h d_h per layer
    ttft = t_mm + t_attn
    t_w = _pmm() * BF16 / BW() * 1e3
    steps = [t_w + s * _kv_tok() / BW() * 1e3 for s in range(s_in + 1, s_in + s_out)]   # 255 steps
    mean_step = sum(steps) / len(steps)
    e2e = (ttft + sum(steps)) / 1e3
    share = sum(steps) / 1e3 / e2e
    assert len(steps) == 255
    assert round(pmm_nolm / 1e9, 2) == 6.98
    assert round(t_mm, 1) == 28.9 and round(t_attn, 1) == 1.1 and round(ttft, 1) == 30.0
    assert round(mean_step, 2) == 4.57, mean_step
    assert round(e2e, 2) == 1.19, e2e
    assert round(share * 100) == 97
    # TTFT floor sits far inside MLPerf's interactive 500 ms; the 30 ms prefill is not a queue
    assert ttft < sheet("SLO-L8B-INT-TTFT")
    return ttft, mean_step, e2e


# ---------------------------------------------------------------------------
# Core law L8: FLOP and byte counting
# ---------------------------------------------------------------------------
def counting():
    """DER-CH07-ATTN-PER-CTX (524,288 FLOPs per token of context), DER-CH07-S-CROSS-DEC
    (28,629 tokens: attention FLOPs = matmul FLOPs for one decode token),
    DER-CH07-KV-EQ-W (114,500 tokens of B.S: KV reads = BF16 weight reads),
    DER-CH07-KV-EQ-B2K (56 requests at 2,048), DER-CH07-ATTN-2K-GFLOP (1.07),
    DER-CH07-ATTN-2K-PCT (7%)."""
    a = _attn_per_ctx()
    flop_mm = 2 * _pmm()
    s_cross = flop_mm / a
    kv_eq = _pmm() * BF16 / _kv_tok()
    b_eq = kv_eq / 2048
    a2k = a * 2048 / 1e9
    pct = a * 2048 / flop_mm * 100
    assert a == 524_288
    assert round(s_cross) == 28_629, s_cross
    # Chapter 5's causal prefill crossing (DER-CH05-S-CROSS, 57,258) is twice this
    assert round(2 * s_cross) == 57_258
    assert round(kv_eq, -2) == 114_500, kv_eq
    assert round(b_eq) == 56
    assert round(a2k, 2) == 1.07 and round(pct) == 7
    return s_cross, kv_eq


def step_parts(B, S):
    """(weights ms, KV ms, compute ms incl. attention) for one decode step, BF16, H100."""
    w = _pmm() * BF16 / BW() * 1e3
    kv = B * S * _kv_tok() / BW() * 1e3
    comp = B * (2 * _pmm() + _attn_per_ctx() * S) / F() * 1e3
    return w, kv, comp


FIG2_CASES = [(1, 2048), (64, 2048), (193, 2048), (8, 32768)]


def step_table():
    """Figure 7.2 values. DER-CH07-KV-B1-S2K (0.080 ms), DER-CH07-COMP-B1-S2K (0.016 ms),
    DER-CH07-COMP-B64-S2K (1.04 ms incl. attention), DER-CH07-COMP-B193-S2K (3.14 ms),
    DER-CH07-KV-B8-S32K (10.3 ms), DER-CH07-KVGB-B8-S32K (34.4 GB),
    DER-CH07-COMP-B8-S32K (0.26 ms), DER-CH07-STEP-B8-S32K (14.7 ms).
    The B = 64 KV time is DER-CH03-TKV-B64-S2K (5.13 ms); the B = 193 total is
    DER-CH03-STEP-B193-S2K (19.9 ms)."""
    out = {c: step_parts(*c) for c in FIG2_CASES}
    w, kv1, c1 = out[(1, 2048)]
    _, kv64, c64 = out[(64, 2048)]
    _, kv193, c193 = out[(193, 2048)]
    _, kv8, c8 = out[(8, 32768)]
    assert round(w, 2) == 4.48
    assert round(kv1, 3) == 0.080 and round(c1, 3) == 0.016
    assert round(kv64, 2) == 5.13 and round(c64, 2) == 1.04
    assert round(w + kv193, 1) == 19.9 and round(c193, 2) == 3.14
    assert round(kv8, 1) == 10.3 and round(c8, 2) == 0.26
    assert round(8 * 32768 * _kv_tok() / GB, 1) == 34.4
    assert round(w + kv8, 1) == 14.7
    # memory binds in every case, kernel by kernel (NOTATION, frozen 6 Dec 2026: step = sum of kernels,
    # each max(compute, memory)). Weight matmuls: B x 15.17 us of math under the weight read; attention:
    # its math under its KV read. So the step is the sum of the two memory times.
    for c, (ww, kk, cc) in out.items():
        b, s_ = c
        mm = b * 2 * _pmm() / F() * 1e3
        assert ww > mm and kk > cc - mm and ww + kk > cc, c
    # B = 64 at 32K would need 275 GB of KV: omitted, it does not fit
    assert round(64 * 32768 * _kv_tok() / GB) == 275
    return out


# ---------------------------------------------------------------------------
# Core law L9: Little's law for serving
# ---------------------------------------------------------------------------
def ch07_little_worked():
    """DER-CH07-LITTLE-INFLIGHT (200 requests at 40 req/s and 5 s, example inputs),
    DER-CH07-LITTLE-KV-GB (53.7 GB at 2,048 tokens each, over the 51.9 GB room)."""
    n = EXAMPLE["little_rate"] * EXAMPLE["little_e2e"]
    kv = n * 2048 * _kv_tok() / GB
    room = 0.85 * rc.I("HW-H100SXM-HBM") - rc.I("MOD-L8B-PARAMS") * BF16 / GB
    assert n == 200 and round(kv, 1) == 53.7
    assert round(room, 1) == 51.9 and kv > room
    return kv


def ch07_little_nim():
    """Try it: Little's law on NVIDIA's table. DER-CH07-NIM-C100-RATE (9.39 req/s),
    DER-CH07-NIM-C100-E2E (10.65 s), DER-CH07-NIM-C100-L (100.0); every row
    returns its concurrency within 1% (DER-CH07-NIM-LITTLE-MAXERR, 0.7%)."""
    r = nim_rows()
    ttft, itl, tput = r[100]
    lam = tput / S_OUT_NIM
    w = e2e_s(ttft, itl)
    n = lam * w
    assert round(lam, 2) == 9.39 and round(w, 2) == 10.65 and round(n) == 100
    worst = 0.0
    for c, (t, i, x) in r.items():
        est = x / S_OUT_NIM * e2e_s(t, i)
        worst = max(worst, abs(est - c) / c)
    assert worst < 0.01, worst
    assert round(worst * 100, 1) == 0.7
    return n


# ---------------------------------------------------------------------------
# Signature figure and "What it's worth": the operating point
# ---------------------------------------------------------------------------
def nim_curve():
    """Per-request and per-GPU tokens/s, and shares of the MLPerf interactive limits."""
    ttft_lim, tpot_lim = sheet("SLO-L8B-INT-TTFT"), sheet("SLO-L8B-INT-TPOT")
    out = []
    for c, (t, i, x) in nim_rows().items():
        out.append(dict(c=c, ttft=t, itl=i, gpu=x, req=S_OUT_NIM / e2e_s(t, i),
                        ttft_share=t / ttft_lim, itl_share=i / tpot_lim,
                        passes=(t <= ttft_lim and i <= tpot_lim)))
    return out


def operating_point():
    """DER-CH07-OP-C-LIMIT (50 streams: the most whose typical TTFT and ITL sit inside
    MLPerf's interactive limits), DER-CH07-OP-REQ-C50 (130 tokens/s per request),
    DER-CH07-OP-REQ-C200 (58), DER-CH07-ITL-MAX-SHARE (66%: the largest ITL in the
    table as a share of 30 ms), DER-CH07-TTFT-C100-SHARE (123%)."""
    cur = nim_curve()
    ok = [p for p in cur if p["passes"]]
    best = max(ok, key=lambda p: p["gpu"])
    top = max(cur, key=lambda p: p["gpu"])
    assert best["c"] == 50 and top["c"] == 200
    assert round(best["req"]) == 130 and round(top["req"]) == 58
    assert all(p["itl"] <= sheet("SLO-L8B-INT-TPOT") for p in cur)     # TPOT never binds
    assert round(max(p["itl_share"] for p in cur) * 100) == 66
    c100 = [p for p in cur if p["c"] == 100][0]
    assert round(c100["ttft_share"] * 100) == 123
    return best, top


def ch07_worth():
    """DER-CH07-COST-C50 ($0.085 per million output tokens), DER-CH07-COST-C200 ($0.048),
    DER-CH07-COST-RATIO (1.77x), DER-CH07-GPUS-C50 (16), DER-CH07-GPUS-C200 (9),
    DER-CH07-GPU-GAP-MONTH ($10,220 a month for the 7 extra GPUs), DER-CH07-USERS-RATIO (4x).
    Price: CONV-GPU-PRICE-2; load: 100 requests/s of 1,000-in / 1,000-out (example input)."""
    price = 2.0
    best, top = operating_point()
    cost = lambda x: price / (x * 3600) * 1e6          # noqa: E731
    c50, c200 = cost(best["gpu"]), cost(top["gpu"])
    tok = EXAMPLE["worth_load"] * S_OUT_NIM
    g50, g200 = math.ceil(tok / best["gpu"]), math.ceil(tok / top["gpu"])
    month = (g50 - g200) * price * 730
    assert round(c50, 3) == 0.085 and round(c200, 3) == 0.048
    assert round(c50 / c200, 2) == 1.77
    assert g50 == 16 and g200 == 9 and month == 10_220
    assert top["c"] / best["c"] == 4
    # Chapter 1's one-stream cost ($2.52, DER-CH01-COST-MTOK-NIM-C1) from the same table
    assert round(cost(220.1), 2) == 2.52
    return c50


# ---------------------------------------------------------------------------
# Benchmark box: MLPerf v5.1 Llama-3.1-8B per GPU
# ---------------------------------------------------------------------------
def ch07_mlperf_box():
    """DER-CH07-MLP-SRV-OFF (88%) and DER-CH07-MLP-INT-OFF (83%): per-GPU server and
    interactive over offline, best row in each scenario (three different systems)."""
    off, srv, intr = sheet("BEN-MLP51-L8B-OFF"), sheet("BEN-MLP51-L8B-SRV"), sheet("BEN-MLP51-L8B-INT")
    a, b = srv / off, intr / off
    assert round(a * 100) == 88 and round(b * 100) == 83
    return b


# ---------------------------------------------------------------------------
# Exercises (answers in appendices/C_answers/ch07.md)
# ---------------------------------------------------------------------------
def ch07_exercises():
    """DER-CH07-EX1-TPOT (10 ms), DER-CH07-EX2-L (120), DER-CH07-EX3-GPU (480 tokens/s
    per GPU), DER-CH07-EX4-S70B (53,027 tokens), DER-CH07-EX5-GOODPUT (7.44 req/s at
    the offered rate; 93% attainment)."""
    tpot = (6.2 - 1.2) / (501 - 1) * 1000
    l_ = 30 * 4
    gpu = 64 * 30 / 4
    pmm70 = rc.I("MOD-L70B-PARAMS") - rc.I("MOD-L70B-VOCAB") * rc.I("MOD-L70B-HIDDEN")
    s70 = 2 * pmm70 / (4 * rc.I("MOD-L70B-LAYERS") * rc.I("MOD-L70B-HEADS") * rc.I("MOD-L70B-HEADDIM"))
    dur = EXAMPLE["ex5_n"] / EXAMPLE["ex5_rate"]
    gp = EXAMPLE["ex5_good"] / dur
    att = EXAMPLE["ex5_good"] / EXAMPLE["ex5_n"]
    assert round(tpot, 6) == 10 and l_ == 120 and gpu == 480
    assert round(s70) == 53_027, s70
    assert dur == 125 and round(gp, 2) == 7.44 and att == 0.93
    return s70


# ---------------------------------------------------------------------------
# Further values quoted in the text
# ---------------------------------------------------------------------------
LIMIT_ROWS = [("L8B-SRV", 10.0), ("L8B-INT", 33.3), ("L70B2-SRV", 5.0), ("L70B2-INT", 25.0),
              ("405B-SRV", 5.7), ("405B-INT", 12.5), ("R1-SRV", 12.5), ("R1-INT", 66.7),
              ("GPTOSS-SRV", 12.5), ("GPTOSS-INT", 50.0), ("MIX-SRV", 5.0)]


def ch07_limits_table():
    """Table 7.2 last column: DER-CH07-RATE-<model>-<scenario> = 1,000 / SLO-<...>-TPOT
    tokens/s per request (L8B-INT is DER-MLP-L8B-INT-RATE; 405B-INT is DER-MLP-405B-INT-RATE).
    GPT-OSS-120B interactive uses the rules file's 20 ms (the checker's 15 ms gives 66.7)."""
    out = {}
    for key, want in LIMIT_ROWS:
        r = 1000 / sheet(f"SLO-{key}-TPOT")
        assert round(r, 1) == want, (key, r)
        out[key] = r
    assert round(1000 / 15, 1) == 66.7
    return out["R1-INT"]


def ch07_text_values():
    """DER-CH07-TTFT-C50-SHARE (83%), DER-CH07-ITL-C50-SHARE (24%), DER-CH07-ITL-C100-SHARE
    (33%), DER-CH07-C50-RATIO (30x the one-stream output), DER-CH07-KV-MEAN-B1 (0.085 ms, mean
    KV read over the 255 budget steps), DER-CH07-KV-B193-S2K (15.5 ms), DER-CH07-DS-INT-X
    (3.0x: DeepSeek's slower per-token time over R1's 15 ms interactive TPOT),
    DER-CH07-TRY-B8K (14 requests at 8,192 tokens: KV reads = weight reads),
    DER-CH07-TRY-L (4.9 requests in flight at 8 req/s on the floors, 2,048 in, 128 out),
    DER-CH07-TRY-PREFILL-SHARE (24% of peak math for prefill at 8 req/s)."""
    cur = {p["c"]: p for p in nim_curve()}
    assert round(cur[50]["ttft_share"] * 100) == 83
    assert round(cur[50]["itl_share"] * 100) == 24
    assert round(cur[100]["itl_share"] * 100) == 33
    assert round(cur[50]["gpu"] / cur[1]["gpu"]) == 30
    w = _pmm() * BF16 / BW() * 1e3
    kv_mean = sum(s * _kv_tok() / BW() * 1e3 for s in range(2049, 2304)) / 255
    assert round(kv_mean, 3) == 0.085
    _, kv193, _ = step_parts(193, 2048)
    assert round(kv193, 1) == 15.5
    ds_lo = 1000 / sheet("SYS-DS-SPEED")[1]
    assert round(ds_lo / sheet("SLO-R1-INT-TPOT"), 1) == 3.0
    _, kv_eq = counting()
    assert round(kv_eq / 8192) == 14
    ttft, _, _ = budget()
    step = w + 2112 * _kv_tok() / BW() * 1e3          # mean context over a 128-token answer
    e2e = (ttft + 127 * step) / 1000
    l_try = 8 * e2e
    assert round(l_try, 1) == 4.9, l_try
    assert round(8 * ttft / 1000 * 100) == 24
    return l_try


# Wrappers for tools/recompute.py, which prints one number per check.
def ch07_latency_budget():
    """See budget(): DER-CH07-PREFILL-*, -TTFT-FLOOR-2K, -STEP-B1-MEAN, -E2E-FLOOR, -DECODE-SHARE."""
    return budget()[2]


def ch07_prefill_rate():
    """DER-CH07-PREFILL-RATE (68,000 prompt tokens/s per GPU: 2,048 tokens / 30.0 ms, the TTFT floor
    of the Worked numbers box; Llama-3.1-8B, BF16, one H100 SXM at dense peak; a ceiling)."""
    ttft = budget()[0]
    rate = 2048 / (ttft / 1e3)
    assert round(rate, -3) == 68000, rate
    return rate


def ch07_counting_law():
    """See counting(): DER-CH07-ATTN-PER-CTX, -S-CROSS-DEC, -KV-EQ-W, -KV-EQ-B2K."""
    return counting()[0]


def ch07_step_breakdown():
    """See step_table(): Figure 7.2 values."""
    return sum(step_table()[(193, 2048)][:2])


def ch07_operating_point():
    """See operating_point(): DER-CH07-OP-*, -ITL-MAX-SHARE, -TTFT-C100-SHARE."""
    return operating_point()[0]["gpu"]


def ch07_fix_pass():
    """DER-CH07-NIM-KEEP-C50 (56%: 50-stream tokens/s over the 200-stream peak),
    DER-CH07-GAIN-C100-C200 (23%: 9,392 to 11,553 tokens/s), DER-CH07-TTFT-X-C100-C200
    (2.05x: TTFT 615 to 1,259 ms, "doubles"), DER-CH07-EX5-PRINTED (about 7.4 req/s:
    vLLM's duration runs to the last completion, a little past 125 s)."""
    r = nim_rows()
    keep = r[50][2] / r[200][2]
    gain = r[200][2] / r[100][2] - 1
    tx = r[200][0] / r[100][0]
    assert round(keep * 100) == 56 and round(gain * 100) == 23 and round(tx, 2) == 2.05
    assert round(930 / 125.6, 1) == 7.4
    return keep


# ---------------------------------------------------------------------------
# Table 7.5: NIM's long-prompt tables (S8 fix pass, minor b6)
# ---------------------------------------------------------------------------
# Proposed rows (closing comment block of Chapter 7, tagged "proposed:"), read from
# https://docs.nvidia.com/nim/benchmarking/llm/1.0.0/performance.md on 7 Dec 2026, same section
# as NIM_LAT (Llama-3.1-8b-instruct, NIM 1.8.0, 1 x H100 80G, fp8 TP1). They await the second-reader
# check; a value change there must be made here too. concurrency: (TTFT ms, ITL ms, output tokens/s).
NIM_LONG = {
    "5K": {5: (279.92, 5.42, 838.03), 25: (724.14, 9.67, 2251.44)},      # 5000 in / 500 out
    "20K": {1: (403.2, 5.06, 189.96), 5: (1141.22, 7.39, 627.76)},      # 20000 in / 2000 out
}


def ch07_long_prompts():
    """DER-CH07-OP-C-LIMIT-5K (5 streams), DER-CH07-OP-C-LIMIT-20K (1 stream): the most streams whose
    typical TTFT and ITL sit inside MLPerf's interactive limits; the next row up fails TTFT.
    DER-CH07-COST-5K-C5 ($0.66), DER-CH07-COST-20K-C1 ($2.92) per million output tokens at
    CONV-GPU-PRICE-2; DER-CH07-LONG-STREAM-RATIO (10: 50 streams at 1,000-token prompts over 5 at 5,000)."""
    ttft_lim, tpot_lim = sheet("SLO-L8B-INT-TTFT"), sheet("SLO-L8B-INT-TPOT")
    ok = lambda r: r[0] <= ttft_lim and r[1] <= tpot_lim       # noqa: E731
    out = {}
    for k, rows in NIM_LONG.items():
        lo, hi = sorted(rows)
        assert ok(rows[lo]) and not ok(rows[hi]) and rows[hi][0] > ttft_lim
        out[k] = (lo, rows[lo][2])
    cost = lambda x: 2.0 / (x * 3600) * 1e6                     # noqa: E731
    c5, c20 = cost(out["5K"][1]), cost(out["20K"][1])
    ratio = operating_point()[0]["c"] / out["5K"][0]
    assert out["5K"][0] == 5 and out["20K"][0] == 1
    assert round(c5, 2) == 0.66 and round(c20, 2) == 2.92 and ratio == 10
    return c5


def ch07_agentic_and_vlm():
    """Book-rules edit, 17 Dec 2026 (Test traffic section).
    DER-CH07-AGENT-TURNS-PER (about 50 turns per MLPerf v6.1 agentic session),
    DER-CH07-VLM-TOKENS-1MP (1,024 prompt tokens for a 1,024 x 1,024 image on Qwen3.6-27B),
    DER-CH07-VLM-PATCHES-1MP (4,096 encoder patches for the same image)."""
    per = sheet("BEN-MLP61-AGENT-TURNS") / sheet("BEN-MLP61-AGENT-TRAJ")
    patch, merge = sheet("MOD-Q36-27B-PATCH"), sheet("MOD-Q36-27B-MERGE")
    patches = (1024 / patch) ** 2
    tokens = patches / merge ** 2
    assert round(per) == 50 and patches == 4096 and tokens == 1024
    return per
