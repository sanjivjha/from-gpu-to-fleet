"""Chapter 18 checks: Cost and the decision guide (style v2, 6 Dec 2026).

Every value in Chapter 18 that is our own arithmetic (body, boxes, figures, exercise answers) is computed
and asserted here. Rows: sources/derived/ch18.md. Inputs are sheet IDs only. Rows that recompute.INPUTS
does not carry are copied into SHEET and asserted against the Value cell of their row in numbers.md or
sources/derived/*.md. Rows the chapter proposes for the second-reader check (not yet in numbers.md) are
held in PROPOSED with their source; they are asserted only for internal consistency.

Cost model used throughout (L19, capacity with peaks):
    cost per token = price per GPU-second / (useful tokens/s per GPU at the SLO × utilization)
    utilization <= average / peak = 1/R when peak capacity cannot be reused off-peak.
DeepSeek's 24 hours (Day 6 note, 27-28 Feb 2025) is reconstructed from DeepSeek's own same-day averages:
    nodes for a phase = tokens per day / (tokens/s per node × 86,400 s); cost = nodes × 8 GPUs × 24 h × $2.
"""
import glob
import math
import os
import re

import recompute as rc

I = rc.I
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "..", "sources")

SHEET = {
    # DeepSeek Day 6 (SYS-)
    "SYS-DS-NODES-PEAK": 278,
    "SYS-DS-NODES-AVG": 226.75,
    "SYS-DS-OUTPUT-TOK": 168,            # B tokens per day
    "SYS-DS-INPUT-TOK": 608,             # B tokens per day
    "SYS-DS-DEC-NODE": 14.8,             # k output tokens/s per node ("~14.8k")
    "SYS-DS-PRE-NODE": 73.7,             # k input tokens/s per node ("~73.7k")
    "SYS-DS-COST-DAY": 87072,
    # MLPerf per-GPU (derived; not official MLPerf metrics)
    "BEN-MLP51-L8B-OFF": 18370,
    "BEN-MLP51-L8B-SRV": 16099,
    "BEN-MLP51-L8B-INT": 15284,
    "BEN-MLP51-R1-GB300-OFF": 5842,
    "BEN-MLP51-R1-GB300-SRV": 2907,
    "BEN-MLP51-R1-GB200-OFF": 4024,
    "BEN-MLP51-R1-GB200-SRV": 2327,
    "BEN-MLP51-L70B2-SRV": 12701,
    "BEN-MLP51-L70B2-INT": 7856,
    "BEN-MLP60-R1-GB300-SRV": 8064,
    "BEN-MLP61-R1-GAIN": 5.7,
    "BEN-NVL72-RACKPWR": 120,            # kW, "approximately 120kW"
    "BEN-MLP-R1-MAXOUT": 20000,
    "SYS-DS-KVLEN": 4989,
    "DER-KV-DSV3": 70272,                # bytes per token, MLA latent (68.6 KiB)
    "DER-CH11-ALW-DSV3-GB": 17.22,
    "DER-CH03-USABLE-H100": 68,
    # Papers already in the sheet
    "PAP-MLENERGY-TASK": 25,
    "PAP-GOOGLE-WH": 0.24,
    "PAP-MELANGE": 77,
    # Earlier chapters' derived rows reused unchanged
    "DER-CH07-NIM-KEEP-C50": 56,
    "DER-CH07-MLP-SRV-OFF": 88,
    "DER-CH07-MLP-INT-OFF": 83,
    "DER-CH13-SRVOFF-0014": 71,
    "DER-CH13-SRVOFF-0049": 98,
    "DER-CH06-R1-SRVOFF-GB200": 0.58,
    "DER-CH06-R1-SRVOFF-GB300": 0.50,
    "DER-CH11-AGG-INT-DP32": 5567,
    "DER-CH11-COST-INT-DP32": 0.10,
    "DER-DS-DEC-PERGPU": 1850,
    # S8 fix pass (7 Dec 2026)
    "BEN-MLP61-L70B2-B200-SRV-SYS": 102398,   # v6.1 CoreWeave 8x B200, server (no result IDs in v6.1)
    "BEN-MLP51-L70B2-H200-SRV-SYS": 34193.8,  # v5.1 5.1-0007, 8x H200, FP8
    "DER-CH11-DS-ROUTED-GPU": 5.11,           # GB of routed weights per GPU in DeepSeek's decode unit
    "DER-CH11-DS-W-GPU": 22.3,                # plus the always-read copy
    "DER-CH11-MLP60-R1-INT-GPU": 3481,        # MLPerf v6.0 DeepSeek-R1 interactive, GB300, per GPU
    "DER-CH11-MLP61-R1-INT-GPU": 3612,        # MLPerf v6.1 best available DeepSeek-R1 interactive, GB300, per GPU
    "DER-CH16-HEADROOM": 11,                  # % growth during cold start (example)
    "DER-CH01-COST-MTOK-NIM-C1": 2.52,        # NIM one stream at $2 per GPU-hour
    "HW-H100SXM-BW": 3.35,                    # TB/s, used as the H800's (assumption)
    "HW-H100SXM-BF16": 989.5,                 # TFLOPS dense, same
    "BEN-MLP-L70B2-OUTLEN": 294.45,           # tokens per sample, MLPerf reference output
}

# Rows proposed in the chapter's closing comment block (second-reader check pending).
PROPOSED = {
    "PAP-ROUTELLM-MTB-STRONG": 13.40,    # % GPT-4 calls, MF router, D_arena + D_judge, CPT(50%), MT Bench (Table 1)
    "PAP-ROUTELLM-MTB-RANDOM": 49.03,    # % GPT-4 calls, random router, same target (Table 1)
    "PAP-ROUTELLM-MTB-QUAL": 95,         # % of GPT-4's MT Bench score (8.8 vs 9.3) at CPT(50%) (Sec. 5.4)
    "PAP-ROUTELLM-SAVE": (3.66, 1.41, 1.49),  # Table 6, CPT(50%): MT Bench, MMLU, GSM8K, against random
    "PAP-ROUTELLM-PRICE": (24.7, 0.24),  # $ per million tokens, GPT-4 and Mixtral 8x7B (Sec. 5.4)
    "PAP-FRUGALGPT-SAVE": (59.2, 98.3),  # % cost saved at GPT-4's accuracy, Table 3 range (COQA ... HEADLINES)
    "PAP-EPOCH-PRICE-FALL": (9, 900),    # x per year, price to reach a fixed benchmark score (Mar 2025)
    "PAP-EPOCH-HW-PRICEPERF": 30,        # % cheaper per year at fixed performance (Oct 2024)
    "PAP-EPOCH-HW-ENERGY": 40,           # % more energy-efficient per year (Oct 2024)
    "PAP-HO-ALGO-HALVING": 8,            # months for compute at fixed performance to halve (95% CI 5-14)
    "PAP-GUNDLACH-PRICE": (5, 10),       # x per year, price at fixed benchmark performance, frontier models
    "PAP-GUNDLACH-ALGO": 3,              # x per year, algorithmic efficiency (open models)
    "PAP-GUNDLACH-FRONTIER": (3, 18),    # x per year, rise in the price of running frontier models
    "PAP-OVIEDO-WH": (0.31, 3.91),       # Wh per query: median, and test-time scaling 15x longer
    "PAP-LUO-GPUONLY": (41, 45),         # % of system energy missed by GPU-only telemetry
    "PAP-LUO-THINK": (21, 75),           # % more tokens per problem with extended thinking; per-token <1% change
    "PAP-MLENERGY-OUTLEN": (6988, 717),  # mean output tokens, Problem Solving vs Text Conversation
    "PAP-MLENERGY-RESP-J": (4625, 184),  # mean J per response, same tasks (row PAP-MLENERGY-TASK text)
    # S8 fix pass, 7 Dec 2026: provider price pages, all read 7 Dec 2026 (closing comment block of the chapter)
    "SYS-PRICE-TOG-H100": (3.99, 3.45),  # $ per GPU-hour: on-demand, reserved 31-90 days (together.ai/pricing)
    "SYS-PRICE-TOG-H200": (5.99, 4.15),
    "SYS-PRICE-TOG-B200": (9.29, 7.99),
    "SYS-PRICE-CW-H100": 64.56,          # $ per hour, 8-GPU instance, on-demand (coreweave.com/pricing)
    "SYS-PRICE-CW-H200": 65.12,
    "SYS-PRICE-CW-B200": 115.04,
    "SYS-PRICE-CW-COMMIT": 60,           # "up to 60% discounts ... for committed usage"
    "SYS-PRICE-AZ-H100": (98.32, 1134310),   # Azure ND96isr H100 v5, East US 2: $ per hour; 3-year reservation total
    "SYS-PRICE-AZ-H200": (84.80, 1109592),   # Azure ND96isr H200 v5, East US 2
    "SYS-PRICE-TOG-GPTOSS": (0.15, 0.60),    # $ per million tokens, gpt-oss-120B serverless, input and output
    "BEN-MLP61-GPTOSS-B200-SRV-SYS": 90204.7,  # v6.1 CoreWeave 8x B200, gpt-oss-120b server, FP4
    "BEN-MLP60-L70B2-B200-SRV-SYS": 103627,    # v6.0 result 6.0-0048 (HPE 8x B200), llama2-70b-99.9 server
    "BEN-MLP60-L70B2-B200-INT-SYS": 61300.4,   # same entry, interactive
    "BEN-MLP51-L8B-H200-0049-INT-SYS": 53475.2,  # v5.1 5.1-0049, 8x H200, FP8, llama3.1-8b interactive
    "BEN-MLP51-L8B-H200-0079-INT-SYS": 54117.6,  # v5.1 5.1-0079, same
}

PRICE = 2.0             # CONV-GPU-PRICE-2, $ per GPU-hour
GPUS_PER_NODE = 8       # Day 6: "each node contains 8 H800 GPUs"
DAY_S = 86_400
HEADROOM = 0.30         # CONV-HEADROOM-30
rc.INPUTS.setdefault("CONV-GPU-PRICE-2", PRICE)


def _value(id_):
    files = [os.path.join(SRC, "numbers.md")] + glob.glob(os.path.join(SRC, "derived", "*.md"))
    for p in files:
        for line in open(p, encoding="utf-8"):
            if line.startswith(f"| {id_} |"):
                cell = line.split("|")[2].strip()
                head = cell.split("–")[0].split(" ")[0].replace("−", "-")
                sign = -1.0 if head.startswith("-") else 1.0
                return sign * float(re.sub(r"[^\d.]", "", head))
    raise KeyError(id_)


def ch18_check_sheet():
    """Local copies of sheet rows equal the Value cells in numbers.md and sources/derived/*.md."""
    for k, v in SHEET.items():
        got = _value(k)
        assert math.isclose(got, v, rel_tol=1e-9), (k, got, v)
    assert rc.I("CONV-GPU-PRICE-2") == PRICE
    return len(SHEET)


def _usd_per_mtok(tok_per_s_per_gpu, price=PRICE, util=1.0):
    return price / 3600 / (tok_per_s_per_gpu * util) * 1e6


# ------------------------------------------------------------------ Core law: capacity with peaks
def ch18_peak_ratio():
    """DER-CH18-PEAK-R (1.23) and DER-CH18-UTIL-MAX (82%): R = peak / average nodes; utilization <= 1/R."""
    r = SHEET["SYS-DS-NODES-PEAK"] / SHEET["SYS-DS-NODES-AVG"]
    assert round(r, 2) == 1.23, r
    assert round(100 / r) == 82
    return r


def ch18_try_peak_day():
    """DER-CH18-PEAK-DAY ($106,752): 278 nodes × 8 × 24 × $2, a day sized for peak with nothing reused.
    DER-CH18-PEAK-EXTRA ($19,680 a day) is the gap to the published $87,072."""
    day = SHEET["SYS-DS-NODES-PEAK"] * GPUS_PER_NODE * 24 * PRICE
    assert day == 106_752, day
    extra = day - SHEET["SYS-DS-COST-DAY"]
    assert extra == 19_680, extra
    assert math.isclose(SHEET["SYS-DS-NODES-AVG"] * GPUS_PER_NODE * 24 * PRICE, SHEET["SYS-DS-COST-DAY"])
    return day


def ch18_core_law_example():
    """Exercise 1 and the Core law: $3 per GPU-hour (example input), 2,000 tokens/s at the SLO, 60% utilization
    -> DER-CH18-EX1-COST ($0.69 per million tokens). Part (b), against an API at $0.50 per million output tokens
    (example input): full-use cost $0.417, so DER-CH18-EX1-BE (83%) is the break-even utilization."""
    v = _usd_per_mtok(2000, price=3.0, util=0.60)
    assert round(v, 2) == 0.69, v
    full = _usd_per_mtok(2000, price=3.0)
    assert round(full, 3) == 0.417 and round(100 * full / 0.50) == 83
    return v


# ------------------------------------------------------------------ DeepSeek's 24 hours
def _ds():
    dec_nodes = SHEET["SYS-DS-OUTPUT-TOK"] * 1e9 / (SHEET["SYS-DS-DEC-NODE"] * 1e3 * DAY_S)
    pre_nodes = SHEET["SYS-DS-INPUT-TOK"] * 1e9 / (SHEET["SYS-DS-PRE-NODE"] * 1e3 * DAY_S)
    per_node_day = GPUS_PER_NODE * 24 * PRICE
    out_m = SHEET["SYS-DS-OUTPUT-TOK"] * 1e3       # millions of output tokens per day
    return dec_nodes, pre_nodes, dec_nodes * per_node_day / out_m, pre_nodes * per_node_day / out_m


def ch18_deepseek_split():
    """DER-CH18-DS-DEC-NODES (131.4), DER-CH18-DS-PRE-NODES (95.5), DER-CH18-DS-NODES-SUM (226.9 against the
    published 226.75), DER-CH18-DS-COST-DEC ($0.300), DER-CH18-DS-COST-PRE ($0.218), DER-CH18-DS-COST-TOT
    ($0.518; the published $87,072 / 168 B gives the same $0.518), DER-CH18-DS-PRE-SHARE (42%),
    DER-CH18-DS-IN-PER-OUT (3.62 input tokens per output token)."""
    dn, pn, cd, cp = _ds()
    assert round(dn, 1) == 131.4 and round(pn, 1) == 95.5, (dn, pn)
    assert round(dn + pn, 1) == 226.9 and abs(dn + pn - SHEET["SYS-DS-NODES-AVG"]) < 0.2
    assert round(cd, 3) == 0.300 and round(cp, 3) == 0.218, (cd, cp)
    tot = cd + cp
    pub = SHEET["SYS-DS-COST-DAY"] / (SHEET["SYS-DS-OUTPUT-TOK"] * 1e3)
    assert round(tot, 3) == 0.519 and round(pub, 3) == 0.518, (tot, pub)   # text prints $0.518 for both (0.5185, 0.5183)
    assert abs(tot - pub) < 0.001
    assert round(100 * cp / tot) == 42
    # same split from per-GPU rates: price / decode rate + price / prefill rate × input per output
    in_per_out = SHEET["SYS-DS-INPUT-TOK"] / SHEET["SYS-DS-OUTPUT-TOK"]
    assert round(in_per_out, 2) == 3.62
    alt = _usd_per_mtok(SHEET["DER-DS-DEC-PERGPU"]) + _usd_per_mtok(SHEET["SYS-DS-PRE-NODE"] * 1e3 / 8) * in_per_out
    assert math.isclose(alt, tot, rel_tol=1e-9), (alt, tot)
    return tot


def ch18_deepseek_peak():
    """DER-CH18-DS-COST-PEAK ($0.635) and DER-CH18-DS-PEAK-ADD ($0.117): published $0.518 × R."""
    pub = SHEET["SYS-DS-COST-DAY"] / (SHEET["SYS-DS-OUTPUT-TOK"] * 1e3)
    peak = pub * ch18_peak_ratio()
    assert round(peak, 3) == 0.635 and round(peak - pub, 3) == 0.117, (peak, peak - pub)
    # same as the peak-day cost over the day's output
    assert math.isclose(peak, ch18_try_peak_day() / (SHEET["SYS-DS-OUTPUT-TOK"] * 1e3), rel_tol=1e-9)
    return peak


def ch18_deepseek_streams():
    """DER-CH18-DS-STREAMS (about 700 concurrent streams per decode node; 673-740 for 22-20 tokens/s), by
    Little's law: streams = node tokens/s / tokens/s per stream."""
    lo, mid, hi = 14_800 / 22, 14_800 / 21, 14_800 / 20
    assert (round(lo), round(mid), round(hi)) == (673, 705, 740)
    assert SHEET["SYS-DS-DEC-NODE"] * 1e3 == 14_800
    return mid


def ch18_reconcile():
    """Ch 11 floor against DeepSeek: DER-CH18-FLOOR-DEC-RATIO (3.0: 5,567 against 1,850 tokens/s per GPU),
    DER-CH18-FLOOR-TOT-RATIO (5.2: $0.518 against $0.0998), DER-CH18-FLOOR-PEAK-RATIO (6.4)."""
    floor = _usd_per_mtok(SHEET["DER-CH11-AGG-INT-DP32"])
    assert round(floor, 2) == SHEET["DER-CH11-COST-INT-DP32"], floor
    r_dec = SHEET["DER-CH11-AGG-INT-DP32"] / SHEET["DER-DS-DEC-PERGPU"]
    assert round(r_dec, 1) == 3.0, r_dec
    _, _, cd, cp = _ds()
    assert round(cd / floor, 1) == 3.0
    pub = SHEET["SYS-DS-COST-DAY"] / (SHEET["SYS-DS-OUTPUT-TOK"] * 1e3)
    assert round(pub / floor, 1) == 5.2, pub / floor
    assert round(ch18_deepseek_peak() / floor, 1) == 6.4
    return pub / floor


def ch18_exercise2_prefix():
    """Exercise 2: prefix hits cut DeepSeek's prefill nodes by a third -> DER-CH18-EX2-COST ($0.446)."""
    _, _, cd, cp = _ds()
    v = cd + cp * 2 / 3
    assert round(v, 3) == 0.446, v
    return v


def ch18_fix_pass_rows():
    """Fix pass (reviews/ch18_v2_factcheck.md, ch18_engagement.md).
    DER-CH18-PEAK-ADD-PCT (22.6%, R - 1); DER-CH18-PREFILL-X (1.73: total / decode cost; 3.0 x 1.73 = 5.2);
    DER-CH18-FLOOR-BUDGET ($16,800: 168 B tokens at the Chapter 11 floor); DER-CH18-TRY-2X-PRE ($0.436) and
    DER-CH18-TRY-2X-SHARE (59%) for prompts twice as long at the same prefill rate per token;
    DER-CH18-DS-KV-GPU (31 GB of MLA cache per GPU for ~705 streams per node at 4,989 tokens) and
    DER-CH18-DS-MEM-GPU (53 GB with the 22.3 GB of weights each decode GPU holds, under 68 GB usable);
    DER-CH18-TOKJ-0061 (9.5 tokens/J) and DER-CH18-KWH-0061 (0.029 kWh per million tokens) from MLPerf v5.1
    result 5.1-0061 (BEN-MLP51-L70B2-0061-PWR: 99,203.9 tokens/s at 10,434.7 W);
    (DER-CH18-CAP-GAP-MONTH moved to ch18_price_plans.)"""
    r = ch18_peak_ratio()
    assert round(100 * (r - 1), 1) == 22.6
    _, _, cd, cp = _ds()
    x = (cd + cp) / cd
    assert round(x, 2) == 1.73 and round(ch18_reconcile(), 1) == round(3.0 * 1.73, 1) == 5.2
    floor = _usd_per_mtok(SHEET["DER-CH11-AGG-INT-DP32"])
    budget = floor * SHEET["SYS-DS-OUTPUT-TOK"] * 1e3
    assert round(budget, -2) == 16_800, budget
    pre2 = 2 * cp
    assert round(pre2, 3) == 0.436 and round(100 * pre2 / (cd + pre2)) == 59
    streams = SHEET["SYS-DS-DEC-NODE"] * 1e3 / 21
    kv = streams * SHEET["SYS-DS-KVLEN"] * SHEET["DER-KV-DSV3"] / 8 / 1e9
    assert round(kv) == 31, kv
    mem = kv + SHEET["DER-CH11-DS-W-GPU"]        # S8: the two routed experts per GPU are now counted
    assert round(mem) == 53 and mem < SHEET["DER-CH03-USABLE-H100"], mem
    tps, watts = 99_203.9, 10_434.7          # BEN-MLP51-L70B2-0061-PWR
    tpj = tps / watts
    assert round(tpj, 1) == 9.5 and round(1e6 / tpj / 3.6e6, 3) == 0.029, tpj
    return x


# ------------------------------------------------------------------ what a service keeps
def ch18_keep_table():
    """DER-CH18-KEEP-COMBO (68%): an interactive MLPerf share (83%) times the fleet's peak share (82%), if both
    apply; illustrative. The other rows are reused unchanged from Chapters 6, 7, 9 and 13."""
    combo = SHEET["DER-CH07-MLP-INT-OFF"] / 100 * (1 / ch18_peak_ratio())
    assert round(100 * combo) == 68, combo
    # recheck the reused shares from their inputs
    assert round(100 * SHEET["BEN-MLP51-L8B-SRV"] / SHEET["BEN-MLP51-L8B-OFF"]) == 88
    assert round(100 * SHEET["BEN-MLP51-L8B-INT"] / SHEET["BEN-MLP51-L8B-OFF"]) == 83
    assert round(SHEET["BEN-MLP51-R1-GB200-SRV"] / SHEET["BEN-MLP51-R1-GB200-OFF"], 2) == 0.58
    assert round(SHEET["BEN-MLP51-R1-GB300-SRV"] / SHEET["BEN-MLP51-R1-GB300-OFF"], 2) == 0.50
    return combo


def ch18_frontier():
    """Figure 18.2: relative cost per token against the scenario, cost ∝ 1/throughput, offline = 1.00.
    DER-CH18-REL-L8B-SRV (1.14), DER-CH18-REL-L8B-INT (1.20), DER-CH18-REL-R1-SRV (2.01, GB300, 5.1-0072),
    DER-CH18-REL-R1-SRV-GB200 (1.73, 5.1-0071)."""
    a = SHEET["BEN-MLP51-L8B-OFF"] / SHEET["BEN-MLP51-L8B-SRV"]
    b = SHEET["BEN-MLP51-L8B-OFF"] / SHEET["BEN-MLP51-L8B-INT"]
    c = SHEET["BEN-MLP51-R1-GB300-OFF"] / SHEET["BEN-MLP51-R1-GB300-SRV"]
    d = SHEET["BEN-MLP51-R1-GB200-OFF"] / SHEET["BEN-MLP51-R1-GB200-SRV"]
    assert (round(a, 2), round(b, 2), round(c, 2), round(d, 2)) == (1.14, 1.20, 2.01, 1.73), (a, b, c, d)
    return c


# ------------------------------------------------------------------ where cost per token is heading
def ch18_trend_split():
    """Figure 18.3 and the text. DER-CH18-HW-X (1.43x more FLOP per dollar a year from Epoch's '30% cheaper
    each year'), DER-CH18-ALGO-HO-X (2.83x a year from an 8-month halving), DER-CH18-RESID-X (1.2-2.3x a year
    left for software, serving and margins when Gundlach's 5-10x is divided by 1.43 × 3)."""
    hw = 1 / (1 - PROPOSED["PAP-EPOCH-HW-PRICEPERF"] / 100)
    assert round(hw, 2) == 1.43, hw
    ho = 2 ** (12 / PROPOSED["PAP-HO-ALGO-HALVING"])
    assert round(ho, 2) == 2.83, ho
    assert round(hw * PROPOSED["PAP-GUNDLACH-ALGO"], 1) == 4.3          # DER-CH18-HW-ALGO-X
    lo, hi = (x / (hw * PROPOSED["PAP-GUNDLACH-ALGO"]) for x in PROPOSED["PAP-GUNDLACH-PRICE"])
    assert (round(lo, 1), round(hi, 1)) == (1.2, 2.3), (lo, hi)
    return hi


def ch18_rounds():
    """Benchmark box: DER-CH18-R1-ROUND-X (2.77x): v6.0 GB300 per-GPU DeepSeek-R1 server (8,064, 6.0-0082)
    over v5.1 (2,907, 5.1-0072). Different system sizes; cause not established."""
    x = SHEET["BEN-MLP60-R1-GB300-SRV"] / SHEET["BEN-MLP51-R1-GB300-SRV"]
    assert round(x, 2) == 2.77, x
    return x


def ch18_reasoning_task():
    """Try it, cost per task. DER-CH18-R1-CAP-DS ($0.0104): MLPerf's 20,000-token cap at DeepSeek's $0.518 per
    million output tokens; DER-CH18-TASK-COST ($0.013) when 80% of attempts succeed (example input)."""
    pub = SHEET["SYS-DS-COST-DAY"] / (SHEET["SYS-DS-OUTPUT-TOK"] * 1e3)
    per = SHEET["BEN-MLP-R1-MAXOUT"] * pub / 1e6
    assert round(per, 4) == 0.0104, per
    task = per / 0.80
    assert round(task, 3) == 0.013, task
    return task


# ------------------------------------------------------------------ routing and cascades
def ch18_routing():
    """RouteLLM, MT Bench, CPT(50%), paper's prices: DER-CH18-RT-BLEND ($3.52 per million tokens against $24.7
    for GPT-4 alone, 7.0x), DER-CH18-RT-RANDOM ($12.23 for a random router at the same quality),
    DER-CH18-RT-CALLS (3.66x fewer GPT-4 calls than random), DER-CH18-RT-BATCH (7.5x smaller batch per strong
    replica if its replica count is kept)."""
    s, rnd = PROPOSED["PAP-ROUTELLM-MTB-STRONG"] / 100, PROPOSED["PAP-ROUTELLM-MTB-RANDOM"] / 100
    p4, pm = PROPOSED["PAP-ROUTELLM-PRICE"]
    blend = s * p4 + (1 - s) * pm
    rblend = rnd * p4 + (1 - rnd) * pm
    assert (round(blend, 2), round(p4 / blend, 1), round(rblend, 2)) == (3.52, 7.0, 12.23), (blend, rblend)
    calls = rnd / s
    assert round(calls, 2) == PROPOSED["PAP-ROUTELLM-SAVE"][0], calls
    assert round(1 / s, 1) == 7.5
    # a cascade always runs the small model first: add its price on every query
    cascade = s * p4 + pm
    assert round(cascade, 2) == 3.55
    return blend


# ------------------------------------------------------------------ energy
def ch18_energy():
    """The chapter now cites Chapter 14's rack estimate, DER-CH14-TPJ-SRV51 (1.40 tokens/J): MLPerf v5.1 GB200
    NVL72 DeepSeek-R1 server, 2,327 tokens/s per GPU × 72 ÷ ~120 kW nameplate. Check our inputs reproduce it."""
    tps = SHEET["BEN-MLP51-R1-GB200-SRV"] * 72
    tpj = tps / (SHEET["BEN-NVL72-RACKPWR"] * 1e3)
    assert round(tpj, 2) == 1.40 == float(_value("DER-CH14-TPJ-SRV51")), tpj
    return tpj


def ch18_mlenergy():
    """ML.ENERGY (2601.22076), B200, minimum-energy configurations: DER-CH18-MLE-JTOK-PS (0.66 J per token,
    Problem Solving), DER-CH18-MLE-JTOK-TC (0.26 J, Text Conversation), DER-CH18-MLE-JTOK-X (2.6x per token),
    DER-CH18-MLE-TOK-X (9.7x tokens); 25x per response. Means of different model sets, so the ratio of means
    is a rough split, as the paper's own text gives it."""
    (o1, o2), (j1, j2) = PROPOSED["PAP-MLENERGY-OUTLEN"], PROPOSED["PAP-MLENERGY-RESP-J"]
    a, b = j1 / o1, j2 / o2
    assert (round(a, 2), round(b, 2)) == (0.66, 0.26), (a, b)
    assert round(a / b, 1) == 2.6 and round(o1 / o2, 1) == 9.7
    assert round(j1 / j2) == SHEET["PAP-MLENERGY-TASK"]
    return j1 / j2


def ch18_exercise4():
    """Exercise 4: 2.6x the energy per token and 10x the tokens -> 26x per answer (ML.ENERGY reports 25x)."""
    v = 2.6 * 10
    assert v == 26
    return v


# ------------------------------------------------------------------ capacity planning
def _plan_rates():
    """Latest-round MLPerf rows, Llama-2-70B (99.9%), 8x B200, per GPU (derived; not official MLPerf metrics).
    Server: v6.1, the one closed 8x B200 row (CoreWeave), 12,799.75. Interactive: v6.0 result 6.0-0048
    (HPE), 7,662.55, the latest round with a B200 interactive row (v6.1 has none)."""
    srv = SHEET["BEN-MLP61-L70B2-B200-SRV-SYS"] / 8
    itv = PROPOSED["BEN-MLP60-L70B2-B200-INT-SYS"] / 8
    return srv, itv


def _bottom_up(raw):
    """Table 18.5: base GPUs grown by the cold-start margin (DER-CH16-HEADROOM, 11%), plus one failed
    8-GPU node, plus one one-GPU canary replica. Bursts above the tested load are not sized."""
    return raw * (1 + SHEET["DER-CH16-HEADROOM"] / 100) + GPUS_PER_NODE + 1


def ch18_capacity_plan():
    """Example launch: 1,000 requests/s at peak × 500 output tokens (example inputs) = DER-CH18-CAP-LOAD
    (500,000 output tokens/s), prompts like MLPerf's (example input).
    Rescale (M16): an MLPerf request of 294.45 output tokens takes DER-CH18-CAP-MLP-MS (23.0 ms of one GPU) at
    12,800 tokens/s, prompt included. With 500 output tokens and the same prompts it takes at most
    500 / 12,800 = DER-CH18-CAP-REQ-MS (39.1 ms), since the decode-only rate is above the MLPerf rate.
    Server: DER-CH18-CAP-SRV-RAW (39.1 GPUs); Table 18.5 bottom-up DER-CH18-CAP-SRV-COLD (4.3 GPUs for cold-start
    growth), DER-CH18-CAP-SRV-SUM (52.4) -> DER-CH18-CAP-SRV (53 GPUs); a flat 30% (CONV-HEADROOM-30) gives
    DER-CH18-CAP-SRV-FLAT (51).
    Interactive: DER-CH18-CAP-INT-RAW (65.3), DER-CH18-CAP-INT-SUM (81.4) -> DER-CH18-CAP-INT (82 GPUs);
    DER-CH18-CAP-RATIO (1.5x).
    Trend rows: DER-CH18-V60-L70B2-SRV (12,953) and DER-CH18-V60-L70B2-INT (7,663) per GPU, v6.0 6.0-0048."""
    load = 1000 * 500
    srv, itv = _plan_rates()
    assert round(srv) == 12_800 and round(itv) == 7_663, (srv, itv)
    v60 = PROPOSED["BEN-MLP60-L70B2-B200-SRV-SYS"] / 8
    assert round(v60) == 12_953
    # DER-CH18-TREND-L70B2 (2%): the three rounds' B200 server rows lie within 2% of each other
    rows = (SHEET["BEN-MLP51-L70B2-SRV"], v60, srv)
    assert round(100 * (max(rows) / min(rows) - 1)) == 2
    mlp_ms = SHEET["BEN-MLP-L70B2-OUTLEN"] / srv * 1e3
    req_ms = 500 / srv * 1e3
    assert (round(mlp_ms, 1), round(req_ms, 1)) == (23.0, 39.1), (mlp_ms, req_ms)
    raw_s, raw_i = load / srv, load / itv
    assert (round(raw_s, 1), round(raw_i, 1)) == (39.1, 65.3), (raw_s, raw_i)
    assert math.isclose(raw_s, 1000 * req_ms / 1e3)
    cold = raw_s * SHEET["DER-CH16-HEADROOM"] / 100
    sum_s, sum_i = _bottom_up(raw_s), _bottom_up(raw_i)
    assert (round(cold, 1), round(sum_s, 1), round(sum_i, 1)) == (4.3, 52.4, 81.4), (cold, sum_s, sum_i)
    n_srv, n_int = math.ceil(sum_s), math.ceil(sum_i)
    assert (n_srv, n_int) == (53, 82)
    flat = math.ceil(raw_s * (1 + HEADROOM))
    assert flat == 51 and flat < n_srv
    assert round(n_int / n_srv, 1) == 1.5
    return n_srv


def ch18_exercise3():
    """Exercise 3: 400 requests/s × 300 output tokens at 12,800 per GPU (v6.1): 9.4 GPUs; bottom-up as Table 18.5
    (11% cold start, one 8-GPU node, one canary) -> DER-CH18-EX3-GPUS (20); a flat 30% gives 13."""
    srv, _ = _plan_rates()
    raw = 400 * 300 / srv
    n = math.ceil(_bottom_up(raw))
    assert round(raw, 1) == 9.4 and round(_bottom_up(raw), 1) == 19.4 and n == 20, (raw, n)
    assert math.ceil(raw * (1 + HEADROOM)) == 13
    return n


if __name__ == "__main__":
    for _n, _f in sorted(globals().items()):
        if _n.startswith("ch18_") and callable(_f):
            print(f"PASS  {_n:28s} {_f():,.6g}")


# ------------------------------------------------------------------ Part III joins (S6 review)
def ch18_part3_joins():
    """S6 Part III review fixes.
    Fix 1: Chapter 14's network-priced row (DER-CH14-W-SUM-50-AGG 1,861 tokens/s per GPU, DER-CH14-W-SUM-50-COST
    $0.30) sits within 1% of DeepSeek's measured decode (DER-DS-DEC-PERGPU 1,850, $0.300): a coincidence.
    Fix 5: DER-CH18-WIPE-NODES (123) and DER-CH18-WIPE-SHARE (54%) from DER-CH16-WIPE-X (2.29).
    Fix 6: DER-CH18-ELEC-0061 (0.29 cents at an example $0.10 per kWh), DER-CH18-GPU-0061 (4.5 cents),
    DER-CH18-ELEC-SHARE (6.5%); DER-CH18-BW-RATIO (2.4x, 8 / 3.35 TB/s).
    Fix 11: DER-CH18-V61-L70B2-PERGPU (12,800 = 102,398 / 8) and DER-CH18-V61-DIFF (0.8%).
    Fix 2: DER-CH18-CAP-SRV-COST ($0.044 at 12,701 tokens/s per B200); Part III ledger rows read from the sheets."""
    v = _value
    assert round(v("DER-CH14-W-SUM-50-AGG")) == 1861 and v("DER-CH14-W-SUM-50-COST") == 0.30
    assert abs(v("DER-CH14-W-SUM-50-AGG") / SHEET["SYS-DS-DEC-NODE"] / 1e3 * 8 - 1) < 0.01
    dec, pre, _, _ = _ds()
    wipe = 1 / (1 - v("DER-DS-HITRATE") / 100)
    assert round(wipe, 1) == 2.3 == v("DER-CH16-WIPE-X")
    extra = pre * (wipe - 1)
    assert round(extra) == 123 and round(100 * extra / (dec + pre)) == 54, (extra, dec + pre)
    tps, watts = 99_203.9, 10_434.7                      # BEN-MLP51-L70B2-0061-PWR
    kwh = watts / tps * 1e6 / 3.6e6
    elec = kwh * 0.10 * 100                              # cents, example $0.10 per kWh
    gpu = _usd_per_mtok(tps / 8) * 100
    assert (round(elec, 2), round(gpu, 1), round(100 * elec / gpu, 1)) == (0.29, 4.5, 6.5), (elec, gpu)
    assert round(v("HW-B200-BW") / v("HW-H100SXM-BW"), 1) == 2.4
    v61 = v("BEN-MLP61-L70B2-B200-SRV-SYS") / 8
    assert round(v61, -2) == 12_800 and round(100 * (v61 / 101_611 * 8 - 1), 1) == 0.8, v61
    assert round(_usd_per_mtok(SHEET["BEN-MLP51-L70B2-SRV"]), 3) == 0.044
    for k, want in (("DER-CH16-COST-CO", 0.183), ("DER-CH16-COST-DIS", 0.188), ("DER-CH15-COST-2TP4", 0.66),
                    ("DER-CH15-COST-TP8", 0.77), ("DER-CH16-DIS-GAIN", -2), ("DER-CH16-HEADROOM", 11),
                    ("DER-CH17-PERCALL", 0.050), ("DER-CH14-TPJ-RATIO", 1.73)):
        assert v(k) == want, (k, v(k))
    return extra




# ------------------------------------------------------------------ S8 fix pass (7 Dec 2026)
HOURS_MONTH = 730
HOURS_YEAR = 8760


def ch18_price_table():
    """Table 18.4, dated per-GPU price table (provider pages read 7 Dec 2026; proposed SYS-PRICE-* rows).
    Per-GPU values derived here: CoreWeave 8-GPU instances ÷ 8: DER-CH18-PRICE-CW-H100 ($8.07),
    DER-CH18-PRICE-CW-H200 ($8.14), DER-CH18-PRICE-CW-B200 ($14.38). Azure ND96isr v5, East US 2, ÷ 8:
    DER-CH18-PRICE-AZ-H100 ($12.29 on demand) and DER-CH18-PRICE-AZ-H100-3Y ($5.40, a 3-year reservation:
    total ÷ 26,280 h ÷ 8), DER-CH18-PRICE-AZ-H200 ($10.60) and DER-CH18-PRICE-AZ-H200-3Y ($5.28). DER-CH18-PRICE-OVER-INDEX (1.7-7.2x): every rate in the table over
    the $2 index price, lowest (Together H100 reserved, $3.45) to highest (CoreWeave B200, $14.38)."""
    P = PROPOSED
    cw = {g: P[f"SYS-PRICE-CW-{g}"] / 8 for g in ("H100", "H200", "B200")}
    assert {g: round(v, 2) for g, v in cw.items()} == {"H100": 8.07, "H200": 8.14, "B200": 14.38}, cw
    az = {}
    for g in ("H100", "H200"):
        od, res3 = P[f"SYS-PRICE-AZ-{g}"]
        az[g] = (od / 8, res3 / (3 * HOURS_YEAR) / 8)
    assert {g: (round(a, 2), round(b, 2)) for g, (a, b) in az.items()} == {"H100": (12.29, 5.40), "H200": (10.60, 5.28)}, az
    rates = [P["SYS-PRICE-TOG-H100"][1], *cw.values(), *(x for pair in az.values() for x in pair),
             *P["SYS-PRICE-TOG-H100"], *P["SYS-PRICE-TOG-H200"], *P["SYS-PRICE-TOG-B200"]]
    lo, hi = min(rates) / PRICE, max(rates) / PRICE
    assert (round(lo, 1), round(hi, 1)) == (1.7, 7.2), (lo, hi)
    # committed CoreWeave: "up to 60%" off; best case B200 = $5.75 per GPU-hour (not printed)
    assert round(cw["B200"] * (1 - P["SYS-PRICE-CW-COMMIT"] / 100), 2) == 5.75
    return hi


def ch18_price_plans():
    """The two B200 plans priced from Table 18.4, 730-hour month, two significant figures in print.
    At the lowest B200 rate in the table (Together AI, reserved 31-90 days, $7.99): DER-CH18-CAP-SRV-MONTH
    ($310,000 for 53 GPUs), DER-CH18-CAP-INT-MONTH ($480,000 for 82), DER-CH18-CAP-GAP-MONTH ($170,000, the
    29 GPUs the interactive limit adds). On demand, $9.29 to $14.38: DER-CH18-CAP-GAP-OD ($200,000-$300,000).
    At the $2 index: DER-CH18-CAP-SRV-INDEX ($77,000)."""
    n_srv, n_int = 53, 82
    assert ch18_capacity_plan() == n_srv
    res = PROPOSED["SYS-PRICE-TOG-B200"][1]
    od_lo, od_hi = PROPOSED["SYS-PRICE-TOG-B200"][0], PROPOSED["SYS-PRICE-CW-B200"] / 8
    m = lambda n, pr: n * pr * HOURS_MONTH
    two = lambda v: float(f"{v:.2g}")
    assert (two(m(n_srv, res)), two(m(n_int, res)), two(m(n_int - n_srv, res))) == (310_000, 480_000, 170_000)
    assert (two(m(n_int - n_srv, od_lo)), two(m(n_int - n_srv, od_hi))) == (200_000, 300_000)
    assert m(n_srv, PRICE) == 77_380 and two(m(n_srv, PRICE)) == 77_000
    return m(n_srv, res)


def ch18_try_newer_gpu():
    """Try it 'Price a newer GPU' from Table 18.4: Together AI on-demand B200 over H100, DER-CH18-PRICE-RATIO
    (2.33x = $9.29 / $3.99), against the 2.4x bandwidth ratio (DER-CH18-BW-RATIO). At a measured 2.0x
    (example input) the B200 costs DER-CH18-TRY-BW-LOSS (16%) more per token."""
    r = PROPOSED["SYS-PRICE-TOG-B200"][0] / PROPOSED["SYS-PRICE-TOG-H100"][0]
    assert round(r, 2) == 2.33 and r < 8 / 3.35
    assert round(100 * (r / 2.0 - 1)) == 16
    return r


def ch18_breakeven():
    """Worked numbers 'Rent a GPU or call an API' (S8). gpt-oss-120b, MLPerf v6.1 server, CoreWeave 8x B200,
    FP4 (the format the model ships in): DER-CH18-BE-RATE (11,276 output tokens/s per GPU). On a B200 at
    Together AI's on-demand $9.29: DER-CH18-BE-FULL ($0.229 per million output tokens at full use);
    DER-CH18-BE-U80 ($0.29), DER-CH18-BE-U40 ($0.57), DER-CH18-BE-U10 ($2.29). Together's API: $0.60 per million
    output tokens (plus $0.15 input). DER-CH18-BE-UTIL (38%): break-even utilization on output price alone;
    DER-CH18-BE-X10 (3.8x): self-hosting at 10% over the API."""
    rate = PROPOSED["BEN-MLP61-GPTOSS-B200-SRV-SYS"] / 8
    assert round(rate) == 11_276, rate
    price = PROPOSED["SYS-PRICE-TOG-B200"][0]
    full = _usd_per_mtok(rate, price=price)
    api_in, api_out = PROPOSED["SYS-PRICE-TOG-GPTOSS"]
    assert round(full, 3) == 0.229, full
    u = {x: full / (x / 100) for x in (80, 40, 10)}
    assert (round(u[80], 2), round(u[40], 2), round(u[10], 2)) == (0.29, 0.57, 2.29), u
    be = full / api_out
    assert round(100 * be) == 38 and round(u[10] / api_out, 1) == 3.8
    assert u[80] < api_out < u[10] and abs(u[40] - api_out) / api_out < 0.05
    return be


def ch18_deepseek_layout_floor():
    """M5: the floor for DeepSeek's own decode layout, set beside the published rate.
    H800 (NVIDIA gives no H800 bandwidth in our sheets; the H100 SXM's 3.35 TB/s and 989.5 TFLOPS are assumed),
    144-GPU decode units (EP144, DP attention, 2 routed experts per GPU: DER-CH11-DS-W-GPU 22.3 GB read every step,
    since each expert copy sees ~352 tokens a step), DeepSeek's batch by Little's law (14,800 / 21 / 8 = 88.1
    sequences per GPU) at its 4,989-token mean KV length (DER-CH18-DS-KV-GPU, 30.9 GB).
    MLA attention is memory-bound on this GPU (242 FLOP/byte against a BF16 ridge of 295), so the step is bytes ÷
    bandwidth: DER-CH18-DSL-GB (53.2 GB) -> DER-CH18-DSL-STEP (15.9 ms). DeepSeek's users saw 45-50 ms
    (1,000 / 22 to 1,000 / 20); mid-range 47.6 ms -> DER-CH18-DSL-RATIO (3.0; 2.9-3.1 over the range).
    DER-CH18-DSL-RATE (5,550 tokens/s per GPU), DER-CH18-DSL-COST ($0.10 at $2 per GPU-hour), against 1,850 and
    $0.300 measured. Communication, MTP and load skew left out."""
    seqs = SHEET["SYS-DS-DEC-NODE"] * 1e3 / 21 / GPUS_PER_NODE
    kv = seqs * SHEET["SYS-DS-KVLEN"] * SHEET["DER-KV-DSV3"] / 1e9
    gb = SHEET["DER-CH11-DS-W-GPU"] + kv
    step = gb / (SHEET["HW-H100SXM-BW"] * 1e3) * 1e3        # ms
    assert round(seqs, 1) == 88.1 and round(kv, 1) == 30.9 and round(gb, 1) == 53.2, (seqs, kv, gb)
    assert round(step, 1) == 15.9, step
    ridge = SHEET["HW-H100SXM-BF16"] / SHEET["HW-H100SXM-BW"]
    assert round(ridge) == 295 and ridge > 242
    meas = 1000 / 21
    lo, hi = 1000 / 22 / step, 1000 / 20 / step
    assert round(meas / step, 1) == 3.0 and (round(lo, 1), round(hi, 1)) == (2.9, 3.1), (lo, hi)
    rate = seqs / step * 1e3
    assert round(rate, -1) == 5550 and round(rate / SHEET["DER-DS-DEC-PERGPU"], 1) == 3.0, rate
    assert round(_usd_per_mtok(rate), 2) == 0.10
    # the Chapter 11 plan (32 H200s at 15 ms) gives the same 3.0 against the same measured rate
    assert round(SHEET["DER-CH11-AGG-INT-DP32"] / SHEET["DER-DS-DEC-PERGPU"], 1) == 3.0
    return step


def ch18_ledger_reads():
    """Table 18.7 'Read against' column, all at $2 per GPU-hour (index):
    DER-CH18-READ-L8B-H200 ($0.082-0.083: MLPerf v5.1 Llama-3.1-8B interactive, 8x H200, FP8, 5.1-0079 and
    5.1-0049, 6,765 and 6,684 tokens/s per GPU); DER-CH18-READ-L70B2-H200 ($0.13: v5.1 Llama-2-70B server,
    8x H200, FP8, 5.1-0007, 4,274 per GPU); DER-CH18-READ-R1-GB300 ($0.16: v6.0 DeepSeek-R1 interactive,
    GB300, 3,481 per GPU). A floor above its read-against row is marked 'bound, other conditions'; the Ch 10
    row is DER-CH10-COST-FP8X4-TP ($0.18, all-reduces charged), above $0.13, so it is a bound."""
    a = PROPOSED["BEN-MLP51-L8B-H200-0049-INT-SYS"] / 8
    b = PROPOSED["BEN-MLP51-L8B-H200-0079-INT-SYS"] / 8
    assert (round(a), round(b)) == (6684, 6765)
    ca, cb = _usd_per_mtok(a), _usd_per_mtok(b)
    assert (round(cb, 3), round(ca, 3)) == (0.082, 0.083)
    c70 = _usd_per_mtok(SHEET["BEN-MLP51-L70B2-H200-SRV-SYS"] / 8)
    cr1 = _usd_per_mtok(SHEET["DER-CH11-MLP60-R1-INT-GPU"])
    assert (round(c70, 2), round(cr1, 2)) == (0.13, 0.16)
    # independent review, 17 Dec 2026: the ledger (cheat sheet Table A.5) reads against the latest round, v6.1,
    # as Chapter 11 does. DER-CH18-READ-R1-GB300-61: $0.15 at 3,612 tokens/s per GPU.
    cr1 = _usd_per_mtok(SHEET["DER-CH11-MLP61-R1-INT-GPU"])
    assert round(cr1, 2) == 0.15
    # which floors a measured row beats (renamed 'bound, other conditions')
    beaten = {k: _value(k) for k in ("DER-CH16-COST-CO", "DER-CH16-COST-DIS", "DER-CH15-COST-2TP4",
                                      "DER-CH15-COST-TP8", "DER-CH11-COST-INT-DP8", "DER-CH14-W-SUM-50-COST",
                                      "DER-CH10-COST-FP8X4-TP")}
    assert all(v > max(ca, c70, cr1) or v > c70 or v > cr1 for v in beaten.values())
    assert _value("DER-CH16-COST-CO") > ca and _value("DER-CH15-COST-2TP4") > c70
    assert _value("DER-CH11-COST-INT-DP8") > cr1 and _value("DER-CH14-W-SUM-50-COST") > cr1
    assert _value("DER-CH10-COST-FP8X4-TP") == 0.18 and _value("DER-CH10-COST-FP8X4-TP") > c70
    # Ch 9's calibrated range ($0.065-0.117, 142-193 users) straddles the measured H200 rows: kept a floor range
    lo, hi = _value("DER-CH09-COST-B193-CAL"), _value("DER-CH09-COST-CAL")
    assert (lo, hi) == (0.065, 0.117) and lo < cb <= ca < hi
    held = {"DER-CH01-COST-MTOK-B1": SHEET["DER-CH01-COST-MTOK-NIM-C1"], "DER-CH09-COST-B193-CAL": cb,
            "DER-CH11-COST-INT-DP32": cr1}
    assert all(_value(k) < v for k, v in held.items()), held
    return c70


def ch18_elec_at_list():
    """Energy at a list price: result 5.1-0061's electricity (0.29 cents per million tokens at $0.10 per kWh)
    against its GPU-hours at the lowest B200 rate in Table 18.4 ($7.99): DER-CH18-ELEC-SHARE-LIST (1.6%)."""
    tps, watts = 99_203.9, 10_434.7
    elec = watts / tps * 1e6 / 3.6e6 * 0.10                 # $ per million tokens
    gpu = _usd_per_mtok(tps / 8, price=PROPOSED["SYS-PRICE-TOG-B200"][1])
    assert round(100 * elec / gpu, 1) == 1.6, elec / gpu
    return elec / gpu


def ch18_r1_gain_available():
    """Release check, 20 Dec 2026: MLCommons' 5.7x counts a preview Vera Rubin row; among available systems the gain is 3.0x."""
    import json, os
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "sources", "fulltext", "mlperf",
                     "mlperf_inference_v6.1_summary_results.json")
    rows = [r for r in json.load(open(p, encoding="utf-8")).values()
            if r.get("Division") == "closed" and r.get("Scenario") == "Server" and "deepseek" in str(r.get("Model")).lower()]
    avail = max(rows_ for rows_ in (r["Result"] / r["total_accelerators"] for r in rows if r["Availability"] == "available"))
    sys_ = _value("BEN-MLP61-R1-B300-SRV-SYS")
    assert abs(avail * 8 - sys_) < 1, avail
    g = sys_ / 8 / _value("BEN-MLP51-R1-GB300-SRV")
    assert round(g, 1) == 3.0 == _value("DER-CH18-R1-GAIN-AVAIL"), g
    return g
