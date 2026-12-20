"""Chapter 15 checks: Parallelism for inference (style v2, 6 Dec 2026).

Every value in Chapter 15 that is our own arithmetic (body, boxes, figures, exercise answers) is
computed and asserted here. Rows: sources/derived/ch15.md. Inputs are sheet IDs only, plus the
the Part III PAP rows verified on 6 Dec 2026 (listed in SHEET and asserted against numbers.md).

Step-time rule (NOTATION, frozen 6 Dec 2026): a step is the SUM of its kernels, each the max of
compute and memory. Under tensor parallelism (TP) the per-GPU kernels are: weight matmuls
max(2·P_mm·T/n/F, 2·P_mm/n/BW) for T tokens in the step; attention KV reads B·S·KV/n/BW (GQA
intensity 8 FLOP/byte, memory-bound); causal prompt attention FLOPs / (n·F); and 2·L all-reduces.

All-reduce time (Core law, ring): t = alpha + 2(n−1)/n · M / BW_link, with BW_link the NVLink
one-direction rate (450 GB/s on H100) and alpha from NCCL's own tuning model for a single-node ring,
LL protocol: base 6.6 µs + 2(n−1) hops × 0.6 µs (BEN-NCCL-BASELAT, BEN-NCCL-NVLAT; model parameters,
not measurements). Checked against TokenWeave's measured AllReduce on 8×H100 (PAP-TOKENWEAVE-AR*).
"""
import math
import os
import re

import recompute as rc

I = rc.I
HERE = os.path.dirname(os.path.abspath(__file__))
NUMBERS = os.path.join(HERE, "..", "..", "sources", "numbers.md")

SHEET = {
    "HW-H100SXM-LINK": 900,           # GB/s, both directions
    "BEN-NCCL-BASELAT": 6.6,          # µs, Ring LL base latency (NCCL tuning model)
    "BEN-NCCL-NVLAT": 0.6,            # µs per NVLink hop (NCCL tuning model)
    "HW-DGXH100-NIC": 400,            # Gb/s per NIC, DGX H100/H200
    "PAP-DSV3-IB-BW": 50,             # GB/s per GPU, DeepSeek H800 cluster InfiniBand
    "SLO-L70B2-INT-TTFT": 450,        # ms p99
    "SLO-L70B2-INT-TPOT": 40,         # ms p99
    "SLO-L8B-INT-TTFT": 500,          # ms p99
    "SLO-L8B-SRV-TTFT": 2000,         # ms p99
    "PAP-CP-128K": 3.8,               # s
    "PAP-CP-1M": 77,                  # s
    "PAP-TOKENWEAVE-COMM": 20,        # %
    "PAP-TOKENWEAVE-AR64": 16.32,     # µs, AllReduce, 64 tokens × 8192 BF16, 8×H100 DGX (Table 1)
    "PAP-TOKENWEAVE-AR512": 43.84,    # µs, 512 tokens
    "PAP-TOKENWEAVE-AR4K": 257.47,    # µs, 4K tokens
    "PAP-SOLCOLL-LAT": 2.37,          # µs, small-message all-reduce, GB200, 4 GPUs (2607.16100)
    "PAP-SOLCOLL-RING": 11.0,         # µs, NCCL ring baseline, same setup
    "PAP-HELIX-TTL": 1.5,             # x (up to), simulated GB200 NVL72, 1M-token context, FP4
    "PAP-ZERO-16B": 16,               # bytes per parameter, mixed-precision Adam
    "PAP-KAPLAN-6N": 6,               # FLOPs per parameter per training token
    "SYS-VLLM0230-BUDGET-H100": 8192, # tokens, default chunk budget (same in v0.34.0)
}
TW_RANGE_HI = 23                      # %, PAP-TOKENWEAVE-COMM-RANGE is "9–23" (range cell, not parsed)
for _k, _v in SHEET.items():
    rc.INPUTS.setdefault(_k, _v)
rc.INPUTS.setdefault("CONV-GPU-PRICE-2", 2.0)


GB = 1e9
KIB = 1024
F = I("HW-H100SXM-BF16") * 1e12           # FLOP/s, dense BF16
BW = I("HW-H100SXM-BW") * 1e12            # bytes/s
USABLE = I("HW-H100SXM-HBM") * (1 - I("CONV-USABLE-15"))   # 68.0 GB
L70, D70 = int(I("MOD-L70B-LAYERS")), int(I("MOD-L70B-HIDDEN"))
P70 = I("MOD-L70B-PARAMS")
PMM70 = rc.der_pmm_l70b()
KV70 = rc.der_kv_l70b()                   # 327,680 bytes per token
N_AR = 2 * L70                            # all-reduces per token (attention out, FFN out)
CTX = 4096                                # example context (peak), tokens
S_IN, S_OUT = 3072, 1024                  # example request mix (about DeepSeek's 3.6 in:out ratio)
PRICE_S = I("CONV-GPU-PRICE-2") / 3600    # $ per GPU-second


def _sheet_value(id_):
    for line in open(NUMBERS, encoding="utf-8"):
        if line.startswith(f"| {id_} |"):
            cell = line.split("|")[2].strip()
            return float(re.sub(r"[^\d.]", "", cell))
    raise KeyError(id_)


def ch15_check_sheet():
    """Local copies of sheet rows equal the numbers.md Value cells."""
    for k, v in SHEET.items():
        assert _sheet_value(k) == v, (k, v)
    return len(SHEET)


# ---------------------------------------------------------------- links and the ring law
def link_1dir():
    """DER-CH15-NVL-1DIR: H100 NVLink, one direction (GB/s)."""
    v = I("HW-H100SXM-LINK") / 2
    assert v == 450
    return v


LINK = link_1dir() * 1e9


def alpha_ring(n):
    """NCCL tuning model, single-node ring, LL protocol: base + 2(n−1) NVLink hops (µs)."""
    return I("BEN-NCCL-BASELAT") + 2 * (n - 1) * I("BEN-NCCL-NVLAT")


def t_ar(n, msg_bytes, alpha_us=None):
    """Ring all-reduce time in seconds: alpha + 2(n−1)/n · M / BW_link."""
    a = alpha_ring(n) if alpha_us is None else alpha_us
    return a * 1e-6 + 2 * (n - 1) / n * msg_bytes / LINK


def ch15_ring_law():
    """Core law worked use. DER-CH15-NIC-GBS (50 GB/s), DER-CH15-BUSBW-X (1.75),
    DER-CH15-RING-16K-BW (0.064 µs), DER-CH15-NCCL-RING8 (15.0 µs), DER-CH15-NCCL-RING4 (10.2 µs),
    DER-CH15-RING-1GB (3.9 ms), DER-CH15-TW-PRED-64 (19.1 µs vs 16.3), DER-CH15-TW-PRED-4K
    (276 µs vs 257), DER-CH15-TW-ERR (within 17%), exercise 1 busbw 350 GB/s."""
    nic = I("HW-DGXH100-NIC") / 8
    assert nic == 50
    fac = 2 * 7 / 8
    assert fac == 1.75
    bw16 = fac * 16384 / LINK * 1e6
    assert round(bw16, 3) == 0.064, bw16
    a8, a4 = alpha_ring(8), alpha_ring(4)
    assert round(a8, 1) == 15.0 and round(a4, 1) == 10.2, (a8, a4)
    t1g = fac * 1e9 / LINK * 1e3
    assert round(t1g, 1) == 3.9, t1g
    msg64, msg4k = 64 * D70 * 2, 4096 * D70 * 2
    p64, p4k = t_ar(8, msg64) * 1e6, t_ar(8, msg4k) * 1e6
    assert round(p64, 1) == 19.1 and round(p4k) == 276, (p64, p4k)
    e64 = p64 / I("PAP-TOKENWEAVE-AR64") - 1
    e4k = p4k / I("PAP-TOKENWEAVE-AR4K") - 1
    assert 0 < e64 < 0.18 and 0 < e4k < 0.08, (e64, e4k)
    assert round(200 * fac) == 350
    return a8


# ---------------------------------------------------------------- TP8 step at batch 1 (sweep)
def w_read_ms(n):
    return 2 * PMM70 / n / BW * 1e3


def ch15_tp8_step():
    """Worked numbers. DER-CH15-W1-MS (41.5 ms), DER-CH15-WGPU-TP8 (17.6 GB stored),
    DER-CH15-WREAD-TP8 (17.4 GB read), DER-CH15-WT-TP8/TP4/TP2 (5.19/10.37/20.75 ms),
    DER-CH15-NAR (160), DER-CH15-MSG-B1 (16 KiB), DER-CH15-KV-TP8 (40 KiB), DER-CH15-KVREQ-4K (1.34 GB),
    DER-CH15-KVT-TP8-B1 (0.05 ms), DER-CH15-COMM-LO/HI (1.6/8.0 ms), DER-CH15-STEP-TP8-LO/HI
    (6.8/13.2 ms), DER-CH15-SPD-LO/HI (6.1x/3.1x), DER-CH15-COMM-NCCL8 (2.4 ms), DER-CH15-STEP-NCCL8
    (7.6 ms), DER-CH15-SPD-NCCL8 (5.5x), DER-CH15-STEP-NCCL4 (12.0 ms), DER-CH15-TP2-GB (70.6 GB)."""
    w1 = w_read_ms(1)
    assert round(w1, 1) == 41.5
    stored = P70 * 2 / 8 / GB
    read = PMM70 * 2 / 8 / GB
    assert round(stored, 1) == 17.6 and round(read, 1) == 17.4
    wt = {n: w_read_ms(n) for n in (2, 4, 8)}
    assert [round(wt[n], 2) for n in (8, 4)] == [5.19, 10.37] and round(wt[2], 2) == 20.75
    assert N_AR == 160 and D70 * 2 == 16 * KIB
    assert KV70 / 8 == 40 * KIB
    kvreq = CTX * KV70 / GB
    assert round(kvreq, 2) == 1.34
    kvt = CTX * KV70 / 8 / BW * 1e3
    assert round(kvt, 2) == 0.05
    lo, hi = N_AR * 10e-3, N_AR * 50e-3        # ms
    assert round(lo, 1) == 1.6 and round(hi, 1) == 8.0
    slo, shi = wt[8] + lo, wt[8] + hi
    assert round(slo, 1) == 6.8 and round(shi, 1) == 13.2
    spd_lo, spd_hi = w1 / slo, w1 / shi
    assert round(spd_lo, 1) == 6.1 and round(spd_hi, 1) == 3.1
    c8 = N_AR * t_ar(8, D70 * 2) * 1e3
    assert round(c8, 1) == 2.4
    s8 = wt[8] + c8
    assert round(s8, 1) == 7.6 and round(w1 / s8, 1) == 5.5
    s4 = wt[4] + N_AR * t_ar(4, D70 * 2) * 1e3
    assert round(s4, 1) == 12.0
    tp2 = P70 * 2 / 2 / GB
    assert round(tp2, 1) == 70.6 and tp2 > USABLE
    return s8


def ch15_amdahl():
    """Core law worked use and exercise 3. DER-CH15-EFF-LO/HI (76%/39% of ideal 8x),
    DER-CH15-SERIAL (comm share of the one-GPU time at 10 µs: 3.9%), exercise 3: 41.5/(5.2+3) = 5.1x, 63%."""
    w1 = w_read_ms(1)
    eff_lo = (w1 / (w_read_ms(8) + 1.6)) / 8
    eff_hi = (w1 / (w_read_ms(8) + 8.0)) / 8
    assert round(eff_lo * 100) == 76 and round(eff_hi * 100) == 39, (eff_lo, eff_hi)
    sp = 41.5 / (5.2 + 3.0)
    assert round(sp, 1) == 5.1 and round(sp / 8 * 100) == 63
    # Amdahl form: serial share s = comm / (one-GPU time + comm) at 10 µs
    s = 1.6 / (w1 + 1.6)
    amd = 1 / (s + (1 - s) / 8)
    assert round(s * 100, 1) == 3.7 and round(amd, 1) == 6.3, (s, amd)
    return amd


# ---------------------------------------------------------------- layouts on one 8-GPU node
def step(n, B, s_in=S_IN, s_out=S_OUT, S=CTX):
    """Chunked-prefill steady state (Chapter 9's method): every step carries B decode tokens and
    B·s_in/s_out prompt tokens. Returns kernel times in ms and their sum."""
    T = B * (1 + s_in / s_out)
    tmm = max(2 * PMM70 * T / n / F, 2 * PMM70 / n / BW)
    tkv = B * S * KV70 / n / BW
    tpa = (B / s_out) * 2 * L70 * D70 * s_in ** 2 / (n * F)
    tc = N_AR * t_ar(n, T * D70 * 2)
    return dict(mm=tmm * 1e3, kv=tkv * 1e3, pa=tpa * 1e3, comm=tc * 1e3, step=(tmm + tkv + tpa + tc) * 1e3)


def layout(n, s_in=S_IN, s_out=S_OUT, limit_ms=None):
    limit_ms = I("SLO-L70B2-INT-TPOT") if limit_ms is None else limit_ms
    room = USABLE - P70 * 2 / n / GB
    fit = math.floor(room / (CTX * KV70 / n / GB))
    best = max(B for B in range(1, fit + 1) if step(n, B, s_in, s_out)["step"] <= limit_ms)
    st = step(n, best, s_in, s_out)
    ptok = best * s_in / s_out
    ttft = (math.ceil(s_in / ptok) + 1) * st["step"]
    tok_gpu = best / (st["step"] / 1e3) / n
    return dict(room=room, fit=fit, users=best, ptok=ptok, ttft=ttft, tok_gpu=tok_gpu,
                cost=PRICE_S / tok_gpu * 1e6, **st)


def ch15_layouts():
    """What it's worth. DER-CH15-ROOM-TP8 (50.4 GB), DER-CH15-FIT-TP8 (300), DER-CH15-FIT-TP4 (97),
    DER-CH15-USERS-TP8 (231), DER-CH15-USERS-2TP4 (194), DER-CH15-STEP-TP8 (40.0 ms: 16.2 + 11.6 + 0.4 +
    11.8; prompt attention 0.4), DER-CH15-STEP-TP4 (28.7 ms: 13.6 + 9.7 + 0.3 + 5.0), DER-CH15-COMM-SHARE-TP8 (30%),
    DER-CH15-TTFT-TP8 (240 ms), DER-CH15-TTFT-TP4 (344 ms), DER-CH15-TOK-TP8 (722), DER-CH15-TOK-2TP4
    (846), DER-CH15-COST-TP8 ($0.77), DER-CH15-COST-2TP4 ($0.66), DER-CH15-TOK-RATIO (1.17x),
    DER-CH15-MIX-IO (3.6 in per out, DeepSeek), mix 2,048/2,048: DER-CH15-TOK-TP8-EVEN (1,097),
    DER-CH15-TOK-2TP4-EVEN (1,033), DER-CH15-TTFT-TP4-EVEN (540 ms)."""
    t8, t4 = layout(8), layout(4)
    assert round(t8["room"], 1) == 50.4 and t8["fit"] == 300 and t4["fit"] == 97
    assert t8["users"] == 231 and t4["users"] == 97
    assert round(t8["step"], 1) == 40.0 and round(t4["step"], 1) == 28.7, (t8["step"], t4["step"])
    assert [round(t8[k], 1) for k in ("mm", "kv", "pa", "comm")] == [16.2, 11.6, 0.4, 11.8], t8
    assert [round(t4[k], 1) for k in ("mm", "kv", "pa", "comm")] == [13.6, 9.7, 0.3, 5.0], t4
    share = t8["comm"] / t8["step"]
    assert round(share * 100) == 30
    assert round(t8["ttft"]) == 240 and round(t4["ttft"]) == 344, (t8["ttft"], t4["ttft"])
    assert t8["ttft"] < I("SLO-L70B2-INT-TTFT") and t4["ttft"] < I("SLO-L70B2-INT-TTFT")
    assert round(t8["tok_gpu"]) == 722 and round(t4["tok_gpu"]) == 846, (t8["tok_gpu"], t4["tok_gpu"])
    assert round(t8["cost"], 2) == 0.77 and round(t4["cost"], 2) == 0.66
    assert round(t4["tok_gpu"] / t8["tok_gpu"], 2) == 1.17
    mix = I("SYS-DS-INPUT-TOK") / 168e9         # SYS-DS-OUTPUT-TOK = 168 B
    assert round(mix, 1) == 3.6
    e8, e4 = layout(8, 2048, 2048), layout(4, 2048, 2048)
    assert round(e8["tok_gpu"]) == 1097 and round(e4["tok_gpu"]) == 1033, (e8["tok_gpu"], e4["tok_gpu"])
    assert e8["users"] == 300 and e4["users"] == 97
    assert round(e4["ttft"]) == 540 and e4["ttft"] > I("SLO-L70B2-INT-TTFT"), e4["ttft"]
    return t4["tok_gpu"] / t8["tok_gpu"]


# ---------------------------------------------------------------- 128K prefill across GPUs
def ch15_long_prompt():
    """Llama-3.1-8B, one 131,072-token prompt, causal, BF16 peak (Chapter 8: 6.54 s, 70% attention).
    DER-CH15-CP8-FLOOR (0.82 s), DER-CH15-CP-KV-TOTAL (17.2 GB), DER-CH15-CP-RX8 (15.0 GB),
    DER-CH15-CP-T8 (33 ms), DER-CH15-TP-MSG-128K (1.07 GB), DER-CH15-TP-AR-128K (4.2 ms),
    DER-CH15-TP-COMM-128K (0.27 s), DER-CH15-TP8-128K (1.09 s), DER-CH15-TP-BYTES-GPU (120 GB),
    DER-CH15-CP-TP-RATIO (8x), DER-CH15-CP-NMIN (14), DER-CH15-CP16-FLOOR (0.41 s),
    DER-CH15-CP-RX16 (16.1 GB), DER-CH15-CP-NIC16 (322 ms), DER-CH15-CP-ATT16 (284 ms),
    DER-CH15-CP16-FA3 (0.505 s, just over 500 ms)."""
    S = 131_072
    L8, d8 = int(I("MOD-L8B-LAYERS")), int(I("MOD-L8B-HEADS")) * int(I("MOD-L8B-HEADDIM"))
    pmm = rc.der_pmm_l8b()
    mm = 2 * pmm * S / F
    att = 2 * L8 * d8 * S ** 2 / F
    tot = mm + att
    assert round(tot, 2) == 6.54 and round(att / tot * 100) == 70
    cp8 = tot / 8
    assert round(cp8, 2) == 0.82
    kv_total = S * rc.der_kv_l8b() / GB
    assert round(kv_total, 1) == 17.2
    rx8 = kv_total * 7 / 8
    t8 = rx8 * GB / LINK * 1e3
    assert round(rx8, 1) == 15.0 and round(t8) == 33, (rx8, t8)
    msg = S * int(I("MOD-L8B-HIDDEN")) * 2
    assert round(msg / GB, 2) == 1.07
    ar = t_ar(8, msg) * 1e3
    assert round(ar, 1) == 4.2, ar
    comm = 2 * L8 * ar / 1e3
    assert round(comm, 2) == 0.27, comm
    tp8 = cp8 + comm
    assert round(tp8, 2) == 1.09
    tp_bytes = 2 * L8 * 1.75 * msg / GB
    assert round(tp_bytes) == 120 and round(tp_bytes / rx8) == 8, tp_bytes
    nmin = math.ceil(tot / (I("SLO-L8B-INT-TTFT") / 1e3))
    assert nmin == 14
    cp16 = tot / 16
    assert round(cp16, 2) == 0.41
    rx16 = kv_total * 15 / 16
    nic16 = rx16 * GB / (I("HW-DGXH100-NIC") / 8 * GB) * 1e3
    att16 = att / 16 * 1e3
    assert round(rx16, 1) == 16.1 and round(nic16) == 322 and round(att16) == 284, (rx16, nic16, att16)
    fa3 = rc.der_fa3_util() / 100
    cp16_fa3 = mm / 16 + att / 16 / fa3
    assert round(cp16_fa3, 3) == 0.505 and cp16_fa3 > 0.5, cp16_fa3   # just over the 500 ms limit
    att16_fa3 = att / 16 / fa3 * 1e3
    assert round(att16_fa3) == 380 and att16_fa3 > nic16, att16_fa3     # DER-CH15-CP-ATT16-FA3
    # Benchmark context: 128K in 3.8 s for 405B on 128 GPUs; 1M in 77 s; ratio 20x for 8x tokens
    assert round(I("PAP-CP-1M") / I("PAP-CP-128K")) == 20
    return cp16_fa3


# ---------------------------------------------------------------- DeepSeek layout and EP traffic
def ch15_deepseek():
    """DER-CH15-DS-PRE-GPUS (32), DER-CH15-DS-DEC-GPUS (144), DER-CH15-DS-PRE-EXP (9 routed per GPU),
    DER-CH15-DS-DEC-EXP (2), DER-CH15-EP-DISPATCH (57.3 KB), DER-CH15-EP-COMBINE (114.7 KB),
    DER-CH15-EP-BYTES-TOK (9.98 MB per token, upper bound), DER-CH15-EP-GBS (18.5 GB/s per GPU),
    DER-CH15-EP-NIC-SHARE (37%), DER-CH15-EP-TOK-DEST (4.9 tokens per destination GPU per step)."""
    experts = int(I("MOD-DSV3-EXPERTS")) + 32         # + SYS-DS-*-LAYOUT redundant experts
    pre, dec = 4 * 8, 18 * 8
    assert experts / pre == 9 and experts / dec == 2
    h = int(I("MOD-DSV3-HIDDEN"))
    k = int(I("MOD-DSV3-ACTEXP"))
    disp, comb = k * h * 1, k * h * 2                 # FP8 dispatch, BF16 combine (Day 6)
    assert round(disp / 1e3, 1) == 57.3 and round(comb / 1e3, 1) == 114.7
    per_tok = (disp + comb) * 58 / 1e6                # 58 MoE layers
    assert round(per_tok, 2) == 9.98
    gbs = per_tok * rc.der_ds_dec_pergpu() / 1e3
    assert round(gbs, 1) == 18.5
    share = gbs / I("PAP-DSV3-IB-BW")
    assert round(share * 100) == 37
    conc_gpu = 705 / 8                                # DER-CH11-DS-CONC-NODE per GPU
    dest = conc_gpu * k / dec
    assert round(dest, 1) == 4.9
    return per_tok


def ch15_exercises():
    """Exercise 2: Llama-3.1-70B FP8 at TP4: 17.4 GB read per GPU, 5.19 ms floor (same as BF16 TP8).
    Exercise 5 (training): 16 bytes per parameter × 70.6 B = 1,129 GB; inference BF16 141 GB; 8x."""
    rd = PMM70 * 1 / 4 / GB
    assert round(rd, 1) == 17.4 and round(rd * GB / BW * 1e3, 2) == 5.19
    tr = 16 * P70 / GB
    assert round(tr) == 1129 and round(tr / (2 * P70 / GB)) == 8
    return tr


def ch15_extras():
    """DER-CH15-ALGBW-16K (1.1 GB/s), DER-CH15-BUSBW-16K (1.9 GB/s, "about 2"), DER-CH15-TRY-BUSBW (350 GB/s),
    DER-CH15-TRY-T (5.0 ms), DER-CH15-WT-TP4 (10.37 ms), DER-CH15-TP4-SWEEP (12.0-18.4 ms; 3.5x-2.3x, Figure 15.2),
    DER-CH15-TRY-70B-MM (18.4 s), DER-CH15-TRY-70B-N (10 GPUs), exercise 1 (256 GB/s algbw, 384 GB/s busbw, 85%)."""
    t16 = t_ar(8, 16384)
    alg = 16384 / t16 / 1e9
    bus = alg * 1.75
    assert round(alg, 1) == 1.1 and round(bus, 1) == 1.9, (alg, bus)
    assert round(200 * 1.75) == 350 and 1e9 / 200e9 * 1e3 == 5.0
    wt4 = w_read_ms(4)
    assert round(wt4, 2) == 10.37
    lo4, hi4 = wt4 + 1.6, wt4 + 8.0
    assert round(lo4, 1) == 12.0 and round(hi4, 1) == 18.4
    assert round(w_read_ms(1) / lo4, 1) == 3.5 and round(w_read_ms(1) / hi4, 1) == 2.3
    mm = 2 * PMM70 * 131_072 / F
    assert round(mm, 1) == 18.4 and math.ceil(mm / 2) == 10, mm
    alg1, bus1 = 256e6 / 1e-3 / 1e9, 256e6 / 1e-3 / 1e9 * 1.5
    assert alg1 == 256 and bus1 == 384 and round(bus1 / 450 * 100) == 85
    return bus


# ---------------------------------------------------------------- why the replicas win (engagement pass)
def ch15_payoff():
    """What it's worth, the reason and the money. DER-CH15-AR-TOK-TP8 (12.8 µs of all-reduce per token in
    the step), DER-CH15-AR-TOK-TP4 (12.9 µs): about 13 µs at either width, but TP8 holds 8 GPUs for it and
    TP4 only 4. DER-CH15-NODE-TOK-TP8 (5,780 output tokens/s per node), DER-CH15-NODE-TOK-2TP4 (6,770),
    DER-CH15-NODE-USD-HR ($16 per node-hour), TokenWeave range check (model 30% > 23%), default-chunk case at 2,048/2,048: DER-CH15-STEP-TP4-CHUNK
    (107 ms step carrying one whole 2,048-token prompt), DER-CH15-TTFT-TP4-CHUNK (130 ms = one normal step
    of waiting + that step)."""
    t8, t4 = layout(8), layout(4)
    a8 = t8["comm"] / (t8["users"] + t8["ptok"]) * 1e3
    a4 = t4["comm"] / (t4["users"] + t4["ptok"]) * 1e3
    assert round(a8, 1) == 12.8 and round(a4, 1) == 12.9, (a8, a4)
    assert round(a8) == round(a4) == 13
    n8, n4 = t8["tok_gpu"] * 8, t4["tok_gpu"] * 8
    assert round(n8, -1) == 5780 and round(n4, -1) == 6770, (n8, n4)
    usd = 8 * I("CONV-GPU-PRICE-2")
    assert usd == 16
    assert round(t8["comm"] / t8["step"] * 100) == 30 > TW_RANGE_HI
    # vLLM's default chunk budget (8,192 tokens) takes a whole 2,048-token prompt in one TP4 step.
    B, n, s_in = 97, 4, 2048
    assert B + s_in <= I("SYS-VLLM0230-BUDGET-H100")
    T = B + s_in
    tmm = max(2 * PMM70 * T / n / F, 2 * PMM70 / n / BW)
    tkv = B * CTX * KV70 / n / BW
    tpa = 2 * L70 * D70 * s_in ** 2 / (n * F)
    tc = N_AR * t_ar(n, T * D70 * 2)
    big = (tmm + tkv + tpa + tc) * 1e3
    e4 = layout(4, 2048, 2048)
    ttft = big + e4["step"]
    assert round(big) == 107 and round(ttft, -1) == 130, (big, ttft)
    assert big > I("SLO-L70B2-INT-TPOT") and ttft < I("SLO-L70B2-INT-TTFT")
    return ttft


def ch15_fixpass2():
    """Part III review pass. DER-CH15-NCCL-STEP (1.1 µs per ring step: 15.0 / 14), DER-CH15-WMM-GB (139 GB of
    matmul weights, 2 · P_mm; the 141 GB files add embeddings), DER-CH15-PTOK-TP8 (693 prompt tokens per step),
    DER-CH15-PTOK-TP4 (291), DER-CH15-TTOK-TP4 (388 tokens per TP4 step), TTFT step counts (5 + 1 and 11 + 1),
    DER-CH15-YEAR-USD (about $24,000 a year per node: 17.1% more rent for the same tokens, 8,760 h),
    DER-CH15-EVEN-RATIO (TP8 wins the 2,048 / 2,048 mix by 6%)."""
    st = alpha_ring(8) / 14
    assert round(st, 1) == 1.1, st
    wmm = 2 * PMM70 / GB
    assert round(wmm) == 139 and round(wmm / 8, 1) == 17.4
    t8, t4 = layout(8), layout(4)
    assert round(t8["ptok"]) == 693 and round(t4["ptok"]) == 291
    assert round(t4["users"] + t4["ptok"]) == 388
    assert math.ceil(S_IN / t8["ptok"]) == 5 and math.ceil(S_IN / t4["ptok"]) == 11
    year = 8 * I("CONV-GPU-PRICE-2") * 8760 * (t4["tok_gpu"] / t8["tok_gpu"] - 1)
    assert round(year, -3) == 24000, year
    e8, e4 = layout(8, 2048, 2048), layout(4, 2048, 2048)
    ev = e8["tok_gpu"] / e4["tok_gpu"] - 1
    assert round(ev * 100) == 6, ev
    return year
