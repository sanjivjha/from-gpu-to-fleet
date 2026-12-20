"""Chapter 16. Serving fleets.

One asserting function per group of DER-CH16-* rows in sources/derived/ch16.md.
Every Worked numbers value, table cell, Try it and exercise answer, and plotted
figure value comes from here (figures/src/ch16_figs.py imports this module).

Inputs:
- rc.I(...) and rc.der_*() for rows recompute.py carries;
- sheet(ID) for verified numbers.md rows that INPUTS does not carry (the eleven
  PAP rows the first draft proposed were verified and added on 6 Dec 2026;
  ch16_sheet_rows checks the values the text prints against them);
- Chapter 9's co-located MLPerf-shape result, imported from ch09.py, so Table 16.2
  uses one accounting rule on both sides (prompt tokens skip the LM head).
Values the chapter labels "example input" sit in EXAMPLE.
"""
import math
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import recompute as rc  # noqa: E402
import ch09 as C9  # noqa: E402
import ch15 as C15  # noqa: E402  (Chapter 15's ring all-reduce, DER-CH15-TW-PRED-4K)

I = rc.I
GB = 1e9
GIB = 2 ** 30
_NUMBERS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "sources", "numbers.md")


def sheet(id_: str):
    """Value cell of a numbers.md row (float, or (lo, hi) for a range)."""
    for line in open(_NUMBERS, encoding="utf-8"):
        if line.startswith(f"| {id_} |"):
            cell = line.split("|")[2].strip().lstrip("~<").replace(",", "")
            cell = re.sub(r"\s*\(±[\d.]+\)", "", cell)
            cell = cell.replace("k", "e3") if re.fullmatch(r"[\d.]+k", cell) else cell
            parts = re.split(r"\s*[–-]\s*", cell)
            vals = [float(p) for p in parts]
            return vals[0] if len(vals) == 1 else tuple(vals)
    raise KeyError(id_)


# Published rows the text prints, with the value printed (checked by ch16_sheet_rows).
TEXT_ROWS = {
    "PAP-DISTSERVE-XFER-SHARE": 0.1,     # % of total latency (less than), OPT-175B, ShareGPT
    "PAP-DISTSERVE-XFER-P95": 30.0,      # ms: over 95% of requests transfer in less than this
    "PAP-DEFLECT-PREFILL-SHARE": (2.0, 23.0),   # % of p95 TTFT, 2P2D A100 cluster
    "PAP-CACHEROUTE-HIT-BLIND": 64.1,    # % served KV hit rate, cache-blind balancing
    "PAP-CACHEROUTE-HIT": 93.2,          # % with CacheRoute
    "PAP-CACHEROUTE-QPS": 2.3,           # x the strongest of five baselines at a 3.5 s p99 TTFT
    "PAP-LOOKAHEAD-REACTIVE": 63.5,      # % TTFT SLO violations, reactive KEDA
    "PAP-LOOKAHEAD-PRED": 3.7,           # % with a delay-aware lookahead controller
    "PAP-DUALMAP-CAP": 2.25,             # x (up to)
    "PAP-FOUNDRY-L8B-AFTER": 1.3,        # s, Llama3-8B, H200 (DP degree not stated)
    "PAP-FOUNDRY-Q235-AFTER": 3.9,       # s, Qwen3-235B-A22B, eight H200s
}


def ch16_sheet_rows():
    """The published values the text prints equal their numbers.md rows."""
    for id_, v in TEXT_ROWS.items():
        assert sheet(id_) == v, (id_, sheet(id_), v)
    return len(TEXT_ROWS)


# Teaching inputs the chapter labels "example input".
EXAMPLE = {
    "prompt_70b": 4096,        # tokens, the Llama-3.1-70B prompt of the Worked numbers box
    "replicas": 8,             # round-robin Try it
    "queue_targets": (3, 5),   # GKE's starting range, mapped through M/M/1
    "keda_waiting": 20,        # Listing 16.1 Try it: requests waiting across the pool
    "keda_threshold": 3,
    "keda_running": 400,       # requests running across the pool (second trigger)
    "keda_run_threshold": 48,  # running requests per replica (second trigger)
    "growth_per_min": 0.01,    # load growth for the headroom sentence
    "ex_prompt": 16384,        # exercise 1
    "ex_rr_replicas": 4,       # exercise 3
}

PRICE = I("SYS-DS-GPUHR-PRICE")          # CONV-GPU-PRICE-2


def _f():
    return I("HW-H100SXM-BF16") * 1e12


def _nic():
    """One 400 Gb/s NIC in GB/s per second of bytes (BEN-DGXB200-NIC): 50e9 bytes/s."""
    return sheet("BEN-DGXB200-NIC") * 1e9 / 8


def _nvlink_one_way():
    return sheet("HW-H100SXM-LINK") / 2 * 1e9      # 900 GB/s both directions -> 450 one way


def _kv(model):
    return {"l8b": rc.der_kv_l8b(), "l70b": rc.der_kv_l70b(), "dsv3": rc.der_kv_dsv3()}[model]


# ---------------------------------------------------------------------------
# Prefill pools: tokens/s per GPU at BF16 peak (compute floors, as in Chapter 7)
# ---------------------------------------------------------------------------
def prefill_l8b():
    """Chapter 7's TTFT floor for a 2,048-token Llama-3.1-8B prompt on one H100, and the rate it
    implies (DER-CH07-PREFILL-RATE, about 68,000 prompt tokens/s per GPU)."""
    nolm = rc.der_pmm_l8b() - I("MOD-L8B-VOCAB") * I("MOD-L8B-HIDDEN")
    s = 2048
    t = (2 * nolm * s + 2 * I("MOD-L8B-LAYERS") * I("MOD-L8B-HEADS") * I("MOD-L8B-HEADDIM") * s ** 2) / _f()
    rate = s / t
    assert abs(t * 1e3 - 30.0) < 0.05 and round(rate, -3) == 68000, (t, rate)
    return t, rate


def prefill_l70b():
    """DER-CH16-PREFILL-70B-MS (73.6 ms: a 4,096-token Llama-3.1-70B prompt on eight H100s at dense
    BF16 peak, TP8, communication excluded; matmuls without the LM head plus causal attention, the
    method of Chapter 7) and DER-CH16-PREFILL-70B-RATE (about 7,000 prompt tokens/s per GPU)."""
    nolm = rc.der_pmm_l70b() - I("MOD-L70B-VOCAB") * I("MOD-L70B-HIDDEN")
    s = EXAMPLE["prompt_70b"]
    flops = 2 * nolm * s + 2 * I("MOD-L70B-LAYERS") * I("MOD-L70B-HEADS") * I("MOD-L70B-HEADDIM") * s ** 2
    t = flops / (8 * _f())
    rate = s / (8 * t)
    assert round(t * 1e3, 1) == 73.6 and round(rate, -1) == 6950, (t, rate)
    return t, rate


def prefill_l70b_comm():
    """The same prefill with Chapter 15's all-reduces added by the sum rule: two per layer (after
    attention and after the MLP), each a ring all-reduce of 4,096 x 8,192 BF16 activations over eight
    H100s, 276 us (DER-CH15-TW-PRED-4K, imported from ch15.py). 160 x 276 us = 44 ms; 73.6 + 44 =
    about 118 ms (DER-CH16-PREFILL-70B-AR); about 4,350 prompt tokens/s per GPU
    (DER-CH16-PREFILL-70B-RATE)."""
    t_math, _ = prefill_l70b()
    s_in = EXAMPLE["prompt_70b"]
    ar = C15.t_ar(8, s_in * I("MOD-L70B-HIDDEN") * 2)
    n_ar = 2 * I("MOD-L70B-LAYERS")
    t = t_math + n_ar * ar
    rate = s_in / (8 * t)
    assert round(ar * 1e6) == 276 and n_ar == 160 and round(n_ar * ar * 1e3) == 44
    assert round(t * 1e3) == 118 and round(rate, -1) == 4350, (t, rate)
    return t, rate


def ch16_prefill_pools():
    """DER-CH16-PREFILL-70B-MS (73.6 ms of math), DER-CH16-PREFILL-70B-AR (about 118 ms with the
    all-reduces), DER-CH16-PREFILL-70B-RATE (about 4,350 prompt tokens/s per GPU, all-reduces in),
    DER-CH16-TTFT70-SHARE (26%: about 118 ms against MLPerf's 450 ms Llama-2-70B interactive TTFT,
    a same-size proxy; 16% for the math alone)."""
    t70, _ = prefill_l70b()
    tc, rc_ = prefill_l70b_comm()
    ttft = sheet("SLO-L70B2-INT-TTFT")
    assert round(t70 * 1e3 / ttft * 100) == 16 and round(tc * 1e3 / ttft * 100) == 26
    return rc_


# ---------------------------------------------------------------------------
# Worked numbers: moving one prompt's KV (Llama-3.1-70B, 4,096 tokens)
# ---------------------------------------------------------------------------
def kv_transfer():
    kv = _kv("l70b") * EXAMPLE["prompt_70b"]
    moon = sheet("BEN-MOONTE-8X400") * 1e9
    eight = 8 * _nic()
    out = dict(
        kv_gb=kv / GB,
        one_nic_ms=kv / _nic() * 1e3,
        moon_ms=kv / moon * 1e3,
        eight_ms=kv / eight * 1e3,
        nvl8_ms=kv / (8 * _nvlink_one_way()) * 1e3,   # each GPU of the TP8 group over its own NVLink
        moon_share=moon / eight,
        itl_share=kv / _nic() * 1e3 / sheet("SLO-L70B2-INT-TPOT"),
        ttft_share=kv / _nic() * 1e3 / sheet("SLO-L70B2-INT-TTFT"),
    )
    assert kv == 1_342_177_280 and round(out["kv_gb"], 2) == 1.34
    assert round(out["one_nic_ms"], 1) == 26.8 and round(out["moon_ms"], 1) == 7.1
    assert round(out["eight_ms"], 1) == 3.4 and round(out["nvl8_ms"], 2) == 0.37
    assert round(out["moon_share"] * 100, 1) == 47.5
    assert round(out["itl_share"] * 100) == 67 and round(out["ttft_share"] * 100) == 6
    return out


def ch16_kv_transfer():
    """DER-CH16-KV-L70B-4K (1.34 GB), -XFER-1NIC (26.8 ms), -XFER-MOON (7.1 ms), -XFER-8NIC (3.4 ms),
    -XFER-8NVL (0.37 ms over eight NVLinks), -MOON-SHARE (47.5%), -XFER-ITL-SHARE (67% of 40 ms), -XFER-TTFT-SHARE (6% of
    450 ms)."""
    return kv_transfer()["one_nic_ms"]


def ch16_other_requests():
    """DER-CH16-KV-DS-REQ (351 MB: DeepSeek-V3/R1 MLA cache at its published mean of 4,989 tokens),
    DER-CH16-XFER-DS-1NIC (7.0 ms over one 400 Gb/s NIC), DER-CH16-XFER-DS-SHARE (47% of the 15 ms
    interactive TPOT), DER-CH16-XFER-L8B-1NIC (5.4 ms for a 2,048-token Llama-3.1-8B request,
    268 MB), DER-CH16-EX1-KV (5.37 GB for 16,384 tokens of Llama-3.1-70B), DER-CH16-EX1-MS (28.3 ms
    at Mooncake's 190 GB/s), DER-CH16-EX1-SHARE (71% of a 40 ms TPOT)."""
    ds = _kv("dsv3") * sheet("SYS-DS-KVLEN")
    ds_ms = ds / _nic() * 1e3
    l8 = _kv("l8b") * 2048
    l8_ms = l8 / _nic() * 1e3
    ex = _kv("l70b") * EXAMPLE["ex_prompt"]
    ex_ms = ex / (sheet("BEN-MOONTE-8X400") * 1e9) * 1e3
    assert round(ds / 1e6) == 351 and round(ds_ms, 1) == 7.0
    assert round(ds_ms / sheet("SLO-R1-INT-TPOT") * 100) == 47
    assert round(l8 / 1e6) == 268 and round(l8_ms, 1) == 5.4
    assert round(ex / GB, 2) == 5.37 and round(ex_ms, 1) == 28.3
    assert round(ex_ms / sheet("SLO-L70B2-INT-TPOT") * 100) == 71          # DER-CH16-EX1-SHARE
    return ds_ms


# ---------------------------------------------------------------------------
# Table 16.3: KV a prefill pool ships, per GPU and per 8-GPU node
# ---------------------------------------------------------------------------
def kv_traffic():
    _, r8 = prefill_l8b()
    _, r70 = prefill_l70b_comm()
    rds = rc.der_ds_pre_pergpu()
    rows = {}
    for name, rate, kv in (("l8b", r8, _kv("l8b")), ("l70b", r70, _kv("l70b")), ("dsv3", rds, _kv("dsv3"))):
        per_gpu = rate * kv
        rows[name] = dict(rate=rate, kv=kv, gpu_gbs=per_gpu / GB, node_gbs=8 * per_gpu / GB,
                          nic_share=8 * per_gpu / _nic())
    r = rows
    assert round(r["l8b"]["gpu_gbs"], 1) == 8.9 and round(r["l8b"]["node_gbs"]) == 72
    assert round(r["l8b"]["nic_share"] * 100) == 143
    assert round(r["l70b"]["gpu_gbs"], 1) == 1.4 and round(r["l70b"]["node_gbs"]) == 11
    assert round(r["l70b"]["nic_share"] * 100) == 23
    assert round(r["dsv3"]["gpu_gbs"], 2) == 0.65 and round(r["dsv3"]["node_gbs"], 1) == 5.2
    assert round(r["dsv3"]["nic_share"] * 100) == 10
    assert round(r["l8b"]["gpu_gbs"] / r["l70b"]["gpu_gbs"], 1) == 6.3
    assert round(r["l8b"]["rate"] / r["l70b"]["rate"]) == 16
    return rows


def ch16_kv_traffic():
    """DER-CH16-KVOUT-L8B (8.9 GB/s per GPU; 72 GB/s per node, 143% of one NIC), DER-CH16-KVOUT-L70B
    (1.4 GB/s at the all-reduce rate; 11 GB/s per node, 23%), DER-CH16-KVOUT-DS (0.65 GB/s; 5.2 GB/s,
    10%), DER-CH16-KVOUT-RATIO (6.3 times: Llama-3.1-8B against Llama-3.1-70B per GPU; 16 times the
    prompt rate)."""
    return kv_traffic()["l8b"]["gpu_gbs"]


# ---------------------------------------------------------------------------
# Table 16.2: co-located against disaggregated, Llama-3.1-8B at MLPerf's 2,048-in / 128-out shape
# ---------------------------------------------------------------------------
def split():
    _, r8 = prefill_l8b()
    pre_rps = r8 / 2048                                   # requests/s per prefill GPU
    w = 2 * rc.der_pmm_l8b()                              # BF16 weight bytes read per step
    step = (w + 193 * 2048 * _kv("l8b")) / (I("HW-H100SXM-BW") * 1e12)
    dec_tok = 193 / step                                  # DER-CH03-AGG-B193-S2K
    dec_rps = dec_tok / 128
    ratio = dec_rps / pre_rps                             # prefill GPUs per decode GPU
    gpu_s = 1 / pre_rps + 1 / dec_rps                     # GPU-seconds per request
    dis_tok = 128 / gpu_s                                 # output tokens/s per GPU, whole fleet
    pre_share = (1 / pre_rps) / gpu_s
    # Chapter 9's co-located result (DER-CH09-MLP-*): same rule, prompt tokens skip the LM head
    co = C9._ch09_mlperf_shape()
    co_step, co_tok = co["step"] / 1e3, co["agg"]         # 29.7 ms, about 3,030 tokens/s per GPU
    gain = dis_tok / co_tok - 1
    cost_dis = PRICE / 3600 / dis_tok * 1e6
    cost_co = PRICE / 3600 / co_tok * 1e6
    kv_in = dec_rps * 2048 * _kv("l8b")                   # bytes/s arriving at one decode GPU
    out = dict(pre_rps=pre_rps, dec_rps=dec_rps, ratio=ratio, dis_tok=dis_tok, co_tok=co_tok,
               gain=gain, pre_share=pre_share, cost_dis=cost_dis, cost_co=cost_co, step=step,
               kv_in_gbs=kv_in / GB, kv_in_node_gbs=8 * kv_in / GB,
               kv_in_node_share=8 * kv_in / (8 * _nic()), co_step=co_step, room_ms=(co_step - step) * 1e3)
    assert round(pre_rps, 1) == 33.3 and round(dec_rps, 1) == 75.6 and round(ratio, 1) == 2.3
    assert co["users"] == 90 and round(co_step * 1e3, 1) == 29.7
    assert round(dis_tok, -1) == 2960 and round(co_tok, -1) == 3030 and round(gain * 100) == -2, gain
    assert round(pre_share * 100) == 69
    assert round(cost_dis, 3) == 0.188 and round(cost_co, 3) == 0.183
    assert round(out["room_ms"]) == 10                    # TPOT room: 29.7 - 19.9 ms, about 10 ms
    assert round(I("SLO-L8B-INT-TPOT") - co_step * 1e3, 1) == 0.3   # DER-CH16-CO-MARGIN
    assert round(step * 1e3, 1) == 19.9
    assert round(kv_in / GB, 1) == 20.3 and round(out["kv_in_node_share"] * 100) == 41
    assert round(out["kv_in_node_gbs"]) == 162
    return out


def ch16_kv_length():
    """Table 16.2 caption. Steps read 2,048 tokens of context per user, as in Chapter 9. At the final
    2,176 (2,048 + 128): a decode-only H100 holds 182 users (DER-CH16-DEC-USERS-2176), co-location
    89 (DER-CH16-CO-USERS-2176), and the split still loses about 3% (DER-CH16-DIS-GAIN-2176: 2,906
    against 2,988). Charging only the split side at 2,176 would print about 4%. The co-located step
    is Chapter 9's sum rule with S as a parameter; at S = 2,048 it reproduces ch09.py exactly."""
    f, bw = _f(), I("HW-H100SXM-BW") * 1e12
    kv, pmm = _kv("l8b"), rc.der_pmm_l8b()
    lm = I("MOD-L8B-VOCAB") * I("MOD-L8B-HIDDEN")
    attn = 2 * I("MOD-L8B-LAYERS") * I("MOD-L8B-HEADS") * I("MOD-L8B-HEADDIM") * 2048 ** 2 / f
    room = rc.ch03_usable_memory() * 1e9                 # DER-CH03-KVROOM-H100-L8B, 51.9 GB

    def co(S):
        def t(b):
            return max(16 * b * 2 * (pmm - lm) / f + b * 2 * pmm / f, 2 * pmm / bw) + b * S * kv / bw + b / 128 * attn
        u = max(b for b in range(1, 200) if t(b) * 1e3 <= I("SLO-L8B-INT-TPOT"))
        return u, u / t(u)

    def dis(S):
        b = math.floor(room / (S * kv))
        step = (2 * pmm + b * S * kv) / bw
        _, r8 = prefill_l8b()
        return b, 128 / (2048 / r8 + 128 * step / b)

    u48, c48 = co(2048)
    ref = C9._ch09_mlperf_shape()
    assert u48 == ref["users"] and abs(c48 - ref["agg"]) < 1e-6
    b48, d48 = dis(2048)
    u76, c76 = co(2176)
    b76, d76 = dis(2176)
    assert b48 == 193 and b76 == 182 and u76 == 89
    assert round(d76, -1) == 2910 and round(c76, -1) == 2990
    assert round((d76 / c76 - 1) * 100) == -3 and round((d76 / c48 - 1) * 100) == -4
    return d76 / c76 - 1


def ch16_split():
    """DER-CH16-PRE-RPS (33.3 requests/s per prefill GPU), DER-CH16-DEC-RPS (75.6 per decode GPU),
    DER-CH16-PD-RATIO (2.3 prefill GPUs per decode GPU), DER-CH16-PRE-SHARE (69% of GPUs do prefill),
    DER-CH16-DIS-TOK (2,960 output tokens/s per GPU), DER-CH16-DIS-GAIN (-2%: about 2% less than
    Ch 9's 3,030), DER-CH16-COST-DIS ($0.188) and DER-CH16-COST-CO ($0.183 per million output tokens),
    DER-CH16-KVIN-DEC (20.3 GB/s into each decode GPU), DER-CH16-KVIN-NODE (162 GB/s per node of
    eight decode GPUs, 41% of its eight NICs)."""
    return split()["dis_tok"]


# ---------------------------------------------------------------------------
# Routing, KV pools, scaling, rollouts
# ---------------------------------------------------------------------------
def ch16_round_robin():
    """DER-CH16-RR-HIT (12.5%: a returning conversation lands on its own replica 1 time in 8 under
    round-robin) and DER-CH16-EX3-RR (25% with 4 replicas)."""
    p = 1 / EXAMPLE["replicas"]
    p4 = 1 / EXAMPLE["ex_rr_replicas"]
    assert p == 0.125 and p4 == 0.25
    return p


def ch16_fetch_vs_recompute():
    """Try it. DER-CH16-FETCH-70B-US (6.55 µs per token over one 400 Gb/s NIC), DER-CH16-RECOMP-70B-US
    (28.8 µs per token of TP8 prefill, all-reduces in), DER-CH16-FETCH-RATIO (4.4 times)."""
    t70, _ = prefill_l70b_comm()
    fetch = _kv("l70b") / _nic() * 1e6
    recomp = t70 / EXAMPLE["prompt_70b"] * 1e6
    assert round(fetch, 2) == 6.55 and round(recomp, 1) == 28.8 and round(recomp / fetch, 1) == 4.4
    assert recomp > fetch / 0.475                         # still wins at 47.5% of line rate
    return recomp / fetch


def ch16_queue_target():
    """M/M/1 mapping of a queue-depth target to utilization: Lq = rho^2 / (1 - rho).
    DER-CH16-RHO-Q3 (79% for 3 waiting), DER-CH16-RHO-Q5 (85% for 5), DER-CH16-LQ-GOODPUT (2.6 waiting
    at Chapter 9's 90%-within-1-s point, rho = 0.77)."""
    def rho(lq):
        return (-lq + math.sqrt(lq * lq + 4 * lq)) / 2
    r3, r5 = (rho(q) for q in EXAMPLE["queue_targets"])
    r9 = (10 - math.log(10)) / 10
    lq9 = r9 ** 2 / (1 - r9)
    assert round(r3 * 100) == 79 and round(r5 * 100) == 85 and round(lq9, 1) == 2.6
    return r3


def ch16_keda():
    """Listing 16.1 Try it. DER-CH16-KEDA-REPLICAS: 20 waiting requests at a threshold of 3 per replica
    ask for ceil(20 / 3) = 7 replicas. DER-CH16-KEDA-RUN-REPLICAS: 400 running requests at 48 per
    replica ask for ceil(400 / 48) = 9. The Kubernetes autoscaler takes the larger of the two
    (DER-CH16-KEDA-MAX, 9), inside the listing's 2 to 16 bounds."""
    n = math.ceil(EXAMPLE["keda_waiting"] / EXAMPLE["keda_threshold"])
    m = math.ceil(EXAMPLE["keda_running"] / EXAMPLE["keda_run_threshold"])
    assert n == 7 and m == 9 and 2 <= max(n, m) <= 16
    return max(n, m)


def ch16_cold_start():
    """DER-CH16-STREAMER-RATE (59.8 GiB/s aggregate, 7.5 GiB/s per GPU: 641 GiB in 10.73 s on eight
    B200s), DER-CH16-WARM-MIN (10.8 minutes: Foundry's 650 s initialization), DER-CH16-WARM-X (61 times
    the NVMe weight load; different models), DER-CH16-HEADROOM (11%: 1% load growth a minute over
    10.8 minutes)."""
    gib = rc.der_ckpt_dsv3_gib()
    rate = gib / sheet("BEN-STREAMER-NVME")
    warm = sheet("PAP-FOUNDRY-Q235-INIT")
    head = EXAMPLE["growth_per_min"] * warm / 60
    assert round(rate, 1) == 59.8 and round(rate / 8, 1) == 7.5
    assert round(warm / 60, 1) == 10.8 and round(warm / sheet("BEN-STREAMER-NVME")) == 61
    assert round(head * 100) == 11
    return rate


def ch16_rollout_cache():
    """Try it. DER-CH16-WIPE-X (2.3 times: prefill work after a rollout empties every prefix cache,
    at DeepSeek's published 56.25% hit rate: 1 / (1 - 0.5625))."""
    hit = rc.der_ds_hitrate() / 100
    x = 1 / (1 - hit)
    assert round(x, 2) == 2.29
    return x


def ch16_exercises():
    """DER-CH16-EX2-HEADROOM (10%: 60 s start, 10% load growth a minute)."""
    h = 0.10 * 60 / 60
    assert h == 0.10
    return h


# ---------------------------------------------------------------------------
# Book-rules edit, 17 Dec 2026: agent sessions and KV tiers (emerging practice)
# ---------------------------------------------------------------------------
AGENT = {"turns": 20, "tokens_per_turn": 1000}     # example inputs, labeled so in the text
PCIE_ONE_WAY = 64e9                                 # HW-H100SXM-PCIE: "128 (64 per direction)" GB/s


def ch16_agent_session():
    """Routing on the session. A 20-turn agent session adding 1,000 tokens a turn (example inputs).
    DER-CH16-AGENT-AFF (20,000 prompt tokens prefilled when every turn hits its cached prefix),
    DER-CH16-AGENT-MISS (210,000 when every turn misses: the whole growing context each time),
    DER-CH16-AGENT-MISS-X (10.5x), DER-CH16-AGENT-RR (186,000: round-robin over 8 replicas hits 1 in 8,
    186,250 unrounded), DER-CH16-AGENT-RR-X (9.3x). Tool waits: DER-CH16-AGENT-KV-GB (6.55 GB of
    Llama-3.1-70B BF16 KV at turn 20), DER-CH16-AGENT-USERS (about five 4,096-token users, 4.88),
    DER-CH16-AGENT-BACK-MS (12.8 ms to bring each GPU's eighth back over its PCIe Gen5 x16 link at
    64 GB/s one way), DER-CH16-AGENT-RECOMP-S (0.58 s of TP8 prefill at Chapter 16's 4,350 prompt
    tokens/s per GPU, a floor: attention grows with context)."""
    n, add = AGENT["turns"], AGENT["tokens_per_turn"]
    aff = n * add
    miss = sum(add * k for k in range(1, n + 1))
    rr = aff + (1 - 1 / EXAMPLE["replicas"]) * (miss - aff)
    assert aff == 20_000 and miss == 210_000 and miss / aff == 10.5
    assert rr == 186_250 and round(rr, -3) == 186_000 and round(rr / aff, 1) == 9.3
    ctx = aff
    kv = ctx * _kv("l70b")
    assert round(kv / GB, 2) == 6.55
    users = ctx / EXAMPLE["prompt_70b"]
    assert round(users, 2) == 4.88 and round(users) == 5
    back_ms = kv / 8 / PCIE_ONE_WAY * 1e3
    assert round(back_ms, 1) == 12.8
    _, rate = prefill_l70b_comm()
    recomp = ctx / (8 * rate)
    assert round(recomp, 2) == 0.58
    return miss / aff


def ch16_kv_tiers():
    """Worked numbers 'Fetch or recompute, tier by tier' (Llama-3.1-70B, TP8 on H100, a 4,096-token prefix).
    DER-CH16-TIER-PERGPU-MB (168 MB per GPU), DER-CH16-TIER-HOST-MS (2.6 ms over PCIe Gen5 x16 at 64 GB/s one
    way), pool rows reuse DER-CH16-XFER-8NIC (3.4 ms) and DER-CH16-XFER-MOON (7.1 ms), DER-CH16-TIER-SSD-MS
    (20.9 ms at Model Streamer's 59.8 GiB/s node aggregate from NVMe, DER-CH14-R1-AGG), recompute
    DER-CH16-PREFILL-70B-AR (about 118 ms), DER-CH16-TIER-SSD-X (5.6x)."""
    kv = _kv("l70b") * EXAMPLE["prompt_70b"]
    per_gpu = kv / 8
    assert round(per_gpu / 1e6) == 168
    host = per_gpu / PCIE_ONE_WAY * 1e3
    assert round(host, 1) == 2.6
    xfer = kv_transfer()
    assert round(xfer["eight_ms"], 1) == 3.4 and round(xfer["moon_ms"], 1) == 7.1
    agg = rc.der_ckpt_dsv3_gib() / sheet("BEN-STREAMER-NVME")   # GiB/s, DER-CH14-R1-AGG
    assert round(agg, 1) == 59.8
    ssd = kv / (agg * GIB) * 1e3
    assert round(ssd, 1) == 20.9
    recomp, _ = prefill_l70b_comm()
    assert round(recomp * 1e3) == 118
    x = recomp * 1e3 / ssd
    assert round(x, 1) == 5.6
    assert max(host, xfer["eight_ms"], xfer["moon_ms"], ssd) < recomp * 1e3   # every tier beats recompute
    return x
