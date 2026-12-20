"""Chapter 17 checks: multi-tenancy and SLOs (style v2, written 6 Dec 2026).

Every value Chapter 17 quotes that is our own arithmetic is computed and
asserted here:
  - LoRA adapter sizes for Llama-3.1-8B at an example rank, and the 500
    fine-tunes of the hook (full copies against adapters);
  - the cost of distinct adapters in one decode step at MLPerf's
    2,048-in / 128-out shape, built on Chapter 9's sum-rule step
    (tools/recompute_ch/ch09.py::_ch09_mlperf_shape), so the two chapters
    cannot drift apart;
  - the MIG fit box (usable memory at the 15% reserve, KV tokens, slice
    bandwidth if it follows the memory share);
  - the tail-at-scale law (Dean and Barroso's 63% and 18%, the agent task),
    the per-call percentile a task-level target needs, and the
    "percentiles do not average" example;
  - "What it's worth" (GPUs and monthly cost for 500 fine-tunes) and the
    exercise answers.

Verified rows are read from sources/numbers.md (SHEET). The two proposed rows for the
1g.20gb profile (PROPOSED) wait for the second-reader check and are registered with setdefault.

Rebased 6 Dec 2026 on Chapter 9's corrected step: prompt tokens skip the LM head
(DER-CH09-PROMPT-PERTOK, 14.11 us), so the MLPerf-shape baseline is 90 users at 29.7 ms.
"""
import functools
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import recompute as rc  # noqa: E402
import ch09 as C9  # noqa: E402

I = rc.I

# Chapter 17 rows verified by the second reader on 6 Dec 2026 (sources/numbers.md, Part III additions),
# plus older sheet rows that recompute.INPUTS does not carry. Read from the sheet and checked.
SHEET = {
    "PAP-TAIL-FANOUT-100": 63,      # % of user requests slower than 1 s: 100 servers, each 1-in-100 slow (CACM 56(2) p. 76)
    "PAP-TAIL-FANOUT-2000": 18,     # % ("almost one in five"; figure label 0.18): 2,000 servers, each 1-in-10,000 slow
    "PAP-TAIL-LEAF-P99": 10,        # ms, p99 for one random leaf request to finish (Table 1, p. 77)
    "PAP-TAIL-ALL-P99": 140,        # ms, p99 for all leaf requests to finish (Table 1, p. 77)
    "PAP-LORA-PARAMS": 10000,       # x fewer trainable parameters than full fine-tuning (GPT-3 175B)
    "PAP-VTC-BOUND": 2,             # x, tight for work-conserving schedulers
    "PAP-DLPM-TPUT": 2.87,          # x, DLPM and D2LPM throughput against VTC (up to; A100s)
    "HW-MIG-H100-1G10-MEM": 10,     # GB, H100 80GB MIG 1g.10gb (1/8 of memory, 1/7 of SMs, up to 7)
    "HW-MIG-H100-2G20-MEM": 20,     # GB, 2g.20gb (2/8 of memory, 2/7 of SMs, up to 3)
    "HW-MIG-H100-3G40-MEM": 40,     # GB, 3g.40gb (4/8 of memory, 3/7 of SMs, up to 2)
    "SYS-DCGMEXP-RENAMED": 23,      # fields renamed in dcgm-exporter 4.9.0 (6 Nov 2026)
    "SYS-DCGMEXP-UNITS": 11,        # of those, fields whose unit changed
    "SYS-VLLM0340-MAXLORAS": 1,     # vLLM v0.34.0 --max-loras default
    "MOD-L8B-NVFP8-CKPT": 9.08,     # GB, NVIDIA's Llama-3.1-8B-Instruct-FP8 checkpoint (embedding and LM head BF16)
    "BEN-MIG-MAX": 7,               # MIG instances per GPU at most (H100 80GB: 1g.10gb x7)
    "BEN-MPS-CLIENTS": 60,          # MPS client CUDA contexts per device per server (default)
    "PAP-PUNICA-LAT": 2,            # ms per token Punica adds
}
for _k, _v in SHEET.items():
    rc.INPUTS.setdefault(_k, C9.sheet(_k))
    assert rc.I(_k) == _v, (_k, rc.I(_k), _v)
rc.INPUTS.setdefault("CONV-GPU-PRICE-2", 2.0)   # NOTATION CONV table: USD per GPU-hour planning price
assert rc.I("CONV-GPU-PRICE-2") == 2.0

# Proposed rows for the second-reader check (closing comment block of the chapter): the 1g.20gb
# profile, which Table 17.5 prices because the published FP8 checkpoint does not fit 1g.10gb.
PROPOSED = {
    "HW-MIG-H100-1G20-MEM": 20,     # GB, H100 80GB MIG 1g.20gb (1/4 of memory, 1/7 of SMs)
    "HW-MIG-H100-1G20-MAX": 4,      # 1g.20gb instances per GPU at most
}
for _k, _v in PROPOSED.items():
    rc.INPUTS.setdefault(_k, _v)

# Memory fraction and SM fraction of each H100 MIG profile (NVIDIA MIG user guide, supported profiles).
MIG = {
    "1g.10gb": ("HW-MIG-H100-1G10-MEM", 1 / 8, 1 / 7, 7),
    "1g.20gb": ("HW-MIG-H100-1G20-MEM", 2 / 8, 1 / 7, 4),
    "2g.20gb": ("HW-MIG-H100-2G20-MEM", 2 / 8, 2 / 7, 3),
    "3g.40gb": ("HW-MIG-H100-3G40-MEM", 4 / 8, 3 / 7, 2),
}

# Example inputs the chapter labels as such (never measurements).
EXAMPLE = {
    "rank": 16,                 # LoRA rank, adapters on all seven projections of every layer
    "fine_tunes": 500,          # the hook: 500 fine-tunes of Llama-3.1-8B
    "users_total": 500,         # "What it's worth": 500 requests in flight across all fine-tunes
    "load_x10": 5000,           # sensitivity: ten requests in flight per fine-tune
    "headroom": 1.30,           # a planning convention, CONV-HEADROOM-30 (S8 fix pass, M4: not a queueing result)
    "cap": 8,                   # distinct adapters allowed in one step (vLLM --max-loras)
    "agent_calls": 20,          # agent task of 20 sequential calls
    "replicas": 10,             # percentiles-do-not-average example: ten replicas, equal traffic
    "fast_p99_s": 0.4,          # p99 TTFT of the nine healthy replicas
    "slow_share": 0.20,         # share of the degraded replica's requests that take 3 s
    "slow_s": 3.0,
    "try_slow_share": 0.05,     # Try it: share of the tenth replica's requests that take 3 s
    "hours_month": 730,
    "ex_calls": 50,             # exercise 3
}

CTX = 2048 + 128            # tokens per request at MLPerf's maximum Llama-3.1-8B shape
RATIO = 2048 / 128          # prompt tokens per output token (DER-CH09-MLP-PROMPT-RATIO)


def _kv_tok():
    return 2 * I("MOD-L8B-LAYERS") * I("MOD-L8B-KVHEADS") * I("MOD-L8B-HEADDIM") * 2


def _params_l8b():
    return I("MOD-L8B-PARAMS")


def _emb():
    return I("MOD-L8B-VOCAB") * I("MOD-L8B-HIDDEN")


@functools.lru_cache(maxsize=None)
def _c9():
    """Chapter 9's step inputs, read once (C9 helpers re-read numbers.md on every call)."""
    shape = C9._ch09_mlperf_shape()
    return dict(users=shape["users"], t_prompt=shape["t_prompt"], t_tok=C9._t_tok(),
                w_read=C9._w_read(), bw=C9._bw(), f_bf16=C9._f_bf16(), pmm=C9._pmm_l8b())


def _base_users():
    return _c9()["users"]


# ---------------------------------------------------------------------------
# LoRA adapter sizes
# ---------------------------------------------------------------------------
def _adapter(rank=None):
    """LoRA on q, k, v, o, gate, up and down of all 32 layers: r · (d_in + d_out) per matrix.
    DER-CH17-LORA-PER-RANK (2,621,440 parameters per unit of rank), DER-CH17-ADAPTER-MB (83.9 MB at
    rank 16, BF16), DER-CH17-ADAPTER-SHARE (0.52% of the BF16 base)."""
    d, f = I("MOD-L8B-HIDDEN"), I("MOD-L8B-FFN")
    kv = I("MOD-L8B-KVHEADS") * I("MOD-L8B-HEADDIM")
    per_layer = (d + d) + 2 * (d + kv) + (d + d) + 2 * (d + f) + (f + d)
    per_rank = per_layer * I("MOD-L8B-LAYERS")
    r = EXAMPLE["rank"] if rank is None else rank
    mb = per_rank * r * 2 / 1e6
    share = per_rank * r * 2 / (_params_l8b() * 2)
    gflop = 2 * per_rank * r / 1e9
    assert per_layer == 81920 and per_rank == 2621440
    if rank is None:
        assert round(mb, 1) == 83.9 and round(share * 100, 2) == 0.52 and round(gflop, 3) == 0.084
    return dict(per_rank=per_rank, mb=mb, share=share, gflop=gflop, bytes=per_rank * r * 2)


def _fine_tunes():
    """The hook. DER-CH17-COPIES-TB (8.03 TB for 500 BF16 copies), DER-CH17-COPIES-H100 (119 H100s of
    usable memory, 68.0 GB each), DER-CH17-ADAPTERS-GB (41.9 GB for 500 rank-16 adapters)."""
    n = EXAMPLE["fine_tunes"]
    copies_tb = n * _params_l8b() * 2 / 1e12
    usable = I("HW-H100SXM-HBM") * (1 - I("CONV-USABLE-15"))
    h100s = math.ceil(n * _params_l8b() * 2 / 1e9 / usable)
    adapters_gb = n * _adapter()["bytes"] / 1e9
    assert h100s == 119
    assert round(copies_tb, 2) == 8.03 and round(adapters_gb, 1) == 41.9
    return dict(copies_tb=copies_tb, h100s=h100s, adapters_gb=adapters_gb, usable=usable)


# ---------------------------------------------------------------------------
# Distinct adapters in one step, on Chapter 9's MLPerf-shape step
# ---------------------------------------------------------------------------
def _step(b, n_adapters, rank=None):
    """Chapter 9's sum-rule step at MLPerf's maximum shape for b users (seconds): prompt tokens skip
    the LM head (t_prompt, DER-CH09-PROMPT-PERTOK), each user's output token pays the full P_mm.
    Plus one LoRA kernel whose time is max(compute, memory): compute = all 17·b tokens through the
    adapters (they sit on the transformer layers, so prompt tokens pay too) at BF16 peak; memory =
    n_adapters × adapter bytes at full bandwidth (each distinct adapter is read once per step)."""
    c = _c9()
    kv = _kv_tok()
    attn = 2 * I("MOD-L8B-LAYERS") * I("MOD-L8B-HEADS") * I("MOD-L8B-HEADDIM") * 2048 ** 2 / c["f_bf16"]
    mm = RATIO * b * c["t_prompt"] + b * c["t_tok"]
    base = max(mm, c["w_read"]) + b * 2048 * kv / c["bw"] + b / 128 * attn
    a = _adapter(rank)
    lora_c = (RATIO + 1) * b * a["gflop"] * 1e9 / c["f_bf16"]
    lora_m = n_adapters * a["bytes"] / c["bw"]
    return base + (max(lora_c, lora_m) if n_adapters else 0.0)


def _users(n_of_b, rank=None):
    slo = I("SLO-L8B-INT-TPOT")
    return max(b for b in range(1, 194) if _step(b, n_of_b(b), rank) * 1e3 <= slo)


def _lora_step():
    """At Chapter 9's 90 users (DER-CH09-MLP-USERS, step 29.7 ms):
    DER-CH17-SPARE-90 (0.33 ms of the 30 ms limit unused), DER-CH17-LORA-ADD-90 (2.25 ms for 90
    distinct adapters), DER-CH17-STEP-90-DISTINCT (31.9 ms), DER-CH17-USERS-DISTINCT (84 users when
    every user brings its own adapter), DER-CH17-USERS-CAP8 (90 users with at most 8 distinct
    adapters per step), DER-CH17-LORA-ADD-8 (0.20 ms for 8 adapters), DER-CH17-ADAPTERS-AT-LIMIT
    (the 14th distinct adapter takes the 90-user step past 30 ms)."""
    b0 = _base_users()
    slo = I("SLO-L8B-INT-TPOT")
    base = _step(b0, 0) * 1e3
    dist = _step(b0, b0) * 1e3
    add = dist - base
    add8 = _step(b0, 8) * 1e3 - base
    spare = slo - base
    users_d = _users(lambda b: b)
    cap = EXAMPLE["cap"]
    users_c = _users(lambda b: min(b, cap))
    at_limit = min(n for n in range(1, b0 + 1) if _step(b0, n) * 1e3 > slo)
    lora_c = _step(b0, 1) * 1e3 - base
    assert b0 == 90 and round(base, 1) == 29.7 and round(spare, 2) == 0.33
    assert round(add, 2) == 2.25 and round(dist, 1) == 31.9
    assert users_d == 84 and users_c == 90 and round(add8, 2) == 0.20 and at_limit == 14
    return dict(b0=b0, base=base, dist=dist, add=add, add8=add8, spare=spare, users_d=users_d,
                users_c=users_c, at_limit=at_limit, lora_c=lora_c, step_d=_step(users_d, users_d) * 1e3)


def _lora_curve():
    """Figure 17.1: the step at 90 users against the number of distinct adapters in it."""
    b0 = _base_users()
    return [(n, _step(b0, n) * 1e3) for n in (0, 1, 4, 8, 14, 30, 45, 60, 75, 90)]


# ---------------------------------------------------------------------------
# MIG fit (Worked numbers box and Table 17.5)
# ---------------------------------------------------------------------------
def _mig():
    """Usable memory per slice at the 15% reserve, KV room after weights, BF16 KV tokens, users at
    2,176 tokens (MLPerf's 2,048 in + 128 out), and the slice's bandwidth if it follows the memory share.
    Box: every weight at 1 byte (DER-W-L8B-FP8, 8.03 GB, an idealization) on 1g.10gb and 2g.20gb;
    BF16 (16.06 GB) on 3g.40gb.
    DER-CH17-MIG-1G-ROOM (0.47 GB), -1G-TOK (about 3,600), -2G-ROOM (8.97 GB), -2G-TOK (about 68,400),
    -2G-USERS (31), -3G-ROOM (17.9 GB), -3G-TOK (about 136,900), -3G-USERS (62), -1G-BW (0.42 TB/s),
    -1G-READ (7.50 GB of FP8 matmul weights read per step, input embedding not read in full),
    -1G-FLOOR (17.9 ms), -1G-TPOT (18.6 ms), -1G-TTFT (101 ms).
    Published checkpoint (MOD-L8B-NVFP8-CKPT, 9.08 GB; embedding and LM head BF16):
    DER-CH17-MIG-1G-HEADX (1.05 GB above the all-FP8 figure), DER-CH17-MIG-1G-HEAD (9.08 GB, over both
    8.5 GB usable at 15% and 9.0 GB at 10%), DER-CH17-MIG-1G20-ROOM (7.92 GB on 1g.20gb),
    DER-CH17-MIG-1G20-TPOT (9.9 ms floor at 0.84 TB/s, if bandwidth follows memory; TTFT as 1g.10gb)."""
    kv = _kv_tok()
    w_fp8 = _params_l8b() * 1 / 1e9
    w_bf16 = _params_l8b() * 2 / 1e9
    ckpt = I("MOD-L8B-NVFP8-CKPT")
    out = {}
    for name, (mid, fmem, fsm, nmax) in MIG.items():
        usable = I(mid) * (1 - I("CONV-USABLE-15"))
        w = w_bf16 if name == "3g.40gb" else (ckpt if name == "1g.20gb" else w_fp8)
        room = usable - w
        tok = room * 1e9 / kv
        out[name] = dict(usable=usable, w=w, room=room, tok=tok, users=int(tok // CTX),
                         bw=I("HW-H100SXM-BW") * fmem, fsm=fsm, nmax=nmax)
    one = out["1g.10gb"]
    one["read_gb"] = C9._pmm_l8b() / 1e9
    one["floor_ms"] = C9._pmm_l8b() * 1 / (one["bw"] * 1e12) * 1e3
    # Both limits for one user alone on the slice (floors, no queue): TPOT = FP8 weight read + its
    # BF16 KV at 2,176 tokens over the slice bandwidth; TTFT = the 2,048-token prefill matmuls
    # (no LM head) at 1/7 of the FP8 peak.
    one["tpot_ms"] = one["floor_ms"] + CTX * kv / (one["bw"] * 1e12) * 1e3
    pmm_nolm = C9._pmm_l8b() - _emb()
    one["ttft_ms"] = 2 * pmm_nolm * 2048 / (I("HW-H100SXM-FP8") * 1e12 * one["fsm"]) * 1e3
    one["headx"] = ckpt - w_fp8
    one["w_head"] = ckpt
    one["usable10"] = I("HW-MIG-H100-1G10-MEM") * 0.90
    t20 = out["1g.20gb"]
    # Published checkpoint reads P_mm at 1 byte plus one more byte per BF16 LM-head weight per step.
    t20["tpot_ms"] = ((C9._pmm_l8b() + _emb()) + CTX * kv) / (t20["bw"] * 1e12) * 1e3
    t20["ttft_ms"] = 2 * pmm_nolm * 2048 / (I("HW-H100SXM-FP8") * 1e12 * t20["fsm"]) * 1e3
    assert round(one["tpot_ms"], 1) == 18.6 and round(one["ttft_ms"]) == 101
    assert round(one["room"], 2) == 0.47 and round(one["tok"], -2) == 3600 and one["users"] == 1
    assert round(out["2g.20gb"]["room"], 2) == 8.97 and round(out["2g.20gb"]["tok"], -2) == 68400
    assert out["2g.20gb"]["users"] == 31
    assert round(out["3g.40gb"]["room"], 1) == 17.9 and round(out["3g.40gb"]["tok"], -2) == 136900
    assert out["3g.40gb"]["users"] == 62
    assert round(one["bw"], 2) == 0.42 and round(one["floor_ms"], 1) == 17.9 and round(one["read_gb"], 2) == 7.50
    assert round(one["headx"], 2) == 1.05 and round(one["w_head"], 2) == 9.08
    assert one["w_head"] > one["usable"] and one["w_head"] > one["usable10"] and one["usable10"] == 9.0
    assert round(t20["room"], 2) == 7.92 and t20["users"] == 27 and t20["nmax"] == I("HW-MIG-H100-1G20-MAX")
    assert round(t20["tpot_ms"], 1) == 9.9 and round(t20["ttft_ms"]) == 101 and round(t20["bw"], 2) == 0.84
    return out


# ---------------------------------------------------------------------------
# Tail at scale (Core law box, Figure 17.2, Try it, exercises)
# ---------------------------------------------------------------------------
def p_any(p, n):
    return 1 - (1 - p) ** n


def _tail():
    """DER-CH17-TAIL-100 (63.4%: Dean and Barroso's 100 servers, 1% slow each), DER-CH17-TAIL-2000
    (18.1%: 2,000 servers, 0.01% each), DER-CH17-TAIL-AGENT (18.2%: 20 calls, 1% each),
    DER-CH17-TAIL-EX50 (39.5%: 50 calls), DER-CH17-PERCALL (0.050% per call for 1% of 20-call
    tasks, so a p99.95 per call)."""
    t100 = p_any(0.01, 100)
    t2000 = p_any(1e-4, 2000)
    agent = p_any(0.01, EXAMPLE["agent_calls"])
    ex50 = p_any(0.01, EXAMPLE["ex_calls"])
    per_call = 1 - 0.99 ** (1 / EXAMPLE["agent_calls"])
    assert round(t100 * 100) == I("PAP-TAIL-FANOUT-100") and round(t2000 * 100) == I("PAP-TAIL-FANOUT-2000")
    assert round(agent * 100, 1) == 18.2 and round(ex50 * 100, 1) == 39.5
    assert round(per_call * 100, 3) == 0.050 and round(100 - per_call * 100, 2) == 99.95
    return dict(t100=t100, t2000=t2000, agent=agent, ex50=ex50, per_call=per_call)


def _no_average():
    """Ten replicas with equal traffic; nine have p99 TTFT 0.4 s; on the tenth, 20% of requests take
    3 s. DER-CH17-MEAN-P99 (0.66 s, mean of the ten p99s), DER-CH17-FLEET-SLOW (2% of all requests
    take 3 s), so the fleet's p99 is 3 s (DER-CH17-FLEET-P99). Try it: with 5% slow on the tenth,
    DER-CH17-TRY-SLOW (0.5% of all requests), under the 1% a p99 allows."""
    n = EXAMPLE["replicas"]
    mean_p99 = ((n - 1) * EXAMPLE["fast_p99_s"] + EXAMPLE["slow_s"]) / n
    slow_share = EXAMPLE["slow_share"] / n
    fleet_p99 = EXAMPLE["slow_s"] if slow_share > 0.01 else None
    try_share = EXAMPLE["try_slow_share"] / n
    assert round(mean_p99, 2) == 0.66 and round(slow_share, 3) == 0.02 and fleet_p99 == 3.0
    assert round(try_share * 100, 1) == 0.5 and try_share < 0.01
    return dict(mean_p99=mean_p99, slow_share=slow_share, fleet_p99=fleet_p99, try_share=try_share)


# ---------------------------------------------------------------------------
# What it's worth
# ---------------------------------------------------------------------------
def _worth():
    """500 fine-tunes of Llama-3.1-8B, 500 requests in flight in all (example input), MLPerf's maximum
    shape. DER-CH17-GPUS-DEDICATED (500 H100s, one per fine-tune), DER-CH17-GPUS-MIG (125: four
    1g.20gb slices per GPU holding the published FP8 checkpoint, one user each), DER-CH17-GPUS-LORA
    (6: 84 users per H100 with every user on its own adapter), DER-CH17-GPUS-LORA-HEAD (8 with a 30%
    margin, the size Chapter 9's queueing example needed), and their monthly cost at $2 per GPU-hour
    over 730 hours (DER-CH17-COST-*). Sensitivity: DER-CH17-GPUS-LORA-X10 (78 with headroom at ten
    requests per fine-tune) and DER-CH17-RATIO-X10 (6.4 times fewer than 500)."""
    n = EXAMPLE["fine_tunes"]
    users = EXAMPLE["users_total"]
    head = EXAMPLE["headroom"]
    dedicated = n
    mig = math.ceil(n / I("HW-MIG-H100-1G20-MAX"))
    per = _lora_step()["users_d"]
    lora = math.ceil(users / per)
    lora_head = math.ceil(users * head / per)
    x10 = math.ceil(EXAMPLE["load_x10"] * head / per)
    price, hours = I("CONV-GPU-PRICE-2"), EXAMPLE["hours_month"]
    cost = {k: v * price * hours for k, v in
            dict(dedicated=dedicated, mig=mig, lora=lora, lora_head=lora_head).items()}
    assert (dedicated, mig, lora, lora_head, x10) == (500, 125, 6, 8, 78)
    assert cost["dedicated"] == 730000 and cost["mig"] == 182500 and cost["lora"] == 8760
    assert cost["lora_head"] == 11680 and round(dedicated / x10, 1) == 6.4
    return dict(dedicated=dedicated, mig=mig, lora=lora, lora_head=lora_head, cost=cost, x10=x10,
                ratio_x10=dedicated / x10)


def _try_rank64():
    """Try its on rank 64 (example). DER-CH17-TRY-R64-MB (335.5 MB each), -GB (16 distinct: 5.37 GB),
    -MS (1.60 ms at 3.35 TB/s), -SPARE-X (about 5 times the 0.33 ms spare), -USERS (86 users per H100
    with 16 distinct rank-64 adapters per step). Table 17.5 redone at rank 64 with every user on its
    own adapter: DER-CH17-TRY-R64-ALL-USERS (69 per H100), DER-CH17-TRY-R64-ALL-GPUS (10 with headroom)."""
    a = _adapter(64)
    r64_gb = 16 * a["bytes"] / 1e9
    r64_ms = 16 * a["bytes"] / C9._bw() * 1e3
    spare = _lora_step()["spare"]
    users16 = _users(lambda b: min(b, 16), 64)
    users_all = _users(lambda b: b, 64)
    gpus_all = math.ceil(EXAMPLE["users_total"] * EXAMPLE["headroom"] / users_all)
    assert round(a["mb"], 1) == 335.5 and round(r64_gb, 2) == 5.37 and round(r64_ms, 2) == 1.60
    assert round(r64_ms / spare) == 5 and users16 == 86 and users_all == 69 and gpus_all == 10
    return dict(mb=a["mb"], gb=r64_gb, ms=r64_ms, times=r64_ms / spare, users16=users16,
                users_all=users_all, gpus_all=gpus_all)


def _noisy():
    """Noisy neighbor on Chapter 9's step. DER-CH17-NOISY-PROMPT-MS (30.0 ms of prompt matmuls and
    attention for one extra 2,048-token prompt), DER-CH17-NOISY-STEP (59.7 ms: the 90-user step if the
    engine takes that prompt in one step)."""
    t_prompt = _c9()["t_prompt"]
    attn = 2 * I("MOD-L8B-LAYERS") * I("MOD-L8B-HEADS") * I("MOD-L8B-HEADDIM") * 2048 ** 2 / C9._f_bf16()
    extra = (2048 * t_prompt + attn) * 1e3
    step = _step(_base_users(), 0) * 1e3 + extra
    assert round(extra, 1) == 30.0 and round(step, 1) == 59.7
    return dict(extra=extra, step=step)


def _exercises():
    """Ex 1: rank-8 adapter on Llama-3.1-8B (41.9 MB); 32 distinct rank-8 adapters read 1.34 GB, 0.40 ms
    per step. Ex 2: 2g.20gb, every weight at 1 byte (31 users). Ex 3 (law: tail at scale): 50 calls at
    1% (39.5%). Ex 4: per-call share for a 99% task target over 50 calls (0.020%, p99.98)."""
    a8 = _adapter()["per_rank"] * 8 * 2
    mb8 = a8 / 1e6
    gb32 = 32 * a8 / 1e9
    ms32 = 32 * a8 / C9._bw() * 1e3
    per50 = 1 - 0.99 ** (1 / 50)
    # Ex 2: Chapter 9's sum-rule step on a 2g.20gb slice at MLPerf's maximum shape, FP8 weights, BF16
    # KV, bandwidth 2/8 of 3.35 TB/s and compute 2/7 of the dense peaks; prompt tokens skip the LM head
    # (DER-CH17-EX2-STEP at 31 users; DER-CH17-EX2-BW, 0.84 TB/s). Memory, not the step, caps the slice.
    pmm, kv = C9._pmm_l8b(), _kv_tok()
    bw = I("HW-H100SXM-BW") * 1e12 * 2 / 8
    f8 = I("HW-H100SXM-FP8") * 1e12 * 2 / 7
    f16 = I("HW-H100SXM-BF16") * 1e12 * 2 / 7
    attn = 2 * I("MOD-L8B-LAYERS") * I("MOD-L8B-HEADS") * I("MOD-L8B-HEADDIM") * 2048 ** 2 / f16
    users = _mig()["2g.20gb"]["users"]
    mm = RATIO * users * 2 * (pmm - _emb()) / f8 + users * 2 * pmm / f8
    step2 = (max(mm, pmm / bw) + users * 2048 * kv / bw + users / 128 * attn) * 1e3
    assert round(mb8, 1) == 41.9 and round(gb32, 2) == 1.34 and round(ms32, 2) == 0.40
    assert round(per50 * 100, 3) == 0.020
    assert users == 31 and round(bw / 1e12, 2) == 0.84 and round(step2, 1) == 23.9
    return dict(mb8=mb8, gb32=gb32, ms32=ms32, per50=per50, step2=step2, bw2=bw / 1e12)


def _extras():
    """Values quoted beside the main results.
    DER-CH17-LORA-GB-90 (7.5 GB: 90 distinct rank-16 adapters read per step), DER-CH17-USERS-DROP (7%:
    90 to 84 users), DER-CH17-COST-GAP (about $718,000 a month: dedicated against adapters with
    headroom), DER-CH17-RATIO-DEDICATED (62.5 times fewer GPUs: 500 / 8)."""
    a = _adapter()
    s = _lora_step()
    gb = s["b0"] * a["bytes"] / 1e9
    drop = (s["b0"] - s["users_d"]) / s["b0"]
    w = _worth()
    gap = w["cost"]["dedicated"] - w["cost"]["lora_head"]
    ratio = w["dedicated"] / w["lora_head"]
    assert round(gb, 1) == 7.5 and round(drop * 100) == 7
    assert round(gap, -3) == 718000 and ratio == 62.5
    m = _mig()
    assert (m["1g.10gb"]["usable"], m["2g.20gb"]["usable"], m["3g.40gb"]["usable"]) == (8.5, 17.0, 34.0)
    return dict(gb=gb, drop=drop, gap=gap, ratio=ratio)


# chNN_* entry points run by tools/recompute.py
def ch17_extras():
    return _extras()["gap"]


def ch17_adapter():
    return _adapter()["mb"]


def ch17_fine_tunes():
    return _fine_tunes()["adapters_gb"]


def ch17_lora_step():
    return _lora_step()["users_d"]


def ch17_mig():
    return _mig()["1g.20gb"]["room"]


def ch17_tail():
    return _tail()["agent"]


def ch17_no_average():
    return _no_average()["mean_p99"]


def ch17_worth():
    return _worth()["lora"]


def ch17_try_rank64():
    return _try_rank64()["users16"]


def ch17_noisy():
    return _noisy()["step"]


def ch17_exercises():
    return _exercises()["mb8"]


if __name__ == "__main__":
    for f in (_adapter, _fine_tunes, _lora_step, _mig, _tail, _no_average, _worth, _try_rank64, _noisy,
              _exercises, _extras):
        print(f.__name__, f())
    print(_lora_curve())
