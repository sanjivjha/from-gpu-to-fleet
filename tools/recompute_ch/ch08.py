"""Chapter 8 checks: the KV cache.

Every derived number in Chapter 8's text, boxes, tables, figures and exercise answers is
computed and asserted here. Rows live in sources/derived/ch08.md (DER-CH08-*).

Inputs come from rc.I(...) (recompute.INPUTS), from rc's derived functions (der_kv_*,
ch03_*), or, for numbers.md rows that are not in INPUTS, from sheet(ID), which reads the
value cell of that row, so a sheet change shows up here as a failed assert.
Labelled example inputs (not sourced numbers) are named in each docstring.
"""
import math
import os
import re

import recompute as rc

I = rc.I
GB = rc.GB
GIB = rc.GIB
KIB = rc.KIB
BF16, FP8 = 2.0, 1.0
S2K = 2048
S128K = 131_072                  # CONV-128K
PREFIX = 1024                    # example input: shared system prompt, tokens
PCIE_ONE_WAY = 64.0              # GB/s; proposed HW-H100SXM-PCIE (128 GB/s both directions)
_NUMBERS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "sources", "numbers.md")


def sheet(id_: str):
    """Value cell of a numbers.md row. Returns a float, or a (lo, hi) tuple for a range."""
    for line in open(_NUMBERS, encoding="utf-8"):
        if line.startswith(f"| {id_} |"):
            cell = line.split("|")[2].strip().lstrip("~<").replace(",", "")
            parts = re.split(r"\s*[–-]\s*", cell)
            vals = [float(p) for p in parts]
            return vals[0] if len(vals) == 1 else tuple(vals)
    raise KeyError(id_)


# ---------------------------------------------------------------------------
# Shared model of one H100 serving Llama-3.1-8B with BF16 weights (Chapter 3's setup)
# ---------------------------------------------------------------------------
def _room():
    return rc.ch03_usable_memory()                       # 51.94 GB of KV room


def _wread():
    return rc.der_pmm_l8b() * BF16 / GB                  # 15.01 GB read per step


def _kv_seq(ctx, b_kv=BF16):
    return ctx * rc.der_kv_l8b() * b_kv / BF16 / GB      # GB per sequence


def _t_mm(n):
    """Weight-matmul kernel time (ms) for n tokens: max(math, weight reads) (NOTATION, one kernel)."""
    comp = n * 2 * rc.der_pmm_l8b() / (I("HW-H100SXM-BF16") * 1e12) * 1e3
    return max(comp, _wread() / I("HW-H100SXM-BW"))


def _step(n, kv_gb):
    """Step time (ms) by the frozen rule (NOTATION, 6 Dec 2026): the SUM of the weight-matmul kernel
    (max of math and weight reads) and the attention kernel (memory-bound, KV bytes over bandwidth)."""
    return _t_mm(n) + kv_gb / I("HW-H100SXM-BW")


def _step_ovl(n, kv_gb):
    """Perfect-overlap floor (ms): one max over the whole step's math and bytes. Quoted only as a floor."""
    comp = n * 2 * rc.der_pmm_l8b() / (I("HW-H100SXM-BF16") * 1e12) * 1e3
    return max(comp, (_wread() + kv_gb) / I("HW-H100SXM-BW"))


def _full(ctx, b_kv=BF16):
    """Users that fit, step time (ms, sum rule), tokens/s per request, tokens/s per GPU, $ per million."""
    n = math.floor(_room() / _kv_seq(ctx, b_kv))
    t = _step(n, n * _kv_seq(ctx, b_kv))
    rate = 1e3 / t
    agg = n * rate
    cost = I("SYS-DS-GPUHR-PRICE") / 3600 / agg * 1e6                     # CONV-GPU-PRICE-2
    return n, t, rate, agg, cost


def ch08_hook_128k():
    """Hook and Worked numbers. DER-CH08-SEQ-128K-H100 (3 users at 131,072 tokens),
    DER-CH08-STEP-128K (19.9 ms), DER-CH08-AGG-128K (151 tokens/s per GPU),
    DER-CH08-COST-128K ($3.68 per million), DER-CH08-COST-2K ($0.057 per million at 193 users),
    DER-CH08-COST-RATIO (64x). Uses DER-KVREQ-L8B-128K (17.18 GB)."""
    n, t, rate, agg, cost = _full(S128K)
    n2, t2, _, agg2, cost2 = _full(S2K)
    assert round(_kv_seq(S128K), 2) == 17.18 and n == 3 and n2 == 193
    assert round(t, 1) == 19.9 and round(agg) == 151 and round(cost, 2) == 3.68
    assert round(agg2) == 9676 and round(cost2, 3) == 0.057
    assert round(cost / cost2) == 64
    assert cost > 2.49            # dearer per token than Chapter 1's batch-1 user (DER-CH01-COST-MTOK-B1, $2.49)
    return n


def ch08_eight_k_and_70b():
    """Worked numbers. DER-CH08-KVSEQ-L8B-8K (1.07 GB per 8,192-token sequence; Ch 3 gives 48 users),
    DER-CH08-KVREQ-L70B-128000 (41.9 GB at 128,000 tokens, matching the SoK's 42 GB),
    DER-CH08-KVREQ-L70B-128K-GIB (40.0 GiB at 131,072 tokens)."""
    s8 = _kv_seq(8192)
    l70_128000 = rc.der_kv_l70b() * 128_000 / GB
    l70_gib = rc.der_kv_l70b() * S128K / GIB
    assert round(s8, 2) == 1.07 and math.floor(_room() / s8) == 48
    assert round(l70_128000, 1) == 41.9 and round(l70_gib, 1) == 40.0
    assert round(l70_128000) == sheet("PAP-KVWALL-KV128K") == 42
    return l70_128000


def ch08_deepseek_mean_length():
    """The problem. SYS-DS-KVLEN (4,989 tokens, DeepSeek's mean KV length per output token, used as an
    example context for Llama-3.1-8B). DER-CH08-KVSEQ-DSLEN (654 MB), DER-CH08-SEQ-DSLEN-H100 (79),
    DER-CH08-AGG-DSLEN (3,970 tokens/s per GPU), DER-CH08-COST-DSLEN ($0.14 per million)."""
    ctx = sheet("SYS-DS-KVLEN")
    assert ctx == 4989
    n, t, rate, agg, cost = _full(int(ctx))
    assert round(_kv_seq(ctx) * 1e3) == 654 and n == 79 and round(agg) == 3970
    assert round(cost, 2) == 0.14
    return n


def ch08_fp8_kv():
    """Fewer bytes at run time and What it's worth. FP8 KV (b_kv = 1), BF16 weights.
    DER-CH08-SEQ-2K-FP8KV (386), DER-CH08-STEP-FP8KV-SUM (21.3 ms: 386 tokens put the weight matmuls
    past their ridge of 295, so 5.86 ms of math plus 15.47 ms of KV reads), DER-CH08-AGG-2K-FP8KV
    (18,105 tokens/s per GPU), DER-CH08-COST-2K-FP8KV ($0.031 per million), DER-CH08-SEQ-128K-FP8KV (6),
    DER-CH08-SEQ-DSLEN-FP8KV (158). Perfect-overlap floor for the same batch: DER-CH08-STEP-FULL (19.9 ms)."""
    n, t, rate, agg, cost = _full(S2K, FP8)
    n128 = _full(S128K, FP8)[0]
    nds = _full(4989, FP8)[0]
    assert n == 386 and round(t, 1) == 21.3 and round(agg) == 18105 and round(cost, 3) == 0.031, (t, agg, cost)
    assert round(_step_ovl(n, n * _kv_seq(S2K, FP8)), 1) == 19.9
    assert n128 == 6 and nds == 158
    # 386 lies above the weight-matmul ridge batch of 295: the matmul kernel turns compute-bound
    assert n > rc.ch03_batch_at_ridge()
    return n


def ch08_prefix_sharing():
    """Prefix caching, the honest failure. Example input: every 2,048-token context starts with the
    same 1,024-token system prompt, stored once. DER-CH08-PREFIX-KV-GB (0.134 GB per copy),
    DER-CH08-PREFIX-LAYER-MB (4.19 MB per layer), DER-CH08-PREFIX-USERS-MEM (385 users fit),
    DER-CH08-PREFIX-STEP-MEM (36.7 ms if every request re-reads the prefix from HBM: 5.84 ms of
    compute-bound matmuls plus 30.85 ms of KV reads), DER-CH08-PREFIX-USERS-SLO (314 users inside
    SLO-L8B-INT-TPOT), DER-CH08-PREFIX-AGG-SLO (10,493 tokens/s per GPU), DER-CH08-PREFIX-GAIN-SLO
    (+8% over 9,676), DER-CH08-PREFIX-STEP-ONCE (21.3 ms if the kernel reads the prefix once) and
    DER-CH08-PREFIX-AGG-ONCE (18,071 tokens/s per GPU). Steps by the sum rule; the perfect-overlap
    floor of the read-once case is DER-CH08-STEP-FULL (19.9 ms)."""
    kv = rc.der_kv_l8b()
    pre = PREFIX * kv / GB
    uniq = (S2K - PREFIX) * kv / GB
    full = S2K * kv / GB
    layer_mb = PREFIX * kv / I("MOD-L8B-LAYERS") / 1e6
    n_mem = math.floor((_room() - pre) / uniq)
    t_mem = _step(n_mem, n_mem * full)
    slo = I("SLO-L8B-INT-TPOT")
    n_slo = max(n for n in range(1, n_mem + 1) if _step(n, n * full) <= slo)
    t_slo = _step(n_slo, n_slo * full)
    agg_slo = n_slo * 1e3 / t_slo
    t_once = _step(n_mem, pre + n_mem * uniq)
    agg_once = n_mem * 1e3 / t_once
    base = _full(S2K)[3]
    assert round(pre, 3) == 0.134 and round(layer_mb, 2) == 4.19
    assert n_mem == 385 and round(t_mem, 1) == 36.7 and t_mem > slo, t_mem
    assert n_slo == 314 and t_slo <= slo and round(agg_slo) == 10493, (n_slo, agg_slo)
    assert round((agg_slo / base - 1) * 100) == 8
    assert round(t_once, 1) == 21.3 and round(agg_once) == 18071, (t_once, agg_once)
    assert round(_step_ovl(n_mem, pre + n_mem * uniq), 1) == 19.9
    return n_slo


def ch08_attention_intensity():
    """Fewer KV bytes by design. Decode-attention intensity 2 (n_h / n_kv) / b_kv (Table 8.2).
    DER-CH03-I-ATTN-DEC (Llama-3.1-8B, 4) reused; DER-CH08-I-L8B-FP8KV (8),
    DER-CH08-I-L70B (8), DER-CH08-I-Q3MOE (8), DER-CH08-I-MHA-L70B (1, if 64 KV heads),
    DER-CH08-I-MQA-L70B (64, if 1 KV head), DER-CH08-KV-L70B-MHA (2,560 KiB per token),
    DER-CH08-KV-L70B-MQA (40 KiB per token)."""
    def i_gqa(nh, nkv, b):
        return 2 * (nh / nkv) / b
    l8 = i_gqa(I("MOD-L8B-HEADS"), I("MOD-L8B-KVHEADS"), BF16)
    l8f = i_gqa(I("MOD-L8B-HEADS"), I("MOD-L8B-KVHEADS"), FP8)
    l70 = i_gqa(I("MOD-L70B-HEADS"), I("MOD-L70B-KVHEADS"), BF16)
    q3 = i_gqa(I("MOD-Q3MOE-HEADS"), I("MOD-Q3MOE-KVHEADS"), BF16)
    mha = i_gqa(I("MOD-L70B-HEADS"), I("MOD-L70B-HEADS"), BF16)
    mqa = i_gqa(I("MOD-L70B-HEADS"), 1, BF16)
    kv_mha = 2 * I("MOD-L70B-LAYERS") * I("MOD-L70B-HEADS") * I("MOD-L70B-HEADDIM") * BF16 / KIB
    kv_mqa = 2 * I("MOD-L70B-LAYERS") * 1 * I("MOD-L70B-HEADDIM") * BF16 / KIB
    assert (l8, l8f, l70, q3, mha, mqa) == (4, 8, 8, 8, 1, 64)
    assert kv_mha == 2560 and kv_mqa == 40
    # direct count for one layer, one request, S tokens: FLOPs 4 n_h S d_h, bytes 2 n_kv S d_h b_kv
    S, nh, nkv, dh = 4096, I("MOD-L8B-HEADS"), I("MOD-L8B-KVHEADS"), I("MOD-L8B-HEADDIM")
    assert (4 * nh * S * dh) / (2 * nkv * S * dh * BF16) == l8
    return l8


def ch08_mla_intensity():
    """MLA in its absorbed form (DeepSeek-V3): per cached token and layer, each of 128 heads does
    2 (d_c + d_rope) FLOPs of scores and 2 d_c FLOPs of output against one latent of
    (d_c + d_rope) b_kv bytes. DER-CH08-I-MLA-DSV3 (241.8 FLOP/byte at BF16, near the 295 ridge),
    DER-CH08-MLA-VS-L70B (4.7x fewer bytes per token than Llama-3.1-70B). DER-KV-DSV3 reused."""
    nh, dc, dr = I("MOD-DSV3-HEADS"), I("MOD-DSV3-KVLORA"), I("MOD-DSV3-QKROPE")
    flops = nh * (2 * (dc + dr) + 2 * dc)
    byts = (dc + dr) * BF16
    i = flops / byts
    ratio = rc.der_kv_l70b() / rc.der_kv_dsv3()
    assert flops == 278_528 and byts == 1152 and round(i, 1) == 241.8
    assert i < rc.ch03_ridges() and round(ratio, 1) == 4.7
    assert round(rc.der_kv_dsv3() / KIB, 1) == 68.6 and round(rc.der_kv_dsv3_ratio()) == 71
    return i


def ch08_long_context():
    """Long context. DER-CH08-PREFILL-128K-S (6.54 s: causal prefill of one 131,072-token Llama-3.1-8B
    prompt at H100 dense BF16 peak, 2 P_mm S + 2 L n_h d_h S^2), DER-CH08-STALL-STEPS (328 steps of
    Chapter 3's 19.9 ms full-batch step), DER-CH08-KVSHARE-B3-128K (77% of step bytes are KV at
    B = 3, S = 131,072), DER-CH08-PCIE-128K-S (0.27 s to bring one 128K sequence's KV over PCIe Gen5
    at 64 GB/s one way, proposed HW-H100SXM-PCIE), DER-CH08-HBM-128K-MS (5.13 ms from HBM),
    DER-CH08-PCIE-RATIO (52x)."""
    pmm, L = rc.der_pmm_l8b(), I("MOD-L8B-LAYERS")
    nh, dh = I("MOD-L8B-HEADS"), I("MOD-L8B-HEADDIM")
    F = I("HW-H100SXM-BF16") * 1e12
    t_pre = (2 * pmm * S128K + 2 * L * nh * dh * S128K ** 2) / F
    step = _full(S2K)[1] / 1e3
    stall = t_pre / step
    kv3 = 3 * _kv_seq(S128K)
    share = kv3 / (_wread() + kv3)
    pcie = _kv_seq(S128K) / PCIE_ONE_WAY
    hbm = _kv_seq(S128K) / I("HW-H100SXM-BW")                              # ms
    assert round(t_pre, 2) == 6.54 and round(stall) == 328 and round(share * 100) == 77
    assert round(pcie, 2) == 0.27 and round(hbm, 2) == 5.13 and round(pcie * 1e3 / hbm) == 52
    assert t_pre * 1e3 > sheet("SLO-L8B-SRV-TTFT")                       # over even the 2 s server limit
    return t_pre


def ch08_fig1_kv_growth():
    """Figure 8.1 end points at 131,072 tokens, BF16: Llama-3.1-8B 17.2 GB (DER-KVREQ-L8B-128K),
    Llama-3.1-70B 42.9 GB (DER-KVREQ-L70B-128K), DER-CH08-KVREQ-Q3MOE-128K (12.9 GB),
    DER-CH08-KVREQ-DSV3-128K (9.21 GB, latent stored)."""
    q3 = rc.der_kv_q3moe() * S128K / GB
    ds = rc.der_kv_dsv3() * S128K / GB
    assert round(q3, 1) == 12.9 and round(ds, 2) == 9.21
    assert round(rc.der_kvreq_l8b_128k(), 1) == 17.2 and round(rc.der_kvreq_l70b_128k(), 1) == 42.9
    return ds


def ch08_try_its():
    """Try it boxes. Qwen3-30B-A3B: DER-KV-Q3MOE (96 KiB) reused; DER-CH08-TRY-Q3-32K (3.22 GB per
    32,768-token conversation). Shared prompt: example input 4,096 tokens shared by 100 users;
    DER-CH08-TRY-PREFIX-COPY (0.537 GB per copy), DER-CH08-TRY-PREFIX-SAVED (53.2 GB saved, more
    than the 51.9 GB KV room)."""
    q3 = 32_768 * rc.der_kv_q3moe() / GB
    copy = 4096 * rc.der_kv_l8b() / GB
    saved = 99 * copy
    assert round(q3, 2) == 3.22 and round(copy, 3) == 0.537 and round(saved, 1) == 53.2
    assert saved > _room()
    return saved


def ch08_exercises():
    """Exercises (answers in appendices/C_answers/ch08.md).
    1. DER-CH08-EX1-SEQ (9 sequences of 32,768 Llama-3.1-70B tokens in 100 GB; 10.7 GB each).
    2. DER-CH08-EX2-GB (128.8 GB of KV for 30 req/s x 4 s x 8,192 tokens of Llama-3.1-8B; law: Little).
    3. DER-CH08-EX3-FP8-128K (6 users at 128K with FP8 KV; same as DER-CH08-SEQ-128K-FP8KV) and the
       FP8-KV intensity 8 (DER-CH08-I-L8B-FP8KV).
    4. DER-CH08-EX4-BLOCKS (2,048 tokens in 16-token blocks: 128 blocks; 2,050 tokens: 129 blocks,
       14 slots unused, 0.7% of the last allocation).
    5. DER-CH08-EX5-PREFILL-S (a 100,000-token prompt: 4.17 s of prefill at peak)."""
    seq70 = 32_768 * rc.der_kv_l70b() / GB
    ex1 = math.floor(100 / seq70)
    ex2 = 30 * 4 * 8192 * rc.der_kv_l8b() / GB
    ex3 = _full(S128K, FP8)[0]
    blocks_a = 2048 // 16
    blocks_b = math.ceil(2050 / 16)
    unused = blocks_b * 16 - 2050
    pct = unused / (blocks_b * 16) * 100
    pmm, L = rc.der_pmm_l8b(), I("MOD-L8B-LAYERS")
    nh, dh = I("MOD-L8B-HEADS"), I("MOD-L8B-HEADDIM")
    S = 100_000
    ex5 = (2 * pmm * S + 2 * L * nh * dh * S ** 2) / (I("HW-H100SXM-BF16") * 1e12)
    assert round(seq70, 1) == 10.7 and ex1 == 9
    assert round(ex2, 1) == 128.8 and ex3 == 6
    assert blocks_a == 128 and blocks_b == 129 and unused == 14 and round(pct, 1) == 0.7
    assert round(ex5, 2) == 4.17
    return ex2


def ch08_worth_table():
    """Table 8.3 (What it's worth). Costs per million output tokens at CONV-GPU-PRICE-2 for the two
    prefix rows: DER-CH08-PREFIX-COST-SLO ($0.053, 314 users at the 30 ms limit) and
    DER-CH08-PREFIX-COST-ONCE ($0.031, 385 users, prefix read once). Steps by the sum rule. Also the
    long-prompt extras: DER-CH08-PREFILL-ATTN-SHARE (70% of the 128K prefill FLOPs are attention) and
    DER-CH08-PREFILL-VS-TTFT (13x MLPerf's 500 ms interactive TTFT)."""
    price = I("SYS-DS-GPUHR-PRICE") / 3600 * 1e6
    kv = rc.der_kv_l8b()
    full, pre, uniq = S2K * kv / GB, PREFIX * kv / GB, (S2K - PREFIX) * kv / GB
    n_mem = math.floor((_room() - pre) / uniq)
    n_slo = max(n for n in range(1, n_mem + 1) if _step(n, n * full) <= I("SLO-L8B-INT-TPOT"))
    agg_slo = n_slo * 1e3 / _step(n_slo, n_slo * full)
    agg_once = n_mem * 1e3 / _step(n_mem, pre + n_mem * uniq)
    c_slo, c_once = price / agg_slo, price / agg_once
    pmm, L = rc.der_pmm_l8b(), I("MOD-L8B-LAYERS")
    att = 2 * L * I("MOD-L8B-HEADS") * I("MOD-L8B-HEADDIM") * S128K ** 2
    share = att / (att + 2 * pmm * S128K)
    t_pre = (att + 2 * pmm * S128K) / (I("HW-H100SXM-BF16") * 1e12)
    assert round(c_slo, 3) == 0.053 and round(c_once, 3) == 0.031, (c_slo, c_once)
    assert round(share * 100) == 70 and round(t_pre / (sheet("SLO-L8B-INT-TTFT") / 1e3)) == 13
    return c_slo


def ch08_exercises_more():
    """Exercise extras. DER-CH08-EX2-H100S (2.48 KV rooms, so three H100s' worth),
    DER-CH08-EX3-PREFIX-BLOCKS (a 1,024-token prompt fills 64 blocks of 16),
    DER-CH08-EX4-MQA-KIB (16 KiB per token if Llama-3.1-8B had one KV head),
    DER-CH08-EX4-MQA-I (32 FLOP/byte), DER-CH08-EX5-STEPS (209 missed 19.9 ms steps for a
    100,000-token prompt at peak)."""
    ex2 = 30 * 4 * 8192 * rc.der_kv_l8b() / GB / _room()
    blocks = PREFIX // 16
    mqa_kib = 2 * I("MOD-L8B-LAYERS") * 1 * I("MOD-L8B-HEADDIM") * BF16 / KIB
    mqa_i = 2 * I("MOD-L8B-HEADS") / BF16
    pmm, L = rc.der_pmm_l8b(), I("MOD-L8B-LAYERS")
    S = 100_000
    t5 = (2 * pmm * S + 2 * L * I("MOD-L8B-HEADS") * I("MOD-L8B-HEADDIM") * S ** 2) / (I("HW-H100SXM-BF16") * 1e12)
    steps = t5 / (_full(S2K)[1] / 1e3)
    assert round(ex2, 2) == 2.48 and math.ceil(ex2) == 3 and blocks == 64
    assert mqa_kib == 16 and mqa_i == 32 and round(steps) == 209
    return steps


def ch08_step_full():
    """DER-CH08-STEP-FULL (19.9 ms: the step whenever the KV room is full and the batch stays below the
    weight-matmul ridge of 295, 19.87-19.95 ms across the 2K, 4,989 and 128K BF16 rows and the 128K FP8
    row of Table 8.3; the same 19.9 ms is the perfect-overlap floor of the two rows past the ridge) and
    DER-CH08-PREFIX-STEP-SLO (29.92 ms, shown as 29.9 ms: 314 users with per-request prefix reads)."""
    rows = [_full(c, b)[1] for c, b in ((S2K, BF16), (4989, BF16), (S128K, BF16), (S128K, FP8))]
    kv = rc.der_kv_l8b()
    pre, uniq, full = PREFIX * kv / GB, (S2K - PREFIX) * kv / GB, S2K * kv / GB
    n_mem = math.floor((_room() - pre) / uniq)
    ovl = [_step_ovl(n_mem, pre + n_mem * uniq), _step_ovl(386, 386 * _kv_seq(S2K, FP8))]
    n_slo = max(n for n in range(1, n_mem + 1) if _step(n, n * full) <= I("SLO-L8B-INT-TPOT"))
    t_slo = _step(n_slo, n_slo * full)
    assert all(round(t, 1) == 19.9 for t in rows + ovl), rows + ovl
    assert round(t_slo, 1) == 29.9 and t_slo <= I("SLO-L8B-INT-TPOT"), t_slo
    return max(rows)


def ch08_fix_pass():
    """Fix pass (6 Dec 2026). DER-CH08-AGG-128K-FP8KV (302 tokens/s per GPU) and
    DER-CH08-COST-128K-FP8KV ($1.84 per million): 6 users at 131,072 tokens with FP8 KV.
    DER-CH08-NOPAGE-USERS (73: Part I's KV room if only 38.2% of it held token states, the best of
    PAP-VLLM-WASTE). DER-CH08-INT4-USERS (773 2,048-token users with a 4-bit cache, scales ignored).
    DER-CH08-I-MLA-TP8 (30 FLOP/byte: 242 split eight ways), DER-CH08-I-MLA-X2 (484: MTP with two query
    tokens, or an FP8 latent). DER-CH08-PCIE-128K-MEAS (1.1 s for one 128K cache at the 15 GB/s
    sustained rate in PAP-MENG-OFFLOAD's note). Decision Try it, example inputs 6,000-token users with a
    2,000-token shared prompt: DER-CH08-TRY6K-NOSHARE (66 users without sharing),
    DER-CH08-TRY6K-MEM (98 fit with the prompt stored once), DER-CH08-TRY6K-SLO (108 allowed by 30 ms
    with per-request reads), so memory binds."""
    n, t, rate, agg, cost = _full(S128K, FP8)
    nopage = math.floor(_room() * 0.382 / _kv_seq(S2K))
    int4 = math.floor(_room() / _kv_seq(S2K, 0.5))
    i_mla = rc.ch08_mla_intensity() if hasattr(rc, "ch08_mla_intensity") else ch08_mla_intensity()
    meas = _kv_seq(S128K) / 15.0
    kv = rc.der_kv_l8b()
    u, sh = 6000, 2000
    noshare = math.floor(_room() / (u * kv / GB))
    mem = math.floor((_room() - sh * kv / GB) / ((u - sh) * kv / GB))
    slo = math.floor((I("SLO-L8B-INT-TPOT") * I("HW-H100SXM-BW") - _wread()) / (u * kv / GB))
    assert n == 6 and round(agg) == 302 and round(cost, 2) == 1.84
    assert nopage == 73 and int4 == 773
    assert round(i_mla / 8) == 30 and round(i_mla * 2) == 484
    assert round(meas, 1) == 1.1
    assert (noshare, mem, slo) == (66, 98, 108) and mem < slo
    return mem


def ch08_kvseq_128k_fp8():
    """DER-CH08-KVSEQ-128K-FP8KV (8.6 GB: one 131,072-token Llama-3.1-8B cache at FP8, Table 8.3)."""
    v = _kv_seq(S128K, FP8)
    assert round(v, 1) == 8.6
    return v


def ch08_hybrid_qwen36():
    """Book-rules edit, 17 Dec 2026 (Hybrid and compressed attention box, Table 8.1).
    Qwen3.6-27B: DER-CH08-KV-Q36 (64 KiB per token, 16 full-attention layers),
    DER-CH08-KV-Q36-DENSE (256 KiB if all 64 layers were full attention),
    DER-CH08-I-Q36 (decode-attention intensity 6 in the full layers),
    DER-CH08-Q36-STATE-MB (about 154 MB fixed state per sequence: FP32 recurrent state
    48 layers x 48 heads x 128 x 128, plus BF16 conv state 48 x 10,240 x 3),
    DER-CH08-Q36-STATE-TOKENS (2,350 tokens of cache), DER-CH08-Q36-128K-GB (8.59 GB at 131,072),
    DER-CH08-Q36-128K-RATIO (3.9x less than all-attention, state included)."""
    L = sheet("MOD-Q36-27B-LAYERS")
    full = L / sheet("MOD-Q36-27B-FULLINT")
    nkv, dh = sheet("MOD-Q36-27B-KVHEADS"), sheet("MOD-Q36-27B-HEADDIM")
    kv = 2 * full * nkv * dh * BF16
    kv_dense = 2 * L * nkv * dh * BF16
    i_attn = 2 * (sheet("MOD-Q36-27B-HEADS") / nkv) / BF16
    lin = L - full
    vh, kd = sheet("MOD-Q36-27B-LIN-VHEADS"), sheet("MOD-Q36-27B-LIN-KDIM")
    rec = lin * vh * kd * kd * 4.0                       # FP32 state (mamba_ssm_dtype)
    conv = lin * (16 * 128 * 2 + vh * kd) * (4 - 1) * BF16  # conv state, kernel 4
    state = rec + conv
    ctx = 131_072
    kv128 = ctx * kv
    ratio = (ctx * kv_dense) / (kv128 + state)
    assert kv == 64 * KIB and kv_dense == 256 * KIB and i_attn == 6
    assert round(state / 1e6) == 154 and round(state / kv, -1) == 2350
    assert round(kv128 / GB, 2) == 8.59 and round(ratio, 1) == 3.9
    return kv


def ch08_compressed_dsv4():
    """Book-rules edit, 17 Dec 2026. DeepSeek-V4-Pro compressed cache per token:
    CSA layers 576 bytes / 4, HCA layers 576 / 128, CSA indexer keys 128 x FP4 = 64 bytes / 4.
    Entry bytes: 448 FP8 + 64 BF16 (RoPE) = 576.
    DER-CH08-KV-DSV4PRO (4,940 bytes), DER-CH08-DSV4-VS-GQA8 (2.0% of a 61-layer GQA-8, d_h 128, BF16),
    DER-CH08-DSV4-VS-DSV3 (14x less than DER-KV-DSV3), DER-CH08-DSV4-1M-GB (5.2 GB at 1,048,576),
    DER-CH08-DSV3-1M-GB (73.7 GB)."""
    entry_dims, rope = sheet("MOD-DSV4PRO-ENTRY"), 64
    entry = (entry_dims - rope) * 1 + rope * 2
    csa, hca = sheet("MOD-DSV4PRO-CSA-LAYERS"), sheet("MOD-DSV4PRO-HCA-LAYERS")
    r_c, r_h = sheet("MOD-DSV4-CSA-RATIO"), sheet("MOD-DSV4-HCA-RATIO")
    idx = 128 * 0.5
    v = csa * entry / r_c + hca * entry / r_h + csa * idx / r_c
    gqa8 = 2 * sheet("MOD-DSV4PRO-LAYERS") * 8 * 128 * BF16
    v3 = rc.der_kv_dsv3()
    m = 1_048_576
    assert entry == 576 and round(v, 1) == 4939.5 and round(v / KIB, 1) == 4.8
    assert round(100 * v / gqa8, 1) == 2.0 and round(v3 / v) == 14
    assert round(v * m / GB, 1) == 5.2 and round(v3 * m / GB, 1) == 73.7
    return v
