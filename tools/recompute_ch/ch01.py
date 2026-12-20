"""Chapter 1 checks: weight counts, FLOPs per token, the 300x puzzle, Amdahl's law,
the memory wall, and every numeric self-check answer. Rows: sources/derived/ch01.md."""
import math

import recompute as rc

# Memory-wall rates (Gholami et al., 2403.14123, claims.csv C002): numbers.md rows
# PAP-MEMWALL-FLOPS (3.0), PAP-MEMWALL-DRAM (1.6) and PAP-MEMWALL-ICN (1.4), "Part I
# additions". HW-H100SXM-SMS and HW-H100SXM-L2 are also Part I additions, used by the
# figures and text. Registered here because recompute.INPUTS does not carry them yet.
rc.INPUTS.setdefault("PAP-MEMWALL-FLOPS", 3.0)   # x per 2 years, peak server FLOPS
rc.INPUTS.setdefault("PAP-MEMWALL-DRAM", 1.6)    # x per 2 years, DRAM bandwidth
rc.INPUTS.setdefault("PAP-MEMWALL-ICN", 1.4)     # x per 2 years, interconnect bandwidth
rc.INPUTS.setdefault("HW-H100SXM-SMS", 132)      # SMs on an H100 SXM5
rc.INPUTS.setdefault("HW-H100SXM-L2", 50)        # MB of L2 on an H100 SXM5

I = rc.I
BF16 = rc.BF16


def _layer(p):
    """Weights in one Llama-3.1 decoder layer, by matrix, from config.json."""
    d, f = I(f"MOD-{p}-HIDDEN"), I(f"MOD-{p}-FFN")
    q = d * I(f"MOD-{p}-HEADS") * I(f"MOD-{p}-HEADDIM")
    kv = d * I(f"MOD-{p}-KVHEADS") * I(f"MOD-{p}-HEADDIM")
    o = q
    ffn_mat = d * f
    norms = 2 * d
    return dict(q=q, k=kv, v=kv, o=o, gate=ffn_mat, up=ffn_mat, down=ffn_mat, norms=norms)


def ch01_layer_weights_l8b():
    """Worked numbers and Figure 1.1. DER-CH01-W-QO-L8B (16,777,216 each),
    DER-CH01-W-KV-L8B (4,194,304 each), DER-CH01-W-FFNMAT-L8B (58,720,256 each),
    DER-CH01-W-ATTN-L8B (41,943,040), DER-CH01-W-FFN-L8B (176,160,768),
    DER-CH01-W-LAYER-L8B (218,112,000 incl. 8,192 norm weights),
    DER-CH01-FFN-SHARE-L8B (80.8%), DER-CH01-ATTN-SHARE-L8B (19.2%)."""
    w = _layer("L8B")
    attn = w["q"] + w["k"] + w["v"] + w["o"]
    ffn = w["gate"] + w["up"] + w["down"]
    layer = attn + ffn + w["norms"]
    assert w["q"] == 16_777_216 and w["k"] == 4_194_304 and w["gate"] == 58_720_256
    assert attn == 41_943_040 and ffn == 176_160_768 and layer == 218_112_000
    ffn_share = 100 * ffn / layer
    attn_share = 100 * attn / layer
    assert round(ffn_share, 1) == 80.8 and round(attn_share, 1) == 19.2
    # one-decimal shares used in the figure (each of Q/O 7.7%, K/V 1.9%, FFN matrix 26.9%)
    assert round(100 * w["q"] / layer, 1) == 7.7 and round(100 * w["k"] / layer, 1) == 1.9
    assert round(100 * w["gate"] / layer, 1) == 26.9
    return ffn_share


def ch01_model_weights_l8b():
    """Worked numbers. DER-CH01-W-LAYERS-L8B (32 layers: 6,979,584,000), LM head =
    DER-EMB-L8B (525,336,576), final norm 4,096, giving DER-PMM-L8B (7,504,924,672);
    adding the input embedding gives MOD-L8B-PARAMS (8,030,261,248).
    DER-CH01-EMB-GB-L8B: the embedding table is 1.05 GB at BF16, the gap between
    DER-W-L8B-BF16 (16.06 GB stored) and DER-WREAD-L8B-BF16 (15.01 GB read)."""
    layers = I("MOD-L8B-LAYERS") * 218_112_000
    assert layers == 6_979_584_000 and layers == I("MOD-L8B-LAYERS") * sum(_layer("L8B").values())
    emb = I("MOD-L8B-VOCAB") * I("MOD-L8B-HIDDEN")
    pmm = layers + emb + I("MOD-L8B-HIDDEN")         # LM head + final norm
    assert pmm == rc.der_pmm_l8b() == 7_504_924_672
    p = pmm + emb
    assert p == I("MOD-L8B-PARAMS")
    assert round(layers / 1e9, 2) == 6.98 and round(emb / 1e9, 2) == 0.53
    emb_gb = emb * BF16 / 1e9
    assert round(emb_gb, 2) == 1.05
    assert round(p * BF16 / 1e9, 2) == 16.06 and round(pmm * BF16 / 1e9, 2) == 15.01
    assert rc.close(p * BF16 / 1e9 - pmm * BF16 / 1e9, emb_gb, 1e-9)
    return pmm


def ch01_flops_per_token_l8b():
    """Fundamentals box. 2 * P_mm = 15.01 GFLOP per token (DER-CH03-FLOPTOK-L8B)."""
    v = 2 * rc.der_pmm_l8b() / 1e9
    assert round(v, 2) == 15.01
    return v


def ch01_puzzle():
    """Section 1.5. Compute view 65,923 tokens/s (DER-CH03-COMPCEIL-H100-L8B),
    bandwidth view 223.2 tokens/s per request (DER-DEC-H100-L8B-BF16), ratio 295.4
    (DER-CH03-PUZZLE-RATIO)."""
    comp = I("HW-H100SXM-BF16") * 1e12 / (2 * rc.der_pmm_l8b())
    bw = I("HW-H100SXM-BW") * 1e12 / (rc.der_pmm_l8b() * BF16)
    assert round(comp) == 65_923 and round(bw, 1) == 223.2
    ratio = comp / bw
    assert round(ratio, 1) == 295.4
    return ratio


def _amdahl(s, n):
    return 1 / (s + (1 - s) / n)


def ch01_amdahl_box():
    """Core law L1. DER-CH01-AMDAHL-5PCT-10K: s = 5%, N = 10,000 gives 19.96x;
    DER-CH01-AMDAHL-CAP-5PCT: the cap 1/s = 20x; DER-CH01-AMDAHL-5PCT-100: 16.8x
    with only 100 units."""
    v = _amdahl(0.05, 10_000)
    assert round(v, 2) == 19.96
    assert round(1 / 0.05) == 20
    assert round(_amdahl(0.05, 100), 1) == 16.8
    return v


def ch01_memory_wall():
    """Figure 1.3 and Section 1.5. Rates compounded over 20 years (10 two-year
    periods): DER-CH01-MEMWALL-FLOPS-20Y (59,049x), DER-CH01-MEMWALL-DRAM-20Y (110x),
    DER-CH01-MEMWALL-ICN-20Y (28.9x), DER-CH01-MEMWALL-GAP-20Y (537x, FLOPS over DRAM)."""
    n = 10
    f = I("PAP-MEMWALL-FLOPS") ** n
    d = I("PAP-MEMWALL-DRAM") ** n
    c = I("PAP-MEMWALL-ICN") ** n
    assert round(f) == 59_049 and round(d) == 110 and round(c, 1) == 28.9
    assert round(f / d) == 537 and round(f / d, -1) == 540   # text and figure: "about 540"
    assert round(f, -3) == 59_000
    return f / d


def ch01_selfcheck1_l70b_flops():
    """Self-check 1. DER-CH01-FLOPTOK-L70B: 2 * DER-PMM-L70B = 139.0 GFLOP per token.
    DER-CH01-EMB-GB-L70B: its input embedding (DER-EMB-L70B) is 2.10 GB at BF16."""
    v = 2 * rc.der_pmm_l70b() / 1e9
    assert round(v, 1) == 139.0
    emb_gb = I("MOD-L70B-VOCAB") * I("MOD-L70B-HIDDEN") * BF16 / 1e9
    assert round(emb_gb, 2) == 2.10
    return v


def ch01_selfcheck2_l70b_ffn_share():
    """Self-check 2. DER-CH01-FFN-SHARE-L70B: FFN share of one Llama-3.1-70B layer,
    82.4% (attention 17.6%)."""
    w = _layer("L70B")
    ffn = w["gate"] + w["up"] + w["down"]
    attn = w["q"] + w["k"] + w["v"] + w["o"]
    layer = sum(w.values())
    assert ffn == 704_643_072 and attn == 150_994_944
    share = 100 * ffn / layer
    assert round(share, 1) == 82.4 and round(100 * attn / layer, 1) == 17.6
    return share


def ch01_selfcheck4_amdahl():
    """Self-check 4. DER-CH01-AMDAHL-2PCT-1K: s = 2%, N = 1,000 gives 47.7x (cap 50x)."""
    v = _amdahl(0.02, 1_000)
    assert round(v, 1) == 47.7 and round(1 / 0.02) == 50
    return v


def ch01_selfcheck5_b200_views():
    """Self-check 5. DER-CH01-COMPCEIL-B200-L8B: peak BF16 FLOPS view on a B200,
    149,900 tokens/s; bandwidth view DER-CH03-DEC-B200-L8B-BF16, 533.0 tokens/s per
    request; ratio 281 (the B200 ridge, DER-RIDGE-B200)."""
    comp = I("HW-B200-BF16") * 1e12 / (2 * rc.der_pmm_l8b())
    bw = I("HW-B200-BW") * 1e12 / (rc.der_pmm_l8b() * BF16)
    assert round(comp, -2) == 149_900 and round(bw, 1) == 533.0
    assert round(comp / bw) == 281 and math.isclose(comp / bw, I("HW-B200-BF16") / I("HW-B200-BW"))
    return comp


# ---------------------------------------------------------------------------
# v2 rewrite (6 Dec 2026): hook, Try it boxes and Figure 1.3. Example inputs
# (500-token answer, 1,000-token prompt, 10% serial share) are illustrative
# inputs stated as such in the text, not facts.
# ---------------------------------------------------------------------------
ANSWER_TOKENS = 500      # example answer length in the Introduction hook
PROMPT_TOKENS = 1_000    # example prompt length in Try it 1


def ch01_hook_answer():
    """Introduction. DER-CH01-ANSWER-TFLOP: a 500-token answer costs 500 * 2 * P_mm
    = 7.50 TFLOP. DER-CH01-ANSWER-COMPUTE-MS: at peak dense BF16 on an H100 that is
    7.6 ms. DER-CH01-ANSWER-STREAM-S: at the bandwidth view's 223.2 tokens/s per
    request (DER-DEC-H100-L8B-BF16) the answer takes 2.24 s. The two times differ by
    DER-CH03-PUZZLE-RATIO (295)."""
    flop = ANSWER_TOKENS * 2 * rc.der_pmm_l8b()
    tflop = flop / 1e12
    assert round(tflop, 2) == 7.50
    ms = flop / (I("HW-H100SXM-BF16") * 1e12) * 1e3
    assert round(ms, 1) == 7.6
    bw_rate = I("HW-H100SXM-BW") * 1e12 / (rc.der_pmm_l8b() * BF16)
    s = ANSWER_TOKENS / bw_rate
    assert round(s, 2) == 2.24
    assert round(s / (ms / 1e3), 1) == 295.4
    return s


def ch01_try_prompt():
    """Try it 1. DER-CH01-TRY-PROMPT-TFLOP: a 1,000-token prompt costs 15.0 TFLOP of
    matmuls; DER-CH01-TRY-PROMPT-MS: 15.2 ms at peak dense BF16 on an H100."""
    flop = PROMPT_TOKENS * 2 * rc.der_pmm_l8b()
    assert round(flop / 1e12, 1) == 15.0
    ms = flop / (I("HW-H100SXM-BF16") * 1e12) * 1e3
    assert round(ms, 1) == 15.2
    return ms


def ch01_try_amdahl():
    """Try it 2. DER-CH01-TRY-AMDAHL-10PCT-10: 1 ms of serial CPU work and 9 ms of GPU
    work per step (s = 10%); a GPU 10x faster gives 1 / (0.1 + 0.9/10) = 5.26x, so the
    10 ms step becomes 1.9 ms; cap 10x."""
    v = _amdahl(0.10, 10)
    assert round(v, 2) == 5.26 and round(10 / v, 1) == 1.9 and round(1 / 0.10) == 10
    return v


def ch01_try_slo():
    """Try it 3. DER-CH03-TPOT-H100-L8B-BF16: one token every 4.48 ms at the bandwidth
    view. DER-CH01-SLO-HEADROOM-L8B: MLPerf's interactive TPOT limit (SLO-L8B-INT-TPOT,
    30 ms p99) is 6.7x that time."""
    t = rc.der_pmm_l8b() * BF16 / (I("HW-H100SXM-BW") * 1e12) * 1e3
    assert round(t, 2) == 4.48
    v = I("SLO-L8B-INT-TPOT") / t
    assert round(v, 1) == 6.7
    return v


def ch01_fig3_puzzle():
    """Figure 1.3. Compute view 65,923 (DER-CH03-COMPCEIL-H100-L8B), bandwidth view
    223.2 (DER-DEC-H100-L8B-BF16) tokens/s per request, ratio 295 (DER-CH03-PUZZLE-RATIO);
    MLPerf interactive per-user rate 33.3 tokens/s (DER-MLP-L8B-INT-RATE)."""
    r = ch01_puzzle()
    assert round(1000 / I("SLO-L8B-INT-TPOT"), 1) == 33.3
    return r


def ch01_kv_share_l8b():
    """Where the weights sit. DER-CH01-KV-SHARE-L8B: K and V together are 3.85% of one
    Llama-3.1-8B layer ("under 4%")."""
    w = _layer("L8B")
    v = 100 * (w["k"] + w["v"]) / sum(w.values())
    assert round(v, 2) == 3.85 and v < 4
    return v


def ch01_amdahl_cap_2pct():
    """Exercise 4 answer. DER-CH01-AMDAHL-CAP-2PCT: the cap 1 / 0.02 = 50x."""
    v = 1 / 0.02
    assert round(v) == 50
    return v


def ch01_arith_use():
    """Introduction stakes. DER-CH01-ARITH-USE-L8B: at the one-user ceiling the H100 SXM
    does 223.2 x 15.01 GFLOP per second, 0.34% of its dense BF16 peak ("about 0.3%");
    equals 1 / DER-CH03-PUZZLE-RATIO."""
    used = I("HW-H100SXM-BW") * 1e12 / (rc.der_pmm_l8b() * BF16) * 2 * rc.der_pmm_l8b()
    v = 100 * used / (I("HW-H100SXM-BF16") * 1e12)
    assert round(v, 2) == 0.34 and round(v, 1) == 0.3
    assert rc.close(v, 100 / ch01_puzzle(), 1e-9)
    return v


# ---------------------------------------------------------------------------
# Round-2 review (6 Dec 2026): money and a measured number.
# CONV-GPU-PRICE-2 is NOTATION's $2 per GPU-hour (DeepSeek's published H800
# assumption, SYS-DS-GPUHR-PRICE). The two BEN- keys are numbers.md rows (Part I additions) from NVIDIA's
# NIM benchmark page (vendor claim; Llama-3.1-8B-Instruct NIM 1.8.0, 1 x H100 80GB
# in a DGX H100, FP8, TP1, 1000 input / 1000 output tokens), verified by a
# second reader on 6 Dec 2026. Throughput counts OUTPUT tokens summed over all
# streams: concurrency 1 -> 220.1 tokens/s (ITL 4.53 ms); concurrency
# 100 -> 9,392.43 tokens/s (ITL 10.04 ms).
# https://docs.nvidia.com/nim/benchmarking/llm/1.0.0/performance.html
# ---------------------------------------------------------------------------
rc.INPUTS.setdefault("CONV-GPU-PRICE-2", 2.0)                 # USD per GPU-hour
rc.INPUTS.setdefault("BEN-NIM-L8B-H100-FP8-C1", 220.1)        # output tokens/s, one stream
rc.INPUTS.setdefault("BEN-NIM-L8B-H100-FP8-C100", 9392.43)    # output tokens/s, sum of 100 streams


def _usd_per_mtok(rate):
    return I("CONV-GPU-PRICE-2") / (rate * 3600) * 1e6


def ch01_cost_per_mtok():
    """Introduction and Table 1.5. Cost per million output tokens on one H100 SXM at
    $2 per GPU-hour: DER-CH01-COST-MTOK-B1 $2.49 at the one-user ceiling (223.2
    tokens/s); DER-CH01-COST-MTOK-COMPUTE $0.0084 if the compute view held (65,923);
    DER-CH01-COST-MTOK-NIM-C1 $2.52 at NVIDIA's measured single stream (220.1, FP8);
    DER-CH01-COST-MTOK-NIM-C100 $0.059 at its measured 100 streams (9,392, FP8)."""
    ceil = I("HW-H100SXM-BW") * 1e12 / (rc.der_pmm_l8b() * BF16)
    comp = I("HW-H100SXM-BF16") * 1e12 / (2 * rc.der_pmm_l8b())
    b1 = _usd_per_mtok(ceil)
    assert round(b1, 2) == 2.49
    c = _usd_per_mtok(comp)
    assert round(c, 4) == 0.0084 and c < 0.01
    n1 = _usd_per_mtok(I("BEN-NIM-L8B-H100-FP8-C1"))
    assert round(n1, 2) == 2.52
    n100 = _usd_per_mtok(I("BEN-NIM-L8B-H100-FP8-C100"))
    assert round(n100, 3) == 0.059
    return b1


def ch01_nim_share_fp8():
    """The puzzle. DER-CH01-NIM-SHARE-FP8: NVIDIA's measured single stream (220.1
    tokens/s, FP8) is 49% of the FP8 one-user ceiling DER-DEC-H100-L8B-FP8 (446.4)."""
    ceil8 = I("HW-H100SXM-BW") * 1e12 / (rc.der_pmm_l8b() * rc.FP8)
    assert round(ceil8, 1) == 446.4
    v = 100 * I("BEN-NIM-L8B-H100-FP8-C1") / ceil8
    assert round(v) == 49
    return v


def ch01_batch_and_month():
    """Round 3. DER-CH01-BATCH-RATIO-NIM: NVIDIA's measured 100-stream rate over its
    single stream, 9,392.43 / 220.1 = 42.7 ("about 43 times cheaper").
    DER-CH01-GPU-MONTH: one GPU at $2 per GPU-hour for a 730-hour month = $1,460."""
    r = I("BEN-NIM-L8B-H100-FP8-C100") / I("BEN-NIM-L8B-H100-FP8-C1")
    assert round(r, 1) == 42.7 and round(r) == 43
    m = I("CONV-GPU-PRICE-2") * 730
    assert m == 1460
    # the BF16 cancellation stated in the puzzle: FLOPs and bytes per token are both
    # 2 * P_mm, so the ratio of the two views is the ridge F / BW (DER-RIDGE-H100SXM)
    assert math.isclose(ch01_puzzle(), I("HW-H100SXM-BF16") / I("HW-H100SXM-BW"))
    return r


def ch01_fp8_lmhead_bf16():
    """FP8 ceiling with NVIDIA's checkpoint (nvidia/Llama-3.1-8B-Instruct-FP8,
    hf_quant_config.json exclude_modules ["lm_head"]): FP8 weights plus a BF16 LM head.
    DER-CH01-WREAD-L8B-FP8-LMBF16: (P_mm - LM head) * 1 B + LM head * 2 B = 8.03 GB.
    DER-CH01-DEC-H100-L8B-FP8-LMBF16: 3.35 TB/s / 8.03 GB = 417 tokens/s per request.
    DER-CH01-NIM-SHARE-FP8-LMBF16: 220.1 / 417.2 = 53%."""
    pmm, lm = rc.der_pmm_l8b(), I("MOD-L8B-VOCAB") * I("MOD-L8B-HIDDEN")
    b = (pmm - lm) * rc.FP8 + lm * BF16
    assert round(b / 1e9, 2) == 8.03
    ceil = I("HW-H100SXM-BW") * 1e12 / b
    assert round(ceil) == 417
    share = 100 * I("BEN-NIM-L8B-H100-FP8-C1") / ceil
    assert round(share) == 53
    return ceil


# ---------------------------------------------------------------------------
# BOOK_RULES pass (17 Dec 2026): "One token through the model" teaches attention
# at inference with Llama-3.1-8B's real shapes, plus one toy example. Rows:
# sources/derived/ch01.md, section "Book-rules pass rows".
# ---------------------------------------------------------------------------
def ch01_attention_walkthrough():
    """DER-CH01-QWIDTH-L8B (4,096 numbers per query: 32 heads x 128),
    DER-CH01-KVWIDTH-L8B (1,024 numbers each for K and V: 8 heads x 128),
    DER-CH01-KV-LAYER-TOKEN (4,096 bytes of K and V per token per layer at BF16),
    DER-CH01-GQA-GROUP (4 query heads share one KV head),
    DER-CH01-ATTN-FLOP-S2K (attention FLOPs for one token at 2,048 tokens of
    context: 4 . S . n_h . d_h per layer x 32 layers = 1.07 GFLOP),
    DER-CH01-ATTN-SHARE-S2K (7.2% of the 15.0 GFLOP matmul count),
    DER-CH01-ATTN-SCALE (1 / sqrt(128) = 0.0884)."""
    nh, nkv, dh = I("MOD-L8B-HEADS"), I("MOD-L8B-KVHEADS"), I("MOD-L8B-HEADDIM")
    layers = I("MOD-L8B-LAYERS")
    q = nh * dh
    kv = nkv * dh
    assert q == 4096 and kv == 1024 and nh / nkv == 4
    per_layer = 2 * kv * BF16
    assert per_layer == 4096 and per_layer * layers == rc.der_kv_l8b() == 131072
    s = 2048
    attn = 4 * s * nh * dh * layers
    share = attn / (2 * rc.der_pmm_l8b())
    assert round(attn / 1e9, 2) == 1.07, attn
    assert round(100 * share, 1) == 7.2, share
    scale = 1 / math.sqrt(dh)
    assert round(scale, 4) == 0.0884
    return attn


def ch01_attention_toy():
    """Toy three-token example ('I love tea', d_h = 2; toy inputs labeled in the
    text). For 'tea': q = [1, 1]; keys [1, 0], [0, 2], [1, 1]; values [1, 0],
    [0, 1], [1, 1]. Scores 1, 2, 2; scaled by 1/sqrt(2): 0.71, 1.41, 1.41.
    DER-CH01-ATT-TOY-W (weights 0.198, 0.401, 0.401) and
    DER-CH01-ATT-TOY-OUT ([0.599, 0.802]). Same numbers as the shared
    appendix rows DER-APPM-ATT-TEA, which this chapter now owns in print."""
    q = [1, 1]
    keys = [[1, 0], [0, 2], [1, 1]]
    vals = [[1, 0], [0, 1], [1, 1]]
    sc = [sum(a * b for a, b in zip(q, k)) / math.sqrt(2) for k in keys]
    assert [round(x, 2) for x in sc] == [0.71, 1.41, 1.41]
    m = max(sc)
    e = [math.exp(x - m) for x in sc]
    w = [x / sum(e) for x in e]
    assert [round(x, 3) for x in w] == [0.198, 0.401, 0.401], w
    out = [sum(wi * v[j] for wi, v in zip(w, vals)) for j in range(2)]
    assert [round(x, 3) for x in out] == [0.599, 0.802], out
    return out[0]
