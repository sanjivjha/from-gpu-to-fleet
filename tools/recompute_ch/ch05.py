"""Chapter 5 checks: the kernels that matter for LLMs.

Every Worked numbers value, every derived number in the text and figures, and
every numeric self-check answer of Chapter 5 is computed and asserted here.
Rows live in sources/derived/ch05.md (DER-CH05-*).

Inputs come from rc.I(...) (recompute.INPUTS) or, for sheet rows that are not
in INPUTS, from sheet(ID), which reads the value cell of that row in
sources/numbers.md, so a sheet change shows up here as a failed assert.
"""
import math
import os
import random
import re

import recompute as rc

BF16, FP8, W4 = 2.0, 1.0, 0.5          # bytes per element (4-bit without scales)
GB = 1e9
KIB = 2**10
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


def _ridge_h100():
    return rc.I("HW-H100SXM-BF16") / rc.I("HW-H100SXM-BW")


def _l8b():
    return (rc.I("MOD-L8B-HEADS"), rc.I("MOD-L8B-KVHEADS"), rc.I("MOD-L8B-HEADDIM"),
            rc.I("MOD-L8B-HIDDEN"))


# ---------------------------------------------------------------------------
# 5.1 GEMM tiling and reuse (Core law L6)
# ---------------------------------------------------------------------------
def tile_intensity(tm, tn, b):
    """HBM-side intensity of one tm x tn output tile over any k-slice:
    FLOPs 2 tm tn k, bytes b (tm k + k tn)."""
    return 2 * tm * tn / (b * (tm + tn))


def ch05_naive_and_tile_intensity():
    """DER-CH05-I-NAIVE (0.5 FLOP/byte: each multiply-add fetches both inputs, BF16),
    DER-CH05-I-T128 (64 = T/b at T = 128, BF16), DER-CH05-T128-GAP (4.6x below the
    H100 ridge), DER-CH05-I-T256 (128 at T = 256; self-check 4: still below 295)."""
    naive = 2 / (2 * BF16)
    t128, t256 = tile_intensity(128, 128, BF16), tile_intensity(256, 256, BF16)
    gap = _ridge_h100() / t128
    assert naive == 0.5 and t128 == 64 and t256 == 128 and round(gap, 1) == 4.6
    assert t256 < _ridge_h100()
    return t128


def ch05_tile_onchip_bytes():
    """DER-CH05-SMEM-T128 (32 KiB of A and B tiles per k-slice of 64, T = 128, BF16:
    2 T k b), DER-CH05-SMEM-T256 (64 KiB), DER-CH05-ACC-T128 (64 KiB FP32 accumulator,
    4 T^2), DER-CH05-ACC-T256 (256 KiB)."""
    ks = 64
    smem128, smem256 = 2 * 128 * ks * BF16 / KIB, 2 * 256 * ks * BF16 / KIB
    acc128, acc256 = 4 * 128**2 / KIB, 4 * 256**2 / KIB
    assert (smem128, smem256, acc128, acc256) == (32, 64, 64, 256)
    return smem128


def ch05_decode_tile():
    """Figure 5.1 decode curve: a tile of B token rows by 128 weight columns,
    I = 2 B 128 / (b (B + 128)). DER-CH05-I-DECTILE-B1 (0.99) and DER-CH05-I-DECTILE-B64 (42.7);
    the whole-matrix values are DER-CH03-I-B1-BF16 and DER-CH03-I-FFNUP-B64."""
    b1, b64 = tile_intensity(1, 128, BF16), tile_intensity(64, 128, BF16)
    assert round(b1, 2) == 0.99 and round(b64, 1) == 42.7
    return b64


# ---------------------------------------------------------------------------
# 5.2 Online softmax (Core law L7)
# ---------------------------------------------------------------------------
def merge(m1, l1, m2, l2):
    m = max(m1, m2)
    return m, l1 * math.exp(m1 - m) + l2 * math.exp(m2 - m)


def ch05_online_softmax_exact():
    """Numerical check of the proof: merging per-block (m, l) and output
    accumulators in any order gives the one-pass softmax-weighted sum to
    rounding, also with a stale reference max (as FlashAttention-4 does)."""
    rng = random.Random(5)
    x = [rng.gauss(0, 4) for _ in range(1000)]
    v = [rng.gauss(0, 1) for _ in range(1000)]
    m_true = max(x)
    l_true = sum(math.exp(t - m_true) for t in x)
    o_true = sum(math.exp(t - m_true) * w for t, w in zip(x, v)) / l_true
    m, l, o = -math.inf, 0.0, 0.0
    for i in range(0, 1000, 64):                      # blocks of 64 keys
        xb, vb = x[i:i + 64], v[i:i + 64]
        mb = max(xb)
        lb = sum(math.exp(t - mb) for t in xb)
        ob = sum(math.exp(t - mb) * w for t, w in zip(xb, vb))
        mn = max(m, mb)
        o = o * math.exp(m - mn) + ob * math.exp(mb - mn) if m > -math.inf else ob * math.exp(mb - mn)
        l = l * math.exp(m - mn) + lb * math.exp(mb - mn) if m > -math.inf else lb * math.exp(mb - mn)
        m = mn
    assert m == m_true and rc.close(l, l_true, 1e-12) and rc.close(o / l, o_true, 1e-12)
    ref = m_true - 3.0                                 # any shared reference works
    l_ref = sum(math.exp(t - ref) for t in x)
    o_ref = sum(math.exp(t - ref) * w for t, w in zip(x, v)) / l_ref
    assert rc.close(o_ref, o_true, 1e-12)
    return o / l


def ch05_online_softmax_worked():
    """Core law L7 worked use. DER-CH05-OSM-L: blocks (m1 = 2, l1 = 3) and
    (m2 = 5, l2 = 1) merge to m = 5, l = 3 e^-3 + 1 = 1.149."""
    m, l = merge(2, 3, 5, 1)
    assert m == 5 and round(l, 3) == 1.149
    m_b, l_b = merge(5, 1, 2, 3)                       # order does not matter
    assert (m_b, l_b) == (m, l)
    return l


def ch05_selfcheck2_merge():
    """Self-check 2. DER-CH05-SC2-L: (m1 = 1, l1 = 2) and (m2 = 3, l2 = 2) merge to
    m = 3, l = 2 e^-2 + 2 = 2.271."""
    m, l = merge(1, 2, 3, 2)
    assert m == 3 and round(l, 3) == 2.271
    return l


# ---------------------------------------------------------------------------
# 5.3 FlashAttention: bytes (Worked numbers) and the intensity band
# ---------------------------------------------------------------------------
def attn_bytes(S, nh, nkv, dh, b=BF16):
    """Per layer, one sequence, BF16. Returns (score matrix bytes, Q K V O bytes,
    standard-attention traffic = 4 x score + QKVO, FLOPs without mask)."""
    score = nh * S * S * b
    qkvo = 2 * S * nh * dh * b + 2 * S * nkv * dh * b
    std = 4 * score + qkvo                  # write S, read S, write P, read P
    flops = 4 * S * S * nh * dh
    return score, qkvo, std, flops


def fa_reread_bytes(S, nh, nkv, dh, br, b=BF16):
    """FlashAttention traffic if K and V come from HBM again for every query block of
    br rows. With the g = nh/nkv query heads of one KV group packed into a block, a
    block holds br/g tokens, so each KV head's K and V are read S*g/br times."""
    g = nh / nkv
    return 2 * S * nh * dh * b + (S * g / br) * 2 * S * nkv * dh * b


def ch05_attention_traffic_l8b():
    """Worked numbers, Llama-3.1-8B, S = 8,192, one layer, no causal mask, BF16.
    DER-CH05-SCORE-L8B-8K (4.29 GB), DER-CH05-STDSCORE-L8B-8K (17.18 GB of score
    traffic), DER-CH05-QKVO-L8B-8K (0.168 GB), DER-CH05-STD-L8B-8K (17.35 GB in all),
    DER-CH05-TRAFFIC-RATIO (103x),
    DER-CH05-TSTD-L8B-8K (5.18 ms), DER-CH05-TFLOP-L8B-8K (1.11 ms),
    DER-CH05-TFA-L8B-8K (0.050 ms), DER-CH05-TSTD-32L (166 ms over 32 layers)."""
    nh, nkv, dh, _ = _l8b()
    S = 8192
    score, qkvo, std, flops = attn_bytes(S, nh, nkv, dh)
    bw, F = rc.I("HW-H100SXM-BW") * 1e12, rc.I("HW-H100SXM-BF16") * 1e12
    t_std, t_fa, t_flop = std / bw * 1e3, qkvo / bw * 1e3, flops / F * 1e3
    assert round(score / GB, 2) == 4.29 and round(4 * score / GB, 2) == 17.18
    assert round(qkvo / GB, 3) == 0.168 and round(std / qkvo) == 103
    assert round(std / GB, 2) == 17.35
    assert round(t_std, 2) == 5.18 and round(t_flop, 2) == 1.11 and round(t_fa, 3) == 0.050
    assert round(t_std * rc.I("MOD-L8B-LAYERS")) == 166
    assert t_std > t_flop > t_fa                     # standard memory-bound, FA compute-bound
    return std / qkvo


def ch05_fig3_series():
    """Figure 5.3 series (GB per layer, Llama-3.1-8B, BF16) at S = 1K..128K.
    DER-CH05-FA-REREAD-8K (8.72 GB at 8K: K and V re-read from HBM for every 128-row
    query block, 32 tokens x 4 heads), DER-CH05-TREREAD-8K (2.60 ms at H100 peak
    bandwidth, against 1.11 ms of math), DER-CH05-REREAD-RATIO-8K (standard / re-read
    = 1.99). The ratio tends to 2 br / d_h = 2: without L2, FlashAttention would save
    only about half the bytes at long prompts."""
    nh, nkv, dh, _ = _l8b()
    br = 128
    assert br == sheet("PAP-FA2-BLOCK")[1]
    rows = []
    for S in [1024 * 2**i for i in range(8)]:
        _, qkvo, std, _ = attn_bytes(S, nh, nkv, dh)
        rows.append((S, std / GB, qkvo / GB, fa_reread_bytes(S, nh, nkv, dh, br) / GB))
    s8 = [r for r in rows if r[0] == 8192][0]
    t_rr = s8[3] * GB / (rc.I("HW-H100SXM-BW") * 1e12) * 1e3
    assert round(s8[3], 2) == 8.72 and round(s8[1], 2) == 17.35
    assert round(t_rr, 2) == 2.60 and round(s8[1] / s8[3], 2) == 1.99
    assert abs(rows[-1][1] / rows[-1][3] - 2) < 0.02
    return s8[3]


def _band(S, g, rows, kblk, causal, b=BF16):
    """Intensity of one KV group (g query heads sharing K and V); head dim cancels.
    Query blocks of `rows` rows hold rows/g tokens; key blocks hold kblk keys.
    hi: every tensor moved once. lo: K and V re-read from HBM for every block pair.
    Causal counts whole block pairs on and below the diagonal (as kernels compute them)."""
    tq = rows / g
    nq = int(S / tq)
    if causal:
        pairs = sum(int(i * tq // kblk) + 1 for i in range(nq))
    else:
        pairs = nq * (S / kblk)
    flops = pairs * 4 * rows * kblk                  # per unit of d_h
    qo = 2 * g * S * b
    hi = flops / (qo + 2 * S * b)
    lo = flops / (qo + pairs * 2 * kblk * b)
    return hi, lo


def ch05_flashattention_band():
    """Table 5.2: Chapter 3's band (no mask, one head: 1,024 and 120.5) with a causal mask
    and with GQA packing, Llama-3.1-8B, S = 2,048, 128-row query blocks and 128-key blocks.
    DER-CH05-I-FA-CAUSAL-HI (544), DER-CH05-I-FA-CAUSAL-LO (114.5),
    DER-CH05-I-FA-GQA-HI (1,638), DER-CH05-I-FA-GQA-LO (120.5: a packed 128-row block holds
    32 tokens x 4 heads, so the re-read end does not move), DER-CH05-I-FA-CG-HI (870),
    DER-CH05-I-FA-CG-LO (114.5). Both low ends sit left of the ridge: prefill attention is
    compute-bound only because L2 serves the K and V re-reads (DER-CH05-KVLAYER-8K, 33.6 MB,
    fits in the 50 MB HW-H100SXM-L2)."""
    S, br = 2048, 128
    g = rc.I("MOD-L8B-HEADS") / rc.I("MOD-L8B-KVHEADS")
    hi0, lo0 = _band(S, 1, br, br, False)
    hic, loc = _band(S, 1, br, br, True)
    hig, log_ = _band(S, g, br, br, False)
    hicg, locg = _band(S, g, br, br, True)
    assert hi0 == 1024 and round(lo0, 1) == 120.5          # matches DER-CH03-I-FA-*
    assert round(hic) == 544 and round(loc, 1) == 114.5
    assert round(hig) == 1638 and round(log_, 1) == 120.5
    assert round(hicg) == 870 and round(locg, 1) == 114.5
    ridge = _ridge_h100()
    assert locg < log_ < ridge < hicg < hig
    kv8 = 8192 * 2 * rc.I("MOD-L8B-KVHEADS") * rc.I("MOD-L8B-HEADDIM") * BF16
    assert kv8 / 1e6 < sheet("HW-H100SXM-L2")
    return locg


def ch05_selfcheck1_score_l70b():
    """Self-check 1. DER-CH05-SC1-SCORE: Llama-3.1-70B score matrix per layer at
    S = 4,096, BF16: 64 x 4,096^2 x 2 B = 2.15 GB."""
    v = rc.I("MOD-L70B-HEADS") * 4096**2 * BF16 / GB
    assert round(v, 2) == 2.15
    return v


# ---------------------------------------------------------------------------
# 5.4 Decode attention
# ---------------------------------------------------------------------------
def ch05_decode_kv_layer():
    """DER-CH05-KVLAYER-8K: KV read per layer, one Llama-3.1-8B request, S = 8,192,
    BF16 = 33.6 MB (32 MiB); DER-CH05-KVHEAD-8K: 4.19 MB per KV head;
    DER-CH05-TKV-LAYER-8K: 10.0 us at H100 peak bandwidth."""
    _, nkv, dh, _ = _l8b()
    kv = 8192 * 2 * nkv * dh * BF16
    t = kv / (rc.I("HW-H100SXM-BW") * 1e12) * 1e6
    assert kv == 32 * 2**20 and round(kv / 1e6, 1) == 33.6
    assert round(kv / nkv / 1e6, 2) == 4.19 and round(t, 1) == 10.0
    assert rc.close(kv * rc.I("MOD-L8B-LAYERS") / 8192, rc.der_kv_l8b(), 1e-12)
    return t


# ---------------------------------------------------------------------------
# 5.5 Fusion
# ---------------------------------------------------------------------------
def ch05_fusion_norm():
    """Residual add + RMSNorm at B = 64, d = 4,096, BF16, H100 peak bandwidth.
    DER-CH05-ACT-B64 (0.52 MB per activation tensor), DER-CH05-UNFUSED-B64
    (5 tensor passes, 2.62 MB), DER-CH05-TUNFUSED-B64 (0.78 us), DER-CH05-FUSED-B64 (4 passes, 2.10 MB,
    0.63 us)."""
    act = 64 * rc.I("MOD-L8B-HIDDEN") * BF16
    bw = rc.I("HW-H100SXM-BW") * 1e12
    unf, fus = 5 * act, 4 * act
    assert act == 524_288 and round(unf / 1e6, 2) == 2.62 and round(fus / 1e6, 2) == 2.10
    assert round(unf / bw * 1e6, 2) == 0.78 and round(fus / bw * 1e6, 2) == 0.63
    return unf / bw * 1e6


def ch05_selfcheck3_b1_hidden():
    """Self-check 3. DER-CH05-SC3-T: one Llama-3.1-8B hidden state at batch 1,
    read and written once (2 x 4,096 x 2 B = 16,384 B), takes 4.9 ns at 3.35 TB/s."""
    by = 2 * rc.I("MOD-L8B-HIDDEN") * BF16
    t = by / (rc.I("HW-H100SXM-BW") * 1e12) * 1e9
    assert by == 16_384 and round(t, 1) == 4.9
    return t


# ---------------------------------------------------------------------------
# 5.6 Low-precision weight kernels
# ---------------------------------------------------------------------------
def ch05_low_precision():
    """DER-CH05-WREAD-L8B-W4 (3.75 GB per token at 4 bits, no scales),
    DER-CH05-DEC-H100-L8B-W4 (893 tokens/s per request, 4x the BF16 ceiling),
    DER-CH05-BMAX-W4A16 (B = 74: 4-bit weights with BF16 maths, I = 2B/0.5 = 4B,
    reach the H100 BF16 ridge)."""
    gb = rc.der_pmm_l8b() * W4 / GB
    ceil = rc.I("HW-H100SXM-BW") * 1e3 / gb
    bmax = _ridge_h100() * W4 / 2
    assert round(gb, 2) == 3.75 and round(ceil) == 893 and round(bmax) == 74
    assert rc.close(ceil, 4 * rc.der_dec_h100_l8b_bf16(), 1e-12)
    return ceil


def ch05_selfcheck5_l70b_w4_h200():
    """Self-check 5. DER-CH05-SC5-GB (34.75 GB per token, Llama-3.1-70B at 4 bits),
    DER-CH05-SC5-DEC (138 tokens/s per request on one H200)."""
    gb = rc.der_pmm_l70b() * W4 / GB
    v = rc.I("HW-H200SXM-BW") * 1e3 / gb
    assert round(gb, 2) == 34.75 and round(v) == 138
    return v


# ---------------------------------------------------------------------------
# Benchmark box and Figure 5.4 (published shares of peak)
# ---------------------------------------------------------------------------
def ch05_fig4_shares():
    """Figure 5.4 bars, read from numbers.md: FA-1 25-40% and FA-2 50-73% (A100),
    FA-2 35% and FA-3 75% (H100), FA-4 71% (B200), AITER FP8 39% (MI355X),
    RPA 73% MFU in prefill (TPU7x; PAP-RPA-MFU, split from PAP-RPA-MBU = 86% decode MBU in S4b).
    DER-FA3-UTIL and DER-FA4-UTIL recomputed from the TFLOPS figures."""
    fa3 = rc.I("PAP-FA3-FP16") / rc.I("HW-H100SXM-BF16") * 100
    fa4 = rc.I("PAP-FA4-BF16") / rc.I("HW-B200-BF16") * 100
    assert round(fa3) == 75 and int(fa4) == 71
    assert sheet("PAP-FA1-UTIL") == (25, 40) and sheet("PAP-FA2-UTIL") == (50, 73)
    assert sheet("PAP-FA3-FA2UTIL") == 35 and sheet("PAP-ZYFA-AITER") == 39
    assert sheet("PAP-RPA-MBU") == 86 and sheet("PAP-RPA-MFU") == 73 and sheet("PAP-FA3-FP8") == 1200
    assert sheet("PAP-FA4-CUDNN") == 1.3 and sheet("PAP-MARLIN-BATCH") == (16, 32)
    assert sheet("PAP-QSERVE-DEQ") == (20, 90) and sheet("PAP-FLASHINFER-ITL") == (29, 69)
    return fa3


def ch05_attention_crossover():
    """Pitfall box. DER-CH05-S-CROSS: prompt length at which causal prefill
    attention FLOPs (4 L n_h d_h S^2 / 2) equal the weight-matmul FLOPs
    (2 P_mm S) for Llama-3.1-8B: S = P_mm / (L n_h d_h) = 57,258 tokens."""
    L, nh, dh = rc.I("MOD-L8B-LAYERS"), rc.I("MOD-L8B-HEADS"), rc.I("MOD-L8B-HEADDIM")
    S = rc.der_pmm_l8b() / (L * nh * dh)
    assert round(S) == 57_258
    assert rc.close(4 * L * nh * dh * S * S / 2, 2 * rc.der_pmm_l8b() * S, 1e-12)
    return S


# ---------------------------------------------------------------------------
# v2 additions (6 Dec 2026): hook, Try it boxes, Table 5.2, Figure 5.3 right panel
# ---------------------------------------------------------------------------
def prefill_flops(S, pmm, L, nh, dh):
    """Whole-model prefill FLOPs for one prompt of S tokens: weight matmuls 2 P_mm S,
    causal attention 2 L n_h d_h S^2 (4 L n_h d_h S^2, halved by the mask)."""
    return 2 * pmm * S, 2 * L * nh * dh * S * S


def ch05_hook_long_prompt():
    """Introduction hook, Llama-3.1-8B on an H100 SXM at dense BF16 peak.
    DER-CH05-ATTN-SHARE-1K (1.7% of prefill FLOPs at a 1,000-token prompt; text "under 2%"),
    DER-CH05-ATTN-RATIO-128K (2.29x the weight FLOPs at MOD-L8B-MAXPOS = 131,072 tokens),
    DER-CH05-WTS-128K-S (1.99 s), DER-CH05-ATTN-128K-S (4.55 s), DER-CH05-PREFILL-128K-S (6.54 s)."""
    pmm, L = rc.der_pmm_l8b(), rc.I("MOD-L8B-LAYERS")
    nh, _, dh, _ = _l8b()
    F = rc.I("HW-H100SXM-BF16") * 1e12
    w1, a1 = prefill_flops(1000, pmm, L, nh, dh)
    share = a1 / (w1 + a1) * 100
    S = sheet("MOD-L8B-MAXPOS")
    w, a = prefill_flops(S, pmm, L, nh, dh)
    assert S == 131072 and round(share, 1) == 1.7 and share < 2
    assert round(a / w, 2) == 2.29 and rc.close(a / w, S / ch05_attention_crossover(), 1e-12)
    assert round(w / F, 2) == 1.99 and round(a / F, 2) == 4.55 and round((w + a) / F, 2) == 6.54
    return (w + a) / F


def ch05_tile_fit():
    """Try it, tile fit. DER-CH05-SMEM3-T128: three k-slices of 128 x 128 BF16 strips
    (k_s = 64) take 96 KiB, inside HW-H100-SMEM-KB (228 KB per SM); the 256 x 256 FP32
    partial sums (DER-CH05-ACC-T256, 256 KiB) equal the whole register file HW-H100-REGFILE-KB."""
    three = 3 * 2 * 128 * 64 * BF16 / KIB
    assert three == 96 and three * KIB < sheet("HW-H100-SMEM-KB") * 1000
    assert 4 * 256**2 / KIB == sheet("HW-H100-REGFILE-KB") == 256
    return three


def ch05_try_osm():
    """Try it, split a softmax. DER-CH05-TRY-OSM-L: scores 1, 2, 3, 6. Whole row against
    m = 6, and blocks (1, 2) and (3, 6) merged, both give l = 1.0748."""
    x = [1, 2, 3, 6]
    whole = sum(math.exp(t - 6) for t in x)
    m1, l1 = 2, sum(math.exp(t - 2) for t in x[:2])
    m2, l2 = 6, sum(math.exp(t - 6) for t in x[2:])
    m, l = merge(m1, l1, m2, l2)
    assert m == 6 and rc.close(l, whole, 1e-12) and round(l, 3) == 1.075
    return l


def ch05_crossover_l70b():
    """Try it, a bigger model. DER-CH05-S-CROSS-L70B: Llama-3.1-70B prompt length where
    causal attention FLOPs equal weight-matmul FLOPs: P_mm / (L n_h d_h) = 106,053 tokens."""
    S = rc.der_pmm_l70b() / (rc.I("MOD-L70B-LAYERS") * rc.I("MOD-L70B-HEADS") * rc.I("MOD-L70B-HEADDIM"))
    assert round(S, -3) == 106_000 and S > ch05_attention_crossover()
    return S


def ch05_fusion_times():
    """Table 5.3. DER-CH05-TFUSED-B64: fused residual add + RMSNorm at B = 64 moves
    DER-CH05-FUSED-B64 (2.10 MB) in 0.63 us at H100 peak bandwidth."""
    t = 4 * 64 * rc.I("MOD-L8B-HIDDEN") * BF16 / (rc.I("HW-H100SXM-BW") * 1e12) * 1e6
    assert round(t, 2) == 0.63
    return t


# ---------------------------------------------------------------------------
# Fix pass (6 Dec 2026): stakes, crossing time, decode occupancy
# ---------------------------------------------------------------------------
def _s_at_budget(budget_s, attn_share):
    """Prompt length whose whole-model causal prefill takes budget_s on an H100 SXM, with the
    weight matmuls at dense BF16 peak and attention at attn_share of peak."""
    pmm, L = rc.der_pmm_l8b(), rc.I("MOD-L8B-LAYERS")
    nh, _, dh, _ = _l8b()
    F = rc.I("HW-H100SXM-BF16") * 1e12
    a, b = 2 * L * nh * dh / attn_share, 2 * pmm
    return (-b + math.sqrt(b * b + 4 * a * budget_s * F)) / (2 * a)


def ch05_ttft_budget():
    """Stakes. SLO-L8B-INT-TTFT = 500 ms. DER-CH05-S-TTFT500 (23,399 tokens: the prompt whose
    prefill uses the whole 500 ms even at full peak; text "about 23,000"),
    DER-CH05-S-TTFT500-A75 (21,831 with attention at DER-FA3-UTIL, 74.8% of peak),
    DER-CH05-S-TTFT500-A35 (17,565 with attention at PAP-FA3-FA2UTIL, 35%)."""
    budget = sheet("SLO-L8B-INT-TTFT") / 1000
    full = _s_at_budget(budget, 1.0)
    a75 = _s_at_budget(budget, rc.I("PAP-FA3-FP16") / rc.I("HW-H100SXM-BF16"))
    a35 = _s_at_budget(budget, sheet("PAP-FA3-FA2UTIL") / 100)
    assert round(full) == 23_399 and round(a75) == 21_831 and round(a35) == 17_565
    return full


def ch05_crossing_time():
    """Figure 5.3. DER-CH05-T-CROSS: weight-matmul (= attention) time at the 57,258-token
    crossing, at H100 dense BF16 peak: 2 P_mm S / F = 0.87 s."""
    t = 2 * rc.der_pmm_l8b() * ch05_attention_crossover() / (rc.I("HW-H100SXM-BF16") * 1e12)
    assert round(t, 2) == 0.87
    return t


def ch05_decode_occupancy():
    """Try it, decode occupancy. DER-CH05-SM-BUSY-B1 (6.1%: 8 KV-head pieces of one request
    on 132 SMs), DER-CH05-SPLIT-CHUNKS (17 chunks per KV head fill every SM: ceil(132 / 8))."""
    busy = rc.I("MOD-L8B-KVHEADS") / sheet("HW-H100SXM-SMS") * 100
    chunks = math.ceil(sheet("HW-H100SXM-SMS") / rc.I("MOD-L8B-KVHEADS"))
    assert round(busy, 1) == 6.1 and chunks == 17
    return busy


# Proposed sheet value (Spector et al., 2025, Hazy Research blog; second-reader check pending).
PROPOSED = {"BEN-HAZY-LAUNCH-H100-STREAM": 2.1}   # us per launch, empty kernel on a CUDA stream, H100


def ch05_fusion_with_launch():
    """Table 5.3, "with launches" column. DER-CH05-TLAUNCH-UNFUSED (4.98 us: 0.78 us of data plus
    two launches of 2.1 us), DER-CH05-TLAUNCH-FUSED (2.73 us: 0.63 us plus one launch)."""
    launch = PROPOSED["BEN-HAZY-LAUNCH-H100-STREAM"]
    unf = ch05_fusion_norm() + 2 * launch
    fus = ch05_fusion_times() + launch
    assert round(unf, 2) == 4.98 and round(fus, 2) == 2.73
    return unf


# Table 4.5 (Chapter 4, example figures): calls per row, in table order:
# weight matmuls, decode attention, elementwise ops and sampling, RMSNorm.
TABLE45_CALLS = (225, 32, 195, 65)
TABLE45_MS = (2.60, 0.35, 0.30, 0.25)   # same rows as ch04.ILLUSTRATIVE["table_rows_ms"]


def ch05_table45_launch_callback():
    """Fusion section call-back to Chapter 4. Table 4.5's example step makes
    DER-CH05-T45-LAUNCHES (517) launches; at BEN-HAZY-LAUNCH-H100-STREAM (2.1 us) each,
    DER-CH05-T45-LAUNCH-MS (1.09 ms, "about 1.1 ms"), close to DER-CH05-T45-IDLE-MS
    (1.04 ms): the 4.54 ms step (1 / BEN-NIM-L8B-H100-FP8-C1) minus 3.50 ms of kernels."""
    n = sum(TABLE45_CALLS)
    ms = n * PROPOSED["BEN-HAZY-LAUNCH-H100-STREAM"] / 1000
    step = 1000 / rc.I("BEN-NIM-L8B-H100-FP8-C1")
    idle = step - sum(TABLE45_MS)
    assert n == 517 and round(ms, 1) == 1.1 and round(idle, 2) == 1.04, (n, ms, idle)
    return ms


def ch05_ttft_prize():
    """Stakes. DER-CH05-TTFT-PRIZE: tokens gained inside the 500 ms budget by running attention at
    FlashAttention-3's share instead of FlashAttention-2's on the same H100: 21,831 - 17,565 = 4,266
    (text "over 4,000")."""
    b = sheet("SLO-L8B-INT-TTFT") / 1000
    gain = (_s_at_budget(b, rc.I("PAP-FA3-FP16") / rc.I("HW-H100SXM-BF16"))
            - _s_at_budget(b, sheet("PAP-FA3-FA2UTIL") / 100))
    assert round(gain) == 4_266
    return gain


def ch05_split_blocks():
    """Try it, decode occupancy. DER-CH05-SPLIT-BLOCKS: 17 chunks x 8 KV heads = 136 thread blocks
    for 132 SMs, so four SMs take a second block."""
    blocks = math.ceil(sheet("HW-H100SXM-SMS") / rc.I("MOD-L8B-KVHEADS")) * rc.I("MOD-L8B-KVHEADS")
    assert blocks == 136 and blocks - sheet("HW-H100SXM-SMS") == 4
    return blocks


# ---------------------------------------------------------------------------
# BOOK_RULES pass (17 Dec 2026): hybrid attention in "Decode attention".
# Qwen3-Next-80B-A3B keeps full attention in one layer in four; the rest are
# Gated DeltaNet layers with a fixed-size state. Rows: sources/derived/ch05.md.
# ---------------------------------------------------------------------------
def ch05_hybrid_decode():
    """DER-CH05-Q3NEXT-FULLLAYERS (12 full-attention layers of 48),
    DER-CH05-Q3NEXT-KV-TOKEN (24,576 bytes = 24 KiB of KV per token at BF16),
    DER-CH05-Q3NEXT-KV-RATIO (Llama-3.1-8B's 128 KiB is 5.3x that),
    DER-CH05-Q3NEXT-KV-8K (201 MB read per decode step for one request at S = 8,192)
    against DER-CH05-L8B-KV-8K (1.07 GB for Llama-3.1-8B)."""
    layers = sheet("MOD-Q3NEXT-LAYERS")
    interval = sheet("MOD-Q3NEXT-FA-INTERVAL")
    nkv, dh = sheet("MOD-Q3NEXT-KVHEADS"), sheet("MOD-Q3NEXT-HEADDIM")
    full = layers / interval
    per_tok = full * 2 * nkv * dh * BF16
    assert full == 12 and per_tok == 24576 == 24 * KIB, (full, per_tok)
    ratio = rc.der_kv_l8b() / per_tok
    assert round(ratio, 1) == 5.3, ratio
    q8k = 8192 * per_tok
    l8k = 8192 * rc.der_kv_l8b()
    assert round(q8k / 1e6) == 201 and round(l8k / 1e9, 2) == 1.07, (q8k, l8k)
    assert sheet("PAP-DSV4-KV-GQA") == 2
    return per_tok
