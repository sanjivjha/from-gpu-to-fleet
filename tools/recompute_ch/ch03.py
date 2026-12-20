"""Chapter 3 v2 checks: the hook, the Try it boxes, where bandwidth and capacity meet
(Figure 3.5), the big model's batch and exercise 3. Rows: sources/derived/ch03.md (v2 block).
The v1 rows are asserted by the ch03_* functions in tools/recompute.py."""
import math

import recompute as rc

I = rc.I
GB = rc.GB
S2K = 2048                       # example context length used throughout the chapter


def _kv_seq_gb(kv_bytes_per_token, ctx=S2K):
    return ctx * kv_bytes_per_token / GB


def _step_b(batch, ctx=S2K):
    """Llama-3.1-8B BF16 on one H100: bytes per step (GB), memory time and maths time (ms)."""
    w = rc.der_pmm_l8b() * rc.BF16 / GB
    kv = batch * _kv_seq_gb(rc.der_kv_l8b(), ctx)
    t_mem = (w + kv) / I("HW-H100SXM-BW")                                  # GB / (TB/s) = ms
    t_comp = batch * 2 * rc.der_pmm_l8b() / (I("HW-H100SXM-BF16") * 1e12) * 1e3
    return w + kv, t_mem, t_comp


def ch03_v2_hook_spare():
    """Hook. DER-CH03-SPARE-70B-FP8: 80 GB minus 70.6 GB of FP8 weights = 9.45 GB."""
    v = I("HW-H100SXM-HBM") - rc.der_w_l70b_fp8()
    assert round(v, 2) == 9.45, v
    return v


def ch03_v2_try_which_roof():
    """Try it "Which roof?". 10 GFLOP and 100 MB are example inputs.
    DER-CH03-TRY-TMEM-US (29.9 us), DER-CH03-TRY-TCOMP-US (10.1 us)."""
    t_mem = 100e6 / (I("HW-H100SXM-BW") * 1e12) * 1e6
    t_comp = 10e9 / (I("HW-H100SXM-BF16") * 1e12) * 1e6
    assert round(t_mem, 1) == 29.9 and round(t_comp, 1) == 10.1
    assert 10e9 / 100e6 == 100 < rc.ch03_ridges()                         # memory-bound
    assert round(t_mem + t_comp) == 40
    return t_mem


def ch03_v2_limits_meet():
    """Where the limits meet (Figure 3.5). Llama-3.1-8B BF16, one H100, 2,048-token context.
    DER-CH03-KVSEQ-L8B-2K (268 MB), DER-CH03-BYTES-B193-S2K (66.8 GB),
    DER-CH03-STEP-B193-S2K (19.9 ms), DER-CH03-TCOMP-B193 (2.93 ms),
    DER-CH03-RATE-B193-S2K (50 tokens/s per request), DER-CH03-AGG-B193-S2K (9,676 per GPU),
    DER-CH03-WONLY-B193 (43,075 per GPU), DER-CH03-WONLY-RATIO-B193 (4.45x)."""
    b = rc.ch03_batching_kv()                                              # 193 sequences
    assert b == 193
    seq = _kv_seq_gb(rc.der_kv_l8b())
    total, t_mem, t_comp = _step_b(b)
    rate = 1e3 / t_mem
    agg = b * rate
    wonly = b * I("HW-H100SXM-BW") * 1e3 / (rc.der_pmm_l8b() * rc.BF16 / GB)
    assert round(seq * 1e3) == 268 and round(total, 1) == 66.8 and round(t_mem, 1) == 19.9
    assert round(t_comp, 2) == 2.93 and round(rate) == 50 and round(agg) == 9676
    assert round(wonly) == 43075 and round(wonly / agg, 2) == 4.45
    assert t_mem < I("SLO-L8B-INT-TPOT")                                   # 19.9 ms inside 30 ms
    # memory binds at every batch up to the memory wall
    assert all(_step_b(k)[1] > _step_b(k)[2] for k in range(1, int(b) + 1))
    return agg


def ch03_v2_big_model_batch():
    """Try it "The big model's batch". Llama-3.1-70B BF16 on four H100s, KV split evenly.
    DER-CH03-KVROOM-70B-4GPU-TOT (130.9 GB), DER-CH03-KVSEQ-L70B-2K (671 MB),
    DER-CH03-SEQ-2K-L70B-4H100 (195)."""
    room = 4 * rc.ch03_fits_70b()
    seq = _kv_seq_gb(rc.der_kv_l70b())
    n = math.floor(room / seq)
    assert round(room, 1) == 130.9 and round(seq * 1e3) == 671 and n == 195
    return n


def ch03_v2_context_against_batch():
    """Try it "Context against batch". DER-CH03-SEQ-8K-H100 (48), DER-CH03-SEQ-32K-H100 (12);
    2,048 tokens gives DER-CH03-SEQ-2K-H100 (193). The Python in the box uses 68.0 - 16.06."""
    room = rc.ch03_usable_memory()
    got = [int(room * GB // (c * rc.der_kv_l8b())) for c in (2048, 8192, 32768)]
    script = [int((68.0 - 16.06) * 1e9 // (c * 131072)) for c in (2048, 8192, 32768)]
    assert got == script == [193, 48, 12], (got, script)
    return got[1]


def ch03_v2_exercise3_h200():
    """Exercise 3. Llama-3.1-8B BF16 on one H200. DER-CH03-KVROOM-H200-L8B (103.8 GB),
    DER-CH03-SEQ-2K-H200 (386 sequences), DER-CH03-BMAX-H200-BF16 (B = 206): on an H200
    the ridge comes first, on an H100 memory does."""
    room = rc._usable("HW-H200SXM-HBM") - rc.der_w_l8b_bf16()
    seqs = math.floor(room * GB / (S2K * rc.der_kv_l8b()))
    bmax = I("HW-H200SXM-BF16") / I("HW-H200SXM-BW") * rc.BF16 / 2
    assert round(room, 1) == 103.8 and seqs == 386 and round(bmax) == 206
    assert bmax < seqs and rc.ch03_batching_kv() < rc.ch03_batch_at_ridge()
    # with KV reads at B = 206 the H200 step is still memory-bound (answer 3, last sentence)
    t_mem = (rc.der_pmm_l8b() * rc.BF16 / GB + 206 * _kv_seq_gb(rc.der_kv_l8b())) / I("HW-H200SXM-BW")
    t_comp = 206 * 2 * rc.der_pmm_l8b() / (I("HW-H200SXM-BF16") * 1e12) * 1e3
    assert t_mem > t_comp, (t_mem, t_comp)
    return seqs


def ch03_v3_fix_pass():
    """Fix pass after the engagement and v2 fact-check reviews.
    DER-CH03-SEQ-2K-L70B-SPARE (14): 2,048-token Llama-3.1-70B sequences whose KV fits in the
    9.45 GB left on one H100 by FP8 weights, before any engine overhead (hook).
    DER-CH03-COST-2GPU-MONTH ($2,920): two extra H100s for a 730-hour month at CONV-GPU-PRICE-2.
    DER-CH03-PREFILL-PERTOK-NOLM (14.1 us): prompt-token matmul time at peak BF16 without the LM head.
    DER-CH03-PROMPT-RATIO-NOLM (318): batch-1 decode step over that time ("over 300 times").
    DER-CH03-DEC-H200-L8B-FP8 (640) and DER-CH03-DEC-B200-L8B-FP8 (1,066): Try it ceilings."""
    rc.INPUTS.setdefault("CONV-GPU-PRICE-2", 2.0)
    spare = I("HW-H100SXM-HBM") - rc.der_w_l70b_fp8()
    n = math.floor(spare / _kv_seq_gb(rc.der_kv_l70b()))
    cost = 2 * I("CONV-GPU-PRICE-2") * 730
    emb = I("MOD-L8B-VOCAB") * I("MOD-L8B-HIDDEN")
    t_pre = 2 * (rc.der_pmm_l8b() - emb) / (I("HW-H100SXM-BF16") * 1e12) * 1e6     # us
    ratio = rc.ch03_tpot_floor() * 1e3 / t_pre
    h200 = I("HW-H200SXM-BW") * 1e3 / (rc.der_pmm_l8b() * rc.FP8 / GB)
    b200 = I("HW-B200-BW") * 1e3 / (rc.der_pmm_l8b() * rc.FP8 / GB)
    assert n == 14 and cost == 2920
    assert round(t_pre, 1) == 14.1 and round(ratio) == 318 and ratio > 300
    assert round(h200) == 640 and round(b200) == 1066
    return ratio


# ---------------------------------------------------------------------------
# BOOK_RULES pass (17 Dec 2026): Rubin row in Table 3.1 and the "What fits" opener.
# HW-RUBIN-* rows: numbers.md "Book-rules pass additions"; registered here until
# recompute.INPUTS carries them.
# ---------------------------------------------------------------------------
rc.INPUTS.setdefault("HW-RUBIN-BW", 19.2)     # TB/s per GPU (NVIDIA, shipping spec)
rc.INPUTS.setdefault("HW-RUBIN-BF16", 4000)   # TFLOPS dense FP16/BF16 (NVIDIA footnote: dense)
rc.INPUTS.setdefault("HW-RUBIN-HBM", 288)     # GB HBM4 per GPU


def ch03_rubin_row():
    """Table 3.1. DER-RIDGE-RUBIN (208.3 FLOP/byte at dense BF16) and
    DER-CH03-DEC-RUBIN-L8B-BF16 (1,279 tokens/s per request, batch 1, KV reads
    ignored). Also the hook's 12 GB: the H100's 15% reserve (DER-CH06-OVH-H100)."""
    ridge = I("HW-RUBIN-BF16") / I("HW-RUBIN-BW")
    dec = I("HW-RUBIN-BW") * 1e12 / (rc.der_pmm_l8b() * rc.BF16)
    assert round(ridge, 1) == 208.3 and round(ridge) == 208, ridge
    assert round(dec) == 1279, dec
    reserve = I("HW-H100SXM-HBM") * I("CONV-USABLE-15")
    assert round(reserve, 1) == 12.0
    return dec
