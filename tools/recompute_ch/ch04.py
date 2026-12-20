"""Chapter 4. Reading a profile.

One asserting function per group of DER-CH04-* rows in sources/derived/ch04.md.
Every Worked numbers value, Try it and exercise answer, and plotted figure
value comes from here (figures/src/ch04_figs.py imports this module).

All inputs come from the sheet through rc.I(...). Six vendor-documentation
facts were verified by the second reader on 6 Dec 2026 and are now numbers.md
rows ("Part I additions"); they are registered below with setdefault because
recompute.INPUTS does not carry them yet. Values the chapter labels
"illustrative" or "example figures" are held in ILLUSTRATIVE; they are
teaching inputs, never measurements.
"""
import recompute as rc

# Verified sheet rows (numbers.md "Part I additions", S4 verification, 6 Dec 2026).
SHEET = {
    "HW-CUDA-WARP": 32,            # threads; CUDA C++ Best Practices Guide 10.2.3.1
    "HW-CUDA-SECTOR": 32,          # bytes; Best Practices Guide 10.2.1 (CC 6.0+)
    "HW-CUDA-BANKS": 32,           # shared-memory banks; Best Practices Guide 10.2.3.1
    "HW-H100SXM-SMS": 132,         # SMs; Hopper architecture in-depth blog
    "HW-H100-MAXWARPS": 64,        # warps per SM; Hopper Tuning Guide 1.4.1.1
    "HW-H100-REGFILE-KB": 256,     # KiB per SM (64K 32-bit registers); Hopper Tuning Guide 1.4.1.1
    "HW-H100SXM-L2": 50,           # MB; Hopper Tuning Guide 1.4.2.2 (timing section)
    # NVIDIA NIM benchmark page, vendor claim, verified 6 Dec 2026 (also registered by ch01.py)
    "BEN-NIM-L8B-H100-FP8-C1": 220.1,   # output tokens/s, one stream, FP8, 1000 in / 1000 out
}
for _k, _v in SHEET.items():
    rc.INPUTS.setdefault(_k, _v)
    assert rc.I(_k) == _v, (_k, rc.I(_k), _v)

I = rc.I
# Registers per SM, 32 bits (4 bytes) each: 256 KiB / 4 B = 65,536.
REGS_PER_SM = int(I("HW-H100-REGFILE-KB")) * 1024 // 4
assert REGS_PER_SM == 65_536

# Teaching inputs the chapter labels "illustrative" (never measurements).
ILLUSTRATIVE = {
    "decode_weight_time_ms": 6.0,   # Figure 4.3 kernel A: BF16 weight matmuls of one decode step
    "sc1_bytes_gb": 8.0,            # exercise 4
    "sc1_time_ms": 4.0,             # exercise 4
    "load_latency_ns": 500.0,       # exercise 3 (same illustrative value as Ch 2's Little box)
    "load_bytes_per_thread": 16,    # exercise 3
    "sc3_regs_per_thread": 64,      # exercise 3
    "sc5_mem_pct": 90.0,            # exercise 5
    "sc5_comp_pct": 15.0,           # exercise 5
    "prefill_compute_share": 0.70,  # Figure 4.3: prefill FFN up-projection at 70% of BF16 peak
    "rmsnorm_time_us": 3.0,         # Figure 4.3: one RMSNorm row at batch 1
    "rmsnorm_flops_per_elem": 4,    # square, add, scale, weight multiply
    "body_regs_per_thread": 128,    # occupancy section example
    "amdahl_share": 0.05,           # profiling ladder: kernel share of step time
    "kv_context_tokens": 1500,      # Try it "Is it the KV cache?": mean context of the NIM run
                                    # (1,000 input tokens plus, on average, half of 1,000 output)
    "trace_step_ms": 5.0,           # Try it "Read this trace" (example figures)
    "trace_kernels_ms": 3.2,        # Try it "Read this trace" (example figures)
    "ex1_bytes_gb": 15.0,           # exercise 1: BF16 weight bytes, rounded DER-WREAD-L8B-BF16
    "ex1_time_us": 10.0,            # exercise 1: a host timer stopped right after the launch
}

ELEM = 4  # bytes per value in the coalescing examples (FP32 or one 4-byte word)


def _sectors(stride_elems: int, elem_bytes: int = ELEM) -> int:
    """Distinct 32-byte sectors touched when the 32 threads of a warp read one
    elem_bytes value each, stride_elems values apart, from an aligned base."""
    sec = int(I("HW-CUDA-SECTOR"))
    addrs = [t * stride_elems * elem_bytes for t in range(int(I("HW-CUDA-WARP")))]
    return len({a // sec for a in addrs})


def _efficiency(stride_elems: int) -> float:
    """Useful bytes over bytes moved, %."""
    used = int(I("HW-CUDA-WARP")) * ELEM
    return used / (_sectors(stride_elems) * int(I("HW-CUDA-SECTOR"))) * 100


def ch04_coalescing():
    """DER-CH04-SECT-COAL (4), DER-CH04-SECT-STRIDE2 (8), DER-CH04-EFF-STRIDE2
    (50%), DER-CH04-SECT-SCATTER (32), DER-CH04-EFF-SCATTER (12.5%),
    DER-CH04-BYTES-RATIO (8x): Fundamentals box and Figure 4.1."""
    s1, s2, s8 = _sectors(1), _sectors(2), _sectors(8)
    assert (s1, s2, s8) == (4, 8, 32), (s1, s2, s8)
    assert _efficiency(1) == 100.0 and _efficiency(2) == 50.0 and _efficiency(8) == 12.5
    ratio = s8 / s1
    assert ratio == 8
    # Best Practices Guide, Sec. 10.2.1.4: "A stride of 2 results in a 50% of load/store efficiency"
    return ratio


def ch04_selfcheck2_stride4():
    """DER-CH04-SC2-SECT (16 sectors) and DER-CH04-SC2-EFF (25%): stride of
    four 4-byte values (16 bytes)."""
    s, e = _sectors(4), _efficiency(4)
    assert s == 16 and e == 25.0, (s, e)
    return e


def _occupancy(regs_per_thread: int):
    """Register-limited occupancy on one compute-capability-9.0 SM (ignores
    allocation granularity; exact for powers of two)."""
    warp = int(I("HW-CUDA-WARP"))
    max_threads = int(I("HW-H100-MAXWARPS")) * warp
    threads = min(max_threads, REGS_PER_SM // regs_per_thread)
    warps = threads // warp
    return threads, warps, warps / int(I("HW-H100-MAXWARPS")) * 100


def ch04_occupancy():
    """DER-CH04-MAXTHREADS (2,048), DER-CH04-REGS-FULL (32 registers per
    thread at full occupancy), DER-CH04-OCC-R128 (25%: 512 threads, 16 warps):
    Section 4.3."""
    max_threads = int(I("HW-H100-MAXWARPS")) * int(I("HW-CUDA-WARP"))
    regs_full = REGS_PER_SM // max_threads
    t, w, occ = _occupancy(ILLUSTRATIVE["body_regs_per_thread"])
    assert max_threads == 2048 and regs_full == 32
    assert (t, w, occ) == (512, 16, 25.0), (t, w, occ)
    return occ


def ch04_selfcheck3_occupancy_little():
    """DER-CH04-SC3-OCC (50%: 32 warps), DER-CH04-SC3-INFLIGHT (2.163 MB),
    DER-CH04-SC3-BW (4.33 TB/s, above 3.35 TB/s) and DER-CH04-SC3-NEED (1.675 MB): self-check 3, Little's law for memory (Ch 2) with an
    illustrative 500 ns load latency."""
    t, w, occ = _occupancy(ILLUSTRATIVE["sc3_regs_per_thread"])
    assert (t, w, occ) == (1024, 32, 50.0)
    bytes_per_sm = w * int(I("HW-CUDA-WARP")) * ILLUSTRATIVE["load_bytes_per_thread"]
    in_flight = bytes_per_sm * int(I("HW-H100SXM-SMS"))
    bw = in_flight / (ILLUSTRATIVE["load_latency_ns"] * 1e-9) / 1e12   # TB/s
    need = rc.I("HW-H100SXM-BW") * 1e12 * ILLUSTRATIVE["load_latency_ns"] * 1e-9  # bytes
    assert bytes_per_sm == 16_384 and in_flight == 2_162_688
    assert round(bw, 2) == 4.33 and bw > rc.I("HW-H100SXM-BW")
    assert round(need / 1e6, 3) == 1.675
    return bw


def _achieved():
    """DER-CH04-ACHBW (2.50 TB/s), DER-CH04-ACHBW-PCT (74.7%), DER-CH04-ACHFLOP
    (2.50 TFLOPS), DER-CH04-ACHFLOP-PCT (0.25%), DER-CH04-HEADROOM (1.34x),
    DER-CH04-RATE-6MS (167 tokens/s per request): Worked numbers box, with the
    illustrative 6.0 ms step."""
    t = ILLUSTRATIVE["decode_weight_time_ms"] * 1e-3
    bytes_ = rc.der_wread_l8b_bf16() * rc.GB
    flops = 2 * rc.der_pmm_l8b()
    bw = bytes_ / t / 1e12
    bw_pct = bw / rc.I("HW-H100SXM-BW") * 100
    fl = flops / t / 1e12
    fl_pct = fl / rc.I("HW-H100SXM-BF16") * 100
    floor_ms = rc.ch03_tpot_floor()
    head = ILLUSTRATIVE["decode_weight_time_ms"] / floor_ms
    rate = 1 / t
    assert round(bw, 2) == 2.50 and round(bw_pct, 1) == 74.7
    assert round(fl, 2) == 2.50 and round(fl_pct, 2) == 0.25
    assert round(head, 2) == 1.34 and round(rate) == 167
    assert rc.close(head * bw_pct / 100, 1.0, 1e-9)   # headroom = 1 / share of peak
    return dict(bw=bw, bw_pct=bw_pct, fl=fl, fl_pct=fl_pct, head=head, rate=rate)


def ch04_achieved_bandwidth():
    """Worked numbers box: see _achieved(). Returns the share of peak bandwidth, %."""
    return _achieved()["bw_pct"]


def ch04_selfcheck1_bandwidth():
    """DER-CH04-SC1-BW (2.0 TB/s) and DER-CH04-SC1-PCT (59.7%)."""
    bw = ILLUSTRATIVE["sc1_bytes_gb"] * rc.GB / (ILLUSTRATIVE["sc1_time_ms"] * 1e-3) / 1e12
    pct = bw / rc.I("HW-H100SXM-BW") * 100
    assert bw == 2.0 and round(pct, 1) == 59.7
    return pct


def ch04_selfcheck5_headroom():
    """DER-CH04-SC5-HEADROOM (1.11x): at 90% of peak memory throughput a
    memory-bound kernel can get at most 1 / 0.9 faster without moving fewer
    bytes."""
    v = 100 / ILLUSTRATIVE["sc5_mem_pct"]
    assert round(v, 2) == 1.11 and ILLUSTRATIVE["sc5_comp_pct"] < ILLUSTRATIVE["sc5_mem_pct"]
    return v


def ch04_amdahl_kernel_share():
    """DER-CH04-AMDAHL-5 (1.053x): Amdahl's law (Ch 1) for a kernel that takes
    5% of step time and is made infinitely fast."""
    s = ILLUSTRATIVE["amdahl_share"]
    v = 1 / (1 - s)
    assert round(v, 3) == 1.053
    return v


def fig3_points():
    """DER-CH04-FIG3-B-MEM (16.6%), DER-CH04-FIG3-C-MEM (0.24%), DER-CH04-FIG3-C-BELOW (409x): speed-of-light shares and roofline positions of the
    three illustrative kernels in Figure 4.3.
    A: decode weight matmuls (Worked numbers box).
    B: prefill FFN up-projection, s_in = 2,048, BF16, at an illustrative 70% of
       dense BF16 peak.
    C: one RMSNorm row of 4,096 BF16 values at batch 1 in an illustrative 3 us."""
    bw_peak = rc.I("HW-H100SXM-BW") * 1e12
    f_peak = rc.I("HW-H100SXM-BF16") * 1e12
    a = _achieved()
    A = dict(mem=a["bw_pct"], comp=a["fl_pct"], I=1.0, perf=a["fl"])
    # B: exact FFN up-projection GEMM (Ch 3, DER-CH03-I-FFNUP-S2048)
    m, k, n = 2048, rc.I("MOD-L8B-HIDDEN"), rc.I("MOD-L8B-FFN")
    flops_b = 2 * m * k * n
    bytes_b = rc.BF16 * (m * k + k * n + m * n)
    t_b = flops_b / (ILLUSTRATIVE["prefill_compute_share"] * f_peak)
    B = dict(mem=bytes_b / t_b / bw_peak * 100, comp=ILLUSTRATIVE["prefill_compute_share"] * 100,
             I=flops_b / bytes_b, perf=flops_b / t_b / 1e12, t_us=t_b * 1e6)
    # C: RMSNorm row: read x and the weight vector, write y, BF16
    d = rc.I("MOD-L8B-HIDDEN")
    bytes_c = 3 * d * rc.BF16
    flops_c = ILLUSTRATIVE["rmsnorm_flops_per_elem"] * d
    t_c = ILLUSTRATIVE["rmsnorm_time_us"] * 1e-6
    C = dict(mem=bytes_c / t_c / bw_peak * 100, comp=flops_c / t_c / f_peak * 100,
             I=flops_c / bytes_c, perf=flops_c / t_c / 1e12)
    C["roof"] = min(f_peak, C["I"] * bw_peak) / 1e12
    C["below"] = C["roof"] / C["perf"]
    assert round(B["I"], 1) == 1246.6 and round(B["mem"], 1) == 16.6 and round(B["t_us"]) == 347
    assert round(B["perf"], 1) == 692.6
    assert round(C["mem"], 2) == 0.24 and C["comp"] < 0.001 and round(C["I"], 3) == 0.667
    assert round(C["below"]) == 409
    return dict(A=A, B=B, C=C)


def ch04_fig3_points():
    """DER-CH04-FIG3-C-BELOW (409x): Figure 4.3 values, see fig3_points(). Returns how far kernel C sits below its roof."""
    return fig3_points()["C"]["below"]


# ---------------------------------------------------------------------------
# v2 additions (style v2 conversion, 6 Dec 2026)
# ---------------------------------------------------------------------------
def _nim():
    """Introduction, Worked numbers box, Table 4.2 and Figure 4.5: NVIDIA's measured
    single stream of Llama-3.1-8B in FP8 on one H100 SXM (vendor claim).
    DER-CH04-NIM-WREAD-GB (7.50 GB), DER-CH04-NIM-STEP-MS (4.54 ms),
    DER-CH04-NIM-FLOOR-MS (2.24 ms), DER-CH04-NIM-GAP-MS (2.30 ms),
    DER-CH04-NIM-GAP-PCT (51%), DER-CH04-NIM-ACHBW (1.65 TB/s),
    DER-CH04-NIM-ACHFLOP (3.30 TFLOPS), DER-CH04-NIM-ACHFLOP-PCT (0.17%),
    DER-CH04-NIM-HEADROOM (2.03x). The bandwidth share equals DER-CH01-NIM-SHARE-FP8 (49%)."""
    wread = rc.der_pmm_l8b() * rc.FP8                       # bytes per token, FP8 weights
    step = 1 / I("BEN-NIM-L8B-H100-FP8-C1")                 # s per output token
    floor = wread / (I("HW-H100SXM-BW") * 1e12)             # s at full bandwidth
    gap = step - floor
    bw = wread / step / 1e12                                # TB/s
    bw_pct = bw / I("HW-H100SXM-BW") * 100
    fl = 2 * rc.der_pmm_l8b() / step / 1e12                 # TFLOPS
    fl_pct = fl / I("HW-H100SXM-FP8") * 100
    head = step / floor
    assert round(wread / rc.GB, 2) == 7.50
    assert round(step * 1e3, 2) == 4.54 and round(floor * 1e3, 2) == 2.24
    assert round(gap * 1e3, 2) == 2.30 and round(gap / step * 100) == 51
    assert round(bw, 2) == 1.65 and round(bw_pct) == 49
    assert round(fl, 2) == 3.30 and round(fl_pct, 2) == 0.17
    assert round(head, 2) == 2.03 and rc.close(head * bw_pct / 100, 1.0, 1e-9)
    # same share as Chapter 1's rate-against-ceiling figure
    ceil8 = I("HW-H100SXM-BW") * 1e12 / wread
    assert rc.close(bw_pct, 100 * I("BEN-NIM-L8B-H100-FP8-C1") / ceil8, 1e-9)
    return dict(wread=wread, step_ms=step * 1e3, floor_ms=floor * 1e3, gap_ms=gap * 1e3,
                gap_pct=gap / step * 100, bw=bw, bw_pct=bw_pct, fl=fl, fl_pct=fl_pct, head=head)


def ch04_nim_gap():
    """Worked numbers box: see _nim(). Returns the unexplained time per token, ms."""
    return _nim()["gap_ms"]


def ch04_try_kv():
    """Try it "Is it the KV cache?". DER-CH04-TRY-KV-GB (0.20 GB), DER-CH04-TRY-KV-MS
    (0.06 ms), DER-CH04-TRY-KV-PCT (about 3% of DER-CH04-NIM-GAP-MS). KV per token
    DER-KV-L8B (128 KiB at BF16) over the run's mean context of about 1,500 tokens
    (example input from the benchmark's 1,000 in / 1,000 out workload)."""
    kv = rc.der_kv_l8b() * ILLUSTRATIVE["kv_context_tokens"]   # bytes
    t_ms = kv / (I("HW-H100SXM-BW") * 1e12) * 1e3
    pct = t_ms / _nim()["gap_ms"] * 100
    assert rc.der_kv_l8b() == 131_072
    assert round(kv / rc.GB, 2) == 0.20 and round(t_ms, 2) == 0.06
    assert round(pct) == 3
    return pct


def ch04_try_trace():
    """Try it "Read this step" on Table 4.5 (example figures for one way NVIDIA's 4.54 ms
    step could split): kernels total 3.50 ms. DER-CH04-TRY-TRACE-IDLE (23% of the step
    idle, 1.04 ms) and DER-CH04-TRY-TRACE-GAIN (1.30x at most from closing every gap)."""
    step = _nim()["step_ms"]
    ker = sum(ILLUSTRATIVE["table_rows_ms"])
    idle = (step - ker) / step * 100
    gain = step / ker
    assert round(ker, 2) == 3.50 and round(step - ker, 2) == 1.04
    assert round(idle) == 23 and round(gain, 2) == 1.30
    shares = [round(r / ker * 100) for r in ILLUSTRATIVE["table_rows_ms"]]
    assert shares == [74, 10, 9, 7] and sum(shares) == 100
    return idle


def ch04_ex1_launch_timer():
    """Exercise 1. DER-CH04-EX1-BW (1,500 TB/s implied) and DER-CH04-EX1-RATIO (448x
    the H100 SXM peak of 3.35 TB/s): a host timer that stopped at the launch."""
    bw = ILLUSTRATIVE["ex1_bytes_gb"] * rc.GB / (ILLUSTRATIVE["ex1_time_us"] * 1e-6) / 1e12
    ratio = bw / I("HW-H100SXM-BW")
    assert round(bw) == 1500 and round(ratio) == 448
    assert round(rc.der_wread_l8b_bf16(), 1) == ILLUSTRATIVE["ex1_bytes_gb"]
    return ratio


def ch04_selfcheck1_headroom():
    """Exercise 4. DER-CH04-SC1-HEADROOM (1.68x): if the 8 GB kernel were memory-bound
    and alone, perfect memory efficiency gives at most 1 / 0.597."""
    v = 100 / ch04_selfcheck1_bandwidth()
    assert round(v, 2) == 1.68
    return v


# ---------------------------------------------------------------------------
# Fix pass after the v2 reviews (6 Dec 2026)
# ---------------------------------------------------------------------------
def ch04_regs_per_sm():
    """DER-CH04-REGS-PER-SM (65,536 32-bit registers per H100 SM): HW-H100-REGFILE-KB
    (256 KiB) / 4 B. Also DER-CH04-OCC-R255 (12.5%): at the 255-register maximum per
    thread, 65,536 / 255 = 257 threads, so 8 whole warps of 64."""
    regs = int(I("HW-H100-REGFILE-KB")) * 1024 // 4
    threads = regs // 255
    warps = threads // int(I("HW-CUDA-WARP"))
    occ = warps / I("HW-H100-MAXWARPS") * 100
    assert regs == 65_536 and threads == 257 and warps == 8 and occ == 12.5
    return regs


def _nim_bf16_head():
    """Worked numbers box, alternative assumption: NVIDIA's published FP8 checkpoint
    (nvidia/Llama-3.1-8B-Instruct-FP8, hf_quant_config exclude_modules ["lm_head"]) keeps
    the LM head in BF16. DER-CH04-NIM-WREAD-BF16HEAD-GB (8.03 GB),
    DER-CH04-NIM-FLOOR-BF16HEAD-MS (2.40 ms), DER-CH04-NIM-GAP-BF16HEAD-MS (2.15 ms),
    DER-CH04-NIM-GAP-BF16HEAD-PCT (47%), DER-CH04-NIM-BWPCT-BF16HEAD (53%),
    DER-CH04-NIM-HEADROOM-BF16HEAD (1.90x)."""
    head = rc.der_emb_l8b()                                  # LM head weights (= embedding size)
    wread = (rc.der_pmm_l8b() - head) * rc.FP8 + head * rc.BF16
    step = 1 / I("BEN-NIM-L8B-H100-FP8-C1")
    floor = wread / (I("HW-H100SXM-BW") * 1e12)
    gap = step - floor
    bw_pct = wread / step / (I("HW-H100SXM-BW") * 1e12) * 100
    assert round(wread / rc.GB, 2) == 8.03 and round(floor * 1e3, 2) == 2.40
    assert round(gap * 1e3, 2) == 2.15 and round(gap / step * 100) == 47
    assert round(bw_pct) == 53 and round(step / floor, 2) == 1.90
    return dict(wread=wread, floor_ms=floor * 1e3, gap_ms=gap * 1e3, gap_pct=gap / step * 100,
                bw_pct=bw_pct, head=step / floor)


def ch04_nim_gap_bf16_head():
    """See _nim_bf16_head(). Returns the gap in ms."""
    return _nim_bf16_head()["gap_ms"]


def ch04_nim_cost():
    """Introduction stakes. DER-CH04-COST-MTOK-FLOOR ($1.24 per million output tokens at
    CONV-GPU-PRICE-2 if the step ran at the all-FP8 floor), against DER-CH01-COST-MTOK-NIM-C1
    ($2.52 at the measured 220.1 tokens/s)."""
    floor_rate = 1 / (_nim()["floor_ms"] * 1e-3)
    usd = lambda r: I("CONV-GPU-PRICE-2") / (r * 3600) * 1e6   # noqa: E731
    assert round(usd(I("BEN-NIM-L8B-H100-FP8-C1")), 2) == 2.52
    v = usd(floor_rate)
    assert round(v, 2) == 1.24
    return v


def ch04_try_kv_fp8():
    """KV Try it, FP8 cache (NVIDIA's FP8 checkpoint sets kv_cache_quant_algo FP8):
    DER-CH04-TRY-KV-FP8-MS (0.03 ms), half the BF16 upper bound DER-CH04-TRY-KV-MS."""
    t = rc.der_kv_l8b() / 2 * ILLUSTRATIVE["kv_context_tokens"] / (I("HW-H100SXM-BW") * 1e12) * 1e3
    assert round(t, 2) == 0.03
    return t


def ch04_listing():
    """Listing 4.1 and its Try it. DER-CH04-LST-W-MB (117.4 MB: one 4,096 x 14,336 BF16
    FFN matrix, more than the 50 MB L2) and DER-CH04-LST-FLOOR-US (35 us to stream it
    once at 3.35 TB/s)."""
    b = I("MOD-L8B-HIDDEN") * I("MOD-L8B-FFN") * rc.BF16
    t_us = b / (I("HW-H100SXM-BW") * 1e12) * 1e6
    assert round(b / 1e6, 1) == 117.4 and b / 1e6 > I("HW-H100SXM-L2")
    assert round(t_us) == 35
    return t_us


def ch04_try_table():
    """Try it on Table 4.5 (example figures): the weight matmuls take 2.60 ms of 3.50 ms of
    kernels in the 4.54 ms step. DER-CH04-TRY-TABLE-MM-PCT (86% of peak bandwidth: 7.50 GB
    in 2.60 ms) and DER-CH04-TRY-TABLE-MM-SAVE (0.36 ms at most from perfect matmuls,
    against 1.04 ms of gaps)."""
    mm_ms = ILLUSTRATIVE["table_matmul_ms"]
    assert mm_ms == ILLUSTRATIVE["table_rows_ms"][0]
    pct = _nim()["wread"] / (mm_ms * 1e-3) / (I("HW-H100SXM-BW") * 1e12) * 100
    save = mm_ms - _nim()["floor_ms"]
    assert round(pct) == 86 and round(save, 2) == 0.36
    return pct


ILLUSTRATIVE.update({
    "table_matmul_ms": 2.60,                          # Table 4.5 weight-matmul row (example)
    "table_rows_ms": [2.60, 0.35, 0.30, 0.25],  # matmuls, attention, elementwise + sampling, norms
})
