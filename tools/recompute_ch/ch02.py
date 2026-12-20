"""Chapter 2 checks: Inside a GPU, and numerics.

Every Worked-use value in the two Core law boxes and every numeric self-check
answer is computed and asserted here. Sheet inputs come from rc.I("ID").

The Part I additions to numbers.md (verified 6 Dec 2026) are registered below
in PART1_ADDITIONS until recompute.INPUTS carries them. Every value asserted
here has a DER-CH02- row in sources/derived/ch02.md.

Number-format values are definitions: they follow from the bit layout and the
encoding rules in IEEE 754-2019 (FP32, FP16), the bfloat16 definition (same
exponent as FP32, 7 stored mantissa bits), the OCP OFP8 spec v1.0 (E4M3, E5M2)
and the OCP MX spec v1.0 (E2M1).
"""
import math

import recompute as rc

# Sheet inputs that recompute.INPUTS does not carry yet. Every ID below is a verified row in
# sources/numbers.md ("Part I additions", second-reader check S4, 6 Dec 2026), except
# PAP-V100-GMEM-LAT, which is an older row. Registered here until recompute.INPUTS carries them.
PART1_ADDITIONS = {
    "PAP-V100-GMEM-LAT": 375,       # cycles, Jia et al. 2018, Fig. 3.2 (TLB hit), V100 PCIe
    "HW-H100SXM-SMS": 132,          # NVIDIA, "NVIDIA Hopper architecture in depth" blog
    "HW-H100-MAXWARPS": 64,         # Hopper tuning guide 1.4.1.1
    "HW-H100-REGFILE-KB": 256,      # Hopper tuning guide: 64K 32-bit registers per SM
    "HW-H100-SMEM-KB": 228,         # Hopper tuning guide: shared memory per SM
    "HW-H100-L1SMEM-KB": 256,       # Hopper tuning guide: combined L1, texture, shared
    "HW-H100SXM-L2": 50,            # MB, Hopper tuning guide 1.4.2.2
    "HW-H100SXM-FP32": 67,          # TFLOPS, NVIDIA H100 page (no sparsity asterisk)
    "HW-H100SXM-TC": 528,           # tensor cores per GPU (4 per SM), NVIDIA Hopper blog
    "HW-CUDA-WARP": 32,             # threads per warp, CUDA Best Practices Guide
    "PAP-A100-GMEM-LAT": 566,       # cycles, Luo et al. 2025 Table 3 (A100 PCIe)
    "PAP-A100PCIE-CLK": 1410,       # MHz, Luo et al. 2025 Table 2
    "PAP-V100-CLK": 1380,           # MHz, Jia et al. 2018, V100 PCIe (CORRECTED from 1,530 by S4)
    "PAP-H800-L1-LAT": 32,          # cycles, Luo et al. 2025 Table 3
    "PAP-H800-SMEM-LAT": 29,        # cycles, Luo et al. 2025 Table 3
    "PAP-H800-L2-LAT:lo": 264.5,    # cycles, Luo et al. 2025 Table 3 (near partition)
    "PAP-H800-L2-LAT:hi": 502,      # cycles, Luo et al. 2025 Table 3 (far partition)
    "HW-GROQ3-SRAM": 500,           # MB per chip, NVIDIA Groq 3 LPX post (Part I v2 additions)
    "HW-GROQ3-SRAM-BW": 150,        # TB/s per chip, same post
    "HW-WSE3-SRAM": 44,             # GB per chip, Cerebras 2024
    "HW-WSE3-SRAM-BW": 21,          # PB/s, Cerebras 2024
    "HW-CDNA-WAVE": 64,             # threads per wavefront, AMD HIP docs
}
# Proposed (closing comment block of the chapter; second-reader check pending).
PROPOSED = {
    "PAP-H800-GMEM-LAT-2024": 478.8,  # cycles, Luo et al. 2024 (arXiv 2402.13499) Table IV
    "PAP-H200-GMEM-LAT:near": 490,    # cycles (about), Fan et al. 2026 Fig. 4
    "PAP-H200-GMEM-LAT:far": 655,
    "PAP-B200-GMEM-LAT:near": 552,
    "PAP-B200-GMEM-LAT:far": 920,
}
for _k, _v in PART1_ADDITIONS.items():
    rc.INPUTS.setdefault(_k, _v)


def inp(key):
    if key in rc.INPUTS:
        return rc.I(key)
    if key in PART1_ADDITIONS:
        return PART1_ADDITIONS[key]
    return PROPOSED[key]


# ---------------------------------------------------------------------------
# Number formats (definitions)
# ---------------------------------------------------------------------------
# name: (exponent bits, stored mantissa bits, has_inf_nan_in_top_exponent, special)
FORMATS = {
    "FP32": (8, 23, "ieee"),
    "FP16": (5, 10, "ieee"),
    "BF16": (8, 7, "ieee"),
    "E5M2": (5, 2, "ieee"),        # OCP OFP8: E5M2 follows IEEE conventions
    "E4M3": (4, 3, "e4m3"),        # OCP OFP8: no infinity; only S.1111.111 is NaN
    "E2M1": (2, 1, "none"),        # OCP MX FP4: no infinity or NaN
}


def fmt_props(name):
    e, m, special = FORMATS[name]
    bias = 2 ** (e - 1) - 1
    eps = 2.0 ** -m
    min_normal = 2.0 ** (1 - bias)
    if special == "ieee":
        emax = (2 ** e - 2) - bias              # top exponent reserved for inf/NaN
        max_val = (2 - 2.0 ** -m) * 2.0 ** emax
    elif special == "e4m3":
        emax = (2 ** e - 1) - bias              # top exponent usable
        max_val = (2 - 2 * 2.0 ** -m) * 2.0 ** emax   # mantissa 111 there is NaN
    else:
        emax = (2 ** e - 1) - bias
        max_val = (2 - 2.0 ** -m) * 2.0 ** emax
    return dict(bits=1 + e + m, bias=bias, eps=eps, min_normal=min_normal, max=max_val)


def round_to(x, mant_bits):
    """Round x to the nearest value with mant_bits stored mantissa bits
    (round half to even); normal range only."""
    if x == 0:
        return 0.0
    ex = math.floor(math.log2(abs(x)))
    ulp = 2.0 ** (ex - mant_bits)
    q = x / ulp
    r = round(q)                       # Python round() is half-to-even
    return r * ulp


def bf16(x):
    return round_to(x, 7)


def ch02_format_table():
    """DER-CH02-EPS-*, DER-CH02-MAX-*, DER-CH02-MINNORM-* (Figure 2.3 and Section 2.5)."""
    p = {n: fmt_props(n) for n in FORMATS}
    assert [p[n]["bits"] for n in FORMATS] == [32, 16, 16, 8, 8, 4]
    # epsilon = 2^-(stored mantissa bits)
    assert p["FP32"]["eps"] == 2 ** -23 and round(p["FP32"]["eps"], 10) == 1.192e-7
    assert p["FP16"]["eps"] == 2 ** -10 and round(p["FP16"]["eps"], 7) == 0.0009766
    assert p["BF16"]["eps"] == 2 ** -7 and p["BF16"]["eps"] == 0.0078125
    assert p["E4M3"]["eps"] == 0.125 and p["E5M2"]["eps"] == 0.25 and p["E2M1"]["eps"] == 0.5
    # maxima
    assert p["FP16"]["max"] == 65504
    assert p["E4M3"]["max"] == 448 and p["E5M2"]["max"] == 57344 and p["E2M1"]["max"] == 6
    assert math.isclose(p["BF16"]["max"], 3.3895e38, rel_tol=1e-4)
    assert math.isclose(p["FP32"]["max"], 3.4028e38, rel_tol=1e-4)
    # smallest normal values
    assert p["FP16"]["min_normal"] == 2 ** -14 and round(p["FP16"]["min_normal"], 9) == 6.1035e-5
    assert p["BF16"]["min_normal"] == p["FP32"]["min_normal"] == 2 ** -126
    assert p["E4M3"]["min_normal"] == 2 ** -6 and p["E5M2"]["min_normal"] == 2 ** -14
    assert p["E2M1"]["min_normal"] == 1.0
    # INT8 and INT4 two's complement ranges
    assert (-(2 ** 7), 2 ** 7 - 1) == (-128, 127) and (-(2 ** 3), 2 ** 3 - 1) == (-8, 7)
    return p["FP16"]["max"]


def ch02_core_law_ieee():
    """Core law L3 worked use. DER-CH02-BF16-SPACING-256 (2), DER-CH02-BF16-256P1 (256):
    in BF16 the gap between neighbours at 256 is 2, so 256 + 1 rounds back to 256 and a
    BF16 running sum of ones stalls at 256. Section 2.7: (256 + 1) + 1 = 256 but
    256 + (1 + 1) = 258."""
    spacing = 2.0 ** (math.floor(math.log2(256)) - 7)
    assert spacing == 2
    assert bf16(256 + 1) == 256
    s = 0.0
    for _ in range(1000):
        s = bf16(s + 1.0)
    assert s == 256
    left = bf16(bf16(256 + 1) + 1)
    right = bf16(256 + bf16(1 + 1))
    assert left == 256 and right == 258
    # FP32 spacing at 4,096 (Llama-3.1-8B width): 2^12 * 2^-23
    sp32 = 2.0 ** (math.log2(rc.I("MOD-L8B-HIDDEN")) - 23)
    assert math.isclose(sp32, 4.8828e-4, rel_tol=1e-4)
    return s


def ch02_selfcheck4_bf16_512():
    """Self-check 4: DER-CH02-BF16-512P1. 512 + 1 in BF16 is 512 (spacing 4 at 512)."""
    spacing = 2.0 ** (math.floor(math.log2(512)) - 7)
    v = bf16(512 + 1)
    assert spacing == 4 and v == 512
    return v


def ch02_softmax_overflow():
    """DER-CH02-EXP-OVF-FP16 (11.09) and DER-CH02-EXP-OVF-FP32 (88.72): e^x overflows
    the format above x = ln(max)."""
    f16 = math.log(fmt_props("FP16")["max"])
    f32 = math.log(fmt_props("FP32")["max"])
    b16 = math.log(fmt_props("BF16")["max"])
    assert round(f16, 2) == 11.09 and round(f32, 2) == 88.72 and round(b16, 1) == 88.7
    return f16


def ch02_selfcheck4_softmax():
    """Self-check 4: DER-CH02-SC3-EXP12 (162,755 > 65,504, so e^12 overflows FP16) and
    DER-CH02-SC3-P (0.119 and 0.881 after subtracting the max)."""
    e12 = math.exp(12)
    assert round(e12) == 162755 and e12 > fmt_props("FP16")["max"]
    a, b = math.exp(10 - 12), math.exp(0)
    p1, p2 = a / (a + b), b / (a + b)
    assert round(p1, 3) == 0.119 and round(p2, 3) == 0.881
    return p2


# ---------------------------------------------------------------------------
# Tensor cores and HBM
# ---------------------------------------------------------------------------
def ch02_tensor_core_ratios():
    """DER-CH02-FP8-OVER-BF16-H100 (2.0), DER-CH02-FP4-OVER-BF16-B200 (4.0).
    DER-CH02-TC-OVER-FP32-H100 (14.8, "about 15"): dense BF16 tensor rate over the
    67 TFLOPS FP32 CUDA-core rate (exercise 2). HW-H100SXM-TC / HW-H100SXM-SMS = 4."""
    r8 = rc.I("HW-H100SXM-FP8") / rc.I("HW-H100SXM-BF16")
    r4 = rc.I("HW-B200-FP4") / rc.I("HW-B200-BF16")
    r8b = rc.I("HW-B200-FP8") / rc.I("HW-B200-BF16")
    gen = rc.I("HW-B200-BF16") / rc.I("HW-H100SXM-BF16")
    assert r8 == 2 and r4 == 4 and r8b == 2 and round(gen, 2) == 2.27
    fp32 = rc.I("HW-H100SXM-BF16") / inp("HW-H100SXM-FP32")
    assert round(fp32, 1) == 14.8
    tc_per_sm = inp("HW-H100SXM-TC") / inp("HW-H100SXM-SMS")
    assert tc_per_sm == 4
    return fp32


def ch02_hbm_two_numbers():
    """DER-CH02-H200-CAP-RATIO (1.76) and DER-CH02-H200-BW-RATIO (1.43): H200 against
    H100 at the same compute. DER-W-L8B-BF16 (16.1 GB) fits in 80 GB."""
    cap = rc.I("HW-H200SXM-HBM") / rc.I("HW-H100SXM-HBM")
    bw = rc.I("HW-H200SXM-BW") / rc.I("HW-H100SXM-BW")
    assert round(cap, 2) == 1.76 and round(bw, 2) == 1.43
    assert rc.I("HW-H200SXM-BF16") == rc.I("HW-H100SXM-BF16")
    assert rc.der_w_l8b_bf16() < rc.I("HW-H100SXM-HBM")
    return cap


def ch02_hierarchy_sizes():
    """Figure 2.2 and the memory-hierarchy section. Registers 256 KB per SM, about 35 MB
    across 132 SMs; L1/shared 256 KB per SM; L2 50 MB; HBM is 1,600x the L2.
    DER-CH02-WREAD-OVER-L2 (300): Llama-3.1-8B BF16 weights read per token (15.01 GB)
    over the 50 MB L2. DER-CH02-THREADS-H100 (270,336): 64 warps x 32 x 132 SMs."""
    sms = inp("HW-H100SXM-SMS")
    regs_total_mb = inp("HW-H100-REGFILE-KB") * 1024 * sms / 1e6
    assert round(regs_total_mb, 1) == 34.6   # in decimal MB of KiB-based sizes
    regs_total_kib = inp("HW-H100-REGFILE-KB") * sms
    assert regs_total_kib == 33792            # KiB, printed as "about 33 MB"
    assert 64 * 1024 * 4 / 1024 == inp("HW-H100-REGFILE-KB")   # 64K x 32-bit = 256 KB
    hbm_over_l2 = rc.I("HW-H100SXM-HBM") * 1e3 / inp("HW-H100SXM-L2")
    assert hbm_over_l2 == 1600
    w_over_l2 = rc.der_wread_l8b_bf16() * 1e3 / inp("HW-H100SXM-L2")
    assert round(w_over_l2) == 300
    threads = inp("HW-H100-MAXWARPS") * inp("HW-CUDA-WARP") * sms
    assert threads == 270336
    return threads


def ch02_hbm_latency_ns():
    """Memory-hierarchy latencies in ns. DER-H800-GMEM-NS (373.8 ns, sheet).
    DER-CH02-A100-GMEM-NS: A100 PCIe 566 cycles at 1,410 MHz = 401 ns.
    DER-CH02-V100-GMEM-NS: V100 PCIe 375 cycles at 1,380 MHz = 272 ns (Jia et al. measured
    the PCIe board; 1,530 MHz is the NVLink board, corrected by the S4 second reader).
    DER-CH02-HBM-OVER-L1-LAT: 656 / 32 = 20.5."""
    h800 = rc.der_h800_gmem_ns()
    a100 = inp("PAP-A100-GMEM-LAT") / (inp("PAP-A100PCIE-CLK") / 1000)
    v100 = inp("PAP-V100-GMEM-LAT") / (inp("PAP-V100-CLK") / 1000)
    assert round(h800) == 374 and round(a100) == 401 and round(v100) == 272
    # HBM is about 20x the L1 latency on H800 (656 / 32)
    assert round(rc.I("PAP-H800-GMEM-LAT") / inp("PAP-H800-L1-LAT"), 1) == 20.5
    return h800


# ---------------------------------------------------------------------------
# Little's law for memory (Core law L2) and self-check 1
# ---------------------------------------------------------------------------
def ch02_core_law_little():
    """Core law L2 worked use. DER-CH02-LITTLE-H100 (1.252 MB in flight = 3.35 TB/s x
    373.8 ns). DER-CH02-LITTLE-PERSM-KB (9.49 KB per SM over 132 SMs),
    DER-CH02-LITTLE-WARPS (18.5 warps per SM with one 16-byte load per thread, 512 B per
    warp), DER-CH02-LITTLE-WARP-SHARE (29% of the 64-warp limit)."""
    inflight = rc.I("HW-H100SXM-BW") * 1e12 * rc.der_h800_gmem_ns() * 1e-9
    assert round(inflight / 1e6, 3) == 1.252
    per_sm = inflight / inp("HW-H100SXM-SMS")
    assert round(per_sm / 1e3, 2) == 9.49
    warps = per_sm / (inp("HW-CUDA-WARP") * 16)
    assert round(warps, 1) == 18.5
    share = warps / inp("HW-H100-MAXWARPS")
    assert round(share * 100) == 29
    return inflight


def ch02_selfcheck3_little_h200():
    """Self-check 3 (Little): DER-CH02-SC-LITTLE-H200. 4.8 TB/s x 600 ns (an assumed
    latency stated in the question) = 2.88 MB in flight."""
    v = rc.I("HW-H200SXM-BW") * 1e12 * 600e-9
    assert round(v / 1e6, 2) == 2.88
    return v


def ch02_selfcheck3_warps_h200():
    """Self-check 3, second part (replaces the Groq chip count, which Chapter 6 now owns):
    DER-CH02-SC-WARPS-H200 (42.6 warps per SM) and DER-CH02-SC-WARPS-H200-SHARE (67%).
    2.88 MB over the H200's 132 SMs (same die as the H100 SXM, HW-H100SXM-SMS), with one
    16-byte load per thread (512 bytes per warp), out of HW-H100-MAXWARPS (64)."""
    per_sm = rc.I("HW-H200SXM-BW") * 1e12 * 600e-9 / rc.I("HW-H100SXM-SMS")
    warps = per_sm / (rc.I("HW-CUDA-WARP") * 16)
    share = warps / rc.I("HW-H100-MAXWARPS")
    assert round(warps, 1) == 42.6 and round(share * 100) == 67, (warps, share)
    return warps


def ch02_divergence():
    """Fundamentals box and self-check 1: DER-CH02-DIV-EFF-K4. With k = 4 paths a warp
    runs T(k) = s*k, so efficiency 32/k active lanes of 32 = 8 of 32 = 25%."""
    k = 4
    lanes = 32 / k
    eff = lanes / 32
    assert lanes == 8 and eff == 0.25
    return eff


def ch02_l40s_share():
    """DER-CH02-L40S-BW-SHARE (0.258): L40S GDDR6 bandwidth over H100 SXM HBM bandwidth,
    'about a quarter'."""
    v = rc.I("HW-L40S-BW") / rc.I("HW-H100SXM-BW")
    assert round(v, 3) == 0.258
    return v


# ---------------------------------------------------------------------------
# v2 additions (6 Dec 2026): hook and the Little's-law table (Table 2.2)
# ---------------------------------------------------------------------------
def ch02_hook_flops_per_wait():
    """Introduction hook. DER-CH02-HOOK-FLOP-WAIT (about 370 million FLOPs): the H100 SXM's
    dense BF16 peak times one HBM load latency, using the H800 figure as a stand-in
    (989.5 TFLOPS x 373.8 ns = 3.70e8)."""
    v = rc.I("HW-H100SXM-BF16") * 1e12 * rc.der_h800_gmem_ns() * 1e-9
    assert round(v / 1e6) == 370, v
    return v


def ch02_little_table():
    """Table 2.2 (payoff). Bytes in flight to keep HBM busy if each GPU had the H800's
    373.8 ns load latency (stand-in; none is published for these parts).
    DER-CH02-LITTLE-H100 (1.25 MB), DER-CH02-LITTLE-H200 (1.79 MB),
    DER-CH02-LITTLE-B200 (2.99 MB), DER-CH02-LITTLE-B200-OVER-H100 (2.39x)."""
    w = rc.der_h800_gmem_ns() * 1e-9
    h100 = rc.I("HW-H100SXM-BW") * 1e12 * w
    h200 = rc.I("HW-H200SXM-BW") * 1e12 * w
    b200 = rc.I("HW-B200-BW") * 1e12 * w
    assert round(h100 / 1e6, 2) == 1.25 and round(h200 / 1e6, 2) == 1.79
    assert round(b200 / 1e6, 2) == 2.99
    assert round(b200 / h100, 2) == 2.39 and round(h200 / h100, 2) == 1.43
    return b200 / h100


# ---------------------------------------------------------------------------
# Fix pass (6 Dec 2026): Table 2.3 delivered share, 2024 latency, B300 ratio,
# SRAM chip counts, newer HBM latencies (proposed rows)
# ---------------------------------------------------------------------------
def ch02_h100_tuned_share():
    """Table 2.3: share of HBM bandwidth a kernel sized for the H100 (1.25 MB in flight at
    the H800 latency) delivers on each GPU. DER-CH02-H100TUNED-H200 (69.8%, "70%"),
    DER-CH02-H100TUNED-B200 (41.9%, "42%")."""
    h100 = rc.I("HW-H100SXM-BW")
    h200 = h100 / rc.I("HW-H200SXM-BW")
    b200 = h100 / rc.I("HW-B200-BW")
    assert round(100 * h200) == 70 and round(100 * b200) == 42
    return b200


def ch02_little_2024_latency():
    """DER-CH02-LITTLE-H100-2024LAT (0.91 MB): 3.35 TB/s x 478.8 cycles at 1,755 MHz
    (Luo et al. 2024's H800 figure, proposed row PAP-H800-GMEM-LAT-2024)."""
    ns = inp("PAP-H800-GMEM-LAT-2024") / (rc.I("PAP-H800PCIE-CLK") / 1000)
    v = rc.I("HW-H100SXM-BW") * 1e12 * ns * 1e-9
    assert round(ns, 1) == 272.8 and round(v / 1e6, 2) == 0.91
    return v


def ch02_b300_ratio():
    """DER-CH02-B300-FP4-OVER-FP8 (3.0): HGX B300 dense FP4 over dense FP8 per GPU."""
    v = rc.I("HW-B300-FP4") / rc.I("HW-B300-FP8")
    assert v == 3
    return v


def ch02_sram_chip_counts():
    """DER-CH02-GROQ-CHIPS-L8B (33): Groq 3 chips whose SRAM just holds Llama-3.1-8B's
    16.06 GB of BF16 weights (ceil(16.06 / 0.5)). DER-CH02-GROQ-CHIPS-L70B (283) for
    Llama-3.1-70B's 141.1 GB, and DER-CH02-WSE3-CHIPS-L70B (4) WSE-3 chips at 44 GB."""
    l8b = rc.der_w_l8b_bf16()
    l70b = rc.I("MOD-L70B-PARAMS") * 2 / 1e9
    groq = inp("HW-GROQ3-SRAM") / 1000
    assert round(l70b, 1) == 141.1
    n8 = math.ceil(l8b / groq)
    n70 = math.ceil(l70b / groq)
    w70 = math.ceil(l70b / inp("HW-WSE3-SRAM"))
    assert n8 == 33 and n70 == 283 and w70 == 4
    return n8


def ch02_newer_hbm_latency():
    """Proposed rows (Fan et al. 2026, Fig. 4): H200 about 490 / 655 cycles, B200 about
    552 / 920 cycles for near and far HBM. The H800's 656 sits at the H200's far tier;
    the B200's tiers are both higher than the H800 stand-in."""
    assert inp("PAP-B200-GMEM-LAT:near") < rc.I("PAP-H800-GMEM-LAT") < inp("PAP-B200-GMEM-LAT:far")
    assert abs(inp("PAP-H200-GMEM-LAT:far") - rc.I("PAP-H800-GMEM-LAT")) <= 1
    return inp("PAP-B200-GMEM-LAT:far")


def ch02_warps_in_flight_table():
    """Table 2.4 (polish pass): warps waiting chip-wide with one 16-byte load per thread
    (512 B per warp). DER-CH02-WARPS-GPU-H100 (2,446), -H200 (3,504), -B200 (5,840).
    DER-CH02-LITTLE-WARPS-2024LAT (13.5 warps per SM at Luo et al. 2024's 478.8 cycles)."""
    w = rc.der_h800_gmem_ns() * 1e-9
    per_warp = inp("HW-CUDA-WARP") * 16
    vals = [round(rc.I(k) * 1e12 * w / per_warp) for k in ("HW-H100SXM-BW", "HW-H200SXM-BW", "HW-B200-BW")]
    assert vals == [2446, 3504, 5840], vals
    ns24 = inp("PAP-H800-GMEM-LAT-2024") / (rc.I("PAP-H800PCIE-CLK") / 1000)
    w24 = rc.I("HW-H100SXM-BW") * 1e12 * ns24 * 1e-9 / inp("HW-H100SXM-SMS") / per_warp
    assert round(w24, 1) == 13.5, w24
    return vals[2]


# ---------------------------------------------------------------------------
# BOOK_RULES pass (17 Dec 2026): Rubin row in Table 2.3 ("Faster memory needs more
# work waiting"). HW-RUBIN-BW is a numbers.md row ("Book-rules pass additions");
# registered here until recompute.INPUTS carries it.
# ---------------------------------------------------------------------------
rc.INPUTS.setdefault("HW-RUBIN-BW", 19.2)     # TB/s, NVIDIA Vera Rubin NVL72 page (shipping spec, Sep 2026)


def ch02_rubin_row():
    """DER-CH02-LITTLE-RUBIN (7.18 MB in flight at the H800's 373.8 ns),
    DER-CH02-WARPS-GPU-RUBIN (14,017 warps chip-wide with 512 bytes per warp),
    DER-CH02-H100TUNED-RUBIN (17%: an H100-sized kernel delivers 3.35 of 19.2 TB/s),
    DER-CH02-LITTLE-RUBIN-OVER-H100 (5.7x the H100's bytes in flight)."""
    w = rc.der_h800_gmem_ns() * 1e-9
    bw = rc.I("HW-RUBIN-BW") * 1e12
    inflight = bw * w
    warps = round(inflight / (inp("HW-CUDA-WARP") * 16))
    share = rc.I("HW-H100SXM-BW") / rc.I("HW-RUBIN-BW")
    assert round(inflight / 1e6, 2) == 7.18, inflight
    assert warps == 14017, warps
    assert round(100 * share) == 17, share
    assert round(rc.I("HW-RUBIN-BW") / rc.I("HW-H100SXM-BW"), 1) == 5.7
    return share
