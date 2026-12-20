"""Chapter 10 checks: quantization.

Every derived number in Chapter 10 (body, boxes, figures, exercise answers) is
computed and asserted here. Rows live in sources/derived/ch10.md (DER-CH10-*).

Inputs come from rc.I(...) where recompute.INPUTS carries them, or from SHEET
below (values copied from numbers.md; ch10_check_sheet() asserts they match the
sheet). PROPOSED holds new rows that are tagged "proposed:" in the chapter and
await the second-reader check; ch10 functions that use them say so.

Modeling conventions (stated in the chapter):
  * Capacity uses P (whole checkpoint); bytes read per token use P_mm.
  * Usable memory is 85% of HBM (CONV-USABLE-15).
  * KV cache in BF16 (DER-KV-L70B, 320 KiB per token); 2,048-token sequences.
  * Tensor parallelism over N GPUs splits weights and KV evenly. Step time per
    GPU = weight matmuls max(bytes / BW, FLOPs / F) + KV reads, attention FLOPs
    ignored. Rows without a -TP suffix leave out tensor-parallel traffic; the
    -TP rows (S8 fix pass, triage M7, 7 Dec 2026) add the 160 all-reduces per
    step with Chapter 15's ring model, imported from ch15.py (t_ar, N_AR).
"""
import math
import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import recompute as rc  # noqa: E402
import ch15 as C15  # noqa: E402  (Chapter 15's ring all-reduce: t_ar, alpha_ring, N_AR)

GB = 1e9
HERE = os.path.dirname(os.path.abspath(__file__))
_NUMBERS = os.path.join(HERE, "..", "..", "sources", "numbers.md")

# numbers.md rows not in recompute.INPUTS (asserted by ch10_check_sheet)
SHEET = {
    "DER-PMM-L70B": 69503033344,
    "DER-KV-L70B": 327680,
    "DER-KV-Q3MOE": 98304,
    "DER-W-L70B-BF16": 141.1,
    "DER-W-L70B-FP8": 70.55,
    "DER-W-L70B-NVFP4": 39.69,
    "DER-MXFP4-BPV": 0.5312,
    "DER-NVFP4-BPV": 0.5625,
    "DER-W-Q3MOE-FP8": 30.5,
}

# Proposed rows (closing comment block of the chapter; second-reader check)
PROPOSED = {
    # GPT-OSS-120B, Hugging Face API safetensors parameter counts by dtype
    "MOD-GPTOSS-P": 116829156672,
    "MOD-GPTOSS-P-BF16": 2167371072,     # attention, router, embeddings, LM head
    "MOD-GPTOSS-P-MXFP4": 114661785600,  # MoE expert weights
    "MOD-GPTOSS-CKPT-BYTES": 65248893184,  # 15 model-000NN-of-00014 shards
    # Dutta et al. 2024 (arXiv 2407.09141), Table 5, Llama2-70b chat, MMLU 5-shot:
    # (change in accuracy points, flips %) per scheme
    "PAP-FLIPS-L2-70B": {
        "GPTQ W8A16": (-0.01, 0.26),
        "BnB W8A8": (-0.55, 3.32),
        "SmoothQuant W8A8": (-0.24, 3.73),
        "AWQ W4A16": (-0.76, 4.05),
        "GPTQ W4A16": (-0.45, 4.26),
        "BnB W4A4": (-0.78, 5.65),
    },
}


def sheet_value(id_):
    for line in open(_NUMBERS, encoding="utf-8"):
        if line.startswith(f"| {id_} |"):
            return float(line.split("|")[2].strip().replace(",", ""))
    for p in ("ch03.md", "ch06.md"):
        for line in open(os.path.join(HERE, "..", "..", "sources", "derived", p), encoding="utf-8"):
            if line.startswith(f"| {id_} |"):
                return float(line.split("|")[2].strip().replace(",", ""))
    raise KeyError(id_)


def S(id_):
    return SHEET[id_]


def ch10_check_sheet():
    for k, v in SHEET.items():
        sv = sheet_value(k)
        assert math.isclose(sv, v, rel_tol=1e-3), (k, sv, v)
    return len(SHEET)


# ---------------------------------------------------------------------------
# Core law: uniform quantizer error (L11)
# ---------------------------------------------------------------------------
def int_step(amax, bits):
    """Symmetric INT-b with the scale set by the max: levels +-(2^(b-1) - 1)."""
    return amax / (2 ** (bits - 1) - 1)


def ch10_core_law():
    """DER-CH10-DELTA-INT8-4 (0.0315), DER-CH10-RMS-INT8-4 (0.0091),
    DER-CH10-DELTA-INT8-40 (0.315), DER-CH10-RMS-INT8-40 (0.091)."""
    d4, d40 = int_step(4.0, 8), int_step(40.0, 8)
    r4, r40 = d4 / math.sqrt(12), d40 / math.sqrt(12)
    assert round(d4, 4) == 0.0315 and round(r4, 4) == 0.0091
    assert round(d40, 3) == 0.315 and round(r40, 3) == 0.091
    # Monte Carlo check that rounding error has variance step^2 / 12
    rng = random.Random(1)
    errs = []
    for _ in range(200_000):
        x = rng.uniform(-4, 4)
        q = round(x / d4) * d4
        errs.append(x - q)
    rms = math.sqrt(sum(e * e for e in errs) / len(errs))
    assert abs(rms - r4) / r4 < 0.01, rms
    return r4


def ch10_selfcheck3_int4():
    """Exercise 3: INT4 symmetric (levels +-7), block max 2.1: step 0.3, RMS 0.0866."""
    d = int_step(2.1, 4)
    r = d / math.sqrt(12)
    assert round(d, 3) == 0.3 and round(r, 4) == 0.0866
    assert int_step(21.0, 4) == 3.0                    # DER-CH10-SC3-DELTA21: values below 1.5 round to 0
    return r


# ---------------------------------------------------------------------------
# Figure 10.1: block scaling on one row of 64 values with one outlier
# ---------------------------------------------------------------------------
E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
OUTLIER_IDX, OUTLIER_VAL = 9, 12.0


def fig1_values():
    rng = random.Random(10)
    v = [round(rng.gauss(0.0, 1.0), 3) for _ in range(64)]
    v[OUTLIER_IDX] = OUTLIER_VAL
    return v


def e2m1_round(y):
    """Round |y| to the nearest E2M1 magnitude (saturating at 6), keep the sign."""
    a = min(abs(y), 6.0)
    best = min(E2M1, key=lambda g: (abs(g - a), g))
    return math.copysign(best, y)


def e4m3_round(s):
    """Round a positive scale to the nearest FP8 E4M3 value (normal range)."""
    e = math.floor(math.log2(s))
    m = s / 2 ** e                       # in [1, 2)
    m = round(m * 8) / 8                  # 3 mantissa bits
    return m * 2 ** e


def quant_blocks(vals, block, scale_rule):
    out = []
    for i in range(0, len(vals), block):
        blk = vals[i:i + block]
        amax = max(abs(x) for x in blk)
        s = scale_rule(amax)
        out += [e2m1_round(x / s) * s for x in blk]
    return out


def scale_tensor(amax):
    return amax / 6.0


def scale_mx(amax):
    # OCP MX v1.0: X = 2^(floor(log2(amax)) - emax_elem), emax of E2M1 = 2
    return 2.0 ** (math.floor(math.log2(amax)) - 2)


def scale_nv(amax):
    return e4m3_round(amax / 6.0)


def fig1_errors():
    v = fig1_values()
    schemes = {
        "tensor": quant_blocks(v, 64, scale_tensor),
        "mxfp4": quant_blocks(v, 32, scale_mx),
        "nvfp4": quant_blocks(v, 16, scale_nv),
    }
    errs = {k: [abs(a - b) for a, b in zip(v, q)] for k, q in schemes.items()}
    rms = {}
    for k, e in errs.items():
        rest = [x for i, x in enumerate(e) if i != OUTLIER_IDX]
        rms[k] = math.sqrt(sum(x * x for x in rest) / len(rest))
    return v, schemes, errs, rms


def ch10_fig1_block_scaling():
    """Figure 10.1. RMS error of the 63 ordinary values: one scale for all 64
    (DER-CH10-FIG1-RMS-TENSOR, 0.31), MXFP4 blocks of 32 with a power-of-two scale
    (DER-CH10-FIG1-RMS-MX, 0.23), NVFP4 blocks of 16 with an E4M3 scale
    (DER-CH10-FIG1-RMS-NV, 0.16). Values that share a block with the outlier keep an
    RMS error of 0.30 in every scheme (DER-CH10-FIG1-RMS-OUTBLK); NVFP4 blocks without
    the outlier reach 0.09 (DER-CH10-FIG1-RMS-NV-CLEAN), so 3.6x less error than one scale for all
    (DER-CH10-FIG1-NV-GAIN)."""
    v, q, errs, rms = fig1_errors()

    def r(xs):
        return math.sqrt(sum(x * x for x in xs) / len(xs))
    outblk = r([errs["nvfp4"][i] for i in range(16) if i != OUTLIER_IDX])
    for k in errs:
        assert round(r([errs[k][i] for i in range(16) if i != OUTLIER_IDX]), 2) == 0.30
    clean = r(errs["nvfp4"][16:])
    assert (round(rms["tensor"], 2), round(rms["mxfp4"], 2), round(rms["nvfp4"], 2)) == (0.31, 0.23, 0.16)
    assert round(outblk, 2) == 0.30 and round(clean, 2) == 0.09
    assert round(rms["tensor"] / clean, 1) == 3.6
    assert all(errs[k][OUTLIER_IDX] == 0 for k in errs)      # the outlier itself is exact
    return rms["nvfp4"]


LISTING = """
import random, math
random.seed(0)
x = [random.gauss(0, 1) for _ in range(4096)]

def rms_error(v, block):            # symmetric INT4, levels -7 to 7
    err = []
    for i in range(0, len(v), block):
        b = v[i:i + block]
        s = max(abs(t) for t in b) / 7  # the scale is set by the max
        err += [t - round(t / s) * s for t in b]
    return math.sqrt(sum(e * e for e in err[1:]) / (len(err) - 1))

print(rms_error(x, 4096))           # one scale for all
x[0] = 40.0                         # add one outlier
print(rms_error(x, 4096), rms_error(x, 16))
"""


def ch10_try_listing():
    """Try it (code listing, printed in the chapter verbatim from LISTING): RMS error of
    4,095 ordinary values. One scale, no outlier: about 0.15 (DER-CH10-TRY-RMS-CLEAN);
    one outlier of 40: about 1.0 (DER-CH10-TRY-RMS-OUT; all but 15 of the 4,095 values round to 0);
    blocks of 16: about 0.10 (DER-CH10-TRY-RMS-BLK16)."""
    import contextlib, io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(LISTING, {})
    a, b, c = [float(t) for t in buf.getvalue().split()]
    assert round(a, 2) == 0.15 and round(b, 1) == 1.0 and round(c, 2) == 0.10, (a, b, c)
    # how many ordinary values escape zero under the outlier's step 40/7 (|x| > 20/7)
    random.seed(0)
    x = [random.gauss(0, 1) for _ in range(4096)]
    assert sum(1 for t in x[1:] if abs(t) > 20 / 7) == 15
    return c


# ---------------------------------------------------------------------------
# Bits per value and Llama-3.1-70B by format
# ---------------------------------------------------------------------------
BPV = {  # bytes per value including scales
    "BF16": 2.0,
    "FP8": 1.0,                        # per-channel scales: negligible
    "INT4": (4 + 16 / 128) / 8,        # INT4, group 128, one 16-bit scale
    "MXFP4": (4 + 8 / 32) / 8,         # E2M1 + E8M0 per 32
    "NVFP4": 4.5 / 8,                  # E2M1 + E4M3 per 16 (NVIDIA: 4.5 bits)
}


def l70b():
    return rc.I("MOD-L70B-PARAMS"), S("DER-PMM-L70B")


def ch10_bits_per_value():
    """DER-CH10-BPV-INT4G128 (4.125 bits = 0.5156 bytes); MXFP4 and NVFP4 match the sheet."""
    assert BPV["INT4"] * 8 == 4.125
    assert math.isclose(BPV["MXFP4"], S("DER-MXFP4-BPV"), rel_tol=1e-3)
    assert BPV["NVFP4"] == S("DER-NVFP4-BPV") == rc.I("BEN-NVFP4-BITS") / 8
    return BPV["INT4"]


def stored(fmt):
    return l70b()[0] * BPV[fmt] / GB


def read(fmt):
    return l70b()[1] * BPV[fmt] / GB


def ch10_l70b_formats():
    """Table 10.2. Stored GB (P) and read GB per token (P_mm) for Llama-3.1-70B:
    DER-CH10-W-L70B-INT4 (36.38), DER-CH10-W-L70B-MXFP4 (37.48), NVFP4 = DER-W-L70B-NVFP4;
    DER-CH10-WREAD-L70B-BF16 (139.0), -FP8 (69.50), -INT4 (35.84), -MXFP4 (36.92), -NVFP4 (39.09).
    H200 batch-1 ceilings: DER-CH10-DEC-H200-L70B-BF16 (34.5), FP8 = DER-CH03-DEC-H200-L70B-FP8 (69.1),
    -INT4 (133.9), -MXFP4 (130.0), -NVFP4 (122.8). H100: DER-CH10-DEC-H100-L70B-INT4 (93.5)."""
    st = {f: stored(f) for f in BPV}
    rd = {f: read(f) for f in BPV}
    h200 = {f: rc.I("HW-H200SXM-BW") * 1e12 / (rd[f] * GB) for f in BPV}
    h100_int4 = rc.I("HW-H100SXM-BW") * 1e12 / (rd["INT4"] * GB)
    assert round(st["BF16"], 1) == S("DER-W-L70B-BF16") and round(st["FP8"], 2) == S("DER-W-L70B-FP8")
    assert round(st["INT4"], 2) == 36.38 and round(st["MXFP4"], 2) == 37.48
    assert round(st["NVFP4"], 2) == S("DER-W-L70B-NVFP4")
    assert (round(rd["BF16"], 1), round(rd["FP8"], 2), round(rd["INT4"], 2),
            round(rd["MXFP4"], 2), round(rd["NVFP4"], 2)) == (139.0, 69.50, 35.84, 36.92, 39.10)
    assert (round(h200["BF16"], 1), round(h200["FP8"], 1), round(h200["INT4"], 1),
            round(h200["MXFP4"], 1), round(h200["NVFP4"], 1)) == (34.5, 69.1, 133.9, 130.0, 122.8)
    assert round(h100_int4, 1) == 93.5
    assert math.isclose(h200["FP8"], sheet_value("DER-CH03-DEC-H200-L70B-FP8"), rel_tol=2e-3)
    return st["INT4"]


# ---------------------------------------------------------------------------
# Layouts on H100s: users per GPU, step time, tokens/s per GPU, cost
# ---------------------------------------------------------------------------
CTX = 2048
PRICE = 2.0   # CONV-GPU-PRICE-2, $ per GPU-hour (DeepSeek assumption)
USABLE_H100 = rc.I("HW-H100SXM-HBM") * (1 - rc.I("CONV-USABLE-15"))   # 68.0 GB


def layout(fmt, n_gpu, kv_bytes=2):
    """One replica of Llama-3.1-70B on n_gpu H100s (tensor parallel), KV at kv_bytes per
    element (BF16 by default), 2,048-token sequences, filled to usable memory.

    Step time per GPU is the sum of two phases that run one after the other in each
    layer: the weight matmuls, max(weight bytes / BW, FLOPs / F), then attention's KV
    reads, KV bytes / BW (fact-check fix, 6 Dec 2026). 'step_overlap' is the best case
    if the two phases overlapped completely: max(total bytes / BW, FLOPs / F)."""
    P, Pmm = l70b()
    kv_seq = S("DER-KV-L70B") * CTX * kv_bytes / 2         # bytes per sequence
    w_gpu = P * BPV[fmt] / n_gpu                           # stored bytes per GPU
    room_gpu = USABLE_H100 * GB - w_gpu
    seqs = math.floor(n_gpu * room_gpu / kv_seq)
    bw = rc.I("HW-H100SXM-BW") * 1e12
    w_read = Pmm * BPV[fmt] / n_gpu
    kv_read = seqs * kv_seq / n_gpu
    F = rc.I("HW-H100SXM-FP8") if fmt == "FP8" else rc.I("HW-H100SXM-BF16")   # W4A16 computes in BF16
    t_comp = 2 * Pmm * seqs / n_gpu / (F * 1e12)
    t_mm = max(w_read / bw, t_comp)
    t_kv = kv_read / bw
    step = t_mm + t_kv
    step_overlap = max((w_read + kv_read) / bw, t_comp)
    per_gpu_users = seqs / n_gpu
    tok_gpu = per_gpu_users / step
    cost_mtok = PRICE / 3600 / tok_gpu * 1e6
    b1 = n_gpu * bw / (Pmm * BPV[fmt])
    return dict(fmt=fmt, n=n_gpu, w_gpu=w_gpu / GB, room=room_gpu / GB, seqs=seqs,
                users_gpu=per_gpu_users, t_mem=(w_read + kv_read) / bw * 1e3, t_comp=t_comp * 1e3,
                t_mm=t_mm * 1e3, t_kv=t_kv * 1e3, step=step * 1e3,
                step_overlap=step_overlap * 1e3, tok_gpu=tok_gpu, cost=cost_mtok,
                tok_overlap=per_gpu_users / step_overlap,
                cost_overlap=PRICE / 3600 / (per_gpu_users / step_overlap) * 1e6, b1=b1)


LAYOUTS = [("BF16", 4), ("FP8", 2), ("INT4", 1), ("FP8", 4), ("INT4", 4)]


def ch10_layouts():
    """Figure 10.3 and 'What it's worth'. Sequences at 2,048 tokens per replica:
    BF16x4 195 (= DER-CH03-SEQ-2K-L70B-4H100), FP8x2 97, INT4x1 47, FP8x4 300, INT4x4 351.
    Users per GPU: 48.75, 48.5, 47, 75, 87.75. Step = matmul phase + KV phase: 20.1-20.3 ms
    in four layouts, 29.9 ms for INT4x4 (DER-CH10-STEP-INT4X4), whose BF16 math (12.3 ms,
    DER-CH10-TCOMP-INT4X4) no longer hides under the weight reads. Overlap best case for
    INT4x4: 20.3 ms, 4,330 tokens/s per GPU, $0.13 (DER-CH10-*-INT4X4-OVL).
    Tokens/s per GPU and $ per million tokens at CONV-GPU-PRICE-2; batch-1 ceilings."""
    r = {f"{f}x{n}": layout(f, n) for f, n in LAYOUTS}
    seqs = {k: v["seqs"] for k, v in r.items()}
    assert seqs == {"BF16x4": 195, "FP8x2": 97, "INT4x1": 47, "FP8x4": 300, "INT4x4": 351}, seqs
    assert seqs["BF16x4"] == sheet_value("DER-CH03-SEQ-2K-L70B-4H100")
    for k in ("BF16x4", "FP8x2", "INT4x1", "FP8x4"):
        assert 20.0 < r[k]["step"] < 20.4, (k, r[k]["step"])
    i4 = r["INT4x4"]
    assert round(i4["t_comp"], 1) == 12.3 and round(i4["t_kv"], 1) == 17.6 and round(i4["step"], 1) == 29.9
    assert round(i4["step_overlap"], 1) == 20.3 and round(i4["tok_overlap"], -1) == 4330
    assert round(i4["cost_overlap"], 2) == 0.13
    assert round(r["INT4x1"]["room"], 1) == 31.6
    assert round(r["FP8x4"]["users_gpu"]) == 75 and round(i4["users_gpu"], 2) == 87.75
    gain_fp8 = r["FP8x4"]["tok_gpu"] / r["BF16x4"]["tok_gpu"]
    gain_int4 = i4["tok_gpu"] / r["BF16x4"]["tok_gpu"]
    assert round(gain_fp8, 2) == 1.53 and round(gain_int4, 2) == 1.21, (gain_fp8, gain_int4)
    assert (round(r["BF16x4"]["cost"], 2), round(r["FP8x2"]["cost"], 2), round(r["INT4x1"]["cost"], 2),
            round(r["FP8x4"]["cost"], 2), round(i4["cost"], 2)) == (0.23, 0.23, 0.24, 0.15, 0.19)
    assert [round(r[k]["tok_gpu"], -1) for k in ("BF16x4", "FP8x2", "INT4x1", "FP8x4", "INT4x4")] == \
        [2420, 2410, 2340, 3700, 2930]
    assert round(r["BF16x4"]["b1"], 1) == 96.4 and round(r["INT4x1"]["b1"], 1) == 93.5
    assert round(i4["b1"]) == 374 and round(r["FP8x2"]["b1"], 1) == 96.4
    assert i4["step"] < 40                                  # still inside MLPerf's 40 ms TPOT
    return gain_int4


def ch10_fp8_kv():
    """KV section: FP8 weights on four H100s with an FP8 KV cache: 600 users at 2,048
    tokens (DER-CH10-SEQ-FP8X4-KV8), against 300 with BF16 KV; step 25.6 ms
    (DER-CH10-STEP-FP8X4-KV8), inside 40 ms."""
    d = layout("FP8", 4, kv_bytes=1)
    assert d["seqs"] == 600 and round(d["step"], 1) == 25.6
    return d["seqs"]


def ch10_b200_nvfp4():
    """Four-bit floats: Llama-3.1-70B NVFP4 batch-1 ceiling on one B200,
    HW-B200-BW / DER-CH10-WREAD-L70B-NVFP4 = 205 tokens/s per request
    (DER-CH10-DEC-B200-L70B-NVFP4)."""
    v = rc.I("HW-B200-BW") * 1e12 / (read("NVFP4") * GB)
    assert round(v) == 205
    return v


def ch10_month_cost():
    """DER-CH10-COST-4GPU-MONTH: four H100s at $2 per GPU-hour, 730 hours: $5,840."""
    v = 4 * PRICE * 730
    assert v == 5840
    assert sheet_value("DER-CH03-COST-2GPU-MONTH") == 2920
    return v


def ch10_try_one_h100():
    """Try it: Llama-3.1-70B INT4 on one H100: KV room 31.6 GB, 47 sequences of 2,048
    tokens (671 MB each, DER-CH03-KVSEQ-L70B-2K)."""
    room = USABLE_H100 - stored("INT4")
    kvseq = S("DER-KV-L70B") * CTX / GB
    assert round(kvseq * 1000) == round(sheet_value("DER-CH03-KVSEQ-L70B-2K"))
    n = math.floor(room / kvseq)
    assert round(room, 1) == 31.6 and n == 47
    return n


# ---------------------------------------------------------------------------
# GPT-OSS-120B: MXFP4 experts, BF16 rest (proposed MOD rows)
# ---------------------------------------------------------------------------
def ch10_gptoss():
    """DER-CH10-GPTOSS-EXPERT-GB (60.91), DER-CH10-GPTOSS-BF16-GB (4.33),
    DER-CH10-GPTOSS-TOTAL-GB (65.25, equals the checkpoint to 0.01 GB),
    DER-CH10-GPTOSS-ROOM-H100 (2.75 GB), DER-CH10-GPTOSS-BF16-PSHARE (1.9%),
    DER-CH10-GPTOSS-BF16-BSHARE (6.6%)."""
    p, pb, pm = PROPOSED["MOD-GPTOSS-P"], PROPOSED["MOD-GPTOSS-P-BF16"], PROPOSED["MOD-GPTOSS-P-MXFP4"]
    assert pb + pm == p
    e = pm * BPV["MXFP4"] / GB
    b = pb * 2 / GB
    tot = e + b
    assert round(e, 2) == 60.91 and round(b, 2) == 4.33 and round(tot, 2) == 65.25
    assert abs(tot - PROPOSED["MOD-GPTOSS-CKPT-BYTES"] / GB) < 0.01
    room = USABLE_H100 - tot
    assert round(room, 2) == 2.75
    assert round(100 * pb / p, 1) == 1.9 and round(100 * b / tot, 1) == 6.6
    return tot


# ---------------------------------------------------------------------------
# Flips (Dutta et al. 2024, Table 5): figure data and Try it
# ---------------------------------------------------------------------------
def ch10_flips():
    """Figure 10.2 data. The largest |accuracy change| is 0.78 points; GPTQ W4A16 moves
    the score 0.45 points while 4.26% of answers flip (9.5x, DER-CH10-FLIP-RATIO).
    Try it (1,000 questions, an example input): about 43 answers change
    (DER-CH10-TRY-FLIPS-N); right-to-wrong minus wrong-to-right = 4.5, so about 24
    go wrong and 19 go right (DER-CH10-TRY-FLIPS-R2W, -W2R)."""
    d = PROPOSED["PAP-FLIPS-L2-70B"]
    assert max(abs(a) for a, _ in d.values()) == 0.78
    a, f = d["GPTQ W4A16"]
    assert round(f / abs(a), 1) == 9.5
    n = 1000 * f / 100
    net = 1000 * abs(a) / 100
    r2w, w2r = (n + net) / 2, (n - net) / 2
    assert round(n) == 43 and round(r2w) == 24 and round(w2r) == 19
    return n


# ---------------------------------------------------------------------------
# Exercises
# ---------------------------------------------------------------------------
def ch10_selfcheck1_q3moe_fp8():
    """Exercise 1: Qwen3-30B-A3B at FP8 on an 80 GB GPU at 15%: 30.5 GB stored,
    37.5 GB of KV room, about 381,000 tokens at 96 KiB each."""
    w = S("DER-W-Q3MOE-FP8")
    room = USABLE_H100 - w
    tok = room * GB / S("DER-KV-Q3MOE")
    assert round(room, 1) == 37.5 and round(tok / 1000) == 381
    return tok


def ch10_selfcheck2_bits():
    """Exercise 2: NVFP4 4.5 bits (16 x 4 + 8 = 72 bits per 16 values); MXFP4 4.25 bits
    (32 x 4 + 8 = 136 bits per 32 values); Llama-3.1-70B difference 2.2 GB."""
    nv = (16 * 4 + 8) / 16
    mx = (32 * 4 + 8) / 32
    diff = stored("NVFP4") - stored("MXFP4")
    assert nv == 4.5 and mx == 4.25 and round(diff, 1) == 2.2
    return diff


def ch10_selfcheck4_batch():
    """Exercise 4: four H100s, INT4 at TP4, 351 sequences: weight-matmul intensity
    2B/b = 2 x 351 / 0.5156 = 1,361 FLOP/byte, far above the BF16 ridge of 295,
    so W4A16 matmuls are compute-bound and dequantization is on the critical path;
    FP8 W8A8 at B = 300 gives 2B/b = 600, just above the FP8 ridge of 591."""
    i_int4 = 2 * 351 / BPV["INT4"]
    i_fp8 = 2 * 300 / BPV["FP8"]
    ridge_bf16 = rc.I("HW-H100SXM-BF16") / rc.I("HW-H100SXM-BW")
    ridge_fp8 = rc.I("HW-H100SXM-FP8") / rc.I("HW-H100SXM-BW")
    assert round(i_int4) == 1361 and i_fp8 == 600
    assert i_int4 > 4 * ridge_bf16 and round(ridge_fp8) == 591
    return i_int4


def ch10_layout_details():
    """Per-GPU details quoted in 'The problem' and 'What it's worth':
    DER-CH10-READ-BF16X4 (67.5 GB read per GPU per step at 195 users),
    DER-CH10-WGPU-BF16X4 (35.3 GB of BF16 weights per GPU at TP4),
    DER-CH10-WGPU-FP8X4 (17.6 GB), DER-CH10-ROOM-FP8X4 (50.4 GB),
    DER-CH10-USERS-BF16X4 (48.75 users per GPU)."""
    b = layout("BF16", 4)
    f = layout("FP8", 4)
    read_gpu = b["t_mem"] * 1e-3 * rc.I("HW-H100SXM-BW") * 1e12 / GB
    assert round(read_gpu, 1) == 67.5 and round(b["w_gpu"], 1) == 35.3
    assert round(f["w_gpu"], 1) == 17.6 and round(f["room"], 1) == 50.4
    assert b["users_gpu"] == 48.75 and round(b["step"], 1) == 20.1
    return read_gpu


def ch10_selfcheck4_fp8_compute():
    """Exercise 4 answer: FP8 W8A8 on four H100s at 300 users: FP8 math 5.3 ms of a
    20.3 ms step (DER-CH10-TCOMP-FP8X4), against 12.3 ms of 29.9 ms for INT4 W4A16."""
    f = layout("FP8", 4)
    assert round(f["t_comp"], 1) == 5.3 and round(f["step"], 1) == 20.3
    return f["t_comp"]


# ---------------------------------------------------------------------------
# S8 fix pass (triage M7, M17): charge tensor-parallel traffic with Chapter 15's
# ring model. Each decode step runs 160 all-reduces (2 per layer, DER-CH15-NAR);
# each carries the batch's activations, B x 8,192 x 2 bytes (BF16), so
# t = alpha(n) + 2(n-1)/n x M / 450 GB/s, alpha(4) = 10.2 us (DER-CH15-NCCL-RING4).
# ---------------------------------------------------------------------------
D70 = int(rc.I("MOD-L70B-HIDDEN"))


def ar_ms(n_gpu, batch):
    """Time of one step's 160 all-reduces on n_gpu H100s at this batch (ms); 0 on one GPU."""
    if n_gpu == 1:
        return 0.0
    return C15.N_AR * C15.t_ar(n_gpu, batch * D70 * 2) * 1e3


def layout_tp(fmt, n_gpu, kv_bytes=2, users=None):
    """layout() plus the all-reduces. With users=None the replica is filled to memory;
    otherwise it carries that many users (an under-loaded case)."""
    d = layout(fmt, n_gpu, kv_bytes)
    P, Pmm = l70b()
    B = d["seqs"] if users is None else users
    assert B <= d["seqs"]
    bw = rc.I("HW-H100SXM-BW") * 1e12
    kv_seq = S("DER-KV-L70B") * CTX * kv_bytes / 2
    F = rc.I("HW-H100SXM-FP8") if fmt == "FP8" else rc.I("HW-H100SXM-BF16")
    w_read = Pmm * BPV[fmt] / n_gpu
    t_comp = 2 * Pmm * B / n_gpu / (F * 1e12)
    t_mm = max(w_read / bw, t_comp) * 1e3
    t_kv = B * kv_seq / n_gpu / bw * 1e3
    t_ovl = max((w_read + B * kv_seq / n_gpu) / bw, t_comp) * 1e3
    ar = ar_ms(n_gpu, B)
    step = t_mm + t_kv + ar
    tok_agg = B / (step * 1e-3)                       # aggregate tokens/s per replica
    tok_gpu = tok_agg / n_gpu
    cost = PRICE / 3600 / tok_gpu * 1e6
    step_ovl = t_ovl + ar
    tok_gpu_ovl = B / (step_ovl * 1e-3) / n_gpu
    return dict(fmt=fmt, n=n_gpu, users=B, ar=ar, step=step, tok_gpu=tok_gpu, cost=cost,
                step_ovl=step_ovl, cost_ovl=PRICE / 3600 / tok_gpu_ovl * 1e6,
                month=n_gpu * PRICE * 730, base_step=t_mm + t_kv)


def ch10_tp_layouts():
    """Figure 10.3 and Table 10.4, all-reduces charged (DER-CH10-*-TP).
    All-reduce time per step: BF16 TP4 at 195 users 3.3 ms (DER-CH10-AR-BF16X4-TP), FP8 TP2 at 97
    1.8 ms (-AR-FP8X2-TP), FP8 TP4 at 300 4.3 ms (-AR-FP8X4-TP), INT4 TP4 at 351 4.7 ms
    (-AR-INT4X4-TP); INT4 on one GPU none.
    Steps 23.5 / 21.9 / 20.1 / 24.5 / 34.6 ms (-STEP-*-TP). Tokens/s per GPU 2,080 / 2,210 / 2,340 /
    3,060 / 2,540 (-TOK-*-TP); $ per million tokens 0.27 / 0.25 / 0.24 / 0.18 / 0.22 (-COST-*-TP,
    DER-CH10-COST-INT4X1). FP8 TP4 1.47x BF16 TP4 (-GAIN-FP8X4-TP), 32% cheaper (-SAVE-FP8X4-TP);
    INT4 on one GPU 11% cheaper (-SAVE-INT4X1-TP), 1.13x the tokens per GPU (-GAIN-INT4X1-TP);
    INT4 TP4 1.22x (-GAIN-INT4X4-TP). INT4 TP4 overlap best case 25.0 ms, $0.16 (-STEP/-COST-INT4X4-OVL-TP).
    FP8 TP4 with an FP8 KV cache: 600 users, 32.4 ms (-STEP-FP8X4-KV8-TP), inside 40 ms."""
    r = {f"{f}x{n}": layout_tp(f, n) for f, n in LAYOUTS}
    ar = {k: round(v["ar"], 1) for k, v in r.items()}
    assert ar == {"BF16x4": 3.3, "FP8x2": 1.8, "INT4x1": 0.0, "FP8x4": 4.3, "INT4x4": 4.7}, ar
    st = [round(r[k]["step"], 1) for k in ("BF16x4", "FP8x2", "INT4x1", "FP8x4", "INT4x4")]
    assert st == [23.5, 21.9, 20.1, 24.5, 34.6], st
    tok = [round(r[k]["tok_gpu"], -1) for k in ("BF16x4", "FP8x2", "INT4x1", "FP8x4", "INT4x4")]
    assert tok == [2080, 2210, 2340, 3060, 2540], tok
    cost = [round(r[k]["cost"], 2) for k in ("BF16x4", "FP8x2", "INT4x1", "FP8x4", "INT4x4")]
    assert cost == [0.27, 0.25, 0.24, 0.18, 0.22], cost
    b = r["BF16x4"]
    assert round(r["FP8x4"]["tok_gpu"] / b["tok_gpu"], 2) == 1.47
    assert round(100 * (1 - r["FP8x4"]["cost"] / b["cost"])) == 32
    assert round(100 * (1 - r["INT4x1"]["cost"] / b["cost"])) == 11
    assert round(r["INT4x1"]["tok_gpu"] / b["tok_gpu"], 2) == 1.13
    assert round(r["INT4x4"]["tok_gpu"] / b["tok_gpu"], 2) == 1.22
    i4 = r["INT4x4"]
    assert round(i4["step_ovl"], 1) == 25.0 and round(i4["cost_ovl"], 2) == 0.16
    assert all(v["step"] < rc.I("SLO-L70B2-INT-TPOT") for v in r.values())    # inside 40 ms
    kv8 = layout_tp("FP8", 4, kv_bytes=1)
    assert kv8["users"] == 600 and round(kv8["step"], 1) == 32.4 and kv8["step"] < 40
    # the expert's S8 figures reproduce (triage check 5): 20.8 us per all-reduce at TP4, 195 users
    assert round(C15.t_ar(4, 195 * D70 * 2) * 1e6, 1) == 20.8
    # FP8 TP4 still beats INT4 on one GPU per token
    assert r["FP8x4"]["cost"] < r["INT4x1"]["cost"] < r["FP8x2"]["cost"] < b["cost"]
    return r["FP8x4"]["cost"]


LOW_USERS = 40   # example input: an under-loaded service (S8 buyer attack 8)


def ch10_low_load():
    """Table 10.4, under-loaded case: 40 users of 2,048 tokens, all-reduces charged.
    BF16 on four H100s: 14.4 ms step, $0.80 per million (DER-CH10-LOW-COST-BF16X4-TP);
    FP8 on two: 15.9 ms, $0.44 (-LOW-COST-FP8X2-TP); INT4 on one: 18.7 ms, $0.26
    (-LOW-COST-INT4X1). Monthly rent $5,840 / $2,920 / $1,460. Every step is inside 40 ms.
    Batch 1: BF16 TP4 83 tokens/s per request once its 160 all-reduces are charged
    (DER-CH10-B1-BF16X4-TP), against 93.5 for INT4 on one GPU (DER-CH10-DEC-H100-L70B-INT4)."""
    r = {f"{f}x{n}": layout_tp(f, n, users=LOW_USERS) for f, n in (("BF16", 4), ("FP8", 2), ("INT4", 1))}
    st = [round(r[k]["step"], 1) for k in ("BF16x4", "FP8x2", "INT4x1")]
    cost = [round(r[k]["cost"], 2) for k in ("BF16x4", "FP8x2", "INT4x1")]
    month = [r[k]["month"] for k in ("BF16x4", "FP8x2", "INT4x1")]
    assert st == [14.4, 15.9, 18.7], st
    assert cost == [0.80, 0.44, 0.26], cost
    assert month == [5840, 2920, 1460]
    assert all(v["step"] < 40 for v in r.values())
    b1 = layout_tp("BF16", 4, users=1)
    b1_tok = 1000 / b1["step"]
    assert round(b1_tok) == 83, b1_tok
    assert round(layout("INT4", 1)["b1"], 1) == 93.5     # DER-CH10-DEC-H100-L70B-INT4
    return cost[0]
