"""Chapter 11 checks: MoE inference (style v2, 6 Dec 2026).

Every value in Chapter 11 that is our own arithmetic (body, boxes, figures, exercise answers) is
computed and asserted here. Rows: sources/derived/ch11.md. Inputs are sheet IDs only.

Model of a decode step used throughout (NOTATION, MoE bytes per decode step):
    bytes(B) = always-read bytes + coverage(B) · routed bytes + B · S · KV per token
    coverage(B) = 1 − (1 − k/E)^B          (uniform, independent routing; L12)
DeepSeek-V3 bytes use the FP8 checkpoint as shipped: FP8 weights except the LM head and the router
weights, which DeepSeek's reference inference/model.py keeps in BF16 (same convention as
DER-CH03-WREAD-DSV3-FP8 = 37.66 GB at B = 1). Block-scale bytes are ignored (numbers.md rule).
Eight H200s are treated as one pool of 8 × 4.8 TB/s with every byte read once and spread evenly
(an ideal; Chapter 15 owns real layouts). MTP and overheads are left out.
Step time follows the frozen rule (NOTATION, 6 Dec 2026): the SUM of its kernels, each the max of
compute and memory. The weight and expert matmuls are memory-bound at every batch used here. The MLA
attention kernel is not: in absorbed form it does 241.8 FLOP per byte of BF16 latent (Chapter 8),
above the H200's BF16 ridge of 206 (DER-RIDGE-H200SXM), so its time is its FLOPs at dense BF16 peak,
1.17 times its KV read. DeepSeek runs core MLA in BF16 (SYS Day 6 note).
"""
import math
import os
import re

import recompute as rc

I = rc.I
GB = rc.GB
HERE = os.path.dirname(os.path.abspath(__file__))
NUMBERS = os.path.join(HERE, "..", "..", "sources", "numbers.md")

# Sheet rows that recompute.INPUTS does not carry yet. Values exactly as in numbers.md;
# ch11_check_sheet() asserts each against the Value cell of its row.
SHEET = {
    "SLO-R1-INT-TPOT": 15,            # ms, p99
    "SLO-R1-SRV-TPOT": 80,            # ms, p99
    "SYS-DS-KVLEN": 4989,             # tokens of KV per output token, DeepSeek production average
    "BEN-MLP60-R1-288-INT": 250634,   # tokens/s, one GB300 NVL72 (72 GPUs), result 6.0-0078
}
SPEED_LO, SPEED_HI = 20, 22           # SYS-DS-SPEED: "20–22" tokens/s per request (range cell)
for _k, _v in SHEET.items():
    rc.INPUTS.setdefault(_k, _v)
rc.INPUTS.setdefault("CONV-GPU-PRICE-2", 2.0)

E_DS, K_DS = 256, 8                   # MOD-DSV3-EXPERTS, MOD-DSV3-ACTEXP (asserted below)
E_Q3, K_Q3 = 128, 8                   # MOD-Q3MOE-EXPERTS, MOD-Q3MOE-ACTEXP
N_MOE_DS = 58                         # MOD-DSV3-LAYERS − MOD-DSV3-DENSE
GPUS = 8                              # DER-CH06-R1DEVP-H200SXM
CTX_L8B_Q3 = 2048                     # example context, as in Chapter 3
REDUNDANT = 32                        # SYS-DS-DEC-LAYOUT: 32 redundant routed experts
DEC_NODES = 18                        # SYS-DS-DEC-LAYOUT: 18-node decode unit
GPUS_PER_NODE = 8                     # SYS-DS-DEC-NODE: "H800 node" of 8 GPUs (Day 6 text)
ROUTED_PER_GPU_DEC = 2                # SYS-DS-DEC-LAYOUT: 2 routed experts per GPU


def _sheet_value(id_):
    for line in open(NUMBERS, encoding="utf-8"):
        if line.startswith(f"| {id_} |"):
            cell = line.split("|")[2].strip()
            return float(re.sub(r"[^\d.]", "", cell))
    raise KeyError(id_)


def ch11_check_sheet():
    """Local copies of sheet rows equal the numbers.md Value cells."""
    for k, v in SHEET.items():
        assert _sheet_value(k) == v, (k, v)
    assert int(I("MOD-DSV3-EXPERTS")) == E_DS and int(I("MOD-DSV3-ACTEXP")) == K_DS
    assert int(I("MOD-Q3MOE-EXPERTS")) == E_Q3 and int(I("MOD-Q3MOE-ACTEXP")) == K_Q3
    assert int(I("MOD-DSV3-LAYERS")) - int(I("MOD-DSV3-DENSE")) == N_MOE_DS
    return len(SHEET)


# ---------------------------------------------------------------- the byte model
def coverage(b, k, e):
    return 1 - (1 - k / e) ** b


def ds_always_gb():
    """DER-CH11-ALW-DSV3-GB: always-read bytes per step, FP8 checkpoint, LM head and routers BF16."""
    extra = rc._emb("DSV3") + N_MOE_DS * E_DS * int(I("MOD-DSV3-HIDDEN"))   # second byte of BF16 tensors
    return (rc.der_palw_dsv3() + extra) / GB


def ds_routed_gb():
    """DER-CH11-ROUT-DSV3-GB: all routed experts at FP8."""
    return rc.der_prout_dsv3_tot() / GB


def ds_bytes(b):
    return ds_always_gb() + coverage(b, K_DS, E_DS) * ds_routed_gb()


def q3_always_gb():
    return rc.der_palw_q3moe() * rc.BF16 / GB


def q3_routed_gb():
    return rc.der_prout_q3moe_tot() * rc.BF16 / GB


def q3_bytes(b):
    return q3_always_gb() + coverage(b, K_Q3, E_Q3) * q3_routed_gb()


def ds_kvseq_gb():
    """DER-CH11-KVSEQ-DSV3: MLA cache of one sequence at DeepSeek's mean KV length."""
    return I("SYS-DS-KVLEN") * rc.der_kv_dsv3() / GB


def pool_bw():
    """DER-CH11-BW-8H200: eight H200s as one pool (TB/s)."""
    return GPUS * I("HW-H200SXM-BW")


def mla_gflop_per_seq(positions=1):
    """Absorbed-MLA attention FLOPs (GFLOP) of one sequence at SYS-DS-KVLEN tokens of context, for
    `positions` query positions: L · heads · (2 (d_c + d_rope) + 2 d_c) per cached token (Chapter 8)."""
    nh, dc, dr = I("MOD-DSV3-HEADS"), I("MOD-DSV3-KVLORA"), I("MOD-DSV3-QKROPE")
    per_tok = I("MOD-DSV3-LAYERS") * nh * (2 * (dc + dr) + 2 * dc)
    return positions * per_tok * I("SYS-DS-KVLEN") / 1e9


def attn_ms(seqs, gpus, positions=1, with_compute=True):
    """MLA attention kernel time (ms) for `seqs` sequences spread over `gpus` H200s:
    max(KV bytes / bandwidth, FLOPs / dense BF16 peak), per GPU."""
    mem = seqs * ds_kvseq_gb() / (gpus * I("HW-H200SXM-BW"))
    comp = seqs * mla_gflop_per_seq(positions) / (gpus * I("HW-H200SXM-BF16")) if with_compute else 0.0
    return max(mem, comp)


def ds_step_ms(b, with_kv=True, positions=1):
    """Pooled eight-H200 step (ms), sum rule: weight read over the pool + the MLA attention kernel."""
    w = ds_bytes(positions * b) / pool_bw()
    return w + (attn_ms(b, GPUS, positions) if with_kv else 0.0)


def ds_intensity(b):
    return 2 * rc.der_pact_dsv3() * b / (ds_bytes(b) * GB)


# ---------------------------------------------------------------- checks
def ch11_byte_model_dsv3():
    """Worked numbers box and Figure 11.3. DER-CH11-ALW-DSV3-GB (17.2), DER-CH11-ROUT-DSV3-GB (653.9),
    DER-CH11-COV-DSV3-B1 (3.1%), -B16 (39.8%), -B64 (86.9%), -B256 (99.97%),
    DER-CH11-BYTES-DSV3-B1 (37.7 GB, = DER-CH03-WREAD-DSV3-FP8), -B16 (277.7), -B64 (585.4), -B256 (670.9),
    DER-CH11-BYTES-PER-TOK-B64 (9.1 GB per token)."""
    assert round(ds_always_gb(), 1) == 17.2 and round(ds_routed_gb(), 1) == 653.9
    cov = {b: coverage(b, K_DS, E_DS) * 100 for b in (1, 16, 64, 256)}
    assert round(cov[1], 1) == 3.1 and round(cov[16], 1) == 39.8 and round(cov[64], 1) == 86.9
    assert round(cov[256], 2) == 99.97
    by = {b: ds_bytes(b) for b in (1, 16, 64, 256)}
    assert round(by[1], 2) == 37.66 and round(by[16], 1) == 277.7
    assert round(by[64], 1) == 585.4 and round(by[256], 1) == 670.9
    assert round(by[64] / 64, 1) == 9.1
    # bytes at B = 1 equal Chapter 3's per-token read
    w3 = (rc.der_pact_dsv3() + rc._emb("DSV3") + N_MOE_DS * E_DS * int(I("MOD-DSV3-HIDDEN"))) / GB
    assert abs(by[1] - w3) < 1e-9
    return by[64]


def ch11_intensity():
    """DER-CH11-I-DSV3-B64 (8.0 FLOP/byte) against DER-CH03-I-B64-FP8 (128) for a dense FP8 model;
    DER-CH11-I-DSV3-B1024 (112). FLOPs = 2 · DER-PACT-DSV3 · B; bytes from the byte model."""
    i64 = ds_intensity(64)
    assert round(i64, 1) == 8.0 and 2 * 64 / rc.FP8 == 128
    assert round(ds_intensity(1024)) == 112
    assert round(128 / i64) == 16
    return i64


def ch11_b90():
    """Figure 11.2. DER-CH11-B90-DSV3 (73) and DER-CH11-B90-Q3 (36): batch where coverage reaches 90%."""
    b_ds = math.log(0.1) / math.log(1 - K_DS / E_DS)
    b_q3 = math.log(0.1) / math.log(1 - K_Q3 / E_Q3)
    assert math.ceil(b_ds) == 73 and math.ceil(b_q3) == 36
    return b_ds


def ch11_qwen_bytes():
    """Worked numbers box. DER-CH11-ALW-Q3-GB (2.46 GB), DER-CH11-ROUT-Q3-GB (58.0 GB),
    DER-CH11-COV-Q3-B32 (87.3%), DER-CH11-BYTES-Q3-B32 (53.1 GB); B = 1 gives 6.08 GB
    (= DER-CH03-WREAD-Q3MOE-BF16)."""
    assert round(q3_always_gb(), 2) == 2.46 and round(q3_routed_gb(), 1) == 58.0
    assert round(coverage(32, K_Q3, E_Q3) * 100, 1) == 87.3
    assert round(q3_bytes(32), 1) == 53.1 and round(q3_bytes(1), 2) == 6.08
    return q3_bytes(32)


def ch11_hook_qwen_vs_llama():
    """Introduction hook: Qwen3-30B-A3B BF16 against Llama-3.1-8B BF16 on one H100, 2,048 tokens.
    DER-CH11-KVROOM-H100-Q3 (6.94 GB), DER-CH11-KVSEQ-Q3-2K (201 MB), DER-CH11-SEQ-2K-H100-Q3 (34),
    DER-CH11-COV-Q3-B34 (88.9%), DER-CH11-STEP-Q3-B34 (18.2 ms), DER-CH11-RATE-Q3-B34 (55 per request),
    DER-CH11-AGG-Q3-B34 (1,873 per GPU), DER-CH11-HOOK-RATIO (5.2x against DER-CH03-AGG-B193-S2K)."""
    room = rc._usable("HW-H100SXM-HBM") - rc.der_par_q3moe() * rc.BF16 / GB
    seq = CTX_L8B_Q3 * rc.der_kv_q3moe() / GB
    n = math.floor(room / seq)
    step = (q3_bytes(n) + n * seq) / I("HW-H100SXM-BW")
    rate, agg = 1e3 / step, n * 1e3 / step
    assert round(room, 2) == 6.94 and round(seq * 1e3) == 201 and n == 34
    assert round(coverage(n, K_Q3, E_Q3) * 100, 1) == 88.9
    assert round(step, 1) == 18.2 and round(rate) == 55 and round(agg) == 1873
    ratio = 9676 / agg                                                     # DER-CH03-AGG-B193-S2K
    assert round(ratio, 1) == 5.2
    assert round(rc.der_wread_l8b_bf16() / q3_bytes(1), 1) == 2.5          # bytes per token at B = 1
    return agg


def ch11_problem_8h200():
    """The problem and What it's worth: DeepSeek-R1 FP8 on eight H200s, KV at 4,989 tokens.
    DER-CH11-BW-8H200 (38.4 TB/s), DER-CH11-KVSEQ-DSV3 (351 MB), DER-CH11-STEP-DSV3-B1 (0.99 ms),
    DER-CH11-STEP-DSV3-B64 (15.9 ms), DER-CH11-BMAX-INT (54), DER-CH11-STEP-INT (15.0 ms),
    DER-CH11-RATE-INT (67 per request), DER-CH11-AGG-INT-GPU (450 per GPU),
    DER-CH11-SEQ-KV-8H200 (770), DER-CH11-STEP-SRV (25.7 ms), DER-CH11-RATE-SRV (39 per request),
    DER-CH11-AGG-SRV-GPU (3,742 per GPU), DER-CH11-NAIVE-STEP-770 (9.2 ms: active weights plus the MLA
    attention kernel of 770 sequences; 8.0 ms counting bytes only),
    DER-CH11-SRV-INT-RATIO (8.3x)."""
    assert pool_bw() == 38.4 and round(ds_kvseq_gb() * 1e3) == 351
    assert round(ds_step_ms(1), 2) == 0.99 and round(ds_step_ms(64), 1) == 15.9
    bmax = max(b for b in range(1, 2000) if ds_step_ms(b) <= I("SLO-R1-INT-TPOT"))
    t_int = ds_step_ms(bmax)
    assert bmax == 54 and round(t_int, 1) == 15.0
    rate_int, agg_int = 1e3 / t_int, bmax * 1e3 / t_int / GPUS
    assert round(rate_int) == 67 and round(agg_int) == 450
    kvroom = GPUS * rc._usable("HW-H200SXM-HBM") - rc.der_ckpt_dsv3()
    assert round(kvroom, 1) == 270.2                                       # DER-CH06-R1KVP-H200SXM
    nseq = math.floor(kvroom / ds_kvseq_gb())
    t_srv = ds_step_ms(nseq)
    rate_srv, agg_srv = 1e3 / t_srv, nseq * 1e3 / t_srv / GPUS
    assert nseq == 770 and round(t_srv, 1) == 25.7 and round(rate_srv) == 39 and round(agg_srv) == 3742
    assert t_srv < I("SLO-R1-SRV-TPOT")
    naive = ds_bytes(1) / pool_bw() + attn_ms(nseq, GPUS)
    assert round(naive, 1) == 9.2 and naive < I("SLO-R1-INT-TPOT")
    assert round((ds_bytes(1) + nseq * ds_kvseq_gb()) / pool_bw(), 1) == 8.0       # bytes only
    assert round(agg_srv / agg_int, 1) == 8.3
    return agg_srv


def ch11_worth_cost():
    """What it's worth: cost per million output tokens at $2 per GPU-hour (CONV-GPU-PRICE-2).
    DER-CH11-COST-INT ($1.23), DER-CH11-COST-SRV ($0.15). Floors, so real costs are higher."""
    agg_int = 54 * 1e3 / ds_step_ms(54) / GPUS
    agg_srv = 770 * 1e3 / ds_step_ms(770) / GPUS
    c_int = I("CONV-GPU-PRICE-2") / (agg_int * 3600) * 1e6
    c_srv = I("CONV-GPU-PRICE-2") / (agg_srv * 3600) * 1e6
    assert round(c_int, 2) == 1.23 and round(c_srv, 2) == 0.15
    return c_int


def ch11_mlperf_interactive():
    """The problem. DER-CH11-MLP60-R1-INT-GPU: 250,634 tokens/s over 72 GPUs = 3,481 tokens/s per GPU
    (derived; not an official MLPerf metric; result 6.0-0078)."""
    v = I("BEN-MLP60-R1-288-INT") / 72
    assert round(v) == 3481
    return v


# ---------------------------------------------------------------- load imbalance (Core law)
def _binom_pmf(x, n, p):
    return math.exp(math.lgamma(n + 1) - math.lgamma(x + 1) - math.lgamma(n - x + 1)
                    + x * math.log(p) + (n - x) * math.log(1 - p))


def expected_max(count, n, p):
    """Expected maximum of `count` independent Binomial(n, p) loads (independence approximation;
    a seeded simulation of top-8-of-256 routing gives the same values to within 1%)."""
    acc, s = 0.0, 0.0
    for x in range(n + 1):
        acc += _binom_pmf(x, n, p)
        s += 1 - min(acc, 1.0) ** count
    return s


def ch11_load_imbalance():
    """Core law worked use, B = 256 tokens on DeepSeek-V3 (2,048 routed slots over 256 experts).
    DER-CH11-SLOTS-B256 (2,048), DER-CH11-MAXEXP-B256 (16.9; 2.1x the mean of 8),
    DER-CH11-MAXGPU8-B256 (277 against a mean of 256; 1.08x), DER-CH11-MAXGPU32-B256 (81 against 64; 1.26x)."""
    slots = 256 * K_DS
    m_exp = expected_max(E_DS, 256, K_DS / E_DS)
    m_g8 = expected_max(8, slots, 1 / 8)
    m_g32 = expected_max(32, slots, 1 / 32)
    assert slots == 2048 and slots / E_DS == 8
    assert round(m_exp, 1) == 16.9 and round(m_exp / 8, 1) == 2.1
    assert round(m_g8) == 277 and round(m_g8 / 256, 2) == 1.08
    assert round(m_g32, 1) == 80.8 and round(m_g32 / 64, 2) == 1.26
    return m_exp


# ---------------------------------------------------------------- why many GPUs
def ch11_tokens_per_expert():
    """Spreading experts. On eight H200s at full KV room (770 sequences): DER-CH11-TPE-770 (24 tokens per
    expert per layer per step), DER-CH11-I-EXP-770 (48 FLOP/byte at FP8) against the H200 FP8 ridge
    (DER-CH03-RIDGE-H200-FP8, 412), which needs DER-CH03-BMAX-H200-FP8 (206) tokens per expert, so
    DER-CH11-B-RIDGE-EXP (6,600 sequences per step)."""
    tpe = 770 * K_DS / E_DS
    i_exp = 2 * tpe / rc.FP8
    ridge = I("HW-H200SXM-FP8") / I("HW-H200SXM-BW")
    need = ridge * rc.FP8 / 2
    b_need = need * E_DS / K_DS
    assert round(tpe) == 24 and round(i_exp) == 48 and round(ridge) == 412 and round(need) == 206
    assert round(b_need, -2) == 6600
    return b_need


def ch11_deepseek_decode_unit():
    """Spreading experts, DeepSeek's published decode unit (rough; Little's law on DeepSeek's averages).
    DER-CH11-DS-CONC-NODE (705 sequences per node at 21 tokens/s per request, mid-range of 20–22;
    673–740 over the range), DER-CH11-DS-CONC-UNIT (12,686 over 18 nodes),
    DER-CH11-DS-TPE (352 tokens per routed-expert copy per step, 256 + 32 copies),
    DER-CH11-DS-ROUTED-GPU (5.11 GB of routed weights per GPU at 2 experts per layer),
    DER-CH11-DS-W-GPU (22.3 GB per GPU with a full copy of the always-read weights),
    DER-CH11-W-GPU-8H200 (86.1 GB per GPU when the checkpoint is split over eight)."""
    mid = (SPEED_LO + SPEED_HI) / 2
    node = I("SYS-DS-DEC-NODE") / mid
    lo, hi = I("SYS-DS-DEC-NODE") / SPEED_HI, I("SYS-DS-DEC-NODE") / SPEED_LO
    unit = node * DEC_NODES
    tpe = unit * K_DS / (E_DS + REDUNDANT)
    routed_gpu = N_MOE_DS * ROUTED_PER_GPU_DEC * 3 * int(I("MOD-DSV3-HIDDEN")) * int(I("MOD-DSV3-MOEFFN")) / GB
    w_gpu = routed_gpu + ds_always_gb()
    w_8 = rc.der_ckpt_dsv3() / GPUS
    assert round(node) == 705 and round(lo) == 673 and round(hi) == 740
    assert round(unit) == 12686 and round(tpe) == 352
    assert (E_DS + REDUNDANT) / (DEC_NODES * GPUS_PER_NODE) == ROUTED_PER_GPU_DEC
    assert round(routed_gpu, 2) == 5.11 and round(w_gpu, 1) == 22.3 and round(w_8, 1) == 86.1
    return tpe


def ch11_try_coverage():
    """Try it 'Coverage in your head': Qwen3-30B-A3B at B = 16: 1 − (15/16)^16 = 64.4%;
    bytes 39.8 GB at BF16 (DER-CH11-BYTES-Q3-B16); floor on one H100 11.9 ms against 1.8 ms at B = 1."""
    c = coverage(16, K_Q3, E_Q3)
    assert round(c * 100, 1) == 64.4 and round(q3_bytes(16), 1) == 39.8
    assert round(q3_bytes(16) / I("HW-H100SXM-BW"), 1) == 11.9
    assert round(q3_bytes(1) / I("HW-H100SXM-BW"), 1) == 1.8
    return c


# ---------------------------------------------------------------- exercises
def ch11_exercise1_coverage():
    """Exercise 1 (law: coverage). E = 64, k = 4, B = 32: 1 − (15/16)^32 = 87.3%."""
    c = coverage(32, 4, 64)
    assert round(c * 100, 1) == 87.3
    return c


def ch11_exercise2_qwen_fp8():
    """Exercise 2. Qwen3-30B-A3B at FP8 on one H100, B = 64: coverage 98.4%; bytes = 1.23 + 0.984 · 29.0
    = 29.8 GB; floor 8.9 ms, against 6.08 / 2 = 3.04 GB and 0.91 ms at B = 1. Weight storage 30.5 GB
    (DER-W-Q3MOE-FP8) leaves 37.5 GB of KV room at 15% overhead."""
    c = coverage(64, K_Q3, E_Q3)
    by = (rc.der_palw_q3moe() + c * rc.der_prout_q3moe_tot()) * rc.FP8 / GB
    t = by / I("HW-H100SXM-BW")
    b1 = (rc.der_palw_q3moe() + rc.der_prout_q3moe_act()) * rc.FP8 / GB
    room = rc._usable("HW-H100SXM-HBM") - I("MOD-Q3MOE-PTOTAL") * rc.FP8 / GB
    assert round(c * 100, 1) == 98.4 and round(by, 1) == 29.8 and round(t, 1) == 8.9
    assert round(b1, 2) == 3.04 and round(b1 / I("HW-H100SXM-BW"), 2) == 0.91 and round(room, 1) == 37.5
    return by


def ch11_exercise4_imbalance():
    """Exercise 4 (law: load imbalance). 1,024 routed slots over 128 experts: mean 8; expected busiest
    expert about 16 (2.0x) under the independence approximation."""
    m = expected_max(128, 1024, 1 / 128)
    assert 1024 / 128 == 8 and round(m) == 16 and round(m / 8, 1) == 2.0
    return m


def ch11_exercise5_expert_intensity():
    """Exercise 5. DeepSeek-V3 at B = 256: 8 tokens per expert, intensity 16 FLOP/byte at FP8;
    the H200 FP8 ridge needs 206 tokens per expert, about 6,600 sequences per step."""
    tpe = 256 * K_DS / E_DS
    assert tpe == 8 and 2 * tpe / rc.FP8 == 16
    return tpe


def ch11_extra_rows():
    """Rows added in the text pass.
    DER-CH11-B1-RATIO (2.5: Llama-3.1-8B BF16 bytes per token over Qwen3-30B-A3B's at B = 1),
    DER-CH11-ALW-SHARE-ACT (44%: DER-PALW-DSV3 / DER-PACT-DSV3), DER-CH11-ALW-SHARE-TOT (2.4%: DER-PALW-DSV3 / DER-PAR-DSV3),
    DER-CH11-TOUCHED-B16 (102) and DER-CH11-TOUCHED-B64 (222): expected experts touched, 256 · coverage,
    DER-CH11-COV-Q3-B1 (6.25%), DER-CH11-DENSE-PER-TOK-B64 (10.5 GB: 671 GB / 64),
    DER-CH11-EXPERT-PARAMS (44.04 million: 3 · 7,168 · 2,048),
    DER-CH11-NAIVE-RATE (108 tokens/s per request) and DER-CH11-NAIVE-AGG-GPU (about 10,400 per GPU) for
    770 sequences in the active-only 9.2 ms step (sum rule, MLA attention compute-bound)."""
    assert round(rc.der_wread_l8b_bf16() / q3_bytes(1), 1) == 2.5
    assert round(rc.der_palw_dsv3() / rc.der_pact_dsv3() * 100) == 44
    assert round(rc.der_palw_dsv3() / rc.der_par_dsv3() * 100, 1) == 2.4
    assert round(E_DS * coverage(16, K_DS, E_DS)) == 102 and round(E_DS * coverage(64, K_DS, E_DS)) == 222
    assert K_Q3 / E_Q3 * 100 == 6.25
    assert round(rc.der_w_dsv3_fp8() / 64, 1) == 10.5
    ep = 3 * int(I("MOD-DSV3-HIDDEN")) * int(I("MOD-DSV3-MOEFFN"))
    assert ep == 44_040_192
    naive = ds_bytes(1) / pool_bw() + attn_ms(770, GPUS)
    rate = 1e3 / naive
    agg = 770 * rate / GPUS
    assert round(rate) == 108 and round(agg, -2) == 10400
    return agg


def ch11_prefill_and_code():
    """Prefill paragraph and the code listing.
    DER-CH11-PREFILL-TPE (64 tokens per expert for one 2,048-token prompt), DER-CH11-PREFILL-I (128 FLOP/byte at FP8,
    below DER-CH03-RIDGE-H200-FP8); DER-CH11-CODE-B50 (27: first batch above 50 GB per step, Qwen3-30B-A3B BF16),
    DER-CH11-CODE-GB50 (50.3 GB), DER-CH11-CODE-SHARE (83% of the BF16 weights read per step)."""
    tpe = 2048 * K_DS / E_DS
    assert tpe == 64 and 2 * tpe / rc.FP8 == 128 < I("HW-H200SXM-FP8") / I("HW-H200SXM-BW")
    b = next(b for b in range(1, 200) if q3_bytes(b) > 50)
    share = q3_bytes(b) / (q3_always_gb() + q3_routed_gb())
    assert b == 27 and round(q3_bytes(b), 1) == 50.3 and round(share * 100) == 83
    # the listing's rounded inputs give the same answers
    vals = {B: 2.46 + (1 - (1 - 8 / 128) ** B) * 57.98 for B in (26, 27)}
    assert vals[26] <= 50 < vals[27] and round(vals[27], 1) == 50.3
    return b


# ---------------------------------------------------------------- fix pass: a real layout (DP attention + EP)
def dp_step_ms(b, n, positions=1):
    """DP attention + EP over n H200s, sum rule: every GPU reads its own copy of the always-read weights
    and 1/n of the touched routed experts (memory-bound), then runs MLA attention for its own b/n
    sequences (max of KV read and BF16 math; compute-bound here). Even split, uniform routing."""
    c = coverage(positions * b, K_DS, E_DS)
    w = (ds_always_gb() + c * ds_routed_gb() / n) / I("HW-H200SXM-BW")
    return w + attn_ms(b, n, positions)


def dp_room_gb(n):
    """KV room with DP attention: usable memory minus the checkpoint minus n − 1 extra always-read copies."""
    return n * rc._usable("HW-H200SXM-HBM") - rc.der_ckpt_dsv3() - (n - 1) * ds_always_gb()


def dp_bmax(n, limit):
    return max(b for b in range(1, 20000) if dp_step_ms(b, n) <= limit)


def _cost(per_gpu):
    return I("CONV-GPU-PRICE-2") / (per_gpu * 3600) * 1e6


def ch11_dp_attention():
    """Fix pass (fact-check should-fix 1). The pooled floor (every weight byte read once over 38.4 TB/s) is the
    optimistic bound. Real layouts: under TP8 every GPU keeps the full MLA cache, DER-CH11-SEQ-TP8 (96 sequences);
    under DP attention each GPU reads its own always-read copy.
    Eight H200s, DP attention: DER-CH11-KVROOM-DP8 (149.6 GB), DER-CH11-SEQ-DP8 (426), DER-CH11-STEP-DP8-B54
    (18.1 ms), DER-CH11-STEP-DP8-B770 (28.9 ms, a batch that would not fit), DER-CH11-WSTEP-DP8 (20.6 ms: the
    full-coverage weight read per GPU alone), DER-CH11-BMAX-INT-DP8 (33), DER-CH11-STEP-INT-DP8 (15.0 ms),
    DER-CH11-RATE-INT-DP8 (67), DER-CH11-AGG-INT-DP8 (275 per GPU), DER-CH11-COST-INT-DP8 ($2.02),
    DER-CH11-STEP-SRV-DP8 (25.2 ms), DER-CH11-RATE-SRV-DP8 (40), DER-CH11-AGG-SRV-DP8 (2,115 per GPU),
    DER-CH11-COST-SRV-DP8 ($0.26), DER-CH11-SRV-INT-RATIO-DP8 (7.7x).
    Thirty-two H200s, DP attention: DER-CH11-WSTEP-DP32 (7.8 ms), DER-CH11-BMAX-INT-DP32 (2,672; 3,134 if the
    MLA attention kernel were memory-bound), DER-CH11-AGG-INT-DP32 (5,567 per GPU), DER-CH11-COST-INT-DP32
    ($0.10), DER-CH11-SEQ-DP32 (7,452: KV room does not bind), DER-CH11-USERS-RATIO-32-8 (81x),
    DER-CH11-GPU-RATIO-32-8 (20.2x).
    Reserve (CONV-USABLE-15) on eight H200s: DER-CH11-RESERVE-8H200 (169.2 GB held back, more than the
    149.6 GB KV room); DER-CH11-SEQ-DP8-R10 (587 sequences at a 10% reserve).
    Pooled 32 H200s for comparison: DER-CH11-BMAX-POOL32 (3,971)."""
    lim, srv = I("SLO-R1-INT-TPOT"), I("SLO-R1-SRV-TPOT")
    assert math.floor((GPUS * rc._usable("HW-H200SXM-HBM") - rc.der_ckpt_dsv3()) / GPUS / ds_kvseq_gb()) == 96
    room8 = dp_room_gb(8)
    n8 = math.floor(room8 / ds_kvseq_gb())
    assert round(room8, 1) == 149.6 and n8 == 426
    assert round(dp_step_ms(54, 8), 1) == 18.1 and round(dp_step_ms(770, 8), 1) == 28.9
    w8 = (ds_always_gb() + ds_routed_gb() / 8) / I("HW-H200SXM-BW")
    assert round(w8, 1) == 20.6 and w8 > lim
    b8 = dp_bmax(8, lim)
    t8 = dp_step_ms(b8, 8)
    agg8 = b8 * 1e3 / t8 / 8
    assert b8 == 33 and round(t8, 1) == 15.0 and round(1e3 / t8) == 67 and round(agg8) == 275
    assert round(_cost(agg8), 2) == 2.02
    ts = dp_step_ms(n8, 8)
    aggs = n8 * 1e3 / ts / 8
    assert round(ts, 1) == 25.2 and round(1e3 / ts) == 40 and round(aggs) == 2115 and ts < srv
    assert round(_cost(aggs), 2) == 0.26 and round(aggs / agg8, 1) == 7.7
    w32 = (ds_always_gb() + ds_routed_gb() / 32) / I("HW-H200SXM-BW")
    b32 = dp_bmax(32, lim)
    t32 = dp_step_ms(b32, 32)
    agg32 = b32 * 1e3 / t32 / 32
    n32 = math.floor(dp_room_gb(32) / ds_kvseq_gb())
    assert round(w32, 1) == 7.8 and b32 == 2672 and round(agg32) == 5567 and round(_cost(agg32), 2) == 0.10
    assert n32 == 7452 and n32 > b32
    assert round(b32 / b8) == 81 and round(agg32 / agg8, 1) == 20.2
    pool32 = max(b for b in range(1, 20000)
                 if ds_bytes(b) / (32 * I("HW-H200SXM-BW")) + attn_ms(b, 32) <= lim)
    assert pool32 == 3971
    # memory-bound attention would give the old 3,134; the MLA kernel is compute-bound on an H200
    assert max(b for b in range(1, 20000) if (ds_always_gb() + coverage(b, K_DS, E_DS) * ds_routed_gb() / 32
               + b / 32 * ds_kvseq_gb()) / I("HW-H200SXM-BW") <= lim) == 3134
    ridge_bf16 = I("HW-H200SXM-BF16") / I("HW-H200SXM-BW")
    assert round(ridge_bf16) == 206 and 241 < mla_gflop_per_seq() * 1e9 / (I("SYS-DS-KVLEN") * 61 * 1152)
    assert round(attn_ms(1, 1) / attn_ms(1, 1, with_compute=False), 2) == 1.17
    reserve = GPUS * I("HW-H200SXM-HBM") * 0.15
    room10 = GPUS * I("HW-H200SXM-HBM") * 0.90 - rc.der_ckpt_dsv3() - (GPUS - 1) * ds_always_gb()
    assert round(reserve, 1) == 169.2 and reserve > room8 and math.floor(room10 / ds_kvseq_gb()) == 587
    return agg32


def ch11_tokens_per_expert_fix():
    """Figure 11.4 and 'Spreading experts' after the fix pass: tokens per routed expert per step.
    DER-CH11-TPE-DP8-INT (1.0: 33 users on eight H200s), DER-CH11-TPE-DP8-SRV (13: 426 users),
    DER-CH11-I-EXP-DP8-SRV (27 FLOP/byte at FP8), DER-CH11-TPE-DP32-INT (84: 2,672 users on 32 H200s),
    DER-CH11-DS-TPE (352), against DER-CH03-BMAX-H200-FP8 (206) for the H200 FP8 ridge."""
    t8i, t8s, t32 = 33 * K_DS / E_DS, 426 * K_DS / E_DS, 2672 * K_DS / E_DS
    assert round(t8i, 1) == 1.0 and round(t8s) == 13 and round(2 * t8s / rc.FP8) == 27 and round(t32) == 84
    return t32


def ch11_busiest_estimate():
    """Core law rule of thumb: busiest ≈ mean + sqrt(2 · mean · ln E). DER-CH11-BUSIEST-EST (17.4 for a mean
    of 8 over 256 experts; exact expected maximum 16.9) and DER-CH11-EX4-EST (16.8 for 128 experts; exact 16.2).
    Also the coverage shortcut: at B = E/k coverage ≈ 1 − 1/e = 63% (DER-CH11-COV-EK, exact 64.4% at E/k = 16)."""
    est = 8 + math.sqrt(2 * 8 * math.log(E_DS))
    est4 = 8 + math.sqrt(2 * 8 * math.log(128))
    assert round(est, 1) == 17.4 and round(est4, 1) == 16.8
    assert est > expected_max(E_DS, 256, K_DS / E_DS) and est4 > expected_max(128, 1024, 1 / 128)
    assert round((1 - 1 / math.e) * 100) == 63
    return est


def ch11_dp32_and_measured():
    """DER-CH11-STEP-INT-DP32 (15.0 ms at 2,672 users), DER-CH11-RATE-INT-DP32 (67 per request);
    DER-CH11-DS-PERGPU (1,850 output tokens/s per H800: SYS-DS-DEC-NODE / 8, a measured daily average);
    DER-CH11-MLP60-R1-INT-GPU (3,481) sits between the eight- and 32-H200 interactive floors (275 and 5,567)."""
    t = dp_step_ms(2672, 32)
    assert round(t, 1) == 15.0 and t <= I("SLO-R1-INT-TPOT") and round(1e3 / t) == 67
    per = I("SYS-DS-DEC-NODE") / GPUS_PER_NODE
    assert per == 1850
    assert 275 < I("BEN-MLP60-R1-288-INT") / 72 < 5567
    return per


# ---------------------------------------------------------------- S8 fix pass (7 Dec 2026): M8 anchor, x2, S9
# Proposed sheet row (closing comment block of the chapter; second-reader check pending):
#   BEN-MLP61-R1-INT-SYS-BEST 260,098 tokens/s (system), MLPerf v6.1 closed, available, deepseek-r1 Interactive,
#   Azure GB300 NVL72, 72 GPUs (summary.json). Local copy until it reaches numbers.md.
rc.INPUTS.setdefault("BEN-MLP61-R1-INT-SYS-BEST", 260098)
MLP61_INT_GPUS = 72


def ch11_floor_vs_deepseek():
    """M8 (S8 triage). The best floor in Table 11.3 against the one production anchor, DeepSeek's decode.
    DER-CH11-FLOOR-DS-RATIO (3.0x): DER-CH11-AGG-INT-DP32 (5,567 per H200) / DER-CH11-DS-PERGPU (1,850 per H800).
    DER-CH11-FLOOR-DS-RATIO-BW (2.1x): the same after scaling the floor to an H800's bandwidth, taken as the
    H100 SXM's 3.35 TB/s (HW-H100SXM-BW; no NVIDIA datasheet for the H800 SXM is in the sheet):
    5,567 · 3.35 / 4.8 / 1,850. DER-CH11-BW-SCALE (1.43x): HW-H200SXM-BW / HW-H100SXM-BW.
    DER-CH11-DS-TPOT (45-50 ms): 1,000 / SYS-DS-SPEED (20-22 tokens/s per request).
    DER-CH11-LAT-SHARE (about a third: 0.30-0.33): 15 ms floor step / 45-50 ms."""
    agg32 = 2672 * 1e3 / dp_step_ms(2672, 32) / 32
    per = I("SYS-DS-DEC-NODE") / GPUS_PER_NODE
    r = agg32 / per
    scale = I("HW-H200SXM-BW") / I("HW-H100SXM-BW")
    r_bw = r / scale
    assert round(agg32) == 5567 and per == 1850
    assert round(r, 1) == 3.0 and round(scale, 2) == 1.43 and round(r_bw, 1) == 2.1
    t_lo, t_hi = 1e3 / SPEED_HI, 1e3 / SPEED_LO
    assert round(t_lo) == 45 and round(t_hi) == 50
    s_lo, s_hi = I("SLO-R1-INT-TPOT") / t_hi, I("SLO-R1-INT-TPOT") / t_lo
    assert round(s_lo, 2) == 0.30 and round(s_hi, 2) == 0.33
    return r


def ch11_fp8_hook():
    """x2 (S8 triage): the Introduction's comparison with both models in FP8 weights (BF16 KV), one H100,
    2,048 tokens, sum rule. DER-CH11-SEQ-2K-H100-Q3-FP8 (186 users: 37.5 GB room / 201 MB),
    DER-CH11-AGG-Q3-FP8 (9,208 tokens/s per GPU at a 20.2 ms step), DER-CH11-SEQ-2K-H100-L8B-FP8 (223 users:
    60.0 GB room / 268 MB), DER-CH11-AGG-L8B-FP8 (11,089 tokens/s per GPU at a 20.1 ms step: weight matmuls
    memory-bound, 2.24 ms against 1.69 ms of FP8 math), DER-CH11-HOOK-RATIO-FP8 (1.2x, against 5.2x in BF16)."""
    room_q = rc._usable("HW-H100SXM-HBM") - rc.der_par_q3moe() * rc.FP8 / GB
    seq_q = CTX_L8B_Q3 * rc.der_kv_q3moe() / GB
    n_q = math.floor(room_q / seq_q)
    w_q = (rc.der_palw_q3moe() + coverage(n_q, K_Q3, E_Q3) * rc.der_prout_q3moe_tot()) * rc.FP8 / GB
    step_q = (w_q + n_q * seq_q) / I("HW-H100SXM-BW")
    agg_q = n_q * 1e3 / step_q
    room_l = rc._usable("HW-H100SXM-HBM") - rc.der_par_l8b() * rc.FP8 / GB
    seq_l = CTX_L8B_Q3 * rc.der_kv_l8b() / GB
    n_l = math.floor(room_l / seq_l)
    mm_mem = rc.der_pmm_l8b() * rc.FP8 / GB / I("HW-H100SXM-BW")
    mm_cmp = 2 * rc.der_pmm_l8b() * n_l / (I("HW-H100SXM-FP8") * 1e12) * 1e3
    step_l = max(mm_mem, mm_cmp) + n_l * seq_l / I("HW-H100SXM-BW")
    agg_l = n_l * 1e3 / step_l
    assert round(room_q, 1) == 37.5 and n_q == 186 and round(step_q, 1) == 20.2 and round(agg_q) == 9208
    assert round(room_l, 1) == 60.0 and n_l == 223 and mm_mem > mm_cmp
    assert round(step_l, 1) == 20.1 and round(agg_l) == 11089
    assert round(agg_l / agg_q, 1) == 1.2
    return agg_l / agg_q


def ch11_mlperf61_interactive():
    """S9: the latest round. DER-CH11-MLP61-R1-INT-GPU (3,612 tokens/s per GPU): BEN-MLP61-R1-INT-SYS-BEST
    (260,098, Azure GB300 NVL72, closed, available) / 72 GPUs. Not an official MLPerf metric (system result
    divided by accelerator count). v6.1 has no H200 or H100 deepseek-r1 Interactive row."""
    v = I("BEN-MLP61-R1-INT-SYS-BEST") / MLP61_INT_GPUS
    assert round(v) == 3612
    return v


def ch11_book_rules_edit():
    """Book-rules edit, 17 Dec 2026.
    DER-CH11-ROUTER-PARAMS: DeepSeek-V3 router per MoE layer, 7,168 x 256 = 1,835,008 (1.8 million).
    DER-CH11-B90-DSV4PRO: batch where DeepSeek-V4-Pro's coverage (6 of 384) passes 90%: 147 (ceiling, as DER-CH11-B90-DSV3).
    DER-CH11-MLP61-R1-INT-VR-GPU: 652,750 / 72 = 9,066 tokens/s per GPU (preview; about 9,100).
    DER-CH11-MLP61-VR-GB300: 652,750 / 260,098 = 2.51 (best preview against best available)."""
    router = I("MOD-DSV3-HIDDEN") * I("MOD-DSV3-EXPERTS") if "MOD-DSV3-HIDDEN" in rc.INPUTS else 7168 * 256
    b90 = math.log(0.1) / math.log(1 - 6 / 384)
    vr = _sheet_value("BEN-MLP61-R1-INT-SYS-VR")
    best = _sheet_value("BEN-MLP61-R1-INT-SYS-BEST")
    assert router == 1_835_008 and round(router / 1e6, 1) == 1.8
    assert math.ceil(b90) == 147
    assert round(vr / 72, -2) == 9100 and round(vr / best, 1) == 2.5
    return router
