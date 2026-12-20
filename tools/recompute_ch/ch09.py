"""Chapter 9. Batching and scheduling.

One asserting function per group of DER-CH09-* rows in sources/derived/ch09.md.
Every Worked numbers value, Try it and exercise answer, and plotted figure value
comes from here (figures/src/ch09_figs.py imports this module).

Inputs:
- rc.I(...) for rows recompute.INPUTS carries;
- sheet(ID) for verified numbers.md rows that INPUTS does not carry;
- PROPOSED for the new HW/PAP/BEN/SYS rows this chapter proposes (closing comment
  block of the chapter, tagged "proposed:"). They await the second-reader check;
  a value change there must be made here too.
Values the chapter labels "illustrative" or "example input" sit in ILLUSTRATIVE.
"""
import math
import os
import re

import recompute as rc

GB = 1e9
_NUMBERS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "sources", "numbers.md")


def sheet(id_: str):
    """Value cell of a numbers.md row (float, or (lo, hi) for a range)."""
    for line in open(_NUMBERS, encoding="utf-8"):
        if line.startswith(f"| {id_} |"):
            cell = line.split("|")[2].strip().lstrip("~<").replace(",", "")
            parts = re.split(r"\s*[–-]\s*", cell)
            vals = [float(p) for p in parts]
            return vals[0] if len(vals) == 1 else tuple(vals)
    raise KeyError(id_)


# Chapter 9 rows, verified by the second reader on 6 Dec 2026 (numbers.md, Part II additions).
# Kept here because recompute.INPUTS does not carry them; a sheet change must be mirrored.
PROPOSED = {
    # vLLM blog, 5 Sep 2024: Llama 3 8B on 1 H100, v0.5.3 profile
    "BEN-VLLM053-SCHED-SHARE": 29.0,     # % of time in scheduling
    "BEN-VLLM053-GPU-SHARE": 38.0,       # % of time in GPU execution
    # Hazy Research megakernel blog, 27 May 2025: Llama-3.2-1B, batch 1, H100
    "BEN-HAZY-MK-BW-H100": 78.0,         # % of memory bandwidth, megakernel (Llama-3.2-1B)
    "BEN-HAZY-BASE-BW-H100": 50.0,       # % at most, vLLM and SGLang (with CUDA graphs)
    # Chen 2026 (arXiv 2605.30571): batch-1 BF16 eager PyTorch decode on H100 SXM, ctx 2,048
    "PAP-MBNBL-L8B-H100-STEP": 16.13,    # ms, Llama-3.1-8B observed
    "PAP-MBNBL-L8B-H100-FLOOR": 4.88,    # ms, (weights + KV) / peak bandwidth
    "PAP-MBNBL-Q7B-EAGER": 14.83,        # ms, Qwen-2.5-7B eager (N = 10 sessions)
    "PAP-MBNBL-Q7B-GRAPH": 11.78,        # ms, same with CUDA graphs
    "PAP-MBNBL-KPL": 10,                 # about 10 kernel launches per decoder layer
    # Foundry (arXiv 2604.06664): vLLM initialization with CUDA graphs on H200
    "PAP-FOUNDRY-L8B-INIT": 28.0,        # s, Llama3-8B
    "PAP-FOUNDRY-Q235-INIT": 650.0,      # s (about 10 minutes), Qwen3-235B-A22B EP8
    # XGrammar (arXiv 2411.15100), MLSys 2025
    "PAP-XGR-MASK-JSON": 40.0,           # µs per token (under), JSON Schema, desktop CPU
    "PAP-XGR-SGL-OUTLINES": 44.2,        # ms TPOT, SGLang + Outlines, Llama-3.1-8B, JSON Schema
    "PAP-XGR-SGL-XGR": 6.8,              # ms TPOT, SGLang + XGrammar
    "PAP-XGR-MLC-B1-OFF": 6.2,           # ms TPOT, MLC-LLM batch 1, without XGrammar
    "PAP-XGR-MLC-B1-ON": 6.3,            # ms TPOT, with XGrammar
    # vLLM v0.23.0 source (vllm/engine/arg_utils.py, vllm/config/compilation.py), H100, API server
    "SYS-VLLM0230-BUDGET-H100": 8192,    # max_num_batched_tokens default (>= 70 GiB GPU, server)
    "SYS-VLLM0230-MAXSEQS-H100": 1024,   # max_num_seqs default
    "SYS-VLLM0230-CAPMAX": 512,          # cap on the largest captured CUDA graph batch
    # vLLM v0.34.0 tag (the pinned version), read 7 Dec 2026 from GitHub: proposed rows, closing block of
    # Chapter 9. vllm/engine/arg_utils.py get_batch_defaults (H100/H200 branch, API server) and
    # vllm/config/vllm.py (default_max_graph_size 512 off SM100; min(max_num_seqs · 2, 512)).
    "SYS-VLLM0340-BUDGET-H100": 8192,    # max_num_batched_tokens default, OPENAI_API_SERVER, >= 70 GiB, not A100
    "SYS-VLLM0340-MAXSEQS-H100": 1024,   # max_num_seqs default, same branch
    "SYS-VLLM0340-CAPMAX": 512,          # default_max_graph_size when not SM100 (1,024 on SM100)
    # MLPerf Inference v5.1 datacenter closed, llama3.1-8b Interactive, 8 x H200-SXM-141GB, fp8:
    # proposed rows (summary_results.json), closing block of Chapter 9.
    "BEN-MLP51-L8B-H200-0049-INT-SYS": 53475.2,   # tokens/s (system), result 5.1-0049
    "BEN-MLP51-L8B-H200-0079-INT-SYS": 54117.6,   # tokens/s (system), result 5.1-0079
}

# Teaching inputs the chapter labels illustrative or "example input".
ILLUSTRATIVE = {
    "mu": 10.0,                 # req/s, one replica (Core law box), as the OUTLINE specifies
    "lams": (5.0, 8.0, 9.0, 9.5),
    "slo_s": 1.0,               # target: 90% of requests within 1 s
    "load_rps": 100.0,          # example load for "What it's worth"
    "try_budget": 2048, "try_decodes": 64, "try_prompt": 6000,
    "ex_budget": 4096, "ex_decodes": 96,
    "long_prompt": 8192,        # Figure 9.2 and the budget check
    "chunk": 512,               # example chunk size for Figure 9.2 (prompt tokens per step)
}

I = rc.I


def P(k):
    return PROPOSED[k]


def _pmm_l8b():
    return sheet("DER-PMM-L8B")


def _bw():
    return I("HW-H100SXM-BW") * 1e12


def _f_bf16():
    return I("HW-H100SXM-BF16") * 1e12


def _step_b193():
    """Chapter 3's floor at B = 193, S = 2,048 (DER-CH03-STEP-B193-S2K), rebuilt from inputs."""
    pmm = _pmm_l8b()
    kv_tok = 2 * I("MOD-L8B-LAYERS") * I("MOD-L8B-KVHEADS") * I("MOD-L8B-HEADDIM") * 2
    by = pmm * 2 + 193 * 2048 * kv_tok
    return by / _bw()


def _t_tok():
    """Matmul time per token at dense BF16 peak (DER-CH03-PREFILL-PERTOK, 15.17 µs)."""
    return 2 * _pmm_l8b() / _f_bf16()


# ---------------------------------------------------------------------------
# The token budget that costs nothing (Worked numbers box) and Figure 9.2
# ---------------------------------------------------------------------------
def _kv_b193():
    """KV reads of the 193-user step (ms): 193 × 2,048 × 128 KiB / 3.35 TB/s = 15.47 ms."""
    kv_tok = 2 * I("MOD-L8B-LAYERS") * I("MOD-L8B-KVHEADS") * I("MOD-L8B-HEADDIM") * 2
    return 193 * 2048 * kv_tok / _bw()


def _w_read():
    """Weight reads of one step (s): 15.01 GB / 3.35 TB/s = 4.48 ms."""
    return _pmm_l8b() * 2 / _bw()


def step_sum(n_tok):
    """Step (s) with the 193 decodes plus prompt tokens, n_tok tokens in all, by the frozen rule
    (NOTATION, 6 Dec 2026): weight-matmul kernel max(n_tok · 15.17 µs, 4.48 ms) PLUS the KV reads."""
    return max(n_tok * _t_tok(), _w_read()) + _kv_b193()


def _ch09_free_budget():
    """Sum rule (step = weight-matmul kernel + KV-read kernel).
    DER-CH09-STEP-TOK (295: tokens per step at the weight-matmul ridge, 4.48 ms / 15.17 µs),
    DER-CH09-FREE-PREFILL (295 − 193 = 102 prompt tokens ride free),
    DER-CH09-FREE-OVL (1,121: the perfect-overlap floor, 19.95 ms / 15.17 µs − 193; never reached by
    kernels that run in turn), DER-CH09-CHUNK-MAX (765 prompt tokens per step before the step reaches
    the 30 ms TPOT: (30 − 15.47) ms / 15.17 µs − 193), DER-CH09-UNCHUNKED-MS (193 decodes plus a whole
    8,192-token prompt in one step: 127.2 ms of matmuls + 15.5 ms of KV reads = 143 ms),
    DER-CH09-BUDGET8K-MS (a step at the 8,192-token default budget, decodes included: 124.3 + 15.5 =
    140 ms), DER-CH09-BUDGET8K-RATIO (4.7x the 30 ms interactive TPOT limit)."""
    step, tt = _step_b193(), _t_tok()
    assert abs(step * 1e3 - 19.95) < 0.01, step
    assert abs(tt * 1e6 - 15.17) < 0.01, tt
    assert abs(step_sum(193) - step) < 1e-12                       # both rules agree below the ridge
    ridge = _w_read() / tt
    free = ridge - 193
    free_ovl = step / tt - 193
    cmax = (I("SLO-L8B-INT-TPOT") / 1e3 - _kv_b193()) / tt - 193
    t_unch = step_sum(193 + ILLUSTRATIVE["long_prompt"])
    t8k = step_sum(P("SYS-VLLM0340-BUDGET-H100"))
    assert P("SYS-VLLM0340-BUDGET-H100") == P("SYS-VLLM0230-BUDGET-H100")      # unchanged since v0.23.0
    ratio = t8k * 1e3 / I("SLO-L8B-INT-TPOT")
    assert int(ridge) == 295 and int(free) == 102 and int(free_ovl) == 1121, (ridge, free, free_ovl)
    assert int(cmax) == 765 and step_sum(193 + 765) * 1e3 <= 30 < step_sum(193 + 766) * 1e3
    assert round(t_unch * 1e3) == 143 and round(t8k * 1e3) == 140 and round(ratio, 1) == 4.7, (t_unch, t8k, ratio)
    assert round((193 + ILLUSTRATIVE["long_prompt"]) * tt * 1e3) == 127            # matmuls alone
    return dict(step_ms=step * 1e3, ridge=ridge, free=free, free_ovl=free_ovl, cmax=cmax,
                t8k_ms=t8k * 1e3, ratio=ratio, unch_ms=t_unch * 1e3)


def _ch09_chunk_steps():
    """Figure 9.2. DER-CH09-CHUNK512-STEP (26.2 ms: 193 decodes plus a 512-token chunk, example input),
    DER-CH09-CHUNK-STEPS (16 steps for an 8,192-token prompt), DER-CH09-CHUNK-TTFT-MS (16 × 26.16 ms
    = 419 ms, "about 420 ms", to the new prompt's first token, queueing excluded), and the free-token
    pace: DER-CH09-FREE-STEPS (81 steps at 102 tokens each) and DER-CH09-FREE-TTFT-S (1.6 s, over the
    500 ms TTFT limit)."""
    c = ILLUSTRATIVE["chunk"]
    t512 = step_sum(193 + c) * 1e3
    steps = math.ceil(ILLUSTRATIVE["long_prompt"] / c)
    ttft = steps * t512
    v = _ch09_free_budget()
    fsteps = math.ceil(ILLUSTRATIVE["long_prompt"] / int(v["free"]))
    fttft = fsteps * v["step_ms"] / 1e3
    assert round(t512, 1) == 26.2 and t512 < I("SLO-L8B-INT-TPOT") and steps == 16
    assert round(ttft) == 419 and ttft < sheet("SLO-L8B-INT-TTFT")
    assert fsteps == 81 and round(fttft, 1) == 1.6 and fttft * 1e3 > sheet("SLO-L8B-INT-TTFT")
    return dict(t512=t512, steps=steps, ttft=ttft, fsteps=fsteps, fttft=fttft)


def _ch09_mlperf_shape():
    """Prefill balance at MLPerf's Llama-3.1-8B shape (2,048 prompt tokens, 128 output tokens):
    each user needs DER-CH09-MLP-PROMPT-RATIO (16) prompt tokens per output token, so a steady batch
    of B users carries 16·B prompt tokens per step. Sum rule: max(16·B · 14.11 µs + B · 15.17 µs, 4.48 ms)
    (prompt tokens skip the LM head, DER-CH09-PROMPT-PERTOK)
    + B · 80.1 µs of KV reads (context 2,048) + (B/128) prompts × 1.11 ms of causal prefill attention
    (DER-CH07-PREFILL-ATTN-2K). DER-CH09-MLP-USERS (90 users before the step passes 30 ms),
    DER-CH09-MLP-STEP (29.7 ms), DER-CH09-MLP-AGG (3,030 output tokens/s per GPU, about 48,500
    prompt tokens/s alongside), DER-CH09-MLP-PROMPT-STEP (1,440 prompt tokens per step: a new
    2,048-token prompt enters within 2 steps, about 60 ms, so TTFT holds while the queue is short).
    Fixed tax excluded."""
    ratio = 2048 / 128
    kv_tok = 2 * I("MOD-L8B-LAYERS") * I("MOD-L8B-KVHEADS") * I("MOD-L8B-HEADDIM") * 2
    attn = 2 * I("MOD-L8B-LAYERS") * I("MOD-L8B-HEADS") * I("MOD-L8B-HEADDIM") * 2048 ** 2 / _f_bf16()
    # Prompt tokens skip the LM head: vLLM computes logits only at positions it samples
    # (fact check ch16, 6 Dec 2026). DER-CH09-PROMPT-PERTOK = 2 (P_mm - V·d) / F = 14.11 µs.
    lm_head = I("MOD-L8B-VOCAB") * I("MOD-L8B-HIDDEN")
    t_prompt = 2 * (_pmm_l8b() - lm_head) / _f_bf16()

    def t(b):
        mm = ratio * b * t_prompt + b * _t_tok()
        return max(mm, _w_read()) + b * 2048 * kv_tok / _bw() + b / 128 * attn
    users = max(b for b in range(1, 194) if t(b) * 1e3 <= I("SLO-L8B-INT-TPOT"))
    step = t(users) * 1e3
    agg = users / t(users)
    pstep = ratio * users
    assert ratio == 16 and abs(attn * 1e3 - 1.11) < 0.01
    assert round(t_prompt * 1e6, 2) == 14.11, t_prompt
    assert users == 90 and round(step, 1) == 29.7 and round(agg, -1) == 3030 and pstep == 1440, (users, step, agg)
    assert math.ceil(2048 / pstep) == 2 and round(2 * step, -1) == 60
    assert round(ratio * agg, -3) == 49000 and round(ratio * agg, -2) == 48500
    return dict(users=users, step=step, agg=agg, pstep=pstep, t_prompt=t_prompt)


def _ch09_nim_ttft():
    """Why NIM's 100-stream TTFT is 615 ms. DER-CH09-NIM-PREFILL-MS (7.6 ms: one 1,000-token prompt's
    matmuls at dense FP8 peak, 1,000 × 2 × 7.50 B / 1,979 TFLOPS), DER-CH09-NIM-PROMPT-STEP (94 prompt
    tokens per 10.04 ms step: 9.39 new requests/s × 1,000 tokens, DER-CH07-NIM-C100-RATE)."""
    pre = 1000 * 2 * _pmm_l8b() / (I("HW-H100SXM-FP8") * 1e12) * 1e3
    rate = sheet("BEN-NIM-L8B-H100-FP8-C100") / 1000                 # requests/s (1,000 tokens out each)
    per_step = rate * 1000 * 10.04e-3                                   # ITL 10.04 ms (same row)
    assert round(pre, 1) == 7.6 and round(per_step) == 94
    return pre, per_step


def _ch09_try_budget():
    """Try it and exercise 1. DER-CH09-TRY-PREFILL (2,048 − 64 = 1,984), DER-CH09-TRY-STEPS
    (6,000 tokens: 3 × 1,984 + 48, so 4 steps), DER-CH09-EX1-PREFILL (4,096 − 96 = 4,000)."""
    L = ILLUSTRATIVE
    per = L["try_budget"] - L["try_decodes"]
    steps = math.ceil(L["try_prompt"] / per)
    last = L["try_prompt"] - 3 * per
    ex1 = L["ex_budget"] - L["ex_decodes"]
    assert (per, steps, last, ex1) == (1984, 4, 48, 4000)
    return per, steps, last, ex1


# ---------------------------------------------------------------------------
# Queueing (Core law box, Figure 9.3, exercise 2, What it's worth)
# ---------------------------------------------------------------------------
def mm1_w(lam, mu):
    return 1.0 / (mu - lam)


def mm1_p_within(lam, mu, t):
    return 1.0 - math.exp(-(mu - lam) * t)


def _ch09_queueing():
    """DER-CH09-W-5, -W-8, -W-9, -W-95 (0.2, 0.5, 1.0, 2.0 s at mu = 10 req/s),
    DER-CH09-LAM90 (7.70 req/s: highest rate with 90% within 1 s, mu − ln 10),
    DER-CH09-LAM90-SHARE (77% of mu), DER-CH09-P90-AT9 (at lambda = 9 only 63% finish within 1 s)."""
    mu = ILLUSTRATIVE["mu"]
    ws = [mm1_w(l, mu) for l in ILLUSTRATIVE["lams"]]
    assert [round(w, 2) for w in ws] == [0.2, 0.5, 1.0, 2.0], ws
    lam90 = mu - math.log(10) / ILLUSTRATIVE["slo_s"]
    assert abs(lam90 - 7.697) < 1e-3
    assert abs(mm1_p_within(lam90, mu, 1.0) - 0.9) < 1e-9
    p9 = mm1_p_within(9.0, mu, 1.0)
    assert abs(p9 - 0.632) < 1e-3
    return dict(ws=ws, lam90=lam90, share=lam90 / mu, p9=p9)


def _ch09_gpus_for_load():
    """DER-CH09-GPUS-TPUT (10 replicas at full throughput for an example 100 req/s),
    DER-CH09-GPUS-GOODPUT (13 at the 90%-within-1-s goodput rate), DER-CH09-GPUS-EXTRA (30%)."""
    q = _ch09_queueing()
    load, mu = ILLUSTRATIVE["load_rps"], ILLUSTRATIVE["mu"]
    n_t = math.ceil(load / mu)
    n_g = math.ceil(load / q["lam90"])
    assert (n_t, n_g) == (10, 13)
    return n_t, n_g, n_g / n_t - 1


# ---------------------------------------------------------------------------
# CUDA graph capture sizes (vLLM v0.34.0 on an H100: the same 51-size list as v0.23.0), Try it, exercise 4
# ---------------------------------------------------------------------------
def capture_sizes(cap=None):
    cap = cap or int(P("SYS-VLLM0340-CAPMAX"))
    return [1, 2, 4] + list(range(8, 256, 8)) + list(range(256, cap + 1, 16))


def pad_to(b, sizes=None):
    sizes = sizes or capture_sizes()
    return next(s for s in sizes if s >= b)


def _ch09_capture_sizes():
    """DER-CH09-CAPMAX (min(2 · 1,024, 512) = 512), DER-CH09-NSIZES (51 sizes),
    DER-CH09-PAD-193 (193 runs as 200: 7 empty rows, 3.6%), DER-CH09-PAD-37 (37 runs as 40: 3)."""
    cap = min(2 * int(P("SYS-VLLM0340-MAXSEQS-H100")), int(P("SYS-VLLM0340-CAPMAX")))
    assert cap == P("SYS-VLLM0340-CAPMAX") == P("SYS-VLLM0230-CAPMAX")
    assert P("SYS-VLLM0340-MAXSEQS-H100") == P("SYS-VLLM0230-MAXSEQS-H100")
    s = capture_sizes(cap)
    assert len(s) == 51 and s[-1] == 512
    p193, p37 = pad_to(193, s), pad_to(37, s)
    assert (p193, p37) == (200, 40)
    share = (p193 - 193) / p193
    assert abs(share - 0.035) < 1e-3
    return len(s), p193, p37, share


def _ch09_padding_cost():
    """DER-CH09-PAD-MS: the 7 padded rows at B = 193 add only matmul FLOPs (no weight bytes),
    7 · 15.17 µs ≈ 0.11 ms of math, hidden inside the 4.48 ms weight read: 200 rows stay below the
    weight-matmul ridge of 295 tokens."""
    t = 7 * _t_tok() * 1e3
    assert abs(t - 0.106) < 0.002
    assert 200 * _t_tok() < _w_read()
    return t


# ---------------------------------------------------------------------------
# Closing Chapter 4's case (Table 9.3, Figure 9.4)
# ---------------------------------------------------------------------------
def _nim():
    step = 1e3 / sheet("BEN-NIM-L8B-H100-FP8-C1")          # 4.54 ms
    floor = _pmm_l8b() * 1.0 / _bw() * 1e3             # all-FP8 weights, 2.24 ms
    return step, floor


def _ch09_launch_count():
    """DER-CH09-LAUNCHES (about 10 kernels per layer × 32 layers = 320 per step),
    DER-CH09-LAUNCH-MS (320 × 2.1 µs = 0.67 ms on a stream), DER-CH09-LAUNCH-GRAPH-MS
    (320 × 1.3 µs = 0.42 ms inside a CUDA graph)."""
    n = P("PAP-MBNBL-KPL") * I("MOD-L8B-LAYERS")
    t_s = n * sheet("BEN-HAZY-LAUNCH-H100-STREAM") / 1e3
    t_g = n * sheet("BEN-HAZY-LAUNCH-H100-GRAPH") / 1e3
    assert n == 320 and abs(t_s - 0.672) < 1e-3 and abs(t_g - 0.416) < 1e-3
    return n, t_s, t_g


def _ch09_eager_and_graphs():
    """DER-CH09-EAGER-SHARE (Llama-3.1-8B eager step reaches 30% of its floor, 4.88 / 16.13),
    DER-CH09-GRAPH-SAVED (3.05 ms removed by CUDA graphs, Qwen-2.5-7B), DER-CH09-GRAPH-SAVED-PCT (20.6%)."""
    share = P("PAP-MBNBL-L8B-H100-FLOOR") / P("PAP-MBNBL-L8B-H100-STEP")
    saved = P("PAP-MBNBL-Q7B-EAGER") - P("PAP-MBNBL-Q7B-GRAPH")
    pct = saved / P("PAP-MBNBL-Q7B-EAGER")
    assert abs(share - 0.3025) < 1e-3 and abs(saved - 3.05) < 1e-9 and abs(pct - 0.2057) < 1e-3
    return share, saved, pct


def _ch09_sglang_bf16():
    """DER-CH09-SGL-STEP (1 / 158.34 tokens/s = 6.32 ms), DER-CH09-SGL-GAP (6.32 − 4.48 = 1.84 ms,
    assuming 16-bit weights: the EAGLE-3 paper states no precision)."""
    step = 1e3 / sheet("PAP-EAGLE3-BS1-BASE")
    floor = _pmm_l8b() * 2 / _bw() * 1e3
    gap = step - floor
    assert abs(step - 6.316) < 1e-3 and abs(gap - 1.835) < 2e-3
    return step, gap


def _ch09_nim_pair():
    """Same engine (NIM 1.8.0), same workload (1,000 in / 1,000 out, one stream), two precisions.
    DER-CH09-NIM-BF16-STEP (1 / 152.84 = 6.54 ms), DER-CH09-NIM-BF16-FLOOR (4.48 ms),
    DER-CH09-NIM-BF16-GAP (2.06 ms) against DER-CH04-NIM-GAP-MS (2.30 ms at FP8).
    Two-point fit of step time against weight bytes read per token:
    DER-CH09-FIT-SLOPE-TBS (extra bytes read at 3.75 TB/s, 112% of peak, all-FP8 case; 3.49 TB/s,
    104%, if the FP8 checkpoint keeps a 16-bit LM head), DER-CH09-FIT-INTERCEPT (2.54 ms at zero
    bytes; 2.24 ms with the 16-bit head). A slope at or above peak means no byte-proportional loss."""
    s8 = 1e3 / sheet("BEN-NIM-L8B-H100-FP8-C1")
    s16 = 1e3 / sheet("BEN-NIM-L8B-H100-BF16-C1")
    pmm = _pmm_l8b()
    gb8, gb16 = pmm * 1.0 / GB, pmm * 2.0 / GB
    emb = I("MOD-L8B-HIDDEN") * I("MOD-L8B-VOCAB")       # LM head parameters
    gb8h = (pmm - emb) / GB + emb * 2 / GB                 # FP8 body, 16-bit LM head
    bw = _bw() / 1e12
    f8, f16 = gb8 / bw, gb16 / bw                          # ms (GB / (TB/s))
    g8, g16 = s8 - f8, s16 - f16
    slope = (s16 - s8) / (gb16 - gb8)                       # ms per GB
    icpt = s8 - slope * gb8
    slope_h = (s16 - s8) / (gb16 - gb8h)
    icpt_h = s8 - slope_h * gb8h
    assert abs(s16 - 6.543) < 1e-3 and abs(f16 - 4.481) < 1e-3 and abs(g16 - 2.062) < 2e-3
    assert abs(g8 - 2.303) < 2e-3 and g16 < g8
    assert abs(1 / slope - 3.753) < 0.01 and abs(icpt - 2.54) < 0.01
    assert abs(1 / slope_h - 3.49) < 0.01 and abs(icpt_h - 2.24) < 0.01
    return dict(s8=s8, s16=s16, f8=f8, f16=f16, g8=g8, g16=g16, gb8=gb8, gb16=gb16, gb8h=gb8h,
                slope=slope, icpt=icpt, slope_h=slope_h, icpt_h=icpt_h, bw_fit=1 / slope,
                bw_fit_h=1 / slope_h)


def _tax_range():
    """The fixed per-step tax, as a range: from the smaller NIM gap (BF16, 2.06 ms) to the whole
    FP8 gap (2.30 ms). The fit's intercept (2.24–2.54 ms) agrees. DER-CH09-TAX-LO, DER-CH09-TAX-HI."""
    n = _ch09_nim_pair()
    return n["g16"], n["g8"]


def _ch09_case_closed():
    """DER-CH09-TAX-LO (2.06 ms), DER-CH09-TAX-HI (2.30 ms), DER-CH09-TAX-PCT-LO/-HI (45–51% of
    the FP8 step), DER-CH09-NOTAX-RATE-LO/-HI (403–446 tokens/s per request with the tax removed)."""
    lo, hi = _tax_range()
    step8 = 1e3 / sheet("BEN-NIM-L8B-H100-FP8-C1")
    pct = (lo / step8, hi / step8)
    rates = (1e3 / (step8 - lo), 1e3 / (step8 - hi))
    assert abs(lo - 2.062) < 2e-3 and abs(hi - 2.303) < 2e-3
    assert abs(pct[0] - 0.454) < 2e-3 and abs(pct[1] - 0.507) < 2e-3
    assert abs(rates[0] - 403.1) < 0.5 and abs(rates[1] - 446.4) < 0.5
    return dict(lo=lo, hi=hi, pct=pct, rates=rates, step8=step8)


def _ch09_tax_at_batch():
    """If the per-step cost stays fixed with batch: DER-CH09-STEP-TAX-B193-LO/-HI (22.0–22.2 ms,
    under the 30 ms TPOT), DER-CH09-TAX-SHARE-B193 (9.4–10.3%, about 10%), DER-CH09-AGG-TAX-B193
    (8,770–8,670 tokens/s per GPU), DER-CH09-TAX-PER-TOK (10.7–11.9 µs per token)."""
    lo, hi = _tax_range()
    base = _step_b193() * 1e3
    steps = (base + lo, base + hi)
    share = (lo / steps[0], hi / steps[1])
    agg = (193 / steps[0] * 1e3, 193 / steps[1] * 1e3)
    per = (lo / 193 * 1e3, hi / 193 * 1e3)
    assert abs(steps[0] - 22.01) < 0.01 and abs(steps[1] - 22.25) < 0.01 and steps[1] < I("SLO-L8B-INT-TPOT")
    assert abs(share[0] - 0.0937) < 1e-3 and abs(share[1] - 0.1035) < 1e-3
    assert abs(agg[0] - 8769) < 3 and abs(agg[1] - 8674) < 3
    assert abs(per[0] - 10.68) < 0.02 and abs(per[1] - 11.93) < 0.02
    return steps, share, agg, per


def _usd_per_mtok(tps, price=2.0):
    return price / (tps * 3600) * 1e6


def _ch09_cost():
    """USD per million output tokens at $2 per GPU-hour (CONV-GPU-PRICE-2):
    DER-CH09-COST-NOTAX-B1 ($1.24–1.38 at 446–403 tokens/s), DER-CH09-COST-B193 ($0.057 at the
    9,676 floor), DER-CH09-COST-B193-TAX ($0.063–0.064 with the fixed tax)."""
    c = _ch09_case_closed()
    agg_floor = 193 / _step_b193()
    _, _, agg_tax, _ = _ch09_tax_at_batch()
    b1 = (_usd_per_mtok(c["rates"][1]), _usd_per_mtok(c["rates"][0]))
    b193 = _usd_per_mtok(agg_floor)
    b193t = (_usd_per_mtok(agg_tax[0]), _usd_per_mtok(agg_tax[1]))
    assert abs(b1[0] - 1.245) < 2e-3 and abs(b1[1] - 1.378) < 2e-3
    assert abs(b193 - 0.0574) < 2e-4 and abs(b193t[0] - 0.0634) < 2e-4 and abs(b193t[1] - 0.0640) < 2e-4
    assert abs(agg_floor - 9676) < 3
    return b1, b193, b193t


# ---------------------------------------------------------------------------
# Constrained decoding
# ---------------------------------------------------------------------------
def _ch09_grammar():
    """DER-CH09-MASK-B193 (193 masks × 40 µs = 7.7 ms per step if built one after another on one
    core), DER-CH09-MASK-SHARE (39% of the 19.95 ms step), DER-CH09-OUTLINES-RATIO (44.2 / 6.8 = 6.5x),
    DER-CH09-MASK-STEP-LO/-HI (19.95 + fixed tax + 7.72 = 29.7–30.0 ms: at the 30 ms limit),
    DER-CH09-MASK-AGG (6,490–6,440 tokens/s per GPU), DER-CH09-COST-MASK ($0.086)."""
    m = 193 * P("PAP-XGR-MASK-JSON") / 1e3
    base = _step_b193() * 1e3
    share = m / base
    r = P("PAP-XGR-SGL-OUTLINES") / P("PAP-XGR-SGL-XGR")
    ov = P("PAP-XGR-MLC-B1-ON") / P("PAP-XGR-MLC-B1-OFF") - 1
    lo, hi = _tax_range()
    steps = (base + lo + m, base + hi + m)
    agg = (193 / steps[0] * 1e3, 193 / steps[1] * 1e3)
    cost = (_usd_per_mtok(agg[0]), _usd_per_mtok(agg[1]))
    assert abs(m - 7.72) < 1e-9 and abs(share - 0.387) < 1e-3 and abs(r - 6.5) < 0.01 and abs(ov - 0.016) < 1e-3
    assert abs(steps[0] - 29.73) < 0.01 and abs(steps[1] - 29.97) < 0.01
    assert abs(agg[0] - 6492) < 3 and abs(agg[1] - 6440) < 3
    assert abs(cost[0] - 0.0856) < 2e-4 and abs(cost[1] - 0.0863) < 2e-4
    return m, share, r, ov, steps, agg, cost


def _ch09_warmup():
    """DER-CH09-FOUNDRY-Q235-MIN (650 s ≈ 10.8 minutes)."""
    mins = P("PAP-FOUNDRY-Q235-INIT") / 60
    assert abs(mins - 10.83) < 0.01
    return mins


def _ch09_prefill_2k():
    """DER-CH09-PREFILL-2K-MS: matmul time of a 2,048-token prompt at peak, 2,048 × 15.17 µs = 31 ms
    (Figure 9.1 note and the static-batching paragraph); the cost a recompute preemption repays."""
    t = 2048 * _t_tok() * 1e3
    assert abs(t - 31.07) < 0.02
    return t


# ---------------------------------------------------------------------------
# Scalar wrappers run by tools/recompute.py (each returns one headline value)
# ---------------------------------------------------------------------------
def ch09_free_budget():
    return _ch09_free_budget()["free"]


def ch09_chunk_steps():
    return _ch09_chunk_steps()["steps"]


def ch09_mlperf_shape():
    return _ch09_mlperf_shape()["users"]


def ch09_nim_ttft():
    return _ch09_nim_ttft()[1]


def ch09_try_budget():
    return _ch09_try_budget()[0]


def ch09_queueing():
    return _ch09_queueing()["lam90"]


def ch09_gpus_for_load():
    return _ch09_gpus_for_load()[1]


def ch09_capture_sizes():
    return _ch09_capture_sizes()[1]


def ch09_padding_cost():
    return _ch09_padding_cost()


def ch09_launch_count():
    return _ch09_launch_count()[1]


def ch09_eager_and_graphs():
    return _ch09_eager_and_graphs()[1]


def ch09_sglang_bf16():
    return _ch09_sglang_bf16()[1]


def ch09_nim_pair():
    return _ch09_nim_pair()["icpt"]


def ch09_case_closed():
    return _ch09_case_closed()["hi"]


def ch09_tax_at_batch():
    return _ch09_tax_at_batch()[0][1]


def ch09_cost():
    return _ch09_cost()[1]


def ch09_grammar():
    return _ch09_grammar()[0]


def ch09_warmup():
    return _ch09_warmup()


def ch09_prefill_2k():
    return _ch09_prefill_2k()


# ---------------------------------------------------------------------------
# Further rows used in the text, exercises and Figure 9.2
# ---------------------------------------------------------------------------
def _ch09_extras():
    """DER-CH09-CHUNK-TTFT-MS (16 chunked steps × 26.2 ms ≈ 420 ms to the new prompt's first token,
    against 143 ms unchunked), DER-CH09-EX1-STEPS (10,000 tokens at 4,000 per step: 3 steps),
    DER-CH09-PAD-300 (300 runs as 304), DER-CH09-AMDAHL-V053 (1 / (1 − 0.38) = 1.6x at most from an
    infinitely fast GPU), DER-CH09-EX5-STEP (B = 64 floor 4.48 + 5.13 = 9.61 ms), DER-CH09-EX5-MASK
    (64 × 40 µs = 2.56 ms), DER-CH09-EX5-SHARE (27% of the step if not overlapped),
    DER-CH09-COST-RATIO (one measured user over the 193-user floor, $2.52 / $0.057 = 44x)."""
    ttft_c = _ch09_chunk_steps()["ttft"]
    assert round(ttft_c, -1) == 420
    ex1 = math.ceil(10000 / _ch09_try_budget()[3])
    assert ex1 == 3
    assert pad_to(300) == 304
    amd = 1 / (1 - P("BEN-VLLM053-GPU-SHARE") / 100)
    assert abs(amd - 1.613) < 1e-3
    kv_tok = 2 * I("MOD-L8B-LAYERS") * I("MOD-L8B-KVHEADS") * I("MOD-L8B-HEADDIM") * 2
    step64 = (_pmm_l8b() * 2 + 64 * 2048 * kv_tok) / _bw() * 1e3
    mask64 = 64 * P("PAP-XGR-MASK-JSON") / 1e3
    share64 = mask64 / step64
    assert abs(step64 - 9.61) < 0.01 and abs(mask64 - 2.56) < 1e-9 and abs(share64 - 0.266) < 1e-3
    nim_cost = 2.0 / (sheet("BEN-NIM-L8B-H100-FP8-C1") * 3600) * 1e6
    ratio = nim_cost / _ch09_cost()[1]
    assert abs(nim_cost - 2.524) < 1e-3 and abs(ratio - 44.0) < 0.2
    return dict(ttft_c=ttft_c, ex1=ex1, amd=amd, step64=step64, mask64=mask64, share64=share64, ratio=ratio)


def ch09_extras():
    return _ch09_extras()["ttft_c"]


# ---------------------------------------------------------------------------
# S8 fix pass (7 Dec 2026): many-slot queues (Erlang C), a pooled queue, and the
# eight-row test of the step model on NIM's concurrency sweep (triage M1, M3, M4).
# ---------------------------------------------------------------------------
def erlang_c(c, a):
    """Probability that an arrival waits in an M/M/c queue with offered load a = λ/μ (log space)."""
    rho = a / c
    terms = [k * math.log(a) - math.lgamma(k + 1) for k in range(c)]
    last = c * math.log(a) - math.lgamma(c + 1) - math.log(1 - rho)
    m = max(terms + [last])
    tot = sum(math.exp(t - m) for t in terms) + math.exp(last - m)
    return math.exp(last - m) / tot


def mmc_lq(c, rho):
    """Mean number waiting in an M/M/c queue at utilization rho."""
    return erlang_c(c, c * rho) * rho / (1 - rho)


def busy_at_queue(c, lq=3.0):
    """Utilization at which an M/M/c queue holds a mean of lq requests waiting (bisection)."""
    lo, hi = 1e-6, 1 - 1e-9
    for _ in range(200):
        mid = (lo + hi) / 2
        if mmc_lq(c, mid) < lq:
            lo = mid
        else:
            hi = mid
    return lo


def _ch09_erlang():
    """DER-CH09-ERLC-1 (79%: one server, M/M/1, Lq = ρ²/(1 − ρ) = 3), DER-CH09-ERLC-8 (84%),
    DER-CH09-ERLC-90 (91%), DER-CH09-ERLC-193 (93%): utilization at which 8, 90 and 193 slots hold a
    mean of 3 requests waiting (Erlang C). Many slots run busier at the same queue."""
    u = {c: busy_at_queue(c) for c in (1, 8, 90, 193)}
    rho1 = (-3 + math.sqrt(9 + 12)) / 2                                 # ρ² = 3(1 − ρ)
    assert abs(u[1] - rho1) < 1e-6 and abs(u[1] - 0.7913) < 1e-4
    assert abs(u[8] - 0.8435) < 1e-3 and abs(u[90] - 0.9116) < 1e-3 and abs(u[193] - 0.9295) < 1e-3, u
    assert [round(100 * u[c]) for c in (1, 8, 90, 193)] == [79, 84, 91, 93]
    return u


def mmc_p_within(c, lam, mu, t):
    """Share of requests done within t (wait plus service) in an M/M/c queue."""
    C = erlang_c(c, lam / mu)
    th = c * mu - lam
    if abs(th - mu) < 1e-12:                                            # equal rates: Erlang-2 tail
        psx = math.exp(-mu * t) * (1 + mu * t)
    else:
        psx = (th * math.exp(-mu * t) - mu * math.exp(-th * t)) / (th - mu)
    return 1 - ((1 - C) * math.exp(-mu * t) + C * psx)


def _ch09_pooled():
    """DER-CH09-GPUS-POOLED (11): the What it's worth example (100 req/s, replicas of μ = 10) as ONE
    pooled queue (M/M/c) instead of 13 separate M/M/1 queues. 11 replicas, the fewest that are stable,
    already finish over 99.9% of requests within 1 s; 13 separate queues sit exactly at 90%."""
    load, mu = ILLUSTRATIVE["load_rps"], ILLUSTRATIVE["mu"]
    c = min(n for n in range(int(load / mu) + 1, 40) if mmc_p_within(n, load, mu, 1.0) >= 0.9)
    p = mmc_p_within(c, load, mu, 1.0)
    sep = mm1_p_within(load / 13, mu, 1.0)
    assert c == 11 and p > 0.999 and abs(sep - 0.9005) < 1e-3
    return c, p


_NUMBERS_ROWS = None


def _row_text(id_):
    for line in open(_NUMBERS, encoding="utf-8"):
        if line.startswith(f"| {id_} |"):
            return line
    raise KeyError(id_)


def nim_itl(id_):
    """ITL (ms) that NVIDIA's NIM page prints for a row, read from the row's numbers.md description."""
    m = re.search(r"ITL ([\d.]+) ms", _row_text(id_))
    return float(m.group(1))


NIM_SWEEP = (1, 5, 25, 50, 100, 150, 200, 250)          # BEN-NIM-L8B-H100-FP8-C<n>
NIM_CTX = 1500                                           # mean decode context: 1,000 in + 1,000 out / 2


def _lsq(x, y):
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    a = sum((i - mx) * (j - my) for i, j in zip(x, y)) / sum((i - mx) ** 2 for i in x)
    return a, my - a * mx


def _ch09_nim_sweep():
    """Worked numbers box and Figure 9.4: the sum-rule step model against all eight rows of NIM's
    FP8 sweep (Llama-3.1-8B, one H100 SXM, 1,000 in / 1,000 out, ITL at 1 to 250 streams).
    Sum rule: step = weight matmuls + KV reads + fixed. The weights read 8.03 GB per step (FP8 body,
    16-bit LM head; Chapter 4) = 2.40 ms; their FP8 math at dense peak stays under that read up to the
    ridge (316 streams), so on every row the matmul kernel is the 2.40 ms read. KV reads and anything
    else that grows with streams are one term, k per stream. Least squares over the eight rows:
    DER-CH09-NIM-SWEEP-INTERCEPT (4.37 ms), DER-CH09-NIM-SWEEP-SLOPE (61 µs per stream),
    DER-CH09-NIM-SWEEP-FIXED (1.98 ms = intercept − weight read), DER-CH09-NIM-SWEEP-RESID-MAX
    (5%: the largest miss, at 150 streams; every row within 5%).
    Held-out check: DER-CH09-NIM-SWEEP-BF16-PRED (6.52 ms predicted for NIM's BF16 one-stream run,
    4.48 + 1.98 + 0.06; NVIDIA prints ITL 6.52 ms, BEN-NIM-L8B-H100-BF16-C1).
    Two readings of k (claims C169: NIM does not say which checkpoint it serves, so the KV precision
    is unknown): DER-CH09-NIM-SWEEP-KV-EFF-BF16 (0.97: a BF16 KV read of 1,500 tokens at 97% of peak)
    and DER-CH09-NIM-SWEEP-KV-EFF-FP8 (0.48: an FP8 KV read at 48% of peak)."""
    ids = [f"BEN-NIM-L8B-H100-FP8-C{n}" for n in NIM_SWEEP]
    itl = [nim_itl(i) for i in ids]
    assert itl == [4.53, 4.8, 5.84, 7.26, 10.04, 14.14, 16.02, 19.68], itl
    pair = _ch09_nim_pair()
    t_w = pair["gb8h"] / (_bw() / 1e12)                                  # ms, 8.03 GB at 3.35 TB/s
    t_mm8 = 2 * _pmm_l8b() / (I("HW-H100SXM-FP8") * 1e12) * 1e3          # ms of FP8 math per token
    ridge = t_w / t_mm8
    assert abs(t_w - 2.397) < 1e-3 and ridge > max(NIM_SWEEP) and int(ridge) == 316
    k, icpt = _lsq(list(NIM_SWEEP), itl)                                  # ms per stream, ms
    fixed = icpt - t_w
    model = [icpt + k * c for c in NIM_SWEEP]
    resid = [m / i - 1 for m, i in zip(model, itl)]
    worst = max(range(8), key=lambda j: abs(resid[j]))
    assert abs(icpt - 4.373) < 1e-3 and abs(k * 1e3 - 60.59) < 0.01 and abs(fixed - 1.976) < 1e-3
    assert NIM_SWEEP[worst] == 150 and abs(resid[worst] + 0.048) < 1e-3 and max(abs(r) for r in resid) < 0.05
    assert [round(100 * r, 1) for r in resid] == [-2.1, -2.6, 0.8, 2.0, 3.9, -4.8, 2.9, -0.8], resid
    kv_tok = I("MOD-L8B-LAYERS") * 2 * I("MOD-L8B-KVHEADS") * I("MOD-L8B-HEADDIM") * 2   # 128 KiB, BF16
    kv16 = NIM_CTX * kv_tok / _bw() * 1e3                                 # ms per stream at peak
    kv8 = kv16 / 2
    eff16, eff8 = kv16 / k, kv8 / k
    assert abs(kv16 * 1e3 - 58.69) < 0.01 and abs(eff16 - 0.969) < 1e-3 and abs(eff8 - 0.484) < 1e-3
    f16 = pair["f16"]                                                     # 4.48 ms, all-BF16 weights
    pred16 = f16 + fixed + k
    meas16 = nim_itl("BEN-NIM-L8B-H100-BF16-C1")
    assert meas16 == 6.52 and abs(pred16 - 6.518) < 1e-3 and abs(pred16 / meas16 - 1) < 0.001
    return dict(itl=itl, model=model, resid=resid, icpt=icpt, k=k, fixed=fixed, t_w=t_w, ridge=ridge,
                kv16=kv16, kv8=kv8, eff16=eff16, eff8=eff8, pred16=pred16, meas16=meas16)


def _ch09_nim_calibrated():
    """Chapter 3's case (BF16 weights 4.48 ms, BF16 KV, 2,048 tokens of context, 80.1 µs of KV per
    user at peak) with the sweep's fixed part and its per-stream term, under each reading.
    Reading 1 (BF16 KV at 97% of peak): 193 users (Chapter 3's memory limit) at
    DER-CH09-STEP-B193-CAL (22.4 ms), DER-CH09-AGG-B193-CAL (8,600 tokens/s per GPU),
    DER-CH09-COST-B193-CAL ($0.065).
    Reading 2 (the per-stream term is an FP8 KV read at 48% of peak, scaled to BF16 bytes):
    DER-CH09-USERS-CAL (142 users inside the 30 ms TPOT), DER-CH09-STEP-CAL (30.0 ms),
    DER-CH09-AGG-CAL (4,740 tokens/s per GPU), DER-CH09-COST-CAL ($0.117).
    A mean step against a p99 limit, fixed part and per-stream term included; queueing not included."""
    sw = _ch09_nim_sweep()
    kv_tok = I("MOD-L8B-LAYERS") * 2 * I("MOD-L8B-KVHEADS") * I("MOD-L8B-HEADDIM") * 2
    per_user = 2048 * kv_tok / _bw() * 1e3                                # 0.0801 ms at peak
    base = sw["pred16"] - sw["k"]                                         # 4.48 + 1.98 ms
    slo = I("SLO-L8B-INT-TPOT")

    def step(b, eff):
        return base + b * per_user / eff
    s1 = step(193, sw["eff16"])
    users2 = max(b for b in range(1, 400) if step(b, sw["eff8"]) <= slo)
    s2 = step(users2, sw["eff8"])
    agg1, agg2 = 193 / s1 * 1e3, users2 / s2 * 1e3
    c1, c2 = _usd_per_mtok(agg1), _usd_per_mtok(agg2)
    assert abs(per_user - 0.08013) < 1e-5 and abs(base - 6.457) < 1e-3
    assert abs(s1 - 22.42) < 0.01 and s1 < slo and round(agg1, -2) == 8600 and round(c1, 3) == 0.065
    assert users2 == 142 and round(s2, 1) == 30.0 and round(agg2, -1) == 4740 and round(c2, 3) == 0.117
    # DER-CH09-COST-RATIO-CAL: one measured user ($2.52) over the range's dear end ($0.117), about 20x;
    # DER-CH09-FIXED-SHARE-B193-CAL: the 1.98 ms fixed part in the 22.4 ms step, 8.8% (under a tenth).
    ratio = 2.0 / (sheet("BEN-NIM-L8B-H100-FP8-C1") * 3600) * 1e6 / c2
    fshare = sw["fixed"] / s1
    assert abs(ratio - 21.5) < 0.1 and abs(fshare - 0.088) < 1e-3
    return dict(s1=s1, agg1=agg1, c1=c1, users2=users2, s2=s2, agg2=agg2, c2=c2, per_user=per_user,
                ratio=ratio, fshare=fshare)


def _ch09_mlperf_int():
    """DER-CH09-MLP51-INT-PERGPU (6,684–6,765 output tokens/s per GPU, "about 6,700"): MLPerf v5.1
    Llama-3.1-8B Interactive, eight H200s, FP8 (proposed BEN-MLP51-L8B-H200-0049-INT-SYS 53,475.2 and
    -0079-INT-SYS 54,117.6) ÷ 8. Measured passes at p99, on a different GPU and precision from the
    90-user BF16 H100 floor."""
    lo, hi = P("BEN-MLP51-L8B-H200-0049-INT-SYS") / 8, P("BEN-MLP51-L8B-H200-0079-INT-SYS") / 8
    assert round(lo) == 6684 and round(hi) == 6765 and round((lo + hi) / 2, -2) == 6700
    return lo, hi


def ch09_erlang():
    return _ch09_erlang()[193]


def ch09_pooled():
    return _ch09_pooled()[0]


def ch09_nim_sweep():
    return _ch09_nim_sweep()["icpt"]


def ch09_nim_calibrated():
    return _ch09_nim_calibrated()["users2"]


def ch09_mlperf_int():
    return _ch09_mlperf_int()[0]
