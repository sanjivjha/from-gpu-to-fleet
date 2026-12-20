#!/usr/bin/env python3
"""Recompute every derived number in the book and check it.

Usage:
    python3 tools/recompute.py            # run all checks, print PASS/FAIL
    python3 tools/recompute.py -v         # also print formula and inputs
    python3 tools/recompute.py --list     # list DER- IDs with values (used to build numbers.md)

Rules for writers
-----------------
* Every input below carries the ID it has in sources/numbers.md or
  sources/hardware_specs.md. Do not type a raw number into a function:
  add it to INPUTS with its ID first.
* Every Worked numbers box gets a function named chNN_<short_name>() that
  computes the result from INPUTS and asserts it (use close()). The harness
  loads every tools/recompute_ch/*.py module and runs every function whose
  name matches ^(der_|chNN_|app_|b1chNN_): chNN_ for Book 2 chapters, app_
  for the shared appendices (recompute_ch/appmaths.py), b1chNN_ for Book 1
  (recompute_ch/b1chNN.py). A loaded module with no matching function fails.
* der_* functions use the @der(...) decorator so the numbers sheet can be
  rebuilt from them. chNN_* functions may use it too, but do not have to.

Only industry-standard published inputs are allowed (vendor datasheets,
papers' own tables, MLPerf, labelled vendor claims). No lab, drafter or
production numbers of ours (user decision, 6 Dec 2026).
"""
from __future__ import annotations

import math
import re
import os
import sys
import traceback

# ---------------------------------------------------------------------------
# Inputs. Units: TFLOPS (dense), TB/s, GB (1e9 B), bytes, parameters (count).
# ---------------------------------------------------------------------------
INPUTS: dict[str, float] = {
    # Hardware, dense tensor TFLOPS (sparse figures halved where the vendor
    # footnote says the figure is sparse) and memory bandwidth in TB/s.
    "HW-A100SXM-BF16": 624 / 2,        # NVIDIA A100 page, 624 TFLOPS "with sparsity"
    "HW-A100SXM-BW": 2.039,            # 2,039 GB/s
    "HW-H100SXM-BF16": 1979 / 2,       # NVIDIA H100 page, 1,979 "with sparsity"
    "HW-H100SXM-FP8": 3958 / 2,
    "HW-H100SXM-BW": 3.35,
    "HW-H100SXM-HBM": 80,
    "HW-H100PCIE-BF16": 1513 / 2,      # NVIDIA H100 PCIe datasheet, 1,513 sparse
    "HW-H100PCIE-BW": 2.0,
    "HW-H200SXM-BF16": 1979 / 2,
    "HW-H200SXM-BW": 4.8,
    "HW-B200-BF16": 36_000 / 8 / 2,    # HGX B200: 36 PFLOPS sparse, 8 GPUs
    "HW-B200-FP8": 72_000 / 8 / 2,
    "HW-B200-FP4": 72_000 / 8,         # HGX B200: 72 PFLOPS dense FP4
    "HW-B200-BW": 64 / 8,              # DGX B200: 64 TB/s total, 8 GPUs
    "HW-B200-HBM": 1440 / 8,           # DGX B200: 1,440 GB total
    "HW-GB200-BF16": 10_000 / 2 / 2,   # GB200 superchip: 10 PFLOPS sparse, 2 GPUs
    "HW-GB200-FP8": 20_000 / 2 / 2,
    "HW-GB200-FP4": 20_000 / 2,        # superchip FP4 dense 20 PFLOPS
    "HW-GB200-BW": 16 / 2,             # superchip 16 TB/s
    "HW-GB200-HBM": 372 / 2,           # superchip 372 GB
    "HW-B300-BF16": 36_000 / 8 / 2,    # HGX B300: 36 PFLOPS sparse
    "HW-B300-FP8": 72_000 / 8 / 2,
    "HW-B300-FP4": 108_000 / 8,        # HGX B300: 108 PFLOPS dense FP4
    "HW-B300-BW": 8.0,                 # NVIDIA blog Table 2 (Blackwell Ultra)
    "HW-B300-HBM": 2100 / 8,           # HGX B300: 2.1 TB total
    "HW-GB300-BF16": 360_000 / 72 / 2, # GB300 NVL72: 360 PFLOPS sparse, 72 GPUs
    "HW-GB300-FP8": 720_000 / 72 / 2,
    "HW-GB300-FP4": 1_080_000 / 72,    # 1,080 PFLOPS dense FP4
    "HW-GB300-BW": 576 / 72,           # up to 576 TB/s
    "HW-GB300-HBM": 20_000 / 72,       # 20 TB
    "HW-L40S-BF16": 362.05,            # dense figure printed by NVIDIA
    "HW-L40S-FP8": 733,
    "HW-L40S-BW": 0.864,
    "HW-MI300X-BF16": 1307.4,          # AMD: dense column of datasheet
    "HW-MI300X-FP8": 2614.9,
    "HW-MI300X-BW": 5.3,
    "HW-MI325X-BF16": 1307.4,
    "HW-MI325X-BW": 6.0,
    "HW-MI355X-BF16": 2516.6,          # AMD datasheet 2.5166 PFLOPS (dense column)
    "HW-MI355X-BW": 8.0,
    "HW-TPUV5E-BF16": 197,
    "HW-TPUV5E-BW": 0.819,
    "HW-TPUV6E-BF16": 918,
    "HW-TPUV6E-BW": 1.638,
    "HW-TPU7X-BF16": 2307,
    "HW-TPU7X-BW": 7.38,               # 7,380 GBps (Cloud TPU docs)
    "HW-TRN2-BF16": 667,
    "HW-TRN2-BW": 2.9,
    "HW-GB200NVL72-BW": 576,           # rack HBM bandwidth, TB/s
    # Model configs (Hugging Face config.json, see numbers.md MOD- rows)
    "MOD-L8B-LAYERS": 32, "MOD-L8B-HIDDEN": 4096, "MOD-L8B-HEADS": 32,
    "MOD-L8B-KVHEADS": 8, "MOD-L8B-HEADDIM": 128, "MOD-L8B-FFN": 14336,
    "MOD-L8B-VOCAB": 128256, "MOD-L8B-PARAMS": 8_030_261_248,
    "MOD-L70B-LAYERS": 80, "MOD-L70B-HIDDEN": 8192, "MOD-L70B-HEADS": 64,
    "MOD-L70B-KVHEADS": 8, "MOD-L70B-HEADDIM": 128, "MOD-L70B-FFN": 28672,
    "MOD-L70B-VOCAB": 128256, "MOD-L70B-PARAMS": 70_553_706_496,
    "MOD-DSV3-LAYERS": 61, "MOD-DSV3-HEADS": 128, "MOD-DSV3-KVLORA": 512,
    "MOD-DSV3-QKROPE": 64, "MOD-DSV3-QKNOPE": 128, "MOD-DSV3-VHEAD": 128,
    "MOD-DSV3-PTOTAL": 671e9, "MOD-DSV3-PACT": 37e9,
    "MOD-Q3MOE-LAYERS": 48, "MOD-Q3MOE-HIDDEN": 2048, "MOD-Q3MOE-HEADS": 32,
    "MOD-Q3MOE-KVHEADS": 4, "MOD-Q3MOE-HEADDIM": 128, "MOD-Q3MOE-MOEFFN": 768,
    "MOD-Q3MOE-EXPERTS": 128, "MOD-Q3MOE-ACTEXP": 8, "MOD-Q3MOE-VOCAB": 151936,
    "MOD-Q3MOE-PTOTAL": 30.5e9, "MOD-Q3MOE-PACT": 3.3e9,
    "MOD-MIX-LAYERS": 32, "MOD-MIX-HIDDEN": 4096, "MOD-MIX-HEADS": 32,
    "MOD-MIX-KVHEADS": 8, "MOD-MIX-FFN": 14336, "MOD-MIX-EXPERTS": 8,
    "MOD-MIX-ACTEXP": 2, "MOD-MIX-VOCAB": 32000, "MOD-MIX-PARAMS": 46_702_792_704,
    "MOD-MIX-PACT": 12.9e9,
    # DeepSeek-V3 config fields used for the parameter breakdown
    "MOD-DSV3-HIDDEN": 7168, "MOD-DSV3-QLORA": 1536, "MOD-DSV3-FFN": 18432,
    "MOD-DSV3-MOEFFN": 2048, "MOD-DSV3-EXPERTS": 256, "MOD-DSV3-SHARED": 1,
    "MOD-DSV3-ACTEXP": 8, "MOD-DSV3-DENSE": 3, "MOD-DSV3-VOCAB": 129280,
    "MOD-DSV3-CKPT-BYTES": 688_586_727_753,   # sum of the 163 safetensors files (HF API)
    # Systems and benchmarks
    "SYS-DS-INPUT-TOK": 608e9, "SYS-DS-HIT-TOK": 342e9,
    "SYS-DS-COST-DAY": 87_072, "SYS-DS-GPUHR-PRICE": 2.0,
    "SYS-DS-REV-DAY": 562_027, "SYS-DS-NODES-AVG": 226.75,
    "SYS-DS-DEC-NODE": 14_800, "SYS-DS-PRE-NODE": 73_700,
    "SLO-L8B-INT-TPOT": 30, "SLO-405B-INT-TPOT": 80,
    "PAP-FA3-FP16": 740, "PAP-FA4-BF16": 1613,
    "BEN-NVFP4-BITS": 4.5,
    # Added by second reader-fulltext (S2): Luo et al. 2025 (arXiv 2501.12084) Table 3 / Table 2
    "PAP-H800-GMEM-LAT": 656,      # global-memory latency, cycles, H800 PCIe (P-chase)
    "PAP-H800PCIE-CLK": 1755,      # max clock rate, MHz, H800 PCIe (paper Table 2)
    # Added for Ch 3 (pilot). Horowitz, ISSCC 2014, Fig. 1.1.9 (45 nm, 0.9 V), in pJ.
    "HW-H200SXM-HBM": 141,
    "HW-H200SXM-FP8": 3958 / 2,
    "PAP-HOROWITZ-FMUL16": 1.1,    # 16-bit FP multiply
    "PAP-HOROWITZ-FADD16": 0.4,    # 16-bit FP add
    "PAP-HOROWITZ-DRAM:lo": 1300,  # DRAM, 64-bit access, low end of 1.3-2.6 nJ
    "PAP-HOROWITZ-DRAM:hi": 2600,  # DRAM, 64-bit access, high end
    # FA-2 paper Sec. 3.3, "blocks of size {64,128} x {64,128}" (arXiv 2307.08691);
    # in numbers.md since S3. Upper value used.
    "PAP-FA2-BLOCK": 128,
    # Conventions (NOTATION.md, Conventions table)
    "CONV-USABLE-15": 0.15,        # share of HBM held back in every "fits" sum
}

BF16, FP8, FP4 = 2.0, 1.0, 0.5   # bytes per weight (FP4 without scale overhead)
GB = 1e9
GIB = 2**30
KIB = 2**10

REGISTRY: list[dict] = []


def I(key: str) -> float:
    """Read an input by its sheet ID (fails loudly on a typo)."""
    return INPUTS[key]


def close(value: float, expected: float, rel: float = 1e-3) -> bool:
    return math.isclose(value, expected, rel_tol=rel)


def der(id_: str, unit: str, formula: str, inputs: list[str], what: str):
    """Register a derived value for the numbers sheet."""
    def wrap(fn):
        fn._der = dict(id=id_, unit=unit, formula=formula, inputs=inputs,
                       what=what, fn=fn.__name__, func=fn)
        REGISTRY.append(fn._der)
        return fn
    return wrap


# ---------------------------------------------------------------------------
# Ridge points: I* = dense BF16 FLOPS / memory bandwidth (FLOP/byte).
# TFLOPS / (TB/s) gives FLOP/byte directly.
# ---------------------------------------------------------------------------
RIDGE_DEVICES = {
    # device id: expected ridge (FLOP/byte), rounded to 0.1
    "A100SXM": 153.0, "H100SXM": 295.4, "H100PCIE": 378.3, "H200SXM": 206.1,
    "B200": 281.3, "GB200": 312.5, "B300": 281.3, "GB300": 312.5,
    "L40S": 419.0, "MI300X": 246.7, "MI325X": 217.9, "MI355X": 314.6,
    "TPUV5E": 240.5, "TPUV6E": 560.4, "TPU7X": 312.6, "TRN2": 230.0,
}


def _make_ridge(dev: str, expected: float):
    @der(f"DER-RIDGE-{dev}", "FLOP/byte", f"HW-{dev}-BF16 / HW-{dev}-BW",
         [f"HW-{dev}-BF16", f"HW-{dev}-BW"],
         f"Ridge point I* of {dev} at dense BF16")
    def fn():
        v = I(f"HW-{dev}-BF16") / I(f"HW-{dev}-BW")
        assert close(v, expected, 5e-4), (dev, v)
        return v
    fn.__name__ = f"der_ridge_{dev.lower()}"
    fn._der["fn"] = fn.__name__
    return fn


for _dev, _exp in RIDGE_DEVICES.items():
    globals()[f"der_ridge_{_dev.lower()}"] = _make_ridge(_dev, _exp)


@der("DER-RIDGE-H100SXM-FP8", "FLOP/byte", "HW-H100SXM-FP8 / HW-H100SXM-BW",
     ["HW-H100SXM-FP8", "HW-H100SXM-BW"], "Ridge point of H100 SXM at dense FP8")
def der_ridge_h100sxm_fp8():
    v = I("HW-H100SXM-FP8") / I("HW-H100SXM-BW")
    assert close(v, 590.7, 5e-4), v
    return v


@der("DER-RIDGE-B200-FP8", "FLOP/byte", "HW-B200-FP8 / HW-B200-BW",
     ["HW-B200-FP8", "HW-B200-BW"], "Ridge point of B200 at dense FP8")
def der_ridge_b200_fp8():
    v = I("HW-B200-FP8") / I("HW-B200-BW")
    assert close(v, 562.5), v
    return v


# ---------------------------------------------------------------------------
# Per-GPU hardware values derived from system or superchip totals.
# ---------------------------------------------------------------------------
@der("DER-HW-B200-BF16", "TFLOPS", "HGX B200 36 PFLOPS sparse / 8 GPUs / 2",
     ["HW-B200-BF16"], "B200 dense BF16 per GPU (from HGX B200 total)")
def der_hw_b200_bf16():
    v = I("HW-B200-BF16"); assert close(v, 2250); return v


@der("DER-HW-GB200-BF16", "TFLOPS", "GB200 superchip 10 PFLOPS sparse / 2 GPUs / 2",
     ["HW-GB200-BF16"], "GB200 dense BF16 per Blackwell GPU")
def der_hw_gb200_bf16():
    v = I("HW-GB200-BF16"); assert close(v, 2500); return v


@der("DER-HW-GB300-FP4", "TFLOPS", "GB300 NVL72 1,080 PFLOPS dense FP4 / 72 GPUs",
     ["HW-GB300-FP4"], "GB300 dense FP4 per GPU; matches the 15 PFLOPS dense in NVIDIA's Blackwell Ultra blog")
def der_hw_gb300_fp4():
    v = I("HW-GB300-FP4"); assert close(v, 15000); return v


@der("DER-HW-B300-HBM", "GB", "HGX B300 2.1 TB / 8 GPUs",
     ["HW-B300-HBM"], "HGX B300 memory per GPU from the system total (NVIDIA blog says 288 GB max)")
def der_hw_b300_hbm():
    v = I("HW-B300-HBM"); assert close(v, 262.5); return v


@der("DER-HW-GB300-HBM", "GB", "GB300 NVL72 20 TB / 72 GPUs",
     ["HW-GB300-HBM"], "GB300 memory per GPU from the rack total")
def der_hw_gb300_hbm():
    v = I("HW-GB300-HBM"); assert close(v, 277.8, 5e-4); return v


@der("DER-NVL72-BW-PERGPU", "TB/s", "HW-GB200NVL72-BW / 72",
     ["HW-GB200NVL72-BW"], "GB200 NVL72 HBM bandwidth per GPU from the rack total")
def der_nvl72_bw_pergpu():
    v = I("HW-GB200NVL72-BW") / 72; assert close(v, 8.0); return v


# ---------------------------------------------------------------------------
# Parameter counts recomputed from config.json (checks the configs we copied).
# ---------------------------------------------------------------------------
def _llama_params(p: str) -> int:
    L, d = int(I(f"MOD-{p}-LAYERS")), int(I(f"MOD-{p}-HIDDEN"))
    nh, nkv, dh = int(I(f"MOD-{p}-HEADS")), int(I(f"MOD-{p}-KVHEADS")), int(I(f"MOD-{p}-HEADDIM"))
    ffn, V = int(I(f"MOD-{p}-FFN")), int(I(f"MOD-{p}-VOCAB"))
    attn = d * (nh * dh) + 2 * d * (nkv * dh) + (nh * dh) * d
    mlp = 3 * d * ffn
    per_layer = attn + mlp + 2 * d          # two RMSNorm weights
    return L * per_layer + 2 * V * d + d    # untied embed + lm_head, final norm


@der("DER-PAR-L8B", "parameters", "L(attn+3·d·ffn+2d) + 2·V·d + d (untied embeddings)",
     ["MOD-L8B-LAYERS", "MOD-L8B-HIDDEN", "MOD-L8B-HEADS", "MOD-L8B-KVHEADS",
      "MOD-L8B-HEADDIM", "MOD-L8B-FFN", "MOD-L8B-VOCAB"],
     "Llama-3.1-8B parameter count from config; equals the safetensors total MOD-L8B-PARAMS")
def der_par_l8b():
    v = _llama_params("L8B"); assert v == I("MOD-L8B-PARAMS"), v; return v


@der("DER-PAR-L70B", "parameters", "same formula as DER-PAR-L8B",
     ["MOD-L70B-LAYERS", "MOD-L70B-HIDDEN", "MOD-L70B-HEADS", "MOD-L70B-KVHEADS",
      "MOD-L70B-HEADDIM", "MOD-L70B-FFN", "MOD-L70B-VOCAB"],
     "Llama-3.1-70B parameter count from config; equals MOD-L70B-PARAMS")
def der_par_l70b():
    v = _llama_params("L70B"); assert v == I("MOD-L70B-PARAMS"), v; return v


def _mixtral(active: bool) -> int:
    L, d = int(I("MOD-MIX-LAYERS")), int(I("MOD-MIX-HIDDEN"))
    nh, nkv = int(I("MOD-MIX-HEADS")), int(I("MOD-MIX-KVHEADS"))
    dh = d // nh
    E = int(I("MOD-MIX-ACTEXP") if active else I("MOD-MIX-EXPERTS"))
    attn = d * nh * dh + 2 * d * nkv * dh + nh * dh * d
    experts = E * 3 * d * int(I("MOD-MIX-FFN"))
    router = d * int(I("MOD-MIX-EXPERTS"))
    return L * (attn + experts + router + 2 * d) + 2 * int(I("MOD-MIX-VOCAB")) * d + d


@der("DER-PAR-MIX", "parameters", "L(attn + E·3·d·ffn + router + 2d) + 2·V·d + d, E = 8",
     ["MOD-MIX-LAYERS", "MOD-MIX-HIDDEN", "MOD-MIX-FFN", "MOD-MIX-EXPERTS", "MOD-MIX-VOCAB"],
     "Mixtral-8x7B total parameters from config; equals MOD-MIX-PARAMS")
def der_par_mix():
    v = _mixtral(False); assert v == I("MOD-MIX-PARAMS"), v; return v


@der("DER-PAR-MIX-ACT", "parameters", "same with E = 2 active experts",
     ["MOD-MIX-ACTEXP", "MOD-MIX-PARAMS"],
     "Mixtral-8x7B active parameters per token from config; Mistral states 12.9B (MOD-MIX-PACT)")
def der_par_mix_act():
    v = _mixtral(True); assert close(v, I("MOD-MIX-PACT"), 2e-3), v; return v


def _qwen3moe(active: bool) -> int:
    L, d = int(I("MOD-Q3MOE-LAYERS")), int(I("MOD-Q3MOE-HIDDEN"))
    nh, nkv, dh = int(I("MOD-Q3MOE-HEADS")), int(I("MOD-Q3MOE-KVHEADS")), int(I("MOD-Q3MOE-HEADDIM"))
    E = int(I("MOD-Q3MOE-ACTEXP") if active else I("MOD-Q3MOE-EXPERTS"))
    attn = d * nh * dh + 2 * d * nkv * dh + nh * dh * d + 2 * dh   # q_norm, k_norm
    experts = E * 3 * d * int(I("MOD-Q3MOE-MOEFFN"))
    router = d * int(I("MOD-Q3MOE-EXPERTS"))
    return L * (attn + experts + router + 2 * d) + 2 * int(I("MOD-Q3MOE-VOCAB")) * d + d


@der("DER-PAR-Q3MOE", "parameters", "L(attn + E·3·d·moe_ffn + router + 2d) + 2·V·d + d, E = 128",
     ["MOD-Q3MOE-LAYERS", "MOD-Q3MOE-HIDDEN", "MOD-Q3MOE-MOEFFN", "MOD-Q3MOE-EXPERTS", "MOD-Q3MOE-VOCAB"],
     "Qwen3-30B-A3B total parameters from config; model card says 30.5B")
def der_par_q3moe():
    v = _qwen3moe(False); assert close(v, I("MOD-Q3MOE-PTOTAL"), 2e-3), v; return v


@der("DER-PAR-Q3MOE-ACT", "parameters", "same with E = 8 active experts",
     ["MOD-Q3MOE-ACTEXP"], "Qwen3-30B-A3B active parameters; model card says 3.3B")
def der_par_q3moe_act():
    v = _qwen3moe(True); assert close(v, I("MOD-Q3MOE-PACT"), 2e-2), v; return v


# ---------------------------------------------------------------------------
# Embedding table, P_mm (dense) and P_always / P_routed (MoE), from config.json.
# All five models have untied embeddings (tie_word_embeddings = false), so the
# LM head is a separate matrix of the same size and counts as a matmul weight.
# ---------------------------------------------------------------------------
def _emb(p: str) -> int:
    return int(I(f"MOD-{p}-VOCAB")) * int(I(f"MOD-{p}-HIDDEN"))


def _make_emb(p: str, expected: int):
    @der(f"DER-EMB-{p}", "parameters", f"MOD-{p}-VOCAB · MOD-{p}-HIDDEN",
         [f"MOD-{p}-VOCAB", f"MOD-{p}-HIDDEN"],
         f"{p} input embedding table (untied; the LM head is a second matrix of the same size)")
    def fn():
        v = _emb(p); assert v == expected, (p, v); return v
    fn.__name__ = f"der_emb_{p.lower()}"
    fn._der["fn"] = fn.__name__
    return fn


for _p, _e in {"L8B": 525_336_576, "L70B": 1_050_673_152, "DSV3": 926_679_040,
               "Q3MOE": 311_164_928, "MIX": 131_072_000}.items():
    globals()[f"der_emb_{_p.lower()}"] = _make_emb(_p, _e)


@der("DER-PMM-L8B", "parameters", "MOD-L8B-PARAMS − DER-EMB-L8B",
     ["MOD-L8B-PARAMS", "DER-EMB-L8B"], "Llama-3.1-8B P_mm: weights read per token (no input embedding)")
def der_pmm_l8b():
    v = I("MOD-L8B-PARAMS") - _emb("L8B"); assert v == 7_504_924_672; return v


@der("DER-PMM-L70B", "parameters", "MOD-L70B-PARAMS − DER-EMB-L70B",
     ["MOD-L70B-PARAMS", "DER-EMB-L70B"], "Llama-3.1-70B P_mm")
def der_pmm_l70b():
    v = I("MOD-L70B-PARAMS") - _emb("L70B"); assert v == 69_503_033_344; return v


@der("DER-WREAD-L8B-BF16", "GB per token", "DER-PMM-L8B · 2 B / 1e9",
     ["DER-PMM-L8B"], "Llama-3.1-8B BF16 weight bytes read per decode step at batch 1")
def der_wread_l8b_bf16():
    v = der_pmm_l8b() * BF16 / GB; assert close(v, 15.01, 1e-3); return v


def _dsv3_parts() -> dict:
    d, L = int(I("MOD-DSV3-HIDDEN")), int(I("MOD-DSV3-LAYERS"))
    nh, qr, kvr = int(I("MOD-DSV3-HEADS")), int(I("MOD-DSV3-QLORA")), int(I("MOD-DSV3-KVLORA"))
    nope, rope, vh = int(I("MOD-DSV3-QKNOPE")), int(I("MOD-DSV3-QKROPE")), int(I("MOD-DSV3-VHEAD"))
    attn = (d * qr + qr                      # q_a_proj + q_a_layernorm
            + qr * nh * (nope + rope)        # q_b_proj
            + d * (kvr + rope) + kvr         # kv_a_proj_with_mqa + kv_a_layernorm
            + kvr * nh * (nope + vh)         # kv_b_proj
            + nh * vh * d)                   # o_proj
    n_dense = int(I("MOD-DSV3-DENSE")); n_moe = L - n_dense
    expert = 3 * d * int(I("MOD-DSV3-MOEFFN"))
    E = int(I("MOD-DSV3-EXPERTS"))
    always = (L * (attn + 2 * d)                              # attention + 2 norms per layer
              + n_dense * 3 * d * int(I("MOD-DSV3-FFN"))      # dense MLP layers
              + n_moe * int(I("MOD-DSV3-SHARED")) * expert    # shared experts
              + n_moe * (E * d + E)                           # router weight + bias
              + _emb("DSV3") + d)                             # LM head + final norm
    routed_total = n_moe * E * expert
    routed_act = n_moe * int(I("MOD-DSV3-ACTEXP")) * expert
    return dict(attn=attn, always=always, routed_total=routed_total, routed_act=routed_act,
                total=always + routed_total + _emb("DSV3"))


@der("DER-PAR-DSV3", "parameters", "MLA attention + dense MLPs + shared + routed experts + routers + embed + LM head (61 layers)",
     ["MOD-DSV3-LAYERS", "MOD-DSV3-HIDDEN", "MOD-DSV3-QLORA", "MOD-DSV3-KVLORA", "MOD-DSV3-EXPERTS", "MOD-DSV3-MOEFFN", "MOD-DSV3-FFN"],
     "DeepSeek-V3 main-model parameters from config (MTP module excluded); model card says 671B")
def der_par_dsv3():
    v = _dsv3_parts()["total"]; assert v == 671_026_419_200 and close(v, I("MOD-DSV3-PTOTAL"), 1e-3); return v


@der("DER-PALW-DSV3", "parameters", "61·(MLA attn + norms) + 3 dense MLPs + 58 shared experts + routers + LM head",
     ["DER-PAR-DSV3"], "DeepSeek-V3 P_always: read for every token (input embedding excluded; LM head 0.93B included)")
def der_palw_dsv3():
    v = _dsv3_parts()["always"]; assert v == 16_190_969_344; return v


@der("DER-PROUT-DSV3-TOT", "parameters", "58 MoE layers · 256 experts · 3·7168·2048",
     ["MOD-DSV3-EXPERTS", "MOD-DSV3-MOEFFN"], "DeepSeek-V3 routed-expert weights, total")
def der_prout_dsv3_tot():
    v = _dsv3_parts()["routed_total"]; assert v == 653_908_770_816; return v


@der("DER-PROUT-DSV3-ACT", "parameters", "58 · 8 active experts · 3·7168·2048",
     ["MOD-DSV3-ACTEXP", "MOD-DSV3-MOEFFN"], "DeepSeek-V3 routed-expert weights used per token")
def der_prout_dsv3_act():
    v = _dsv3_parts()["routed_act"]; assert v == 20_434_649_088; return v


@der("DER-PACT-DSV3", "parameters", "DER-PALW-DSV3 + DER-PROUT-DSV3-ACT",
     ["DER-PALW-DSV3", "DER-PROUT-DSV3-ACT"],
     "DeepSeek-V3 P_act without the input embedding (36.6B; 37.6B with it; card says 37B)")
def der_pact_dsv3():
    v = der_palw_dsv3() + der_prout_dsv3_act()
    assert v == 36_625_618_432 and close(v + _emb("DSV3"), I("MOD-DSV3-PACT"), 2e-2); return v


@der("DER-CKPT-DSV3", "GB", "MOD-DSV3-CKPT-BYTES / 1e9",
     ["MOD-DSV3-CKPT-BYTES"], "DeepSeek-V3 checkpoint on disk: FP8 weights + BF16 parts + scales + 14B MTP module (= 641.3 GiB)")
def der_ckpt_dsv3():
    v = I("MOD-DSV3-CKPT-BYTES") / GB; assert close(v, 688.59, 1e-4); return v


@der("DER-CKPT-DSV3-GIB", "GiB", "MOD-DSV3-CKPT-BYTES / 2^30",
     ["MOD-DSV3-CKPT-BYTES"], "Same checkpoint in GiB (the 641 GiB in BEN-STREAMER-NVME)")
def der_ckpt_dsv3_gib():
    v = I("MOD-DSV3-CKPT-BYTES") / GIB; assert close(v, 641.30, 1e-4); return v


def _moe_generic(p: str, n_experts_key: str, shared: int = 0) -> dict:
    """Qwen3-MoE and Mixtral: every layer is MoE, no shared experts, untied head."""
    L, d = int(I(f"MOD-{p}-LAYERS")), int(I(f"MOD-{p}-HIDDEN"))
    nh, nkv = int(I(f"MOD-{p}-HEADS")), int(I(f"MOD-{p}-KVHEADS"))
    dh = int(INPUTS.get(f"MOD-{p}-HEADDIM", d // nh))
    qknorm = 2 * dh if p == "Q3MOE" else 0
    attn = d * nh * dh + 2 * d * nkv * dh + nh * dh * d + qknorm
    ffn = int(I(f"MOD-{p}-MOEFFN")) if p == "Q3MOE" else int(I(f"MOD-{p}-FFN"))
    expert = 3 * d * ffn
    E = int(I(n_experts_key))
    always = L * (attn + 2 * d + d * E) + _emb(p) + d
    return dict(always=always, routed_total=L * E * expert,
                routed_act=L * int(I(f"MOD-{p}-ACTEXP")) * expert)


@der("DER-PALW-Q3MOE", "parameters", "48·(attn + norms + router) + LM head + final norm",
     ["MOD-Q3MOE-LAYERS", "MOD-Q3MOE-HIDDEN", "MOD-Q3MOE-EXPERTS"],
     "Qwen3-30B-A3B P_always (no shared experts, no dense layers; LM head 0.31B included)")
def der_palw_q3moe():
    v = _moe_generic("Q3MOE", "MOD-Q3MOE-EXPERTS")["always"]; assert v == 1_229_928_448; return v


@der("DER-PROUT-Q3MOE-TOT", "parameters", "48 · 128 · 3·2048·768", ["MOD-Q3MOE-EXPERTS", "MOD-Q3MOE-MOEFFN"],
     "Qwen3-30B-A3B routed-expert weights, total")
def der_prout_q3moe_tot():
    v = _moe_generic("Q3MOE", "MOD-Q3MOE-EXPERTS")["routed_total"]; assert v == 28_991_029_248; return v


@der("DER-PROUT-Q3MOE-ACT", "parameters", "48 · 8 · 3·2048·768", ["MOD-Q3MOE-ACTEXP", "MOD-Q3MOE-MOEFFN"],
     "Qwen3-30B-A3B routed-expert weights per token")
def der_prout_q3moe_act():
    v = _moe_generic("Q3MOE", "MOD-Q3MOE-EXPERTS")["routed_act"]; assert v == 1_811_939_328; return v


@der("DER-PACT-Q3MOE", "parameters", "DER-PALW-Q3MOE + DER-PROUT-Q3MOE-ACT", ["DER-PALW-Q3MOE", "DER-PROUT-Q3MOE-ACT"],
     "Qwen3-30B-A3B P_act without the input embedding (3.04B; 3.35B with it; card says 3.3B)")
def der_pact_q3moe():
    v = der_palw_q3moe() + der_prout_q3moe_act(); assert v == 3_041_867_776; return v


@der("DER-PALW-MIX", "parameters", "32·(attn + norms + router) + LM head + final norm",
     ["MOD-MIX-LAYERS", "MOD-MIX-HIDDEN", "MOD-MIX-EXPERTS"], "Mixtral-8x7B P_always (LM head 0.13B included)")
def der_palw_mix():
    v = _moe_generic("MIX", "MOD-MIX-EXPERTS")["always"]; assert v == 1_474_564_096; return v


@der("DER-PROUT-MIX-TOT", "parameters", "32 · 8 · 3·4096·14336", ["MOD-MIX-EXPERTS", "MOD-MIX-FFN"],
     "Mixtral-8x7B routed-expert weights, total")
def der_prout_mix_tot():
    v = _moe_generic("MIX", "MOD-MIX-EXPERTS")["routed_total"]; assert v == 45_097_156_608; return v


@der("DER-PROUT-MIX-ACT", "parameters", "32 · 2 · 3·4096·14336", ["MOD-MIX-ACTEXP", "MOD-MIX-FFN"],
     "Mixtral-8x7B routed-expert weights per token")
def der_prout_mix_act():
    v = _moe_generic("MIX", "MOD-MIX-EXPERTS")["routed_act"]; assert v == 11_274_289_152; return v


@der("DER-PACT-MIX", "parameters", "DER-PALW-MIX + DER-PROUT-MIX-ACT", ["DER-PALW-MIX", "DER-PROUT-MIX-ACT"],
     "Mixtral-8x7B P_act without the input embedding (12.75B; 12.88B with it; Mistral says 12.9B)")
def der_pact_mix():
    v = der_palw_mix() + der_prout_mix_act(); assert v == 12_748_853_248; return v



# ---------------------------------------------------------------------------
# KV cache bytes per token at BF16 (b_kv = 2).
# GQA/MHA: 2 · L · n_kv · d_h · b_kv.  MLA: (kv_lora_rank + qk_rope_head_dim) · L · b_kv.
# ---------------------------------------------------------------------------
def _kv_gqa(p: str, head_dim: int | None = None) -> float:
    dh = head_dim if head_dim is not None else I(f"MOD-{p}-HEADDIM")
    return 2 * I(f"MOD-{p}-LAYERS") * I(f"MOD-{p}-KVHEADS") * dh * BF16


@der("DER-KV-L8B", "bytes/token", "2 · 32 · 8 · 128 · 2",
     ["MOD-L8B-LAYERS", "MOD-L8B-KVHEADS", "MOD-L8B-HEADDIM"],
     "Llama-3.1-8B KV cache per token at BF16 (= 128 KiB)")
def der_kv_l8b():
    v = _kv_gqa("L8B"); assert v == 131_072 == 128 * KIB; return v


@der("DER-KV-L70B", "bytes/token", "2 · 80 · 8 · 128 · 2",
     ["MOD-L70B-LAYERS", "MOD-L70B-KVHEADS", "MOD-L70B-HEADDIM"],
     "Llama-3.1-70B KV cache per token at BF16 (= 320 KiB)")
def der_kv_l70b():
    v = _kv_gqa("L70B"); assert v == 327_680 == 320 * KIB; return v


@der("DER-KV-Q3MOE", "bytes/token", "2 · 48 · 4 · 128 · 2",
     ["MOD-Q3MOE-LAYERS", "MOD-Q3MOE-KVHEADS", "MOD-Q3MOE-HEADDIM"],
     "Qwen3-30B-A3B KV cache per token at BF16 (= 96 KiB)")
def der_kv_q3moe():
    v = _kv_gqa("Q3MOE"); assert v == 98_304 == 96 * KIB; return v


@der("DER-KV-MIX", "bytes/token", "2 · 32 · 8 · (4096/32) · 2",
     ["MOD-MIX-LAYERS", "MOD-MIX-KVHEADS", "MOD-MIX-HIDDEN", "MOD-MIX-HEADS"],
     "Mixtral-8x7B KV cache per token at BF16 (= 128 KiB); head_dim = hidden/heads, not in config")
def der_kv_mix():
    v = _kv_gqa("MIX", head_dim=I("MOD-MIX-HIDDEN") / I("MOD-MIX-HEADS"))
    assert v == 131_072; return v


@der("DER-KV-DSV3", "bytes/token", "(kv_lora_rank + qk_rope_head_dim) · L · 2 = (512 + 64) · 61 · 2",
     ["MOD-DSV3-KVLORA", "MOD-DSV3-QKROPE", "MOD-DSV3-LAYERS"],
     "DeepSeek-V3 MLA cache per token at BF16: one compressed latent plus the shared RoPE key per layer, "
     "no factor 2 for K and V; 61 main layers, MTP module excluded (= 68.6 KiB)")
def der_kv_dsv3():
    v = (I("MOD-DSV3-KVLORA") + I("MOD-DSV3-QKROPE")) * I("MOD-DSV3-LAYERS") * BF16
    assert v == 70_272; return v


@der("DER-KV-DSV3-MHA", "bytes/token", "L · n_h · (qk_nope + qk_rope + v_head) · 2 = 61 · 128 · 320 · 2",
     ["MOD-DSV3-LAYERS", "MOD-DSV3-HEADS", "MOD-DSV3-QKNOPE", "MOD-DSV3-QKROPE", "MOD-DSV3-VHEAD"],
     "What DeepSeek-V3 would cache per token at BF16 if it stored full per-head K and V (no MLA); "
     "for comparison only")
def der_kv_dsv3_mha():
    v = I("MOD-DSV3-LAYERS") * I("MOD-DSV3-HEADS") * (
        I("MOD-DSV3-QKNOPE") + I("MOD-DSV3-QKROPE") + I("MOD-DSV3-VHEAD")) * BF16
    assert v == 4_997_120; return v


@der("DER-KV-DSV3-RATIO", "ratio", "DER-KV-DSV3-MHA / DER-KV-DSV3",
     ["DER-KV-DSV3-MHA", "DER-KV-DSV3"], "MLA cache reduction factor for DeepSeek-V3 against full MHA K/V")
def der_kv_dsv3_ratio():
    v = der_kv_dsv3_mha() / der_kv_dsv3(); assert close(v, 71.1, 1e-3), v; return v


@der("DER-KVREQ-L8B-128K", "GB", "DER-KV-L8B · 131,072 tokens / 1e9",
     ["DER-KV-L8B"], "Llama-3.1-8B KV for one 128K-token (131,072) sequence at BF16 (= 16 GiB)")
def der_kvreq_l8b_128k():
    v = der_kv_l8b() * 131_072 / GB; assert close(v, 17.18, 1e-3); return v


@der("DER-KVREQ-L70B-128K", "GB", "DER-KV-L70B · 131,072 tokens / 1e9",
     ["DER-KV-L70B"], "Llama-3.1-70B KV for one 128K-token sequence at BF16 (= 40 GiB); "
     "agrees with the 42 GB in PAP-KVWALL-KV128K")
def der_kvreq_l70b_128k():
    v = der_kv_l70b() * 131_072 / GB; assert close(v, 42.95, 1e-3); return v


@der("DER-KV-L8B-B128-S1024", "GB", "DER-KV-L8B · 128 · 1024 / 1e9",
     ["DER-KV-L8B"], "Llama-3.1-8B KV for batch 128 × 1,024 tokens at BF16; "
     "checks the ml-engineering repo claim of about 17.2 GB")
def der_kv_l8b_b128_s1024():
    v = der_kv_l8b() * 128 * 1024 / GB; assert close(v, 17.18, 1e-3); return v


# ---------------------------------------------------------------------------
# Weight bytes at BF16, FP8 and FP4 (FP4 without scale overhead).
# ---------------------------------------------------------------------------
WEIGHT_MODELS = {
    # model: (param ID, expected GB at BF16)
    "L8B": ("MOD-L8B-PARAMS", 16.06),
    "L70B": ("MOD-L70B-PARAMS", 141.11),
    "DSV3": ("MOD-DSV3-PTOTAL", 1342.0),
    "Q3MOE": ("MOD-Q3MOE-PTOTAL", 61.0),
    "MIX": ("MOD-MIX-PARAMS", 93.41),
}
PRECISIONS = {"BF16": BF16, "FP8": FP8, "FP4": FP4}


def _make_weight(model: str, pid: str, exp_bf16: float, prec: str, b: float):
    @der(f"DER-W-{model}-{prec}", "GB", f"{pid} · {b} B / 1e9", [pid],
         f"{model} weight bytes at {prec}" + (" (no block-scale overhead)" if prec == "FP4" else ""))
    def fn():
        v = I(pid) * b / GB
        assert close(v, exp_bf16 * b / BF16, 1e-3), (model, prec, v)
        return v
    fn.__name__ = f"der_w_{model.lower()}_{prec.lower()}"
    fn._der["fn"] = fn.__name__
    return fn


for _m, (_pid, _exp) in WEIGHT_MODELS.items():
    for _p, _b in PRECISIONS.items():
        globals()[f"der_w_{_m.lower()}_{_p.lower()}"] = _make_weight(_m, _pid, _exp, _p, _b)


@der("DER-NVFP4-BPV", "bytes/value", "BEN-NVFP4-BITS / 8",
     ["BEN-NVFP4-BITS"], "NVFP4 storage per value including scales (4.5 bits per NVIDIA)")
def der_nvfp4_bpv():
    v = I("BEN-NVFP4-BITS") / 8; assert v == 0.5625; return v


@der("DER-MXFP4-BPV", "bytes/value", "(4 bits + 8-bit E8M0 scale / 32 values) / 8",
     [], "MXFP4 storage per value with one 8-bit scale per 32 values (OCP MX format); "
     "checks the ml-engineering repo claim of 0.53125")
def der_mxfp4_bpv():
    v = (4 + 8 / 32) / 8; assert v == 0.53125; return v


@der("DER-W-L70B-NVFP4", "GB", "MOD-L70B-PARAMS · DER-NVFP4-BPV / 1e9",
     ["MOD-L70B-PARAMS", "DER-NVFP4-BPV"], "Llama-3.1-70B weights in NVFP4 including scales")
def der_w_l70b_nvfp4():
    v = I("MOD-L70B-PARAMS") * der_nvfp4_bpv() / GB; assert close(v, 39.69, 1e-3); return v


# ---------------------------------------------------------------------------
# Decode ceilings on one H100 SXM at batch 1: tokens/s per request <=
# BW / (P_mm · b) for dense, BW / (P_act without embedding · b) for MoE. Weights only; KV reads and overheads ignored. Models that
# do not fit in 80 GB are shown as a bandwidth bound, not a deployable number.
# ---------------------------------------------------------------------------
DECODE_CASES = {
    # id suffix: (weights-read function, bytes per weight, expected tokens/s)
    "L8B-BF16": ("der_pmm_l8b", BF16, 223.19),
    "L8B-FP8": ("der_pmm_l8b", FP8, 446.37),
    "L70B-BF16": ("der_pmm_l70b", BF16, 24.10),
    "L70B-FP8": ("der_pmm_l70b", FP8, 48.20),
    "Q3MOE-BF16": ("der_pact_q3moe", BF16, 550.65),
    "MIX-BF16": ("der_pact_mix", BF16, 131.39),
}


def _make_decode(case: str, src: str, b: float, expected: float):
    sid = src.replace("der_", "DER-").replace("_", "-").upper()
    @der(f"DER-DEC-H100-{case}", "tokens/s per request",
         f"HW-H100SXM-BW · 1e12 / ({sid} · {b} B)", ["HW-H100SXM-BW", sid],
         f"Batch-1 decode ceiling on one H100 SXM, {case}: weights read per token only "
         "(P_mm for dense, P_act without the input embedding for MoE); KV reads ignored. "
         "Models over 80 GB do not fit on one H100: treat as a bandwidth bound only")
    def fn():
        v = I("HW-H100SXM-BW") * 1e12 / (globals()[src]() * b)
        assert close(v, expected, 1e-3), (case, v)
        return v
    fn.__name__ = f"der_dec_h100_{case.lower().replace('-', '_')}"
    fn._der["fn"] = fn.__name__
    return fn


for _c, (_pid, _b, _e) in DECODE_CASES.items():
    globals()[f"der_dec_h100_{_c.lower().replace('-', '_')}"] = _make_decode(_c, _pid, _b, _e)


def _dsv3_bytes_per_token_fp8() -> float:
    """DeepSeek-V3 bytes read per token at batch 1 in the FP8 checkpoint.
    DeepSeek's reference inference/model.py keeps the LM head
    (ColumnParallelLinear with the default BF16 dtype) and the router Gate weight
    in BF16; every other matmul weight is FP8. Block scales and norms ignored.
    = DER-PACT-DSV3 * 1 B + (LM head + routers) * 1 extra byte."""
    d, E = int(I("MOD-DSV3-HIDDEN")), int(I("MOD-DSV3-EXPERTS"))
    n_moe = int(I("MOD-DSV3-LAYERS")) - int(I("MOD-DSV3-DENSE"))
    bf16_part = _emb("DSV3") + n_moe * E * d          # LM head + router weights
    return der_pact_dsv3() * FP8 + bf16_part * (BF16 - FP8)


@der("DER-DEC-H100-DSV3-FP8", "tokens/s per request",
     "HW-H100SXM-BW · 1e12 / (DER-PACT-DSV3 · 1 B + (DER-EMB-DSV3 + routers) · 1 B)",
     ["HW-H100SXM-BW", "DER-PACT-DSV3", "DER-EMB-DSV3", "MOD-DSV3-EXPERTS", "MOD-DSV3-HIDDEN"],
     "Batch-1 decode ceiling on one H100 SXM, DSV3-FP8 checkpoint: active weights in FP8 except "
     "the LM head and router weights, which DeepSeek's reference code keeps in BF16 (37.66 GB per "
     "token); KV reads ignored. The model does not fit on one H100: a bandwidth bound only. "
     "Corrected in S3 from 91.47 (which counted the LM head at 1 byte)")
def der_dec_h100_dsv3_fp8():
    v = I("HW-H100SXM-BW") * 1e12 / _dsv3_bytes_per_token_fp8()
    assert close(v, 88.96, 1e-3), v
    return v


# ---------------------------------------------------------------------------
# Checks on published system and benchmark numbers.
# ---------------------------------------------------------------------------
@der("DER-DS-HITRATE", "%", "SYS-DS-HIT-TOK / SYS-DS-INPUT-TOK · 100",
     ["SYS-DS-HIT-TOK", "SYS-DS-INPUT-TOK"], "DeepSeek KV-cache hit rate; DeepSeek prints 56.3%")
def der_ds_hitrate():
    v = I("SYS-DS-HIT-TOK") / I("SYS-DS-INPUT-TOK") * 100; assert close(v, 56.25, 1e-3); return v


@der("DER-DS-GPUS", "GPUs", "SYS-DS-COST-DAY / SYS-DS-GPUHR-PRICE / 24",
     ["SYS-DS-COST-DAY", "SYS-DS-GPUHR-PRICE"],
     "Average H800 GPUs implied by DeepSeek's daily cost; equals 226.75 nodes × 8")
def der_ds_gpus():
    v = I("SYS-DS-COST-DAY") / I("SYS-DS-GPUHR-PRICE") / 24
    assert close(v, I("SYS-DS-NODES-AVG") * 8, 1e-9), v
    return v


@der("DER-DS-MARGIN", "%", "(SYS-DS-REV-DAY − SYS-DS-COST-DAY) / SYS-DS-COST-DAY · 100",
     ["SYS-DS-REV-DAY", "SYS-DS-COST-DAY"], "DeepSeek theoretical cost profit margin; DeepSeek prints 545%")
def der_ds_margin():
    v = (I("SYS-DS-REV-DAY") - I("SYS-DS-COST-DAY")) / I("SYS-DS-COST-DAY") * 100
    assert close(v, 545.5, 1e-3); return v


@der("DER-DS-DEC-PERGPU", "output tokens/s per GPU", "SYS-DS-DEC-NODE / 8",
     ["SYS-DS-DEC-NODE"], "DeepSeek decode throughput per H800 GPU")
def der_ds_dec_pergpu():
    v = I("SYS-DS-DEC-NODE") / 8; assert v == 1850; return v


@der("DER-DS-PRE-PERGPU", "input tokens/s per GPU", "SYS-DS-PRE-NODE / 8",
     ["SYS-DS-PRE-NODE"], "DeepSeek prefill throughput per H800 GPU (cache hits included)")
def der_ds_pre_pergpu():
    v = I("SYS-DS-PRE-NODE") / 8; assert close(v, 9212.5); return v


@der("DER-NCCL-BUSBW-8", "factor", "2 · (n − 1) / n, n = 8", [],
     "NCCL all-reduce bus-bandwidth factor for 8 ranks (nccl-tests definition)")
def der_nccl_busbw_8():
    v = 2 * (8 - 1) / 8; assert v == 1.75; return v


@der("DER-MLP-L8B-INT-RATE", "tokens/s per request", "1000 / SLO-L8B-INT-TPOT",
     ["SLO-L8B-INT-TPOT"], "Per-user rate implied by the MLPerf Llama-3.1-8B interactive TPOT limit")
def der_mlp_l8b_int_rate():
    v = 1000 / I("SLO-L8B-INT-TPOT"); assert close(v, 33.33, 1e-3); return v


@der("DER-MLP-405B-INT-RATE", "tokens/s per request", "1000 / SLO-405B-INT-TPOT",
     ["SLO-405B-INT-TPOT"], "Per-user rate implied by the MLPerf Llama-3.1-405B interactive TPOT limit; "
     "matches the 12.5 tokens/s per user NVIDIA quotes")
def der_mlp_405b_int_rate():
    v = 1000 / I("SLO-405B-INT-TPOT"); assert v == 12.5; return v


@der("DER-FA3-UTIL", "%", "PAP-FA3-FP16 / HW-H100SXM-BF16 · 100",
     ["PAP-FA3-FP16", "HW-H100SXM-BF16"], "FlashAttention-3 FP16 share of H100 SXM dense peak; paper says 75%")
def der_fa3_util():
    v = I("PAP-FA3-FP16") / I("HW-H100SXM-BF16") * 100; assert close(v, 74.79, 1e-3); return v


@der("DER-H800-GMEM-NS", "ns", "PAP-H800-GMEM-LAT / (PAP-H800PCIE-CLK / 1000)",
     ["PAP-H800-GMEM-LAT", "PAP-H800PCIE-CLK"],
     "H800 PCIe global-memory (HBM2e) load latency in ns, from the paper's cycle count at its max clock")
def der_h800_gmem_ns():
    v = I("PAP-H800-GMEM-LAT") / (I("PAP-H800PCIE-CLK") / 1000); assert close(v, 373.8, 1e-3); return v


@der("DER-FA4-UTIL", "%", "PAP-FA4-BF16 / HW-B200-BF16 · 100",
     ["PAP-FA4-BF16", "HW-B200-BF16"],
     "FlashAttention-4 share of HGX B200 dense BF16 peak; paper says 71% (its peak may be a different SKU)")
def der_fa4_util():
    v = I("PAP-FA4-BF16") / I("HW-B200-BF16") * 100; assert close(v, 71.69, 1e-3); return v


# ---------------------------------------------------------------------------
# Writers: add chNN_<name>() functions below this line.
# ---------------------------------------------------------------------------


# ===========================================================================
# Chapter 3. The roofline: bandwidth and capacity (pilot)
# One asserting function per group of DER-CH03-* rows in
# sources/derived/ch03.md. Every Worked numbers value, numeric self-check
# answer and figure label comes from here.
# ===========================================================================
def _matmul_intensity(m: float, k: float, n: float, b: float) -> float:
    """FLOP/byte of an (m x k)(k x n) matmul that reads both inputs once and
    writes the output once, all at b bytes per element: 2mnk / (b(mk + kn + mn))."""
    return 2 * m * n * k / (b * (m * k + k * n + m * n))


def _usable(hbm_id: str) -> float:
    return I(hbm_id) * (1 - I("CONV-USABLE-15"))


def _ceiling(bw_id: str, gb_per_token: float) -> float:
    """Batch-1 decode ceiling, tokens/s per request: BW / bytes per token."""
    return I(bw_id) * 1e3 / gb_per_token


def ch03_ridges():
    """DER-RIDGE-H100SXM (295), DER-RIDGE-H100SXM-FP8 (591), DER-RIDGE-H200SXM
    (206), DER-RIDGE-B200 (281): the values quoted in Section 3.2."""
    h100 = I("HW-H100SXM-BF16") / I("HW-H100SXM-BW")
    h100_8 = I("HW-H100SXM-FP8") / I("HW-H100SXM-BW")
    h200 = I("HW-H200SXM-BF16") / I("HW-H200SXM-BW")
    b200 = I("HW-B200-BF16") / I("HW-B200-BW")
    assert [round(x) for x in (h100, h100_8, h200, b200)] == [295, 591, 206, 281]
    return h100


def ch03_puzzle():
    """DER-CH03-FLOPTOK-L8B (15.01 GFLOP), DER-CH03-COMPCEIL-H100-L8B (65,923
    tokens/s), DER-CH03-PUZZLE-RATIO (295.4, equal to the BF16 ridge)."""
    flop = 2 * der_pmm_l8b() / 1e9
    comp = I("HW-H100SXM-BF16") * 1e12 / (2 * der_pmm_l8b())
    ratio = comp / der_dec_h100_l8b_bf16()
    assert close(flop, 15.01, 1e-3) and close(comp, 65_923, 1e-3)
    assert close(ratio, ch03_ridges(), 1e-9) and round(ratio, 1) == 295.4
    return ratio


def ch03_decode_ceilings_l8b():
    """Worked numbers. DER-DEC-H100-L8B-BF16 (223.2), DER-CH03-DEC-H200-L8B-BF16
    (319.8), DER-CH03-DEC-B200-L8B-BF16 (533.0), DER-DEC-H100-L8B-FP8 (446.4)."""
    gb = der_pmm_l8b() * BF16 / GB
    vals = [_ceiling("HW-H100SXM-BW", gb), _ceiling("HW-H200SXM-BW", gb),
            _ceiling("HW-B200-BW", gb), _ceiling("HW-H100SXM-BW", gb / 2)]
    assert close(gb, 15.01, 1e-3)
    assert [round(v, 1) for v in vals] == [223.2, 319.8, 533.0, 446.4], vals
    return vals[0]


def ch03_tpot_floor():
    """DER-CH03-TPOT-H100-L8B-BF16: weight-read time per decode step, 4.481 ms."""
    v = der_pmm_l8b() * BF16 / (I("HW-H100SXM-BW") * 1e12) * 1e3
    assert round(v, 3) == 4.481, v
    return v


def ch03_prefill_per_token():
    """DER-CH03-PREFILL-PERTOK: matmul time per prompt token at peak BF16,
    counting every matmul weight for every token, 15.17 µs. Ratio to the TPOT
    floor = DER-CH03-PUZZLE-RATIO."""
    v = 2 * der_pmm_l8b() / (I("HW-H100SXM-BF16") * 1e12) * 1e6
    assert round(v, 2) == 15.17 and close(ch03_tpot_floor() * 1e3 / v, ch03_puzzle(), 1e-9)
    return v


def ch03_prefill_intensity():
    """DER-CH03-I-FFNUP-S2048 (1,247) and DER-CH03-I-PREFILL-KV (585): exact
    intensity of Llama-3.1-8B weight matmuls at s_in = 2,048, BF16."""
    d, f = I("MOD-L8B-HIDDEN"), I("MOD-L8B-FFN")
    nkv = I("MOD-L8B-KVHEADS") * I("MOD-L8B-HEADDIM")
    up = _matmul_intensity(2048, d, f, BF16)
    kv = _matmul_intensity(2048, d, nkv, BF16)
    assert round(up) == 1247 and round(kv) == 585
    return up


def ch03_flashattention_band():
    """DER-CH03-I-FA-HI (1,024) and DER-CH03-I-FA-LO (120.5): one attention head
    in prefill, S = 2,048, no causal mask, BF16. Read once: I = S/2. K and V
    re-read per block of PAP-FA2-BLOCK query rows: I = B_r S / (S + B_r)."""
    S, dh, br = 2048, I("MOD-L8B-HEADDIM"), I("PAP-FA2-BLOCK")
    flops = 4 * S**2 * dh
    hi = flops / (4 * S * dh * BF16)
    lo = flops / ((S / br) * 2 * S * dh * BF16 + 2 * S * dh * BF16)
    assert hi == 1024 and round(lo, 1) == 120.5
    return hi


def ch03_decode_intensity():
    """DER-CH03-I-B1-BF16 (1), DER-CH03-I-B64-BF16 (64), DER-CH03-I-B64-FP8 (128)
    from 2B/b; DER-CH03-I-FFNUP-B64 (62.7) exact; DER-CH03-I-ATTN-DEC (4) =
    2 (n_h / n_kv) / b_kv."""
    i1, i64, i64_8 = 2 * 1 / BF16, 2 * 64 / BF16, 2 * 64 / FP8
    exact = _matmul_intensity(64, I("MOD-L8B-HIDDEN"), I("MOD-L8B-FFN"), BF16)
    attn = 2 * (I("MOD-L8B-HEADS") / I("MOD-L8B-KVHEADS")) / BF16
    assert (i1, i64, i64_8, attn) == (1, 64, 128, 4) and round(exact, 1) == 62.7
    return exact


def ch03_moe_and_70b_bytes():
    """Bytes read per token at batch 1. DER-CH03-WREAD-Q3MOE-BF16 (6.08 GB),
    DER-CH03-WREAD-DSV3-FP8 (37.66 GB; LM head and routers in BF16),
    DER-CH03-WREAD-L70B-FP8 (69.50 GB)."""
    q3 = der_pact_q3moe() * BF16 / GB
    ds = _dsv3_bytes_per_token_fp8() / GB
    l70 = der_pmm_l70b() * FP8 / GB
    assert round(q3, 2) == 6.08 and round(ds, 2) == 37.66 and round(l70, 2) == 69.50
    return ds


def ch03_fig2_ceilings():
    """Figure 3.2 labels (tokens/s per request, batch 1).
    DER-CH03-DEC-H200-Q3MOE-BF16 (789), DER-CH03-DEC-B200-Q3MOE-BF16 (1,315),
    DER-CH03-DEC-H200-DSV3-FP8 (127), DER-CH03-DEC-B200-DSV3-FP8 (212),
    DER-CH03-DEC-H200-L70B-FP8 (69.1), DER-CH03-DEC-B200-L70B-FP8 (115.1).
    H100 values are DER-DEC-H100-Q3MOE-BF16, -DSV3-FP8 and -L70B-FP8."""
    q3, ds, l70 = (der_pact_q3moe() * BF16 / GB, _dsv3_bytes_per_token_fp8() / GB,
                   der_pmm_l70b() * FP8 / GB)
    got = [round(_ceiling("HW-H200SXM-BW", q3)), round(_ceiling("HW-B200-BW", q3)),
           round(_ceiling("HW-H200SXM-BW", ds)), round(_ceiling("HW-B200-BW", ds)),
           round(_ceiling("HW-H200SXM-BW", l70), 1), round(_ceiling("HW-B200-BW", l70), 1)]
    assert got == [789, 1315, 127, 212, 69.1, 115.1], got
    assert round(der_dec_h100_dsv3_fp8()) == 89
    return got[-1]


def ch03_batching_kv():
    """Section 3.5. Llama-3.1-8B BF16 on H100 at B = 64, S = 2,048:
    DER-CH03-KVREAD-B64-S2K (17.18 GB of KV per step), DER-CH03-TKV-B64-S2K
    (5.13 ms to read it), DER-CH03-RATE-B64-S2K (104 tokens/s per request,
    weights + KV, both memory reads). DER-CH03-SEQ-2K-H100 (193 sequences of
    2,048 tokens fit in the 51.9 GB of KV room)."""
    kv_gb = 64 * 2048 * der_kv_l8b() / GB
    t_kv = kv_gb / I("HW-H100SXM-BW")                       # ms
    rate = 1e3 / (ch03_tpot_floor() + t_kv)
    seqs = ch03_usable_memory() * GB // (2048 * der_kv_l8b())
    assert round(kv_gb, 2) == 17.18 and round(t_kv, 2) == 5.13 and round(rate) == 104
    assert seqs == 193 and seqs < ch03_batch_at_ridge()
    return seqs


def ch03_batch_at_ridge():
    """DER-CH03-BMAX-H100: batch where 2B/b meets the ridge, B = I* b / 2 = 295
    at BF16 and at FP8 on H100."""
    bf16 = ch03_ridges() * BF16 / 2
    fp8 = I("HW-H100SXM-FP8") / I("HW-H100SXM-BW") * FP8 / 2
    assert round(bf16) == 295 and round(fp8) == 295
    return bf16


def ch03_core_law_worked_use():
    """Core law L4 worked use: B = 64, BF16, H100. DER-CH03-MEMBOUND-B64 (4.6x
    below the ridge), DER-CH03-TCOMP-B64 (0.97 ms of maths), DER-CH03-TSUM-B64
    (5.45 ms, the wrong sum)."""
    ratio = ch03_ridges() / 64
    t_comp = 64 * 2 * der_pmm_l8b() / (I("HW-H100SXM-BF16") * 1e12) * 1e3
    t_mem = ch03_tpot_floor()
    assert round(ratio, 1) == 4.6 and round(t_comp, 2) == 0.97
    assert max(t_comp, t_mem) == t_mem and round(t_comp + t_mem, 2) == 5.45
    return ratio


def ch03_usable_memory():
    """DER-CH03-USABLE-H100 (68 GB), DER-CH03-KVROOM-H100-L8B (51.9 GB),
    DER-CH03-OVH-B200 (27 GB held back on a 180 GB B200 at 15%)."""
    usable = _usable("HW-H100SXM-HBM")
    room = usable - der_w_l8b_bf16()
    ovh_b200 = I("HW-B200-HBM") * I("CONV-USABLE-15")
    assert usable == 68.0 and round(room, 1) == 51.9 and ovh_b200 == 27.0
    return room


def ch03_fits_70b():
    """Section 3.6 and Figure 3.4, Llama-3.1-70B on H100s (per-GPU weights).
    DER-CH03-OVER-70B-BF16 (73.1 GB over usable on one GPU),
    DER-CH03-OVER-70B-FP8 (2.6 GB over), DER-CH03-W70B-2GPU (70.6 GB each at BF16),
    DER-CH03-W70B-3GPU (47.0 GB), DER-CH03-KVROOM-70B-3GPU (21.0 GB),
    DER-CH03-W70B-4GPU (35.3 GB; also FP8 on two), DER-CH03-KVROOM-70B-4GPU (32.7 GB).
    Three GPUs is not a valid tensor-parallel degree: 64 query heads and 8 KV
    heads do not divide by 3."""
    usable = _usable("HW-H100SXM-HBM")
    bf16, fp8 = der_w_l70b_bf16(), der_w_l70b_fp8()
    assert round(bf16 - usable, 1) == 73.1 and round(fp8 - usable, 1) == 2.6
    assert bf16 / 2 > usable and round(bf16 / 2, 1) == 70.6
    assert round(bf16 / 3, 1) == 47.0 and round(usable - bf16 / 3, 1) == 21.0
    assert round(bf16 / 4, 1) == 35.3 and round(usable - bf16 / 4, 1) == 32.7
    assert close(fp8 / 2, bf16 / 4, 1e-12)
    heads, kvh = I("MOD-L70B-HEADS"), I("MOD-L70B-KVHEADS")
    assert heads % 3 and kvh % 3 and not heads % 4 and not kvh % 4
    return usable - bf16 / 4


def ch03_selfcheck1_ridge_h200():
    """Self-check 1: H200 BF16 ridge 206; I = 250 is compute-bound there and
    memory-bound on H100."""
    v = I("HW-H200SXM-BF16") / I("HW-H200SXM-BW")
    assert round(v) == 206 and v < 250 < ch03_ridges()
    return v


def ch03_selfcheck2_l70b_fp8_h200():
    """Self-check 2: DER-CH03-DEC-H200-L70B-FP8 (69 tokens/s per request);
    DER-CH03-USABLE-H200 (119.85 GB); DER-CH03-KVROOM-H200-L70B-FP8 (49.3 GB)."""
    v = _ceiling("HW-H200SXM-BW", der_pmm_l70b() * FP8 / GB)
    usable = _usable("HW-H200SXM-HBM")
    room = usable - der_w_l70b_fp8()
    assert round(v) == 69 and round(usable, 2) == 119.85 and round(room, 1) == 49.3
    return v


def ch03_selfcheck3_h200_count():
    """Self-check 3: DER-CH03-H200-GPUS-L70B-BF16 = 2. One H200 is 21.3 GB
    short; two hold 70.6 GB each with 49.3 GB of KV room, and 2 divides both 64
    query heads and 8 KV heads."""
    usable = _usable("HW-H200SXM-HBM")
    w = der_w_l70b_bf16()
    n = math.ceil(w / usable)
    assert n == 2 and round(w - usable, 1) == 21.3 and round(usable - w / 2, 1) == 49.3
    assert I("MOD-L70B-HEADS") % n == 0 and I("MOD-L70B-KVHEADS") % n == 0
    return n


def ch03_selfcheck4_fp8_ridge_batch_h200():
    """Self-check 4: DER-CH03-RIDGE-H200-FP8 (412) and DER-CH03-BMAX-H200-FP8
    (B = 206): below it the memory term of the max() sets the step time."""
    ridge = I("HW-H200SXM-FP8") / I("HW-H200SXM-BW")
    b = ridge * FP8 / 2
    assert round(ridge) == 412 and round(b) == 206
    return b


def ch03_selfcheck5_energy():
    """Self-check 5 and Core law L5. DER-CH03-E-WEIGHT (325-650 pJ per BF16
    weight from DRAM, a quarter of a 64-bit access), DER-CH03-E-FMA (1.5 pJ,
    FP16 multiply + add), DER-CH03-E-RATIO (217-433, quoted as about 220-430x)."""
    lo = I("PAP-HOROWITZ-DRAM:lo") * 16 / 64
    hi = I("PAP-HOROWITZ-DRAM:hi") * 16 / 64
    fma = I("PAP-HOROWITZ-FMUL16") + I("PAP-HOROWITZ-FADD16")
    assert (lo, hi) == (325, 650) and close(fma, 1.5, 1e-9)
    assert round(lo / fma) == 217 and round(hi / fma) == 433
    return hi / fma


# ---------------------------------------------------------------------------
# Harness
# ---------------------------------------------------------------------------
# der_* (core rows), chNN_* (Book 2 chapters), app_* (shared appendices, shared/),
# b1chNN_* (Book 1 chapters, namespaced so they never collide with Book 2's chNN_*).
_PATTERN = re.compile(r"^(der_|ch\d\d_|app_|b1ch\d\d_)")


def _checks():
    return [(n, f) for n, f in sorted(globals().items())
            if callable(f) and _PATTERN.match(n)]


def _load_chapter_modules() -> list[str]:
    """Import every tools/recompute_ch/*.py module (Book 2 chNN.py, Book 1 b1chNN.py, shared
    appmaths.py, ...). Each defines check functions whose names match _PATTERN and may use I(...)
    and other helpers from this module (imported as `rc`). Lets chapters be written in parallel
    without editing this file. Returns the names of loaded modules that contribute no checks:
    a module whose functions are misnamed would otherwise be skipped in silence."""
    import importlib.util, glob as _glob
    here = os.path.dirname(os.path.abspath(__file__))
    sys.modules.setdefault("recompute", sys.modules[__name__])
    empty = []
    for path in sorted(_glob.glob(os.path.join(here, "recompute_ch", "*.py"))):
        name = os.path.basename(path)[:-3]
        if name.startswith("_"):
            continue  # private helpers (for example __init__.py) are not check modules
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        found = 0
        for n, f in vars(mod).items():
            if callable(f) and _PATTERN.match(n) and getattr(f, "__module__", name) == name:
                globals()[n] = f
                found += 1
        if not found:
            empty.append(name)
    return empty


def main(argv: list[str]) -> int:
    if "--list" in argv:
        for meta in REGISTRY:
            v = meta["func"]()
            print(f"{meta['id']}\t{v!r}\t{meta['unit']}")
        return 0
    empty = _load_chapter_modules()
    verbose = "-v" in argv
    passed = failed = 0
    for name in empty:
        failed += 1
        print(f"FAIL  module recompute_ch/{name}.py contributes no checks "
              f"(names must match {_PATTERN.pattern})")
    for name, fn in _checks():
        try:
            value = fn()
            passed += 1
            label = getattr(fn, "_der", {}).get("id", "")
            print(f"PASS  {name:32s} {label:26s} {value:,.6g}")
            if verbose and hasattr(fn, "_der"):
                print(f"      formula: {fn._der['formula']}")
        except Exception:  # noqa: BLE001 - report any failure
            failed += 1
            print(f"FAIL  {name}")
            traceback.print_exc(limit=1)
    print(f"\n{passed} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
