"""Chapter 6 checks: comparing accelerators (style v2, 6 Dec 2026).

Every value quoted in Chapter 6 (body, boxes, figures, exercise answers) that
is our own arithmetic is computed and asserted here. Inputs are sheet IDs only.

Inputs that recompute.py does not carry yet are kept in SHEET below, each with
its numbers.md ID. ch06_check_sheet() reads sources/numbers.md and asserts that
each local value equals the sheet's Value column, so the two cannot drift.

PROPOSED holds the four MLPerf v5.1 Llama-2-70B system totals. They were
verified by the second reader (S4b, 6 Dec 2026) and are now numbers.md rows
("Part I v2 additions"). ch06_check_proposed() asserts each one against the
local MLCommons JSON copy (sources/fulltext/mlperf/summary_v5.1.json) and
against its numbers.md Value cell.
"""
import json
import math
import os
import re

import recompute as rc

GB = 1e9
FP8, BF16 = 1.0, 2.0
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")

# Sheet inputs not (yet) in recompute.INPUTS. Values exactly as in numbers.md.
SHEET = {
    "HW-MI300X-HBM": 192,
    "HW-MI355X-HBM": 288,
    "HW-MI355X-FP8": 5033.2,
    "HW-MI355X-FP4": 10066.3,
    "HW-TPUV6E-HBM": 32,
    "HW-TPU7X-HBM": 206.2,
    "HW-TPU7X-FP8": 4614,
    "HW-TRN2-HBM": 103.1,
    "HW-TRN2-FP8": 1299,
    # Trainium3 (S6b additions, verified 6 Dec 2026; vendor claim, GA 2 Dec 2025).
    # HW-TRN3-FP8 is not labelled dense or sparse by AWS, so no FP8 ridge is drawn.
    "HW-TRN3-HBM": 154.6,
    "HW-TRN3-BW": 4.9,
    "HW-TRN3-BF16": 671,
    "HW-TRN3-FP8": 2517,
    "BEN-MLP51-R1-GB200-OFF": 4024,
    "BEN-MLP51-R1-GB200-SRV": 2327,
    "BEN-MLP51-R1-GB300-OFF": 5842,
    "BEN-MLP51-R1-GB300-SRV": 2907,
    "BEN-MLP51-R1-GB200-OFF-SYS": 289712,
    "BEN-MLP51-R1-GB200-SRV-SYS": 167578,
    "BEN-MLP51-R1-GB300-OFF-SYS": 420659,
    "BEN-MLP51-R1-GB300-SRV-SYS": 209328,
    "SYS-MLP51-GB200-TGP": 1200,
    "SYS-MLP51-GB300-TGP": 1400,
    "PAP-ZYFA-AITER": 39,
}

# BEN rows verified in S4b (numbers.md "Part I v2 additions"), with the MLCommons
# result ID, accelerator substring and scenario used to find them in the JSON.
PROPOSED = {
    "BEN-MLP51-L70B2-MI300X-OFF-SYS": (27803.9, "5.1-0001", "MI300X", "Offline"),
    "BEN-MLP51-L70B2-MI300X-SRV-SYS": (24593.8, "5.1-0001", "MI300X", "Server"),
    "BEN-MLP51-L70B2-H200-OFF-SYS": (35075.1, "5.1-0007", "H200-SXM", "Offline"),
    "BEN-MLP51-L70B2-H200-SRV-SYS": (34193.8, "5.1-0007", "H200-SXM", "Server"),
}


# Proposed HW rows (closing comment block; second-reader check pending).
#  HW-TPUV6E-FP8: Google's TPU7x page, comparison table, "Peak compute per chip
#    (FP8) (TFLOPs) | 459 | 918 | 4614" (v5e, v6e, TPU7x).
#  HW-GB300-HBM288: NVIDIA lists 288 GB HBM3E per Blackwell Ultra GPU, and the
#    MLPerf systems are named "GB300-288GB"; the sheet's 277.8 is rack 20 TB / 72.
PROPOSED_HW = {"HW-TPUV6E-FP8": 918, "HW-GB300-HBM288": 288}

# Proposed MLPerf v6.1 rows (closing comment block). The v6.1 summary has no
# result IDs, so rows are named by round, submitter and system; values are read
# and asserted from sources/fulltext/mlperf/mlperf_inference_v6.1_summary_results.json
# (byte-identical to mlcommons/inference_results_v6.1 summary.json).
PROPOSED_V61 = {
    "BEN-MLP61-R1-GB200-OFF-SYS-NVIDIA": 523790.0,
    "BEN-MLP61-R1-GB200-OFF-SYS-MIN": 510781.0,
    "BEN-MLP61-R1-GB200-OFF-SYS-MAX": 542075.0,
    "BEN-MLP61-R1-GB300-OFF-SYS-MIN": 661143.0,
    "BEN-MLP61-R1-GB300-OFF-SYS-MAX": 689961.0,
    "BEN-MLP61-L70B2-B200-OFF-SYS": 102703.0,
    "BEN-MLP61-L70B2-B200-SRV-SYS": 102398.0,
    "BEN-MLP61-L70B2-MI355X-OFF-SYS-MIN": 101553.0,
    "BEN-MLP61-L70B2-MI355X-OFF-SYS-MAX": 106517.0,
    "BEN-MLP61-L70B2-MI355X-SRV-SYS-MIN": 100392.0,
    "BEN-MLP61-L70B2-MI355X-SRV-SYS-MAX": 104541.0,
    # S8 fix pass (7 Dec 2026, S9: B200 column, latest round for planning tables).
    # Table 6.6. Proposed in the closing comment block; second-reader check pending.
    "BEN-MLP61-R1-B200-OFF-SYS": 58913.2,            # CoreWeave 8x B200-SXM-180GB
    "BEN-MLP61-R1-B200-SRV-SYS": 56121.3,
    "BEN-MLP61-R1-GB200-SRV-SYS-NVIDIA": 395940.0,
    "BEN-MLP61-R1-GB300-OFF-SYS-NVIDIA": 679740.0,
    "BEN-MLP61-R1-GB300-SRV-SYS-NVIDIA": 596944.0,
    "BEN-MLP61-R1-GB200-OFF-SYS-COREWEAVE": 529991.0,
    "BEN-MLP61-R1-GB200-SRV-SYS-COREWEAVE": 419778.0,
}

# Proposed MLPerf v5.1 rows (S8 fix pass): NVIDIA's own eight-GPU B200 DeepSeek-R1 entry,
# asserted against sources/fulltext/mlperf/summary_v5.1.json.
PROPOSED_V51_S8 = {
    "BEN-MLP51-R1-B200-OFF-SYS": (33379.0, "5.1-0069", "B200", "Offline"),
    "BEN-MLP51-R1-B200-SRV-SYS": (18592.2, "5.1-0069", "B200", "Server"),
}


def I(key):
    """Sheet input: recompute.INPUTS first, then SHEET, then the proposed rows."""
    if key in rc.INPUTS:
        return rc.INPUTS[key]
    if key in SHEET:
        return SHEET[key]
    if key in PROPOSED_HW:
        return PROPOSED_HW[key]
    if key in PROPOSED_V61:
        return PROPOSED_V61[key]
    if key in PROPOSED_V51_S8:
        return PROPOSED_V51_S8[key][0]
    return PROPOSED[key][0]


def hbm(dev):
    """Capacity ID for a device; the GB300 uses NVIDIA's 288 GB listing."""
    return "HW-GB300-HBM288" if dev == "GB300" else f"HW-{dev}-HBM"


def _sheet_values():
    path = os.path.join(ROOT, "sources", "numbers.md")
    vals = {}
    for line in open(path, encoding="utf-8"):
        m = re.match(r"\|\s*((?:HW|BEN|PAP|SYS)-[A-Z0-9-]+)\s*\|\s*([\d,.]+)\s*\|", line)
        if m:
            vals[m.group(1)] = float(m.group(2).replace(",", ""))
    return vals


def ch06_check_sheet():
    """Each local SHEET value equals its numbers.md Value cell."""
    vals = _sheet_values()
    for k, v in SHEET.items():
        assert k in vals, k
        assert math.isclose(vals[k], v, rel_tol=1e-9), (k, vals[k], v)
    return len(SHEET)


def ch06_check_proposed():
    """Each PROPOSED value equals the MLCommons JSON row (local copy), closed
    division, available, datacenter, one node of eight GPUs, FP8 weights,
    llama2-70b-99."""
    path = os.path.join(ROOT, "sources", "fulltext", "mlperf", "summary_v5.1.json")
    rows = json.load(open(path, encoding="utf-8"))
    for key, (v, rid, acc, scen) in PROPOSED.items():
        hit = [r for r in rows if r["ID"] == rid and r["Model"] == "llama2-70b-99"
               and r["Scenario"] == scen and acc in r["Accelerator"]]
        assert len(hit) == 1, (key, len(hit))
        r = hit[0]
        assert r["Performance_Result"] == v, (key, r["Performance_Result"])
        assert r["Category"] == "closed" and r["Availability"] == "available"
        assert r["Nodes"] * r["a#"] == 8 and r["weight_data_types"] == "fp8"
    vals = _sheet_values()
    for key, (v, *_rest) in PROPOSED.items():
        assert key in vals and math.isclose(vals[key], v, rel_tol=1e-9), (key, vals.get(key), v)
    return len(PROPOSED)


def usable(hbm_key):
    if hbm_key == "HW-GB300-HBM":
        hbm_key = "HW-GB300-HBM288"
    return I(hbm_key) * (1 - I("CONV-USABLE-15"))


def sweep_ms(dev):
    """Memory sweep time: capacity / bandwidth, in ms."""
    return I(hbm(dev)) * GB / (I(f"HW-{dev}-BW") * 1e12) * 1e3


SWEEP_DEVICES = {
    # device: expected sweep time in ms (DER-CH06-SWEEP-<dev>)
    "H100SXM": 23.88, "H200SXM": 29.38, "B200": 22.50,
    "GB200": 23.25, "GB300": 36.00, "MI300X": 36.23,
    "MI355X": 36.00, "TPUV6E": 19.54, "TPU7X": 27.94, "TRN2": 35.55,
    "TRN3": 31.55,
}


def ch06_sweep_times():
    """Table 6.2, Fundamentals box and Figure 6.1. DER-CH06-SWEEP-<dev>."""
    for dev, exp in SWEEP_DEVICES.items():
        v = sweep_ms(dev)
        assert abs(v - exp) < 0.0051, (dev, v)
    return sweep_ms("H100SXM")


def ch06_full_memory_steps():
    """Fundamentals box. DER-CH06-STEPS-H100 (41.9 steps/s): an H100 whose step
    reads all 80 GB cannot step more often than 1 / sweep time."""
    v = 1e3 / sweep_ms("H100SXM")
    assert round(v, 1) == 41.9, v
    return v


def ch06_generation_ratios():
    """Capacity and bandwidth section. DER-CH06-BWRATIO-H200 (1.43x),
    DER-CH06-BF16RATIO-B200 (2.27x), DER-CH06-BWRATIO-B200 (2.39x)."""
    bw_h200 = I("HW-H200SXM-BW") / I("HW-H100SXM-BW")
    f_b200 = I("HW-B200-BF16") / I("HW-H100SXM-BF16")
    bw_b200 = I("HW-B200-BW") / I("HW-H100SXM-BW")
    assert round(bw_h200, 2) == 1.43 and round(f_b200, 2) == 2.27
    assert round(bw_b200, 2) == 2.39
    gb_clock = I("HW-GB200-BF16") / I("HW-B200-BF16")      # DER-CH06-GB200-CLOCK
    assert round(gb_clock, 2) == 1.11
    return bw_b200


def ch06_hook_mi355x_b200():
    """Introduction. MI355X dense FP8 over B200: 1.12x (DER-CH06-FP8RATIO-MI355X-B200),
    yet both have 8 TB/s, so the Llama-3.1-70B FP8 batch-1 ceilings tie at
    115.1 tokens/s per request (DER-CH06-DEC-B200-L70B-FP8, -MI355X-)."""
    r = I("HW-MI355X-FP8") / I("HW-B200-FP8")
    rd = rc.der_pmm_l70b() * FP8
    c_b, c_m = I("HW-B200-BW") * 1e12 / rd, I("HW-MI355X-BW") * 1e12 / rd
    assert round(r, 2) == 1.12 and round(c_b, 1) == round(c_m, 1) == 115.1
    return r


RIDGES = {
    # (device, precision): expected ridge, FLOP/byte (Figure 6.2)
    ("H100SXM", "BF16"): 295.4, ("H100SXM", "FP8"): 590.7,
    ("H200SXM", "BF16"): 206.1, ("H200SXM", "FP8"): 412.3,
    ("B200", "BF16"): 281.2, ("B200", "FP8"): 562.5, ("B200", "FP4"): 1125.0,
    ("GB300", "BF16"): 312.5, ("GB300", "FP8"): 625.0, ("GB300", "FP4"): 1875.0,
    ("MI300X", "BF16"): 246.7, ("MI300X", "FP8"): 493.4,
    ("MI355X", "BF16"): 314.6, ("MI355X", "FP8"): 629.2, ("MI355X", "FP4"): 1258.3,
    ("TPUV6E", "BF16"): 560.4, ("TPUV6E", "FP8"): 560.4,
    ("TPU7X", "BF16"): 312.6, ("TPU7X", "FP8"): 625.2,
    ("TRN2", "BF16"): 230.0, ("TRN2", "FP8"): 447.9,
    # Trainium3: BF16 only (DER-RIDGE-TRN3); AWS does not label its FP8 figure dense.
    ("TRN3", "BF16"): 136.9,
}


def ridge(dev, prec):
    return I(f"HW-{dev}-{prec}") / I(f"HW-{dev}-BW")


def ch06_ridges_by_precision():
    """Figure 6.2 and the ridge section. DER-CH06-RIDGE-<dev>-<prec>; BF16 rows
    equal the sheet's DER-RIDGE-<dev>."""
    for (dev, prec), exp in RIDGES.items():
        v = ridge(dev, prec)
        assert abs(v - exp) < 0.06, (dev, prec, v)
    return ridge("B200", "FP4")


def ch06_amd_capacity():
    """Capacity section. Llama-3.1-70B BF16 (141.1 GB) on one MI300X and one MI355X.
    DER-CH06-USABLE-MI300X (163.2 GB), DER-CH06-KVROOM-MI300X-L70B-BF16 (22.1 GB),
    DER-CH06-KVROOM-MI355X-L70B-BF16 (103.7 GB),
    DER-CH06-DEC-MI300X-L70B-BF16 (38.1 tokens/s per request),
    DER-CH06-BW-4H100 (13.4 TB/s summed over four H100s)."""
    w = rc.der_w_l70b_bf16()
    u300, u355 = usable("HW-MI300X-HBM"), usable("HW-MI355X-HBM")
    dec = I("HW-MI300X-BW") * 1e12 / (rc.der_pmm_l70b() * BF16)
    bw4 = 4 * I("HW-H100SXM-BW")
    assert round(u300, 1) == 163.2 and round(u300 - w, 1) == 22.1
    assert round(u355 - w, 1) == 103.7 and round(dec, 1) == 38.1
    assert round(bw4, 1) == 13.4
    return dec


def ch06_gib_gap():
    """Datasheet section. DER-CH06-GIB-GAP: a GiB is 7.4% larger than a GB, so
    192 GiB = 206.2 GB (HW-TPU7X-HBM)."""
    gap = (2**30 / 1e9 - 1) * 100
    assert round(gap, 1) == 7.4 and round(192 * 2**30 / 1e9, 1) == I("HW-TPU7X-HBM")
    return gap


FIT_70B_FP8 = {
    # device: (expected usable GB, expected ceiling tokens/s per request)
    "H100SXM": (68.0, 48.2), "H200SXM": (119.85, 69.1), "B200": (153.0, 115.1),
    "MI300X": (163.2, 76.3), "MI355X": (244.8, 115.1), "TPU7X": (175.27, 106.2),
    "TRN2": (87.635, 41.7), "GB300": (244.8, 115.1),
    "TRN3": (131.41, 70.5),
}


def ch06_fit_and_ceiling_70b_fp8():
    """Worked numbers box and Figure 6.1 notes. Llama-3.1-70B FP8: 70.55 GB stored
    (DER-W-L70B-FP8), 69.50 GB read per token (DER-CH03-WREAD-L70B-FP8), 15% held
    back. DER-CH06-USABLE-<dev> and DER-CH06-DEC-<dev>-L70B-FP8. Only the H100
    fails the fit check."""
    w, rd = rc.der_w_l70b_fp8(), rc.der_pmm_l70b() * FP8 / GB
    assert round(w, 1) == 70.6 and round(rd, 1) == 69.5
    fails = []
    for dev, (u_exp, c_exp) in FIT_70B_FP8.items():
        u = usable(f"HW-{dev}-HBM")
        c = I(f"HW-{dev}-BW") * 1e12 / (rd * GB)
        assert math.isclose(u, u_exp, rel_tol=1e-6), (dev, u)
        assert round(c, 1) == c_exp, (dev, c)
        if u < w:
            fails.append(dev)
    assert fails == ["H100SXM"], fails
    return len(fails)


R1_DEVICES = {
    # device: fewest devices whose usable memory holds DeepSeek-R1's FP8 weights
    # (DER-CH06-R1DEV-<dev>); weights only, before KV cache and even splits.
    # Counted with the real 688.6 GB checkpoint (DER-CKPT-DSV3), STYLE 3b.
    "H100SXM": 11, "H200SXM": 6, "B200": 5, "GB300": 3,
    "MI300X": 5, "MI355X": 3, "TPU7X": 4, "TRN2": 8, "TRN3": 6,
}


def ch06_r1_device_count():
    """Table 6.3. DeepSeek-R1 shares DeepSeek-V3's architecture and 671 B
    parameters (MOD-DSV3-PTOTAL); fit and device counts use the real FP8
    checkpoint, 688.6 GB (DER-CKPT-DSV3), per STYLE 3b.
    DER-CH06-USABLE-GB300 (244.8 GB at 288 GB) and DER-CH06-R1DEV-<dev>. No
    single device holds it."""
    w = rc.der_ckpt_dsv3()
    assert round(w, 1) == 688.6
    ug = usable("HW-GB300-HBM")
    assert round(ug, 1) == 244.8, ug
    for dev, n in R1_DEVICES.items():
        u = usable(f"HW-{dev}-HBM")
        assert math.ceil(w / u) == n and n > 1, (dev, w / u)
    return min(R1_DEVICES.values())


def ch06_try_gb300_l70b_bf16():
    """Try it box. Llama-3.1-70B BF16 on one GB300: usable 244.8 GB, weights
    141.1 GB, so it fits with DER-CH06-KVROOM-GB300-L70B-BF16 (103.7 GB) left;
    batch-1 ceiling DER-CH06-DEC-GB300-L70B-BF16 (57.6 tokens/s per request)."""
    room = usable("HW-GB300-HBM") - rc.der_w_l70b_bf16()
    dec = I("HW-GB300-BW") * 1e12 / (rc.der_pmm_l70b() * BF16)
    assert round(room, 1) == 103.7 and round(dec, 1) == 57.6, (room, dec)
    return dec


def ch06_mlperf_line():
    """MLPerf section, Benchmark box, Figure 6.3. System totals are MLPerf
    results 5.1-0071 (GB200 NVL72) and 5.1-0072 (GB300 NVL72), 72 GPUs each.
    Per-GPU figures are derived; not an official MLPerf metric: each sheet
    per-GPU row equals system / 72 to the nearest token.
    DER-CH06-R1-SRVOFF-GB200 (0.58), DER-CH06-R1-SRVOFF-GB300 (0.50),
    DER-CH06-R1-GB300-GB200-OFF (1.45x), DER-CH06-R1-GB300-GB200-SRV (1.25x)."""
    gpus = 72
    for tag in ("GB200-OFF", "GB200-SRV", "GB300-OFF", "GB300-SRV"):
        per = I(f"BEN-MLP51-R1-{tag}-SYS") / gpus
        assert round(per) == I(f"BEN-MLP51-R1-{tag}"), (tag, per)
    s = lambda t: I(f"BEN-MLP51-R1-{t}-SYS")
    r200 = s("GB200-SRV") / s("GB200-OFF")
    r300 = s("GB300-SRV") / s("GB300-OFF")
    g_off = s("GB300-OFF") / s("GB200-OFF")
    g_srv = s("GB300-SRV") / s("GB200-SRV")
    assert round(r200, 2) == 0.58 and round(r300, 2) == 0.50
    assert round(g_off, 2) == 1.45 and round(g_srv, 2) == 1.25
    return s("GB200-OFF") / gpus


def ch06_try_mlperf_json():
    """Try it box (hands-on). 5.1-0072 offline 420,659 tokens/s over 18 x 4 = 72
    GPUs gives 5,842.5 per GPU (derived; not an official MLPerf metric), which
    rounds to BEN-MLP51-R1-GB300-OFF."""
    per = I("BEN-MLP51-R1-GB300-OFF-SYS") / (18 * 4)
    assert round(per, 1) == 5842.5 and round(per) == I("BEN-MLP51-R1-GB300-OFF")
    return per


def ch06_datasheet_vs_mlperf():
    """Payoff, Table 6.4 and Figure 6.4. MI300X over H200 SXM.
    Datasheet: capacity DER-CH06-CAPRATIO-MI300X-H200 (1.36x), bandwidth
    DER-CH06-BWRATIO-MI300X-H200 (1.10x), dense FP8 DER-CH06-FP8RATIO-MI300X-H200
    (1.32x). MLPerf v5.1 Llama-2-70B, eight GPUs each, FP8, closed: offline
    DER-CH06-L70B2-OFF-MI300X-H200 (0.79) and server
    DER-CH06-L70B2-SRV-MI300X-H200 (0.72), from the BEN rows verified in S4b."""
    cap = I("HW-MI300X-HBM") / I("HW-H200SXM-HBM")
    bw = I("HW-MI300X-BW") / I("HW-H200SXM-BW")
    f8 = I("HW-MI300X-FP8") / I("HW-H200SXM-FP8")
    off = I("BEN-MLP51-L70B2-MI300X-OFF-SYS") / I("BEN-MLP51-L70B2-H200-OFF-SYS")
    srv = I("BEN-MLP51-L70B2-MI300X-SRV-SYS") / I("BEN-MLP51-L70B2-H200-SRV-SYS")
    assert (round(cap, 2), round(bw, 2), round(f8, 2)) == (1.36, 1.10, 1.32)
    assert (round(off, 2), round(srv, 2)) == (0.79, 0.72), (off, srv)
    assert min(cap, bw, f8) > 1 > max(off, srv)
    return off


def ch06_payoff_robust():
    """Payoff check: the 0.79 / 0.72 ratios do not depend on which H200 row we
    picked. Over every closed, available, eight-GPU, FP8 llama2-70b-99 row in
    v5.1 for MI300X and H200-SXM (all submitters), MI300X / H200 spans
    0.77-0.81 offline and 0.72-0.75 server (S4b check; the v2 draft said
    0.77-0.82 and 0.71-0.76, which were loose bounds). Also the batch-1 ceilings for
    Llama-3.1-70B FP8 on one device, MI300X over H200: 1.10x (same as the
    bandwidth ratio)."""
    path = os.path.join(ROOT, "sources", "fulltext", "mlperf", "summary_v5.1.json")
    rows = json.load(open(path, encoding="utf-8"))
    def pick(acc, scen):
        return [r["Performance_Result"] for r in rows
                if r["Model"] == "llama2-70b-99" and r["Scenario"] == scen
                and r["Category"] == "closed" and r["Availability"] == "available"
                and r["Nodes"] * r["a#"] == 8 and r["weight_data_types"] == "fp8"
                and acc in r["Accelerator"] and "NVL" not in r["Accelerator"]]
    for scen, lo, hi in (("Offline", 0.77, 0.81), ("Server", 0.72, 0.75)):
        m, h = pick("MI300X", scen), pick("H200-SXM", scen)
        assert len(m) >= 3 and len(h) >= 5, (scen, len(m), len(h))
        assert (round(min(m) / max(h), 2), round(max(m) / min(h), 2)) == (lo, hi), (scen, min(m) / max(h), max(m) / min(h))
    rd = rc.der_pmm_l70b() * FP8
    c = (I("HW-MI300X-BW") / I("HW-H200SXM-BW"))
    assert round(c, 2) == 1.10 and round(I("HW-MI300X-BW") * 1e12 / rd, 1) == 76.3
    return c


def ch06_selfcheck1_sweep_gb300():
    """Exercise 2: GB300, 288 GB at 8 TB/s. DER-CH06-SWEEP-GB300 (36.0 ms),
    DER-CH06-STEPS-GB300 (27.8 full-memory steps/s)."""
    t = sweep_ms("GB300")
    assert round(t, 1) == 36.0 and round(1e3 / t, 1) == 27.8
    return t


def ch06_selfcheck2_b200_fp8():
    """Exercise 2, second part: B200 FP8 ridge 562.5 (DER-RIDGE-B200-FP8); at
    B = 256 and FP8, I = 2B/b = 512 < 562.5, so memory-bound; the ridge is
    reached at B = I* b / 2 = 281 (DER-CH06-BMAX-B200-FP8)."""
    r = ridge("B200", "FP8")
    i256 = 2 * 256 / FP8
    b = r * FP8 / 2
    assert r == 562.5 and i256 < r and round(b) == 281
    return r


def ch06_selfcheck3_sparse_h200():
    """Exercise 1: H200 FP8 printed as 3,958 with sparsity. Dense 1,979
    (HW-H200SXM-FP8); dense ridge 412 (DER-CH03-RIDGE-H200-FP8); using the
    sparse figure gives 825 (DER-CH06-SC3-WRONG), twice the true value."""
    dense = 3958 / 2
    assert dense == I("HW-H200SXM-FP8")
    right = dense / I("HW-H200SXM-BW")
    wrong = 3958 / I("HW-H200SXM-BW")
    assert round(right) == 412 and round(wrong) == 825
    return wrong


def ch06_selfcheck5_shortlist():
    """Exercise 5: Llama-3.1-70B FP8 on one H100, H200 or MI300X. Fits: H200
    (49.3 GB KV room) and MI300X (92.6 GB, DER-CH06-KVROOM-MI300X-L70B-FP8).
    Highest ceiling: MI300X, 76 tokens/s per request against 69."""
    w = rc.der_w_l70b_fp8()
    room = {d: usable(f"HW-{d}-HBM") - w for d in ("H100SXM", "H200SXM", "MI300X")}
    assert room["H100SXM"] < 0 < room["H200SXM"] < room["MI300X"]
    assert round(room["H200SXM"], 1) == 49.3 and round(room["MI300X"], 1) == 92.6
    return room["MI300X"]


def ch06_exercise3_r1_mi355x():
    """Exercise 3: DeepSeek-R1 FP8 checkpoint (688.6 GB) on MI355X: 688.6 / 244.8
    = 2.81 (DER-CH06-R1USE-MI355X), so 3 devices for the weights alone
    (DER-CH06-R1DEV-MI355X); an even split over the eight-GPU board's
    power-of-two groups means 4, leaving 4 x 244.8 - 688.6 = 290.6 GB for KV
    cache (DER-CH06-KVROOM-4MI355X-R1-FP8)."""
    w = rc.der_ckpt_dsv3()
    u = usable("HW-MI355X-HBM")
    room4 = 4 * u - w
    assert math.ceil(w / u) == 3 and round(w / u, 2) == 2.81
    assert round(room4, 1) == 290.6, room4
    return room4


def ch06_try_trn2_fp8():
    """Try it box (ridge section). Trainium2 dense FP8 ridge 447.9 FLOP/byte
    (DER-CH06-RIDGE-TRN2-FP8); FP8 decode weight matmuls have I = 2B/1, so
    they reach it near B = 224 (DER-CH06-BMAX-TRN2-FP8)."""
    r = ridge("TRN2", "FP8")
    b = r * FP8 / 2
    assert round(r, 1) == 447.9 and round(b) == 224, (r, b)
    return b



def _v61_rows():
    path = os.path.join(ROOT, "sources", "fulltext", "mlperf",
                        "mlperf_inference_v6.1_summary_results.json")
    return list(json.load(open(path, encoding="utf-8")).values())


def ch06_v61_rows():
    """MLPerf v6.1 (Sep 2026) rows used for the current picture. Closed,
    available. DeepSeek-R1 offline on 72-GPU GB200 / GB300 NVL72 systems, all
    submitters; Llama-2-70B (99.9) on eight-GPU MI355X and B200 servers, FP4.
    Every PROPOSED_V61 value is asserted against the JSON."""
    rows = [r for r in _v61_rows() if r["Division"] == "closed"
            and r["Availability"] == "available"]
    def pick(model, acc, scen, n):
        return [r for r in rows if r["Model"] == model and r["Scenario"] == scen
                and acc in str(r["accelerator_model_name"]) and r["total_accelerators"] == n]
    gb200 = pick("deepseek-r1", "GB200", "Offline", 72)
    gb300 = pick("deepseek-r1", "GB300", "Offline", 72)
    v = lambda rr: sorted(r["Result"] for r in rr)
    assert v(gb200) == [510781.0, 523790.0, 529991.0, 542075.0], v(gb200)
    nv = [r["Result"] for r in gb200 if r["Organization"] == "NVIDIA"]
    assert nv == [I("BEN-MLP61-R1-GB200-OFF-SYS-NVIDIA")]
    assert (min(v(gb200)), max(v(gb200))) == (I("BEN-MLP61-R1-GB200-OFF-SYS-MIN"), I("BEN-MLP61-R1-GB200-OFF-SYS-MAX"))
    assert (min(v(gb300)), max(v(gb300))) == (I("BEN-MLP61-R1-GB300-OFF-SYS-MIN"), I("BEN-MLP61-R1-GB300-OFF-SYS-MAX"))
    b_off = pick("llama2-70b-99.9", "B200", "Offline", 8)
    b_srv = pick("llama2-70b-99.9", "B200", "Server", 8)
    m_off = pick("llama2-70b-99.9", "MI355X", "Offline", 8)
    m_srv = pick("llama2-70b-99.9", "MI355X", "Server", 8)
    assert [r["Result"] for r in b_off] == [I("BEN-MLP61-L70B2-B200-OFF-SYS")]
    assert [r["Result"] for r in b_srv] == [I("BEN-MLP61-L70B2-B200-SRV-SYS")]
    assert (min(v(m_off)), max(v(m_off))) == (I("BEN-MLP61-L70B2-MI355X-OFF-SYS-MIN"), I("BEN-MLP61-L70B2-MI355X-OFF-SYS-MAX"))
    assert (min(v(m_srv)), max(v(m_srv))) == (I("BEN-MLP61-L70B2-MI355X-SRV-SYS-MIN"), I("BEN-MLP61-L70B2-MI355X-SRV-SYS-MAX"))
    assert all(r["weight_data_types"] == "fp4" for r in b_off + m_off + gb200 + gb300)
    return len(gb200) + len(gb300) + len(m_off) + len(m_srv)


def ch06_v61_ratios():
    """DER-CH06-R1-GB200-V61-V51 (1.81): NVIDIA's own v6.1 GB200 NVL72 row over
    its v5.1 row (5.1-0071). DER-CH06-L70B2-V61-OFF-LO / -HI (0.99 / 1.04) and
    DER-CH06-L70B2-V61-SRV-LO / -HI (0.98 / 1.02): MI355X rows over the B200 row."""
    g = I("BEN-MLP61-R1-GB200-OFF-SYS-NVIDIA") / I("BEN-MLP51-R1-GB200-OFF-SYS")
    b_off, b_srv = I("BEN-MLP61-L70B2-B200-OFF-SYS"), I("BEN-MLP61-L70B2-B200-SRV-SYS")
    lo_off = I("BEN-MLP61-L70B2-MI355X-OFF-SYS-MIN") / b_off
    hi_off = I("BEN-MLP61-L70B2-MI355X-OFF-SYS-MAX") / b_off
    lo_srv = I("BEN-MLP61-L70B2-MI355X-SRV-SYS-MIN") / b_srv
    hi_srv = I("BEN-MLP61-L70B2-MI355X-SRV-SYS-MAX") / b_srv
    assert round(g, 2) == 1.81
    assert (round(lo_off, 2), round(hi_off, 2), round(lo_srv, 2), round(hi_srv, 2)) == (0.99, 1.04, 0.98, 1.02)
    return g


R1_PRACTICAL = {
    # devices an engine would use: the next power of two above the byte count
    # (DER-CH06-R1DEVP-<dev>); 16 means two eight-GPU servers.
    "H100SXM": 16, "H200SXM": 8, "B200": 8, "GB300": 4,
    "MI300X": 8, "MI355X": 4, "TPU7X": 4, "TRN2": 8, "TRN3": 8,
}


R1_KV_PRACTICAL = {
    # KV room left across the group at the practical split, GB
    # (DER-CH06-R1KVP-<dev>): n x usable - 688.6 GB checkpoint.
    "H100SXM": 399.4, "H200SXM": 270.2, "B200": 535.4, "GB300": 290.6,
    "MI300X": 617.0, "MI355X": 290.6, "TPU7X": 12.5, "TRN2": 12.5,
    "TRN3": 362.7,
}


def ch06_r1_practical():
    """Table 6.3 last column. Engines split a model over a power of two of
    devices, so the byte count rounds up to 4, 8 or 16. The KV room each
    split leaves is DER-CH06-R1KVP-<dev>; TPU7x and Trainium2 hold the weights
    with about 12.5 GB of KV room across the whole group (flagged in the table)."""
    w = rc.der_ckpt_dsv3()
    for dev, n in R1_PRACTICAL.items():
        k = R1_DEVICES[dev]
        p = 1
        while p < k:
            p *= 2
        assert p == n, (dev, k, p)
        room = n * usable(f"HW-{dev}-HBM") - w
        assert round(room, 1) == R1_KV_PRACTICAL[dev], (dev, room)
    assert max(R1_KV_PRACTICAL["TPU7X"], R1_KV_PRACTICAL["TRN2"]) < 13
    return R1_PRACTICAL["GB300"]


def ch06_reserve_caveat():
    """Capacity section, 15% caveat (STYLE 3b). 15% holds back DER-CH06-OVH-288
    (43.2 GB) on a 288 GB part. With a fixed 12 GB reserve, the H100's 15%
    (DER-CH06-OVH-H100), the MI300X would hold the 688.6 GB checkpoint on four
    devices instead of eight (DER-CH06-FIX12-R1DEV-MI300X), with 31.4 GB of KV
    room; no other device count in Table 6.3 changes. Llama-3.1-70B FP8 on one
    H100 is still DER-CH03-OVER-70B-FP8 (2.6 GB) over, since 12 GB is its 15%."""
    ovh288 = I("HW-MI355X-HBM") * I("CONV-USABLE-15")
    fixed = I("HW-H100SXM-HBM") * I("CONV-USABLE-15")
    assert round(ovh288, 1) == 43.2 and round(fixed, 1) == 12.0, (ovh288, fixed)
    w = rc.der_ckpt_dsv3()
    flips = {}
    for dev in R1_PRACTICAL:
        key = "HW-GB300-HBM288" if dev == "GB300" else f"HW-{dev}-HBM"
        u = I(key) - fixed
        k = math.ceil(w / u)
        p = 1
        while p < k:
            p *= 2
        if p != R1_PRACTICAL[dev]:
            flips[dev] = (p, round(p * u - w, 1))
    assert flips == {"MI300X": (4, 31.4)}, flips
    assert round(rc.der_w_l70b_fp8() - (I("HW-H100SXM-HBM") - fixed), 1) == 2.6
    return flips["MI300X"][0]


def ch06_four_h100_ceiling():
    """AMD capacity paragraph. Four H100s hold Llama-3.1-70B BF16 and read their
    quarters at once: 13.4 TB/s / 139.0 GB = DER-CH06-DEC-4H100-L70B-BF16
    (96.4 tokens/s per request), before communication cost."""
    v = 4 * I("HW-H100SXM-BW") * 1e12 / (rc.der_pmm_l70b() * BF16)
    assert round(v, 1) == 96.4, v
    return v


def ch06_try_groq_chips():
    """Try it (SRAM section). Llama-3.1-70B FP8 weights (70.55 GB) over 500 MB of
    SRAM per Groq 3 LPU (HW-GROQ3-SRAM): DER-CH06-GROQ-CHIPS-L70B-FP8 = 142 chips
    for the weights alone (141.1 rounded up)."""
    chips = math.ceil(rc.der_w_l70b_fp8() * 1e3 / 500)
    assert chips == 142, chips
    return chips


def ch06_trainium3():
    """Trainium3 rows in Table 6.2, Table 6.3 and Figures 6.1 and 6.2 (S6b).
    DER-RIDGE-TRN3: dense BF16 ridge, HW-TRN3-BF16 / HW-TRN3-BW = 671 / 4.9
    = 136.9 FLOP/byte, the precision Table 6.2's ridge column uses for every
    device. Also DER-CH06-SWEEP-TRN3 (31.55 ms), DER-CH06-USABLE-TRN3
    (131.41 GB), DER-CH06-DEC-TRN3-L70B-FP8 (70.5 tokens/s per request),
    DER-CH06-R1DEV-TRN3 (6), DER-CH06-R1DEVP-TRN3 (8) and DER-CH06-R1KVP-TRN3
    (362.7 GB), each also asserted in the shared tables above. With a fixed
    12 GB reserve the count stays at 8 (ch06_reserve_caveat)."""
    r = ridge("TRN3", "BF16")
    assert round(r, 1) == 136.9 and round(r) == 137, r
    assert round(r) == min(round(ridge(d, "BF16")) for d, p in RIDGES if p == "BF16")
    sw = sweep_ms("TRN3")
    assert round(sw, 2) == 31.55 and round(sw, 1) == 31.6, sw
    u = usable("HW-TRN3-HBM")
    assert math.isclose(u, 131.41, rel_tol=1e-9), u
    c = I("HW-TRN3-BW") * 1e12 / (rc.der_pmm_l70b() * FP8)
    assert round(c, 1) == 70.5 and u > rc.der_w_l70b_fp8(), c
    w = rc.der_ckpt_dsv3()
    assert math.ceil(w / u) == 6 and round(8 * u - w, 1) == 362.7
    # Trainium3 bandwidth sits just above the H200's 4.8 TB/s (the prose).
    assert I("HW-H200SXM-BW") < I("HW-TRN3-BW") < I("HW-MI300X-BW")
    return r


def ch06_s8_r1_rows():
    """S8 fix pass (S9), Table 6.6: DeepSeek-R1, closed, available, FP4. Asserts every new
    v6.1 value against the v6.1 summary JSON and the v5.1 B200 rows (5.1-0069) against the
    v5.1 JSON. The v6.1 eight-GPU B200 row is CoreWeave's, the higher of the two submitted
    (Nebius 56,929.9 offline); NVIDIA submitted no eight-GPU B200 DeepSeek-R1 row in v6.1."""
    rows = [r for r in _v61_rows() if r["Division"] == "closed"
            and r["Availability"] == "available" and r["Model"] == "deepseek-r1"]
    def one(org, acc, n, scen):
        hit = [r for r in rows if r["Organization"] == org and r["Scenario"] == scen
               and acc in str(r["accelerator_model_name"]) and r["total_accelerators"] == n]
        assert len(hit) == 1, (org, acc, n, scen, len(hit))
        assert hit[0]["weight_data_types"] == "fp4"
        return hit[0]["Result"]
    assert one("CoreWeave", "B200", 8, "Offline") == I("BEN-MLP61-R1-B200-OFF-SYS")
    assert one("CoreWeave", "B200", 8, "Server") == I("BEN-MLP61-R1-B200-SRV-SYS")
    assert one("NVIDIA", "GB200", 72, "Offline") == I("BEN-MLP61-R1-GB200-OFF-SYS-NVIDIA")
    assert one("NVIDIA", "GB200", 72, "Server") == I("BEN-MLP61-R1-GB200-SRV-SYS-NVIDIA")
    assert one("NVIDIA", "GB300", 72, "Offline") == I("BEN-MLP61-R1-GB300-OFF-SYS-NVIDIA")
    assert one("NVIDIA", "GB300", 72, "Server") == I("BEN-MLP61-R1-GB300-SRV-SYS-NVIDIA")
    assert one("CoreWeave", "GB200", 72, "Offline") == I("BEN-MLP61-R1-GB200-OFF-SYS-COREWEAVE")
    assert one("CoreWeave", "GB200", 72, "Server") == I("BEN-MLP61-R1-GB200-SRV-SYS-COREWEAVE")
    b200_off = sorted(r["Result"] for r in rows if "B200-SXM" in str(r["accelerator_model_name"])
                      and r["total_accelerators"] == 8 and r["Scenario"] == "Offline")
    assert b200_off[-1] == I("BEN-MLP61-R1-B200-OFF-SYS") and len(b200_off) == 2, b200_off
    path = os.path.join(ROOT, "sources", "fulltext", "mlperf", "summary_v5.1.json")
    v51 = json.load(open(path, encoding="utf-8"))
    for key, (v, rid, acc, scen) in PROPOSED_V51_S8.items():
        hit = [r for r in v51 if r["ID"] == rid and r["Model"] == "deepseek-r1"
               and r["Scenario"] == scen and acc in r["Accelerator"]]
        assert len(hit) == 1 and hit[0]["Performance_Result"] == v, (key, hit)
        r = hit[0]
        assert r["Category"] == "closed" and r["Availability"] == "available"
        assert r["Nodes"] * r["a#"] == 8 and r["weight_data_types"] == "fp4"
    return len(PROPOSED_V51_S8) + 8


def ch06_s8_r1_ratios():
    """Table 6.6 and the text below it. Server share of offline in v6.1:
    DER-CH06-R1-SRVOFF-V61-B200 (95%), -GB200 (76%), -GB300 (88%).
    Per-GPU, same submitter (CoreWeave), eight-GPU B200 server over GB200 NVL72 rack:
    DER-CH06-R1-PERGPU-B200-GB200-OFF-V61 (1.00) and -SRV-V61 (1.20)."""
    b = I("BEN-MLP61-R1-B200-SRV-SYS") / I("BEN-MLP61-R1-B200-OFF-SYS")
    g2 = I("BEN-MLP61-R1-GB200-SRV-SYS-NVIDIA") / I("BEN-MLP61-R1-GB200-OFF-SYS-NVIDIA")
    g3 = I("BEN-MLP61-R1-GB300-SRV-SYS-NVIDIA") / I("BEN-MLP61-R1-GB300-OFF-SYS-NVIDIA")
    assert (round(100 * b), round(100 * g2), round(100 * g3)) == (95, 76, 88), (b, g2, g3)
    off = (I("BEN-MLP61-R1-B200-OFF-SYS") / 8) / (I("BEN-MLP61-R1-GB200-OFF-SYS-COREWEAVE") / 72)
    srv = (I("BEN-MLP61-R1-B200-SRV-SYS") / 8) / (I("BEN-MLP61-R1-GB200-SRV-SYS-COREWEAVE") / 72)
    assert (round(off, 2), round(srv, 2)) == (1.00, 1.20), (off, srv)
    # the v5.1 trend share quoted beside them is the existing DER-CH06-R1-SRVOFF-GB200 (58%)
    old = I("BEN-MLP51-R1-GB200-SRV-SYS") / I("BEN-MLP51-R1-GB200-OFF-SYS")
    assert round(100 * old) == 58
    return srv


# ---------------------------------------------------------------------------
# BOOK_RULES pass (17 Dec 2026): HBM4 parts (Rubin, MI455X) in Tables 6.1 and
# 6.2 and Figures 6.1 and 6.2; the corrected sweep-time claim. Inputs are the
# numbers.md rows "Book-rules pass additions, Part I"; registered here until
# recompute.INPUTS carries them. ch06_hbm4_check_sheet asserts each equals its
# numbers.md Value cell.
# ---------------------------------------------------------------------------
HBM4 = {
    "HW-RUBIN-HBM": 288, "HW-RUBIN-BW": 19.2, "HW-RUBIN-BF16": 4000,
    "HW-RUBIN-FP8": 17500, "HW-RUBIN-FP4": 35000,
    "HW-MI455X-HBM": 432, "HW-MI455X-BW": 23.3, "HW-MI455X-BF16": 5000,
    "HW-MI455X-FP8": 20100,
}
for _k, _v in HBM4.items():
    rc.INPUTS.setdefault(_k, _v)
# Ridges drawn in Figure 6.2 (MI455X FP8 is unlabeled dense or sparse: no FP8 ridge).
RIDGES_HBM4 = {("RUBIN", "BF16"): 208.3, ("RUBIN", "FP8"): 911.5, ("RUBIN", "FP4"): 1822.9,
               ("MI455X", "BF16"): 214.6}


def ch06_hbm4_check_sheet():
    """Each HBM4 input equals its numbers.md Value cell."""
    vals = _sheet_values()
    for k, v in HBM4.items():
        assert k in vals and math.isclose(vals[k], v, rel_tol=1e-9), (k, vals.get(k), v)
    return len(HBM4)


def ch06_hbm4_rows():
    """Tables 6.1 and 6.2, Figure 6.1 and the corrected sweep-time paragraph.
    DER-CH06-SWEEP-RUBIN (15.0 ms), DER-CH06-SWEEP-MI455X (18.5 ms): both sweep
    faster than the B200 (22.5 ms), so the old claim that every larger-memory part
    since the B200 sweeps more slowly holds only up to the MI355X and GB300.
    DER-CH06-USABLE-RUBIN (244.8 GB), DER-CH06-USABLE-MI455X (367.2 GB),
    DER-CH06-DEC-RUBIN-L70B-FP8 (276.2 tokens/s per request),
    DER-CH06-DEC-MI455X-L70B-FP8 (335.2), DER-CH06-R1DEV-RUBIN (3), -MI455X (2),
    DER-CH06-R1DEVP-RUBIN (4, KV room DER-CH06-R1KVP-RUBIN 290.6 GB),
    DER-CH06-R1DEVP-MI455X (2, KV room DER-CH06-R1KVP-MI455X 45.8 GB),
    DER-CH06-STEPS-RUBIN (66.7 full-memory steps a second),
    DER-CH06-FP8-OVER-BF16-RUBIN (4.4x), DER-RIDGE-MI455X (214.6), and the
    Rubin ridges by precision. DER-RIDGE-RUBIN (208.3) is Chapter 3's row."""
    sw_r, sw_m = sweep_ms("RUBIN"), sweep_ms("MI455X")
    assert round(sw_r, 1) == 15.0 and round(sw_m, 1) == 18.5, (sw_r, sw_m)
    assert sw_r < sweep_ms("B200") and sw_m < sweep_ms("B200")
    # every pre-HBM4 part larger than the B200 sweeps more slowly than it
    for d in ("GB200", "GB300", "MI355X", "TPU7X"):
        assert sweep_ms(d) > sweep_ms("B200"), d
    assert round(1e3 / sw_r, 1) == 66.7
    rd = rc.der_pmm_l70b() * FP8
    u_r, u_m = usable("HW-RUBIN-HBM"), usable("HW-MI455X-HBM")
    assert round(u_r, 1) == 244.8 and round(u_m, 1) == 367.2, (u_r, u_m)
    c_r, c_m = I("HW-RUBIN-BW") * 1e12 / rd, I("HW-MI455X-BW") * 1e12 / rd
    assert round(c_r, 1) == 276.2 and round(c_m, 1) == 335.2, (c_r, c_m)
    w = rc.der_ckpt_dsv3()
    assert math.ceil(w / u_r) == 3 and math.ceil(w / u_m) == 2
    assert round(4 * u_r - w, 1) == 290.6 and round(2 * u_m - w, 1) == 45.8, (4 * u_r - w, 2 * u_m - w)
    # A fixed 12 GB reserve flips neither count.
    fixed = I("HW-H100SXM-HBM") * I("CONV-USABLE-15")
    assert math.ceil(w / (I("HW-RUBIN-HBM") - fixed)) == 3 and math.ceil(w / (I("HW-MI455X-HBM") - fixed)) == 2
    for (dev, prec), exp in RIDGES_HBM4.items():
        v = ridge(dev, prec)
        assert abs(v - exp) < 0.06, (dev, prec, v)
    assert round(I("HW-RUBIN-FP8") / I("HW-RUBIN-BF16"), 1) == 4.4
    # Both HBM4 parts have the lowest BF16 ridges of the HBM GPUs above the TRN3.
    return sw_r
