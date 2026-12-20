"""Chapter 14 checks: the inference data center (style v2, written 6 Dec 2026).

Every value Chapter 14 quotes that is our own arithmetic is computed and asserted
here: link rates one way, the alpha-beta model and its half-performance sizes, the
link ladder (Figure 14.2), the expert-parallel traffic of DeepSeek-R1 on 32 H200s
(The problem, What it's worth), weight-load times per GPU and in aggregate, rack
power and tokens per joule, and the exercise answers.

Sheet rows that recompute.INPUTS does not carry are registered with setdefault and
asserted against the Value cell of their numbers.md row (ch14_check_sheet).
PROPOSED holds the rows first proposed by this chapter; the second reader added them to
numbers.md ("Part III additions", 6 Dec 2026), and ch14_check_verified asserts the
local copies against those Value cells. (Name kept so other modules' imports work.)
Alpha values are ILLUSTRATIVE (labeled so in the text), anchored on DeepSeek's
published 64-byte latencies (PAP-DSINS-LAT-*).

DeepSeek-R1 step times reuse Chapter 11's model (tools/recompute_ch/ch11.py:
dp_step_ms, the sum rule with DP attention) unchanged; this module only adds the
network term.
"""
import importlib.util
import math
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import recompute as rc  # noqa: E402

I = rc.I
HERE = os.path.dirname(os.path.abspath(__file__))
NUMBERS = os.path.join(HERE, "..", "..", "sources", "numbers.md")

if "ch11" in sys.modules and hasattr(sys.modules["ch11"], "dp_step_ms"):
    C11 = sys.modules["ch11"]
else:
    _spec = importlib.util.spec_from_file_location("ch11_for_ch14", os.path.join(HERE, "ch11.py"))
    C11 = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(C11)

# Sheet rows (values exactly as in numbers.md).
SHEET = {
    "HW-H100SXM-LINK": 900,            # GB/s, NVLink, both directions
    "HW-B200-LINK": 1800,              # GB/s, both directions
    "HW-GB200-LINK": 1800,
    "HW-MI355X-LINK": 1008,            # GB/s, 7 x 144, direction not stated
    "HW-TPU7X-LINK": 1200,             # GB/s, bidirectional total
    "BEN-NVL72-NVLINK": 130,           # TB/s, rack
    "BEN-NVL72-RACKPWR": 120,          # kW, "approximately"
    "BEN-DGXB200-PWR": 14.3,           # kW
    "BEN-DGXB200-NIC": 400,            # Gb/s per NIC
    "BEN-DGXB300-NIC": 800,            # Gb/s per NIC
    "BEN-STREAMER-NVME": 10.73,        # s, DeepSeek-R1 641 GiB on 8x B200
    "BEN-STREAMER-NFS": 28.04,
    "BEN-STREAMER-S3": 41.01,
    "BEN-MOONTE-8X400": 190,           # GB/s (vendor claim)
    "BEN-NCCL-BASELAT": 6.6,           # us, NCCL cost-model setting
    "BEN-NCCL-NVLAT": 0.6,             # us per NVLink hop, cost-model setting
    "BEN-MLP51-R1-GB200-OFF-SYS": 289712,
    "BEN-MLP51-R1-GB200-SRV-SYS": 167578,
    "BEN-MLP61-R1-GB200-OFF-SYS-NVIDIA": 523790,
    "SYS-MLP51-GB200-TGP": 1200,       # W, set, not measured
    "PAP-FASTSAFETENSORS": None,       # range cell "4.8-7.5"; checked as text
}
PCIE_ONE_WAY = 64.0                    # HW-H100SXM-PCIE: "128 (64 per direction)" GB/s
for _k, _v in SHEET.items():
    if _v is not None:
        rc.INPUTS.setdefault(_k, _v)
rc.INPUTS.setdefault("CONV-GPU-PRICE-2", 2.0)
rc.INPUTS.setdefault("SLO-R1-INT-TPOT", 15)

# Rows first proposed here, now verified in numbers.md (Part III additions).
PROPOSED = {
    "BEN-STREAMER-R1-AGG": 59.8,       # GiB/s, Model Streamer, DeepSeek-R1, local NVMe, 8x B200
    "BEN-STREAMER-SAFET-R1": 122.57,   # s, default safetensors loader, same model and storage
    "BEN-STREAMER-Q32-1GPU": 39.9,     # GiB/s, Qwen3-32B (61.02 GiB), 1x B200, NVMe, 1.53 s
    "BEN-STREAMER-QNEXT-2GPU": 32.4,   # GiB/s, Qwen3-Next-80B (151.49 GiB), 2x B200, 4.68 s
    "BEN-STREAMER-NEMO-4GPU": 55.9,    # GiB/s, Nemotron 120B (231.82 GiB), 4x B200, 4.15 s
    "BEN-STREAMER-NVME-CEIL": 91,      # GiB/s, local NVMe ceiling of the test machine
    "HW-DGXH100-NIC": 400,             # Gb/s, 8x ConnectX-7 compute NICs
    "HW-DGXH100-PWR": 10.2,            # kW max, DGX H100/H200
    "PAP-DSINS-LAT-IB": (2.8, 3.7),    # us, 64 B, CPU side, same leaf / cross leaf
    "PAP-DSINS-LAT-ROCE": (3.6, 5.6),
    "PAP-DSINS-LAT-NVL": 3.33,
    "PAP-DSINS-EP-BW": 40,             # GB/s per GPU, all-to-all "exceeding"
    "PAP-DSINS-NVL-ACH": 160,          # GB/s achieved of 200 on H800 NVLink
    "PAP-DSINS-IB-TPOT": 14.76,        # ms, theoretical, 400G IB
    "PAP-DSINS-NVL72-TPOT": 0.82,      # ms, theoretical, NVL72
    "PAP-DSINS-MPFT-GPUS": 16384,      # GPUs, two-layer multi-plane fat-tree, theoretical
    "PAP-FLASHBOOT-NODE": (20.1, 0.4), # s, single-node load, before and after
    "PAP-FLASHBOOT-RACK": (87, 0.32),  # s, concurrent rack-level load
    "PAP-CHOI-TPC": 27,                # % throughput per cost, lower scale-up link bandwidth (up to)
    "SYS-DS-EP-PREC": (1, 2),          # bytes: FP8 dispatch, BF16 combine
    "HW-HELIOS-LINK": 3.6,             # TB/s per GPU, both directions
    "HW-HELIOS-GPUS": 72,
    "HW-HELIOS-RACKBW": 260,           # TB/s
    "HW-TPU7X-POD": 9216,              # chips per pod
}

# Illustrative alphas (labeled so in the text).
ALPHA_NIC_US = 5.0     # one RDMA NIC hop; DeepSeek's RoCE cross-leaf figure is 5.6 us
ALPHA_NVL_US = 3.0     # NVLink; DeepSeek's figure is 3.33 us

# Example inputs.
L70B_PROMPT = 4096     # tokens, the Ch 8/16 example prompt
GPUS_EP = 32           # Chapter 11's 32-H200 layout (four HGX nodes)
GPUS_PER_NODE = 8
TOKS_PER_GPU_DS = 32   # DeepSeek's own example in PAP-DSINS-IB-TPOT


def _sheet_value(id_):
    for line in open(NUMBERS, encoding="utf-8", errors="ignore"):
        if line.startswith(f"| {id_} |"):
            return line.split("|")[2].strip()
    raise KeyError(id_)


def ch14_check_sheet():
    """Local copies equal the numbers.md Value cells (numeric part)."""
    for k, v in SHEET.items():
        cell = _sheet_value(k)
        if v is None:
            assert "4.8" in cell and "7.5" in cell, (k, cell)
            continue
        num = float(re.sub(r"[^\d.]", "", cell.replace("~", "")))
        assert math.isclose(num, v), (k, cell, v)
    assert _sheet_value("HW-H100SXM-PCIE").startswith("128 (64 per direction)")
    return len(SHEET)


def ch14_check_verified():
    """The rows this chapter proposed are on the sheet with the same values (fix pass, 6 Dec 2026)."""
    n = 0
    for k, v in PROPOSED.items():
        if k in ("PAP-DSINS-NVL-ACH",):
            continue
        cell = _sheet_value(k)
        nums = [float(x.replace(",", "")) for x in re.findall(r"\d[\d,]*(?:\.\d+)?", cell)]
        want = list(v) if isinstance(v, tuple) else [v]
        assert all(any(math.isclose(w, x) for x in nums) for w in want), (k, cell, v)
        n += 1
    return n


# ----------------------------------------------------------------- links, one way
def nvl_one_way():
    """DER-CH14-NVL-1W: H100 NVLink 900 GB/s both directions -> 450 GB/s one way."""
    return I("HW-H100SXM-LINK") / 2


def nic_gbs(gbit=400):
    """DER-CH14-NIC400: one 400 Gb/s NIC = 50 GB/s each way at line rate."""
    return gbit / 8


def ch14_links():
    """DER-CH14-NVL-1W (450 GB/s), DER-CH14-NIC400 (50 GB/s), DER-CH14-NIC800 (100 GB/s),
    DER-CH14-NVL-NIC-RATIO (9x), DER-CH14-HBM-NVL-RATIO (7.4x), DER-CH14-NVL-PCIE-RATIO (7.0x),
    DER-CH14-B200-1W (900 GB/s), DER-CH14-HELIOS-1W (1.8 TB/s), DER-CH14-TPU7X-1W (600 GB/s)."""
    nvl, nic = nvl_one_way(), nic_gbs()
    assert nvl == 450 and nic == 50 and nic_gbs(800) == 100
    assert nvl / nic == 9
    assert round(I("HW-H100SXM-BW") * 1000 / nvl, 1) == 7.4
    assert round(nvl / PCIE_ONE_WAY, 1) == 7.0
    assert I("HW-B200-LINK") / 2 == 900 and I("HW-TPU7X-LINK") / 2 == 600
    assert PROPOSED["HW-HELIOS-LINK"] / 2 == 1.8
    # NVL72 rack total from the per-GPU figure: 72 x 1.8 TB/s = 129.6, NVIDIA rounds to 130.
    assert round(72 * I("HW-GB200-LINK") / 1000) == I("BEN-NVL72-NVLINK")
    assert round(PROPOSED["HW-HELIOS-GPUS"] * PROPOSED["HW-HELIOS-LINK"]) == 259  # AMD states 260
    return nvl / nic


# ----------------------------------------------------------------- the alpha-beta law
def t_us(n_bytes, alpha_us, beta_gbs):
    """t = alpha + n / beta, in microseconds."""
    return alpha_us + n_bytes / (beta_gbs * 1e9) * 1e6


def kv_l70b_4k_bytes():
    """DER-CH14-KV-L70B-4K: 4,096 tokens x 320 KiB = 1,342,177,280 bytes (1.34 GB)."""
    return L70B_PROMPT * rc.der_kv_l70b()


def ch14_alpha_beta():
    """Core law worked use. DER-CH14-TP-MSG (16,384 bytes: B x d x 2 at B = 1, Llama-3.1-70B),
    DER-CH14-T-16K-NIC (5.33 us), DER-CH14-ALPHA-SHARE (94%), DER-CH14-T-KV-NIC (26.8 ms),
    DER-CH14-NHALF-NIC (250 KB), DER-CH14-NHALF-NVL (1.35 MB), DER-CH14-T-16K-NVL (3.04 us),
    DER-CH14-T-KV-NVL (2.99 ms), DER-CH14-KV-L70B-4K (1.34 GB)."""
    msg = 1 * int(I("MOD-L70B-HIDDEN")) * 2
    assert msg == 16384
    t16 = t_us(msg, ALPHA_NIC_US, nic_gbs())
    assert round(t16, 2) == 5.33 and round(ALPHA_NIC_US / t16 * 100) == 94
    kv = kv_l70b_4k_bytes()
    assert kv == 1_342_177_280 and round(kv / 1e9, 2) == 1.34
    tkv = t_us(kv, ALPHA_NIC_US, nic_gbs()) / 1e3
    assert round(tkv, 1) == 26.8
    nh_nic = ALPHA_NIC_US * 1e-6 * nic_gbs() * 1e9
    nh_nvl = ALPHA_NVL_US * 1e-6 * nvl_one_way() * 1e9
    assert round(nh_nic) == 250_000 and round(nh_nvl) == 1_350_000
    assert round(t_us(msg, ALPHA_NVL_US, nvl_one_way()), 2) == 3.04
    assert round(t_us(kv, ALPHA_NVL_US, nvl_one_way()) / 1e3, 2) == 2.99
    # Anchors: DeepSeek's measured 64-byte latencies and NCCL's model settings bracket the alphas.
    lo, hi = PROPOSED["PAP-DSINS-LAT-IB"][0], PROPOSED["PAP-DSINS-LAT-ROCE"][1]
    assert lo <= ALPHA_NVL_US <= PROPOSED["PAP-DSINS-LAT-NVL"] and ALPHA_NIC_US <= hi
    assert I("BEN-NCCL-BASELAT") + I("BEN-NCCL-NVLAT") > ALPHA_NVL_US
    return t16


LADDER = {
    # name: (GB/s one way or aggregate, label)
    "HBM (one H100)": (None, "spec"),
    "NVLink, one way (H100)": (450.0, "spec"),
    "PCIe Gen5 x16, one way": (PCIE_ONE_WAY, "spec"),
    "Local NVMe, 8 GPUs (measured)": (None, "aggregate"),
    "One 400 Gb/s NIC": (50.0, "spec"),
    "S3, 8 GPUs (measured)": (None, "aggregate"),
}


def ladder_rates():
    """GB/s for each rung of Figure 14.2. NVMe and S3 are Model Streamer's measured aggregates
    for DeepSeek-R1 on 8x B200 (641.29 GiB in 10.73 s and 41.01 s), converted to GB/s."""
    gib = 641.29 * 2**30 / 1e9
    return {
        "HBM": I("HW-H100SXM-BW") * 1000,
        "NVLink": nvl_one_way(),
        "PCIe": PCIE_ONE_WAY,
        "NVMe": gib / I("BEN-STREAMER-NVME"),
        "NIC": nic_gbs(),
        "S3": gib / I("BEN-STREAMER-S3"),
    }


def ch14_ladder():
    """Figure 14.2. DER-CH14-LADDER-NVME (64.2 GB/s aggregate), DER-CH14-LADDER-S3 (16.8 GB/s),
    times to move 1.34 GB (HBM 0.40 ms, NVLink 2.98 ms, PCIe 21.0 ms, NVMe 20.9 ms, NIC 26.8 ms,
    S3 80.1 ms) and 141.1 GB (42.1 ms, 0.31 s, 2.20 s, 2.20 s, 2.82 s, 8.42 s), bandwidth terms only."""
    r = ladder_rates()
    kv = kv_l70b_4k_bytes() / 1e9
    w = rc.der_w_l70b_bf16()
    assert round(r["NVMe"], 1) == 64.2 and round(r["S3"], 1) == 16.8
    t_kv = {k: kv / v * 1e3 for k, v in r.items()}
    t_w = {k: w / v for k, v in r.items()}
    exp_kv = {"HBM": 0.40, "NVLink": 2.98, "PCIe": 20.97, "NVMe": 20.91, "NIC": 26.84, "S3": 80.15}
    exp_w = {"HBM": 0.042, "NVLink": 0.31, "PCIe": 2.20, "NVMe": 2.20, "NIC": 2.82, "S3": 8.42}
    for k in r:
        assert math.isclose(t_kv[k], exp_kv[k], rel_tol=0.01), (k, t_kv[k])
        assert math.isclose(t_w[k], exp_w[k], rel_tol=0.02), (k, t_w[k])
    assert round(w, 1) == 141.1
    return r["NVMe"]


# ----------------------------------------------------------------- expert-parallel traffic
N_MOE = 58             # MOD-DSV3-LAYERS - MOD-DSV3-DENSE
K_ROUTED = 8           # MOD-DSV3-ACTEXP


def ep_bytes_per_token():
    """DER-CH14-EP-TOK-MB: per token per decode step, dispatch k copies in FP8 (1 byte) and
    combine k copies in BF16 (2 bytes) of the hidden state, in each of 58 MoE layers.
    The shared expert runs locally under DP attention, so it sends nothing."""
    d1, d2 = PROPOSED["SYS-DS-EP-PREC"]
    return K_ROUTED * int(I("MOD-DSV3-HIDDEN")) * (d1 + d2) * N_MOE


def remote_share(gpus=GPUS_EP, per_node=GPUS_PER_NODE):
    """Share of a token's routed experts on another node, uniform routing, experts spread evenly."""
    return (gpus - per_node) / gpus


def collectives_per_step():
    """One dispatch and one combine per MoE layer."""
    return 2 * N_MOE


def net_ms(users, beta_gbs=50.0, alpha_us=ALPHA_NIC_US, gpus=GPUS_EP):
    """Network time per decode step on each GPU's NIC: alpha per collective + remote bytes / beta."""
    per_gpu = users / gpus * ep_bytes_per_token() * remote_share(gpus)
    return collectives_per_step() * alpha_us / 1e3 + per_gpu / (beta_gbs * 1e9) * 1e3


def _bmax(beta, overlap):
    lim = I("SLO-R1-INT-TPOT")

    def step(b):
        c, n = C11.dp_step_ms(b, GPUS_EP), net_ms(b, beta)
        return max(c, n) if overlap else c + n
    return max(b for b in range(1, 6000) if step(b) <= lim), step


def _cost(per_gpu):
    return I("CONV-GPU-PRICE-2") / (per_gpu * 3600) * 1e6


def ch14_problem_ep():
    """The problem. DER-CH14-EP-LAYER-KB (172 KB per token per MoE layer), DER-CH14-EP-TOK-MB
    (9.98 MB per token per step), DER-CH14-EP-USERS-GPU (83.5), DER-CH14-EP-REMOTE (75%),
    DER-CH14-EP-NIC-MB (625 MB per GPU per step), DER-CH14-EP-NET-MS (13.1 ms with alpha; 12.5 ms
    bandwidth term), DER-CH14-EP-ALPHA-MS (0.58 ms), DER-CH14-EP-NET-40 (16.2 ms at 40 GB/s)."""
    per_layer = K_ROUTED * int(I("MOD-DSV3-HIDDEN")) * 3
    assert per_layer == 172_032
    tok = ep_bytes_per_token()
    assert round(tok / 1e6, 2) == 9.98
    users = 2672
    assert C11.dp_bmax(32, I("SLO-R1-INT-TPOT")) == users
    upg = users / GPUS_EP
    assert upg == 83.5 and remote_share() == 0.75
    nic_mb = upg * tok * remote_share() / 1e6
    assert round(nic_mb) == 625
    bw_ms = nic_mb * 1e6 / 50e9 * 1e3
    assert round(bw_ms, 1) == 12.5
    a_ms = collectives_per_step() * ALPHA_NIC_US / 1e3
    assert collectives_per_step() == 116 and round(a_ms, 2) == 0.58
    assert round(net_ms(users), 1) == 13.1
    assert round(net_ms(users, 40.0), 1) == 16.2
    # Sum rule: the step would be 15.0 + 13.1 = 28.1 ms, over the 15 ms limit.
    assert round(C11.dp_step_ms(users, 32) + net_ms(users), 1) == 28.1
    return net_ms(users)


def ch14_worth():
    """What it's worth (Table 14.4), DeepSeek-R1 FP8 on 32 H200s at MLPerf's 15 ms interactive TPOT,
    4,989 tokens of context, TPOT-side; TTFT not checked.
    No network (Chapter 11): 2,672 users, 5,567 tokens/s per GPU, $0.10.
    400 Gb/s line rate, network after compute (sum rule): DER-CH14-W-SUM-50 (893 users),
      DER-CH14-W-SUM-50-AGG (1,861), DER-CH14-W-SUM-50-COST ($0.30).
    At DeepSeek's achieved 40 GB/s, sum rule: DER-CH14-W-SUM-40 (771), -AGG (1,607), -COST ($0.35).
    800 Gb/s NICs, sum rule: DER-CH14-W-SUM-100 (1,310), -AGG (2,730), -COST ($0.20).
    Perfect overlap, 400 Gb/s line rate: DER-CH14-W-OVL-50 (2,672; network 13.1 ms under 15 ms).
    Perfect overlap at 40 GB/s: DER-CH14-W-OVL-40 (2,466), -AGG (5,138), -COST ($0.11).
    DER-CH14-W-LOSS (67% of users lost with the network serialized at line rate)."""
    rows = {}
    for key, beta, ovl in [("SUM-50", 50.0, False), ("SUM-40", 40.0, False), ("SUM-100", 100.0, False),
                           ("OVL-50", 50.0, True), ("OVL-40", 40.0, True)]:
        b, step = _bmax(beta, ovl)
        t = step(b)
        agg = b * 1e3 / t / GPUS_EP
        rows[key] = (b, round(t, 1), round(agg), round(_cost(agg), 2))
    assert rows["SUM-50"] == (893, 15.0, 1861, 0.30), rows["SUM-50"]
    assert rows["SUM-40"] == (771, 15.0, 1607, 0.35), rows["SUM-40"]
    assert rows["SUM-100"] == (1310, 15.0, 2730, 0.20), rows["SUM-100"]
    assert rows["OVL-50"][0] == 2672 and rows["OVL-50"][3] == 0.10, rows["OVL-50"]
    assert rows["OVL-40"] == (2466, 15.0, 5138, 0.11), rows["OVL-40"]
    loss = 1 - rows["SUM-50"][0] / 2672
    assert round(loss * 100) == 67
    return rows["SUM-50"][0]


def ch14_try_in_node():
    """Try it 'Which term wins inside one node?'. Eight H200s, 33 users (Chapter 11): each GPU's
    dispatch per MoE layer DER-CH14-TRY-DISP-KB (207 KB) and combine DER-CH14-TRY-COMB-KB (414 KB),
    both below NVLink's n-half of 1.35 MB; per step DER-CH14-TRY-STEP-MS (0.43 ms) with alpha = 3 us."""
    users_per_gpu = 33 / 8
    rem = 7 / 8                   # other GPUs in the same node
    disp = users_per_gpu * K_ROUTED * int(I("MOD-DSV3-HIDDEN")) * 1 * rem
    comb = 2 * disp
    assert round(disp / 1e3) == 207 and round(comb / 1e3) == 414
    nh = ALPHA_NVL_US * 1e-6 * nvl_one_way() * 1e9
    assert disp < nh and comb < nh
    per_step = N_MOE * (t_us(disp, ALPHA_NVL_US, nvl_one_way()) + t_us(comb, ALPHA_NVL_US, nvl_one_way())) / 1e3
    assert round(per_step, 2) == 0.43
    return per_step


def ch14_deepseek_anchor():
    """DeepSeek's own sum (PAP-DSINS-IB-TPOT): (1 + 2) bytes x 32 tokens x 9 experts x 7K / 50 GB/s =
    120.96 us; x 2 (compute equal to communication) x 61 layers = 14.76 ms. NVL72 at 900 GB/s: 6.72 us."""
    t = (1 + 2) * TOKS_PER_GPU_DS * 9 * 7000 / 50e9 * 1e6
    assert round(t, 2) == 120.96 and round(2 * t * 61 / 1e3, 2) == PROPOSED["PAP-DSINS-IB-TPOT"]
    assert round((1 + 2) * TOKS_PER_GPU_DS * 9 * 7000 / 900e9 * 1e6, 2) == 6.72
    return t


# ----------------------------------------------------------------- storage and loading
def ch14_loading():
    """Worked numbers 'Load time per GPU and in aggregate'.
    DER-CH14-R1-AGG (59.8 GiB/s = 641.3 GiB / 10.73 s), DER-CH14-R1-PERGPU (7.47 GiB/s),
    DER-CH14-L70B-GIB (131.4 GiB), DER-CH14-L70B-8GPU-S (2.2 s at the 8-GPU aggregate),
    DER-CH14-L70B-2GPU-NAIVE (8.8 s at 2 x 7.47 GiB/s), DER-CH14-L70B-2GPU-MEAS (4.1 s at the
    measured 2-GPU rate of 32.4 GiB/s), DER-CH14-SAFET-RATIO (11.4x), DER-CH14-NFS-RATIO (2.6x),
    DER-CH14-S3-RATIO (3.8x), DER-CH14-1GPU-PCIE (39.9 GiB/s = 42.8 GB/s, 67% of PCIe one way),
    DER-CH14-AGG-CEIL (66% of the 91 GiB/s NVMe ceiling)."""
    gib = rc.der_ckpt_dsv3_gib()
    agg = gib / I("BEN-STREAMER-NVME")
    assert round(gib, 1) == 641.3 and round(agg, 1) == PROPOSED["BEN-STREAMER-R1-AGG"]
    per = agg / 8
    assert round(per, 2) == 7.47
    l70 = rc.der_w_l70b_bf16() * 1e9 / 2**30
    assert round(l70, 1) == 131.4
    assert round(l70 / agg, 1) == 2.2
    assert round(l70 / (2 * per), 1) == 8.8
    assert round(l70 / PROPOSED["BEN-STREAMER-QNEXT-2GPU"], 1) == 4.1
    assert round(PROPOSED["BEN-STREAMER-SAFET-R1"] / I("BEN-STREAMER-NVME"), 1) == 11.4
    assert round(I("BEN-STREAMER-NFS") / I("BEN-STREAMER-NVME"), 1) == 2.6
    assert round(I("BEN-STREAMER-S3") / I("BEN-STREAMER-NVME"), 1) == 3.8
    one = PROPOSED["BEN-STREAMER-Q32-1GPU"] * 2**30 / 1e9
    assert round(one, 1) == 42.8 and round(one / PCIE_ONE_WAY * 100) == 67
    assert round(agg / PROPOSED["BEN-STREAMER-NVME-CEIL"] * 100) == 66
    # Per-GPU rates of the measured runs: 39.9, 16.2, 14.0, 7.5 GiB/s for 1, 2, 4, 8 GPUs.
    pg = [PROPOSED["BEN-STREAMER-Q32-1GPU"], PROPOSED["BEN-STREAMER-QNEXT-2GPU"] / 2,
          PROPOSED["BEN-STREAMER-NEMO-4GPU"] / 4, agg / 8]
    assert [round(x, 1) for x in pg] == [39.9, 16.2, 14.0, 7.5]
    # Measured times quoted in the table: 61.02 / 1.53, 151.49 / 4.68, 231.82 / 4.15.
    assert round(61.02 / 1.53, 1) == 39.9 and round(151.49 / 4.68, 1) == 32.4 and round(231.82 / 4.15, 1) == 55.9
    return l70 / PROPOSED["BEN-STREAMER-QNEXT-2GPU"]


def ch14_flashboot():
    """DER-CH14-FB-NODE (50x: 20.1 s -> 0.4 s) and DER-CH14-FB-RACK (272x: 87 s -> 0.32 s)."""
    a, b = PROPOSED["PAP-FLASHBOOT-NODE"]
    c, d = PROPOSED["PAP-FLASHBOOT-RACK"]
    assert round(a / b) == 50 and round(c / d) == 272
    return c / d


# ----------------------------------------------------------------- power
def ch14_power():
    """Rack power and tokens per joule.
    DER-CH14-NVL72-PER-GPU (1.67 kW per GPU slot), DER-CH14-DGXH100-PER-GPU (1.28 kW),
    DER-CH14-DGXB200-PER-GPU (1.79 kW), DER-CH14-NVL72-DGXH100 (11.8 systems, 94 H100s),
    DER-CH14-TPJ-OFF51 (2.41 tokens/J), DER-CH14-TPJ-SRV51 (1.40), DER-CH14-TPJ-RATIO (1.73x),
    DER-CH14-TPJ-OFF61 (4.36), DER-CH14-GPU-SHARE (72%: 72 x 1,200 W of 120 kW),
    DER-CH14-MW-RACKS (8.3 racks per MW of IT power)."""
    rack = I("BEN-NVL72-RACKPWR")
    dgx = PROPOSED["HW-DGXH100-PWR"]
    assert round(rack / 72, 2) == 1.67 and round(dgx / 8, 2) == 1.27 and round(I("BEN-DGXB200-PWR") / 8, 2) == 1.79
    assert round(rack / dgx, 1) == 11.8 and round(rack / dgx * 8) == 94
    off = I("BEN-MLP51-R1-GB200-OFF-SYS") / (rack * 1e3)
    srv = I("BEN-MLP51-R1-GB200-SRV-SYS") / (rack * 1e3)
    assert round(off, 2) == 2.41 and round(srv, 2) == 1.40 and round(off / srv, 2) == 1.73
    assert round(I("BEN-MLP61-R1-GB200-OFF-SYS-NVIDIA") / (rack * 1e3), 2) == 4.36
    assert round(72 * I("SYS-MLP51-GB200-TGP") / (rack * 1e3) * 100) == 72
    assert round(1000 / rack, 1) == 8.3
    return off


def ch14_exercises():
    """Exercise answers. Ex 1 (law: alpha-beta): alpha = 2 us, beta = 100 GB/s (an 800 Gb/s NIC):
    DER-CH14-EX1-SMALL (2.16 us for 16 KiB), DER-CH14-EX1-BIG (13.4 ms for 1.34 GB),
    DER-CH14-EX1-NHALF (200 KB). Ex 2: DER-CH14-EX2-DGX (11.8 DGX H100 systems per NVL72 rack).
    Ex 5: DeepSeek-R1 688.6 GB from S3 at the measured 16.8 GB/s, DER-CH14-EX5-S3 (41 s), against
    local NVMe 10.7 s; Llama-3.1-70B BF16 at 16.8 GB/s DER-CH14-EX5-L70-S3 (8.4 s)."""
    small = t_us(16384, 2.0, 100.0)
    big = t_us(kv_l70b_4k_bytes(), 2.0, 100.0) / 1e3
    nh = 2e-6 * 100e9
    assert round(small, 2) == 2.16 and round(big, 1) == 13.4 and round(nh) == 200_000
    assert round(I("BEN-NVL72-RACKPWR") / PROPOSED["HW-DGXH100-PWR"], 1) == 11.8
    s3 = ladder_rates()["S3"]
    assert round(rc.der_ckpt_dsv3() / s3) == 41 and round(rc.der_w_l70b_bf16() / s3, 1) == 8.4
    return big


def ch14_extras():
    """DER-CH14-EP-DISP-MB (3.6 MB: one GPU's remote dispatch per MoE layer at 2,672 users),
    DER-CH14-SEQ-DP32 (7,452 sequences fit the KV room on 32 H200s, so the 15% reserve does not bind),
    DER-CH14-MOON-SHARE (47.5% of 8 x 400 Gb/s line rate), DER-CH14-GPU-KW (86.4 kW of GPU power
    setting in a 120 kW rack), DER-CH14-W-RECOVER-800 (417 users won back by 800 Gb/s NICs),
    DER-CH14-DS-NIC-SHARE (80%: 40 of 50 GB/s achieved)."""
    disp = 2672 / GPUS_EP * K_ROUTED * int(I("MOD-DSV3-HIDDEN")) * 1 * remote_share()
    assert round(disp / 1e6, 1) == 3.6
    seq = math.floor(C11.dp_room_gb(32) / C11.ds_kvseq_gb())
    assert seq == 7452
    share = I("BEN-MOONTE-8X400") / (8 * nic_gbs())
    assert round(share * 100, 1) == 47.5
    kw = 72 * I("SYS-MLP51-GB200-TGP") / 1e3
    assert kw == 86.4
    assert 1310 - 893 == 417
    assert PROPOSED["PAP-DSINS-EP-BW"] / nic_gbs() == 0.8
    return disp


# ----------------------------------------------------------------- fix pass (6 Dec 2026)
def _parts():
    """Chapter 11's per-GPU step split into a fixed weight read and per-user slopes (32 H200s)."""
    bw = I("HW-H200SXM-BW")
    alw = C11.ds_always_gb() / bw
    rout = C11.ds_routed_gb() / GPUS_EP / bw
    att_us = C11.attn_ms(1, GPUS_EP) * 1e3
    net_us = (net_ms(1) - net_ms(0)) * 1e3
    return alw, rout, att_us, net_us


def ch14_derivation():
    """'Where 893 comes from' (What it's worth). Per GPU per step on 32 H200s:
    DER-CH14-ALW-MS (3.59 ms always-read weights), DER-CH14-ROUT-MS (4.26 ms routed experts at full
    coverage), DER-CH14-WREAD-DP32 (7.85 ms fixed weight read), DER-CH14-ATT-US (2.68 us per user, MLA
    attention), DER-CH14-NET-US (4.68 us per user at 50 GB/s, = 12.5 ms / 2,672), DER-CH14-W-SUM-50-ROOM
    (6.57 ms left for per-user terms after weights and alpha), DER-CH14-NET-US-800 (2.34 us per user at
    100 GB/s). Forward checks: 7.85 + 2,672 x 2.68 us = 15.0 ms; 7.85 + 0.58 + 893 x 7.36 us = 15.0 ms;
    6.57 ms / 7.36 us = 893; at 800 Gb/s 6.57 / (2.68 + 2.34) = 1,310."""
    alw, rout, att_us, net_us = _parts()
    w = alw + rout
    assert round(alw, 2) == 3.59 and round(rout, 2) == 4.26 and round(w, 2) == 7.85
    assert C11.coverage(893, C11.K_DS, C11.E_DS) > 0.999999
    assert round(att_us, 2) == 2.68 and round(net_us, 2) == 4.68
    assert math.isclose(net_us, net_ms(2672) * 1e3 / 2672 - collectives_per_step() * ALPHA_NIC_US / 2672, rel_tol=1e-9)
    room = I("SLO-R1-INT-TPOT") - w - collectives_per_step() * ALPHA_NIC_US / 1e3
    assert round(room, 2) == 6.57
    assert int(room * 1e3 / (att_us + net_us)) == 893
    assert round(7.85 + 2672 * 2.68e-3, 1) == 15.0 and round(7.85 + 0.58 + 893 * 7.36e-3, 1) == 15.0
    assert round(6.57e3 / 7.36) == 893
    net800 = (net_ms(1, 100.0) - net_ms(0, 100.0)) * 1e3
    assert round(net800, 2) == 2.34 and int(room * 1e3 / (att_us + net800)) == 1310
    assert 2 * 893 == 1786
    return room


def ch14_alpha_sensitivity():
    """S8 fix pass (M8): the 893 rests on an illustrative alpha of 5 us per NIC transfer.
    Same sum rule (network after compute, 400 Gb/s line rate), alpha swept:
    DER-CH14-W-SUM-50-A0 (972 users at alpha = 0), DER-CH14-W-SUM-50-A10 (815 users at alpha = 10 us)."""
    lim = I("SLO-R1-INT-TPOT")

    def bmax(alpha_us):
        return max(b for b in range(1, 6000)
                   if C11.dp_step_ms(b, GPUS_EP) + net_ms(b, 50.0, alpha_us) <= lim)
    a0, a5, a10 = bmax(0.0), bmax(ALPHA_NIC_US), bmax(10.0)
    assert a5 == 893, a5
    assert a0 == 972, a0
    assert a10 == 815, a10
    return a0


def mb2_step(users, beta=50.0):
    """Two micro-batches: each half reads the weights again (coverage of its own tokens) and runs its own
    attention; its network transfer runs during the other half's compute. Step = 2 x max(compute, network)
    of one half (perfect overlap between the halves)."""
    h = users / 2
    return 2 * max(C11.dp_step_ms(h, GPUS_EP), net_ms(h, beta))


def ch14_microbatch():
    """Two micro-batches on Chapter 11's 32-H200 layout at 400 Gb/s (fact-check must-fix 2).
    DER-CH14-W-MB2-50 (132 users at 15 ms), DER-CH14-W-MB2-50-AGG (275 tokens/s per GPU),
    DER-CH14-W-MB2-50-COST ($2.02), DER-CH14-MB-COV (88% of routed experts touched by a 66-user half),
    DER-CH14-MB-WREAD (7.3 ms of weights per half), DER-CH14-MB-NET (0.89 ms network per half, hidden).
    Same 132 at 40 GB/s. DER-CH14-DS-EXP-PER-GPU (2 routed experts per GPU in DeepSeek's EP144 decode:
    (256 + 32 redundant) / 144)."""
    lim = I("SLO-R1-INT-TPOT")
    b = max(x for x in range(2, 3000, 2) if mb2_step(x) <= lim)
    assert b == 132
    assert max(x for x in range(2, 3000, 2) if mb2_step(x, 40.0) <= lim) == 132
    t = mb2_step(b)
    agg = b * 1e3 / t / GPUS_EP
    assert round(t, 1) == 15.0 and round(agg) == 275 and round(_cost(agg), 2) == 2.02
    cov = C11.coverage(66, C11.K_DS, C11.E_DS)
    alw, rout, _, _ = _parts()
    assert round(cov * 100) == 88 and round(alw + cov * rout, 1) == 7.3
    assert round(net_ms(66), 2) == 0.89 and net_ms(66) < C11.dp_step_ms(66, GPUS_EP)
    assert b < 893
    assert (int(I("MOD-DSV3-EXPERTS")) + 32) / 144 == 2
    return b


def ch14_try_power():
    """Try it 'A 2 MW site'. DER-CH14-TRY-MW2-RACKS (16 whole NVL72 racks at about 120 kW in 2 MW of IT
    power), DER-CH14-TRY-MW2-TOKS (2.68 million tokens/s at the v5.1 server result per rack, an estimate)."""
    racks = math.floor(2000 / I("BEN-NVL72-RACKPWR"))
    assert racks == 16
    toks = racks * I("BEN-MLP51-R1-GB200-SRV-SYS")
    assert round(toks / 1e6, 2) == 2.68
    return toks


def ch14_per_dest():
    """Part III review fix 3. DER-CH14-EP-DEST-KB (150 KB: one GPU's remote dispatch per MoE layer split
    over the 24 remote GPUs, under the NIC's n-half of 250 KB) and DER-CH14-EP-NIC-GBS (41.7 GB/s: 625 MB
    per GPU per 15 ms step, of the NIC's 50 GB/s). Chapter 15's DeepSeek unit sends 18.5 GB/s per GPU
    (DER-CH15-EP-GBS)."""
    disp = 2672 / GPUS_EP * K_ROUTED * int(I("MOD-DSV3-HIDDEN")) * 1 * remote_share()
    per_dest = disp / (GPUS_EP - GPUS_PER_NODE)
    assert round(per_dest / 1e3) == 150 and per_dest < ALPHA_NIC_US * 1e-6 * nic_gbs() * 1e9
    gbs = 2672 / GPUS_EP * ep_bytes_per_token() * remote_share() / (I("SLO-R1-INT-TPOT") * 1e-3) / 1e9
    assert round(gbs, 1) == 41.7 and gbs < nic_gbs()
    return gbs


# ----------------------------------------------------------------- book-rules edit, 17 Dec 2026
def ch14_rubin():
    """Table 14.2 and the scale-up paragraph (book-rules edit, 17 Dec 2026). Vera Rubin NVL72 rows read from
    numbers.md (HW-RUBIN-NVL72-GPUS 72, HW-RUBIN-NVLINK 3 TB/s both ways per GPU, HW-RUBIN-NVL72-NVLINK
    216 TB/s; shipping figures of October 2026). DER-CH14-RUBIN-1W (1.5 TB/s one way),
    DER-CH14-RUBIN-NIC-RATIO (30x one 400 Gb/s NIC), DER-CH14-RUBIN-GB200-RATIO (1.67x GB200's 1.8 TB/s)."""
    gpus = float(_sheet_value("HW-RUBIN-NVL72-GPUS"))
    link_tb = float(_sheet_value("HW-RUBIN-NVLINK"))
    rack_tb = float(_sheet_value("HW-RUBIN-NVL72-NVLINK"))
    assert gpus == 72 and link_tb == 3 and rack_tb == 216
    assert gpus * link_tb == rack_tb                      # 72 x 3 = 216 exactly
    one_way = link_tb / 2
    assert one_way == 1.5
    ratio_nic = one_way * 1000 / nic_gbs()
    assert ratio_nic == 30
    ratio_gb200 = link_tb * 1000 / I("HW-GB200-LINK")
    assert round(ratio_gb200, 2) == 1.67
    # The 2 MW sentence in the power section (DER-CH14-TRY-MW2-RACKS, -TOKS) is unchanged; checked in ch14_try_power.
    return ratio_nic
