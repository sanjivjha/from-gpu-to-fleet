"""Chapter 13 checks: inference engines (style v2, written 6 Dec 2026).

Every value Chapter 13 quotes that is our own arithmetic is computed and
asserted here: the MLPerf v5.1 per-GPU divisions, their spreads, the cost per
million tokens, the GPU counts for an example load, the bandwidth-scaling
Try it, the KV-token Try it and the exercise answers.

PROPOSED holds the eight MLPerf v5.1 Llama-3.1-8B system results the chapter
quotes. They were verified by the second reader on 6 Dec 2026 and are numbers.md
rows ("Part II additions"); the name is historical. ch13_check_proposed() asserts each one against
the local MLCommons JSON copy (sources/fulltext/mlperf/summary_v5.1.json), so
the chapter cannot drift from the published table.

Other inputs come from the sheet through rc.I(...). Inputs that recompute.INPUTS
may not carry yet are registered with setdefault and asserted against
sources/numbers.md where they live there.
"""
import json
import math
import os
import re
import sys

# Runs both through tools/recompute.py (which registers itself as "recompute")
# and stand-alone: python3 tools/recompute_ch/ch13.py
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import recompute as rc  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
I = rc.I

# Proposed BEN rows (MLPerf Inference v5.1, datacenter, closed, available,
# llama3.1-8b, FP8 weights). Key: (result ID, scenario).
PROPOSED = {
    "BEN-MLP51-L8B-H100-VLLM-SRV-SYS": ("5.1-0083", "Server", 5103.99, 1),
    "BEN-MLP51-L8B-H100-VLLM-OFF-SYS": ("5.1-0083", "Offline", 5777.08, 1),
    "BEN-MLP51-L8B-H200-0014-SRV-SYS": ("5.1-0014", "Server", 41291.0, 8),
    "BEN-MLP51-L8B-H200-0014-OFF-SYS": ("5.1-0014", "Offline", 58304.3, 8),
    "BEN-MLP51-L8B-H200-0079-SRV-SYS": ("5.1-0079", "Server", 57970.4, 8),
    "BEN-MLP51-L8B-H200-0079-OFF-SYS": ("5.1-0079", "Offline", 56917.3, 8),
    "BEN-MLP51-L8B-H200-0049-SRV-SYS": ("5.1-0049", "Server", 64914.6, 8),
    "BEN-MLP51-L8B-H200-0049-OFF-SYS": ("5.1-0049", "Offline", 66036.8, 8),
}
for _k, (_id, _sc, _v, _n) in PROPOSED.items():
    rc.INPUTS.setdefault(_k, _v)

# Proposed BEN rows read from each run's mlperf_log_detail.txt in
# github.com/mlcommons/inference_results_v5.1 (closed/<submitter>/results/<system>/
# llama3.1-8b/Server/performance/run_1/). Not in the local JSON, so they are asserted
# for internal consistency below: tokens/s divided by completed queries/s must give the
# same mean output length (about 129 tokens) in every run.
LOGS = {
    # result ID: (requested_server_target_qps, completed queries/s, p99 TTFT ms, p99 TPOT ms)
    "5.1-0014": (320, 320.084, 372.175, 12.666),
    "5.1-0079": (450, 449.381, 362.653, 26.323),
    "5.1-0049": (505, 503.212, 371.099, 90.351),
    "5.1-0083": (39.5, 39.5644, 1911.170, 25.129),
}
for _rid, (_q, _c, _ttft, _tpot) in LOGS.items():
    rc.INPUTS.setdefault(f"BEN-MLP51-L8B-{_rid[4:]}-QPS", _q)
    rc.INPUTS.setdefault(f"BEN-MLP51-L8B-{_rid[4:]}-TPOT99", _tpot)
    rc.INPUTS.setdefault(f"BEN-MLP51-L8B-{_rid[4:]}-TTFT99", _ttft)

# Sheet rows that recompute.INPUTS may not carry yet (values as in numbers.md).
SHEET = {
    "CONV-GPU-PRICE-2": 2.0,            # USD per GPU-hour, DeepSeek's published assumption
    "BEN-VLLM060-8B-TPUT": 2.7,         # x, vLLM v0.6.0 against v0.5.3 (vendor claim)
}
for _k, _v in SHEET.items():
    rc.INPUTS.setdefault(_k, _v)
    assert rc.I(_k) == _v, (_k, rc.I(_k), _v)

# Example inputs the chapter labels as such (never measurements).
EXAMPLE = {
    "load_tokens_per_s": 100_000,   # "What it's worth": an example aggregate load
    "ex1_gpus_before": 27,          # exercise 1
    "ex2_cpu_share": 0.30,          # exercise 2 (law: Amdahl)
    "ex5_rate_a": 20,               # exercise 5: req/s per replica on engine A
    "ex5_rate_b": 26,               # exercise 5: req/s per replica on engine B
    "ex5_gpus_per_replica": 2,
    "ex5_load": 520,                # req/s
}

H200_IDS = ["0014", "0079", "0049"]


def _per_gpu(key):
    return I(key) / PROPOSED[key][3]


def _cost_per_mtok(tokens_per_s):
    """USD per million tokens at CONV-GPU-PRICE-2 for one GPU at this rate."""
    return I("CONV-GPU-PRICE-2") / (tokens_per_s * 3600) * 1e6


def ch13_check_proposed():
    """Assert every proposed MLPerf v5.1 value against the local MLCommons JSON copy."""
    path = os.path.join(ROOT, "sources", "fulltext", "mlperf", "summary_v5.1.json")
    rows = json.load(open(path))
    rows = rows if isinstance(rows, list) else list(rows.values())
    for key, (rid, scen, val, n) in PROPOSED.items():
        hit = [r for r in rows if r.get("ID") == rid and r.get("Model") == "llama3.1-8b"
               and r.get("Scenario") == scen and r.get("Category") == "closed"]
        assert len(hit) == 1, (key, len(hit))
        r = hit[0]
        assert math.isclose(float(r["Performance_Result"]), val, rel_tol=1e-9), (key, r["Performance_Result"])
        assert int(r["a#"]) * int(r["Nodes"]) == n, (key, r["a#"], r["Nodes"])
        assert r["weight_data_types"] == "fp8" and r["Availability"] == "available", key
        acc = r["Accelerator"]
        if rid == "5.1-0083":
            assert "H100-SXM-80GB" in acc and "vLLM 0.10.0" in r["Software"], (acc, r["Software"])
        else:
            assert "H200-SXM-141GB" in acc and "TensorRT" in r["Software"], (acc, r["Software"])
    return len(PROPOSED)


def ch13_h200_per_gpu():
    """DER-CH13-H200-<id>-SRV/OFF: per-GPU tokens/s (derived; not an official MLPerf metric).
    Server 5,161 / 7,246 / 8,114; offline 7,288 / 7,115 / 8,255."""
    srv = [_per_gpu(f"BEN-MLP51-L8B-H200-{i}-SRV-SYS") for i in H200_IDS]
    off = [_per_gpu(f"BEN-MLP51-L8B-H200-{i}-OFF-SYS") for i in H200_IDS]
    assert [round(v) for v in srv] == [5161, 7246, 8114], srv
    assert [round(v) for v in off] == [7288, 7115, 8255], off
    return srv[2]


def ch13_spreads():
    """DER-CH13-SPREAD-SRV (1.57x) and DER-CH13-SPREAD-OFF (1.16x): best over worst
    of the three H200 TensorRT entries; also the server share of offline per entry
    (DER-CH13-SRVOFF-0014 0.71, -0049 0.98)."""
    srv = [I(f"BEN-MLP51-L8B-H200-{i}-SRV-SYS") for i in H200_IDS]
    off = [I(f"BEN-MLP51-L8B-H200-{i}-OFF-SYS") for i in H200_IDS]
    s, o = max(srv) / min(srv), max(off) / min(off)
    assert round(s, 2) == 1.57 and round(o, 2) == 1.16, (s, o)
    r14 = I("BEN-MLP51-L8B-H200-0014-SRV-SYS") / I("BEN-MLP51-L8B-H200-0014-OFF-SYS")
    r49 = I("BEN-MLP51-L8B-H200-0049-SRV-SYS") / I("BEN-MLP51-L8B-H200-0049-OFF-SYS")
    assert round(r14, 2) == 0.71 and round(r49, 2) == 0.98, (r14, r49)
    return s


def ch13_cost_and_gpus():
    """What it's worth. DER-CH13-COST-H200-LO ($0.108) and -HI ($0.068) per million tokens
    at $2 per GPU-hour; DER-CH13-GPUS-LO (20) and -HI (13) GPUs for an example 100,000
    tokens/s (the full gap; DER-CH13-GPUS-SAVED was retired in the fix pass). DER-CH13-COST-H100-VLLM ($0.109) for the one-GPU
    vLLM row; DER-CH13-COST-RATIO-B1 (23x) against Chapter 1's one-user $2.49."""
    lo = _per_gpu("BEN-MLP51-L8B-H200-0014-SRV-SYS")
    hi = _per_gpu("BEN-MLP51-L8B-H200-0049-SRV-SYS")
    c_lo, c_hi = _cost_per_mtok(lo), _cost_per_mtok(hi)
    assert round(c_lo, 3) == 0.108 and round(c_hi, 3) == 0.068, (c_lo, c_hi)
    load = EXAMPLE["load_tokens_per_s"]
    g_lo, g_hi = math.ceil(load / lo), math.ceil(load / hi)
    assert (g_lo, g_hi, g_lo - g_hi) == (20, 13, 7), (g_lo, g_hi)
    h100 = I("BEN-MLP51-L8B-H100-VLLM-SRV-SYS")
    c_h100 = _cost_per_mtok(h100)
    assert round(c_h100, 3) == 0.109, c_h100
    # Chapter 1's one-user cost (DER-CH01-COST-MTOK-B1 = $2.49), recomputed from its own inputs.
    c_b1 = _cost_per_mtok(I("HW-H100SXM-BW") * 1e12 / (rc.der_pmm_l8b() * 2.0))
    assert round(c_b1, 2) == 2.49, c_b1
    assert round(c_b1 / c_h100) == 23, c_b1 / c_h100
    return c_hi


def ch13_bandwidth_scaling():
    """Try it 'Is TensorRT faster than vLLM here?': DER-CH13-H100-SCALED (7,313 tokens/s):
    the one-GPU vLLM server result scaled by the H200/H100 bandwidth ratio (1.43). It
    lands inside the H200 TensorRT range (5,161 to 8,114), so the table cannot rank engines."""
    ratio = I("HW-H200SXM-BW") / I("HW-H100SXM-BW")
    v = I("BEN-MLP51-L8B-H100-VLLM-SRV-SYS") * ratio
    assert round(ratio, 2) == 1.43 and round(v) == 7313, (ratio, v)
    lo = _per_gpu("BEN-MLP51-L8B-H200-0014-SRV-SYS")
    hi = _per_gpu("BEN-MLP51-L8B-H200-0049-SRV-SYS")
    assert lo < v < hi
    return v


def ch13_kv_tokens_try_it():
    """Try it 'Predict the cache, then read the log': DER-CH13-KV-TOKENS-15 (about 396,000
    tokens) = Chapter 3's KV room (51.9 GB at the 15% reserve) / 128 KiB per token (BF16)."""
    room = rc._usable("HW-H100SXM-HBM") - rc.der_w_l8b_bf16()
    toks = room * 1e9 / rc.der_kv_l8b()
    assert round(room, 1) == 51.9 and round(toks, -3) == 396_000, (room, toks)
    return toks


def ch13_exercises():
    """Exercise answers. DER-CH13-EX1 (10 GPUs: 27 / 2.7), DER-CH13-EX2 (1.43x, Amdahl with
    s = 0.7 after removing a 30% share), DER-CH13-EX5-A (52 GPUs) and -B (40 GPUs)."""
    ex1 = math.ceil(EXAMPLE["ex1_gpus_before"] / I("BEN-VLLM060-8B-TPUT"))
    assert ex1 == 10, ex1
    ex2 = 1 / (1 - EXAMPLE["ex2_cpu_share"])
    assert round(ex2, 2) == 1.43, ex2
    a = math.ceil(EXAMPLE["ex5_load"] / EXAMPLE["ex5_rate_a"]) * EXAMPLE["ex5_gpus_per_replica"]
    b = math.ceil(EXAMPLE["ex5_load"] / EXAMPLE["ex5_rate_b"]) * EXAMPLE["ex5_gpus_per_replica"]
    assert (a, b) == (52, 40), (a, b)
    return ex2


def ch13_check_sheet():
    """Assert SHEET values equal their numbers.md / NOTATION.md cells where the row exists."""
    text = open(os.path.join(ROOT, "sources", "numbers.md")).read()
    m = re.search(r"^\| BEN-VLLM060-8B-TPUT \| ([^|]+) \|", text, re.M)
    assert m and float(m.group(1).strip()) == SHEET["BEN-VLLM060-8B-TPUT"], m
    return len(SHEET)


def ch13_operating_points():
    """The spread is the operating point. DER-CH13-QPS-RATIO (1.58): requested arrival rate
    of 5.1-0049 over 5.1-0014 (505 / 320). Every run's tokens per completed query is the
    same (about 129), so server tokens/s follows the requested rate. p99 TPOT runs from
    12.7 ms (5.1-0014) to 90.4 ms (5.1-0049) under the 100 ms limit; the one-GPU vLLM run
    sat at a p99 TTFT of 1.91 s under the 2 s limit."""
    keys = {"5.1-0014": "BEN-MLP51-L8B-H200-0014-SRV-SYS", "5.1-0079": "BEN-MLP51-L8B-H200-0079-SRV-SYS",
            "5.1-0049": "BEN-MLP51-L8B-H200-0049-SRV-SYS", "5.1-0083": "BEN-MLP51-L8B-H100-VLLM-SRV-SYS"}
    per_query = [I(k) / LOGS[r][1] for r, k in keys.items()]
    assert all(128.5 < v < 129.5 for v in per_query), per_query
    ratio = LOGS["5.1-0049"][0] / LOGS["5.1-0014"][0]
    assert round(ratio, 2) == 1.58, ratio
    assert all(LOGS[r][3] < 100 and LOGS[r][2] < 2000 for r in LOGS)
    assert round(LOGS["5.1-0014"][3], 1) == 12.7 and round(LOGS["5.1-0049"][3], 1) == 90.4
    assert round(LOGS["5.1-0083"][2] / 1000, 2) == 1.91
    return ratio


def ch13_tail_rates():
    """What it's worth. DER-CH13-RATE-TPOT90 (11.1 tokens/s per request at the p99 TPOT of
    5.1-0049, 90.4 ms) and DER-CH13-RATE-TPOT13 (79 tokens/s per request at 12.7 ms, 5.1-0014)."""
    r90 = 1000 / LOGS["5.1-0049"][3]
    r13 = 1000 / LOGS["5.1-0014"][3]
    assert round(r90, 1) == 11.1 and round(r13) == 79, (r90, r13)
    return r90


def ch13_split():
    """Fact-check must-fix 4: split the 1.57x server spread into system and operating point.
    DER-CH13-OFF-RATIO (1.13): offline ceiling of 5.1-0049 over 5.1-0014 (the systems).
    DER-CH13-SRVOFF-0014 (0.71) and DER-CH13-SRVOFF-0049 (0.98): server result as a share of
    the same system's offline result. DER-CH13-OP-RATIO (1.39): the ratio of those shares
    (the operating point). 1.13 x 1.39 = 1.57. DER-CH13-QPS-CEIL-0014 (452 queries/s): the
    5.1-0014 offline result in queries/s at its own 129 tokens per query, below the 505 that
    5.1-0049 was sent."""
    off14, off49 = I("BEN-MLP51-L8B-H200-0014-OFF-SYS"), I("BEN-MLP51-L8B-H200-0049-OFF-SYS")
    srv14, srv49 = I("BEN-MLP51-L8B-H200-0014-SRV-SYS"), I("BEN-MLP51-L8B-H200-0049-SRV-SYS")
    off_ratio = off49 / off14
    s14, s49 = srv14 / off14, srv49 / off49
    op_ratio = s49 / s14
    assert round(off_ratio, 2) == 1.13 and round(s14, 2) == 0.71 and round(s49, 2) == 0.98
    assert round(op_ratio, 2) == 1.39, op_ratio
    assert math.isclose(off_ratio * op_ratio, srv49 / srv14, rel_tol=1e-12)
    tok_per_q = srv14 / LOGS["5.1-0014"][1]
    ceil_q = off14 / tok_per_q
    assert round(ceil_q) == 452 and ceil_q < LOGS["5.1-0049"][0], ceil_q
    return op_ratio


def ch13_config_only():
    """What it's worth, configuration alone. Run the 5.1-0014 system at 5.1-0049's share of its
    own offline ceiling (0.983): DER-CH13-CFG-PERGPU (7,164 tokens/s per GPU),
    DER-CH13-COST-CFG ($0.078, about 8 cents per million tokens at $2 per GPU-hour),
    DER-CH13-GPUS-CFG (14 GPUs for the example 100,000 tokens/s), DER-CH13-GPUS-SAVED-CFG
    (6 of 20) and DER-CH13-GPUS-SAVED-CFG-PCT (30%). The last GPU of the gap to 13 belongs
    to the faster system."""
    share49 = I("BEN-MLP51-L8B-H200-0049-SRV-SYS") / I("BEN-MLP51-L8B-H200-0049-OFF-SYS")
    per_gpu = _per_gpu("BEN-MLP51-L8B-H200-0014-OFF-SYS") * share49
    assert round(per_gpu) == 7164, per_gpu
    cost = _cost_per_mtok(per_gpu)
    assert round(cost, 3) == 0.078, cost
    gpus = math.ceil(EXAMPLE["load_tokens_per_s"] / per_gpu)
    lo = math.ceil(EXAMPLE["load_tokens_per_s"] / _per_gpu("BEN-MLP51-L8B-H200-0014-SRV-SYS"))
    hi = math.ceil(EXAMPLE["load_tokens_per_s"] / _per_gpu("BEN-MLP51-L8B-H200-0049-SRV-SYS"))
    assert (gpus, lo - gpus, round((lo - gpus) / lo * 100), gpus - hi) == (14, 6, 30, 1)
    return per_gpu


def ch13_amdahl_claim():
    """DER-CH13-AMDAHL-2X (0.5): by Amdahl's law (Chapter 1), a 2x gain from removing engine
    overhead alone needs that overhead to be at least half the old step: 1 / (1 - s) = 2."""
    s = 1 - 1 / 2
    assert s == 0.5 and math.isclose(1 / (1 - s), 2.0)
    return s


def ch13_offline_not_ceiling():
    """S8 fix pass (M14). DER-CH13-SRVOFF-0079 (102%): result 5.1-0079 scored higher in the
    server test than offline, so an offline result is not a hard ceiling and the 1.13 x 1.39
    split is a reading of the scores, not a law."""
    r79 = I("BEN-MLP51-L8B-H200-0079-SRV-SYS") / I("BEN-MLP51-L8B-H200-0079-OFF-SYS")
    assert r79 > 1 and round(r79 * 100) == 102, r79
    return r79


# Proposed BEN rows (MLPerf Inference v6.1, the latest round as of December 2026):
# the five closed, available, eight-GPU AMD Instinct MI355X llama3.1-8b systems on
# vLLM 0.22.0, FP8 weights. v6.1 has no result IDs; rows are keyed by submitter.
# Key: (Organization, Scenario) -> tokens/s (system).
V61_MI355X = {
    ("Dell", "Server"): 148563.0, ("Dell", "Offline"): 158458.0,
    ("HPE", "Server"): 148118.0, ("HPE", "Offline"): 157694.0,
    ("MiTAC", "Server"): 151116.0, ("MiTAC", "Offline"): 159278.0,
    ("Oracle", "Server"): 148594.0, ("Oracle", "Offline"): 144321.0,
    ("Supermicro", "Server"): 148710.0, ("Supermicro", "Offline"): 159060.0,
}
V61_PROPOSED = {
    "BEN-MLP61-L8B-MI355X-SRV-SYS-MIN": ("HPE", "Server"),
    "BEN-MLP61-L8B-MI355X-SRV-SYS-MAX": ("MiTAC", "Server"),
    "BEN-MLP61-L8B-MI355X-OFF-SYS-MIN": ("Oracle", "Offline"),
    "BEN-MLP61-L8B-MI355X-OFF-SYS-MAX": ("MiTAC", "Offline"),
    "BEN-MLP61-L8B-MI355X-ORACLE-SRV-SYS": ("Oracle", "Server"),
}
for _k, _key in V61_PROPOSED.items():
    rc.INPUTS.setdefault(_k, V61_MI355X[_key])


def ch13_v61_same_engine():
    """S8 fix pass (S9, latest round). Assert the ten v6.1 MI355X vLLM rows against the local
    byte copy of MLCommons' v6.1 summary.json, and that they are every closed llama3.1-8b
    MI355X Server/Offline row. DER-CH13-V61-SPREAD-SRV (2%): the five server results sit
    within 2% of each other. Oracle's server result is above its offline one (asserted;
    the text gives no number)."""
    path = os.path.join(ROOT, "sources", "fulltext", "mlperf", "mlperf_inference_v6.1_summary_results.json")
    rows = list(json.load(open(path)).values())
    hits = [r for r in rows if r["Model"] == "llama3.1-8b" and r["Division"] == "closed"
            and "MI355X" in str(r["accelerator_model_name"]) and r["Scenario"] in ("Server", "Offline")]
    assert {(r["Organization"], r["Scenario"]) for r in hits} == set(V61_MI355X), len(hits)
    for r in hits:
        assert math.isclose(float(r["Result"]), V61_MI355X[(r["Organization"], r["Scenario"])], rel_tol=1e-9), r
        assert r["framework"].startswith("vLLM 0.22.0") and r["weight_data_types"] == "fp8", r["framework"]
        assert r["Availability"] == "available" and int(r["total_accelerators"]) == 8, r["Organization"]
    for k, key in V61_PROPOSED.items():
        assert I(k) == V61_MI355X[key], k
    srv = [v for (o, sc), v in V61_MI355X.items() if sc == "Server"]
    assert I("BEN-MLP61-L8B-MI355X-SRV-SYS-MIN") == min(srv) and I("BEN-MLP61-L8B-MI355X-SRV-SYS-MAX") == max(srv)
    off = [v for (o, sc), v in V61_MI355X.items() if sc == "Offline"]
    assert I("BEN-MLP61-L8B-MI355X-OFF-SYS-MIN") == min(off) and I("BEN-MLP61-L8B-MI355X-OFF-SYS-MAX") == max(off)
    spread = (max(srv) / min(srv) - 1) * 100
    assert round(spread) == 2, spread
    assert I("BEN-MLP61-L8B-MI355X-ORACLE-SRV-SYS") > I("BEN-MLP61-L8B-MI355X-OFF-SYS-MIN")
    # The offline results spread wider (1.10x) than the server ones in this round.
    assert round(max(off) / min(off), 2) == 1.10
    return spread


def ch13_h100_only_row():
    """S8 fix pass (S9). The problem says 5.1-0083 is the only closed Llama-3.1-8B row on an
    H100 in any round through v6.1 (the model entered MLPerf in v5.1). Assert that v6.0 and
    v6.1 have no closed llama3.1-8b row on any H100, and v5.1 has exactly one H100 SXM system."""
    d = os.path.join(ROOT, "sources", "fulltext", "mlperf")
    v60 = json.load(open(os.path.join(d, "summary_v6.0.json")))
    v60 = v60 if isinstance(v60, list) else list(v60.values())
    assert not [r for r in v60 if r.get("Model") == "llama3.1-8b" and r.get("Category") == "closed"
                and "H100" in str(r.get("Accelerator"))]
    v61 = list(json.load(open(os.path.join(d, "mlperf_inference_v6.1_summary_results.json"))).values())
    assert not [r for r in v61 if r["Model"] in ("llama3.1-8b", "llama3_1-8b") and r["Division"] == "closed"
                and "H100" in str(r["accelerator_model_name"])]
    v51 = json.load(open(os.path.join(d, "summary_v5.1.json")))
    v51 = v51 if isinstance(v51, list) else list(v51.values())
    ids = {r["ID"] for r in v51 if r.get("Model") == "llama3.1-8b" and r.get("Category") == "closed"
           and "H100-SXM" in str(r.get("Accelerator"))}
    assert ids == {"5.1-0083"}, ids
    return len(ids)


if __name__ == "__main__":
    for _n, _f in sorted(globals().items()):
        if _n.startswith("ch13_") and callable(_f):
            print(f"PASS  {_n:28s} {_f():,.6g}")
