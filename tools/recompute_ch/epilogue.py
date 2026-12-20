"""Epilogue checks: "Where inference meets training" (Book 2 back matter, written 6 Dec 2026).

One app_epi_* function per derived value the epilogue prints. Each asserts the value at the
precision the text prints it. Derived rows are in sources/derived/epilogue.md (IDs DER-EPI-*).

Every input is read from the sheets and checked against the value this module expects:
CONV-GPU-PRICE-2, SYS-DS-COST-DAY and SLO-R1-INT-TPOT, and the paper rows verified by the second
agent on 6 Dec 2026 (numbers.md, "Epilogue additions (verified 2026-12-06)"; claims C374-C383).
PAP-APRIL-ROLLOUT-SHARE was rejected and is not used. Narrowed rows keep their narrowed meaning:
PAP-R1-BATCH is the training batch (512 per step); one rollout writes 8,192 answers for 16 steps.
"""
import math
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import recompute as rc  # noqa: E402

I = rc.I
_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "sources")


def sheet(id_: str):
    """Value cell of a row in numbers.md or any sources/derived/*.md sheet (first number in the cell)."""
    paths = [os.path.join(_SRC, "numbers.md")] + sorted(
        os.path.join(_SRC, "derived", f) for f in os.listdir(os.path.join(_SRC, "derived")))
    for p in paths:
        for line in open(p, encoding="utf-8"):
            if line.startswith(f"| {id_} |"):
                cell = line.split("|")[2].strip().lstrip("~<>").strip().replace(",", "")
                m = re.match(r"([-+0-9.]+)\s*([KM]?)\b", cell)
                return float(m.group(1)) * {"": 1, "K": 1e3, "M": 1e6}[m.group(2)]
    raise KeyError(id_)


# Verified rows used here: read from the sheet and checked against the value this module expects.
SHEET = {
    "SYS-DS-COST-DAY": 87_072,     # USD per day, DeepSeek V3/R1 serving at $2 per H800 GPU-hour (Feb 2025)
    "SLO-R1-INT-TPOT": 15,         # ms, MLPerf DeepSeek-R1 interactive TPOT limit (p99)
}
for _k, _v in SHEET.items():
    rc.INPUTS.setdefault(_k, sheet(_k))
    assert rc.I(_k) == _v, (_k, rc.I(_k), _v)
rc.INPUTS.setdefault("CONV-GPU-PRICE-2", 2.0)   # NOTATION CONV table: $2 per GPU-hour
assert rc.I("CONV-GPU-PRICE-2") == 2.0

# Paper rows verified in S6b (numbers.md "Epilogue additions"). Values as the sources print them;
# each is read from the sheet below and must match.
VERIFIED = {
    "PAP-R1-RL-GPUHR-ZERO": 101_000,   # H800 GPU-hours, DeepSeek-R1-Zero (Table 7, "101K")
    "PAP-R1-RL-GPUHR-SFT": 5_000,      # H800 GPU-hours, SFT data creation ("5K")
    "PAP-R1-RL-GPUHR-R1": 41_000,      # H800 GPU-hours, DeepSeek-R1 ("41K")
    "PAP-R1-RL-GPUHR-TOT": 147_000,    # H800 GPU-hours, total ("147K")
    "PAP-R1-RL-USD": 294_000,          # USD at $2 per H800 GPU-hour ("$294K")
    "PAP-R1-RL-GPUS": 512,             # "64*8 H800 GPUs"
    "PAP-R1-ZERO-HOURS": 198,          # wall-clock hours, R1-Zero
    "PAP-R1-HOURS": 80,                # wall-clock hours, R1 ("about 4 days, or roughly 80 hours")
    "PAP-R1-GROUP": 16,                # outputs sampled per question
    "PAP-R1-MAXLEN-EARLY": 32_768,     # max output tokens before step 8.2k
    "PAP-R1-MAXLEN-LATE": 65_536,      # max output tokens after step 8.2k
    "PAP-R1-QUESTIONS": 32,            # unique questions per training step
    "PAP-R1-BATCH": 512,               # training batch size per step
    "PAP-R1-STEPS": 10_400,            # total R1-Zero training steps
    # Iso et al. 2026 (NeMo-RL), Table 1, RL-Zero column (Qwen3-8B-Base, 32 GB200, synchronous)
    "PAP-SPECRL-STEP-AR": 151.2,       # s per step, autoregressive rollout
    "PAP-SPECRL-STEP-SPEC": 107.5,     # s per step, EAGLE-3 speculative rollout ("1.41x")
    "PAP-SPECRL-GEN-AR": 100.0,        # s of generation per step, autoregressive
    "PAP-SPECRL-GEN-SPEC": 56.6,       # s of generation per step, EAGLE-3 k = 3
    "PAP-FP8RL-TPUT": 44,              # % rollout speed-up (up to): dense Qwen3-8B-Base, 8 x H100 (narrowed)
    "PAP-SEER-ROLLOUT-SHARE": 63,      # % of iteration time, low end of 63-87 (Seer Table 1)
    "PAP-SEER-WEIGHTSYNC": 2,          # % of iteration time, low end of 2-6
    "PAP-SEER-TPUT": 2.04,             # x rollout throughput (up to)
    "PAP-SEER-TAIL": 72,               # % less long-tail latency, low end of 72-94
    "PAP-SPECRL-NGRAM": 0.7,           # x generation speed with n-gram drafting (slower)
    "PAP-TLT-E2E": 1.7,                # x end-to-end RL training (over)
    "PAP-DORA-E2E": 2.12,              # x end-to-end throughput over synchronous (narrowed: 1.11x over partial rollout)
    "PAP-MARLAAS-TASKS": 32,           # concurrent RL tasks (narrowed: Qwen3-0.6B, Ascend NPUs)
}
for _k, _v in VERIFIED.items():
    _s = sheet(_k)
    assert math.isclose(_s, _v, rel_tol=1e-9), (_k, _s, _v)
    if _k in rc.INPUTS:
        assert math.isclose(rc.INPUTS[_k], _s, rel_tol=1e-9), (_k, rc.INPUTS[_k], _s)
    rc.INPUTS[_k] = _s


def app_epi_r1_cost():
    """Worked numbers box: R1's RL bill from DeepSeek's Table 7, and its wall-clock check."""
    gpus = I("PAP-R1-RL-GPUS")
    assert gpus == 64 * 8
    zero = gpus * I("PAP-R1-ZERO-HOURS")                     # 101,376 GPU-hours
    assert zero == 101_376 and abs(zero - I("PAP-R1-RL-GPUHR-ZERO")) / 101_000 < 0.01, zero
    r1 = gpus * I("PAP-R1-HOURS")                            # 40,960 GPU-hours
    assert r1 == 40_960 and abs(r1 - I("PAP-R1-RL-GPUHR-R1")) / 41_000 < 0.01, r1
    tot = I("PAP-R1-RL-GPUHR-ZERO") + I("PAP-R1-RL-GPUHR-SFT") + I("PAP-R1-RL-GPUHR-R1")
    assert tot == I("PAP-R1-RL-GPUHR-TOT") == 147_000
    usd = tot * I("CONV-GPU-PRICE-2")
    assert usd == I("PAP-R1-RL-USD") == 294_000
    hourly = gpus * I("CONV-GPU-PRICE-2")                    # USD per hour for the 512-GPU cluster
    assert hourly == 1_024
    return usd


def app_epi_r1_serve_days():
    """R1's whole RL bill against one day of DeepSeek's V3/R1 serving bill (Feb 2025): 3.4 days."""
    days = I("PAP-R1-RL-USD") / I("SYS-DS-COST-DAY")
    assert round(days, 1) == 3.4, days                       # 3.377
    return days


def app_epi_r1_answers():
    """Answers R1-Zero sampled: 32 questions x 16 = 512 per step, over 10,400 steps."""
    per_step = I("PAP-R1-QUESTIONS") * I("PAP-R1-GROUP")
    assert per_step == I("PAP-R1-BATCH") == 512
    total = per_step * I("PAP-R1-STEPS")
    assert total == 5_324_800 and round(total / 1e6, 1) == 5.3
    return total


def app_epi_tail_minutes():
    """One answer at R1-Zero's later 65,536-token cap, at MLPerf's 15 ms interactive pace."""
    mins = I("PAP-R1-MAXLEN-LATE") * I("SLO-R1-INT-TPOT") / 1000 / 60
    assert round(mins, 1) == 16.4, mins                      # 16.38 minutes
    return mins


def app_epi_group_prefill():
    """Share of a group's prompt prefill skipped when 16 answers share one cached prompt: 1 - 1/16."""
    save = (1 - 1 / I("PAP-R1-GROUP")) * 100
    assert save == 93.75 and round(save) == 94
    return save


def _other():
    """Seconds per step outside generation (data, prepare, log-prob, training), RL-Zero column."""
    return I("PAP-SPECRL-STEP-AR") - I("PAP-SPECRL-GEN-AR")   # 51.2 s


def app_epi_amdahl():
    """Law L1 on Iso et al.'s measured step: generation share, its speed-up, predicted and
    measured step speed-up, and the ceiling with infinitely fast generation."""
    share = I("PAP-SPECRL-GEN-AR") / I("PAP-SPECRL-STEP-AR")
    assert round(share * 100) == 66, share                   # 66.1%
    gen_x = I("PAP-SPECRL-GEN-AR") / I("PAP-SPECRL-GEN-SPEC")
    assert round(gen_x, 2) == 1.77, gen_x                    # 1.767, printed 1.77x
    other = _other()
    assert math.isclose(other, 51.2), other
    pred = I("PAP-SPECRL-STEP-AR") / (other + I("PAP-SPECRL-GEN-SPEC"))
    assert round(pred, 2) == 1.40, pred                      # 1.4026, Amdahl from the parts
    meas = I("PAP-SPECRL-STEP-AR") / I("PAP-SPECRL-STEP-SPEC")
    assert round(meas, 2) == 1.41, meas                      # 1.4065, as printed
    ceil = I("PAP-SPECRL-STEP-AR") / other
    assert round(ceil, 2) == 2.95, ceil                      # 2.953
    return meas


def app_epi_try_fp8():
    """Try it: FP8 rollouts 1.44x faster (up to 44%) on the same 151.2 s step; then with EAGLE-3
    too, if the two gains multiplied (an upper estimate; no paper tested the pair)."""
    s = 1 + I("PAP-FP8RL-TPUT") / 100
    fp8 = I("PAP-SPECRL-STEP-AR") / (_other() + I("PAP-SPECRL-GEN-AR") / s)
    assert round(fp8, 2) == 1.25, fp8                        # 1.2537
    both = I("PAP-SPECRL-STEP-AR") / (_other() + I("PAP-SPECRL-GEN-SPEC") / s)
    assert round(both, 2) == 1.67, both                      # 1.6704
    return fp8


def app_epi_r1_rollout():
    """Narrowed PAP-R1-BATCH (S6b): 512 is the training batch per step. The same sheet row quotes
    "each rollout generates 8,192 outputs, which are randomly split into 16 mini-batches", so one
    rollout writes 8,192 answers and feeds 16 training steps. The epilogue prints 8,192 and 16 with
    this row's ID. 10,400 steps / 16 = 650 rollouts, and 650 x 8,192 = the 5.3 M answers of
    DER-EPI-R1-ANSWERS."""
    row = [l for l in open(os.path.join(_SRC, "numbers.md"), encoding="utf-8")
           if l.startswith("| PAP-R1-BATCH |")][0]
    assert "8,192 outputs" in row and "16 mini-batches" in row, row
    rollout = I("PAP-R1-BATCH") * 16
    assert rollout == 8_192
    assert I("PAP-R1-STEPS") % 16 == 0 and I("PAP-R1-STEPS") // 16 * rollout == 5_324_800
    return rollout


def app_epi_dora_narrowed():
    """Narrowed PAP-DORA-E2E (S6b): 2.12x over synchronous; the row also gives 1.11x over partial
    rollout (Qwen2.5-32B, 128 H800), which the epilogue prints with the same ID."""
    row = [l for l in open(os.path.join(_SRC, "numbers.md"), encoding="utf-8")
           if l.startswith("| PAP-DORA-E2E |")][0]
    assert "1.11× partial rollout" in row and "128 H800" in row, row
    assert I("PAP-DORA-E2E") == 2.12
    return 1.11
