"""Shared appendix checks: "Maths for this series" (shared/appendix_maths_*.md).

One app_* function per worked example and per self-check answer. Each asserts every value the
appendix prints, at the precision it prints it. Derived rows are in sources/derived/appmaths.md
(IDs DER-APPM-*).

Toy inputs (hand-sized vectors, made-up logits, a three-token sentence) are labeled "toy" in the
text and need no ID (STYLE 5). Real-model and paper inputs come from sources/numbers.md or other
chapters' derived sheets; those reused here are recomputed and checked against the sheet value.
The OLMo 2 7B config, Kaplan Table 1 and Chinchilla rows were verified by the second reader on
6 Dec 2026 (numbers.md, "Shared appendix additions") and are read from the sheet here.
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
                cell = line.split("|")[2].strip().lstrip("~<>").replace(",", "")
                return float(re.match(r"[-+0-9.eE]+", cell).group(0))
    raise KeyError(id_)


# Verified rows used here that recompute.INPUTS may not carry: read from the sheet and checked.
SHEET = {
    "BEN-DGXB200-NIC": 400,        # Gb/s per ConnectX-7 NIC, eight per DGX B200
    "PAP-MEMWALL-FLOPS": 3.0,      # x per 2 years, peak server FLOPS (Gholami et al. 2024)
    "PAP-MEMWALL-DRAM": 1.6,       # x per 2 years, DRAM bandwidth
    "PAP-TAIL-FANOUT-100": 63,     # % slower than 1 s, fan-out to 100 servers, 1-in-100 slow
    "PAP-TAIL-FANOUT-2000": 18,    # % slower than 1 s, fan-out to 2,000 servers, 1-in-10,000 slow
    "PAP-KAPLAN-6N": 6,            # training FLOPs per non-embedding parameter per token
}
for _k, _v in SHEET.items():
    rc.INPUTS.setdefault(_k, sheet(_k))
    assert rc.I(_k) == _v, (_k, rc.I(_k), _v)

# Shared appendix rows, verified 6 Dec 2026 (numbers.md, "Shared appendix additions"): read from the
# sheet, scaled to plain units, and checked against the value this module expects.
VERIFIED = {   # ID: (expected value in plain units, scale from the sheet's unit)
    "PAP-KAPLAN-PARAMS": (12, 1),               # N ≈ 12·n_layer·d_model² with d_attn = d_ff/4 = d_model
    "PAP-CHINCHILLA-PARAMS": (70e9, 1e9),       # sheet unit: billion parameters
    "PAP-CHINCHILLA-TOKENS": (1.4e12, 1e12),    # sheet unit: trillion tokens
    "MOD-OLMO2-7B-LAYERS": (32, 1),
    "MOD-OLMO2-7B-HIDDEN": (4096, 1),
    "MOD-OLMO2-7B-HEADS": (32, 1),
    "MOD-OLMO2-7B-KVHEADS": (32, 1),
    "MOD-OLMO2-7B-FFN": (11008, 1),
    "MOD-OLMO2-7B-VOCAB": (100352, 1),
    "MOD-OLMO2-7B-MAXPOS": (4096, 1),
    "MOD-OLMO2-7B-ROPETHETA": (500000, 1),
    "MOD-OLMO2-7B-PARAMS": (7298617344, 1),
}
for _k, (_v, _scale) in VERIFIED.items():
    rc.INPUTS.setdefault(_k, sheet(_k) * _scale)
    assert rc.I(_k) == _v, (_k, rc.I(_k), _v)


def r(x, n):
    """Round half away from zero, as a reader rounds by hand (Python's round() is half-to-even)."""
    q = 10 ** n
    return math.floor(abs(x) * q + 0.5) / q * (1 if x >= 0 else -1)


def same(vec, printed, n):
    """Every element of vec, rounded to n places, equals the printed value."""
    got = [r(v, n) for v in vec]
    assert got == list(printed), (got, printed)
    return True


def softmax(z, T=1.0):
    m = max(z)
    e = [math.exp((v - m) / T) for v in z]
    s = sum(e)
    return [v / s for v in e]


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def norm(a):
    return math.sqrt(dot(a, a))


def vecmat(x, W):
    """Row vector x (1 × d_in) times W (d_in × d_out, given as a list of rows)."""
    return [sum(x[i] * W[i][j] for i in range(len(x))) for j in range(len(W[0]))]


def rotate(v, deg):
    a = math.radians(deg)
    return [v[0] * math.cos(a) - v[1] * math.sin(a), v[0] * math.sin(a) + v[1] * math.cos(a)]


# =========================================================================================
# Half (a): model maths
# =========================================================================================
def app_a1_dot_cosine():
    """DER-APPM-COS-AB (0.96), DER-APPM-COS-AC (0). Toy a = [3, 4], b = [4, 3], c = [4, -3]."""
    a, b, c = [3, 4], [4, 3], [4, -3]
    assert dot(a, b) == 24 and dot(a, c) == 0 and norm(a) == norm(b) == norm(c) == 5
    cab = dot(a, b) / (norm(a) * norm(b))
    assert r(cab, 2) == 0.96 and dot(a, c) / 25 == 0
    return cab


def app_a2_shapes():
    """DER-APPM-Q-TOY ([2, 1]); the lookup picks row 3 of a toy 4 × 2 table."""
    x = [2, 1, 0]
    WQ = [[1, 0], [0, 1], [1, 1]]          # 3 × 2: columns [1, 0, 1] and [0, 1, 1]
    q = vecmat(x, WQ)
    assert q == [2, 1]
    WE = [[1, 1], [0, 2], [3, -1], [2, 2]]  # toy n_vocab = 4, d = 2
    assert vecmat([0, 0, 1, 0], WE) == WE[2] == [3, -1]
    # DER-APPM-LOOKUP-TOY: the one-hot row picks row 3
    return q[0]


Z_TOY = [4, 2, 0]   # toy logits: Paris, London, banana


def app_a3_softmax_temperature():
    """DER-APPM-SOFTMAX-T05/T1/T2: the three rows of the temperature table, and the T = 1 sums."""
    assert [r(math.exp(v), 2) for v in Z_TOY] == [54.6, 7.39, 1.0]
    assert r(sum(math.exp(v) for v in Z_TOY), 1) == 63.0
    # after subtracting the largest logit (4): exponentials 1, 0.1353, 0.0183, total 1.1537
    e = [math.exp(v - 4) for v in Z_TOY]
    assert same(e, [1.0, 0.1353, 0.0183], 4) and r(sum(e), 4) == 1.1537
    # DER-APPM-FP32-EXP: e^89 exceeds the largest FP32 value (3.4028e38); e^88 does not
    fp32_max = (2 - 2 ** -23) * 2.0 ** 127
    assert math.exp(89) > fp32_max > math.exp(88)
    t05, t1, t2 = softmax(Z_TOY, 0.5), softmax(Z_TOY, 1), softmax(Z_TOY, 2)
    assert same(t05, [0.9817, 0.0180, 0.0003], 4)
    assert same(t1, [0.8668, 0.1173, 0.0159], 4)
    assert same(t2, [0.6652, 0.2447, 0.0900], 4)
    return t1[0]


# Toy attention: "I love tea", d_h = 2. Rows are tokens in order.
Q_ATT = [[0, 1], [1, 0], [1, 1]]
K_ATT = [[1, 0], [0, 2], [1, 1]]
V_ATT = [[1, 0], [0, 1], [1, 1]]


def _attention(Q, K, V, scale=True, mask=True):
    dh = len(Q[0])
    out, W = [], []
    for i, q in enumerate(Q):
        s = [dot(q, k) / (math.sqrt(dh) if scale else 1) for k in K]
        if mask:
            s = [v if j <= i else -math.inf for j, v in enumerate(s)]
        w = softmax(s)
        W.append(w)
        out.append([sum(w[j] * V[j][c] for j in range(len(V))) for c in range(len(V[0]))])
    return W, out


def app_a4_attention():
    """DER-APPM-ATT-LOVE ([0.670, 0.330]), DER-APPM-ATT-TEA ([0.599, 0.802]),
    DER-APPM-ATT-NOSCALE (0.155, 0.422, 0.422), DER-APPM-ATT-NOMASK (0.401 on "tea" from "love"),
    DER-APPM-ATT-NOMASK-I ("I" would output [0.424, 0.860] without the mask)."""
    # scores for "tea": 1, 2, 2; divided by sqrt(2): 0.71, 1.41, 1.41
    s_tea = [dot(Q_ATT[2], k) for k in K_ATT]
    assert s_tea == [1, 2, 2] and same([v / math.sqrt(2) for v in s_tea], [0.71, 1.41, 1.41], 2)
    s_love = [dot(Q_ATT[1], k) for k in K_ATT]
    assert s_love == [1, 0, 1] and same([v / math.sqrt(2) for v in s_love], [0.71, 0.0, 0.71], 2)
    W, out = _attention(Q_ATT, K_ATT, V_ATT)
    assert same(W[0], [1.0, 0.0, 0.0], 3) and same(out[0], [1.0, 0.0], 3)
    assert same(W[1], [0.670, 0.330, 0.0], 3) and same(out[1], [0.670, 0.330], 3)
    assert same(W[2], [0.198, 0.401, 0.401], 3) and same(out[2], [0.599, 0.802], 3)
    # without the mask, "love" would put 0.401 on "tea", a token it has not seen yet
    Wn, _ = _attention(Q_ATT, K_ATT, V_ATT, mask=False)
    assert same(Wn[1], [0.401, 0.198, 0.401], 3)
    # the mask changes every row but the last, "I" most: unmasked "I" weighs 0.140/0.576/0.284
    Wn_out = [sum(Wn[0][j] * V_ATT[j][c] for j in range(3)) for c in range(2)]
    assert same(Wn[0], [0.140, 0.576, 0.284], 3) and same(Wn_out, [0.424, 0.860], 3)
    assert Wn[2] == W[2]
    # without the 1/sqrt(d_h) scale, "tea" leans harder on its top keys
    Ws, _ = _attention(Q_ATT, K_ATT, V_ATT, scale=False)
    assert same(Ws[2], [0.155, 0.422, 0.422], 3)
    return out[2][1]


def app_a5_rope():
    """DER-APPM-ROPE-31 and DER-APPM-ROPE-75 (both 1.366): q = [1, 0], k = [1, 1], 30° per position."""
    q, k, step = [1, 0], [1, 1], 30
    q3, k1 = rotate(q, 3 * step), rotate(k, 1 * step)
    q7, k5 = rotate(q, 7 * step), rotate(k, 5 * step)
    assert same(q3, [0.0, 1.0], 3) and same(k1, [0.366, 1.366], 3)
    assert same(q7, [-0.866, -0.5], 3) and same(k5, [-1.366, -0.366], 3)
    d31, d75 = dot(q3, k1), dot(q7, k5)
    assert r(d31, 3) == r(d75, 3) == 1.366 and abs(d31 - d75) < 1e-12
    # same gap, same score; unrotated q·k is 1, and lengths are kept
    assert dot(q, k) == 1 and abs(norm(k5) - norm(k)) < 1e-12
    # the 15° gap printed in the text and the figure, at both pairs of positions
    def ang(v):
        return math.degrees(math.atan2(v[1], v[0]))
    assert r(ang(q3) - ang(k1), 6) == 15.0 and r((ang(q7) - ang(k5)) % 360, 6) == 15.0
    # OLMo 2 7B's rope_theta, as printed (500,000)
    assert I("MOD-OLMO2-7B-ROPETHETA") == 500_000
    return d31


def app_a6_rmsnorm():
    """DER-APPM-RMS (sqrt 30 = 5.477; [0.365, 0.730, 1.095, 1.461]) and DER-APPM-LN
    (population std 2.236, [-1.342, -0.447, 0.447, 1.342]; the sample std would be 2.582)."""
    x = [2, 4, 6, 8]
    ms = sum(v * v for v in x) / len(x)
    assert ms == 30 and r(math.sqrt(ms), 3) == 5.477
    rms = [v / math.sqrt(ms) for v in x]       # g = 1, epsilon left out (toy)
    assert same(rms, [0.365, 0.730, 1.095, 1.461], 3)
    mu = sum(x) / 4
    std = math.sqrt(sum((v - mu) ** 2 for v in x) / 4)
    sample = math.sqrt(sum((v - mu) ** 2 for v in x) / 3)
    assert mu == 5 and r(std, 3) == 2.236 and r(sample, 3) == 2.582
    assert same([(v - mu) / std for v in x], [-1.342, -0.447, 0.447, 1.342], 3)
    return math.sqrt(ms)


def app_a7_cross_entropy():
    """DER-APPM-LSE (4.143), DER-APPM-LOSS (0.143, 2.143, 4.143 per token),
    DER-APPM-PPL-ONE (1.15, 8.52, 63.0), DER-APPM-PPL-TWO (mean 1.143 -> perplexity 3.14)."""
    lse = math.log(sum(math.exp(v) for v in Z_TOY))
    assert r(lse, 3) == 4.143
    losses = [lse - v for v in Z_TOY]
    assert same(losses, [0.143, 2.143, 4.143], 3)
    p = softmax(Z_TOY)
    assert all(abs(-math.log(pi) - li) < 1e-12 for pi, li in zip(p, losses))
    assert same([math.exp(v) for v in losses], [1.15, 8.52, 62.99], 2)
    assert r(math.exp(losses[2]), 1) == 63.0
    mean2 = (losses[0] + losses[1]) / 2          # toy text: Paris, then London
    assert r(mean2, 3) == 1.143 and r(math.exp(mean2), 2) == 3.14
    return losses[1]


H_TOY = [1, 0.5]                          # toy final hidden state, d = 2
WU_TOY = [[3, 2, 0], [2, 0, 0]]           # toy LM head, 2 × 3; h·W_U = [4, 2, 0]


def app_a8_gradient_step():
    """DER-APPM-GRAD-Z (p − y), DER-APPM-GRAD-W (h-transpose times (p − y)), DER-APPM-STEP-W,
    DER-APPM-STEP-Z and DER-APPM-STEP-P (one update with eta = 1: new logits [4.166, 1.853, -0.020], p(Paris) 0.867 -> 0.898,
    loss 0.143 -> 0.108)."""
    z = vecmat(H_TOY, WU_TOY)
    assert z == [4, 2, 0]
    p = softmax(z)
    y = [1, 0, 0]
    g = [pi - yi for pi, yi in zip(p, y)]
    assert same(g, [-0.133, 0.117, 0.016], 3)
    G = [[h * gj for gj in g] for h in H_TOY]       # dL/dW_U = h^T (p − y), 2 × 3
    assert same(G[0], [-0.133, 0.117, 0.016], 3) and same(G[1], [-0.067, 0.059, 0.008], 3)
    eta = 1.0                                        # toy; real learning rates are far smaller
    W2 = [[w - eta * gg for w, gg in zip(rw, rg)] for rw, rg in zip(WU_TOY, G)]
    assert same(W2[0], [3.133, 1.883, -0.016], 3) and same(W2[1], [2.067, -0.059, -0.008], 3)
    z2 = vecmat(H_TOY, W2)
    assert same(z2, [4.166, 1.853, -0.020], 3)
    # every logit moves by eta·|h|²·(p − y): |h|² = 1.25
    assert all(abs(a - (b - eta * 1.25 * c)) < 1e-12 for a, b, c in zip(z2, z, g))
    p2 = softmax(z2)
    assert r(p[0], 3) == 0.867 and r(p2[0], 3) == 0.898
    assert r(-math.log(p[0]), 3) == 0.143 and r(-math.log(p2[0]), 3) == 0.108
    return p2[0]


def app_a9_lora():
    """DER-APPM-LORA-TOY (h = [1, 2] at the start, [4, -1] after training) and
    DER-APPM-LORA-SHARE-R8 (65,536 of 16,777,216 = 0.39% for a 4,096 × 4,096 matrix at r = 8)."""
    x = [1, 2]
    W = [[1, 0], [0, 1]]                    # toy base weight (identity)
    WA = [[1], [1]]                         # d_in × r = 2 × 1
    WB0, WB = [[0, 0]], [[0.5, -0.5]]       # r × d_out; zero at the start, toy value after training
    alpha, rank = 2, 1
    base = vecmat(x, W)
    xa = vecmat(x, WA)
    assert base == [1, 2] and xa == [3]
    h0 = [b + alpha / rank * u for b, u in zip(base, vecmat(xa, WB0))]
    h1 = [b + alpha / rank * u for b, u in zip(base, vecmat(xa, WB))]
    assert h0 == [1, 2] and h1 == [4, -1]
    d = I("MOD-L8B-HIDDEN")
    full = d * d
    assert full == sheet("DER-CH01-W-QO-L8B") == 16_777_216
    lora = 8 * (d + d)
    assert lora == 65_536 and r(100 * lora / full, 2) == 0.39
    return 100 * lora / full


def app_a10_int8():
    """DER-APPM-INT8-S (0.01), DER-APPM-INT8-ERR (0.034 -> 3 -> 0.03, error 0.004 <= s/2 = 0.005),
    DER-APPM-INT8-RMS (s/sqrt(12) = 0.0029)."""
    w = [0.50, -1.27, 0.03]
    s = max(abs(v) for v in w) / 127
    assert abs(s - 0.01) < 1e-15
    wi = [round(v / s) for v in w]
    assert wi == [50, -127, 3]
    assert same([s * v for v in wi], [0.50, -1.27, 0.03], 4)
    w2 = [0.50, -1.27, 0.034]
    wi2 = [round(v / s) for v in w2]
    assert wi2 == [50, -127, 3] and r(w2[2] / s, 1) == 3.4
    err = abs(w2[2] - s * wi2[2])
    assert r(err, 4) == 0.004 and err <= s / 2 and r(s / 2, 3) == 0.005
    assert r(s / math.sqrt(12), 4) == 0.0029
    return err


def app_a_pointer_sizing():
    """The pointer to Book 1's scaling-laws chapter: Kaplan's 12 (PAP-KAPLAN-PARAMS), the 6 of
    C_train ≈ 6·P_mm·D (PAP-KAPLAN-6N), Chinchilla 70 B on 1.4 T tokens: DER-APPM-CHINCHILLA-RATIO
    = 20 tokens per parameter (compute-optimal at a fixed budget only); OLMo 2 7B's 32 layers of
    width 4,096. Also checks the reviewer's count: the config gives the published 7,298,617,344."""
    ratio = I("PAP-CHINCHILLA-TOKENS") / I("PAP-CHINCHILLA-PARAMS")
    assert ratio == 20 and I("PAP-KAPLAN-PARAMS") == 12 and I("PAP-KAPLAN-6N") == 6
    L, d, ff, V = (I("MOD-OLMO2-7B-LAYERS"), I("MOD-OLMO2-7B-HIDDEN"), I("MOD-OLMO2-7B-FFN"),
                   I("MOD-OLMO2-7B-VOCAB"))
    assert I("MOD-OLMO2-7B-HEADS") == I("MOD-OLMO2-7B-KVHEADS") == 32
    per_layer = 4 * d * d + 3 * d * ff + 4 * d      # attention, SwiGLU FFN, 2 norms + QK-norm (2 × d)
    exact = L * per_layer + 2 * V * d + d            # untied embeddings + final norm
    assert exact == I("MOD-OLMO2-7B-PARAMS")
    rule = 12 * L * d * d + 2 * V * d
    assert r(100 * (1 - rule / exact), 2) == 0.47     # 12Ld² + 2·n_vocab·d is 0.47% low
    return ratio


def app_a_selfcheck1_cosine():
    """Self-check (a) 1: cos([1, 2, 2], [2, 1, 2]) = 8/9 = 0.889."""
    a, b = [1, 2, 2], [2, 1, 2]
    v = dot(a, b) / (norm(a) * norm(b))
    assert dot(a, b) == 8 and norm(a) == norm(b) == 3 and r(v, 3) == 0.889
    return v


def app_a_selfcheck2_softmax_loss():
    """Self-check (a) 2: logits [3, 1, 0]: top p 0.844 at T = 1, 0.980 at T = 0.5; loss 2.170
    nats and per-token perplexity 8.76 if the second token is right."""
    z = [3, 1, 0]
    p1, p05 = softmax(z, 1), softmax(z, 0.5)
    assert r(p1[0], 3) == 0.844 and r(p05[0], 3) == 0.980
    loss = -math.log(p1[1])
    assert r(loss, 3) == 2.170 and r(math.exp(loss), 2) == 8.76
    assert r(math.log(sum(math.exp(v) for v in z)), 3) == 3.170
    assert r(math.exp(3), 2) == 20.09 and r(math.e, 3) == 2.718 and r(sum(math.exp(v) for v in z), 2) == 23.80
    return loss


def app_a_selfcheck3_attention():
    """Self-check (a) 3: q = [2, 0], keys [1, 0], [0, 1], values [1, 0], [0, 1], d_h = 2, both
    keys visible: scores 1.414 and 0, weights 0.804 and 0.196, output [0.804, 0.196]."""
    W, out = _attention([[0, 0], [2, 0]], [[1, 0], [0, 1]], [[1, 0], [0, 1]])
    assert same(W[1], [0.804, 0.196], 3) and same(out[1], [0.804, 0.196], 3)
    assert r(2 / math.sqrt(2), 3) == 1.414
    assert r(math.exp(math.sqrt(2)), 3) == 4.113 and r(math.exp(math.sqrt(2)) + 1, 3) == 5.113
    return out[1][0]


def app_a_selfcheck4_lora_kproj():
    """Self-check (a) 4: rank 16 on Llama-3.1-8B's K projection, 4,096 × 1,024 (4,194,304 weights,
    DER-CH01-W-KV-L8B): 16 × 5,120 = 81,920 trainable weights, 1.95%."""
    d_in = I("MOD-L8B-HIDDEN")
    d_out = I("MOD-L8B-KVHEADS") * I("MOD-L8B-HEADDIM")
    full = d_in * d_out
    assert d_out == 1024 and full == sheet("DER-CH01-W-KV-L8B") == 4_194_304
    # DER-APPM-KPROJ-OUT: the K projection's output width n_kv · d_h = 8 × 128 = 1,024
    lora = 16 * (d_in + d_out)
    assert lora == 81_920 and r(100 * lora / full, 2) == 1.95
    return 100 * lora / full


def app_a_selfcheck5_int8():
    """Self-check (a) 5: w = [0.6, -2.54, 0.338]: s = 0.02, w_int = [30, -127, 17],
    restored 0.34, error 0.002 (bound s/2 = 0.01)."""
    w = [0.6, -2.54, 0.338]
    s = max(abs(v) for v in w) / 127
    assert abs(s - 0.02) < 1e-15
    wi = [round(v / s) for v in w]
    assert wi == [30, -127, 17] and r(w[2] / s, 1) == 16.9
    err = abs(w[2] - s * wi[2])
    assert r(s * wi[2], 2) == 0.34 and r(err, 3) == 0.002 and err <= s / 2 and r(s / 2, 2) == 0.01
    return err


# =========================================================================================
# Half (b): systems maths
# =========================================================================================
def app_b1_matmul_ffn():
    """DER-APPM-FFN-FLOP-TOK (352,321,536 FLOPs, about 352 MFLOP per token for one Llama-3.1-8B
    FFN layer: 2 × 176,160,768 weights, DER-CH01-W-FFN-L8B); DER-APPM-FFN-FLOP-B64 (22.5 GFLOP
    at m = 64); DER-APPM-FFN-I-M1 (about 1 FLOP/byte at m = 1, BF16)."""
    d, f = I("MOD-L8B-HIDDEN"), I("MOD-L8B-FFN")
    each = d * f
    assert each == sheet("DER-CH01-W-FFNMAT-L8B") == 58_720_256
    w = 3 * each
    assert w == sheet("DER-CH01-W-FFN-L8B") == 176_160_768
    # gate and up: (1 × 4,096)(4,096 × 14,336); down: (1 × 14,336)(14,336 × 4,096): 2mnk each
    per_tok = sum(2 * 1 * n * k for k, n in [(d, f), (d, f), (f, d)])
    assert per_tok == 2 * w == 352_321_536 and r(per_tok / 1e6, 0) == 352
    assert r(2 * each / 1e6, 1) == 117.4
    b64 = 64 * per_tok
    assert r(b64 / 1e9, 1) == 22.5
    # m = 1 GEMV intensity: 2mnk / (b(mk + kn + mn)) with b = 2 bytes
    m, k, n = 1, d, f
    inten = 2 * m * n * k / (2 * (m * k + k * n + m * n))
    assert r(inten, 2) == 1.00
    assert r(w * 2 / 1e6, 0) == 352           # weight bytes per layer at BF16: 352 MB
    assert r(sheet("DER-RIDGE-H100SXM"), 0) == 295 and inten < 295   # far below the H100 BF16 ridge
    return per_tok


def app_b2_units():
    """DER-APPM-NIC-GBS (400 Gb/s = 50 GB/s, BEN-DGXB200-NIC), 131,072 bytes = 128 KiB (DER-KV-L8B),
    DeepSeek-V3's 688.6 GB checkpoint = 641.3 GiB (DER-CKPT-DSV3, DER-CKPT-DSV3-GIB),
    DER-APPM-GIB-GB (1 GiB is 7.4% more than 1 GB)."""
    gbs = I("BEN-DGXB200-NIC") / 8
    assert gbs == 50
    kv = 2 * I("MOD-L8B-LAYERS") * I("MOD-L8B-KVHEADS") * I("MOD-L8B-HEADDIM") * 2
    assert kv == sheet("DER-KV-L8B") == 131_072 and kv / 1024 == 128
    gb = sheet("DER-CKPT-DSV3")
    gib = gb * 1e9 / 2 ** 30
    assert gb == 688.6 and r(gib, 1) == 641.3 == sheet("DER-CKPT-DSV3-GIB")
    assert 2 ** 30 == 1_073_741_824 and r(2 ** 30 / 1e9, 3) == 1.074
    assert r(100 * (2 ** 30 / 1e9 - 1), 1) == 7.4 and 2 ** 20 == 1_048_576
    return gib


def app_b3_logs():
    """3.0^10 = 59,049 (DER-CH01-MEMWALL-FLOPS-20Y), 1.6^10 = 110 (DER-CH01-MEMWALL-DRAM-20Y), 537
    (DER-CH01-MEMWALL-GAP-20Y), DER-APPM-EXP-10LN3 (10 × ln 3.0 = 10.986; e^(10 ln 3) = 59,049; note
    e^10.99 from the rounded exponent would be 59,278), DER-APPM-DOUBLE-FLOPS (1.26 years),
    DER-APPM-LOG10-FLOPS (4.77 factors of ten)."""
    f20 = I("PAP-MEMWALL-FLOPS") ** 10
    d20 = I("PAP-MEMWALL-DRAM") ** 10
    assert r(f20, 0) == 59_049 == sheet("DER-CH01-MEMWALL-FLOPS-20Y")
    assert r(d20, 0) == 110 and r(f20 / d20, 0) == 537 == sheet("DER-CH01-MEMWALL-GAP-20Y")
    # same result through logs: 10 × ln 3.0 = 10.986 and e^(10 ln 3) = 59,049 exactly; the rounded
    # exponent 10.99 would give 59,278, so the text prints e^(10 ln 3), not e^10.99
    assert r(10 * math.log(3.0), 3) == 10.986
    assert r(math.exp(10 * math.log(3.0)), 0) == 59_049 and r(math.exp(10.99), 0) == 59_278
    t2 = 2 * math.log(2) / math.log(I("PAP-MEMWALL-FLOPS"))
    assert r(t2, 2) == 1.26
    assert r(math.log10(f20), 2) == 4.77
    return t2


def app_b4_probability():
    """DER-APPM-TAIL-100 (1 − 0.99^100 = 0.634, PAP-TAIL-FANOUT-100 says 63%), the geometric sum
    (1 − 0.8^5)/(1 − 0.8) = 3.36 (DER-CH12-TAU-A08-K4), DER-APPM-POISSON (lambda = 10 per s, mean
    gap 0.1 s, P(no arrival in 0.1 s) = e^-1 = 0.368)."""
    tail = 1 - 0.99 ** 100
    assert r(100 * tail, 1) == 63.4 and r(100 * tail, 0) == I("PAP-TAIL-FANOUT-100")
    assert r(0.99 ** 100, 3) == 0.366
    alpha, k = 0.8, 4                                 # example inputs, as in Book 2 Ch 12
    tau = (1 - alpha ** (k + 1)) / (1 - alpha)
    assert r(tau, 2) == 3.36 == sheet("DER-CH12-TAU-A08-K4")
    assert r(sum(alpha ** j for j in range(k + 1)), 2) == 3.36
    assert r(alpha ** 5, 3) == 0.328
    lam = 10.0
    assert 1 / lam == 0.1 and r(math.exp(-lam * 0.1), 3) == 0.368
    return tau


def app_b5_float():
    """2^-7 = 0.0078125 (DER-CH02-EPS-BF16), gap 2 at 256 (DER-CH02-BF16-SPACING-256), neighbors
    256 and 258, and 256 + 1 rounds to 256 (DER-CH02-BF16-256P1)."""
    eps = 2.0 ** -7
    assert eps == 0.0078125 and r(eps, 5) == r(sheet("DER-CH02-EPS-BF16"), 5)
    gap = 2.0 ** 8 * eps
    assert gap == 2 == sheet("DER-CH02-BF16-SPACING-256")
    # BF16 = FP32 with the low 16 bits rounded off (round to nearest, ties to even)
    import struct

    def bf16(x):
        u = struct.unpack("<I", struct.pack("<f", x))[0]
        lsb = (u >> 16) & 1
        u = (u + 0x7FFF + lsb) & 0xFFFF0000
        return struct.unpack("<f", struct.pack("<I", u))[0]

    assert bf16(257.0) == 256.0 == sheet("DER-CH02-BF16-256P1") and bf16(259.0) == 260.0
    assert bf16(258.0) == 258.0 and bf16(256.0 + gap) == 258.0 and bf16(257.5) == 258.0  # neighbor 258
    assert bf16(1.0 + 2 ** -7) == 1.0078125
    return gap


def app_b_selfcheck1_qproj_prefill():
    """Self-check (b) 1: Llama-3.1-8B's query projection, (2,048 × 4,096)(4,096 × 4,096):
    2 × 2,048 × 4,096 × 4,096 = 68,719,476,736 FLOPs, about 68.7 GFLOP; per token 33.6 MFLOP."""
    d = I("MOD-L8B-HIDDEN")
    n_out = I("MOD-L8B-HEADS") * I("MOD-L8B-HEADDIM")
    v = 2 * 2048 * n_out * d
    assert v == 68_719_476_736 and r(v / 1e9, 1) == 68.7 and r(2 * n_out * d / 1e6, 1) == 33.6
    return v


def app_b_selfcheck2_units():
    """Self-check (b) 2: eight 400 Gb/s NICs = 3,200 Gb/s = 400 GB/s; DeepSeek-V3's 70,272 bytes
    of KV per token (DER-KV-DSV3) = 68.625 KiB, which is 70.3 kB in decimal units."""
    tot = 8 * I("BEN-DGXB200-NIC")
    assert tot == 3200 and tot / 8 == 400
    kv = sheet("DER-KV-DSV3")
    assert kv == 70_272 and kv / 1024 == 68.625 and r(kv / 1000, 1) == 70.3
    return kv / 1024


def app_b_selfcheck3_doubling():
    """Self-check (b) 3: DRAM bandwidth at 1.6x per 2 years doubles every 2.95 years; ten times
    takes 9.80 years."""
    g = I("PAP-MEMWALL-DRAM")
    t2 = 2 * math.log(2) / math.log(g)
    t10 = 2 * math.log(10) / math.log(g)
    assert r(t2, 2) == 2.95 and r(t10, 2) == 9.80
    assert r(math.log(2), 3) == 0.693 and r(math.log(g), 3) == 0.470
    return t2


def app_b_selfcheck4_fanout():
    """Self-check (b) 4: 1 − 0.9999^2000 = 18.1% (PAP-TAIL-FANOUT-2000: "almost one in five")."""
    v = 1 - 0.9999 ** 2000
    assert r(100 * v, 1) == 18.1 and r(100 * v, 0) == I("PAP-TAIL-FANOUT-2000")
    return v


def app_b_selfcheck5_bf16_1024():
    """Self-check (b) 5: BF16 spacing at 1,024 is 2^10 × 2^-7 = 8; 1,024 + 5 = 1,029 lies 5 above
    1,024 and 3 below 1,032, so it rounds to 1,032 (no tie)."""
    import struct

    def bf16(x):
        u = struct.unpack("<I", struct.pack("<f", x))[0]
        lsb = (u >> 16) & 1
        u = (u + 0x7FFF + lsb) & 0xFFFF0000
        return struct.unpack("<f", struct.pack("<I", u))[0]

    gap = 2.0 ** 10 * 2.0 ** -7
    assert gap == 8 and bf16(1029.0) == 1032.0 and bf16(1027.0) == 1024.0
    return gap
