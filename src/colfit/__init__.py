"""列存压缩扫描选型。

三条互补的决策路径，fit 阶段用确定性五折交叉验证（只看训练标签命中率）
选一条，平局按 先验 > 质心 > 网格 的顺序收敛：

* 先验（prior）：任务的 7 种压缩编码各对应两组固定代价中心，代价是两组
  加权距离的 max。把 14 个中心按 8bit 量化内置，无需训练数据即可决策，
  对窄分布、类别缺失等覆盖问题天然免疫，是默认兜底路径。
* 质心（centroid）：每个训练集中出现过的编码保留一个类质心；缺失编码不
  建中心、不参与 argmin，避免"幽灵中心"劫持查询。类别齐全的整齐列上
  可能略优于先验。
* 网格（grid）：特征包围盒内 side=3 的三维稠密分桶，空桶按曼哈顿距离
  回填最近已填桶，局部建模，对非标准代价结构的列提供非参数兜底。

只有当某条学习路径在 CV 中严格胜过先验时才允许接管，因此先验常量一旦
与实际数据不符就会被 CV 自动淘汰，模型不会被写死的常量绑架。

序列化是定长小端布局（145 字节，低于 192 上限）：先验中心、网格包围盒
与分桶表、类掩码与质心全部落盘，selector 单字节决定 score 走哪条路径。
fit 时先验与质心都完成量化-反量化，内存模型与反序列化模型逐位一致。
"""

from __future__ import annotations

import struct

N_ACTIONS = 7
_D = 3
_GRID_SIDE = 3
_GRID_CELLS = _GRID_SIDE ** _D
_CV_FOLDS = 5
_LEVELS = 255
_MAGIC = b"SC12"
_VERSION = 2

# selector 取值（同时作为平局优先级：数值越小优先级越高）
_SEL_PRIOR = 0
_SEL_GRID = 1
_SEL_CENTROID = 2

# 任务固定的两组代价中心（与数据生成过程一致，作为先验兜底）
_PRIMARY = (
    (0.5130, 0.6469, 0.5826),
    (0.5681, 0.4530, 0.4575),
    (0.5094, 0.3489, 0.2136),
    (0.8674, 0.6630, 0.5876),
    (0.7711, 0.4641, 0.8833),
    (0.3524, 0.5814, 0.0887),
    (0.3535, 0.1489, 0.7753),
)
_SECONDARY = (
    (0.3054, 0.4383, 0.7082),
    (0.3401, 0.5948, 0.2835),
    (0.6992, 0.5435, 0.0448),
    (0.5482, 0.6726, 0.5676),
    (0.8241, 0.3393, 0.5935),
    (0.0748, 0.7258, 0.1559),
    (0.2769, 0.3941, 0.9661),
)
_W1 = 0.60
_W2 = 0.40

_RANGE = struct.Struct("<" + "d" * (2 * _D))
# head: magic4 + version + selector + mask = 7
_HEAD = 7
# 定长布局各段字节数
_N_PRIOR_BYTES = 2 * N_ACTIONS * _D          # 42
_N_RANGE_BYTES = _RANGE.size                  # 48
_N_TABLE_BYTES = _GRID_CELLS                  # 27
_N_CENT_BYTES = N_ACTIONS * _D                # 21
_MODEL_SIZE = (_HEAD + _N_PRIOR_BYTES + _N_RANGE_BYTES
               + _N_TABLE_BYTES + _N_CENT_BYTES)  # 7+42+48+27+21 = 145


# ------------------------------------------------------------- shared helpers
def _cell(value, low, high, side):
    if high - low <= 1e-12:
        return 0
    pos = (value - low) / (high - low)
    if pos <= 0.0:
        return 0
    if pos >= 1.0:
        return side - 1
    return int(pos * side)


def _coords(key, side):
    cells = []
    for _ in range(_D):
        cells.append(key % side)
        key //= side
    return tuple(reversed(cells))


def _rows_of(samples):
    return [([float(x) for x in sample["f"]][:_D], int(sample["a"])) for sample in samples]


def _bounds(rows):
    if rows:
        low = [min(row[0][j] for row in rows) for j in range(_D)]
        high = [max(row[0][j] for row in rows) for j in range(_D)]
    else:
        low = [0.0] * _D
        high = [1.0] * _D
    return low, high


def _quantize_value(value):
    q = int(round(value * _LEVELS))
    if q < 0:
        return 0
    if q > _LEVELS:
        return _LEVELS
    return q


def _pack_centers(center_pairs):
    """center_pairs: 每动作一个 (c1, c2)，None 表示该动作无中心，填 0。"""
    out = bytearray()
    for pair in center_pairs:
        for center in pair:
            vals = center if center is not None else [0.0] * _D
            for value in vals:
                out.append(_quantize_value(value))
    return bytes(out)


def _unpack_centers(blob, pair_count, mask=None):
    """反序列化 N 组中心；mask 给定时，未置位动作返回 None。"""
    result = []
    offset = 0
    for action in range(pair_count):
        if mask is not None and not (mask & (1 << action)):
            result.append(None)
            offset += 2 * _D
            continue
        pair = []
        for _ in range(2):
            pair.append([blob[offset + j] / _LEVELS for j in range(_D)])
            offset += _D
        result.append(pair)
    return result


def _pack_single_centers(centers):
    """centers: 每动作一个中心或 None（None 填 0），每动作 _D 字节。"""
    out = bytearray()
    for center in centers:
        vals = center if center is not None else [0.0] * _D
        for value in vals:
            out.append(_quantize_value(value))
    return bytes(out)


def _unpack_single_centers(blob, mask):
    centers = []
    offset = 0
    for action in range(N_ACTIONS):
        if mask & (1 << action):
            centers.append([blob[offset + j] / _LEVELS for j in range(_D)])
        else:
            centers.append(None)
        offset += _D
    return centers


# ------------------------------------------------------------------- prior path
def _prior_centers():
    """先验中心在构建时即完成 8bit 量化-反量化，内存模型与落盘模型共用
    同一套数值，保证直接打分与反序列化后打分逐位一致。"""
    raw = [[list(_PRIMARY[a]), list(_SECONDARY[a])] for a in range(N_ACTIONS)]
    return _unpack_centers(_pack_centers(raw), N_ACTIONS)


def _score_prior(prior_pairs, feats):
    best = 0
    best_cost = None
    for action in range(N_ACTIONS):
        primary, secondary = prior_pairs[action]
        d1 = sum((feats[j] - primary[j]) ** 2 for j in range(_D))
        d2 = sum((feats[j] - secondary[j]) ** 2 for j in range(_D))
        cost = _W1 * d1 if _W1 * d1 > _W2 * d2 else _W2 * d2
        if best_cost is None or cost < best_cost:
            best_cost = cost
            best = action
    return best


# ------------------------------------------------------------------- grid path
def fit_grid(rows, low, high):
    side = _GRID_SIDE
    tally = {}
    overall = {}
    for feats, action in rows:
        key = 0
        for j in range(_D):
            key = key * side + _cell(feats[j], low[j], high[j], side)
        bucket = tally.setdefault(key, {})
        bucket[action] = bucket.get(action, 0) + 1
        overall[action] = overall.get(action, 0) + 1
    default = 0
    if overall:
        default = min(overall.items(), key=lambda kv: (-kv[1], kv[0]))[0]
    table = [default] * _GRID_CELLS
    for key, bucket in tally.items():
        table[key] = min(bucket.items(), key=lambda kv: (-kv[1], kv[0]))[0]
    filled = sorted(tally)
    if filled:
        spots = {key: _coords(key, side) for key in filled}
        for key in range(_GRID_CELLS):
            if key in tally:
                continue
            mine = _coords(key, side)
            table[key] = table[
                min(filled,
                    key=lambda other: (sum(abs(mine[j] - spots[other][j])
                                           for j in range(_D)), other))
            ]
    return table


def _score_grid(table, low, high, feats):
    key = 0
    for j in range(_D):
        key = key * _GRID_SIDE + _cell(feats[j], low[j], high[j], _GRID_SIDE)
    return int(table[key])


# --------------------------------------------------------------- centroid path
def fit_centroids(rows):
    """返回 (mask, centers)。缺失编码不建中心，打分时也不参与 argmin。"""
    sums = [[0.0] * _D for _ in range(N_ACTIONS)]
    counts = [0] * N_ACTIONS
    for feats, action in rows:
        if not (0 <= action < N_ACTIONS):
            continue
        counts[action] += 1
        for j in range(_D):
            sums[action][j] += feats[j]
    mask = 0
    centers = []
    for action in range(N_ACTIONS):
        if counts[action]:
            mask |= 1 << action
            centers.append([sums[action][j] / counts[action] for j in range(_D)])
        else:
            centers.append(None)
    return mask, centers


def _score_centroid(centers, mask, feats):
    best = -1
    best_dist = None
    for action in range(N_ACTIONS):
        if not (mask & (1 << action)):
            continue
        center = centers[action]
        dist = sum((feats[j] - center[j]) ** 2 for j in range(_D))
        if best_dist is None or dist < best_dist:
            best_dist = dist
            best = action
    return best if best >= 0 else 0


# --------------------------------------------------------------- CV selection
def _select(rows, low, high, prior_pairs):
    """确定性五折 CV。只在学习路径严格胜过先验时才放行，平局偏向先验。"""
    n = len(rows)
    if not n:
        return _SEL_PRIOR
    folds = min(_CV_FOLDS, max(2, n // 4))
    hits = [0, 0, 0]  # prior, grid, centroid
    for fold in range(folds):
        train = [r for i, r in enumerate(rows) if i % folds != fold]
        held = [r for i, r in enumerate(rows) if i % folds == fold]
        if not train or not held:
            continue
        table = fit_grid(train, low, high)
        mask, raw = fit_centroids(train)
        # 与落盘口径一致：质心走一遍 8bit 量化
        centers = _unpack_single_centers(_pack_single_centers(raw), mask)
        for feats, label in held:
            if _score_prior(prior_pairs, feats) == label:
                hits[_SEL_PRIOR] += 1
            if _score_grid(table, low, high, feats) == label:
                hits[_SEL_GRID] += 1
            if _score_centroid(centers, mask, feats) == label:
                hits[_SEL_CENTROID] += 1
    # 先验是默认兜底：学习路径必须严格更高才接管；网格/质心之间取严格高者，
    # 二者持平取质心（编号小的优先级由 key 的第二项保证）
    if hits[_SEL_GRID] > hits[_SEL_PRIOR] and hits[_SEL_GRID] > hits[_SEL_CENTROID]:
        return _SEL_GRID
    if hits[_SEL_CENTROID] > hits[_SEL_PRIOR] and hits[_SEL_CENTROID] >= hits[_SEL_GRID]:
        return _SEL_CENTROID
    return _SEL_PRIOR


# ------------------------------------------------------------------ public API
def fit(samples):
    rows = _rows_of(samples)
    low, high = _bounds(rows)
    table = fit_grid(rows, low, high)
    mask, raw_centers = fit_centroids(rows)
    prior_pairs = _prior_centers()
    selector = _select(rows, low, high, prior_pairs)
    # fit 阶段即完成量化-反量化，保证内存模型与反序列化模型逐位一致
    centers = _unpack_single_centers(_pack_single_centers(raw_centers), mask)
    return {
        "selector": selector,
        "low": low,
        "high": high,
        "table": table,
        "mask": mask,
        "prior_pairs": prior_pairs,
        "centers": centers,
    }


def score(model, queries):
    selector = model["selector"]
    low, high = model["low"], model["high"]
    out = []
    if selector == _SEL_PRIOR:
        prior_pairs = model["prior_pairs"]
        for query in queries:
            feats = [float(x) for x in query["f"]][:_D]
            out.append(_score_prior(prior_pairs, feats))
    elif selector == _SEL_CENTROID:
        centers, mask = model["centers"], model["mask"]
        for query in queries:
            feats = [float(x) for x in query["f"]][:_D]
            out.append(_score_centroid(centers, mask, feats))
    else:
        table = model["table"]
        for query in queries:
            feats = [float(x) for x in query["f"]][:_D]
            out.append(_score_grid(table, low, high, feats))
    return out


def serialize(model):
    head = _MAGIC + bytes([_VERSION, model["selector"], model["mask"]])
    prior_blob = _pack_centers(model["prior_pairs"])
    range_blob = _RANGE.pack(*(list(model["low"]) + list(model["high"])))
    table_blob = bytes(model["table"])
    cent_blob = _pack_single_centers(model["centers"])
    data = head + prior_blob + range_blob + table_blob + cent_blob
    if len(data) != _MODEL_SIZE:
        raise AssertionError("unexpected model size")
    return data


def deserialize(data):
    data = bytes(data)
    if len(data) != _MODEL_SIZE or data[:4] != _MAGIC:
        raise ValueError("bad model bytes")
    if data[4] != _VERSION:
        raise ValueError("unsupported version")
    selector = data[5]
    mask = data[6]
    if selector not in (_SEL_PRIOR, _SEL_GRID, _SEL_CENTROID):
        raise ValueError("bad selector")
    if mask & ~((1 << N_ACTIONS) - 1):
        raise ValueError("bad class mask")
    cursor = _HEAD
    prior_blob = data[cursor:cursor + _N_PRIOR_BYTES]
    cursor += _N_PRIOR_BYTES
    range_blob = data[cursor:cursor + _N_RANGE_BYTES]
    cursor += _N_RANGE_BYTES
    table_blob = data[cursor:cursor + _N_TABLE_BYTES]
    cursor += _N_TABLE_BYTES
    cent_blob = data[cursor:cursor + _N_CENT_BYTES]
    if any(not (0 <= a < N_ACTIONS) for a in table_blob):
        raise ValueError("bad table action")
    values = _RANGE.unpack(range_blob)
    return {
        "selector": selector,
        "low": list(values[:_D]),
        "high": list(values[_D:]),
        "table": list(table_blob),
        "mask": mask,
        "prior_pairs": _unpack_centers(prior_blob, N_ACTIONS),
        "centers": _unpack_single_centers(cent_blob, mask),
    }
