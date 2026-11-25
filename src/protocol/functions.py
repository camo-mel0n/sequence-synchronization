import math
import sys
import numpy as np
import binascii
from reedsolo import RSCodec


def progress_start(trial_num, module_name, show=True):
    if not show:
        return
    return

def progress_update(trial_num, module_name, current, total, extra="", show=True):
    if not show:
        return
    total = max(1, int(total))
    current = min(int(current), total)
    width = 28
    filled = int(width * current / total)
    bar = "■" * filled + " " * (width - filled)

    pct = 100.0 * current / total
    extra_text = f" {extra}" if extra else ""
    sys.stdout.write(
        f"\rTrial {trial_num} | {module_name:<9} | {bar} {pct:6.2f}% ({current}/{total}){extra_text}"
    )
    sys.stdout.flush()

def progress_done(show=True):
    if not show:
        return
    sys.stdout.write("\n")
    sys.stdout.flush()

def edge_feasible_edit(p1, p2, Lp, Ls):
    p1v, p1s = p1
    p2v, p2s = p2
    delta_v = p2v - p1v
    dis = p2s - p1s
    drift = 2 * delta_v
    min_length = max(0, (Lp - 1) - drift)
    max_length = delta_v * (Lp + Ls) + drift
    return min_length <= dis <= max_length


def edge_penalty(p1, p2, Lp, Ls):
    p1v, p1s = p1
    p2v, p2s = p2
    delta_v = p2v - p1v
    dis = p2s - p1s
    expected = delta_v * (Lp + Ls)
    return abs(dis - expected)


def choose_best_chain(all_vertices, Lp, Ls, trial_num=None, show_progress=False):
    nverts = len(all_vertices)
    if nverts == 0:
        return []

    parents = [-1] * nverts
    matched_counts = [-(10**9)] * nverts
    penalties = [10**18] * nverts

    matched_counts[0] = 0
    penalties[0] = 0

    if trial_num is not None:
        progress_start(trial_num, "M1 DP     ", show=show_progress)

    dp_step = max(1, nverts // 50) if nverts > 0 else 1
    for j in range(1, nverts):
        for i in range(j):
            p1 = all_vertices[i]
            p2 = all_vertices[j]
            if not edge_feasible_edit(p1, p2, Lp, Ls):
                continue

            gain = 0
            if p2[0] != 0 and p2[0] != all_vertices[-1][0]:
                gain = 1

            cand_count = matched_counts[i] + gain
            cand_pen = penalties[i] + edge_penalty(p1, p2, Lp, Ls)

            if cand_count > matched_counts[j] or (
                cand_count == matched_counts[j] and cand_pen < penalties[j]
            ):
                matched_counts[j] = cand_count
                penalties[j] = cand_pen
                parents[j] = i

        if trial_num is not None and (j % dp_step == 0 or j == nverts - 1):
            progress_update(trial_num, "M1 DP     ", j + 1, nverts, show=show_progress)

    if trial_num is not None:
        progress_done(show=show_progress)

    if parents[-1] == -1 and nverts > 1:
        return []

    chain = []
    cur = nverts - 1
    while cur != -1:
        chain.append(all_vertices[cur])
        cur = parents[cur]
    chain.reverse()

    result = []
    for item in chain:
        if item[0] != 0 and item[0] != all_vertices[-1][0]:
            result.append(item)

    return result


def filter_chain_vertices(
    chain_vertices, Lp, Ls, min_block_gap=2, max_rel_penalty=0.35
):
    if len(chain_vertices) <= 2:
        return chain_vertices[:]

    kept = [chain_vertices[0]]

    for i in range(1, len(chain_vertices) - 1):
        prev_kept = kept[-1]
        cur = chain_vertices[i]
        next_v = chain_vertices[i + 1]

        block_gap = cur[0] - prev_kept[0]
        if block_gap < min_block_gap:
            continue

        delta_v = cur[0] - prev_kept[0]
        expected = delta_v * (Lp + Ls)
        pen = edge_penalty(prev_kept, cur, Lp, Ls)
        rel_pen = pen / max(1, expected)

        next_gap = next_v[0] - cur[0]
        keep_cur = False

        if rel_pen <= max_rel_penalty:
            keep_cur = True
        if next_gap >= 3:
            keep_cur = True

        if keep_cur:
            kept.append(cur)

    kept.append(chain_vertices[-1])
    return kept


def check_matching(x, y):
    i, j = 0, 0
    while i < len(x) and j < len(y):
        if x[i] == y[j]:
            j += 1
        i += 1
    return j == len(y)


def generate_delimiter(A, ld, shift_mark):
    n = len(A)
    if shift_mark % 2 == 1:
        new_mark = int((shift_mark + 1) / 2)
    else:
        new_mark = int((0 - shift_mark) / 2)
    pos_shift = int(new_mark * ld)
    start_index = max(0, n // 2 - ld // 2 - pos_shift)
    start_index = min(start_index, n - ld)
    end_index = min(n, start_index + ld)
    new_vector = A[start_index:end_index]
    return new_vector


def generate_delim_pos(A, ld, shift_mark):
    n = len(A)
    if shift_mark % 2 == 1:
        new_mark = int((shift_mark + 1) / 2)
    else:
        new_mark = int((0 - shift_mark) / 2)
    pos_shift = int(new_mark * ld)
    start_index = max(0, n // 2 - ld // 2 - pos_shift)
    start_index = min(start_index, n - ld)
    return start_index


def find_delimiter(vector, sequence, shift_mark):
    ld = len(sequence)
    if shift_mark % 2 == 1:
        new_mark = int((shift_mark + 1) / 2)
    else:
        new_mark = int((0 - shift_mark) / 2)
    pos_shift = int(new_mark * ld)
    vector_str = "".join(map(str, vector))
    sequence_str = "".join(map(str, sequence))
    n = len(vector)
    l = len(sequence)
    theo_pos = max(0, n // 2 - l // 2 - pos_shift)
    indices = [
        i for i in range(len(vector_str)) if vector_str.startswith(sequence_str, i)
    ]
    if not indices:
        return None
    center_index = len(vector) // 2
    closest_index = min(indices, key=lambda x: abs(x - center_index))
    dis = max(closest_index - theo_pos, theo_pos - closest_index)
    if dis > 3:
        return None
    return closest_index


def select_evenly_spaced_points(points, num_points):
    points = sorted(points, key=lambda x: x[0])
    if len(points) == 0 or num_points <= 0:
        return []
    if num_points == 1:
        return [points[0]]
    if num_points >= len(points):
        return points
    min_first = points[0][0]
    max_first = points[-1][0]
    step = (max_first - min_first) / (num_points - 1)
    selected_points = []
    remaining_points = points.copy()
    target = min_first
    for _ in range(num_points):
        closest_point = min(remaining_points, key=lambda x: abs(x[0] - target))
        selected_points.append(closest_point)
        remaining_points.remove(closest_point)
        target += step
    selected_points.sort(key=lambda x: x[0])
    return selected_points


def choose_consistent_match_path(possible_matches, y_len, Ls, Lp, k):
    start = (0, -Lp)
    end = (k + 1, y_len)
    vertices = [start] + list(possible_matches) + [end]
    n = len(vertices)
    if n <= 2:
        return []

    def valid_edge(a, b):
        av, ap = a
        bv, bp = b
        if av >= bv:
            return False
        dis = bp - ap
        max_length = (bv - av) * (Lp + Ls)
        min_length = Lp - 1
        return min_length <= dis <= max_length

    dp = [-(10**9)] * n
    prev = [-1] * n
    dp[0] = 0
    for j in range(1, n):
        vj = vertices[j]
        weight = 0 if j == n - 1 else 1
        best = -(10**9)
        best_i = -1
        for i in range(j):
            if dp[i] <= -(10**8):
                continue
            if valid_edge(vertices[i], vj):
                cand = dp[i] + weight
                if cand > best:
                    best = cand
                    best_i = i
        dp[j] = best
        prev[j] = best_i

    if prev[-1] == -1:
        return []

    path = []
    cur = n - 1
    while cur != -1:
        path.append(vertices[cur])
        cur = prev[cur]
    path.reverse()
    return [v for v in path if v not in (start, end)]


def crc32_ieee_of_bits(bits: np.ndarray) -> int:
    by, _pad = bits_to_bytes(bits)
    bitlen = len(bits).to_bytes(8, "little")
    crc = binascii.crc32(by.tobytes())
    crc = binascii.crc32(bitlen, crc)
    return crc & 0xFFFFFFFF


def sequences_differ_crc32_ieee(a_bits: np.ndarray, b_bits: np.ndarray) -> bool:
    return crc32_ieee_of_bits(a_bits) != crc32_ieee_of_bits(b_bits)


def bitstring_to_array(bitstring: str) -> np.ndarray:
    if not bitstring:
        return np.array([], dtype=np.uint8)
    return np.fromiter((1 if ch == "1" else 0 for ch in bitstring), dtype=np.uint8)


def array_to_bitstring(arr: np.ndarray) -> str:
    arr = np.asarray(arr, dtype=np.uint8).ravel()
    return "".join(str(int(v)) for v in arr.tolist())


def apply_random_edits_to_segment(segment: np.ndarray, beta: float, max_edits: int = 2):
    segment = np.asarray(segment, dtype=np.uint8).ravel()
    current = [int(v) for v in segment.tolist()]
    if max_edits < 0:
        max_edits = 0
    num_edits = int(min(np.random.binomial(max(len(segment), 1), beta), max_edits))
    history = []
    for _ in range(num_edits):
        ops = ["sub", "ins"] if len(current) == 0 else ["sub", "del", "ins"]
        op = str(np.random.choice(ops))
        if op == "sub":
            pos = int(np.random.randint(0, len(current)))
            current[pos] ^= 1
            history.append(("sub", pos))
        elif op == "del":
            pos = int(np.random.randint(0, len(current)))
            del current[pos]
            history.append(("del", pos))
        else:
            pos = int(np.random.randint(0, len(current) + 1))
            bit = int(np.random.randint(0, 2))
            current.insert(pos, bit)
            history.append(("ins", pos, bit))
    return np.asarray(current, dtype=np.uint8), history


def segment_distance_and_pad(reference: np.ndarray, received: np.ndarray):
    reference = np.asarray(reference, dtype=np.uint8).ravel()
    received = np.asarray(received, dtype=np.uint8).ravel()
    mil = min(len(reference), len(received))
    mal = max(len(reference), len(received))
    diff = int(mal - mil)
    if mil > 0:
        diff += int(np.sum(reference[:mil] != received[:mil]))
    if len(received) > len(reference):
        padded = received[: len(reference)]
    elif len(received) < len(reference):
        extra = np.zeros(len(reference) - len(received), dtype=np.uint8)
        padded = np.concatenate((received, extra))
    else:
        padded = received.copy()
    return diff, padded


def align_to_length(arr: np.ndarray, target_len: int) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.uint8).ravel()
    if len(arr) > target_len:
        return arr[:target_len].copy()
    if len(arr) < target_len:
        return np.concatenate((arr, np.zeros(target_len - len(arr), dtype=np.uint8)))
    return arr.copy()


def vt_correction_code(y, syn_x):
    k = len(y) + 1
    ones = np.ones((k - 1), dtype=int)
    sum_y = ones @ y
    cor = np.arange(k - 1) + 1
    syn_y = (cor @ y) % (k + 1)
    syn_diff = syn_x - syn_y
    if syn_diff < 0:
        syn_diff = syn_diff + k + 1
    if syn_diff <= sum_y:
        r0 = syn_diff
        insert_pl = nth_rightmost_1(y, r0)
        new_x = np.insert(y, insert_pl, 0)
    else:
        l0 = syn_diff - sum_y - 1
        insert_pl = nth_leftmost_0(y, l0) + 1
        new_x = np.insert(y, insert_pl, 1)
    return new_x


def nth_rightmost_1(vector, n):
    reversed_vector = vector[::-1]
    indices = np.argwhere(reversed_vector == 1).flatten()
    if len(indices) < n:
        return None
    if n == 0:
        return len(vector)
    nth_index_from_end = indices[n - 1]
    original_index = len(vector) - nth_index_from_end - 1
    return original_index


def nth_leftmost_0(vector, n):
    indices = np.argwhere(vector == 0).flatten()
    if len(indices) < n:
        return None
    if n == 0:
        return -1
    return indices[n - 1]


def binary_transition_vector(c, a, b):
    c = np.array(c)
    if len(c) == 0:
        return []
    result = np.zeros(len(c) - 1, dtype=int)
    for i in range(len(c) - 1):
        if c[i] == a and c[i + 1] == b:
            result[i] = 1
    return result


def bits_to_bytes(bits):
    bits = np.asarray(bits, dtype=np.uint8).ravel()
    pad_bits = (-len(bits)) % 8
    if pad_bits:
        bits = np.concatenate([bits, np.zeros(pad_bits, dtype=np.uint8)])
    by = np.packbits(bits, bitorder="big")
    return by, pad_bits


def bytes_to_bits(by, drop_pad_bits=0):
    arr = np.asarray(by, dtype=np.uint8).ravel()
    bits = np.unpackbits(arr, bitorder="big")
    if drop_pad_bits:
        bits = bits[:-drop_pad_bits]
    return bits.astype(np.uint8)


def chunkify(a, size):
    return [a[i : i + size] for i in range(0, len(a), size)]


class RSInteractiveSyncInterleaved:
    def __init__(self, K=223, T=8, seed=42):
        self.K = int(K)
        self.T = int(T)
        self.nsym = 2 * self.T
        self.N = self.K + self.nsym
        if not (0 < self.K < 255) or not (self.N <= 255):
            raise ValueError(
                f"Need 0 < K < 255 and K + 2T ≤ 255; got K={self.K}, T={self.T}."
            )
        self.rsc = RSCodec(self.nsym)
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.msg_slice, self.par_slice = self._detect_layout_for_this_N()

    def _detect_layout_for_this_N(self):
        patt = np.arange(self.K, dtype=np.uint8)
        cw = np.frombuffer(self.rsc.encode(patt.tobytes()), dtype=np.uint8)
        if len(cw) != self.N:
            raise RuntimeError(
                f"reedsolo returned codeword length {len(cw)} but expected {self.N}."
            )
        if np.array_equal(cw[: self.K], patt):
            return slice(0, self.K), slice(self.K, self.N)
        if np.array_equal(cw[-self.K :], patt):
            return slice(self.N - self.K, self.N), slice(0, self.N - self.K)
        for start in range(self.N - self.K + 1):
            if np.array_equal(cw[start : start + self.K], patt):
                if start + self.K + self.nsym == self.N:
                    return slice(start, start + self.K), slice(start + self.K, self.N)
                if start == self.nsym:
                    return slice(start, start + self.K), slice(0, self.nsym)
        raise RuntimeError(
            "Could not detect RS codeword layout for this reedsolo build."
        )

    def make_parity_from_x(self, x_bits):
        x_bytes, pad_bits = bits_to_bytes(x_bits)
        pad_bytes = (-len(x_bytes)) % self.K
        if pad_bytes:
            x_bytes = np.concatenate([x_bytes, np.zeros(pad_bytes, dtype=np.uint8)])
        n_data_bytes = len(x_bytes)
        perm = np.arange(n_data_bytes)
        self.rng.shuffle(perm)
        inv_perm = np.argsort(perm)
        x_bytes_perm = x_bytes[perm]
        parity_list = []
        for blk in chunkify(x_bytes_perm, self.K):
            cw = np.frombuffer(self.rsc.encode(blk.tobytes()), dtype=np.uint8)
            parity_list.append(cw[self.par_slice].tobytes())
        meta = dict(
            pad_bits=pad_bits,
            pad_bytes=pad_bytes,
            nblocks=len(parity_list),
            perm=perm,
            inv_perm=inv_perm,
            K=self.K,
            nsym=self.nsym,
            N=self.N,
            msg_slice=(self.msg_slice.start, self.msg_slice.stop),
            par_slice=(self.par_slice.start, self.par_slice.stop),
        )
        return parity_list, meta

    def decode_y_with_parity(self, y_bits, parity_list, meta):
        y_bits = np.asarray(y_bits, dtype=np.uint8).ravel()
        if (
            len(y_bits) != len(meta.get("original_x_bits", y_bits))
            and "original_x_bits" in meta
        ):
            pass
        y_bytes, pad_bits_y = bits_to_bytes(y_bits)
        if pad_bits_y != meta["pad_bits"]:
            raise ValueError("y and x bit-lengths must match in bits.")
        if meta["pad_bytes"]:
            y_bytes = np.concatenate(
                [y_bytes, np.zeros(meta["pad_bytes"], dtype=np.uint8)]
            )
        perm = meta["perm"]
        inv_perm = meta["inv_perm"]
        K = meta["K"]
        N = meta["N"]
        msg_lo, msg_hi = meta["msg_slice"]
        par_lo, par_hi = meta["par_slice"]
        y_bytes_perm = y_bytes[perm]
        blocks_y = chunkify(y_bytes_perm, K)
        if len(blocks_y) != meta["nblocks"] or len(parity_list) != meta["nblocks"]:
            raise ValueError("Block count mismatch between y and parity.")
        data_bytes_perm = np.empty_like(y_bytes_perm)
        off = 0
        for blk, pbytes in zip(blocks_y, parity_list):
            cw = np.zeros(N, dtype=np.uint8)
            cw[msg_lo:msg_hi] = blk
            cw[par_lo:par_hi] = np.frombuffer(pbytes, dtype=np.uint8)
            try:
                decoded_msg, _, _ = self.rsc.decode(cw.tobytes())
            except Exception:
                decoded_msg = cw[msg_lo:msg_hi].tobytes()
            data_bytes_perm[off : off + K] = np.frombuffer(decoded_msg, dtype=np.uint8)
            off += K
        data_bytes_padded = data_bytes_perm[inv_perm].copy()
        if meta["pad_bytes"]:
            data_bytes_padded = data_bytes_padded[: -meta["pad_bytes"]]
        return bytes_to_bits(data_bytes_padded, drop_pad_bits=meta["pad_bits"])

    def redundancy_bits(self, x_num_bits):
        n_bytes = (x_num_bits + 7) // 8
        n_blocks = (n_bytes + self.K - 1) // self.K
        return n_blocks * self.nsym * 8, n_blocks


def generate_m0_vector(n):
    indices = np.arange(n - 1)
    return indices + 1


def generate_m1_vector(n):
    indices = np.arange(n - 1)
    return (indices + 2) * (indices + 1) // 2


def generate_m2_vector(n):
    indices = np.arange(n - 1)
    return (indices + 2) * (indices + 1) * (2 * indices + 3) // 6


def gen_fc(c):
    n = len(c)
    mo = np.zeros(n) - np.ones(n)
    if np.array_equal(c, mo):
        return np.array([-1, -1, -1])
    c_10 = binary_transition_vector(c, 1, 0)
    m_0 = generate_m0_vector(n)
    m_1 = generate_m1_vector(n)
    m_2 = generate_m2_vector(n).astype(np.int64)
    f0 = np.dot(c_10, m_0) % (2 * n)
    f1 = np.dot(c_10, m_1) % (n**2)
    f2 = np.dot(c_10, m_2) % (n**3)
    return np.array([f0, f1, f2])


def gen_hc(c):
    n = len(c)
    mo = np.zeros(n) - np.ones(n)
    if np.array_equal(c, mo):
        return np.array([-1, -1])
    c_01 = binary_transition_vector(c, 0, 1)
    ones = np.ones(n - 1, dtype=int)
    m_1 = generate_m1_vector(n)
    h0 = np.dot(c_01, ones) % 3
    h1 = np.dot(c_01, m_1) % (2 * n)
    return np.array([h0, h1])


def p(i, n):
    if 1 <= i <= n - 1:
        return n - i
    if n <= i <= 2 * n - 2:
        return i - n + 1
    return -1


def b(i, n):
    if 1 <= i <= n - 1:
        return 0
    if n <= i <= 2 * n - 2:
        return 1
    return -1


def w(d, i, j):
    n = len(d) + 2
    rd = binary_transition_vector(d, 1, 0)
    out = np.zeros(n - 1) - np.ones(n - 1)
    pi = p(i, n)
    pj = p(j, n)
    bi = b(i, n)
    bj = b(j, n)
    if pi < pj:
        out = rd
        out = np.insert(out, max(pj - 2, 0), bj)
        out = np.insert(out, max(pi - 1, 0), bi)
    elif pi > pj:
        out = rd
        out = np.insert(out, max(pi - 2, 0), bi)
        out = np.insert(out, max(pj - 1, 0), bj)
    return out


def jud_adj(wv, i, j):
    n = len(wv) + 1
    pi = p(i, n)
    pj = p(j, n)
    p1 = min(pi, pj)
    p2 = max(pi, pj)
    con1 = 0
    con2 = 0
    if p1 >= 2 and p1 != p2:
        if wv[p1 - 2] * wv[p1 - 1] == 0 and wv[p1 - 1] * wv[p1] == 0:
            con1 = 1
    elif p1 >= 1 and p1 != p2:
        if wv[p1 - 1] * wv[p1] == 0:
            con1 = 1
    if p2 <= n - 2 and p1 != p2:
        if wv[p2 - 2] * wv[p2 - 1] == 0 and wv[p2 - 1] * wv[p2] == 0:
            con2 = 1
    elif p2 <= n - 1 and p1 != p2:
        if wv[p2 - 2] * wv[p2 - 1] == 0:
            con2 = 1
    return 1 if con1 == 1 and con2 == 1 else 0


def gen_A(d, i, j):
    wd = w(d, i, j)
    n = len(wd) + 1
    w_sum = np.dot(wd, np.ones(n - 1))
    d_10 = binary_transition_vector(d, 1, 0)
    if w_sum < 0:
        return np.array([-1, -1, -1])
    m_0 = generate_m0_vector(n)
    mk_0 = generate_m0_vector(n - 2)
    A0 = np.dot(wd, m_0) - np.dot(d_10, mk_0)
    m_1 = generate_m1_vector(n)
    mk_1 = generate_m1_vector(n - 2)
    A1 = np.dot(wd, m_1) - np.dot(d_10, mk_1)
    m_2 = generate_m2_vector(n).astype(np.int64)
    mk_2 = generate_m2_vector(n - 2).astype(np.int64)
    A2 = np.dot(wd, m_2) - np.dot(d_10, mk_2)
    return np.array([A0, A1, A2])


def rec_onefunc(y, fc):
    a = np.zeros(3)
    n = len(y) + 2
    d_10 = binary_transition_vector(y, 1, 0)
    m_0 = generate_m0_vector(n - 2)
    a[0] = (fc[0] - np.dot(d_10, m_0)) % (2 * n)
    m_1 = generate_m1_vector(n - 2)
    a[1] = (fc[1] - np.dot(d_10, m_1)) % (n**2)
    m_2 = generate_m2_vector(n - 2).astype(np.int64)
    a[2] = (fc[2].astype(np.int64) - np.dot(d_10, m_2)) % (n**3)
    return a


def find_ij(d, fc, i=0, j=0):
    n = len(d) + 2
    if i == 0 and j == 0:
        i = 2 * n - 2
        j = 2
    xe = gen_A(d, i, j)
    ae = rec_onefunc(d, fc)
    while i > 0 and j < 2 * n - 1:
        wd = w(d, i, j)
        w_sum = np.dot(wd, np.ones(n - 1))
        jud_re = jud_adj(wd, i, j)
        if np.array_equal(xe, ae) and w_sum >= 0 and jud_re == 1:
            return (i, j)
        if p(i, n) == p(j, n) or xe[0] > ae[0]:
            temp_xe = gen_A(d, i, j - 1)
            temp_j = j - 1
            while p(temp_j, n) == p(i, n):
                temp_xe = gen_A(d, i, temp_j - 1)
                temp_j -= 1
            if temp_j >= 1:
                j = temp_j
                xe = temp_xe
            else:
                xe = gen_A(d, i - 1, 1)
                j = 1
                i -= 1
        else:
            temp_xe = gen_A(d, i, j + 1)
            temp_j = j + 1
            while p(temp_j, n) == p(i, n):
                temp_xe = gen_A(d, i, temp_j + 1)
                temp_j += 1
            if temp_xe[0] <= ae[0]:
                j = temp_j
                xe = temp_xe
            else:
                xe = gen_A(d, i - 1, j)
                i -= 1
    return (0, 0)


def inserting_bit(d, i, j):
    n = len(d) + 2
    pi = p(i, n)
    pj = p(j, n)
    bi = b(i, n)
    bj = b(j, n)
    pat1 = []
    pat2 = []
    extra1 = extra2 = extra3 = 0
    if bi == 1:
        combi1 = (pi - 1, 1)
        combi0 = (pi, 0)
        extra2 = 1
    else:
        wd = w(d, i, j)
        kp = 0
        for k in range(pi - 1):
            if wd[k] == 1:
                kp = k + 1
        t = kp
        f0 = f1 = 0
        while f0 == 0 or f1 == 0:
            if t == len(d):
                if f0 == 0:
                    posi0 = t
                    f0 = 1
                if f1 == 0:
                    posi1 = t
                    f1 = 1
            else:
                if t == 0:
                    extra1 = 1
                cb = d[t]
                if cb == 1 and f1 == 0:
                    posi1 = t
                    f1 = 1
                if cb == 0 and f0 == 0:
                    posi0 = t
                    f0 = 1
                t += 1
        combi1 = (posi1, 1)
        combi0 = (posi0, 0)
    dn1 = np.insert(d, min(combi0[0], len(d)), combi0[1])
    dn2 = np.insert(d, min(combi1[0], len(d)), combi1[1])
    pat1 = [dn1, dn2]
    if extra1 == 1:
        pat1.append(np.insert(d, 0, 1))
        pat1.append(np.insert(d, 0, 0))
    if extra2 == 1:
        pat1.append(np.insert(d, max(pi - 2, 0), 1))
        pat1.append(np.insert(d, pi - 1, 0))
    for dn in pat1:
        if bj == 1:
            combj1 = (pj - 1, 1)
            combj0 = (pj, 0)
        else:
            wd = w(d, i, j)
            kp = 0
            for k in range(pj - 1):
                if wd[k] == 1:
                    kp = k + 1
            t = kp
            f0 = f1 = 0
            while f0 == 0 or f1 == 0:
                if t == len(d):
                    if f0 == 0:
                        posj0 = t + 1
                        f0 = 1
                    if f1 == 0:
                        posj1 = t + 1
                        f1 = 1
                else:
                    if t == 0:
                        extra3 = 1
                    cb = dn[t]
                    if cb == 1 and f1 == 0:
                        posj1 = t
                        f1 = 1
                    elif cb == 0 and f0 == 0:
                        posj0 = t
                        f0 = 1
                    t += 1
            combj1 = (posj1, 1)
            combj0 = (posj0, 0)
        pat2.append(np.insert(dn, min(combj0[0], len(dn)), combj0[1]))
        pat2.append(np.insert(dn, min(combj1[0], len(dn)), combj1[1]))
        if extra3 == 1:
            pat2.append(np.insert(dn, 0, 1))
            pat2.append(np.insert(dn, 0, 0))
    return pat2


def two_deletion_correction(y, fx, hx):
    k = len(y) + 2
    res = np.zeros(k) - np.ones(k)
    (i, j) = find_ij(y, fx, 0, 0)
    if (i, j) == (0, 0):
        return res
    yn = inserting_bit(y, i, j)
    for yr_p in yn:
        if np.array_equal(gen_hc(yr_p), hx) and np.array_equal(gen_fc(yr_p), fx):
            res = yr_p
    ae = rec_onefunc(y, fx)
    while (
        np.array_equal(gen_hc(res), hx) is False
        or np.array_equal(gen_fc(res), fx) is False
    ):
        new_temp_xe = gen_A(y, i, j + 1)
        new_temp_j = j + 1
        n = len(y) + 2
        while p(new_temp_j, n) == p(i, n):
            new_temp_xe = gen_A(y, i, new_temp_j + 1)
            new_temp_j += 1
        if new_temp_xe[0] <= ae[0]:
            j = new_temp_j
        else:
            i -= 1
        (i_n, j_n) = find_ij(y, fx, i, j)
        i, j = i_n, j_n
        yn = inserting_bit(y, i, j)
        for yr_p in yn:
            if np.array_equal(gen_hc(yr_p), hx) and np.array_equal(gen_fc(yr_p), fx):
                res = yr_p
    return res


def theorem8_f(seq: np.ndarray) -> int:
    seq = np.asarray(seq, dtype=np.uint8).ravel()
    if len(seq) <= 1:
        return 0
    return int(np.sum(seq[:-1] != seq[1:]))


def theorem8_F(seq: np.ndarray) -> np.ndarray:
    seq = np.asarray(seq, dtype=np.uint8).ravel()
    m = len(seq)
    out = np.zeros(m, dtype=np.int64)
    cur = 0
    for i in range(1, m):
        if seq[i] != seq[i - 1]:
            cur += 1
        out[i] = cur
    return out


def theorem8_syndrome(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.uint8).ravel()
    n = len(x)
    if n == 0:
        return np.array([0, 0, 0, 0], dtype=np.int64)
    X = np.concatenate(
        (np.array([0], dtype=np.uint8), x, np.array([0], dtype=np.uint8))
    )
    FX = theorem8_F(X)
    idx = np.arange(1, len(X) + 1, dtype=np.int64)
    k1 = int(np.dot(FX, np.ones(len(X), dtype=np.int64)) % (4 * n))
    k2 = int(np.dot(FX, idx) % (2 * (n**2)))
    k3 = int(np.dot(FX, idx * idx) % (2 * (n**3)))
    k4 = int(theorem8_f(X) % 9)
    return np.array([k1, k2, k3, k4], dtype=np.int64)


def theorem8_redundancy_bits(n: int) -> int:
    if n <= 0:
        return 0
    return (
        int(math.ceil(math.log2(4 * n)))
        + int(math.ceil(math.log2(2 * (n**2))))
        + int(math.ceil(math.log2(2 * (n**3))))
        + int(math.ceil(math.log2(9)))
    )


def _yield_theorem8_candidates(y: np.ndarray, target_len: int):
    y = np.asarray(y, dtype=np.uint8).ravel()
    ly = len(y)
    seen = set()

    def emit(arr):
        arr = np.asarray(arr, dtype=np.uint8).ravel()
        if len(arr) != target_len:
            return
        key = tuple(int(v) for v in arr.tolist())
        if key not in seen:
            seen.add(key)
            yield arr.copy()

    if abs(ly - target_len) > 2:
        return

    for cand in emit(y):
        yield cand

    if ly == target_len:
        for i in range(ly):
            cand = y.copy()
            cand[i] ^= 1
            for out in emit(cand):
                yield out
        for i in range(ly):
            for j in range(i + 1, ly):
                cand = y.copy()
                cand[i] ^= 1
                cand[j] ^= 1
                for out in emit(cand):
                    yield out

    if ly + 1 == target_len:
        for i in range(ly + 1):
            for bit in (0, 1):
                cand = np.insert(y, i, bit)
                for out in emit(cand):
                    yield out
        for sub_i in range(ly):
            temp = y.copy()
            temp[sub_i] ^= 1
            for ins_i in range(ly + 1):
                for bit in (0, 1):
                    cand = np.insert(temp, ins_i, bit)
                    for out in emit(cand):
                        yield out

    if ly + 2 == target_len:
        for i in range(ly + 1):
            for bit1 in (0, 1):
                temp = np.insert(y, i, bit1)
                for j in range(i + 1, len(temp) + 1):
                    for bit2 in (0, 1):
                        cand = np.insert(temp, j, bit2)
                        for out in emit(cand):
                            yield out

    if ly - 1 == target_len:
        for i in range(ly):
            cand = np.delete(y, i)
            for out in emit(cand):
                yield out
        for del_i in range(ly):
            temp = np.delete(y, del_i)
            for sub_i in range(len(temp)):
                cand = temp.copy()
                cand[sub_i] ^= 1
                for out in emit(cand):
                    yield out

    if ly - 2 == target_len:
        for i in range(ly):
            for j in range(i + 1, ly):
                cand = np.delete(y, [i, j])
                for out in emit(cand):
                    yield out


def theorem8_encode(x: np.ndarray):
    x = np.asarray(x, dtype=np.uint8).ravel()
    synd = theorem8_syndrome(x)
    length = int(len(x))
    crc = crc32_ieee_of_bits(x)
    return synd, length, crc


def theorem8_decode(y: np.ndarray, syndrome: np.ndarray, target_len: int, crc: int):
    y = np.asarray(y, dtype=np.uint8).ravel()
    syndrome = np.asarray(syndrome, dtype=np.int64).ravel()
    for cand in _yield_theorem8_candidates(y, target_len):
        if np.array_equal(theorem8_syndrome(cand), syndrome):
            if crc32_ieee_of_bits(cand) == crc:
                return cand
    return None
