import cvxpy as cvx
# import mosek
import math
import sys
import numpy as np
import binascii
from scipy.sparse import csr_matrix, csc_matrix
from reedsolo import RSCodec

def check_matching(x, y):
    # Pointers for x and y sequences
    i, j = 0, 0
    
    # Traverse both arrays
    while i < len(x) and j < len(y):
        if x[i] == y[j]:  # If elements match, move both pointers
            j += 1
        i += 1  # Always move pointer i for x
    
    # If we have matched all elements of y, then y is a deleted version of x
    return j == len(y)

def generate_delimiter(A, ld, shift_mark):
    n = len(A)
    if shift_mark%2 == 1:
        new_mark = int((shift_mark+1)/2)
    else:
        new_mark = int((0-shift_mark)/2)
    pos_shift = int(new_mark * ld) #search step affects result significantly!!
    start_index = max(0, n // 2 - ld // 2 - pos_shift)
    start_index = min(start_index, n - ld)
    end_index = min(n, start_index + ld)
    new_vector = A[start_index:end_index]
    
    return new_vector

## Example usage:
# A = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
# l = 5
# new_vector = generate_vector_around_center(A, l)
# print("New vector around the center:", new_vector)

def generate_delim_pos(A, ld, shift_mark):
    #generate the position where x is divided(starting position of the delimiter)
    n = len(A)
    if shift_mark%2 == 1:
        new_mark = int((shift_mark+1)/2)
    else:
        new_mark = int((0-shift_mark)/2)
    pos_shift = int(new_mark * ld)
    start_index = max(0, n // 2 - ld // 2 - pos_shift)
    start_index = min(start_index, n - ld)
    
    return start_index

def find_delimiter(vector, sequence, shift_mark):
    ld = len(sequence)
    if shift_mark%2 == 1:
        new_mark = int((shift_mark+1)/2)
    else:
        new_mark = int((0-shift_mark)/2)
    pos_shift = int(new_mark * ld)
    # Convert vector and sequence to strings
    vector_str = ''.join(map(str, vector))
    sequence_str = ''.join(map(str, sequence))
    n = len(vector)
    l = len(sequence)
    
    theo_pos = max(0, n // 2 - l // 2 - pos_shift)
    
    # Find the indices of the sequence in the vector string
    indices = [i for i in range(len(vector_str)) if vector_str.startswith(sequence_str, i)]
    
    if not indices:
        return None
    
    # Find the index closest to the center
    center_index = len(vector) // 2
    closest_index = min(indices, key=lambda x: abs(x - center_index))
    
    dis = max(closest_index-theo_pos, theo_pos-closest_index)
    if dis>3:
        return None
    
    return closest_index

def select_evenly_spaced_points(points, num_points):
    # Sort points by the first number
    points = sorted(points, key=lambda x: x[0])

    # If requested points are more than available points, return all points
    if num_points >= len(points):
        return points

    # Calculate the step size in the range of first numbers
    min_first = points[0][0]
    max_first = points[-1][0]
    step = (max_first - min_first) / (num_points - 1)

    # Select points as close as possible to each target in the range
    selected_points = []
    target = min_first
    for _ in range(num_points):
        # Find point closest to the target
        closest_point = min(points, key=lambda x: abs(x[0] - target))
        selected_points.append(closest_point)
        points.remove(closest_point)  # Remove to avoid selecting the same point again
        target += step

    # Sort the selected points by the first value in ascending order
    selected_points.sort(key=lambda x: x[0])

    return selected_points

def crc32_ieee_of_bits(bits: np.ndarray) -> int:
    by, _pad = bits_to_bytes(bits)
    bitlen = len(bits).to_bytes(8, 'little')
    crc = binascii.crc32(by.tobytes())
    crc = binascii.crc32(bitlen, crc)
    return crc & 0xffffffff

def sequences_differ_crc32_ieee(a_bits: np.ndarray, b_bits: np.ndarray) -> bool:
    return crc32_ieee_of_bits(a_bits) != crc32_ieee_of_bits(b_bits)



# # Example usage:
# vector = np.array([1, 2, 3, 4, 5, 6, 7, 3, 4, 5, 8, 9, 10, 3, 4, 5])
# sequence = np.array([3, 4, 5])
# closest_index = find_closest_sequence(vector, sequence)
# print("Index of the closest occurrence of the sequence:", closest_index)

def vt_correction_code(y,syn_x):
#this method applies the idea of decoding from the paper of Sloane  
    k = len(y) + 1
    ones = np.ones((k-1), dtype = int)
    sum_y = ones @ y
    cor = np.arange(k-1) + 1
    syn_y = (cor @ y) % (k+1)
    syn_diff = syn_x - syn_y
    #print(sum_y)
    if syn_diff<0:
        syn_diff = syn_diff + k + 1
    #print(syn_diff)
    if syn_diff <= sum_y:
        r0 = syn_diff
        insert_pl = nth_rightmost_1(y, r0)
        new_x = np.insert(y, insert_pl, 0)
        #print('r')
    if syn_diff > sum_y:
        l0 = syn_diff - sum_y - 1
        insert_pl = nth_leftmost_0(y, l0) + 1
        new_x = np.insert(y, insert_pl, 1)
        #print('l')
    #print(insert_pl)
    return new_x

def nth_rightmost_1(vector, n):
    # Reverse the vector
    reversed_vector = vector[::-1]
    
    # Find the indices of all occurrences of 1 in the reversed vector
    indices = np.argwhere(reversed_vector == 1).flatten()
    
    # If there are less than n occurrences of 1, return None
    if len(indices) < n:
        return None
    
    
    # Select the nth occurrence from the end of the reversed vector
    if n == 0:
        return len(vector)
    else:
        nth_index_from_end = indices[n - 1]
    
    # Adjust the index to get the original coordinate in the original vector
        original_index = len(vector) - nth_index_from_end - 1
    
        return original_index

def nth_leftmost_0(vector, n):
    # Find the indices of all occurrences of 0
    indices = np.argwhere(vector == 0).flatten()
    
    # If there are less than n occurrences of 0, return None
    if len(indices) < n:
        return None
    
    # Select the nth occurrence from the start of the vector
    if n == 0:
        return -1
    else:
        nth_index = indices[n - 1]
    
        return nth_index

def binary_transition_vector(c, a, b):
    # Convert the list to a numpy array if it's not already
    c = np.array(c)
    
    if len(c) == 0:
        result = []

    # Initialize a result array with zeros of length len(c) - 1
    else:
        result = np.zeros(len(c) - 1, dtype=int)

        # Iterate over the array up to the second last element
        for i in range(len(c) - 1):
            if c[i] == a and c[i+1] == b:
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
    return [a[i:i+size] for i in range(0, len(a), size)]

# -------- RS codec with interleaving + layout autodetect --------
class RSInteractiveSyncInterleaved:
    """
    RS over GF(256) with symbol-level interleaving and automatic codeword layout detection.
    RS block length N = K + 2T  (require N <= 255).
    """
    def __init__(self, K=223, T=8, seed=42):
        self.K = int(K)
        self.T = int(T)
        self.nsym = 2 * self.T
        self.N = self.K + self.nsym
        if not (0 < self.K < 255) or not (self.N <= 255):
            raise ValueError(f"Need 0 < K < 255 and K + 2T ≤ 255; got K={self.K}, T={self.T}.")
        self.rsc = RSCodec(self.nsym)
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.msg_slice, self.par_slice = self._detect_layout_for_this_N()

    def _detect_layout_for_this_N(self):
        patt = np.arange(self.K, dtype=np.uint8)
        cw = np.frombuffer(self.rsc.encode(patt.tobytes()), dtype=np.uint8)
        if len(cw) != self.N:
            raise RuntimeError(f"reedsolo returned codeword length {len(cw)} but expected {self.N}.")
        if np.array_equal(cw[:self.K], patt):
            return slice(0, self.K), slice(self.K, self.N)
        if np.array_equal(cw[-self.K:], patt):
            return slice(self.N - self.K, self.N), slice(0, self.N - self.K)
        # fallback contiguous search
        for start in range(self.N - self.K + 1):
            if np.array_equal(cw[start:start + self.K], patt):
                if start + self.K + self.nsym == self.N:
                    return slice(start, start + self.K), slice(start + self.K, self.N)
                if start == self.nsym:
                    return slice(start, start + self.K), slice(0, self.nsym)
        raise RuntimeError("Could not detect RS codeword layout for this reedsolo build.")

    def make_parity_from_x(self, x_bits):
        x_bytes, pad_bits = bits_to_bytes(x_bits)
        pad_bytes = (-len(x_bytes)) % self.K
        if pad_bytes:
            x_bytes = np.concatenate([x_bytes, np.zeros(pad_bytes, dtype=np.uint8)])
        n_data_bytes = len(x_bytes)

        # interleave on padded domain
        perm = np.arange(n_data_bytes)
        self.rng.shuffle(perm)
        inv_perm = np.argsort(perm)
        x_bytes_perm = x_bytes[perm]

        # encode each K-byte block, keep parity slice only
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
        y_bytes, pad_bits_y = bits_to_bytes(y_bits)
        if pad_bits_y != meta["pad_bits"]:
            raise ValueError("y and x bit-lengths must match in bits.")
        if meta["pad_bytes"]:
            y_bytes = np.concatenate([y_bytes, np.zeros(meta["pad_bytes"], dtype=np.uint8)])

        perm = meta["perm"]; inv_perm = meta["inv_perm"]
        K = meta["K"]; N = meta["N"]
        msg_lo, msg_hi = meta["msg_slice"]; par_lo, par_hi = meta["par_slice"]

        y_bytes_perm = y_bytes[perm]
        blocks_y = chunkify(y_bytes_perm, K)
        if len(blocks_y) != meta["nblocks"] or len(parity_list) != meta["nblocks"]:
            raise ValueError("Block count mismatch between y and parity.")

        # decode each block, writing back into permuted padded buffer
        data_bytes_perm = np.empty_like(y_bytes_perm)
        off = 0
        for blk, pbytes in zip(blocks_y, parity_list):
            cw = np.zeros(N, dtype=np.uint8)
            cw[msg_lo:msg_hi] = blk
            cw[par_lo:par_hi] = np.frombuffer(pbytes, dtype=np.uint8)
            try:
                decoded_msg, _, _ = self.rsc.decode(cw.tobytes())  # K message bytes
            except Exception:
                decoded_msg = cw[msg_lo:msg_hi].tobytes()
            data_bytes_perm[off:off + K] = np.frombuffer(decoded_msg, dtype=np.uint8)
            off += K

        # de-interleave on padded domain, then drop padding and convert to bits
        data_bytes_padded = data_bytes_perm[inv_perm].copy()
        if meta["pad_bytes"]:
            data_bytes_padded = data_bytes_padded[:-meta["pad_bytes"]]
        return bytes_to_bits(data_bytes_padded, drop_pad_bits=meta["pad_bits"])

    def redundancy_bits(self, x_num_bits):
        n_bytes = (x_num_bits + 7) // 8
        n_blocks = (n_bytes + self.K - 1) // self.K
        return n_blocks * self.nsym * 8, n_blocks





# Example usage
# c = np.array([0,0,0,1,0,1,1,0,1,1,1,1,0,0,0,1,1,0,1,0])
# a = 1
# b = 0
# result = binary_transition_vector(x, a, b)
# print(result)


def generate_m0_vector(n):
    # Create an array of indices from 0 to n-1
    indices = np.arange(n-1)

    # Calculate the m_0 vector using the formula i(i-1)/2
    m_0 = (indices + 1)

    return m_0

def generate_m1_vector(n):
    # Create an array of indices from 0 to n-1
    indices = np.arange(n-1)

    # Calculate the m_0 vector using the formula i(i-1)/2
    m_1 = (indices+2) * (indices + 1) // 2

    return m_1

def generate_m2_vector(n):
    # Create an array of indices from 0 to n-1
    indices = np.arange(n-1)

    # Calculate the m_0 vector using the formula i(i-1)/2
    m_2 = (indices+2) * (indices + 1) * (2*indices+3) // 6

    return m_2

# Example usage
# n = 20  # Length of the desired vector
# m_0 = generate_m0_vector(n)
# print(m_0)
# m_1 = generate_m1_vector(n)
# print(m_1)
# m_2 = generate_m2_vector(n)
# print(m_2)


def gen_fc(c):
    n = len(c)
    mo = np.zeros(n) - np.ones(n)
    
    if np.array_equal(c,mo):
        f = np.array([-1,-1,-1])
        
    else:
        c_10 = binary_transition_vector(c, 1, 0)
        #     print(c_10)

        m_0 = generate_m0_vector(n)
        m_1 = generate_m1_vector(n)
        m_2 = generate_m2_vector(n)
        m_2 = m_2.astype(np.int64)

        f0 = np.dot(c_10, m_0) % (2*n)
        #     print(f0)
        f1 = np.dot(c_10, m_1) % (n**2)
        #     print(f1)
        f2 = np.dot(c_10, m_2) % (n**3)
        #     print(f2)

        f = np.array([f0,f1,f2])
    
    return f

def gen_hc(c):
    n = len(c)
    
    mo = np.zeros(n) - np.ones(n)
    
    if np.array_equal(c,mo):
        h = np.array([-1,-1])
    
    else:
        c_01 = binary_transition_vector(c, 0, 1)
    #     print(c_01)

        ones = np.ones(n-1, dtype = int)
        m_1 = generate_m1_vector(n)

        h0 = np.dot(c_01, ones) % 3
        h1 = np.dot(c_01, m_1) % (2*n)

        h = np.array([h0,h1])

    return h

def p(i,n):
    pi = -1
    if i<= n-1 and i>=1:
        pi = n-i
    elif i<= 2*n -2 and i>= n:
        pi = i-n+1
    return pi

def b(i,n):
    bi = -1
    if i<= n-1 and i>=1:
        bi = 0
    elif i<= 2*n -2 and i>= n:
        bi = 1
    return bi

def w(d,i,j):
    n = len(d) + 2
#     print(n)
    rd = binary_transition_vector(d, 1, 0)
#     print(f"y_10={rd}")
    w = np.zeros(n-1) - np.ones(n-1)
    
    pi = p(i,n)
    pj = p(j,n)
    bi = b(i,n)
    bj = b(j,n)
#     print(f"pi={pi}")
#     print(f"pj={pj}")
    
    if pi < pj:
        w = rd
        w = np.insert(w, max(pj-2,0), bj)
        w = np.insert(w, max(pi-1,0), bi)
    elif pi > pj:
        w = rd
        w = np.insert(w, max(pi-2,0), bi) #add bit after the (pi-2) bit in the original sequence
        w = np.insert(w, max(pj-1,0), bj)
#     print(f"w={w}")
    return w
        

def jud_adj(w,i,j):
    n = len(w) + 1
#     print(n)
    pi = p(i,n)
    pj = p(j,n)
    p1 = min(pi,pj)
    p2 = max(pi,pj)
#     print(p1)
    con1 = 0
    con2 = 0
    con = 0
    
    if p1>=2 and p1 != p2:
        w11 = w[p1-2]
        w12 = w[p1-1]
        w13 = w[p1]
        if w11*w12 == 0 and w12*w13 ==0:
            con1 = 1
    elif p1>=1 and p1 != p2:
        w12 = w[p1-1]
        w13 = w[p1]
        if w12*w13 ==0:
            con1 = 1
    
    if p2<=n-2 and p1 != p2:
        w21 = w[p2-2]
        w22 = w[p2-1]
        w23 = w[p2]
        if w21*w22 == 0 and w22*w23==0:
            con2 = 1
    elif p2<=n-1 and p1 != p2:
        w21 = w[p2-2]
        w22 = w[p2-1]
        if w21*w22 == 0:
            con2 = 1

    if con1==1 and con2 ==1:
        con = 1

    return con

def gen_A(d,i,j):
    wd = w(d,i,j)
    n = len(wd) + 1
    w_sum = np.dot(wd,np.ones(n-1))
    d_10 = binary_transition_vector(d, 1, 0)
    A0 = 0
    A1 = 0
    A2 = 0
    
    if w_sum<0:
        A0 = -1
        A1 = -1
        A2 = -1
    else:
        m_0 = generate_m0_vector(n)
        mk_0 = generate_m0_vector(n-2)
        A0 = np.dot(wd,m_0)-np.dot(d_10,mk_0)
        m_1 = generate_m1_vector(n)
        mk_1 = generate_m1_vector(n-2)
        A1 = np.dot(wd,m_1)-np.dot(d_10,mk_1)
        m_2 = generate_m2_vector(n)
        m_2 = m_2.astype(np.int64)
        mk_2 = generate_m2_vector(n-2)
        mk_2 = mk_2.astype(np.int64)
#         A2 = np.dot(wd,m_2)-np.dot(d_10,mk_2)
        A2 = np.dot(wd, m_2) - np.dot(d_10, mk_2)

    
    A = np.array([A0,A1,A2])
    return A

def rec_onefunc(y, fc):
    a = np.zeros(3)
    f0 = fc[0]
    f1 = fc[1]
    f2 = fc[2]
#     print(f0)
#     print(f1)
#     print(f2)
    n = len(y) + 2
#     print(n)
    d_10 = binary_transition_vector(y, 1, 0)
#     print(f"lenth of d_10 in ae:{len(d_10)}")
#     print(d_10)

    m_0 = generate_m0_vector(n-2)
#     print(f"lenth of m_0 in ae:{len(m_0)}")
    a[0] = (f0-np.dot(d_10, m_0))%(2*n)
    m_1 = generate_m1_vector(n-2)
    a[1] = (f1-np.dot(d_10, m_1))%(n**2)
    m_2 = generate_m2_vector(n-2)
    m_2 = m_2.astype(np.int64)
#     a[2] = (f2-np.dot(d_10, m_2))%(n**3)
    a[2] = (f2.astype(np.int64) - np.dot(d_10, m_2)) % (n**3)

#     print(a)
    
    return a

def find_ij(d, fc, i=0, j=0):
    n = len(d) +2
#     print(n)
    if i == 0 and j == 0:
        i = 2*n-2
        j = 2
#     i = 32
#     j = 8
#     print((i,j))
    
    xe = gen_A(d,i,j)
    ae = rec_onefunc(d, fc)
#     print(f"xe={xe}")
#     print(f"ae={ae}")
    
    while i>0 and j<2*n-1:
#         print(f"cur ij:{(i,j)}")
        wd = w(d,i,j)
#         print(f"wd = {wd}")
#         print(f"ones = {np.ones(n-1)}")
        w_sum = np.dot(wd,np.ones(n-1))
        jud_re = jud_adj(wd,i,j)
#         print("b")
#         print(f"xe={xe}")
#         print(f"ae={ae}")
        if np.array_equal(xe,ae) and w_sum >= 0 and jud_re ==1:
            return (i,j)
        else:
#             print("mark")
#             print(wd)
#             print(f"w_sum = {w_sum}")
#             print(f"jud_re = {jud_re}")
#             print(p(i,n))
#             print(p(j,n))
#             print(xe[0])
#             print(ae[0])
            if p(i,n) == p(j,n) or xe[0] > ae[0]:
                temp_xe = gen_A(d,i,j-1)
                temp_j = j-1
                while p(temp_j,n) == p(i,n):
                    temp_xe = gen_A(d,i,temp_j-1)
                    temp_j = temp_j-1
#                     print("a")
#                     print(p(i,n))
#                     print(p(temp_j,n))
#                     print((i,temp_j))
                if temp_j>=1:
                    j = temp_j
                    xe = temp_xe
#                     print((i,j))
#                     print(f"xe={xe}")
#                     print(2)
                else:
                    xe = gen_A(d,i-1,1)
                    j = 1
                    i = i-1
#                     print(f"xe={xe}")
            else:
                temp_xe = gen_A(d,i,j+1)
                temp_j = j+1
                while p(temp_j,n) == p(i,n):
                    temp_xe = gen_A(d,i,temp_j+1)
                    temp_j = temp_j+1
#                     print("c")
                if temp_xe[0]<=ae[0]:
                    j = temp_j
                    xe = temp_xe
#                     print((i,j))
#                     print(f"xe={xe}")
#                     print("d")
                else:
                    xe = gen_A(d,i-1,j)
                    i = i-1
#                     print(f"xe={xe}")
#                     print("e")
#         print(f"i,j={(i,j)}")

    return (0,0)

def inserting_bit(d,i,j):
    n = len(d)+2
    pi = p(i,n)
    pj = p(j,n)
#     print(f"pi={pi}")
#     print(f"pj={pj}")
    bi = b(i,n)
    bj = b(j,n)
    pat1 = []
    pat2 = []
    
#     if p1<p2:
#         pi = p1
#         pj = p2
#         bi = b1
#         bj = b2
#     else:
#         pi = p2
#         pj = p1
#         bi = b2
#         bj = b1
    
    extra1 = 0
    extra2 = 0
    extra3 = 0
    extra4 = 0
    
    if bi == 1:
        combi1 = (pi-1,1) #add 1 after the pi-1-th bit in the original sequence
        combi0 = (pi,0)
        extra2 = 1
    else:
        wd = w(d,i,j)
        kp = 0
        for k in range(pi-1):
            if wd[k] == 1:
                kp = k+1
        t = kp
#         print(f"t={t}")
        f0 = 0
        f1 = 0
        while f0 == 0 or f1 == 0:
            if t == len(d):
                if f0 == 0:
                    posi0 = t
                    f0 = 1
                if f1 ==0:
                    posi1 = t
                    f1 = 1
#             elif t == 0:
#                 posi1 = 0
#                 f1 = 1
#                 posi0 = 0
#                 f0 = 1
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
                t = t+1
        combi1 = (posi1,1)
        combi0 = (posi0,0)
    position_i1 = combi0[0]
    value_i1 = combi0[1]
    dn1 = np.insert(d, min(position_i1,len(d)), value_i1)
    position_i2 = combi1[0]
    value_i2 = combi1[1]
    dn2 = np.insert(d, min(position_i2,len(d)), value_i2)
    pat1 = [dn1, dn2]
    
    if extra1 == 1:
        dn3 = np.insert(d, 0, 1)
        dn4 = np.insert(d, 0, 0)
        pat1.append(dn3)
        pat1.append(dn4)
    if extra2 == 1:
        dn3 = np.insert(d, max(pi-2,0), 1)
        dn4 = np.insert(d, pi-1, 0)
        pat1.append(dn3)
        pat1.append(dn4)
#     print(pat1)
    
        
    for dn in pat1:    
        if bj== 1:
            combj1 = (pj-1,1) #add 1 after the pi-1-th bit in the original sequence
            combj0 = (pj,0)
        else:
            wd = w(d,i,j)
            kp = 0
            for k in range(pj-1):
                if wd[k] == 1:
                    kp = k+1
            t = kp       
#             print(f"t={t}")
            f0 = 0
            f1 = 0
            while f0 == 0 or f1 == 0:
                if t == len(d):
                    if f0 == 0:
                        posj0 = t+1
                        f0 = 1
                    if f1 ==0:
                        posj1 = t+1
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
                    t = t+1
            combj1 = (posj1,1)
            combj0 = (posj0,0)
        position_j1 = combj0[0]
        value_j1 = combj0[1]
        dnn1 = np.insert(dn, min(position_j1,len(dn)), value_j1)
        position_j2 = combj1[0]
        value_j2 = combj1[1]
        dnn2 = np.insert(dn, min(position_j2,len(dn)), value_j2)
        pat2.append(dnn1)
        pat2.append(dnn2)
        
        if extra3 == 1:
            dn5 = np.insert(dn, 0, 1)
            dn6 = np.insert(dn, 0, 0)
            pat2.append(dn5)
            pat2.append(dn6)

    return pat2

def two_deletion_correction(y, fx, hx):
    k = len(y) + 2
    res = np.zeros(k) - np.ones(k)
    (i,j) = find_ij(y,fx, 0, 0)
#     print(f"final i,j are {(i,j)}")
    if (i,j) == (0,0):
        res = np.zeros(k) - np.ones(k)
    else:
        y_add = w(y,i,j)
#         print(f"i,j:{(i,j)}")

        # assert np.array_equal(xd,y_add)

        yn = inserting_bit(y,i,j)
    #     print(yn)
        for yr_p in yn:
    #         print(yr_p)
    #         print(gen_hc(yr_p))
            if np.array_equal(gen_hc(yr_p), hx) and np.array_equal(gen_fc(yr_p), fx):
        #         print("Got it!")
                res = yr_p
        ae = rec_onefunc(y, fx)
        while np.array_equal(gen_hc(res), hx)==False or np.array_equal(gen_fc(res), fx)==False:
    #         print("in cycle")
    #         print((i,j))
            new_temp_xe = gen_A(y,i,j+1)
            new_temp_j = j+1
            n = len(y) +2
    #         print((p(i,n),b(i,n)))
    #         print((p(j,n),b(j,n)))
            while p(new_temp_j,n) == p(i,n):
                new_temp_xe = gen_A(y,i,new_temp_j+1)
                new_temp_j = new_temp_j+1
        #                     print("c")
            if new_temp_xe[0]<=ae[0]:
                j = new_temp_j
                xe = new_temp_xe
            else:
                xe = gen_A(y,i-1,j)
                i = i-1
    #         print(f"current i:{i}")
    #         print(f"current j:{j}")
            (i_n, j_n) = find_ij(y,fx,i,j)
            i = i_n
            j = j_n
    #         assert i+j != 0
            yn = inserting_bit(y,i,j)
    #         print(f"yn = {yn}")
            for yr_p in yn:
    #             print(gen_hc(yr_p))
        #         print(yr_p)
                if np.array_equal(gen_hc(yr_p), hx) and np.array_equal(gen_fc(yr_p), fx):
                    res = yr_p
    return res
