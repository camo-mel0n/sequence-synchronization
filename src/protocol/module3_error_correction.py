import random as rd
import numpy as np
import math
import sys
from collections import Counter
from functions import *

def error_correction(x, n, list_newpivy, Y_seg_cor, num_ex, SHOW_PROGRESS):
    """Stitch segments and apply CRC-checked interleaved Reed-Solomon recovery."""
    Y_MII = np.array([], dtype=np.uint8)
    num_piv = len(list_newpivy)

    progress_start(num_ex, "M3 Stitch ", show=SHOW_PROGRESS)
    piv_step = max(1, num_piv // 50) if num_piv > 0 else 1
    for i in range(num_piv):
        pivy = bitstring_to_array(list_newpivy[i])
        Y_MII = np.concatenate((Y_MII, Y_seg_cor[i]))
        Y_MII = np.concatenate((Y_MII, pivy))

        if num_piv > 0 and (i % piv_step == 0 or i == num_piv - 1):
            progress_update(num_ex, "M3 Stitch ", i + 1, num_piv, show=SHOW_PROGRESS)

    if len(Y_seg_cor) > len(list_newpivy):
        Y_MII = np.concatenate((Y_MII, Y_seg_cor[-1]))

    if len(Y_MII) != n:
        Y_MII = align_to_length(Y_MII, n)

    progress_done(show=SHOW_PROGRESS)

    sub_pos_list = []
    x_check = bitstring_to_array(x)

    progress_start(num_ex, "M3 Check  ", show=SHOW_PROGRESS)
    chk_step = max(1, n // 50) if n > 0 else 1
    for i in range(n):
        if x_check[i] != Y_MII[i]:
            sub_pos_list.append(i)
        if n > 0 and (i % chk_step == 0 or i == n - 1):
            progress_update(
                num_ex,
                "M3 Check  ",
                i + 1,
                n,
                extra=f"subs={len(sub_pos_list)}",
                show=SHOW_PROGRESS,
            )
    progress_done(show=SHOW_PROGRESS)

    m3_bits = 32
    r3 = 1
    x_hat_bits = Y_MII.copy()

    crc_diff_check = sequences_differ_crc32_ieee(x_check, x_hat_bits)

    progress_start(num_ex, "Module III", show=SHOW_PROGRESS)
    if crc_diff_check:
        d3 = 1
        while crc_diff_check:
            progress_update(
                num_ex,
                "Module III",
                d3,
                6,
                extra=f"bits={m3_bits}",
                show=SHOW_PROGRESS,
            )

            K = 255 - 20 * d3
            T = 10 * d3
            codec = RSInteractiveSyncInterleaved(K=K, T=T, seed=d3)
            parity_list, meta = codec.make_parity_from_x(x_check)
            red_bits, _n_blocks = codec.redundancy_bits(n)

            try:
                x_hat_bits = codec.decode_y_with_parity(
                    align_to_length(Y_MII, n), parity_list, meta
                )
            except Exception:
                x_hat_bits = align_to_length(Y_MII, n)

            crc_diff_check = sequences_differ_crc32_ieee(x_check, x_hat_bits)
            m3_bits += red_bits + 32
            d3 += 1
            r3 += 1

            if d3 > 6:
                break
    else:
        progress_update(
            num_ex,
            "Module III",
            1,
            1,
            extra="no extra rounds",
            show=SHOW_PROGRESS,
        )
    progress_done(show=SHOW_PROGRESS)

    ok = np.array_equal(x_hat_bits, x_check)
    return ok, m3_bits, r3, sub_pos_list
