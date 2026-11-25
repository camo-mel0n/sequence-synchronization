import random as rd
import numpy as np
import math
import sys
from collections import Counter
from functions import *

def edit_recovery(list_newsegx, list_newsegy, num_ex, SHOW_PROGRESS):
    """Recover aligned segments using VT or two-edit codes and fallback transmission."""
    num_seg_total = num_vt = num_t8 = 0
    num_seg = len(list_newsegy)
    num_seg_total += num_seg

    total_b = 0
    total_d = 0
    tran_mark = 0
    uns_mark = 0
    fal_mark = 0
    m1_mism = 0
    Y_seg_cor = []
    seg_round_hist = []
    any_cor = 0

    progress_start(num_ex, "Module II ", show=SHOW_PROGRESS)
    m2_step = max(1, num_seg // 50) if num_seg > 0 else 1

    for ri in range(num_seg):
        b_t = 0
        xt_seg = bitstring_to_array(list_newsegx[ri])
        yt_seg = bitstring_to_array(list_newsegy[ri])

        if np.array_equal(xt_seg, yt_seg):
            corrected_Y = yt_seg.copy()
            seg_round_hist.append(0)
            sum_diff, Y_seg = segment_distance_and_pad(xt_seg, corrected_Y)
            total_d += sum_diff
            if sum_diff != 0:
                fal_mark = 1
            Y_seg_cor.append(Y_seg)

        else:
            m1_mism += 1
            len_diff = len(xt_seg) - len(yt_seg)
            corrected_Y = yt_seg.copy()
            local_tr = 0
            local_sp = 0
            local_cor = 0

            if len(xt_seg) == 0:
                corrected_Y = xt_seg.copy()
                b_t += 2
                local_cor = 1

            elif len_diff == 1 and check_matching(xt_seg, yt_seg):
                # VT for one deletion
                ki = len(xt_seg)
                cori = np.arange(ki) + 1
                syn_xi = int((cori @ xt_seg) % (ki + 1))
                b_syn = int(math.ceil(math.log2(ki + 1)))
                b_t += b_syn + 2
                corrected_try = vt_correction_code(yt_seg, syn_xi)

                if corrected_try is not None and len(corrected_try) == len(xt_seg):
                    corrected_Y = corrected_try
                else:
                    corrected_Y = xt_seg.copy()
                    b_t += len(xt_seg)
                    tran_mark = 1
                    local_tr = 1

                local_cor = 1
                num_vt += 1

            elif abs(len_diff) <= 2:
                # Theorem 8 for other <=2-edit cases
                t8_syn, length_info, crc_info = theorem8_encode(xt_seg)
                b_t += theorem8_redundancy_bits(len(xt_seg)) + 32
                corrected_try = theorem8_decode(yt_seg, t8_syn, length_info, crc_info)

                if corrected_try is not None:
                    corrected_Y = corrected_try
                else:
                    corrected_Y = xt_seg.copy()
                    b_t += len(xt_seg)
                    tran_mark = 1
                    local_tr = 1

                local_cor = 1
                num_t8 += 1

            else:
                corrected_Y = xt_seg.copy()
                b_t += len(xt_seg)
                tran_mark = 1
                local_tr = 1

            if local_cor or local_tr:
                any_cor = 1

            seg_round_hist.append(local_tr + local_sp + local_cor)
            total_b += b_t

            sum_diff, Y_seg = segment_distance_and_pad(xt_seg, corrected_Y)
            total_d += sum_diff
            if sum_diff != 0:
                fal_mark = 1
            Y_seg_cor.append(Y_seg)

        if num_seg > 0 and (ri % m2_step == 0 or ri == num_seg - 1):
            progress_update(
                num_ex,
                "Module II ",
                ri + 1,
                num_seg,
                extra=f"mismatch={m1_mism}",
                show=SHOW_PROGRESS,
            )

    progress_done(show=SHOW_PROGRESS)
    return Y_seg_cor, num_seg, total_b, total_d, tran_mark, uns_mark, fal_mark, m1_mism, seg_round_hist, any_cor, num_vt, num_t8
