import random as rd
import numpy as np
import math
import sys
from collections import Counter
from functions import *

DEBUG = True

if DEBUG:
    times = 1
    n = 10000
    beita = 0.01
    mod = 1
    seed = 1
    rb = 5
else:
    times = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 12000
    beita = float(sys.argv[3]) if len(sys.argv) > 3 else 0.05
    mod = float(sys.argv[4]) if len(sys.argv) > 4 else 1
    seed = int(sys.argv[5]) if len(sys.argv) > 5 else 1
    rb = int(sys.argv[6]) if len(sys.argv) > 6 else 5

np.random.seed(seed)
rd.seed(seed)

ulti_b = 0
ulti_m1b = 0
ulti_m2b = 0
ulti_r = 0
ulti_rtr = 0
ulti_rs = 0
ulti_rc = 0
ulti_d = 0
ulti_warn_d = 0
ulti_m1p = 0
ulti_m3b = 0
ulti_m3r = 0

err_list = []
sub_pos_total_list = []
round_record = []

num_bro = 0
num_err = 0
num_war = 0
num_ieff = 0
num_ex = 0
num_vt = 0
num_t8 = 0
num_seg_total = 0
num_edit_trials = 0
final_error_count = 0
channel_edit_counter = Counter()
module1_solver_failures = 0

SHOW_PROGRESS = True

if rb == 0:
    rb = math.inf

count_result_segment = Counter()
count_result_sequence = Counter()

for tim in range(times):
    num_ex += 1
    if SHOW_PROGRESS:
        print()

    # Module 1
    Ls = int(mod / beita)
    Lp = int(np.ceil(11 + 2 * (np.log2(1 / beita))))
    k = int(np.floor(n / (Ls + Lp)))

    progress_start(num_ex, "Build X   ", show=SHOW_PROGRESS)
    x = "".join(str(rd.randint(0, 1)) for _ in range(n))
    progress_update(num_ex, "Build X   ", 1, 1, show=SHOW_PROGRESS)
    progress_done(show=SHOW_PROGRESS)

    list_pivot = []
    list_segment = []

    progress_start(num_ex, "Split X   ", show=SHOW_PROGRESS)
    split_step = max(1, k // 50) if k > 0 else 1

    for i in range(k):
        ssb = (Ls + Lp) * i
        psb = ssb + Ls
        peb = psb + Lp
        current_segment = x[ssb:psb]
        current_pivot = x[psb:peb]
        list_segment.append(current_segment)
        list_pivot.append(current_pivot)

        if i == k - 1:
            lsb = (Ls + Lp) * (i + 1)
            last_segment = x[lsb:]
            list_segment.append(last_segment)

        if k > 0 and (i % split_step == 0 or i == k - 1):
            progress_update(num_ex, "Split X   ", i + 1, k, show=SHOW_PROGRESS)
    progress_done(show=SHOW_PROGRESS)

    y_parts = []
    trial_had_edits = False

    progress_start(num_ex, "Channel   ", show=SHOW_PROGRESS)
    ch_step = max(1, k // 50) if k > 0 else 1
    for i in range(k):
        seg_arr = bitstring_to_array(list_segment[i])
        seg_y, hist = apply_random_edits_to_segment(
            seg_arr, beita, max_edits=2
        )  # constrain number of edits per segment to 2

        if hist:
            trial_had_edits = True
            for item in hist:
                channel_edit_counter[item[0]] += 1

        y_parts.append(array_to_bitstring(seg_y))
        y_parts.append(list_pivot[i])

        if k > 0 and (i % ch_step == 0 or i == k - 1):
            progress_update(num_ex, "Channel   ", i + 1, k, show=SHOW_PROGRESS)

    last_seg_arr = bitstring_to_array(list_segment[-1])
    last_y, hist = apply_random_edits_to_segment(last_seg_arr, beita, max_edits=2)
    if hist:
        trial_had_edits = True
        for item in hist:
            channel_edit_counter[item[0]] += 1
    y_parts.append(array_to_bitstring(last_y))
    progress_done(show=SHOW_PROGRESS)

    y = "".join(y_parts)

    if trial_had_edits:
        num_edit_trials += 1

    ly = len(y)
    possible_matches = []

    progress_start(num_ex, "M1 Match  ", show=SHOW_PROGRESS)
    match_step = max(1, k // 50) if k > 0 else 1
    for i in range(k):
        selected_pivot = list_pivot[i]
        for j in range(max(0, ly - Lp + 1)):
            test_part = y[j : j + Lp]
            if test_part == selected_pivot:
                possible_matches.append((i + 1, j))

        if k > 0 and (i % match_step == 0 or i == k - 1):
            progress_update(
                num_ex,
                "M1 Match  ",
                i + 1,
                k,
                extra=f"matches={len(possible_matches)}",
                show=SHOW_PROGRESS,
            )
    progress_done(show=SHOW_PROGRESS)

    start_match = (0, -Lp)
    end_match = (k + 1, len(y))

    all_vertices = [start_match]
    for pm in possible_matches:
        if edge_feasible_edit(pm, end_match, Lp, Ls):
            all_vertices.append(pm)
    all_vertices.append(end_match)

    selected_vertices = choose_best_chain(
        all_vertices,
        Lp,
        Ls,
        trial_num=num_ex,
        show_progress=SHOW_PROGRESS,
    )

    if len(selected_vertices) == 0 and len(possible_matches) == 0:
        module1_solver_failures += 1

    final_matches = filter_chain_vertices(
        selected_vertices,
        Lp,
        Ls,
        min_block_gap=2,
        max_rel_penalty=0.35,
    )

    m1b = Lp * k + k  # why +k?

    segspx = 0
    segspy = 0
    list_newsegx = []
    list_newsegy = []
    list_newpivx = []
    list_newpivy = []

    progress_start(num_ex, "M1 Slice  ", show=SHOW_PROGRESS)
    fm_total = len(final_matches)
    fm_step = max(1, fm_total // 50) if fm_total > 0 else 1

    for idx, item in enumerate(final_matches):
        cord = item[0]
        sp = item[1]

        ssb = (Ls + Lp) * (cord - 1)
        psb = ssb + Ls
        peb = psb + Lp

        sx = x[segspx:psb]
        sy = y[segspy:sp]
        px = x[psb:peb]
        py = y[sp : sp + Lp]

        list_newsegx.append(sx)
        list_newsegy.append(sy)
        list_newpivx.append(px)
        list_newpivy.append(py)

        segspx = peb
        segspy = sp + Lp

        if fm_total > 0 and (idx % fm_step == 0 or idx == fm_total - 1):
            progress_update(num_ex, "M1 Slice  ", idx + 1, fm_total, show=SHOW_PROGRESS)

    list_newsegx.append(x[segspx:])
    list_newsegy.append(y[segspy:])
    progress_done(show=SHOW_PROGRESS)

    # Module II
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

    if fal_mark > 0:
        num_war += 1
        ulti_warn_d += total_d
        err_list.append([x, y])

    if tran_mark > 0:
        num_ieff += 1
    if uns_mark > 0:
        num_bro += 1
    if m1_mism > 0:
        num_err += 1

    # Module III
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

    if sub_pos_list:
        sub_pos_total_list.append((tim, sub_pos_list))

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
    if not ok:
        final_error_count += 1

    total_r_tr = 1 if tran_mark > 0 else 0
    total_r_s = 0
    total_r_c = 1 if any_cor > 0 else 0
    total_r = total_r_tr + total_r_s + total_r_c

    round_record.append(total_r)
    count_result_segment.update(seg_round_hist)
    count_result_sequence.update([total_r])

    m1m_per = m1_mism / num_seg if num_seg > 0 else 0
    m2b = total_b

    print("", flush=True)
    print(f"Trial {num_ex}", flush=True)
    print(f" module 1 bits: {m1b}", flush=True)
    print(f" module 2 bits: {m2b}", flush=True)
    print(f" module 3 bits: {m3_bits}", flush=True)
    print(f" total bits (M1+M2+M3): {m1b + m2b + m3_bits}", flush=True)
    print(f" final correct: {ok}", flush=True)

    ulti_b += m1b + m2b
    ulti_m1b += m1b
    ulti_m2b += m2b
    ulti_r += total_r
    ulti_rtr += total_r_tr
    ulti_rs += total_r_s
    ulti_rc += total_r_c
    ulti_d += total_d
    ulti_m1p += m1m_per
    ulti_m3b += m3_bits
    ulti_m3r += r3

aver_m1b = ulti_m1b / num_ex if num_ex > 0 else 0
aver_m2b = ulti_m2b / num_ex if num_ex > 0 else 0
aver_m3b = ulti_m3b / num_ex if num_ex > 0 else 0
aver_bits_m12 = ulti_b / num_ex if num_ex > 0 else 0
aver_bits_total = (ulti_b + ulti_m3b) / num_ex if num_ex > 0 else 0
aver_rou = ulti_r / num_ex if num_ex > 0 else 0
aver_routr = ulti_rtr / num_ex if num_ex > 0 else 0
aver_rous = ulti_rs / num_ex if num_ex > 0 else 0
aver_rouc = ulti_rc / num_ex if num_ex > 0 else 0
aver_m3r = ulti_m3r / num_ex if num_ex > 0 else 0
aver_dif = ulti_d / num_ex if num_ex > 0 else 0
aver_dif2 = aver_dif / n if n > 0 else 0
aver_dif_eo = ulti_warn_d / num_war if num_war > 0 else 0
aver_vt = num_vt / num_ex if num_ex > 0 else 0
aver_t8 = num_t8 / num_ex if num_ex > 0 else 0
aver_vt_seg = num_vt / num_seg_total if num_seg_total > 0 else 0
aver_t8_seg = num_t8 / num_seg_total if num_seg_total > 0 else 0
aver_m1p = ulti_m1p / num_ex if num_ex > 0 else 0

print("This is the total count", flush=True)
print(f"average module 1 bits: {aver_m1b}", flush=True)
print(f"average module 2 bits: {aver_m2b}", flush=True)
print(f"average module 3 bits: {aver_m3b}", flush=True)
print(f"average bit transmitted (M1+M2): {aver_bits_m12}", flush=True)
print(f"average bit transmitted (M1+M2+M3): {aver_bits_total}", flush=True)
print(f"average stage-rounds in module 2: {aver_rou}", flush=True)
print(f"average transmission stages in module 2: {aver_routr}", flush=True)
print(f"average splitting stages in module 2: {aver_rous}", flush=True)
print(f"average correction stages in module 2: {aver_rouc}", flush=True)
print(f"average rounds in module 3: {aver_m3r}", flush=True)
print(f"average residual BER after module 2 (all trials): {aver_dif2}", flush=True)
print(
    f"average residual errors after module 2 (warning trials only): {aver_dif_eo}",
    flush=True,
)
print(f"module 1 mismatch trials: {num_err} out of {num_ex}", flush=True)
print(
    f"module 1 solver failure trials: {module1_solver_failures} out of {num_ex}",
    flush=True,
)
print(f"warning trials after module 2: {num_war} out of {num_ex}", flush=True)
print(f"average VT use per trial: {aver_vt}", flush=True)
print(f"average Theorem 8 use per trial: {aver_t8}", flush=True)
print(f"average VT use per segment: {aver_vt_seg}", flush=True)
print(f"average Theorem 8 use per segment: {aver_t8_seg}", flush=True)
print(f"average mismatch percentage in module 1: {aver_m1p}", flush=True)
print(
    f"edit-channel trials with at least one local edit: {num_edit_trials} out of {num_ex}",
    flush=True,
)
print(f"channel edit counts: {dict(channel_edit_counter)}", flush=True)
print(count_result_segment, flush=True)
print(count_result_sequence, flush=True)
print(
    f"substitution position lists: {', '.join(map(str, sub_pos_total_list))}",
    flush=True,
)
print(
    f"number of times the final sequence is incorrect: {final_error_count}",
    flush=True,
)
