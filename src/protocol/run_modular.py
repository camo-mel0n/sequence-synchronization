import random as rd
import numpy as np
import math
import sys
from collections import Counter
from functions import *
from module1_pivot_matching import pivot_matching
from module2_edit_recovery import edit_recovery
from module3_error_correction import error_correction

DEBUG = len(sys.argv) == 1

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

    x, y, list_newsegx, list_newsegy, list_newpivy, m1b, edit_trial, solver_failure = pivot_matching(n, mod, beita, num_ex, SHOW_PROGRESS, channel_edit_counter)
    num_edit_trials += edit_trial
    module1_solver_failures += solver_failure

    Y_seg_cor, num_seg, total_b, total_d, tran_mark, uns_mark, fal_mark, m1_mism, seg_round_hist, any_cor, vt_count, t8_count = edit_recovery(list_newsegx, list_newsegy, num_ex, SHOW_PROGRESS)
    num_seg_total += num_seg
    num_vt += vt_count
    num_t8 += t8_count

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

    ok, m3_bits, r3, sub_pos_list = error_correction(x, n, list_newpivy, Y_seg_cor, num_ex, SHOW_PROGRESS)
    if sub_pos_list:
        sub_pos_total_list.append((tim, sub_pos_list))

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
