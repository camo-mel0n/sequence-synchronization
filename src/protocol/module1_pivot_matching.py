import random as rd
import numpy as np
import math
import sys
from collections import Counter
from functions import *

def pivot_matching(n, mod, beita, num_ex, SHOW_PROGRESS, channel_edit_counter):
    """Generate the trial channel and align segments by matched pivots."""
    num_edit_trials = 0
    module1_solver_failures = 0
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
    return x, y, list_newsegx, list_newsegy, list_newpivy, m1b, num_edit_trials, module1_solver_failures
