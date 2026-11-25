# The way error rate is calculated is already changed in this file. Here, the bit error rate is the ACTUAL rate for rach bit to be flipped,
#  whereas the old version calculates the average number of flipped bits in a seqeunce

# This code use bit level interleaving rs code to correct the potential substitutions
import random as rd
import numpy as np
import cvxpy as cvx

# import mosek
import math
import sys
from collections import Counter
from prototype_functions import *

### generate X as the correct string
DEBUG = True

if DEBUG:
    times = 2
    n = 10000
    beita = 0.01
    mod = 1
    seed = 1
    rb = 5
else:
    times = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 1200
    beita = float(sys.argv[3]) if len(sys.argv) > 3 else 0.05
    mod = float(sys.argv[4]) if len(sys.argv) > 4 else 1
    seed = int(sys.argv[5]) if len(sys.argv) > 5 else 1
    rb = int(sys.argv[6]) if len(sys.argv) > 6 else 5
ulti_b = 0
ulti_r = 0
ulti_rtr = 0
ulti_rs = 0
ulti_rc = 0
ulti_d = 0
ulti_m1p = 0
ulti_m3b = 0
ulti_m3r = 0
wr_num = 0
err_list = []
# err_pos_list = []
sub_pos_total_list = []
uns_list = []
wrong_list = []
round_record = []
num_bro = 0
num_err = 0
num_war = 0
num_ieff = 0
num_ex = 0
num_vt = 0
num_2d = 0
final_error_count = 0
if rb == 0:
    rb = math.inf
count_result_segment = Counter()
count_result_sequence = Counter()
# while num_err<err_bar:
for tim in range(times):
    num_ex = num_ex + 1
    Ls = int(mod / beita)
    Lp = int(np.ceil(11 + 2 * (np.log2(1 / beita))))
    #     if mod == 1:
    #         Ls = int(1/beita)
    #         Lp = int(np.ceil(11+2*(np.log2(1/beita))))
    #     elif mod == 2:
    #         Ls = int(2/beita)
    #         Lp = int(np.ceil(11+2*(np.log2(1/beita))))
    k = int(np.floor(n / (Ls + Lp)))
    x = ""
    for i in range(n):
        genX_bit = rd.randint(0, 1)  # use randint to simulate bsc(p=0.5) channel
        genX_bit_str = str(genX_bit)
        x = x + genX_bit_str
    #     print(f"length of x is {len(x)}")
    # print(x)

    ### generate corresponding Y as corrputed sequence
    y = ""
    deletion_mark_seq = ""
    for i in range(len(x)):
        random_num = rd.uniform(0, 1)
        if random_num <= beita:
            deletion_mark_seq = deletion_mark_seq + "1"
        else:
            y = y + x[i]
            deletion_mark_seq = deletion_mark_seq + "0"
    #     print(f"length of y is {len(y)}")
    # print(deletion_mark_seq)

    # divide X into pivots and segments
    list_pivot = []
    list_segment = []
    for i in range(k):
        ssb = (Ls + Lp) * i  # segment starting bit #0-99 100-107
        psb = ssb + Ls
        peb = psb + Lp
        current_segment = x[ssb:psb]
        current_pivot = x[psb:peb]
        list_segment.append(current_segment)
        list_pivot.append(current_pivot)
        if i == k - 1:
            lsb = (Ls + Lp) * (i + 1)
            leb = lsb + Ls
            last_segment = x[lsb:]
            list_segment.append(last_segment)
        # print(current_segment)

    # find possible matches in Y for pivots
    ly = len(y)
    num_possible_matches = 0
    possible_matches = []
    for i in range(k):
        for j in range(ly - Lp):
            test_part = y[j : j + Lp]
            selected_pivot = list_pivot[i]
            if test_part == selected_pivot:
                #             print((i+1,j))
                num_possible_matches = num_possible_matches + 1
                possible_matches.append((i + 1, j))
    # print(num_possible_matches)
    # print(possible_matches)

    # delete matches that do not connect with the end
    start_match = (0, -Lp)
    more_possible_matches = []
    more_possible_matches.append(start_match)
    num_pm = len(possible_matches)  # number of possible matches
    end_match = (k + 1, len(y))
    for l in range(num_pm):
        testing_match = possible_matches[l]
        msp = testing_match[1]  # starting position of the possible match
        esp = end_match[1]  # "starting position" of the ending match
        mv = testing_match[0]  # vertex of the possible match
        ev = end_match[0]  # vertex of the ending match
        testing_dis = esp - msp
        max_length = (ev - mv) * (Lp + Ls)
        min_length = Lp - 1
        if min_length <= testing_dis <= max_length:
            more_possible_matches.append(testing_match)
    more_possible_matches.append(end_match)
    # print(num_pm)
    # print(len(more_possible_matches))
    # print(more_possible_matches)

    # find all possible edges among the vertices for the sake of graph drawing
    num_mpm = len(possible_matches)  # all possible matches are considered
    show_possible_edges = []
    for i in range(num_mpm):
        for j in range(num_mpm):
            if i < j:
                p1 = possible_matches[i]
                p2 = possible_matches[j]
                p1v = p1[0]  # vertex of the first point
                p1s = p1[1]  # starting position of the first point
                p2v = p2[0]  # vertex of the second point
                p2s = p2[1]  # starting position of the second point
                dis = p2s - p1s
                max_length = (p2v - p1v) * (Lp + Ls)
                min_length = Lp - 1
                if min_length <= dis <= max_length:
                    show_possible_edges.append((p1, p2))
    # print(len(show_possible_edges))
    # print(show_possible_edges)

    # draw the graph with all possible adjacent edges
    # for p1,p2 in show_possible_edges:
    #     if p2[0]-p1[0]==1:
    #         plt.plot([p1[0], p2[0]],[p1[1], p2[1]], color='blue')

    # find all possible edges among the vertices
    num_mpm = len(more_possible_matches)  # number of more possible matches
    possible_edges = []
    for i in range(num_mpm):
        for j in range(num_mpm):
            if i < j:
                p1 = more_possible_matches[i]
                p2 = more_possible_matches[j]
                p1v = p1[0]  # vertex of the first point
                p1s = p1[1]  # starting position of the first point
                p2v = p2[0]  # vertex of the second point
                p2s = p2[1]  # starting position of the second point
                dis = p2s - p1s
                max_length = (p2v - p1v) * (Lp + Ls)
                min_length = Lp - 1
                if min_length <= dis <= max_length:
                    possible_edges.append((p1, p2))
    # print(len(possible_edges))
    # print(possible_edges)

    # find out the ideal path as an optimization problem

    num_mpm = k
    num_edges = len(possible_edges)
    m_graph = np.zeros((num_mpm + 2, num_edges + 1))
    abs_graph = np.zeros((num_mpm + 2, num_edges + 1))

    for i in range(num_edges + 1):
        if i < num_edges:
            current_edge = possible_edges[i]
            #             print(current_edge)
            v1 = current_edge[0]
            #         print(v1)
            v1c = v1[0]
            #             print(f"v1c ={v1c}")
            v2 = current_edge[1]
            #         print(v2)
            v2c = v2[0]
            #             print(f"v2c ={v2c}")
            m_graph[v1c, i] = -1
            m_graph[v2c, i] = 1
            abs_graph[v1c, i] = 1
            abs_graph[v2c, i] = 1
        else:
            m_graph[num_mpm + 1, i] = -1
            m_graph[0, i] = 1
            abs_graph[num_mpm + 1, i] = 1
            abs_graph[0, i] = 1

    # print(m_graph)

    xt = cvx.Variable(num_edges + 1)
    ones = np.ones(num_edges + 1)
    twos = 2 * np.ones(num_mpm + 2)
    zeros = np.zeros(num_edges + 1)
    zeros2 = np.zeros(num_mpm + 2)

    e_last = zeros
    e_last[num_edges] = 1

    constraints = []
    constraints += [m_graph @ xt <= zeros2]
    constraints += [m_graph @ xt >= zeros2]
    constraints += [abs_graph @ xt <= twos]
    constraints += [xt <= ones]
    constraints += [xt >= zeros]
    constraints += [e_last @ xt >= e_last]

    objective = cvx.Minimize(0 - ones @ xt)
    problem = cvx.Problem(objective, constraints)
    problem.solve(solver=cvx.SCS)

    # locate the selected matches(vertices)
    # print(xt.value)
    opt_result = xt.value
    selected_vertices = []
    for i in range(num_edges):
        #     print(f"{i}th element in the result of x is {opt_result[i]}")
        if opt_result[i] >= 0.999:
            #         print("sign")
            #         print(possible_edges[i])
            selected_edge = possible_edges[i]
            vertex_cord = selected_edge[0]
            #         print(vertex_cord)
            #         selected_vertex = more_possible_matches[vertex_cord]
            selected_vertices.append(vertex_cord)
    selected_vertices.pop(0)
    # print(selected_vertices)

    # remove excessive matches
    final_matches = []
    R = 1 - Lp * beita + 2 * beita
    num_final_bits = math.ceil(R * k)
    #     print(num_final_bits)
    final_matches = select_evenly_spaced_points(selected_vertices, num_final_bits)
    # print(len(final_matches))
    # print(len(selected_vertices))
    #     print(f"Final vertices are:")
    #     print(final_matches)

    m1b = Lp * k + k
    r1b = 2
    # print(m1b)

    segspx = 0
    segspy = 0
    list_newsegx = []
    list_newsegy = []
    list_newpivx = []
    list_newpivy = []
    for item in final_matches:
        cord = item[0]
        sp = item[1]
        #     print(cord)
        #     print(sp)
        #     px = list_pivot[cord-1]
        ssb = (Ls + Lp) * (cord - 1)
        psb = ssb + Ls
        peb = psb + Lp
        #     print(psb)
        #     current_segment = x[ssb:psb]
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
    #     print(px)
    #     print(py)
    #     print(sx)
    #     print(sy)
    #     print(len(sx)-len(sy))
    #     print()
    #         assert px == py
    sx = x[segspx:]
    sy = y[segspy:]
    # print(len(sx)-len(sy))
    list_newsegx.append(sx)
    list_newsegy.append(sy)
    #     print(len(list_newsegx))
    #     print(len(list_newsegy))
    #     print(len(list_newpivx))
    #     print(len(list_newpivy))
    # print(sx)
    # print(sy)
    #     print("Matching module finished")

    num_seg = len(list_newsegy)
    #     print(f"num_seg = {num_seg}")
    total_r = 0
    total_b = 0
    total_d = 0
    wr_num = 0
    # err_list = []
    r_seq = []
    r_tr_seq = []
    r_s_seq = []
    r_c_seq = []
    error_mark = 0  # record the number where an error happens
    break_mark = 0  # this indicates that the decoder REALIZES it could not correct deletion and report error
    # An error is when the sequence at the decoder is not a deleted version of encoder
    tran_mark = (
        0  # marking the inefficient case where the part is transmitted by syncing
    )
    uns_mark = 0  # this mark indicates which parts do not finish in expected rounds
    fal_mark = (
        0  # this mark indicates the cases where the result is not corrected correctly
    )
    m1_mism = 0  # this mark records the number of times mismatch happens in module 1
    Y_seg_cor = []  # the list for the corrected segments of Y
    for ri in range(num_seg):
        b_t = 0  # records the number of bits transmitted for a single sequence
        uns_list = []
        xl = list_newsegx[ri]
        xt = np.array([int(bit) for bit in xl])
        #         print(f"xt={xt}")
        yl = list_newsegy[ri]
        yt = np.array([int(bit) for bit in yl])
        #         print(f"yt={yt}")

        if check_matching(xt, yt) == False:
            error_mark = 1  # indicates that the error case occurs, however, the decoder can NOT realize it is an error
            m1_mism = m1_mism + 1
            print("Error already occurred in the first module")

        para_X = [xt]
        correcting_Y = [yt]
        status_Y = [1]
        ending_mark = sum(status_Y)  # controlling if the correction process is finished
        rs = [
            0
        ]  # record number of rounds, for the use of deciding when the correction process is forced to stop
        c = 3  # coefficient that controls the length of the segment
        #     ln = math.log2(k)
        #     print(ln)
        #     ld = 6
        #     ld = int(c*ln)+1 #length of the delimiter ld is constant
        #     print(ld)
        #     print(ld)
        r = 0
        r_s = np.array([0])
        r_f = np.array([0])
        r_c = np.array([0])
        while ending_mark > 0:
            itr = len(correcting_Y)
            i = 0
            ls_mark = 0
            while i < itr:
                #         print("i=")
                #             print(i)
                xi = para_X[i]
                lx = math.ceil(len(xi))
                #                 print(f"length of current part is {lx}")
                if lx > 0:
                    ln = math.log2(lx)
                else:
                    ln = 0
                #                 print(f"notice lx:{lx}")
                ld = math.ceil(c * ln)
                #             ld = 5
                #                 print(f"current delimiter length is {ld}")
                yi = correcting_Y[i]
                #             print(f"length difference is {len(xi)-len(yi)}")
                if check_matching(xi, yi) == False:
                    error_mark = 1  # indicates that the error case occurs, however, the decoder can NOT realize it is an error
                if len(xi) <= ld and status_Y[i] > 0:
                    # if the length of the segment is really small, send the part to node B directly
                    #                     print("1")
                    #                     print(f"covering short sequences, {i}th segment, {r}th round")
                    new_yi = xi
                    correcting_Y[i] = new_yi
                    status_Y[i] = 0
                    r_c[i] = r_c[i] + 1
                    b_t = b_t + len(xi)
                #             print('f0')
                #                     print("Current part is sent directly for being too short")
                else:
                    if len(xi) < len(yi):
                        error_mark = 1
                        # break_mark = 1
                        status_Y[i] = 0
                    #                     print("1")
                    if len(xi) == len(yi) or len(xi) == 0:
                        # if the length of the segment is exactly the same as the deleted sequence, no corrrection is needed
                        #                         print("2.1")
                        if (
                            status_Y[i] > 0
                        ):  # this condition is necessary as otherwise all corrected sequences will be count again
                            status_Y[i] = 0
                            b_t = (
                                b_t + 2
                            )  # the 2 here is the indicator decoder sends to encoder to tell encoder what to send
                    #                 print('f1')
                    #                             print(f"current part needs no correcting, {i}th segment, {r}th round")
                    #                             print("Current part does not require correcting")
                    #                         else:
                    #                             print("Current part is tackled before")
                    if len(xi) == len(yi) + 1:
                        #                         print("2.2")
                        # if the length of the segment is exactly one bit longer than the deleted ones, correct the deleted code
                        # using VT code
                        #                         print(f"Correcting current part using VT code, {i}th segment, {r}th round")
                        ki = len(xi)
                        cori = np.arange(ki) + 1
                        syn_xi = (cori @ xi) % (ki + 1)
                        b_upp = math.ceil(np.log2(ki + 1))
                        if syn_xi == 0:
                            b_syn = 1
                        else:
                            b_syn = math.ceil(np.log2(syn_xi))
                        b_t = b_t + b_syn + 2
                        new_yi = vt_correction_code(yi, syn_xi)  # change to edit case
                        correcting_Y[i] = new_yi
                        status_Y[i] = 0
                        r_c[i] = r_c[i] + 1
                        num_vt = num_vt + 1
                        if np.array_equal(new_yi, xi) == False:
                            print("In the vt correction process, error occurred")
                    #                         print(f"Current part corrected using VT code, {b_syn+2} bits required")
                    #                 print('f2')
                    if len(xi) == len(yi) + 2:
                        # use two deletion correction code to correct deletions
                        #                         print("2.3")
                        #                         print(f"Correcting current part using 2d code, {i}th segment, {r}th round")
                        ki = len(xi)
                        fx = gen_fc(xi)
                        #                         print(f"current xi = {xi}")
                        #                         print(f"current yi = {yi}")
                        #                         print(f"fx = {fx}")
                        hx = gen_hc(xi)
                        #                         print(f"hx = {hx}")
                        if len(yi) != 0:
                            #                             print("2.31")
                            new_yi = two_deletion_correction(
                                yi, fx, hx
                            )  # for edit case, substitute it with other codes
                            #                         print("2.31")
                            b_upp = (
                                2 * (math.ceil(np.log2(2 * ki)))
                                + math.ceil(2 * np.log2(ki))
                                + math.ceil(3 * np.log2(ki))
                                + math.ceil(np.log2(3))
                            )
                            b_syn = 0
                            for f_v in fx:
                                #                         print("current fx:")
                                #                         print(f_v)
                                if f_v == 0:
                                    b_syn_cur = 1
                                else:
                                    b_syn_cur = math.ceil(np.log2(f_v))
                                b_syn = b_syn + b_syn_cur
                            for h_v in hx:
                                #                         print("current hx:")
                                #                         print(h_v)
                                if h_v == 0:
                                    b_syn_cur = 1
                                else:
                                    b_syn_cur = math.ceil(np.log2(h_v))
                                b_syn = b_syn + b_syn_cur
                        else:
                            new_yi = xi  # extreme case where two deletion correction code doesn't work, send the sequence itself
                            b_syn = 2
                        b_t = b_t + b_syn + 2
                        correcting_Y[i] = new_yi
                        if (
                            np.array_equal(new_yi, xi) == False
                            and check_matching(xi, yi) == True
                        ):
                            print("In the 2d correction process, error occurred")
                            print(f"Length of the part is {len(xi)}")
                        #                     assert np.array_equal(new_yi, xi)
                        status_Y[i] = 0
                        r_c[i] = r_c[i] + 1
                        num_2d = num_2d + 1
                    # #                         print(f"Current part corrected using two deletion correction code, {b_syn+2} bits required")
                    if len(xi) > len(yi) + 2:
                        #                         print("2.4")
                        # if the difference in bits is more than one in a segment, keep dividing
                        #                         print("Dividing needed")
                        #                         print(f"Dividing current part, {i}th segment, {r}th round")
                        delimi = generate_delimiter(
                            xi, ld, shift_mark=max(0, status_Y[i] - 1)
                        )
                        #                     print(delimi)
                        delim_pos_y = find_delimiter(
                            yi, delimi, shift_mark=max(0, status_Y[i] - 1)
                        )
                        if delim_pos_y != None:
                            #                             print("Delimiter found")
                            # the center bits are found, now focus on cutting the sequence
                            b_t = (
                                b_t + ld + 3
                            )  # +3 because an extra bit is needed indicating if the center bits are found
                            dp = generate_delim_pos(
                                xi, ld, shift_mark=max(0, status_Y[i] - 1)
                            )
                            xi1 = xi[0:dp]
                            xi2 = xi[min(len(xi), dp + ld) :]
                            #                     print(len(xi1))
                            #                     print(len(xi2))
                            para_X[i] = xi2
                            para_X.insert(i, delimi)
                            para_X.insert(i, xi1)
                            yi1 = yi[0:delim_pos_y]
                            yi2 = yi[min(len(yi), delim_pos_y + ld) :]
                            #                     print(yi1)
                            #                     print(len(yi1))
                            #                     print(yi2)
                            #                     print(len(yi2))
                            #                     print(correcting_Y)
                            correcting_Y[i] = yi2
                            #                     print(correcting_Y)
                            correcting_Y.insert(i, delimi)
                            #                     print(correcting_Y)
                            correcting_Y.insert(i, yi1)
                            #                     print(correcting_Y)
                            status_Y[i] = 1
                            status_Y.insert(i, 0)
                            status_Y.insert(i, 1)
                            rs[i] = r + 1  # preserves the round when split happened
                            rs.insert(i, 0)
                            rs.insert(i, r + 1)
                            r_s[i] = r_s[i] + 1
                            rs_te = r_s[i]
                            rf_te = r_f[i]
                            rc_te = r_c[i]
                            r_s = np.insert(r_s, i, rs_te)
                            r_s = np.insert(r_s, i, rs_te)
                            r_f = np.insert(r_f, i, rf_te)
                            r_f = np.insert(r_f, i, rf_te)
                            r_c = np.insert(r_c, i, rc_te)
                            r_c = np.insert(r_c, i, rc_te)
                            i = i + 2
                        #                             print(f"Current part needs further dividing, {ld+3} bits sent, corresponding sequence found")
                        #                     print('f3')
                        else:
                            #                             print("Delimiter not found")
                            #                         print("oops, no delimiter found")
                            # cases where the delimiter is not found
                            if status_Y[i] * ld < len(xi):
                                b_t = b_t + ld + 3
                                status_Y[i] = status_Y[i] + 1
                            #                                 print(f"Current part needs further dividing, {ld+3} bits sent, corresponding sequence NOT found")
                            elif status_Y[i] * ld <= len(xi) + 2 * ld:
                                as_p = 2 * (math.floor((len(xi) - ld) / (2 * ld))) + 1
                                # this assistant parameter aims at finding the number of delimters that are completely inside the sequence
                                b_t = b_t + math.ceil((len(xi) - as_p * ld) / 2) + 3
                                b_t = int(b_t) + 1
                                #                                 print(f"Current part needs further dividing, {math.ceil((len(xi)-as_p*ld)/2) + 3} bits sent, corresponding sequence NOT found")
                                status_Y[i] = status_Y[i] + 1
                            else:
                                status_Y[i] = 0
                                #                                 print(f"Current part is transmitted by sending delimiters")
                                tran_mark = 1
                                correcting_Y[i] = xi
                            #                     print('f4')
                            r_f[i] = r_f[i] + 1
                        #                 print(f"current dc part error_mark:{error_mark}")
                        if ld != 0:
                            rl = math.ceil(len(xi) / ld) + 2 + rs[i]
                        #                 print(rl)
                        ri = r + 1  # current round
                        if ri > rl and ending_mark > 0:
                            if np.array_equal(para_X[i], correcting_Y[i]) != True:
                                uns_case = [para_X[i], correcting_Y[i]]
                                uns_list.append(uns_case)
                                correcting_Y[i] = para_X[i]
                                status_Y[i] = 0
                                r_c[i] = r_c[i] + 1
                            #                     b_t = b_t + len(para_X[i])
                            #                         print("!Not finished within the given rounds")
                            uns_mark = 1
                            ending_mark = 0
                #                 print("bad luck! Didn't finish by the given rounds")
                #                 num_err = num_err + 1
                #         print("r="+str(r))
                #         print(b_t)
                i = i + 1
                itr = len(correcting_Y)
            r = r + 1
            if break_mark == 0:
                ending_mark = sum(status_Y)
            else:
                ending_mark = 0

            if r == rb - 1 and ending_mark != 0:
                icy = len(correcting_Y)
                for j in range(icy):
                    if status_Y[j] != 0:
                        correcting_Y[j] = para_X[j]
                        status_Y[j] = 0
                        r_c[j] = r_c[j] + 1
                        b_t = b_t + len(para_X[j])

                ending_mark = 0
                r = r + 1
        #             print("3")

        r_t = r_s + r_f + r_c
        r_max = max(r_t)
        max_index = np.argmax(r_t)
        r_tr_max = r_f[max_index]
        r_s_max = r_s[max_index]
        r_c_max = r_c[max_index]
        if r_max != r and r_max != 0:
            print("There is difference between the two recordings of rounds.")
            print(f"r_max = {r_max}")
            print(f"r={r}")
        r_seq.append(r_max)
        r_tr_seq.append(r_tr_max)
        r_s_seq.append(r_s_max)
        r_c_seq.append(r_c_max)
        total_b = total_b + b_t

        #     print(correcting_Y)
        corrected_Y = correcting_Y.pop(0)
        while len(correcting_Y) > 0:
            new_adding_Y = correcting_Y.pop(0)
            corrected_Y = np.concatenate((corrected_Y, new_adding_Y), axis=None)
        #         print("original length="+str(len(xt)))
        #         print("result length="+str(len(corrected_Y)))
        sum_diff = 0
        #         ep_list = []
        mil = min(len(corrected_Y), len(xt))
        mal = max(len(corrected_Y), len(xt))
        #         print(xt)
        #         print(corrected_Y)
        for i in range(len(corrected_Y)):
            if len(corrected_Y) == len(xt):
                Y_seg = corrected_Y
                sum_diff = sum_diff + max(
                    xt[i] - corrected_Y[i], corrected_Y[i] - xt[i]
                )
            #                 if xt[i] != corrected_Y[i]:
            #                     ep_list.append(i)
            else:
                sum_diff = sum_diff + mal - mil
                if i < mil:
                    sum_diff = sum_diff + max(
                        xt[i] - corrected_Y[i], corrected_Y[i] - xt[i]
                    )
                #                     if xt[i] != corrected_Y[i]:
                #                         ep_list.append(i)
                if len(corrected_Y) > len(xt):
                    Y_seg = corrected_Y[: len(xt)]
                else:
                    extra_zeros = np.zeros(len(xt) - len(corrected_Y), dtype=int)
                    Y_seg = np.concatenate((corrected_Y, extra_zeros))
        #         ep_list = ep_list + list(range(mil,mal))
        total_d = total_d + sum_diff
        if sum_diff != 0:
            #             print("error occured")'
            fal_mark = 1
            # wrong_eg = [xt, yt]
            # wrong_list.append(wrong_eg) #This error list marks only the wrong segments in the wrong sequence
        Y_seg_cor.append(Y_seg)
    if fal_mark > 0:
        num_war = num_war + 1
        err_eg = [x, y]
        err_list.append(
            err_eg
        )  # This error list records the entire sequence of the error cases
    #         err_pos_list.append(ep_list)

    if tran_mark > 0:
        num_ieff = num_ieff + 1
    #         print()
    if uns_mark > 0:
        num_bro = num_bro + 1

    if error_mark > 0:
        #             ending_mark = 0
        num_err = num_err + 1
        # err_eg = [xt, yt]
        # err_list.append(err_eg)

    #     print(f"The number of Y segments after Module II is {len(Y_seg_cor)}")
    Y_MII = []
    num_piv = len(list_newpivy)
    for i in range(num_piv):
        pivy_l = list_newpivy[i]
        pivy = np.array([int(bit) for bit in pivy_l])
        Y_MII = np.concatenate((Y_MII, Y_seg_cor[i]))
        Y_MII = np.concatenate((Y_MII, pivy))
    if len(Y_seg_cor) > len(list_newpivy):
        Y_MII = np.concatenate((Y_MII, Y_seg_cor[-1]))

    if len(Y_MII) != n:
        print(
            f"current corrected Y has a different sequence lenth of {len(Y_MII)}",
            flush=True,
        )

    sub_pos_list = []
    x_check = np.array([int(bit) for bit in x])
    for i in range(len(Y_MII)):
        if x_check[i] != Y_MII[i]:
            sub_pos_list.append(i)
    if sub_pos_list:
        sub_pos_total_list.append((tim, sub_pos_list))

    m3_bits = 0
    r3 = 0
    dt = 0
    crc_diff_check = sequences_differ_crc32_ieee(x_check, Y_MII)
    #     print(crc_diff_check)

    m3_bits = m3_bits + 32
    r3 = 1
    x_hat_bits = Y_MII

    if crc_diff_check:  # if the crc checck of the two sequences are different
        d3 = 1
        while crc_diff_check:
            K = 255 - 20 * d3  # incremental RS code
            T = 10 * d3

            codec = RSInteractiveSyncInterleaved(K=K, T=T, seed=d3)
            parity_list, meta = codec.make_parity_from_x(x_check)

            red_bits, n_blocks = codec.redundancy_bits(n)
            #     print(f"Blocks: {n_blocks}, redundancy: {red_bits} bits ({red_bits/n:.2%} overhead)")

            x_hat_bits = codec.decode_y_with_parity(Y_MII, parity_list, meta)

            crc_diff_check = sequences_differ_crc32_ieee(x_check, x_hat_bits)

            m3_bits = m3_bits + red_bits + 32
            #             m3_bits = m3_bits + red_bits
            d3 = d3 + 1
            r3 = r3 + 1

    # final correctness check
    ok = np.array_equal(x_hat_bits, x_check)
    #     print("Recovery success:", ok)
    if not ok:
        final_error_count = final_error_count + 1

    total_r = max(r_seq)
    round_record.append(total_r)
    count_result_segment.update(r_seq)
    max_seq_index = r_seq.index(total_r)
    total_r_tr = r_tr_seq[max_seq_index]
    total_r_s = r_s_seq[max_seq_index]
    total_r_c = r_c_seq[max_seq_index]
    m1m_per = m1_mism / num_seg
    m2b = total_b

    ulti_b = ulti_b + m1b + m2b
    ulti_r = ulti_r + total_r
    ulti_rtr = ulti_rtr + total_r_tr
    ulti_rs = ulti_rs + total_r_s
    ulti_rc = ulti_rc + total_r_c
    ulti_d = ulti_d + total_d
    ulti_m1p = ulti_m1p + m1m_per
    ulti_m3b = ulti_m3b + m3_bits
    ulti_m3r = ulti_m3r + r3
    #     print("break times="+str(num_bro))

    print(f"This is the {num_ex}th example", flush=True)
    # print(f"Currently there are {num_err} deletions", flush = True)
    # print("module 1 total bits="+str(m1b), flush = True)
    # print("module 2 total bits="+str(m2b), flush = True)
    # print("total bits="+str(m1b+m2b), flush = True)
    # print("number of rounds needed="+str(total_r), flush = True)
    # print("error mark="+str(error_mark), flush = True)
    # print("warning mark="+str(fal_mark), flush = True)
    # print("length of the original sequence="+str(len(x)), flush = True)
    # print("", flush = True)

    if num_ex % 200 == 0:
        aver_bc = ulti_b / num_ex
        aver_rc = ulti_r / num_ex
        aver_rtrc = ulti_rtr / num_ex
        aver_rsc = ulti_rs / num_ex
        aver_rcc = ulti_rc / num_ex
        aver_dc = ulti_d / num_ex
        aver_dc2 = aver_dc / n
        aver_vtc = num_vt / num_ex
        aver_m1p = ulti_m1p / num_ex
        aver_2dc = num_2d / num_ex
        aver_m3b = ulti_m3b / num_ex
        aver_m3r = ulti_m3r / num_ex
        count_result_sequence = Counter(round_record)
        print()
        print("This is a temprary count", flush=True)
        print(f"current samples: {num_ex}", flush=True)
        print(f"current average bit transmitted: {aver_bc}", flush=True)
        print(f"current average rounds: {aver_rc}", flush=True)
        print(f"current average rounds for transmittion: {aver_rtrc}", flush=True)
        print(f"current average rounds for splitting: {aver_rsc}", flush=True)
        print(f"current average rounds for correcting: {aver_rcc}", flush=True)
        # print(f"current average bit error rate(for all): {aver_dc}", flush = True)
        print(f"current average bit error rate(for all): {aver_dc2}", flush=True)
        print(f"current total error bits: {ulti_d}", flush=True)
        print(f"error times: {num_err} out of {num_ex}", flush=True)
        print(f"warning times: {num_war} out of {num_ex}", flush=True)
        print(f"average using vt code times: {aver_vtc}", flush=True)
        print(f"average mismatch percentage in module 1: {aver_m1p}", flush=True)
        print(round_record, flush=True)
        #         print(count_result_segment, flush = True)
        #         print(count_result_sequence, flush = True)
        #         print(f"wrong lists:{err_list}", flush = True)
        print(f"average using 2d code times: {aver_2dc}", flush=True)
        print(
            f"substitution position lists: {', '.join(map(str, sub_pos_total_list))}",
            flush=True,
        )
        print(
            f"average number of bits transmitted in the third module: {aver_m3b}",
            flush=True,
        )
        print(f"average number of rounds in the third module: {aver_m3r}", flush=True)
        print(
            f"number of times the final sequence is incorrect: {final_error_count}",
            flush=True,
        )

        #         print(f"error position lists:{err_pos_list}", flush = True)
        print()

aver_bits = ulti_b / num_ex
# aver_bits = ulti_b/times
aver_rou = ulti_r / num_ex
aver_routr = ulti_rtr / num_ex
aver_rous = ulti_rs / num_ex
aver_rouc = ulti_rc / num_ex
aver_dif = ulti_d / num_ex
aver_dif2 = aver_dif / n
aver_dif_eo = ulti_d / num_war
aver_vt = num_vt / num_ex
aver_m1p = ulti_m1p / num_ex
aver_2d = num_2d / num_ex
aver_m3b = ulti_m3b / num_ex
aver_m3r = ulti_m3r / num_ex
# aver_rou = ulti_r/times
count_result_sequence = Counter(round_record)
print("This is the total count", flush=True)
print(f"average bit transmitted: {aver_bits}", flush=True)
print(f"average rounds: {aver_rou}", flush=True)
print(f"average rounds for transmittion: {aver_routr}", flush=True)
print(f"average rounds for splitting: {aver_rous}", flush=True)
print(f"average rounds for correcting: {aver_rouc}", flush=True)
# print(f"average bit error rate(for all): {aver_dif}", flush = True)
print(f"average bit error rate(for all): {aver_dif2}", flush=True)
print(f"average bit error rate(error case only): {aver_dif_eo}", flush=True)
# print(f"error times: {num_err} out of {times}")
print(f"error times: {num_err} out of {num_ex}", flush=True)
print(f"warning times: {num_war} out of {num_ex}", flush=True)
print(f"average using vt code times: {aver_vt}", flush=True)
print(f"average mismatch percentage in module 1: {aver_m1p}", flush=True)
print(f"average using 2d code times: {aver_2d}", flush=True)
# print("errors are shown below:")
# print(err_list)
print(count_result_segment, flush=True)
print(count_result_sequence, flush=True)
# print(f"wrong lists:{err_list}", flush = True)
print(
    f"substitution position lists: {', '.join(map(str, sub_pos_total_list))}",
    flush=True,
)
print(f"average number of bits transmitted in the third module: {aver_m3b}", flush=True)
print(f"average number of rounds in the third module: {aver_m3r}", flush=True)
print(
    f"number of times the final sequence is incorrect: {final_error_count}", flush=True
)

# print(f"error position lists:{err_pos_list}", flush = True)
for stuff in uns_list:
    uns_x = stuff[0]
    uns_y = stuff[1]
    print(f"x={uns_x}")
    print(f"y={uns_y}")
    print(f"length difference={len(uns_x)-len(uns_y)}")
