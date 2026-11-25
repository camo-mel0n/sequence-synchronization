#!/usr/bin/env python
# coding: utf-8

# In[58]:


import random as rd
import numpy as np
import cvxpy as cvx
import mosek
import math
import sys
from collections import Counter


# In[113]:


import random as rd
import numpy as np
import cvxpy as cvx
import mosek
import math
import sys
from scipy.sparse import csr_matrix, csc_matrix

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
#         print(f"y={y}")
#         print(f"r0={r0}")
        insert_pl = nth_rightmost_1(y, r0)
        new_x = np.insert(y, insert_pl, 0)
        #print('r')
    if syn_diff > sum_y:
        l0 = syn_diff - sum_y - 1
#         print(f"y={y}")
#         print(f"l0={l0}")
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
    
#     print(f"indices_r0 = {indices}")
#     print(f"len_indices = {len(indices)}")
#     print(f"position = {n}")
    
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
#     print(f"indices_l0 = {indices}")
#     print(f"len_indices = {len(indices)}")
#     print(f"position = {n}")
    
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


# In[103]:


xt = np.array([0, 0, 0, 0, 0, 1, 1, 1, 0, 1, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1,
       0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0,
       1, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0,
       0, 0, 1, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 0, 1, 0, 0, 1,
       0, 1, 0, 1, 1, 1, 1, 1, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0,
       1, 1, 1, 0, 1, 1, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0,
       0, 0, 1, 1, 1, 0, 1, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0,
       1, 0, 0, 0, 0, 1, 0, 0, 1, 0, 1, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 0,
       0, 1, 1, 0, 0, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 0, 1, 1,
       1, 0])

yt =  np.array([0, 0, 0, 0, 0, 1, 1, 1, 0, 1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 
       0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 
       1, 0, 1, 1, 1, 0, 0, 0, 1, 1, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 
       0, 0, 1, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 0, 1, 0, 0, 1, 
       0, 1, 0, 1, 1, 1, 1, 1, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 
       1, 1, 1, 0, 1, 1, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0,
       0, 0, 1, 1, 1, 0, 1, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 
       1, 0, 0, 0, 0, 1, 0, 0, 1, 0, 1, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 0, 
       0, 1, 1, 0, 0, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 0, 1, 1,
       1, 0])


# In[117]:


xt = np.array([0, 1, 0, 1, 1, 1, 1, 1, 0, 1, 0, 1, 1, 0, 1, 1, 1, 1, 0, 0, 1, 0,
       0, 1, 1, 0, 0, 0, 0, 1, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 1, 0, 0,
       0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1,
       0, 1, 1, 1, 0, 1, 1, 1, 1, 0, 1, 0, 1, 1, 1, 0, 1, 0, 0, 1, 1, 0,
       1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 1, 0, 1, 1, 0, 1, 1, 1, 0, 0, 0, 0,
       1, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0,
       1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1,
       0, 1, 0, 0, 1, 1, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 0, 1, 1, 1,
       0, 0, 0, 1, 1, 0, 0, 1, 0, 0, 1, 1, 0, 0, 0, 1, 1, 1, 0, 1, 0, 1,
       1, 1])
yt = np.array([0, 1, 0, 1, 1, 1, 1, 1, 0, 1, 0, 1, 1, 0, 1, 1, 1, 1, 0, 1, 0, 0,
       1, 1, 0, 0, 0, 0, 1, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0,
       1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 0,
       1, 1, 1, 0, 1, 1, 1, 1, 0, 1, 0, 1, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1,
       0, 1, 1, 0, 1, 1, 0, 1, 1, 1, 0, 1, 1, 0, 1, 1, 1, 0, 0, 0, 0, 1,
       0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 1, 1, 0, 0, 1, 1,
       0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0,
       0, 1, 1, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0,
       1, 1, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 1, 1, 0, 1, 0, 1, 1, 1])


# In[114]:


xt = np.array([1, 1, 0, 0, 0, 1, 1, 0, 1, 1, 1, 1, 0, 1, 0, 1, 0, 1, 1, 1, 1, 1,
       0, 0, 0, 1, 0, 1, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0, 1,
       1, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 1, 0, 1,
       0, 1, 1, 0, 0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1,
       1, 1, 1, 0, 1, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 0, 1, 1, 0, 0,
       0, 0, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0, 1, 0, 1, 1, 1, 0,
       0, 0, 0, 1, 1, 1, 0, 0, 1, 0, 1, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 1,
       0, 0, 1, 1, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 1, 0, 0, 1,
       1, 0, 1, 1, 0, 0, 1, 1, 1, 0, 1, 0, 1, 0, 1, 1, 0, 0, 1, 0, 0, 1,
       0, 1, 1, 1, 1, 1, 0, 1, 0, 1, 1, 0, 1, 1, 0, 0, 0, 1, 0, 1, 0, 1,
       0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0,
       1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 0,
       0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 1, 1, 1, 1, 1, 0,
       1, 1, 1, 1, 0, 1, 1, 0, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0,
       0, 1, 1, 1, 0, 1, 1, 0, 1, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 1, 1, 0,
       0, 1, 0, 1, 0, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0, 0, 0, 0, 0, 1, 1, 0,
       0, 0, 0, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0,
       0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 1, 0, 0, 0, 0,
       1, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 1, 1,
       1, 0, 0, 1, 0, 0, 1])
yt = np.array([1, 1, 0, 0, 0, 1, 1, 0, 1, 1, 1, 0, 1, 0, 1, 0, 1, 1, 1, 1, 1, 0,
       0, 0, 1, 0, 1, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 1,
       1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 1, 0, 1, 0,
       1, 1, 0, 0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 1,
       1, 1, 0, 1, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 0, 1, 1, 0, 0, 0,
       0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0, 1, 0, 1, 1, 1, 0, 0, 0,
       0, 1, 1, 1, 0, 0, 1, 0, 1, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0,
       1, 1, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1,
       1, 0, 0, 1, 1, 1, 0, 1, 0, 1, 0, 1, 1, 0, 0, 1, 0, 0, 1, 0, 1, 1,
       1, 1, 1, 0, 1, 0, 1, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0,
       0, 0, 0, 0, 0, 0, 1, 1, 0, 1, 0, 0, 1, 0, 0, 1, 0, 1, 1, 0, 0, 1,
       1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0, 1, 0, 1, 0,
       0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 1, 1, 1, 1, 0, 1, 1, 1, 1, 0, 1,
       1, 0, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 1,
       1, 0, 1, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 1, 0, 1,
       0, 0, 1, 0, 1, 1, 0, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 0, 1,
       1, 1, 0, 1, 1, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0,
       1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 1, 1, 1, 1, 0,
       0, 0, 1, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 1, 1, 1, 0, 0, 1, 0, 0, 1])


# In[118]:


total_r = 0
total_b = 0
total_d = 0
wr_num = 0
err_list = []
r_seq = []
r_tr_seq = []
r_s_seq = []
num_vt = 0
num_2d = 0
error_mark = 0 #record the number where an error happens
break_mark = 0 #this indicates that the decoder REALIZES it could not correct deletion and report error
#An error is when the sequence at the decoder is not a deleted version of encoder
tran_mark = 0 # marking the inefficient case where the part is transmitted by syncing
uns_mark = 0 # this mark indicates which parts do not finish in expected rounds
fal_mark = 0 #this mark indicates the cases where the result is not corrected correctly
m1_mism = 0 #this mark records the number of times mismatch happens in module 1


# In[119]:


para_X = [xt]
correcting_Y = [yt]
status_Y = [1]
ending_mark = sum(status_Y) #controlling if the correction process is finished
b_t = 0
rs = [0]#record number of rounds, for the use of deciding when the correction process is forced to stop
c = 3 #coefficient that controls the length of the segment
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
while ending_mark>0:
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
        ld = math.ceil(c*ln)
#             ld = 5
#                 print(f"current delimiter length is {ld}")
        yi = correcting_Y[i]
#             print(f"length difference is {len(xi)-len(yi)}")
        if check_matching(xi, yi)==False:
            error_mark = 1 #indicates that the error case occurs, however, the decoder can NOT realize it is an error
            print("error occurred 1")
            print(f"current1 x :{xi}")
            print(f"current1 y :{yi}")
        if len(xi) <= ld and status_Y[i] > 0:
            #if the length of the segment is really small, send the part to node B directly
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
                print("error occurred 2")
                print(f"current2 x :{xi}")
                print(f"current2 y :{yi}")
#                     print("1")
            if len(xi) == len(yi) or len(xi) == 0:
                # if the length of the segment is exactly the same as the deleted sequence, no corrrection is needed
#                         print("2.1")
                if status_Y[i] >0: # this condition is necessary as otherwise all corrected sequences will be count again
                    status_Y[i] = 0
                    b_t = b_t + 2 #the 2 here is the indicator decoder sends to encoder to tell encoder what to send
#                 print('f1')
#                             print(f"current part needs no correcting, {i}th segment, {r}th round")
#                             print("Current part does not require correcting")
#                         else:
#                             print("Current part is tackled before")
            if len(xi) == len(yi)+1:
#                         print("2.2")
                #if the length of the segment is exactly one bit longer than the deleted ones, correct the deleted code
                #using VT code
#                         print(f"Correcting current part using VT code, {i}th segment, {r}th round")
                ki = len(xi)
                cori = np.arange(ki) + 1
                syn_xi = (cori @ xi)%(ki+1)
                b_upp = math.ceil(np.log2(ki+1))
                if syn_xi == 0:
                    b_syn = 1
                else:
                    b_syn = math.ceil(np.log2(syn_xi))
                b_t = b_t + b_syn + 2
                new_yi = vt_correction_code(yi,syn_xi)
                correcting_Y[i] = new_yi
                status_Y[i] = 0
                r_c[i] = r_c[i] + 1
                num_vt = num_vt + 1
                if np.array_equal(new_yi, xi) == False:
                    print("In the vt correction process, error occurred")
#                         print(f"Current part corrected using VT code, {b_syn+2} bits required")
#                 print('f2')
            if len(xi) == len(yi)+2:
                #use two deletion correction code to correct deletions
#                         print("2.3")
#                         print(f"Correcting current part using 2d code, {i}th segment, {r}th round")
                ki = len(xi)
                fx = gen_fc(xi)
#                         print(f"current xi = {xi}")
#                         print(f"current yi = {yi}")
#                         print(f"fx = {fx}")
                hx = gen_hc(xi)
#                         print(f"hx = {hx}")
                if len(yi)!=0:
#                             print("2.31")
                    new_yi = two_deletion_correction(yi, fx, hx)
#                         print("2.31")
                    b_upp = 2*(math.ceil(np.log2(2*ki))) + math.ceil(2*np.log2(ki)) + math.ceil(3*np.log2(ki)) + math.ceil(np.log2(3))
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
                    new_yi = xi #extreme case where two deletion correction code doesn't work, send the sequence itself
                    b_sync = 2
                b_t = b_t + b_syn + 2
                correcting_Y[i] = new_yi
                if np.array_equal(new_yi, xi) == False and check_matching(xi, yi)==True:
                    print("In the 2d correction process, error occurred")
                    print(f"Length of the part is {len(xi)}")
#                     assert np.array_equal(new_yi, xi)
                status_Y[i] = 0
                r_c[i] = r_c[i] + 1
                num_2d = num_2d + 1
# #                         print(f"Current part corrected using two deletion correction code, {b_syn+2} bits required")
            if len(xi)>len(yi)+2:
#                         print("2.4")
                #if the difference in bits is more than one in a segment, keep dividing
#                         print("Dividing needed")
#                         print(f"Dividing current part, {i}th segment, {r}th round")
                delimi = generate_delimiter(xi, ld, shift_mark=max(0,status_Y[i]-1))
#                     print(delimi)
                delim_pos_y = find_delimiter(yi, delimi, shift_mark=max(0,status_Y[i]-1))
                if delim_pos_y != None:
#                             print("Delimiter found")
                    # the center bits are found, now focus on cutting the sequence
                    b_t = b_t + ld + 3 # +3 because an extra bit is needed indicating if the center bits are found
                    dp = generate_delim_pos(xi,ld,shift_mark=max(0,status_Y[i]-1))
                    xi1 = xi[0:dp]
                    xi2 = xi[min(len(xi),dp+ld):]
#                     print(len(xi1))
#                     print(len(xi2))
                    para_X[i] = xi2
                    para_X.insert(i, delimi)
                    para_X.insert(i, xi1)
                    yi1 = yi[0:delim_pos_y]
                    yi2 = yi[min(len(yi),delim_pos_y+ld):]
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
                    rs[i] = r + 1 #preserves the round when split happened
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
                    if status_Y[i]*ld < len(xi):
                        b_t = b_t + ld + 3
                        status_Y[i] = status_Y[i] + 1
#                                 print(f"Current part needs further dividing, {ld+3} bits sent, corresponding sequence NOT found")
                    elif status_Y[i]*ld <= len(xi) + 2*ld:
                        as_p = 2*(math.floor((len(xi)-ld)/(2*ld))) + 1
                        # this assistant parameter aims at finding the number of delimters that are completely inside the sequence
                        b_t = b_t + math.ceil((len(xi)-as_p*ld)/2) + 3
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
                    rl = math.ceil(len(xi)/ld)+2 + rs[i]
#                 print(rl)
                ri = r + 1 #current round
                if ri>rl and ending_mark>0:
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
    r=r+1
    if break_mark == 0:
        ending_mark = sum(status_Y)
    else:
        ending_mark = 0
        
    print(f"current_X = {para_X}")
    print(f"correcting_Y = {correcting_Y}")
#             print("3")

r_t = r_s + r_f + r_c
r_max = max(r_t)
max_index = np.argmax(r_t)
r_tr_max = r_f[max_index]
r_s_max = r_s[max_index]
if r_max != r and r_max!=0:
    print("There is difference between the two recordings of rounds.")
    print(f"r_max = {r_max}")
    print(f"r={r}")
r_seq.append(r_max)
r_tr_seq.append(r_tr_max)
r_s_seq.append(r_s_max)
total_b = total_b + b_t

#     print(correcting_Y)
corrected_Y = correcting_Y.pop(0)
while len(correcting_Y)>0:
    new_adding_Y = correcting_Y.pop(0)
    corrected_Y = np.concatenate((corrected_Y, new_adding_Y), axis=None)
#         print("original length="+str(len(xt)))
#         print("result length="+str(len(corrected_Y)))
sum_diff = 0
for i in range(len(corrected_Y)):
    if len(corrected_Y) == len(xt):
        sum_diff = sum_diff + max(xt[i]-corrected_Y[i], corrected_Y[i]-xt[i])
    else:
        mil = min(len(corrected_Y), len(xt))
        mal = max(len(corrected_Y), len(xt))
        sum_diff = sum_diff + mal - mil
        if i < mil:
            sum_diff = sum_diff + max(xt[i]-corrected_Y[i], corrected_Y[i]-xt[i])
total_d = total_d + sum_diff
if sum_diff!=0:
    print("error occured")
    print(corrected_Y)
    fal_mark = 1


# In[102]:


vector = [0, 0, 0, 0, 0, 1, 1, 1, 0, 1, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1,
       0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0,
       1, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0,
       0, 0, 1, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 0, 1, 0, 0, 1,
       0, 1, 0, 1, 1, 1, 1, 1, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0,
       1, 1, 1, 0, 1, 1, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0,
       0, 0, 1, 1, 1, 0, 1, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0,
       1, 0, 0, 0, 0, 1, 0, 0, 1, 0, 1, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 0,
       0, 1, 1, 0, 0, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 0, 1, 1,
       1, 0]
indices = np.argwhere(vector == 0).flatten()
print(indices)


# In[90]:


array([0, 0, 0, 0, 0, 1, 1, 1, 0, 1, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1,
       0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0,
       1, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0,
       0, 0, 1, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 0, 1, 0, 0, 1,
       0, 1, 0, 1, 1, 1, 1, 1, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0,
       1, 1, 1, 0, 1, 1, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0,
       0, 0, 1, 1, 1, 0, 1, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0,
       1, 0, 0, 0, 0, 1, 0, 0, 1, 0, 1, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 0,
       0, 1, 1, 0, 0, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 0, 1, 1,
       1, 0]), 
array([0, 0, 0, 0, 0, 1, 1, 1, 0, 1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 
       0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 
       1, 0, 1, 1, 1, 0, 0, 0, 1, 1, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 
       0, 0, 1, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 0, 1, 0, 0, 1, 
       0, 1, 0, 1, 1, 1, 1, 1, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 
       1, 1, 1, 0, 1, 1, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0,
       0, 0, 1, 1, 1, 0, 1, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 
       1, 0, 0, 0, 0, 1, 0, 0, 1, 0, 1, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 0, 
       0, 1, 1, 0, 0, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 0, 1, 1,
       1, 0])


# In[ ]:


array([0, 1, 0, 1, 1, 1, 1, 1, 0, 1, 0, 1, 1, 0, 1, 1, 1, 1, 0, 0, 1, 0,
       0, 1, 1, 0, 0, 0, 0, 1, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 1, 0, 0,
       0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1,
       0, 1, 1, 1, 0, 1, 1, 1, 1, 0, 1, 0, 1, 1, 1, 0, 1, 0, 0, 1, 1, 0,
       1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 1, 0, 1, 1, 0, 1, 1, 1, 0, 0, 0, 0,
       1, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0,
       1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1,
       0, 1, 0, 0, 1, 1, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 0, 1, 1, 1,
       0, 0, 0, 1, 1, 0, 0, 1, 0, 0, 1, 1, 0, 0, 0, 1, 1, 1, 0, 1, 0, 1,
       1, 1]), 
array([0, 1, 0, 1, 1, 1, 1, 1, 0, 1, 0, 1, 1, 0, 1, 1, 1, 1, 0, 1, 0, 0,
       1, 1, 0, 0, 0, 0, 1, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0,
       1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 0,
       1, 1, 1, 0, 1, 1, 1, 1, 0, 1, 0, 1, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1,
       0, 1, 1, 0, 1, 1, 0, 1, 1, 1, 0, 1, 1, 0, 1, 1, 1, 0, 0, 0, 0, 1,
       0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 1, 1, 0, 0, 1, 1,
       0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0,
       0, 1, 1, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0,
       1, 1, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 1, 1, 0, 1, 0, 1, 1, 1])


# In[ ]:


array([1, 1, 0, 0, 0, 1, 1, 0, 1, 1, 1, 1, 0, 1, 0, 1, 0, 1, 1, 1, 1, 1,
       0, 0, 0, 1, 0, 1, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0, 1,
       1, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 1, 0, 1,
       0, 1, 1, 0, 0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1,
       1, 1, 1, 0, 1, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 0, 1, 1, 0, 0,
       0, 0, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0, 1, 0, 1, 1, 1, 0,
       0, 0, 0, 1, 1, 1, 0, 0, 1, 0, 1, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 1,
       0, 0, 1, 1, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 1, 0, 0, 1,
       1, 0, 1, 1, 0, 0, 1, 1, 1, 0, 1, 0, 1, 0, 1, 1, 0, 0, 1, 0, 0, 1,
       0, 1, 1, 1, 1, 1, 0, 1, 0, 1, 1, 0, 1, 1, 0, 0, 0, 1, 0, 1, 0, 1,
       0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0,
       1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 0,
       0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 1, 1, 1, 1, 1, 0,
       1, 1, 1, 1, 0, 1, 1, 0, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0,
       0, 1, 1, 1, 0, 1, 1, 0, 1, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 1, 1, 0,
       0, 1, 0, 1, 0, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0, 0, 0, 0, 0, 1, 1, 0,
       0, 0, 0, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0,
       0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 1, 0, 0, 0, 0,
       1, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 1, 1,
       1, 0, 0, 1, 0, 0, 1]), array([1, 1, 0, 0, 0, 1, 1, 0, 1, 1, 1, 0, 1, 0, 1, 0, 1, 1, 1, 1, 1, 0,
       0, 0, 1, 0, 1, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 1,
       1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 1, 0, 1, 0,
       1, 1, 0, 0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 1,
       1, 1, 0, 1, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 0, 1, 1, 0, 0, 0,
       0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0, 1, 0, 1, 1, 1, 0, 0, 0,
       0, 1, 1, 1, 0, 0, 1, 0, 1, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0,
       1, 1, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1,
       1, 0, 0, 1, 1, 1, 0, 1, 0, 1, 0, 1, 1, 0, 0, 1, 0, 0, 1, 0, 1, 1,
       1, 1, 1, 0, 1, 0, 1, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0,
       0, 0, 0, 0, 0, 0, 1, 1, 0, 1, 0, 0, 1, 0, 0, 1, 0, 1, 1, 0, 0, 1,
       1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0, 1, 0, 1, 0,
       0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 1, 1, 1, 1, 0, 1, 1, 1, 1, 0, 1,
       1, 0, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 1,
       1, 0, 1, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 1, 0, 1,
       0, 0, 1, 0, 1, 1, 0, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 0, 1,
       1, 1, 0, 1, 1, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0,
       1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 1, 1, 1, 1, 0,
       0, 0, 1, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 1, 1, 1, 0, 0, 1, 0, 0, 1])

