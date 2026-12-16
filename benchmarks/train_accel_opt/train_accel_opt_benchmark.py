#!/usr/bin/env python3
# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord
"""C1 | Algorithmic acceleration on Chord v5-Arch v3. CPython 3.10+.

Self-contained derivative of the repository v5-Arch, v5-Opt and v5-MoE
reference kernels. Run with assertions enabled. See --help and report.md.
"""

import argparse
import json
from pathlib import Path


import hashlib
import struct
from fractions import Fraction
from functools import lru_cache
import math
import sys
import random
import multiprocessing as mp
from operator import mul
from collections import Counter
D, H, A, R, HEADS, FF = 16, 8, 2, 4, 2, 32
V, N, B, L, BUCKETS = 24, 64, 1, 4, 4
CHUNK = 16
DENSE = ('dense','denseaux')
INV_HEADS = 1.0/HEADS
INV_D, ALPHA, ATT_SCALE = 1.0/D, 1.0/L, (D//HEADS)**-.5
EXP, LOG, TANH, SQRT = math.exp, math.log, math.tanh, math.sqrt
SCALAR = float
ZERO = 0.0

TILE, BLOCK, NS = 16, 32, 5
COS = math.cos
STEPS, INTERVAL = 192, 16
JOINT = (1.20,1.10,1.03)
LOSS_ONLY = (1.36,1.28,1.22)


SEEDS = ((17,10000),(1001,40000),(2027,70000),(4099,100000),
         (6007,130000),(8191,160000),(15013,250000),(17389,280000))
COPY, WD, SPEED, GMAX = 6.,.01,.4,2.
PHASE = (-.4,0.,.4)
SHIFT = 0.
CODE, SUPPORT = 2,(3,2)
RAMP = .000003
V4 = ('routed',)
ROUTED = V4



from math import atan2 as ATAN, sin as SIN
from itertools import product
from statistics import mean
from typing import NamedTuple

TASKS = ('16flat','16cos','32flat','32cos','24taper','64cos')
CURVES = ('BKFAC','BSHAMP','BPOLAR')
ARMS = ('A','O',*CURVES,'ALS','MTP')
E,TOP,BALANCE = 8,2,.002
SCHEDULE = {16:192,32:192,24:128,64:256}


class Config(NamedTuple):
    method: str = 'O'
    lr: float = .09
    damping: float = 0.
    period: int = 1
    ridge: float = 0.
    als_period: int = 1
    mtp: float = 0.


def configure_task(case):
    global D,H,A,INV_D,BANK_RATES,V,UNDO,SUPPORT,OMEGA,STEPS,PERM
    V = int(case[:2])
    if V==24:
        configure()
    D = 32 if V==64 else 16
    H,A,INV_D = D//2,D//8,1./D
    SUPPORT = (8,2) if D==32 else (3,2)
    STEPS = SCHEDULE[V]
    OMEGA = math.pi/(STEPS-1)
    PERM = UNDO = list(range(V))
    shrink = min(1.,(32/V)**.25)
    BANK_RATES = dict(write=1.5*shrink,read=shrink,head=shrink,proj=.75,inputproj=.8,auxproj=.75)
    for key in BANK_RATES:
        BANK_RATES[key] *= .25

def edges(n,reverse=False,up_only=False):
    """Generate static addresses online without a saved list of edge indices."""
    assert n>=2 and n&(n-1)==0
    levels = n.bit_length()-1
    for down in ((True,False) if reverse else (False,True)):
        if down and up_only:
            continue
        stages = range(levels-int(down))
        for t in (reversed(stages) if down!=reverse else stages):
            j = 1<<t
            dest = range((3 if down else 2)*j-1,n,2*j)
            for i in (reversed(dest) if reverse else dest):
                yield i-j,i,t


class Arena:
    """Tensor payload slots. Each allocation owns its rows; views copy no numbers."""
    def __init__(self):
        self.owned = {}
        self.live = self.peak = 0
        self.at_peak = ''

    def rows(self,n,w):
        return [[ZERO]*w for _ in range(n)]

    def alloc(self, name, n, w):
        q = self.rows(n,w)
        self.owned[id(q)] = (q, n*w, name)
        self.live += n*w
        if self.live > self.peak:
            self.peak = self.live
            self.at_peak = name
        return q

    def free(self, *arrays):
        for x in arrays:
            if x is None:
                continue
            q,size,_ = self.owned.pop(id(x))
            assert x is q and size == sum(map(len,q))
            for row in q:
                row.clear()
            q.clear()
            self.live -= size

    def begin(self, base):
        assert self.live == base
        self.peak = base
        self.at_peak = 'persistent'


@lru_cache(None)
def dotfun(width, start=0):
    # CPython 3.10/11 sum uses left-to-right binary64 accumulation. From
    # 3.12 onward use the unrolled expression to avoid compensated summation.
    if width>=16 and start==0 and sys.version_info[:2]<(3,12):
        return lambda a,b: sum(map(mul,a,b),0.0)
    # Fixed-size Python bytecode for short inner products. Integer sizes only.
    return eval('lambda a,b: 0.0'+''.join(
        f'+a[{i}]*b[{i}]' for i in range(start,start+width)))


@lru_cache(None)
def matmul(width):
    # AB^T on row references. Unpack a few rows into scalar registers.
    # The reduction order and accumulator initialization never change.
    def names(symbol):
        return ','.join(f'{symbol}_{j}' for j in range(width))+','
    def kernel(rows):
        src = 'def gemm(x,w,y):\n it = iter(x)\n'
        src += f' for i in range(0,len(y),{rows}):\n'
        for r in range(rows):
            src += f'  {names("a"+str(r))} = next(it)\n  out{r} = y[i+{r}]\n'
        src += f'  for j,({names("b")}) in enumerate(w):\n'
        for r in range(rows):
            products = ''.join(f'+a{r}_{k}*b_{k}' for k in range(width))
            src += f'   out{r}[j] = 0.0{products}\n'
        env = {}
        exec(src,env)
        return env['gemm']
    block = 4 if width<=32 else 2
    one,many = kernel(1),kernel(block)
    def dispatch(x,w,y):
        (one if len(y)%block else many)(x,w,y)
    return dispatch


def linear(ar,x,w,name):
    y = ar.alloc(name,len(x),len(w))
    matmul(len(w[0]))(x,w,y)
    return y


def norm(ar,x):
    y = ar.alloc('normalized',len(x),D)
    inv = ar.alloc('inverse RMS',1,len(x))
    f = dotfun(D)
    for i,(s,t) in enumerate(zip(x,y)):
        u = 1.0/SQRT(f(s,s)*INV_D+1e-5)
        inv[0][i] = u
        for j,z in enumerate(s):
            t[j] = u*z
    return y,inv


def norm_back(y,inv,dy):
    f = dotfun(D)
    for s,a,t in zip(y,inv[0],dy):
        mu = f(s,t)*INV_D
        for j,z in enumerate(s):
            t[j] = a*(t[j]-z*mu)


def accumulate(x,y):
    for s,t in zip(x,y):
        for j,r in enumerate(t):
            s[j] += r


S, K, U = 1, 2, 4
DECAY_SCALE = .4
BETA = 2.0
RADICES = (4,6)
WIDTH = sum(RADICES)
STRIDE = RADICES[-1]+1


# v4a. A hard product argmax has no useful local derivative. The two
# context scores, even on the forward plan, remain differentiable.
CAP = 0                 # zero means enumerate all live matches
BOOST = 4.0
FLOOR = .01
def configure(size=24,shuffle=3,cap=0):
    global V, RADICES, WIDTH, STRIDE, CAP, LAYOUT
    V,LAYOUT,CAP = size,shuffle,cap
    RADICES = {24:(4,6),512:(8,8,8)}[V]
    WIDTH,STRIDE = sum(RADICES),RADICES[-1]+1
    vocabulary.cache_clear()


def tags(ids,n,i,r,q):
    return ids[i-1],ids[r-2],ids[q-2] if q%n>1 else V


def context(p,f,a,b):
    query,keys = p['contextQ'][f],p['contextK']
    dot = dotfun(U)
    x,y = dot(query,keys[a]),dot(query,keys[b])
    top = max(x,y)
    x,y = EXP(x-top),EXP(y-top)
    inv = 1./(x+y)
    return x*inv,y*inv


def context_back(p,g,f,a,b,delta):
    dq = g['contextQ'][f]
    dk,dl = g['contextK'][a],g['contextK'][b]
    ka,kb = p['contextK'][a],p['contextK'][b]
    for j,q in enumerate(p['contextQ'][f]):
        dq[j] += delta*(ka[j]-kb[j])
        v = delta*q
        dk[j] += v
        dl[j] -= v


def greedy(ar,p,ids,n,slots=K,log=None):
    assert S==1
    m = len(ids)
    hist = ar.alloc('FIFO',V,slots)
    idx = ar.alloc('positions',m,slots)
    w = ar.alloc('weights',m,slots)
    for i,token in enumerate(ids):
        t = i%n
        if not t:
            for row in hist:
                for j in range(slots):
                    row[j] = -1
        if t>=2:
            h = hist[ids[i-2]]
            if slots==2:
                h[1] = h[0]
            h[0] = i-1
        a = p['address'][token]
        win = off = 0
        for radix in RADICES:
            top = max(range(off,off+radix),key=a.__getitem__)
            win = win*radix+(top-off)
            off += radix
        if log is not None:
            log.append(win)
        idx[i][:] = hist[win]
        if idx[i][0]>=0:
            if slots==2 and idx[i][1]>=0:
                w[i][0],w[i][1] = context(p,*tags(ids,n,i,*idx[i]))
            else:
                w[i][0] = 1.
    ar.free(hist)
    dw = ar.alloc('slot adjoints',m,slots)
    return idx,w,None,dw


def greedy_back(p,g,ids,n,plan):
    for i,(src,w,dw) in enumerate(zip(plan[0],plan[1],plan[3])):
        if src[1]>=0:
            delta = w[0]*w[1]*(dw[0]-dw[1])
            context_back(p,g,*tags(ids,n,i,*src),delta)


class IndexWord(int):
    """Audit integer calculations on linked nodes separately from FP."""
    def __add__(self,x): return Count.index(int(self)+int(x))
    __radd__ = __add__
    def __sub__(self,x): return Count.index(int(self)-int(x))
    def __mul__(self,x): return Count.index(int(self)*int(x))
    def __xor__(self,x): return Count.index(int(self)^int(x))
    def __floordiv__(self,x): return Count.index(int(self)//int(x))
    def __mod__(self,x): return Count.index(int(self)%int(x))


class IndexRow:
    # Reference-only audit view. All payload resides in the Arena.
    def __init__(self,row):
        self.row = row

    def __getitem__(self,key):
        Count.loads += 1
        return self.row[key]

    def __setitem__(self,key,value):
        Count.stores += 1
        self.row[key] = value


class Live:
    """Two alternating nodes per cell. Lists for values are newest first."""
    def __init__(self,ar):
        # Use flat rows for the three two-node arrays (no copied payload).
        self.store = ar.alloc('value heads,cell tops',2,V)
        self.links = ar.alloc('positions,prev,next',3,2*V)
        self.head,self.top = self.store
        self.pos,self.prev,self.next = self.links
        self.audit = SCALAR is Count
        if self.audit:
            self.head,self.top = map(IndexRow,self.store)
            self.pos,self.prev,self.next = map(IndexRow,self.links)

    def reset(self):
        for cell in range(V):
            self.head[cell] = -1
            base = IndexWord(cell)*2 if self.audit else cell*2
            self.top[cell] = base
            self.pos[base] = self.pos[base+1] = -1

    def push(self,ids,r):
        cell,val = ids[r-1],ids[r]
        e = self.top[cell]^1
        self.top[cell] = e
        old = self.pos[e]
        if old>=0:
            a,b = self.prev[e],self.next[e]
            if a>=0:
                self.next[a] = b
            else:
                self.head[ids[old]] = b
            if b>=0:
                self.prev[b] = a
        h = self.head[val]
        self.prev[e],self.next[e],self.pos[e] = -1,h,r
        if h>=0:
            self.prev[h] = e
        self.head[val] = e

    def candidates(self,val,cap):
        e = self.head[val]
        if self.audit:
            cap = IndexWord(cap)
        while e>=0:
            cell = e//2
            top = self.top[cell]
            r,q = self.pos[top],self.pos[top^1]
            yield cell,r,q,int(e!=top)
            e = self.next[e]
            cap -= 1
            if not cap:
                break

    def close(self,ar):
        ar.free(self.links,self.store)


def sparse_copy(ar,p,g,ids,labels,n,loss,cap=0,check=None):
    """Replay IDs after the head. Two passes with constant candidate scratch."""
    bank = Live(ar)
    scratch = ar.alloc('digit softmax',1,WIDTH)
    d = scratch[0]
    scale = SCALAR(.3)/len(ids)
    for i,(tok,label) in enumerate(zip(ids,labels)):
        t = i%n
        if t==0:
            bank.reset()
        if t>=2:
            bank.push(ids,i-1)
        a = p['address'][tok]
        off = 0
        for radix in RADICES:
            stop = off+radix
            top = max(a[j] for j in range(off,stop))
            total = ZERO
            for j in range(off,stop):
                v = EXP(BETA*(a[j]-top))
                d[j] = v
                total += v
            inv = 1./total
            for j in range(off,stop):
                d[j] *= inv
            off = stop
        def events():
            for cell,r,q,slot in bank.candidates(label,cap):
                v = cell
                off = WIDTH
                mass = SCALAR(1.)
                for radix in reversed(RADICES):
                    off -= radix
                    mass *= d[off+v%radix]
                    v //= radix
                if q>=0:
                    keys = tags(ids,n,i,r,q)
                    w = context(p,*keys)
                    mass *= w[slot]
                else:
                    keys = w = None
                yield cell,mass,keys,w,slot
        prob = ZERO
        for _,mass,_,_,_ in events():
            prob += mass
        den = FLOOR+prob
        loss -= scale*LOG(den)
        if g is not None:
            da = g['address'][tok]
            alpha = -scale/den
            center = BETA*alpha*prob
            for j in range(WIDTH):
                da[j] -= center*d[j]
            for cell,mass,keys,w,s in events():
                t_mass = alpha*mass
                delta = BETA*t_mass
                off = WIDTH
                for radix in reversed(RADICES):
                    off -= radix
                    da[off+cell%radix] += delta
                    cell //= radix
                if keys is not None:
                    v = t_mass*w[1-s]
                    context_back(p,g,*keys,-v if s else v)
        if check is not None:
            check(i,bank,prob,g)
    bank.close(ar)
    ar.free(scratch)
    return loss


def plan(ar,ids,n):
    # Read before installing the current token. Only strictly past successors.
    m = len(ids)
    last = ar.alloc('last occurrence',1,V)
    pi = ar.alloc('successor indices',1,m)
    for i in range(m):
        if i%n == 0:
            for j in range(V):
                last[0][j] = -2
        tok = ids[i]
        r = last[0][tok]
        pi[0][i] = r+1 if r>=0 and r+1<i else -1
        last[0][tok] = i
    ar.free(last)
    return pi


def sigmoid(t):
    return 1.0/(1.0+EXP(-t))



@lru_cache(None)
def leg_ops(blocks,h=H):
    # Symbolically unroll only the fixed-size block GEMVs and their VJPs.
    width = h//blocks
    f = 'def f(x,w,y):\n'
    b = 'def b(x,w,dy,dw,dx):\n'
    for i in range(blocks):
        for j in range(width):
            out,idx = j*blocks+i,i*width+j
            f += f' y[{out}] = 0.0'
            for k in range(width):
                src = i*width+k
                f += f'+x[{src}]*w[{idx}][{k}]'
                b += f' dw[{idx}][{k}] += x[{src}]*dy[{out}]\n'
            f += '\n'
        # Keep the same left-to-right additions, store each dx scalar once.
        for k in range(width):
            src = i*width+k
            b += f' dx[{src}] = dx[{src}]'
            for j in range(width):
                b += f'+w[{i*width+j}][{k}]*dy[{j*blocks+i}]'
            b += '\n'
    env = {}
    exec(f+b,env)
    return env['f'],env['b']



def endpoint_vjp(ar,dx,seq,wa,wb,powers,cp,length):
    """Save cotangents just before the global up-sweep on block ends.
    F is linear for fixed IDs. Its input VJP needs no primal tile."""
    s = H//2
    temp = ar.alloc('suffix scan',length,s)
    aux = ar.alloc('transposed legs',2,H)
    dy,dt = aux
    for block in reversed(range(len(cp))):
        # Shift the window one position left. Each boundary, and all its
        # outgoing short down edges, now belong to exactly one window.
        start = seq+(block+1)*length-1
        size = 1 if block==len(cp)-1 else length
        for u in range(size):
            row = dx[start+u]
            for j in range(H):
                dy[j] = row[j]*ALPHA
            for t in range(H):
                a = ZERO
                for j in range(A):
                    a += wb[t//A*A+j][t%A]*dy[j*R+t//A]
                dt[t] = a
            for t in range(s):
                a = ZERO
                for j in range(R):
                    a += wa[t//R*R+j][t%R]*dt[j*A+t//R]
                temp[u][t] = a
        stride = 1
        while stride<size:
            for src in range(0,size,2*stride):
                for j,c in enumerate(powers[stride.bit_length()-1]):
                    temp[src][j] += c*temp[src+stride][j]
            stride *= 2
        cp[block][:] = temp[0]
    ar.free(aux,temp)
    q = length.bit_length()-1
    for a,b,t in edges(len(cp),True):
        for j,c in enumerate(powers[q+t]):
            cp[a][j] += c*cp[b][j]




def route_vjp(x,dx,row,a,s):
    da = ZERO
    for j in range(s,H):
        da += x[H+j]*row[j]
        dx[H+j] += a*row[j]
    return da

def first(ar,x,dx,p,g,z,ids,pi,n,increments):
    routed = isinstance(pi,tuple)

    if increments is not None:
        changes = []
        increments.append((z,changes))
    s = H//2
    length = min(BLOCK,n)
    blocks = n//length
    q,levels = length.bit_length()-1,blocks.bit_length()-1
    assert 2**(q+levels)==n and length>=2
    tag = z[:-1]
    theta,gain = p[tag+'scan']
    if not routed:
        read,write = p[tag+'gate']
    coeff = ar.alloc('bounded gains',1,s)
    lam = coeff[0]
    if dx is not None:
        dtheta,dgain = g[tag+'scan']
        if not routed:
            dr,dw = g[tag+'gate']
    powers = ar.alloc('dyadic powers',q+levels,s)
    for j,t in enumerate(theta):
        logit = SPEED*t
        rho = powers[0][j] = sigmoid(logit+SHIFT)
        lam[j] = GMAX*(1.-rho)*TANH(gain[j])
        for r in range(1,len(powers)):
            a = powers[r-1][j]
            powers[r][j] = a*a
    f,fb = leg_ops(A,H)
    k,kb = leg_ops(R,H)
    wa,wb = p[z+'a'],p[z+'b']
    cp = ar.alloc('endpoints',blocks,s)
    stack = ar.alloc('unfinished up edges',levels,s)
    for seq in range(0,len(x),n):
        if dx is not None and blocks>1:
            endpoint_vjp(ar,dx,seq,wa,wb,powers,cp,length)
        for number in range(1,blocks+1):
            start = seq+(number-1)*length
            buf = ar.alloc('local mixer',length,H)
            gates = None if routed else ar.alloc('local gates',1,length)
            for t,row in enumerate(buf):
                i = start+t
                for j,a in enumerate(lam):
                    row[j] = a*x[i][H+j]
                if routed:
                    for r,a in zip(pi[0][i],pi[1][i]):
                        if r>=0:
                            for j in range(s,H):
                                row[j] += a*x[r][H+j]
                else:
                    r = pi[0][i]
                    if r>=0:
                        a = gates[0][t] = sigmoid(read[ids[i]]+write[ids[r]])
                        for j in range(s,H):
                            row[j] = a*x[r][H+j]
            # All local up edges. Complete the last row online, storing
            # its unprefixed summary for a later up edge at exactly one level.
            for a,b,t in edges(length,up_only=True):
                for j,c in enumerate(powers[t]):
                    buf[b][j] += c*buf[a][j]
            level = (number & -number).bit_length()-1
            for t in range(level):
                for j,c in enumerate(powers[q+t]):
                    buf[-1][j] += c*stack[t][j]
            if level<levels:
                for j in range(s):
                    stack[level][j] = buf[-1][j]
            if number!=1<<level:
                prev = cp[number-(1<<level)-1]
                for j,c in enumerate(powers[q+level]):
                    buf[-1][j] += c*prev[j]
            # Short down edges. A source at -1 is the preceding prefix.
            for t in reversed(range(q)):
                stride = 1<<t
                for a in range(-1 if number>1 else 2*stride-1,length-stride,2*stride):
                    u = cp[number-2] if a<0 else buf[a]
                    for j,c in enumerate(powers[t]):
                        buf[a+stride][j] += c*u[j]
            for lo in range(0,length,TILE):
                size = min(TILE,length-lo)
                mid = ar.alloc('first leg',size,H)
                y = ar.alloc('second leg',size,H)
                for t in range(size):
                    i = start+lo+t
                    f(buf[lo+t],wa,mid[t])
                    k(mid[t],wb,y[t])
                    for j,v in enumerate(y[t]):
                        inc = v*ALPHA
                        if dx is None:
                            x[i][j] += inc
                        else:
                            x[i][j] -= inc
                            y[t][j] = dx[i][j]*ALPHA
                        if increments is not None:
                            changes.append((inc,math.ulp(x[i][j])))
                if dx is None:
                    ar.free(mid,y)
                    continue
                dt = ar.alloc('leg adjoint',size,H)
                for a,b,c in zip(mid,y,dt):
                    kb(a,wb,b,g[z+'b'],c)
                if ar.stats:
                    record(ar,z+'b',mid,y)
                    record(ar,z+'a',buf[lo:lo+size],dt)
                ar.free(mid,y)
                ds = ar.alloc('local mixer adjoint',size,H)
                for t,row in enumerate(ds,lo):
                    fb(buf[t],wa,dt[t-lo],g[z+'a'],row)
                    i = start+t
                    if routed:
                        for slot,r in enumerate(pi[0][i]):
                            if r>=0:
                                pi[3][i][slot] += route_vjp(x[r],dx[r],row,pi[1][i][slot],s)
                    else:
                        r = pi[0][i]
                        if r>=0:
                            a = gates[0][t]
                            da = route_vjp(x[r],dx[r],row,a,s)
                            da *= a*(1.0-a)
                            dr[ids[i]] += da
                            dw[ids[r]] += da
                    for j in range(s):
                        buf[t][s+j] = row[j]
                ar.free(dt,ds)
            end = cp[number-1]
            if dx is not None:
                if blocks>1:
                    for j in range(s):
                        buf[-1][s+j] = end[j]
                # The external-source adjoints are already in the checkpoints.
                for a,b,t in edges(length,True):
                    for j,c in enumerate(powers[t]):
                        buf[a][s+j] += c*buf[b][s+j]
                for t,row in enumerate(buf):
                    i = start+t
                    prev = buf[t-1] if t else cp[number-2]
                    for j in range(s):
                        adj = row[s+j]
                        v = x[i][H+j]
                        dx[i][H+j] += lam[j]*adj
                        dgain[j] += adj*v
                        if i>seq:
                            dtheta[j] += adj*prev[j]
            # The endpoint adjoint is dead. Its slots become a prefix.
            for j in range(s):
                end[j] = buf[-1][j]
            ar.free(buf,gates)
    if dx is not None:
        for j,r in enumerate(powers[0]):
            a = TANH(gain[j])
            dtheta[j] -= dgain[j]*GMAX*a
            dgain[j] *= GMAX*(1.-r)*(1.-a*a)
            dtheta[j] *= SPEED
            dtheta[j] *= r*(1.0-r)
    ar.free(cp,stack,powers,coeff)




def sparse_shape(d,v,name):
    assert d in (16,32) and name=='v5'
    return SUPPORT

def ports(tok,inp,name):
    # In the hybrid, common write lanes drive the scan. Reads use the other half.
    g,f = sparse_shape(D,V,name)
    right = inp
    if name=='v5' and inp:
        yield from range(H,H+g)
        for j in range(f):
            t = (tok+j)%(D-g)
            yield t if t<H else t+g
        return
    yield from (range(D-g,D) if right else range(g))
    off = 0 if right else g
    for j in range(f):
        yield off+(tok+j)%(D-g)




@lru_cache(None)
def classifier(d,v,common,tail):
    # Fixed common ports and cyclic tails. Transpose only references.
    front,back = 'def f(y,out,p):\n','def b(y,out,p,g,dy):\n'
    for j in range(v):
        ix = list(range(common))+[common+(j+t)%(d-common) for t in range(tail)]
        front += f' w = p[{j}]\n for x,z in zip(y,out):\n  z[{j}] = 0.0'
        back += f' w,u = p[{j}],g[{j}]\n for x,z,a in zip(y,out,dy):\n  b = z[{j}]\n'
        for t,i in enumerate(ix):
            front += f'+x[{i}]*w[{t}]'
            back += f'  u[{t}] += x[{i}]*b\n  a[{i}] += w[{t}]*b\n'
        front += '\n'
    env = {}
    exec(front+back,env)
    return env['f'],env['b']

def proj_back(x,w,dw,dy,dx):
    dot = dotfun(len(w))
    for j,col in enumerate(zip(*w)):
        for a,b in zip(dx,dy):
            a[j] = dot(col,b)
    dot = dotfun(len(x))
    columns = tuple(zip(*x))  # references only, reused by all output rows
    for t,row in zip(zip(*dy),dw):
        for j,col in enumerate(columns):
            row[j] += dot(col,t)


def head(ar,x,p,g,labels,n,metrics,legacy,name,ids,pi,watch):
    m = len(x)
    w = p.get('head')
    scale = SCALAR(1.0)/m
    dx = ar.alloc('d hidden',m,D) if g is not None else None
    dot = dotfun(len(w[0])) if w else None
    loss = ZERO
    if legacy:
        full,inv = norm(ar,x)
    for start in range(0,m,CHUNK):
        end = min(start+CHUNK,m)
        cnt = end-start
        if legacy:
            y = full[start:end]
        else:
            y,inv = norm(ar,x[start:end])
        z = linear(ar,y,p['proj'],'head features') if 'proj' in p else y
        chunk = ar.alloc('vocabulary chunk',cnt,V)
        if 'read' in p:
            classifier(D,V,*SUPPORT)[0](y,chunk,p['read'])
        if watch is not None:
            watch['norm'].extend(row.copy() for row in y)
        for i,row in enumerate(chunk):
            if w:
                for j,col in enumerate(w):
                    if 'read' in p:
                        row[j] += dot(z[i],col)
                    else:
                        row[j] = dot(z[i],col)
            t = start+i
            if watch is not None:
                watch['base'].append(row.copy())
            if 'boost' in p:
                if isinstance(pi,tuple):
                    two = int(pi[0][t][1]>=0)
                    gain = BOOST*p['boost'][ids[t]][two]
                    for r,a in zip(pi[0][t],pi[1][t]):
                        if r>=0:
                            row[ids[r]] += gain*a
                elif pi[0][t]>=0:
                    row[ids[pi[0][t]]] += COPY*p['boost'][ids[t]][0]
            if watch is not None:
                watch['logits'].append(row.copy())
            tok = labels[start+i]
            top = max(row)
            hit = row.index(top)==tok
            gap = top-row[tok]
            total = ZERO
            for j,a in enumerate(row):
                row[j] = EXP(a-top)
                total += row[j]
            err = LOG(total)+gap
            loss += err
            if metrics is not None:
                metrics.observe((start+i)%n,err,hit,tok)
            if dx is not None:
                recip = 1.0/total
                for j in range(V):
                    row[j] = (row[j]*recip-int(j==tok))*scale
                if 'boost' in p:
                    dg = g['boost'][ids[t]]
                    if isinstance(pi,tuple):
                        for j,r in enumerate(pi[0][t]):
                            if r>=0:
                                dz0 = row[ids[r]]
                                dg[two] += BOOST*dz0*pi[1][t][j]
                                pi[3][t][j] += gain*dz0
                    elif pi[0][t]>=0:
                        dg[0] += COPY*row[ids[pi[0][t]]]
        if dx is not None:
            dy = dx[start:end]
            if w:
                dz = ar.alloc('feature adjoint',cnt,len(w[0])) if z is not y else dy
                proj_back(z,w,g['head'],chunk,dz)
                if z is not y:
                    proj_back(y,p['proj'],g['proj'],dz,dy)
                    ar.free(dz)
            if 'read' in p:
                classifier(D,V,*SUPPORT)[1](y,chunk,p['read'],g['read'],dy)
            if not legacy:
                norm_back(y,inv,dy)
        if z is not y:
            ar.free(z)
        ar.free(chunk)
        if not legacy:
            ar.free(y,inv)
    if legacy:
        if dx is not None:
            norm_back(full,inv,dx)
        ar.free(full,inv)
    return loss*scale,dx




def future(ar,x,p,g,labels,dx,weight):
    # Inputs 0..n-2, targets 2..n. Only called on single training sequences.
    n = len(x)-1
    scale = SCALAR(weight)/n
    loss = ZERO
    for off in range(0,n,CHUNK):
        size = min(n-off,CHUNK)
        y,inv = norm(ar,x[off:off+size])
        z = linear(ar,y,p['auxproj'],'future code')
        logits = linear(ar,z,p['head'],'future logits')
        for i,row in enumerate(logits):
            label = labels[off+i+1]
            peak = max(row)
            gap = peak-row[label]
            total = ZERO
            for j,a in enumerate(row):
                row[j] = EXP(a-peak)
                total += row[j]
            loss += LOG(total)+gap
            if g is not None:
                recip = 1./total
                for j,a in enumerate(row):
                    row[j] = (a*recip-int(j==label))*scale
        if g is not None:
            dz = ar.alloc('future dz',size,CODE)
            dy = ar.alloc('future dy',size,D)
            proj_back(z,p['head'],g['head'],logits,dz)
            proj_back(y,p['auxproj'],g['auxproj'],dz,dy)
            norm_back(y,inv,dy)
            accumulate(dx[off:off+size],dy)
            ar.free(dz,dy)
        ar.free(logits,z,y,inv)
    return loss*scale

def isleg(name):
    return name[-1] in 'ab' and name[0].isdigit()


def compressed(name):
    return isleg(name) or name in ('write','read','head','inputproj','proj','auxproj')



# Role factors (effective rates before division by four).
DAMP = .005
LEG_RATES = (.65,1.75,.55)
CTRL_RATES = dict(address=.85,contextQ=1.5,contextK=1.5,boost=1.6)
GATE_RATE, COPY_RATE, SCAN_RATE = 4.,2.,1.


LEG_SCALES = tuple(s/4 for s in LEG_RATES)
FACTORS = {s:s/4 for s in (*CTRL_RATES.values(),GATE_RATE,COPY_RATE,SCAN_RATE)}


def grouped_update(w,grad,state,b1,c,lr,decay,second=False,leg=None):
    m,var = state
    k = len(w[0])
    scale = c/k
    for i in range(len(w)):
        start = i-i%k
        if leg:
            lane = (i%k)*(H//k) if second else i
            eta = lr[2 if leg=='G' else int(lane>=H//2)]
        else:
            eta = lr
        v = .999*var[0][i]
        for t in range(k):
            y,j = (start+t,i%k) if second else (i,t)
            a = grad[y][j]
            v += a*a
            m[y][j] = .9*m[y][j]+a
        var[0][i] = v
        denom = SQRT(scale*v)+1e-8
        mul0 = eta/denom
        for t in range(k):
            y,j = (start+t,i%k) if second else (i,t)
            w[y][j] = decay*w[y][j]-mul0*(b1*m[y][j]+grad[y][j])


def path_update(p,g,state,lr,t,opt):
    b1 = .3/(1.-SCALAR(.9)**t)
    b2 = .001/(1.-SCALAR(.999)**t)
    damp = b2+(0. if opt=='undamped' else DAMP+SCALAR(t)*t*RAMP)
    decay = 1.-lr*WD
    rates = tuple(lr*s for s in LEG_SCALES)
    for name,w in p.items():
        if isleg(name):
            grouped_update(w,g[name],state[name],b1,damp,rates,decay,
                           name.endswith('b'),
                           name[1])
        elif name in BANK_RATES:
            grouped_update(w,g[name],state[name],b1,damp,lr*BANK_RATES[name],decay)
        else:
            m,v = state[name]
            controller = name in CTRL_RATES and 'address' in p
            c = b2 if controller and opt!='damped' else damp
            factor = (CTRL_RATES[name] if controller else COPY_RATE if name=='boost'
                      else GATE_RATE if name.endswith('gate') else SCAN_RATE)
            eta = lr*FACTORS[factor]
            for row,d,x,y in zip(w,g[name],m,v):
                for j,a in enumerate(d):
                    x[j] = .9*x[j]+a
                    y[j] = .999*y[j]+a*a
                    z = (b1*x[j]+a)/(SQRT(c*y[j])+1e-8)
                    row[j] = decay*row[j]-eta*z



def adam(p,g,state,lr,step):
    bc1 = 1.0/(1.0-SCALAR(.9)**step)
    bc2 = 1.0/(1.0-SCALAR(.999)**step)
    decay = 1.0-lr*.01
    for name,w in p.items():
        grad = g[name]
        rate = lr
        m,v = state[name]
        for du,x,y in zip(grad,m,v):
            for j,t in enumerate(du):
                x[j] = .9*x[j]+.1*t
                y[j] = .999*y[j]+.001*t*t
                du[j] = (bc1*x[j])/(SQRT(bc2*y[j])+1e-8)
        for row,du in zip(w,grad):
            for j,t in enumerate(du):
                row[j] = decay*row[j]-rate*t


def capture(trace,x):
    if trace is not None:
        trace.append([row.copy() for row in x])


def embed(x,p,ids,probe,n,name):
    if probe:
        for i,row in enumerate(x):
            row[(i//n)%D] = float((i//n)//D==i%n)
        return
    if 'proj' in p:
        dot = dotfun(len(p['head'][0]))
        for j,col in enumerate(zip(*p['inputproj'])):
            for i,row in enumerate(x):
                row[j] = dot(p['head'][ids[i]],col)
    if 'write' in p:
        for row,tok in zip(x,ids):
            for j,a in zip(ports(tok,True,name),p['write'][tok]):
                if 'proj' in p:
                    row[j] += a
                else:
                    row[j] = a
    elif 'embedding' in p:
        for row,tok in zip(x,ids):
            row[:] = p['embedding'][tok]


def embed_back(dx,p,g,ids,name):
    if 'write' in p:
        for row,tok in zip(dx,ids):
            for t,j in enumerate(ports(tok,True,name)):
                g['write'][tok][t] += row[j]
    if 'embedding' in p:
        for i,row in enumerate(dx):
            d = g['embedding'][ids[i]]
            for j,a in enumerate(row):
                d[j] += a
    if 'proj' in p:
        dot = dotfun(D)
        for tok,row in zip(ids,dx):
            for j,t in enumerate(p['inputproj']):
                g['head'][tok][j] += dot(t,row)
                a = p['head'][tok][j]
                for k,v in enumerate(row):
                    g['inputproj'][j][k] += a*v



def gradients(ar,p):
    return {k:ar.alloc('gradient',len(w),len(w[0])) for k,w in p.items()}



def data(seed,batch,n=N):
    return [tuple(PERM[t] for t in seq) for seq in canonical(seed,batch,n)]


def canonical(seed,batch,n=N):
    if V==16:
        return original_data(seed,batch,n)
    assert V==32
    rng = random.Random(seed)
    samples = []
    for _ in range(batch):
        keys = list(range(8))
        rng.shuffle(keys)
        memory = dict(zip(keys,rng.choices(range(8,20),
                         weights=[i**-1.15 for i in range(1,13)],k=8)))
        seq = []
        for key in keys:
            seq.extend((key,memory[key]))
        theme = rng.randrange(4)
        while len(seq)<n-15:
            seq.append(20+theme)
            length = rng.choice((1,2,2,2,4,7))
            seq.extend(rng.choices(range(24,31),
                       weights=[i**-1.6 for i in range(1,8)],k=length))
            seq.append(31)
            if rng.random()<.11:
                theme = rng.randrange(4)
            elif length==4:
                theme = (theme+1)%4
        del seq[n-15:]
        rng.shuffle(keys)
        for key in keys:
            seq.extend((key,memory[key]))
        assert len(seq)==n+1
        samples.append(tuple(seq))
    return samples


# The data generator and evaluator are the only code that knows the grammar.
def original_data(seed,batch,n=N):
    rng = random.Random(seed)
    samples = []
    for _ in range(batch):
        keys = list(range(8))
        rng.shuffle(keys)
        memory = {key:rng.randrange(8,12) for key in keys}
        seq = []
        for key in keys:
            seq.extend((key,memory[key]))
        theme = rng.randrange(2)
        while len(seq)<n-15:
            seq.append(12+theme)
            seq.extend([15]*rng.choice((1,2,2,2,4,7)))
            seq.append(14)
            if rng.random()<.11:
                theme = 1-theme
        del seq[n-15:]
        rng.shuffle(keys)
        for key in keys:
            seq.extend((key,memory[key]))
        assert len(seq)==n+1
        samples.append(tuple(seq))
    return samples


class Metrics:
    def __init__(self,n):
        self.n = n
        self.correct = [0]*4
        self.ce = [0.]*4
        self.num = [0]*4

    def observe(self,t,loss,correct,tok):
        i = 0 if t>=self.n-16 and t%2 else (1 if 16<=t<self.n-16 else 2)
        if i==1 and UNDO[tok] in ((12,13) if V==16 else range(20,24) if V==32 else range(24,28)):
            self.correct[3] += int(correct)
            self.ce[3] += loss
            self.num[3] += 1
        self.correct[i] += int(correct)
        self.ce[i] += loss
        self.num[i] += 1

    def result(self,loss):
        return (loss,*(x/y for x,y in zip(self.correct,self.num)),
                *(x/y for x,y in zip(self.ce,self.num)))


@lru_cache(None)
def vocabulary():
    # First integer shuffle seed meeting the pre-specified digit coverage.
    ids = list(range(V))
    random.Random(LAYOUT).shuffle(ids)
    return tuple(ids)


def decode(seq):
    ids = vocabulary()
    return tuple(ids.index(x) for x in seq)


LAYOUT = 3
MAPPING = (3,5,1,4,0,2)
def semantic(seed,batch=1,n=N):
    rng = random.Random(seed)
    samples = []
    for _ in range(batch):
        records = [(i,) for i in range(6)] + [(c,k) for k in (12,13) for c in (14,15)]
        rng.shuffle(records)
        seq = []
        mem = {}
        for key in records:
            seq.extend(key)
            mem[key] = rng.randrange(16,20)
            seq.append(mem[key])
        if V>24:
            # A fresh random ordering of background IDs before a common token.
            fillers = list(range(24,V))
            rng.shuffle(fillers)
            for token in fillers[:(n-41)//2]:
                seq.extend((token,23))
        theme = rng.randrange(2)
        while len(seq)<n-17:
            seq.append(20+theme)
            seq.extend([23]*rng.choice((1,2,2,2,4,7)))
            seq.append(22)
            if rng.random()<.11:
                theme = 1-theme
        del seq[n-17:]
        queries = [(i,) for i in range(6)]+[(rng.choice((14,15)),k) for k in (12,13)]
        rng.shuffle(queries)
        for key in queries:
            seq.extend((6+MAPPING[key[0]],) if len(key)==1 else key)
            seq.append(mem[key])
        assert len(seq)==n+1
        enc = vocabulary()
        samples.append(tuple(enc[t] for t in seq))
    return samples


class AliasMetrics:
    def __init__(self,batch):
        self.rows = [[0,0,0.] for _ in range(6)]
        self.index = 0
        self.batch = [decode(seq) for seq in batch]
        self.enc = vocabulary()
    def observe(self,t,loss,correct,tok):
        seq = self.batch[self.index//(len(self.batch[0])-1)]
        self.index += 1
        tok = self.enc.index(tok)
        def add(j):
            r = self.rows[j]
            r[0] += 1
            r[1] += correct
            r[2] += loss
        if t>=len(seq)-18 and 16<=tok<20:
            if seq[t]<12:
                add(0)
            else:
                add(1)
                last = max(i for i in range(24) if seq[i]==seq[t])
                if seq[last-1]!=seq[t-1] and seq[last+1]!=tok:
                    add(2)
        if 24<=t+1<len(seq)-18:
            add(3)
            if tok in (20,21):
                add(4)
        if not (t>=len(seq)-18 and 16<=tok<20):
            add(5)
    def result(self,loss):
        assert self.index==sum(len(seq)-1 for seq in self.batch)
        assert self.rows[0][0]==6*len(self.batch) and self.rows[1][0]==2*len(self.batch)
        means = [r[k]/r[0] if r[0] else -1. for k in (1,2) for r in self.rows]
        return (loss,*means,self.rows[2][0])


def volume(batch,kind,p,step):
    """Independent count from prefix multiplicities. No numeric learner buffers."""
    active = double = 0
    candidates = pairs = evicted = behind = linked = 0
    for seq in batch:
        hist = {}
        for i,t in enumerate(seq[:-1]):
            if i>=2:
                old = hist.get(seq[i-2],())
                if kind in V4:
                    evicted += len(old)==2
                    if len(old)==2:
                        behind += any(j<old[1] and seq[j]==seq[old[1]] for a in hist.values() for j in a)
                    hist[seq[i-2]] = (i-1,)+old[:1]
                    linked += any(j!=i-1 and seq[j]==seq[i-1] for a in hist.values() for j in a)
                else:
                    hist[seq[i-2]] = (seq[i-1],)+old[:1]
            row = p['address'][t]
            win = start = 0
            for r in RADICES:
                sub = row[start:start+r]
                win = win*r+sub.index(max(sub))
                start += r
            if kind in V4:
                matches_y = sorted((j,len(a)==2) for a in hist.values() for j in a if seq[j]==seq[i+1])
                for j,doubled in matches_y[-CAP:]:
                    candidates += 1
                    pairs += doubled
                active += win in hist
                double += len(hist.get(win,()))==2
                continue
    return active,double,candidates,pairs,evicted,behind,linked


class Count(float):
    ops = integers = loads = stores = 0

    @classmethod
    def index(cls,x):
        cls.integers += 1
        return IndexWord(x)

    @classmethod
    def op(cls,x):
        cls.ops += 1
        return cls(x)

    def __add__(self,x):
        Count.ops += 1
        return Count(float.__add__(self,x))
    def __mul__(self,x):
        Count.ops += 1
        return Count(float.__mul__(self,x))
    def __sub__(self,x): return Count.op(float(self)-float(x))
    def __rsub__(self,x): return Count.op(float(x)-float(self))
    def __truediv__(self,x): return Count.op(float(self)/float(x))
    def __rtruediv__(self,x): return Count.op(float(x)/float(self))
    def __pow__(self,x): return Count.op(float(self)**x)
    def __neg__(self): return Count(-float(self))
    __radd__ = __add__
    __rmul__ = __mul__


def matches(batch):
    count = 0
    for seq in batch:
        last = {}
        for i,c in enumerate(seq[:-1]):
            count += int(c in last and last[c]+1<i)
            last[c] = i
    return count


def qualifies(s,goal,v):
    ctx,theme = (.70,.75) if v==16 else (.35,.50)
    return s[0]<=goal and s[1]==1.0 and s[2]>=ctx and s[4]>=theme



OMEGA = math.pi/(STEPS-1)


def rate(lr,step,cosine):
    return lr*(.5+.5*COS(SCALAR(OMEGA)*(step-1))) if cosine else lr


def units(x):
    num,den = x.as_integer_ratio()
    return num << (1075-den.bit_length())


def increment_bound(increments,m):
    """Exact sum of realized discrepancies and ulps, in 2^-1074 units."""
    total = 0
    assert len(increments)==4*L
    for i in range(2*L):
        tag,fwd = increments[i]
        other,inv = increments[-1-i]
        assert tag==other and len(fwd)==len(inv)==m*H
        for (a,u),(b,v) in zip(fwd,inv):
            total += abs(units(a)-units(b))+units(u)+units(v)
    return total


def upper(q):
    f = float(q)
    return f if Fraction(f)>=q else math.nextafter(f,math.inf)


# The positive atanh series at 1/3 is a rational lower bound on log(2).
LN2_LO = sum(Fraction(2,j*3**j) for j in range(1,43,2))


def bit_bound(delta):
    x = Fraction(delta)**2
    assert 0<=x<1
    return upper(x/((1-x)*LN2_LO))




ZIP_WORD = tuple(i**-1.4 for i in range(1,37))
ZIP_VALUE = tuple(i**-1.4 for i in range(1,17))


def hard(seed,batch,n):
    rng = random.Random(seed)
    samples = []
    for _ in range(batch):
        keys = list(range(8))
        rng.shuffle(keys)
        memory = rng.choices(range(8,24),weights=ZIP_VALUE,k=8)
        seq = [v for key in keys for v in (key,memory[key])]
        regime = rng.randrange(4)
        prev,older = rng.randrange(9),rng.randrange(9)
        while len(seq)<n-15:
            seq.append(24+regime)
            for _ in range(rng.choice((3,4,5,6))):
                u = rng.random()
                if u<.48:
                    w = rng.choices(range(36),weights=ZIP_WORD)[0]
                elif u<.78:
                    w = 9*regime+(prev+1)%9
                else:
                    w = 9*regime+(older+2*prev+3)%9
                seq.append(28+w)
                older,prev = prev,w
            u = rng.random()
            if u<.12:
                regime = rng.randrange(4)
            elif u<.43:
                regime = (regime+1+older%2)%4
        del seq[n-15:]
        rng.shuffle(keys)
        seq.extend(v for key in keys for v in (key,memory[key]))
        assert len(seq)==n+1
        samples.append(tuple(seq))
    return samples


def corpus(seed,b=1,n=N):
    return (semantic if V==24 else hard if V==64 else data)(seed,b,n)

def rescale(pair, factor):
    for matrix in pair:
        for row in matrix:
            for j,a in enumerate(row):
                row[j] = a*factor


def idle_factor(sch,base,gap,prefix,snapshot):
    if not gap:
        return SCALAR(1.)
    return ((1.-base*WD)**gap if sch=='flat' else prefix/snapshot)


def event_pair(p,g,state,names,eta,visit):
    # Local age controls moment correction and progressive damping.
    b1 = .3/(1.-SCALAR(.9)**visit)
    c = .001/(1.-SCALAR(.999)**visit)+(DAMP+SCALAR(visit)*visit*RAMP)
    decay = 1.-eta*WD
    lr = eta*LEG_SCALES[2]
    for key in names:
        grouped_update(p[key],g[key],state[key],b1,c,lr,decay,key.endswith('b'))



class Net:
    def __init__(self,case,cfg,seed,moe=False):
        configure_task(case)
        self.case,self.cfg = case,cfg
        self.tr = False
        self.lazy = self.sparse = moe
        self.sem,self.opt = V==24,cfg.method!='A'
        self.h,self.e,self.k = H,E,TOP
        self.num = e = E if moe else 0
        self.ar = ar = Arena()
        ar.stats = {}
        p = self.p = {}
        self.state = {}
        self.t,self.prefix = 0,SCALAR(1.)
        self.sched,self.base = 'flat',SCALAR(0.)
        rng = random.Random(seed)
        def matrix(key,n,w,scale):
            rows = p[key] = ar.alloc(key,n,w)
            for row in rows:
                for j in range(w):
                    row[j] = SCALAR(rng.gauss(0.,scale))
        for name,std in (('write',.35),('read',D**-.5)):
            p[name] = ar.alloc(name,V,sum(SUPPORT))
            for tok,row in enumerate(p[name]):
                ix = tuple(ports(tok,name=='write','v5'))
                for j in range(D):
                    val = rng.gauss(0.,std)
                    if j in ix:
                        row[ix.index(j)] = SCALAR(val)
        rng0,rng = rng,random.Random(seed+900000)
        matrix('head',V,CODE,CODE**-.5)
        for tag in ('proj','inputproj'):
            matrix(tag,CODE,D,D**-.5)
        rng = rng0
        def legs(tag):
            width = self.h//R
            matrix(tag+'a',self.h,R,R**-.5)
            matrix(tag+'b',self.h,width,width**-.5*(.25 if self.tr else 1.))
        for i in range(L):
            z = str(i)
            legs(z+'F')
            if not moe:
                legs(z+'G')
            scan = p[z+'scan'] = ar.alloc('scan',2,H//2)
            for j in range(H//2):
                rho = math.exp(-1./(1.25*16**(j/(H//2-1))))
                scan[0][j] = SCALAR(math.log(rho/(1.-rho))/SPEED)
                scan[1][j] = SCALAR(1.)
            if not self.sem:
                matrix(z+'gate',2,V,.1)
            if moe:
                legs(z+'G')
        if self.sem:
            matrix('address',V,WIDTH,.08)
            matrix('contextQ',V,U,.25)
            matrix('contextK',V+1,U,.25)
            for q,b in zip(p['contextQ'],p['contextK']):
                for j,val in enumerate(q):
                    b[j] = SCALAR(3.*val)
        if not self.tr:
            p['boost'] = ar.alloc('boost',V,2 if self.sem else 1)
        self.names = []
        if cfg.mtp:
            rng = random.Random(seed+800000)
            matrix('auxproj',CODE,D,D**-.5)
        for i in range(L if moe else 0):
            z = str(i)
            rng = random.Random(seed+500000+100*i)
            matrix(z+'router',e,self.h,self.h**-.5)
            layer = []
            for j in range(self.num):
                key = z+'G'+str(j)
                legs(key)
                layer.append((key+'a',key+'b'))
            self.names.append(layer)
        self.params = ar.live
        self.common = {}
        for key,w in p.items():
            n,d = len(w),len(w[0])
            m = ar.alloc('moment',n,d)
            var = ar.alloc('group variance',1,n) if self.opt and compressed(key) else ar.alloc('variance',n,d)
            self.state[key] = m,var
            if not (self.lazy and isleg(key) and len(key)>3):
                self.common[key] = w
        self.states = ar.live-self.params
        if self.lazy:
            self.last_step,self.visits,self.snapshot = (ar.alloc(label,L,e) for label in
                                                        ('clock','events','prefix snapshot'))
            for i in range(L):
                for j in range(e):
                    self.last_step[i][j] = self.visits[i][j] = 0
                    self.snapshot[i][j] = SCALAR(1.)
        if self.sparse:
            self.bias = ar.alloc('selection offset',L,e)
            for row in self.bias:
                for j in range(e):
                    row[j] = SCALAR(.000137*(j+1))
        self.factors = {}
        if cfg.method in CURVES:
            for name,w in p.items():
                if isleg(name) and (not moe or len(name)>3):
                    self.factors[name] = tuple(ar.alloc('curvature',H,len(w[0]))
                                               for _ in range(1 if cfg.method=='BPOLAR' else 4))
        self.resident = ar.live
        self.logging = None
        self.hist = None
        self.training = False
        self.active = None
        self.caught = 0

    def factor(self,i,j):
        gap = self.t-self.last_step[i][j]
        assert gap>=0
        return idle_factor(self.sched,self.base,gap,self.prefix,self.snapshot[i][j])

    def activate(self,i,j):
        # Called exactly once, *before* first expert use on the current step.
        if self.lazy and self.last_step[i][j]<self.t:
            rescale((self.p[key] for key in self.names[i][j]),self.factor(i,j))
            self.caught += 1

    def view(self):
        """Read-only logical snapshot for evaluation, outside the training budget."""
        p = self.p.copy()
        if self.lazy:
            for i,layer in enumerate(self.names):
                for j,pair in enumerate(layer):
                    if self.last_step[i][j]<self.t:
                        for key in pair:
                            p[key] = [row.copy() for row in p[key]]
                        rescale([p[key] for key in pair],self.factor(i,j))
        return p

    def second(self,p,g,x,dx,i,output,adj,increments):
        # One token of workspace. No expert identifiers or mixing probabilities
        # are passed from forward to reverse. Only training counters persist.
        ar,h,e,k = self.ar,self.h,self.e,self.k
        z = str(i)
        router = p[z+'router']
        dot = dotfun(h)
        f,fb = leg_ops(h//R,h)
        b,bb = leg_ops(R,h)
        sh = z+'Ga',z+'Gb'
        keys = self.names[i]
        if increments is not None:
            changes = []
            increments.append((z+'G',changes))
        back = dx is not None
        offset = 0 if self.tr else H
        alpha = 1. if self.tr else ALPHA
        routing = ar.alloc('logits, scores and adjoints',3,e)
        logits,scores,dl = routing
        mix = ar.alloc('selection, weights and adjoints',3,k)
        sel,prob,dp = mix
        workspace = ar.alloc('expert tile',2*(1+k)+3,h)
        mid = workspace[:1+k]
        out = workspace[1+k:2+2*k]
        total,dy,dt = workspace[-3:]
        all_ids = range(e)
        if self.sparse:
            bias = self.bias[i]
        for t,row in enumerate(x):
            for j,w in enumerate(router):
                logits[j] = TANH(dot(w,row))
            if self.sparse:
                for j in all_ids:
                    scores[j] = logits[j]+bias[j]
                # Stable index order breaks exact ties. A fixed-size insertion
                # queue avoids materializing an extra permutation of E.
                for j in range(k):
                    sel[j] = j
                    a = j
                    while a and scores[sel[a-1]]<scores[j]:
                        sel[a] = sel[a-1]
                        a -= 1
                    sel[a] = j
                for j in range(k,e):
                    if scores[j]>scores[sel[-1]]:
                        a = k-1
                        while a and scores[sel[a-1]]<scores[j]:
                            sel[a] = sel[a-1]
                            a -= 1
                        sel[a] = j
                for l,j in enumerate(sel):
                    prob[l] = logits[j]
                if not back:
                    if self.training:
                        counts = self.active[i]
                        for j in sel:
                            if not counts[j]:
                                self.activate(i,j)
                            counts[j] += 1
                    if self.hist is not None:
                        hist,domains,n = self.hist
                        dom = domains[t//n]
                        for j in sel:
                            hist[i][j][dom] += 1
                if self.logging is not None:
                    self.logging.append((back,i,t,tuple(sorted(sel))))
            else:
                for l in range(k):
                    sel[l],prob[l] = l,ZERO
                for j in all_ids:
                    prob[j%k] += logits[j]
            peak = max(prob)
            mass = ZERO
            for l,a in enumerate(prob):
                prob[l] = EXP(a-peak)
                mass += prob[l]
            inv = 1./mass
            for l in range(k):
                prob[l] *= inv
            for l in range(k+1):
                ka,kb = keys[sel[l-1]] if l else sh
                f(row,p[ka],mid[l])
                b(mid[l],p[kb],out[l])
                vals = out[l]
                if l:
                    weight = prob[l-1]
                    for j,v in enumerate(vals):
                        vals[j] = TANH(v)
                        total[j] += weight*vals[j]
                else:
                    for j,v in enumerate(vals):
                        total[j] = vals[j] = TANH(v)
            if not back or not self.tr:
                dst = output[t]
                for j,v in enumerate(total):
                    inc = alpha*v
                    if back:
                        dst[offset+j] -= inc
                    else:
                        dst[offset+j] += inc
                    if increments is not None:
                        changes.append((inc,math.ulp(dst[offset+j])))
            if not back:
                continue
            src = dx[t]
            for j in range(h):
                dy[j] = alpha*adj[t][offset+j]
            mu = ZERO
            for l in range(k):
                dp[l] = dot(dy,out[l+1])
                mu += prob[l]*dp[l]
            for j in all_ids:
                dl[j] = ZERO
            for l,j in enumerate(sel):
                dl[j] = prob[l]*(dp[l]-mu)
            for j,w in enumerate(router):
                a = dl[j if self.sparse else j%k]*(1.-logits[j]*logits[j])
                dw = g[z+'router'][j]
                for c,u in enumerate(w):
                    dw[c] += a*row[c]
                    src[c] += a*u
            for l in range(k+1):
                ka,kb = keys[sel[l-1]] if l else sh
                vals = out[l]
                for j,v in enumerate(vals):
                    dt[j] = ZERO
                    a = dy[j]*(1.-v*v)
                    vals[j] = prob[l-1]*a if l else a
                bb(mid[l],p[kb],vals,g[kb],dt)
                fb(row,p[ka],dt,g[ka],src)
                if l and ar.stats:
                    record(ar,kb,(mid[l],),(vals,))
                    record(ar,ka,(row,),(dt,))
        ar.free(routing,mix,workspace)



    def branch_g(self,p,g,x,dx,i,increments):
        if self.sparse:
            return self.second(p,g,x,dx,i,x,dx,increments)
        ar = self.ar
        z = str(i)+'G'
        a,b = z+'a',z+'b'
        f,fb = leg_ops(A,H)
        k,kb = leg_ops(R,H)
        if increments is not None:
            changes = []
            increments.append((z,changes))
        for start in range(0,len(x),TILE):
            src = x[start:start+TILE]
            t = ar.alloc('Ga',len(src),H)
            y = ar.alloc('Gb',len(src),H)
            for j,row in enumerate(src):
                f(row,p[a],t[j])
                k(t[j],p[b],y[j])
                for c,v in enumerate(y[j]):
                    u = TANH(v)
                    inc = u*ALPHA
                    if dx is None:
                        row[H+c] += inc
                    else:
                        row[H+c] -= inc
                        y[j][c] = (dx[start+j][H+c]*ALPHA)*(1.-u*u)
                    if increments is not None:
                        changes.append((inc,math.ulp(row[H+c])))
            if dx is not None:
                dt = ar.alloc('G adjoint',len(src),H)
                for u,v,w in zip(t,y,dt):
                    kb(u,p[b],v,g[b],w)
                for u,v,w in zip(src,dt,dx[start:start+TILE]):
                    fb(u,p[a],v,g[a],w)
                if ar.stats:
                    record(ar,b,t,y)
                    record(ar,a,src,dt)
                ar.free(dt)
            ar.free(t,y)

    def model(self,p,g,batch,metrics=None,trace=None,probe=False,increments=None,
              aux=False,log=None):
        ar = self.ar
        n = len(batch[0])-1
        m = n*len(batch)
        tokens = ar.alloc('ids and labels',2,m)
        ids,labels = tokens
        for b,seq in enumerate(batch):
            ids[b*n:b*n+n],labels[b*n:b*n+n] = seq[:-1],seq[1:]
        pi = (greedy(ar,p,ids,n,log=log) if self.sem else
              None if self.tr else plan(ar,ids,n))
        x = ar.alloc('residual',m,D)
        embed(x,p,ids,probe,n,'v5')
        capture(trace,x)
        tapes = []
        boundary = ar.live
        for i in range(L):
            first(ar,x,None,p,None,str(i)+'F',ids,pi,n,increments)
            self.branch_g(p,None,x,None,i,increments)
            assert ar.live==boundary
            capture(trace,x)
        loss,dx = head(ar,x,p,g,labels,n,metrics,False,'v5',ids,pi,None)
        if aux and self.cfg.mtp:
            assert len(batch)==1
            loss += future(ar,x,p,g,labels,dx,self.cfg.mtp)
        if g is not None:
            for i in reversed(range(L)):
                self.branch_g(p,g,x,dx,i,increments)
                first(ar,x,dx,p,g,str(i)+'F',ids,pi,n,increments)
                assert ar.live==boundary+m*D
                capture(trace,x)
            embed_back(dx,p,g,ids,'v5')
            ar.free(dx)
        if not self.tr:
            ar.free(x)
        if self.sem:
            if g is not None:
                greedy_back(p,g,ids,n,pi)
            ar.free(*pi)
            pi = None
            if aux:
                loss = sparse_copy(ar,p,g,ids,labels,n,loss)
        ar.free(tokens,pi)
        return loss

    def step(self,batch,checking=False):
        global SHIFT
        ar,p,cfg = self.ar,self.p,self.cfg
        self.sched,self.base = sch,base = self.case[2:],SCALAR(cfg.lr)
        n = len(batch[0])-1
        assert len(batch)==1 and n==N
        t = self.t+1
        hits = volume(batch,'routed',p,t) if self.sem else matches(batch)
        ar.begin(self.resident)
        if self.sparse:
            self.active = ar.alloc('loads',L,E)
            for row in self.active:
                for j in range(E):
                    row[j] = 0
        self.caught = 0
        self.training = True
        g = gradients(ar,p)
        refresh = (t-1)%cfg.period==0
        als = bool(cfg.ridge and (t-1)%cfg.als_period==0)
        cold = 0
        if self.sparse and self.factors and not refresh:
            cold = sum(not c for row in self.visits for c in row)
        # Keep triangular sums in full square storage. Share X'X when both refresh.
        for name,w in p.items():
            if isleg(name):
                pair = name in self.factors and cfg.method!='BPOLAR' and (
                    refresh or (cold and not self.visits[int(name[0])][int(name[2])]))
                if pair or (als and name.endswith('Fb')):
                    ar.stats[name] = tuple(ar.alloc('Gram sum',H,len(w[0]))
                                           for _ in range(2 if pair else 1))
        Count.ops = 0
        SHIFT = PHASE[t%3]
        try:
            loss = self.model(p,g,batch,aux=True)
        finally:
            self.training = False
            SHIFT = 0.
        before = Count.ops
        eta = (base*min(SCALAR(1.),SCALAR(129-t)/32) if sch=='taper'
               else rate(base,t,sch=='cos'))
        deltas = {}
        if als:
            for name in p:
                if name.endswith('Fb'):
                    deltas[name] = ar.alloc('ridge solution',H,A)
            for name,d in deltas.items():
                ridge(ar,g[name],ar.stats[name][0],cfg.ridge,n,d)
        events = fresh = samples = 0
        if self.sparse:
            for i,counts in enumerate(self.active):
                assert sum(counts)==n*TOP
                for j,c in enumerate(counts):
                    if c:
                        events += 1
                        if self.factors:
                            if refresh or not self.visits[i][j]:
                                fresh += 1
                                samples += c
                            for key in self.names[i][j]:
                                condition(self,key,g[key],refresh or not self.visits[i][j],c)
        else:
            for key in self.factors:
                condition(self,key,g[key],refresh,n)
        if self.opt:
            path_update(self.common,g,self.state,eta,t,'opt')
        else:
            adam(p,g,self.state,eta,t)
        for name,d in deltas.items():
            for row,u in zip(p[name],d):
                for j,a in enumerate(u):
                    row[j] -= eta*a
        if self.sparse:
            self.prefix *= 1.-eta*WD
            for i,counts in enumerate(self.active):
                for j,c in enumerate(counts):
                    target = n*TOP
                    self.bias[i][j] += BALANCE*((c*E<target)-(c*E>target))
                    if c:
                        self.last_step[i][j] = t
                        self.visits[i][j] += 1
                        self.snapshot[i][j] = self.prefix
                        event_pair(p,g,self.state,self.names[i][j],eta,self.visits[i][j])
        self.t = t
        for arrays in ar.stats.values():
            ar.free(*arrays)
        ar.stats.clear()
        ar.free(*g.values(),self.active,*deltas.values())
        self.active = None
        spec = ledger(cfg,sch,hits,refresh,als,self.sparse,events,self.caught,cold,fresh,samples)
        assert math.isfinite(loss) and ar.live==self.resident
        assert (self.params,self.states,self.resident,ar.peak)==(
            spec['params'],spec['state'],spec['resident'],spec['peak']),(
                cfg,ar.at_peak,ar.peak,self.params,self.states,self.resident,spec)
        if checking:
            assert before==spec['forward_backward'],(before,before-spec['forward_backward'],spec)
            assert Count.ops==spec['cost'],(Count.ops,Count.ops-spec['cost'],spec)
        return loss,spec


@lru_cache(None)
def gram_kernel(h,k,outputs):
    # Exact lower triangles. dY is in permuted output order, X contiguous.
    src = 'def add(rows,c):\n for x in rows:\n'
    for off in range(0,h,k):
        def ix(i):
            return i*(h//k)+off//k if outputs else off+i
        for i in range(k):
            for j in range(i+1):
                src += f'  c[{off+i}][{j}] += x[{ix(i)}]*x[{ix(j)}]\n'
    env = {}
    exec(src,env)
    return env['add']


def record(ar,name,x,dy):
    for i,c in enumerate(ar.stats.get(name,())):
        gram_kernel(H,len(c[0]),i)(dy if i else x,c)


def cholesky(a):
    for i,row in enumerate(a):
        for j in range(i+1):
            u = row[j]
            for t in range(j):
                u -= row[t]*a[j][t]
            row[j] = SQRT(u) if i==j else u/a[j][j]


def solve(a,y,left):
    # In-place forward and back substitution on all RHS.
    k = len(a)
    for j in range(k):
        for i in range(k):
            u = y[i][j] if left else y[j][i]
            for t in range(i):
                u -= a[i][t]*(y[t][j] if left else y[j][t])
            if left:
                y[i][j] = u/a[i][i]
            else:
                y[j][i] = u/a[i][i]
        for i in reversed(range(k)):
            u = y[i][j] if left else y[j][i]
            for t in range(i+1,k):
                u -= a[t][i]*(y[t][j] if left else y[j][t])
            if left:
                y[i][j] = u/a[i][i]
            else:
                y[j][i] = u/a[i][i]


def sweeps(k):
    return 1 if k==2 else 6 if k<=4 else 6+(k-1).bit_length()


def jacobi(a,q):
    k = len(a)
    for i,row in enumerate(q):
        for j in range(k):
            row[j] = SCALAR(i==j)
    for _ in range(sweeps(k)):
        for i in range(k):
            for j in range(i+1,k):
                b,d = 2.*a[i][j],a[i][i]-a[j][j]
                angle = .5*(ATAN(-b,-d) if d<0 else ATAN(b,d))
                c,s = COS(angle),SIN(angle)
                for mat in (a,q):
                    for u in mat:
                        x,y = u[i],u[j]
                        u[i],u[j] = c*x+s*y,c*y-s*x
                for t in range(k):
                    x,y = a[i][t],a[j][t]
                    a[i][t],a[j][t] = c*x+s*y,c*y-s*x
                a[i][j] = a[j][i] = ZERO


def mm(x,y,out):
    matmul(len(y))(x,tuple(zip(*y)),out)


def invroot(ar,a):
    k = len(a)
    q = ar.alloc('eigenvectors',k,k)
    z = ar.alloc('scaled basis',k,k)
    jacobi(a,q)
    for j in range(k):
        r = 1./SQRT(a[j][j])
        for i in range(k):
            z[i][j] = q[i][j]*r
    matmul(k)(z,q,a)
    ar.free(q,z)


def regularize(a,damping):
    trace = ZERO
    for i,row in enumerate(a):
        trace += row[i]
    shift = (trace/len(a))*damping+1.e-18
    for i,row in enumerate(a):
        row[i] += shift


def factor(ar,raw,ema,out,m,cfg):
    c = SCALAR(.1)/m
    for i,row in enumerate(ema):
        for j,t in enumerate(row):
            row[j] = out[i][j] = .9*t+c*(raw[i][j] if i>=j else raw[j][i])
    regularize(out,cfg.damping)
    if cfg.method=='BKFAC':
        cholesky(out)
    else:
        invroot(ar,out)


def trust(x,y):
    # Preserve each raw gradient's Frobenius radius before v5-Opt moments.
    a,b = ZERO,ZERO
    for row,u in zip(x,y):
        for r,t in zip(row,u):
            a += r*r
            b += t*t
    scale = SQRT(a/(b+1.e-60))
    for row,u in zip(x,y):
        for j,t in enumerate(u):
            row[j] = scale*t


def condition(net,name,grad,refresh,m):
    ar,cfg = net.ar,net.cfg
    k = len(grad[0])
    for off in range(0,H,k):
        block = slice(off,off+k)
        x = grad[block]
        if cfg.method=='BPOLAR':
            a = net.factors[name][0][block]
            if refresh:
                mm(tuple(zip(*x)),x,a)
                regularize(a,cfg.damping)
                invroot(ar,a)
        else:
            ea,eb,a,b = (z[block] for z in net.factors[name])
            if refresh:
                xx,yy = ar.stats[name]
                factor(ar,xx[block],ea,a,m,cfg)
                factor(ar,yy[block],eb,b,m,cfg)
        y = ar.alloc('direction',k,k)
        if cfg.method=='BKFAC':
            for v,u in zip(y,x):
                v[:] = u
            solve(b,y,True)
            solve(a,y,False)
        elif cfg.method=='BSHAMP':
            z = ar.alloc('left product',k,k)
            mm(b,x,z)
            mm(z,a,y)
            ar.free(z)
        else:
            mm(x,a,y)
        trust(x,y)
        ar.free(y)


def ridge(ar,g,raw,lam,n,out):
    # Local target Y - n*dY. G already equals sum_i dY_i X_i^T.
    k = len(g[0])
    for off in range(0,len(g),k):
        a = ar.alloc('normal equations',k,k)
        z = out[off:off+k]
        for i,row in enumerate(a):
            for j in range(i+1):
                row[j] = raw[off+i][j]/n
            row[i] += lam
            z[i][:] = g[off+i]
        cholesky(a)
        solve(a,z,False)
        ar.free(a)

# Integer FLOPs. One for each binary arithmetic operation or transcendental.
# Tensor payload slots use the reference arena convention. Row views alias.
def chol_ops(k):
    return k*(k+1)*(2*k+1)//6


def root_ops(k):
    rotations = sweeps(k)*k*(k-1)//2
    return rotations*(6+18*k)+2*k+k*k+2*k**3


def curvature_ops(method,k,active,fresh,samples):
    # active and fresh count square blocks. samples sums minibatch lengths
    # over refreshed blocks, including both top-2 dispatches when applicable.
    trust_ops = 5*k*k+3
    shift = 2*k+3
    if method=='BPOLAR':
        assert samples>=fresh
        return (0,fresh*(2*k**3+shift+root_ops(k)),active*(2*k**3+trust_ops))
    solve_ops = chol_ops(k) if method=='BKFAC' else root_ops(k)
    gram = 2*k*(k+1)*samples
    refresh = 2*fresh*(1+3*k*k+shift+solve_ops)
    return gram,refresh,active*(4*k**3+trust_ops)


def extra_cost(cfg,h,a,r,l,m,refresh,als,moe=False,events=0,cold=0,fresh=0,samples=0):
    gram = fac = apply = ridge_ops = stats = factors = work = 0
    pair = cfg.method in ('BKFAC','BSHAMP')
    if cfg.method in CURVES:
        banks = l*E if moe else 2*l
        slots = h*(a+r)
        factors = banks*slots*(4 if pair else 1)
        stats = 2*slots*(banks if refresh else cold)*pair
        work = max(a,r)**2*(1 if cfg.method=='BKFAC' else 2)
        if not moe:
            events = banks
            fresh = events*refresh
            samples = fresh*m
        for k in (a,r):
            num = h//k
            x,y,z = curvature_ops(cfg.method,k,events*num,fresh*num,samples*num)
            gram += x
            fac += y
            apply += z
    if als:
        if not (pair and refresh):
            stats += l*h*a
            gram += l*h*(a+1)*m
        work = max(work,a*a)+l*h*a
        ridge_ops = l*r*(a*(a+1)//2+a+chol_ops(a)+2*a**3+2*a*a)
    return gram,fac,apply,ridge_ops,stats,factors,work


def ledger(cfg,sch,hits,refresh,als,moe=False,events=0,caught=0,cold=0,fresh=0,samples=0,
           shape=None):
    d,h,a,r,v,l,m,code,c,q,tile,size = shape or (
        D,H,A,R,V,L,N,CODE,sum(SUPPORT),CHUNK,TILE,BLOCK)
    assert a*r==h==d//2 and m%q==0
    sem = v==24
    p,s = m.bit_length()-1,h//2
    w = h*(a+r)
    aux = int(bool(cfg.mtp))
    bank = v*(2*c+code)+(2+aux)*code*d
    lm = m*(6*v+10+8*d)+2
    lm += m*(6*v*c+2*c+v+6*code*(v+2*d)+code)+(m//q)*code*(v+d)
    mtp = aux*((m-1)*(9*d+10+6*v+6*code*(v+d))+(m//q)*code*(v+d)+3)
    head_live = 2*m*d+q*(d+1+v+2*code+aux*d)
    if sem:
        one,two,cand,pairs,*_ = hits
        hits = one+two
        j = len(RADICES)
        vectors = 2*l*s+v*(WIDTH+2)+(2*v+1)*U
        ctrl = (10*U+11)*two+m+7*hits
        ctrl += 1+m*(7*WIDTH+j+7)+cand*(3*j+3)+pairs*(14*U+19)
    else:
        ctrl = 4*hits
        vectors = l*(2*s+2*v)+v
    links = 2*m-2-p
    fwd = 2*m*w+2*m*h+s*(p+8+m+2*links)+hits*(2*s if sem else 4+s)
    back = 4*m*w+m*h+s*(2*links+4*m+2*(m-1)+14)+hits*(4*s+(1 if sem else 5))
    j,u = m//size,size.bit_length()-1
    extra = ((j-1)*size+1)*(h+2*h*a+2*s*r)+2*s*(j-1)*(size-1-u) if j>1 else 0
    if moe:
        gfw = E*(2*h+2)+4*TOP+1+(TOP+1)*(2*w+h)+2*TOP*h+2*h
        gbw = h+TOP*(2*h+4)+E*(3+4*h)+(TOP+1)*(3*h+4*w)+TOP*h
        scratch = 3*E+3*TOP+(2*(1+TOP)+3)*h
    else:
        gfw,gbw = 2*w+3*h,4*w+4*h
        scratch = 3*tile*h
    body = l*(2*fwd+back+extra+m*(2*gfw+gbw))
    branch = (p+j+p-u+1)*s+size*(h+int(not sem))+3*min(size,tile)*h
    live = max(head_live,2*m*d+max(branch,scratch))
    cache = 2*m+(max(2*v+4*m,8*v+WIDTH,6*m+live) if sem else m+max(v,live))
    clocks = l*E*moe
    scalar = vectors+clocks*h
    params = bank+scalar+(2*l+clocks)*w
    catch = caught*(w+(3 if sch=='flat' else 1))
    if cfg.method=='A':
        state = 2*params
        opt = 15*params+8
    else:
        groups = 3*v+(2+aux)*code+4*h*l
        state = params+scalar+groups+2*h*clocks
        opt = 15+4*l+10+2*aux+(l+4 if sem else 2*l+1)+l*moe
        opt += 14*scalar+9*(bank+w*l*2)+5*groups
        if moe:
            opt += 3+events*(15+9*w+10*h)
    opt += clocks+{'flat':0,'cos':5,'taper':2}[sch]
    gram,fac,apply,ridge_ops,stats,factors,work = extra_cost(
        cfg,h,a,r,l,m,refresh,als,moe,events,cold,fresh,samples)
    resident = params+state+4*clocks+factors
    peak = resident+params+clocks+stats+max(cache,work)
    network = body+lm+ctrl+catch+mtp+gram
    cost = network+opt+fac+apply+ridge_ops
    return dict(cost=cost,params=params,state=state,resident=resident,peak=peak,
                forward_backward=network,parts=[body,lm,ctrl,catch,opt,mtp,gram,fac,apply,ridge_ops],
                slots=[cache,stats,factors,work])


def counted(job):
    global SCALAR,ZERO,EXP,LOG,TANH,SQRT,COS,ATAN,SIN
    case,cfg,moe = job
    saved = SCALAR,ZERO,EXP,LOG,TANH,SQRT,COS,ATAN,SIN
    try:
        SCALAR,ZERO = Count,Count(0.)
        def wrap(f):
            return lambda *x:Count.op(f(*x))
        EXP,LOG,TANH,SQRT,COS,ATAN,SIN = map(wrap,saved[2:])
        net = Net(case,cfg,303,moe)
        log = []
        for i in range(3 if moe or cfg.ridge and cfg.method in CURVES else 2):
            loss,spec = net.step(corpus(20001+i),True)
            log.append([Count.ops,spec['peak'],spec['resident'],spec['parts']])
        return [job,log]
    finally:
        SCALAR,ZERO,EXP,LOG,TANH,SQRT,COS,ATAN,SIN = saved

# Frozen experiment protocol. Only pilot() searches continuous hyperparameters.
def encode(x):
    return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False)


def digest(x):
    return hashlib.sha256(encode(x).encode('ascii')).hexdigest()


def source():
    return hashlib.sha256(Path(__file__).read_bytes().split(
        b'\n# END OF FROZEN PROTOCOL\n')[0]).hexdigest()


def evaluate(net,batch):
    met = AliasMetrics(batch) if net.sem else Metrics(len(batch[0])-1)
    loss = net.model(net.view(),None,batch,met)
    assert net.ar.live==net.resident
    values = met.result(loss)
    assert all(map(math.isfinite,values))
    if net.sem:
        return (loss,(6*values[1]+2*values[2])/8,values[4],values[5],*values[1:])
    return loss,values[1],values[2],values[4],*values[3:]


def thresholds(v):
    # Joint tuple = CE, minimum context, minimum theme. Require perfect recall.
    if v==16:
        return [(x,.70,.75) for x in JOINT],LOSS_ONLY
    if v==32:
        return [(x,.35,.50) for x in (2.4,2.2,2.)],(2.6,2.4,2.2,2.,1.8)
    if v==24:
        return [(x,.65,.50) for x in (1.45,1.25,1.15)],(1.45,1.25,1.15)
    return [(2.80,.10,.05),(2.55,.14,.12),(2.35,.16,.20)],(2.80,2.55,2.35)


def milestones(history):
    js,cs = thresholds(V)
    def first(cond):
        return next(((t,f) for t,f,s in history if cond(*s[:4])),None)
    joint = [first(lambda l,r,c,h:l<=x and r==1. and c>=y and h>=z) for x,y,z in js]
    return joint+[first(lambda l,*_:l<=x) for x in cs]


def tune(job):
    case,cfg,moe = job
    net = Net(case,cfg,303,moe)
    n = {16:24,32:24,24:16,64:32}[V]
    val = corpus(30000,4 if net.sem else 6)
    scores = []
    total = 0
    for t in range(1,n+1):
        loss,spec = net.step(corpus(20000+t))
        total += spec['cost']
        if t in (n//2,n):
            scores.append(evaluate(net,val)[0])
    return dict(cfg=cfg,score=sum(scores)/2,ce=scores,flops=total)


def grid(case):
    if case=='24taper':
        return (.025,.062,.090,.115,.17)
    if case=='64cos':
        return (.032,.062,.090,.125,.18)
    return (.032,.062,.090,.125,.28)


def pilot(pool):
    rows,plan = [],{}
    def stage(groups):
        jobs = [(case,cfg,moe) for case,_,moe,cfgs in groups for cfg in cfgs]
        it = pool.imap(tune,jobs,1)
        for case,key,moe,cfgs in groups:
            scores = [next(it) for _ in cfgs]
            chosen = min(scores,key=lambda x:x['score'])['cfg']
            rows.append([case,key,moe,scores,chosen])
            plan.setdefault(case+('moe' if moe else ''),{})[key] = chosen
    stage([(case,key,False,[Config(key,x) for x in grid(case)])
           for case in TASKS for key in ('A','O')]+[
               ('64cos','O',True,[Config('O',x) for x in grid('64cos')])])
    groups = []
    for case in TASKS:
        lr = plan[case]['O'].lr
        for method in CURVES:
            groups.append((case,method,False,[Config(method,lr,d,t)
                                              for d,t in product((.05,.5),(1,4))]))
        groups.append((case,'ALS',False,[Config('ALS',lr,ridge=d,als_period=t)
                                          for d,t in product((.03,.30),(1,4))]))
        groups.append((case,'MTP',False,[Config('MTP',lr,mtp=u) for u in (.10,.30)]))
    stage(groups)
    # Re-score each selected configuration with both adjacent pilot rates.
    groups = []
    for case in TASKS:
        rates = grid(case)
        for key in ARMS[2:]:
            cfg = plan[case][key]
            i = min(len(rates)-2,max(1,rates.index(cfg.lr)))
            groups.append((case,key,False,[cfg._replace(lr=x) for x in rates[i-1:i+2]]))
    stage(groups)
    for case in TASKS:
        sh,als = plan[case]['BSHAMP'],plan[case]['ALS']
        plan[case]['SH+ALS'] = sh._replace(ridge=als.ridge,als_period=als.als_period)
    return dict(pilots=rows,plan=plan)


def compare_routes(log):
    forward = {(i,t):sel for back,i,t,sel in log if not back}
    reverse = {(i,t):sel for back,i,t,sel in log if back}
    assert forward==reverse
    return forward


def certificate(net):
    # B_T = I_(4D). Check the reference integer envelope and the actual
    # squared Frobenius residuals in units of 2^-2148. No float subtraction.
    n,r = 4,4*D
    p,ar = net.view(),net.ar
    trace,inc = [],[]
    g = gradients(ar,p)
    net.logging = []
    net.model(p,g,[(0,1,0,1,0)]*r,trace=trace,probe=True,increments=inc)
    compare_routes(net.logging)
    net.logging = None
    ar.free(*g.values())
    assert ar.live==net.resident and all(
        a==float(i==j) for i in range(r) for j,a in
        enumerate(v for row in trace[0][i*n:(i+1)*n] for v in row))
    envelope = increment_bound(inc,r*n)
    err = max(sum((units(a)-units(b))**2 for x,y in zip(trace[i],trace[2*L-i])
                  for a,b in zip(x,y)) for i in range(L))
    assert err < envelope**2 and err*10**24 < r<<2148
    # Round upward, verifying against the original dyadic integer.
    delta = math.sqrt(float(Fraction(err,r<<2148)))
    while Fraction(delta)**2*(r<<2148)<err:
        delta = math.nextafter(delta,math.inf)
    assert delta<1.e-12
    return [delta,upper(Fraction(envelope,1<<1074))/math.sqrt(r),hex(err),hex(envelope)]


def samples(off):
    sem = V==24
    return (corpus(off+5000,8),corpus(off+(160000 if sem else 6000),24),
            corpus(off+(180000 if sem else 7000),12 if sem else 6,128))


def check_data(case,seeds):
    configure_task(case)
    seen = set()
    def include(bundle):
        for seq in bundle:
            assert seq[:64] not in seen
            seen.add(seq[:64])
    for t in range(1,1+{16:24,32:24,24:16,64:32}[V]):
        include(corpus(20000+t))
    include(corpus(30000,4 if V==24 else 6))
    for _,off in seeds:
        for t in range(1,STEPS+1):
            include(corpus(off+t))
        for batch in samples(off):
            include(batch)
    return len(seen)


def trial(job):
    case,key,cfg,seed,off,moe = job
    net = Net(case,cfg,seed,moe)
    val,short,long = samples(off)
    total = peak = 0
    hist,parts = [],[0]*10
    trace = hashlib.sha256()
    for t in range(1,STEPS+1):
        loss,spec = net.step(corpus(off+t))
        total += spec['cost']
        peak = max(peak,spec['peak'])
        for j,c in enumerate(spec['parts']):
            parts[j] += c
        trace.update(struct.pack('>dQ',loss,total))
        if t%INTERVAL==0:
            hist.append((t,total,evaluate(net,val)))
    assert sum(parts)==total
    finals = [evaluate(net,b) for b in (short,long)]
    return dict(case=case+('moe' if moe else ''),arm=key,cfg=cfg,seed=seed,total=total,
                peak=peak,params=spec['params'],resident=spec['resident'],parts=parts,
                hits=milestones(hist),hist=hist,final=finals,cert=certificate(net),
                trace=trace.hexdigest())


def run(pool,plan,seeds):
    # Deduplicate only bit-identical COMBO aliases. Emit their complete records.
    jobs,aliases = [],{}
    for task,group in plan.items():
        for key,cfg in group.items():
            if key=='COMBO':
                same = next((k for k,c in group.items() if k!=key and c==cfg),None)
                if same:
                    aliases[task,same] = key
                    continue
            for seed,off in seeds:
                jobs.append((task.removesuffix('moe'),key,Config(*cfg),seed,off,task.endswith('moe')))
    jobs.sort(key=lambda j:(not j[-1],j[0]!='64cos',j[0],j[1],j[3]))
    rows = []
    for row in pool.imap(trial,jobs,1):
        rows.append(row)
        k = (row['case'],row['arm'])
        if k in aliases:
            rows.append(dict(row,arm='COMBO',alias=row['arm']))
    return rows


def choose(plan,rows):
    # A failure is always worse than a successful hit. Compare total achieved
    # work only after coverage. Require noninferior long CE and recall.
    decisions = {}
    for case in TASKS:
        group = plan[case]
        def score(key):
            rr = [r for r in rows if r['case']==case and r['arm']==key]
            assert len(rr)==2
            hits = [x for r in rr for x in r['hits'] if x]
            return (-len(hits),sum(x[1] for x in hits),
                    sum(r['final'][1][0] for r in rr),-sum(r['final'][1][1] for r in rr))
        scores = {key:score(key) for key in group}
        def wins(key):
            a,b = scores[key],scores['O']
            return a[:2]<b[:2] and a[2]<=b[2] and a[3]<=b[3]
        best = min(CURVES,key=lambda key:scores[key])
        base = best if wins(best) else 'O'
        cfg = group[base]
        for key in ('ALS','MTP'):
            if wins(key):
                sub = group[key]
                if cfg==group['O']:
                    cfg = sub
                elif key=='ALS':
                    cfg = cfg._replace(ridge=sub.ridge,als_period=sub.als_period)
                else:
                    cfg = cfg._replace(mtp=sub.mtp)
        group['COMBO'] = cfg
        decisions[case] = dict(scores=scores,best=best,combo=cfg)
        if case=='64cos':
            moe = plan['64cosmoe']
            moe[best] = group[best]._replace(lr=moe['O'].lr)
    return decisions


def freeze(pool):
    prefix = source()
    data_checks = [check_data(c,SEEDS[:2]) for c in TASKS]
    doc = pilot(pool)
    plan = doc['plan']
    rows = run(pool,{k:v for k,v in plan.items() if k in TASKS},SEEDS[:2])
    decisions = choose(plan,rows)
    more = {'64cosmoe':plan['64cosmoe']}
    for task in TASKS:
        cfg = plan[task]['COMBO']
        same = next((k for k,c in plan[task].items() if k!='COMBO' and c==cfg),None)
        if same:
            rows.extend([dict(r,arm='COMBO',alias=same) for r in rows
                         if r['case']==task and r['arm']==same])
        else:
            more[task] = {'COMBO':cfg}
    rows.extend(run(pool,more,SEEDS[:2]))
    doc.update(dev=rows,decisions=decisions,source=prefix,seeds=SEEDS,checks=data_checks,
               goals={str(v):thresholds(v) for v in SCHEDULE})
    assert source()==prefix
    print(encode(dict(stamp=digest(doc),doc=doc)),flush=True)


def load_lock(path):
    obj = json.loads(Path(path).read_text(encoding='ascii'))
    doc = obj['doc']
    assert digest(doc)==obj['stamp'] and doc['source']==source()
    assert digest(doc['seeds'])==digest(SEEDS) and set(doc['plan'])==set(TASKS+('64cosmoe',))
    return obj


def confirm(pool,path):
    lock = load_lock(path)
    checks = [check_data(case,SEEDS) for case in TASKS]
    rows = run(pool,lock['doc']['plan'],SEEDS[2:])
    assert len(rows)==6*(len(TASKS)*(len(ARMS)+2)+2)
    print(encode(dict(lock=lock['stamp'],checks=checks,rows=rows)))


# END OF FROZEN PROTOCOL
def fd_job(job):
    """Every physical coefficient gets a non-flat directional witness."""
    global BLOCK
    task,weight,moe,part = job
    net = Net(task,Config(mtp=weight),303,moe)
    ar,p = net.ar,net.p
    original,BLOCK = BLOCK,2
    if net.sem:
        for t,row in enumerate(p['address']):
            cell,off = (t+1)%V,WIDTH
            for r in reversed(RADICES):
                off -= r
                for j in range(r):
                    row[off+j] = .35*(j==cell%r)+.01*row[off+j]
                cell //= r
    for row in p.get('boost',()):
        row[:] = [.35,.55][:len(row)]
    assignments = {}
    for name,w in p.items():
        for i,row in enumerate(w):
            for j in range(len(row)):
                t = i%V
                if name.endswith('gate'):
                    t = (j-2*i)%V
                elif name[0].isdigit() or name in ('inputproj','proj','auxproj'):
                    t = (i+3*j)%16
                if t%8!=part:
                    continue
                pair = (i//2 if name.endswith('router') else int(name[2])//2
                        if isleg(name) and len(name)>3 else t%4)
                assignments.setdefault((t,pair),[]).append((name,i,j))
    worst = absolute = 0.
    where = None
    tries = perturbations = 0
    per = Counter()
    for (t,pair),coords in assignments.items():
        # Exercise each expert and router row with the same model kernels.
        # |tanh|<=1 gives a strict gap even under the +/-2h probes.
        if net.sparse:
            for bias in net.bias:
                for j in range(net.e):
                    bias[j] = 2.1 if j//2==pair else -2.1
        a,u,v = (t+1)%V,(t+2)%V,(t+3)%V
        seq = (a,u,t,a,v,t,t,t,u)
        g = gradients(ar,p)
        cells,net.logging = [],[]
        net.model(p,g,[seq],aux=True,log=cells)
        chosen = compare_routes(net.logging)
        if net.sparse:
            assert len(chosen)==L*8 and all(x==(2*pair,2*pair+1) for x in chosen.values())
        for key,i,j in coords:
            target = g[key][i][j]
            assert math.isfinite(target) and target!=0.,(job,key,i,j)
            row = p[key][i]
            old = row[j]
            def value(delta):
                nonlocal perturbations
                row[j] = old+delta
                new,net.logging = [],[]
                loss = net.model(p,None,[seq],aux=True,log=new)
                assert new==cells and {(l,t):s for _,l,t,s in net.logging}==chosen
                perturbations += 1
                return loss
            def diff(h):
                return (8*(value(h)-value(-h))-(value(2*h)-value(-2*h)))/(12*h)
            est = diff(.0005 if abs(target)>1.e-5 else .003)
            if abs(est-target)>5.e-7*max(abs(est),abs(target)):
                tries += 1
                # Rank by self-consistency across scales, never by distance
                # to the analytic answer.
                scores = []
                for h in (.0002,.0012,.007,.02,.06):
                    a1,a2 = diff(h),diff(h/2)
                    scores.append((abs(a1-a2)+1.e-16/h,a2))
                est = min(scores)[1]
            row[j] = old
            err = abs(target-est)
            rel = err/max(abs(est),abs(target))
            assert math.isfinite(rel)
            if rel>worst:
                worst,where = rel,(key,i,j,target,est)
            absolute = max(absolute,err)
            per[key] += 1
        ar.free(*g.values())
        assert ar.live==net.resident
    BLOCK = original
    return worst,absolute,where,per,tries,perturbations,net.params


def differences(pool):
    variants = [(case,weight,False) for case in ('64cos','24taper','32flat','16flat')
                for weight in (0.,.10,.30)]+[('64cos',0.,True)]
    shards = [(*v,i) for v in variants for i in range(8)]
    results = pool.imap(fd_job,shards,1)
    records = []
    for v in variants:
        group = [next(results) for i in range(8)]
        worst,_,where,*_ = max(group,key=lambda s:s[0])
        absolute = max(s[1] for s in group)
        coverage = sum((s[3] for s in group),Counter())
        tries,perturbations = (sum(s[i] for s in group) for i in (4,5))
        net = Net(v[0],Config(mtp=v[1]),303,v[2])
        assert coverage=={name:len(w)*len(w[0]) for name,w in net.p.items()}
        assert sum(coverage.values())==net.params and perturbations==4*net.params+40*tries
        assert absolute<1.e-8 and worst<.01,(v,absolute,worst,where)
        records.append(dict(variant=v,coords=net.params,worst=worst,absolute=absolute,
                            where=where,per=coverage,retries=tries,evaluations=perturbations))
    return records


def algebra():
    """Independent fsum products. Test both sides and both permutations."""
    ar = Arena()
    rng = random.Random(303)
    errors = Counter()
    def check(key,x,y):
        error = max(abs(a-b) for row,t in zip(x,y) for a,b in zip(row,t))
        assert math.isfinite(error) and error<1.e-12,(key,error)
        errors[key] = max(errors[key],error)
    def tr(x):
        return list(zip(*x))
    def prod(x,y):
        return [[math.fsum(a*b for a,b in zip(row,col)) for col in tr(y)] for row in x]
    def copy(x):
        return [list(row) for row in x]
    def random_matrix(n,k):
        return [[rng.uniform(-1.,1.) for _ in range(k)] for _ in range(n)]
    for k in (2,4,16,24,32,64):
        eye = [[float(i==j) for i in range(k)] for j in range(k)]
        def spd():
            u = random_matrix(2*k,k)
            a = prod(tr(u),u)
            for i,row in enumerate(a):
                row[i] += .1*k
            return a
        a,b = spd(),spd()
        g = random_matrix(k,k)
        for i,row in enumerate(g):
            row[i] += k
        la,lb = copy(a),copy(b)
        cholesky(la)
        cholesky(lb)
        low = [[v if j<=i else 0. for j,v in enumerate(row)] for i,row in enumerate(la)]
        check('LLt',prod(low,tr(low)),a)
        z = copy(eye)
        solve(la,z,True)
        check('Cholesky',prod(a,z),eye)
        x = copy(g)
        solve(lb,x,True)
        solve(la,x,False)
        check('BKFAC',prod(prod(b,x),a),g)
        for mat in (a,b):
            y = copy(mat)
            invroot(ar,y)
            check('Shampoo',prod(prod(y,mat),y),eye)
            check('symmetric',y,tr(y))
        gram = prod(tr(g),g)
        y = copy(gram)
        invroot(ar,y)
        polar = prod(g,y)
        check('polar',prod(tr(polar),polar),eye)
        y = copy(gram)
        regularize(y,.05)
        shift = y[0][0]-gram[0][0]
        invroot(ar,y)
        z = prod(g,y)
        check('damped_polar',[[u+shift*v for u,v in zip(r,s)] for r,s in
                              zip(prod(tr(z),z),prod(y,y))],eye)
        samples = random_matrix(2*k,k)
        target = random_matrix(2*k,k)
        raw = prod(tr(samples),samples)
        grad = [[a/(2*k) for a in row] for row in prod(tr(target),samples)]
        expected = [[v/(2*k)+.30*(i==j) for j,v in enumerate(row)] for i,row in enumerate(raw)]
        out = copy(eye)
        ridge(ar,grad,raw,.30,2*k,out)
        check('ridge',prod(out,expected),grad)
        assert ar.live==0 and ar.peak==2*k*k
        ar.begin(0)
        if k<=4:
            for h in (8,16):
                rows = random_matrix(64,h)
                for outputs in (0,1):
                    raw = [[0.]*k for _ in range(h)]
                    gram_kernel(h,k,outputs)(rows,raw)
                    for off in range(0,h,k):
                        ix = [(off//k+j*(h//k) if outputs else off+j) for j in range(k)]
                        x = [[row[j] for j in ix] for row in rows]
                        z = prod(tr(x),x)
                        actual = [[raw[off+max(i,j)][min(i,j)] for j in range(k)] for i in range(k)]
                        check('Gram',actual,z)
                        avg = copy(eye)
                        y = copy(eye)
                        factor(ar,raw[off:off+k],avg,y,64,Config('BSHAMP',damping=.05))
                        check('EMA',avg,[[.9*(i==j)+.1*v/64 for j,v in enumerate(row)]
                                         for i,row in enumerate(z)])
                        assert ar.live==0
            ar.begin(0)
    return dict(errors)


def spectrum():
    # Measure actual, undamped training Grams at initialization. An audit only.
    net = Net('64cos',Config(),303)
    ar = net.ar
    ranges = {}
    for key,w in net.p.items():
        if isleg(key):
            ar.stats[key] = tuple(ar.alloc('audit',H,len(w[0])) for _ in range(2))
    g = gradients(ar,net.p)
    net.model(net.p,g,corpus(20001),aux=True)
    for name,stats in ar.stats.items():
        for tag,raw in zip(('X','dY'),stats):
            k = len(raw[0])
            for off in range(0,H,k):
                mat = [[raw[off+max(i,j)][min(i,j)] for j in range(k)] for i in range(k)]
                q = [[0.]*k for _ in range(k)]
                jacobi(mat,q)
                ev = [row[i] for i,row in enumerate(mat)]
                ranges.setdefault(tag,[]).append((max(ev),min(ev)))
    ar.free(*g.values())
    for stats in ar.stats.values():
        ar.free(*stats)
    assert ar.live==net.resident
    out = {}
    for tag,values in ranges.items():
        positive = sorted(a/b for a,b in values if b>0)
        out[tag] = [len(values),len(positive),positive[0],positive[len(positive)//2],positive[-1]]
    return out


REPLAY = {
    ('16flat','A'):'f464c3c5dea4d62810880e9e10370ed02fef4535436794a517d594d8dc3ba232',
    ('16flat','O'):'a2b111e7193474b0e431af9af9f1f9581d1389c4cb5d9da29ee088dc7b07d6d3',
    ('16cos','A'):'cf56d7120dbe42d148b57cd914f8b17d1b64f1fc51ddcdf0b3462d8fb45c6e03',
    ('16cos','O'):'9a46a71c6233cdd5f255d604dfb7270a20c418baf2f0af4bf54ee195e3a3da81',
    ('32flat','A'):'466d9a90e0412020e7218d58a07d0bf857394221bdc7ec02fcedc494562eb200',
    ('32flat','O'):'e2c0d20d0868b9cc9df989ebc2b162a3f69f87a373a9c587ce4307f6f5bdb94b',
    ('32cos','A'):'0263679b135aed2b629b09b0b9c0294365472e403f11e4cdcb2d1bf286732f43',
    ('32cos','O'):'2fc5c5c0ff9024b25fde9e4b1d2890c4c2d3986e95aaa2e3434e8660e5f85738',
    ('24taper','A'):'1b56430d5089c9f079e3ba7cd6569923d2a922377342b909c23b26ddd1b0cf8d',
    ('24taper','O'):'89d64c809f9ef464bce1de91b274c9d258f4686f5637b549b87401bf00aacc4e',
}


def baseline_replay():
    # Digests from Chord v5-Arch revision 3, initialization 303, rate .09.
    for (case,key),expected in REPLAY.items():
        net = Net(case,Config(key,.09),303)
        for t in range(1,4):
            loss,spec = net.step(corpus(20000+t))
        h = hashlib.sha256(struct.pack('>dQQ',loss,spec['cost'],spec['peak']))
        for name,w in net.p.items():
            for matrix in (w,*net.state[name]):
                for row in matrix:
                    h.update(struct.pack('>'+str(len(row))+'d',*row))
        assert h.hexdigest()==expected,(case,key,h.hexdigest())
    return list(REPLAY.values())


def audits(pool):
    methods = [Config('A'),Config(),Config('MTP',mtp=.30),Config('ALS',ridge=.03,als_period=4)]
    methods += [Config(key,damping=.05,period=4) for key in CURVES]
    methods += [Config(key,damping=.5,period=2,ridge=.3,als_period=4,mtp=.1)
                for key in CURVES]
    jobs = [(case,cfg,False) for case in ('16flat','32cos','24taper','64cos') for cfg in methods]
    jobs.extend(('64cos',cfg,True) for cfg in [Config()]+methods[4:7])
    solves = algebra()
    measured = pool.map(counted,jobs,1)
    coverage = differences(pool)
    print(encode(dict(source=source(),algebra=solves,spectrum=spectrum(),replay=baseline_replay(),
                      counts=measured,fd=coverage)))


SHAPES = ((768,12,16,24),(2048,24,32,32),(4096,48,32,64),(8192,80,64,64))
LENGTHS = (4096,32768,131072)


def dense_base(d,l,m,v):
    # Reference causal checkpointed Transformer. All body affines, incl FF.
    heads,ff,t,q = d//64,4*d,m*d,128
    edges = heads*m*(m+1)//2
    w = 4*d*d+2*d*ff
    p = l*(w+heads*128)+2*v*d
    fwd = 2*m*w+2*m*(3*d+4)+2*t+m*ff+edges*(4*64+6)+m*heads
    back = 4*m*w+2*m*(5*d+1)+4*t+3*m*ff+edges*(10*64+11)
    lm = m*(6*v*d+d)+(m//q)*v*d+m*(6*v+10+8*d)+2
    cost = l*(2*fwd+back)+lm+15*p+8
    tape = m*(6*d+ff+2+2*heads)
    scratch = max(2*t+m*ff,5*t+2*m-m*(d+ff+1))
    cache = max((l+2)*t+q*(d+1+v),(l-1)*t+tape+max(scratch,3*t))
    return cost,4*p+2*m+cache,3*p


def rectangular(method,p,q,m):
    # General p by q block. Gram convention matches the streamed toy code.
    k = (q,) if method=='BPOLAR' else (p,q)
    gram = 0 if len(k)==1 else m*sum(x*(x+1) for x in k)
    slots = sum(x*x for x in k)
    fac = sum(2*x+3+(chol_ops(x) if method=='BKFAC' else root_ops(x)) for x in k)
    fac += 2*p*q*q if len(k)==1 else 2+3*slots
    apply = 2*p*q*sum(k)+5*p*q+3
    return apply,gram,fac,slots*len(k),slots*(len(k)==2)


def shape_slots(shape,method,refresh):
    """Independently replay peak live tensors by size without materialization."""
    d,h,a,r,v,l,m,z,c,q,tile,size = shape
    leg = l*2*h*(a+r)
    vec = l*(h+2*v)+v
    bank = [(v,c),(v,c),(v,z),(z,d),(z,d)]
    p = leg+vec+sum(x*y for x,y in bank)
    state = leg+4*l*h+2*vec+sum(x*(y+1) for x,y in bank)
    pair = method in CURVES[:2]
    base = p+state+leg*(4 if pair else int(method=='BPOLAR'))
    live = base+p+2*leg*(pair and refresh)
    peaks = []
    def site(*sizes):
        peaks.append(live+sum(sizes))
    site(3*m,v)
    site(3*m,m*d,m*d,q*(d+1),q*z,q*v,q*z)
    site(3*m,2*m*d,3*h*tile)
    nblocks = m//size
    checkpoints = h//2*(1+(m.bit_length()-1)+nblocks+(nblocks.bit_length()-1))
    site(3*m,2*m*d,checkpoints,size*h,size,3*tile*h)
    site(3*m,2*m*d,checkpoints,size*h//2,2*h)
    site(0 if method=='O' else max(a,r)**2*(1 if method=='BKFAC' else 2))
    return p,base,max(peaks)


def reduction(rows,method,index):
    baseline = {r['seed']:r['hits'][index] for r in rows
                if r['case']=='64cos' and r['arm']=='O'}
    test = {r['seed']:r['hits'][index] for r in rows
            if r['case']=='64cos' and r['arm']==method}
    common = [s for s in baseline if baseline[s] and test[s]]
    return [len(common),sum(baseline[s][0] for s in common),sum(test[s][0] for s in common)]


def production(lock_path=None,result_path=None):
    observed = {}
    if result_path:
        lock = load_lock(lock_path)
        results = json.loads(result_path.read_text(encoding='ascii'))
        assert results['lock']==lock['stamp']
        observed = {key:[reduction(results['rows'],key,j) for j in (1,4)] for key in CURVES}
    report = []
    for d,l,a,r in SHAPES:
        for m in LENGTHS:
            v = 32768
            hits = m-min(v,m//2)
            h = d//2
            c = (d//128 if d>=2048 else 8)+max(2,d//512)
            shape = d,h,a,r,v,l,m,d//16,c,128,128,1024
            chord = ledger(Config(),'flat',hits,False,False,shape=shape)
            assert shape_slots(shape,'O',False)==(chord['params'],chord['resident'],chord['peak'])
            for kind in ('Chord','dense'):
                if kind=='Chord':
                    base,peak,res = chord['cost'],chord['peak'],chord['resident']
                    weights = [(k,k,2*l*h//k) for k in (a,r)]
                else:
                    base,peak,res = dense_base(d,l,m,v)
                    weights = [(d,d,4*l),(4*d,d,l),(d,4*d,l)]
                for method in CURVES:
                    blocks = [[num*x for x in rectangular(method,p,q,m)] for p,q,num in weights]
                    fixed,gram,fac,slots,stats = map(sum,zip(*blocks))
                    if kind=='Chord':
                        cfg = Config(method)
                        for refresh in (False,True):
                            spec = ledger(cfg,'flat',hits,refresh,False,shape=shape)
                            assert shape_slots(shape,method,refresh)==(
                                spec['params'],spec['resident'],spec['peak'])
                            assert spec['cost']==base+fixed+refresh*(gram+fac)
                            assert spec['resident']==res+slots and spec['peak']==peak+slots+refresh*stats
                    cycles = {}
                    for period in (1,4,16):
                        f = period*(base+fixed)+gram+fac
                        denom = base*period
                        speeds = []
                        if kind=='Chord' and observed:
                            for _,o,cand in observed[method]:
                                speeds.append(o*denom/(cand*f) if cand else None)
                        cycles[period] = dict(flops=f,base=denom,overhead_pct=100*(f-denom)/denom,
                                              model_speedups=speeds)
                    report.append(dict(kind=kind,d=d,n=m,l=l,method=method,base=base,
                                       fixed=fixed,gram=gram,factor=fac,base_peak=peak,
                                       peak=peak+slots+stats,peak_ratio=(peak+slots+stats)/peak,
                                       resident=res+slots,base_resident=res,cycles=cycles))
    assert len(report)==72
    print(encode(dict(source=source(),hard_mid_J_CE=observed,grid=report)))
def main():
    if not __debug__ or sys.version_info<(3,10) or sys.implementation.name!='cpython':
        sys.exit('Use CPython 3.10+ with assertions')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('freeze','confirm','audit','grid'))
    parser.add_argument('--lock',type=Path)
    parser.add_argument('--results',type=Path)
    parser.add_argument('--workers',type=int,default=8)
    args = parser.parse_args()
    if args.command=='grid':
        return production(args.lock,args.results)
    with mp.Pool(args.workers) as pool:
        if args.command=='freeze':
            freeze(pool)
        elif args.command=='confirm':
            confirm(pool,args.lock)
        else:
            audits(pool)


if __name__=='__main__':
    main()
