#!/usr/bin/env python3
# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord
"""Track C2. Standalone CPython binary64 experiment and rational rig14 scenarios.

Derived from Chord v5-Arch v3 and v5-MoE reference code in this repository.
No reference imports, external libraries, accelerators or training-data downloads.
Use assertions. The report defines the accounting and interpretation.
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
D, H, A, R = 16, 8, 2, 4
V, N, B, L, BUCKETS = 24, 64, 1, 4, 4
CHUNK = 16
INV_D = 1.0/D
EXP, LOG, TANH, SQRT = math.exp, math.log, math.tanh, math.sqrt
SCALAR = float
ZERO = 0.0

TILE, BLOCK, NS = 16, 32, 5
COS = math.cos
STEPS, INTERVAL = 192, 16


SEEDS = ((17,10000),(1001,40000),(2027,70000),(4099,100000),
         (6007,130000),(8191,160000),(15013,250000),(17389,280000))
COPY, WD, SPEED, GMAX = 6.,.01,.4,2.
PHASE = (-.4,0.,.4)
SHIFT = 0.
CODE, SUPPORT = 2,(3,2)
RAMP = .000003
V4 = ('routed',)
ROUTED = V4

def configure_task(task):
    global BANK_RATES
    global V
    if task=='48':
        V = 48
    elif task=='24':
        configure()
    else:
        set_task(task)
    shrink = min(1.,(32/V)**.25)
    BANK_RATES = dict(write=1.5*shrink,read=shrink,head=shrink,proj=.75,inputproj=.8)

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



def endpoint_vjp(ar,dx,seq,wa,wb,powers,cp,length,alpha):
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
            if ar.pack and not any(row[:H]):
                temp[u][:] = [ZERO]*s
                continue
            ar.endrows += 1
            for j in range(H):
                dy[j] = row[j]*alpha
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

def first(ar,x,dx,p,g,z,ids,pi,n,increments,alpha):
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
    f,fb = leg_ops(A)
    k,kb = leg_ops(R)
    wa,wb = p[z+'a'],p[z+'b']
    cp = ar.alloc('endpoints',blocks,s)
    stack = ar.alloc('unfinished up edges',levels,s)
    for seq in range(0,len(x),n):
        if dx is not None and blocks>1:
            endpoint_vjp(ar,dx,seq,wa,wb,powers,cp,length,alpha)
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
                        inc = v*alpha
                        if dx is None:
                            x[i][j] += inc
                        else:
                            x[i][j] -= inc
                            y[t][j] = dx[i][j]
                        if increments is not None:
                            changes.append((inc,math.ulp(x[i][j])))
                if dx is None:
                    ar.free(mid,y)
                    continue
                # Stable gather of row references. The scan below remains dense.
                rows = [j for j,b in enumerate(y) if not ar.pack or any(b)]
                ar.frows += len(rows)
                dt = ar.alloc('leg adjoint',len(rows),H)
                for j,c in zip(rows,dt):
                    for u in range(H):
                        y[j][u] *= alpha
                    kb(mid[j],wb,y[j],g[z+'b'],c)
                ar.free(mid,y)
                ds = ar.alloc('local mixer adjoint',len(rows),H)
                if len(rows)<size:
                    for a in range(size):
                        if a not in rows:
                            for j in range(s):
                                buf[lo+a][s+j] = ZERO
                for a,row,c in zip(rows,ds,dt):
                    t = lo+a
                    fb(buf[t],wa,c,g[z+'a'],row)
                    i = start+t
                    if routed:
                        for slot,r in enumerate(pi[0][i]):
                            if r>=0:
                                ar.fhits += 1
                                pi[3][i][slot] += route_vjp(x[r],dx[r],row,pi[1][i][slot],s)
                    else:
                        r = pi[0][i]
                        if r>=0:
                            a = gates[0][t]
                            ar.fhits += 1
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
    assert d==16 and name=='v5'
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


def sparse_head(y,chunk,p,name,g=None,dy=None):
    common,tail = sparse_shape(D,V,name)
    start,off = 0,common
    dot = dotfun(common) if common<16 else None
    for tok,w in enumerate(p['read']):
        if g is None:
            for x,out in zip(y,chunk):
                total = dot(x,w) if dot else ZERO
                if not dot:
                    for t in range(common):
                        total += x[start+t]*w[t]
                for t in range(tail):
                    total += x[off+(tok+t)%(D-common)]*w[common+t]
                out[tok] = total
        else:
            dw = g['read'][tok]
            for x,out,dx in zip(y,chunk,dy):
                adj = out[tok]
                for t in range(common+tail):
                    j = start+t if t<common else off+(tok+t-common)%(D-common)
                    dw[t] += x[j]*adj
                    dx[j] += w[t]*adj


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


def isleg(name):
    return name[-1] in 'ab' and name[0].isdigit()


def compressed(name):
    return isleg(name) or name in ('write','read','head','inputproj','proj')



# Role factors (effective rates before division by four).
DAMP = .005
LEG_RATES = (.65,1.75,.55)
CTRL_RATES = dict(address=.85,contextQ=1.5,contextK=1.5,boost=1.6)
GATE_RATE, COPY_RATE, SCAN_RATE = 4.,2.,1.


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
    rates = tuple(lr*(s/4) for s in LEG_RATES)
    for name,w in p.items():
        if isleg(name):
            grouped_update(w,g[name],state[name],b1,damp,rates,decay,
                           name.endswith('b'),
                           name[1])
        elif name in BANK_RATES:
            grouped_update(w,g[name],state[name],b1,damp,lr*(BANK_RATES[name]/4),decay)
        else:
            m,v = state[name]
            controller = name in CTRL_RATES and 'address' in p
            c = b2 if controller and opt!='damped' else damp
            factor = (CTRL_RATES[name] if controller else COPY_RATE if name=='boost'
                      else GATE_RATE if name.endswith('gate') else SCAN_RATE)
            eta = lr*(factor/4)
            for row,d,x,y in zip(w,g[name],m,v):
                for j,a in enumerate(d):
                    x[j] = .9*x[j]+a
                    y[j] = .999*y[j]+a*a
                    z = (b1*x[j]+a)/(SQRT(c*y[j])+1e-8)
                    row[j] = decay*row[j]-eta*z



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


def set_task(task):
    global V, PERM, UNDO
    V = 16 if task=='16' else 32
    PERM = list(range(V))
    if task=='shuffle':
        random.Random(20261209).shuffle(PERM)
    UNDO = [PERM.index(t) for t in range(V)]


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
        if i==1 and UNDO[tok] in ((12,13) if V==16 else range(20,24)):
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


def increment_bound(increments,m,active):
    """Exact sum of realized discrepancies and ulps, in 2^-1074 units."""
    total = 0
    assert len(increments)==4*L
    for i in range(2*L):
        tag,fwd = increments[i]
        other,inv = increments[-1-i]
        assert tag==other and len(fwd)==len(inv)==(m if tag.endswith('F') else active)*H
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


def recovered(p):
    mapping = vocabulary()
    def read(token):
        a = p['address'][mapping[token]]
        win = pos = 0
        for size in RADICES:
            win = win*size+max(range(size),key=a[pos:pos+size].__getitem__)
            pos += size
        return mapping.index(win)
    return [sum(read(6+MAPPING[i])==i for i in range(6)),sum(read(i)==i for i in (12,13))]


TOP = 2
BALANCE = .002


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
    lr = eta*(LEG_RATES[2]/4)
    for key in names:
        grouped_update(p[key],g[key],state[key],b1,c,lr,decay,key.endswith('b'))




def heterogeneous(seed,batch,n):
    """Only sequences leave the generator. 38/64 or 77/128 template targets."""
    rng = random.Random(seed)
    out = []
    for _ in range(batch):
        keys = rng.sample(range(8),4)
        facts = dict(zip(keys,rng.choices(range(8,24),[j**-1.2 for j in range(1,17)],k=4)))
        seq = [x for k in keys for x in (k,facts[k])]
        easy = round(.6*n)
        transitions = n-15-easy
        state = rng.randrange(8)
        # Random order of unequal template spans, separated by context changes.
        spans = [4]*(easy//4)
        if easy%4:
            spans.append(easy%4)
        rng.shuffle(spans)
        counts = [1]*len(spans)
        assert transitions>=len(spans)
        for _ in range(transitions-len(spans)):
            counts[rng.randrange(len(spans))] += 1
        for size,count in zip(spans,counts):
            for _ in range(count):
                state = (3*state+rng.choice((0,0,1,2,3,4,5,6,7)))%8
                seq.append(40+state)
            base = 24+4*(state%4)
            seq.extend(range(base,base+size))
        rng.shuffle(keys)
        seq.extend(x for k in keys for x in (k,facts[k]))
        assert len(seq)==n+1 and sum(24<=x<40 for x in seq[1:])==easy
        out.append(tuple(seq))
    return out


def corpus(task,seed,batch=1,n=N):
    maker = semantic if task=='24' else heterogeneous if task=='48' else data
    return maker(seed,batch,n)


def ceilpct(n,pct):
    return (n*pct+99)//100


def head(net,x,p,g,labels,n,metrics,ids,pi,watch):
    """Full CE forward. SEL retains logits until selection, then gathers rows."""
    ar,m = net.ar,len(x)
    select = net.skip and (g is not None or net.objective)
    dx = ar.alloc('d hidden',m,D) if g is not None else None
    dot = dotfun(CODE)
    scale = SCALAR(1.)/m
    loss = ZERO
    stored = None
    if select:
        stored = ar.alloc('loss, copy probability, priority and mask',4,m)
        errors,prob,priority,keep = stored
    for start in range(0,m,m if select else CHUNK):
        end = min(start+(m if select else CHUNK),m)
        count = end-start
        y,inv = norm(ar,x[start:end])
        z = linear(ar,y,p['proj'],'head features')
        chunk = ar.alloc('vocabulary',count,V)
        sparse_head(y,chunk,p,'v5')
        for i,row in enumerate(chunk):
            for j,col in enumerate(p['head']):
                row[j] += dot(z[i],col)
            t = start+i
            if net.sem:
                two = int(pi[0][t][1]>=0)
                gain = BOOST*p['boost'][ids[t]][two]
                for r,a in zip(pi[0][t],pi[1][t]):
                    if r>=0:
                        row[ids[r]] += gain*a
            elif pi[0][t]>=0:
                row[ids[pi[0][t]]] += COPY*p['boost'][ids[t]][0]
            if watch is not None:
                watch.append(tuple(row))
            tok = labels[t]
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
                metrics.observe(t%n,err,hit,tok)
            if dx is None and not select:
                continue
            recip = 1./total
            if select:
                if net.sem:
                    slot = int(pi[1][t][1]>pi[1][t][0])
                    r = pi[0][t][slot]
                else:
                    r = pi[0][t]
                # Model posterior on the reader's proposed successor.
                prob[t] = row[ids[r]]*recip if r>=0 else ZERO
                errors[t] = err
                match = r>=0 and ids[r]==tok
                priority[t] = (0 if prob[t]>.99 else 2) if match else 1
            if dx is not None:
                for j in range(V):
                    row[j] = (row[j]*recip-int(j==tok))*scale
        if select:
            # Stable lower-index tie rule. Python sorting uses reference views.
            order = sorted(range(m),key=(lambda t:(priority[t],errors[t]))
                           if net.protect else errors.__getitem__,reverse=True)
            ar.kept = ceilpct(m,100-net.skip)
            for t in order[:ar.kept]:
                keep[t] = 1
            ar.mask = tuple(keep) if net.audit else None
            ar.confident = sum(a==0 and not k for a,k in zip(priority,keep))
            ar.border = sum(a==2 and not k for a,k in zip(priority,keep))
            if net.objective:
                loss = sum(a for a,k in zip(errors,keep) if k)
        if dx is not None:
            for lo in range(0,count,CHUNK):
                rows = []
                for a in range(lo,min(lo+CHUNK,count)):
                    t = start+a
                    row = chunk[a]
                    if select and not keep[t]:
                        if ar.pack:
                            continue
                        row[:] = [ZERO]*V
                    rows.append(a)
                    dg = g['boost'][ids[t]]
                    if net.sem:
                        two = int(pi[0][t][1]>=0)
                        # Gain is recomputed only at nonempty read sites.
                        if pi[0][t][0]>=0:
                            gain = BOOST*p['boost'][ids[t]][two]
                            ar.headgain += 1
                        for j,r in enumerate(pi[0][t]):
                            if r>=0:
                                ar.hhits += 1
                                dz0 = row[ids[r]]
                                dg[two] += BOOST*dz0*pi[1][t][j]
                                pi[3][t][j] += gain*dz0
                    elif pi[0][t]>=0:
                        ar.hhits += 1
                        dg[0] += COPY*row[ids[pi[0][t]]]
                if not rows:
                    continue
                ar.projs += 1
                ar.maxproj = max(ar.maxproj,len(rows))
                dy = [dx[start+j] for j in rows]
                sy = [y[j] for j in rows]
                ds = [chunk[j] for j in rows]
                dz = ar.alloc('feature adjoint',len(rows),CODE)
                proj_back([z[j] for j in rows],p['head'],g['head'],ds,dz)
                proj_back(sy,p['proj'],g['proj'],dz,dy)
                ar.free(dz)
                sparse_head(sy,ds,p,'v5',g,dy)
                norm_back(sy,[[inv[0][j] for j in rows]],dy)
        ar.free(z,chunk,y,inv)
    ar.free(stored)
    return loss*scale,dx


def rank_score(x):
    return 0. if abs(x)<=1e-12 else x


class Net:
    def __init__(self,task,moe,seed,depth,skip=0,protect=False,cap=100,e=8,blank=False):
        global L
        self.depth = L = depth
        configure_task(task)
        self.task,self.sparse,self.sem = task,moe,task=='24'
        self.e,self.k = (e,2) if moe else (0,0)
        self.skip,self.protect,self.cap = skip,protect,cap
        self.ar = ar = Arena()
        ar.pack = True
        self.audit = self.objective = self.training = False
        self.logging = self.active = None
        self.caught = self.family_until = 0
        self.raw_children = False
        self.t,self.prefix = 0,SCALAR(1.)
        self.sched,self.base = 'flat',SCALAR(0.)
        self.af = [1./L]*L
        self.ag = [1./L]*L
        self.p = p = {}
        self.state,self.common = {},{}
        rng = random.Random(seed)

        def matrix(key,n,w,scale):
            rows = p[key] = ar.alloc(key,n,w)
            if not blank:
                for row in rows:
                    for j in range(w):
                        row[j] = SCALAR(rng.gauss(0.,scale))

        def legs(key):
            matrix(key+'a',H,R,R**-.5)
            matrix(key+'b',H,A,A**-.5)

        for name,std in (('write',.35),('read',D**-.5)):
            p[name] = ar.alloc(name,V,sum(SUPPORT))
            if not blank:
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
        for i in range(L):
            z = str(i)
            legs(z+'F')
            if not moe:
                legs(z+'G')
            scan = p[z+'scan'] = ar.alloc('scan',2,H//2)
            if not blank:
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
            if not blank:
                for q,b in zip(p['contextQ'],p['contextK']):
                    for j,val in enumerate(q):
                        b[j] = SCALAR(3.*val)
        p['boost'] = ar.alloc('boost',V,2 if self.sem else 1)
        self.names = []
        if moe:
            for i in range(L):
                z = str(i)
                rng = random.Random(seed+500000+100*i)
                matrix(z+'router',e,H,H**-.5)
                layer = []
                for j in range(e):
                    key = z+'G'+str(j)
                    legs(key)
                    layer.append((key+'a',key+'b'))
                self.names.append(layer)
        if cap<100:
            rng = random.Random(seed+700000)
            for i in range(L):
                matrix(str(i)+'depth',1,H,.05)
        self.params = ar.live
        for key,w in p.items():
            n,d = len(w),len(w[0])
            m = ar.alloc('moment',n,d)
            var = ar.alloc('group variance',1,n) if compressed(key) else ar.alloc('variance',n,d)
            self.state[key] = m,var
            if not (moe and isleg(key) and len(key)>3):
                self.common[key] = w
        self.states = ar.live-self.params
        if moe:
            self.last_step,self.visits,self.snapshot,self.bias = (ar.alloc(label,L,e)
                for label in ('clock','events','prefix snapshot','bias'))
            for i in range(L):
                for j in range(e):
                    self.last_step[i][j] = self.visits[i][j] = 0
                    self.snapshot[i][j] = SCALAR(1.)
                    if not blank:
                        self.bias[i][j] = SCALAR(.000137*(j+1))
        self.resident = ar.live
    def factor(self,i,j):
        gap = self.t-self.last_step[i][j]
        assert gap>=0
        return idle_factor(self.sched,self.base,gap,self.prefix,self.snapshot[i][j])

    def activate(self,i,j):
        # Called exactly once, *before* first expert use on the current step.
        if self.sparse and self.last_step[i][j]<self.t:
            rescale((self.p[key] for key in self.names[i][j]),self.factor(i,j))
            self.caught += 1

    def view(self):
        """Read-only logical snapshot for evaluation, outside the training budget."""
        p = self.p.copy()
        if self.sparse:
            for i,layer in enumerate(self.names):
                for j,pair in enumerate(layer):
                    if self.last_step[i][j]<self.t:
                        for key in pair:
                            p[key] = [row.copy() for row in p[key]]
                        rescale([p[key] for key in pair],self.factor(i,j))
        return p

    def second(self,p,g,x,dx,i,n,increments):
        ar,e,k,z = self.ar,self.e,self.k,str(i)
        f,fb = leg_ops(A)
        b,bb = leg_ops(R)
        dot = dotfun(H)
        back = dx is not None
        if increments is not None:
            changes = []
            increments.append((z+'G',changes))
        mod = self.cap<100
        if mod:
            controller = p[z+'depth'][0]
            route = ar.alloc('local depth score and permutation',2,n)
            scores,order = route
        if k:
            routing = ar.alloc('expert logits and ranks',2,e)
            logits,ranks = routing
            mix = ar.alloc('selection, weights and adjoints',3,k)
            sel,prob,dp = mix
            router = p[z+'router']
            keys = self.names[i]
            bias = self.bias[i]
        shared = z+'Ga',z+'Gb'
        workspace = ar.alloc('G token',2*(1+k)+3,H)
        mid,out = workspace[:1+k],workspace[1+k:2+2*k]
        total,dy,dt = workspace[-3:]
        for start in range(0,len(x),n):
            if mod:
                for a in range(n):
                    scores[a] = TANH(dot(controller,x[start+a]))
                order[:] = sorted(range(n),key=lambda j:rank_score(scores[j]),reverse=True)
                take = ceilpct(n,self.cap)
                # Visit in row order. The mask dies before the next shear.
                rows = sorted(order[:take])
                if self.logging is not None:
                    self.logging.append((back,i,-1-start,tuple(rows)))
            else:
                rows = range(n)
            for a in rows:
                t = start+a
                row = x[t]
                if k:
                    for j,w in enumerate(router):
                        logits[j] = TANH(dot(w,row))
                        # Identical sibling biases can tie at an all-zero
                        # input. Only selection has a deadband, never mixing.
                        rank = logits[j]
                        if self.family_until and not self.raw_children and abs(rank)<=1.e-12:
                            rank = ZERO
                        ranks[j] = rank+bias[j]
                    if self.t<self.family_until:
                        # First 16 post-lift events: one child per parent.
                        # Tiny priority perturbation only, never in mixture logits.
                        for j in range(2):
                            preferred = 4*j+2*int(row[2*j]>1e-12)+int(row[2*j+1]>1e-12)
                            ranks[preferred] += 2.**-30
                            sel[j] = max(range(4*j,4*j+4),key=ranks.__getitem__)
                        sel.sort(key=ranks.__getitem__,reverse=True)
                    else:
                        sel[:] = sorted(range(e),key=ranks.__getitem__,reverse=True)[:k]
                    if not back and self.training:
                        counts = self.active[i]
                        for j in sel:
                            if not counts[j]:
                                self.activate(i,j)
                            counts[j] += 1
                    if self.logging is not None:
                        self.logging.append((back,i,t,tuple(sorted(sel))))
                    peak = max(logits[j] for j in sel)
                    mass = ZERO
                    for l,j in enumerate(sel):
                        prob[l] = EXP(logits[j]-peak)
                        mass += prob[l]
                    inv = 1./mass
                    for l in range(k):
                        prob[l] *= inv
                for l in range(k+1):
                    ka,kb = keys[sel[l-1]] if l else shared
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
                alpha = self.ag[i]
                if mod:
                    alpha *= 1.+scores[a]
                for j,v in enumerate(total):
                    inc = alpha*v
                    if back:
                        row[H+j] -= inc
                    else:
                        row[H+j] += inc
                    if increments is not None:
                        changes.append((inc,math.ulp(row[H+j])))
                if not back or (ar.pack and not any(dx[t][H:])):
                    continue
                ar.grows += 1
                src = dx[t]
                for j in range(H):
                    dy[j] = alpha*src[H+j]
                if mod:
                    dr = dot(total,src[H:])*self.ag[i]*(1.-scores[a]*scores[a])
                    dw = g[z+'depth'][0]
                    for j,v in enumerate(controller):
                        dw[j] += dr*row[j]
                        src[j] += dr*v
                if k:
                    mu = ZERO
                    for l in range(k):
                        dp[l] = dot(dy,out[l+1])
                        mu += prob[l]*dp[l]
                    for l,j in enumerate(sel):
                        dl = prob[l]*(dp[l]-mu)
                        dr = dl*(1.-logits[j]*logits[j])
                        dw = g[z+'router'][j]
                        for c,u in enumerate(router[j]):
                            dw[c] += dr*row[c]
                            src[c] += dr*u
                for l in range(k+1):
                    ka,kb = keys[sel[l-1]] if l else shared
                    vals = out[l]
                    for j,v in enumerate(vals):
                        dt[j] = ZERO
                        value = dy[j]*(1.-v*v)
                        vals[j] = prob[l-1]*value if l else value
                    bb(mid[l],p[kb],vals,g[kb],dt)
                    fb(row,p[ka],dt,g[ka],src)
        if k:
            ar.free(routing,mix)
        if mod:
            ar.free(route)
        ar.free(workspace)

    def model(self,p,g,batch,metrics=None,trace=None,probe=False,increments=None,
              aux=False,log=None,watch=None):
        global L
        L = self.depth
        ar = self.ar
        n = len(batch[0])-1
        m = n*len(batch)
        ar.endrows = ar.frows = ar.fhits = ar.grows = 0
        ar.maxproj = ar.hhits = ar.projs = ar.headgain = ar.confident = ar.border = 0
        ar.kept = m
        tokens = ar.alloc('ids and labels',2,m)
        ids,labels = tokens
        for b,seq in enumerate(batch):
            ids[b*n:b*n+n],labels[b*n:b*n+n] = seq[:-1],seq[1:]
        pi = greedy(ar,p,ids,n,log=log) if self.sem else plan(ar,ids,n)
        boundary = ar.live
        x = ar.alloc('residual',m,D)
        embed(x,p,ids,probe,n,'v5')
        capture(trace,x)
        for i in range(L):
            first(ar,x,None,p,None,str(i)+'F',ids,pi,n,increments,self.af[i])
            self.second(p,None,x,None,i,n,increments)
            assert ar.live-boundary==m*D
            capture(trace,x)
        loss,dx = head(self,x,p,g,labels,n,metrics,ids,pi,watch)
        if g is not None:
            assert ar.live-boundary==2*m*D
            for i in reversed(range(L)):
                self.second(p,g,x,dx,i,n,increments)
                first(ar,x,dx,p,g,str(i)+'F',ids,pi,n,increments,self.af[i])
                assert ar.live-boundary==2*m*D
                capture(trace,x)
            embed_back(dx,p,g,ids,'v5')
            ar.free(dx)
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

    def step(self,batch,base,sch,checking=False):
        global SHIFT,L
        L = self.depth
        self.sched,self.base = sch,base
        ar,p = self.ar,self.p
        n = len(batch[0])-1
        m = n*len(batch)
        t = self.t+1
        hits = volume(batch,'routed',p,t) if self.sem else matches(batch)
        ar.begin(self.resident)
        if self.sparse:
            self.active = ar.alloc('loads',L,self.e)
            for row in self.active:
                for j in range(self.e):
                    row[j] = 0
        self.caught = 0
        self.training = True
        g = gradients(ar,p)
        SHIFT = PHASE[t%3]
        if self.audit:
            self.logging = []
        try:
            loss = self.model(p,g,batch,aux=True)
        finally:
            self.training = False
            SHIFT = 0.
        if self.audit:
            compare_routes(self.logging)
            self.logging = None
        before = Count.ops
        eta = schedule(base,t,sch)
        path_update(self.common,g,self.state,eta,t,'opt')
        events = 0
        if self.sparse:
            self.prefix *= 1.-eta*WD
            for i,counts in enumerate(self.active):
                target = len(batch)*ceilpct(n,self.cap)*self.k
                assert sum(counts)==target
                for j,c in enumerate(counts):
                    self.bias[i][j] += BALANCE*((c*self.e<target)-(c*self.e>target))
                    if c:
                        events += 1
                        self.last_step[i][j] = t
                        self.visits[i][j] += 1
                        self.snapshot[i][j] = self.prefix
                        event_pair(p,g,self.state,self.names[i][j],eta,self.visits[i][j])
        ar.free(*g.values(),self.active)
        self.active = None
        spec = ledger(self,n,len(batch),hits,events,self.caught,sch)
        self.t = t
        assert math.isfinite(loss) and ar.live==self.resident
        assert (self.params,self.states,ar.peak)==(spec['params'],spec['state'],spec['peak']),(
            self.task,ar.at_peak,ar.peak,self.params,self.states,spec)
        if checking:
            assert before==spec['model'],(before,before-spec['model'],spec)
            assert Count.ops-before==spec['update'],(Count.ops-before,Count.ops-before-spec['update'],spec)
        return loss,spec

def schedule(base,t,sch):
    if sch=='taper':
        return base*min(SCALAR(1.),SCALAR(129-t)/32)
    return rate(base,t,sch=='cos')


def certificate(net,raw=False):
    n,r = 4,4*D
    p,ar = net.view(),net.ar
    trace,inc = [],[]
    g = gradients(ar,p)
    net.logging = []
    net.model(p,g,[(0,1,0,1,0)]*r,trace=trace,probe=True,increments=inc)
    if raw:
        fwd = {(i,t):sel for back,i,t,sel in net.logging if not back}
        inv = {(i,t):sel for back,i,t,sel in net.logging if back}
        mismatches = sum(fwd.get(key)!=inv.get(key) for key in set(fwd)|set(inv))
    else:
        compare_routes(net.logging)
    net.logging = None
    ar.free(*g.values())
    assert ar.live==net.resident and r==64 and all(
        a==float(i==j) for i in range(r) for j,a in
        enumerate(v for row in trace[0][i*n:(i+1)*n] for v in row))
    exact = increment_bound(inc,r*n,r*ceilpct(n,net.cap))
    errors = []
    for i in range(L):
        err2 = sum((units(a)-units(b))**2 for x,y in zip(trace[i],trace[2*L-i])
                   for a,b in zip(x,y))
        assert err2<exact**2
        errors.append(math.sqrt(float(Fraction(err2,1<<2148))))
    bound = upper(Fraction(exact,1<<1074))
    delta = bound/8
    if raw:
        return [mismatches,delta]
    assert Fraction(delta)*(8<<1074)>=exact and delta<1.e-12
    # Odd integer * 2^exponent, lossless even with subnormals.
    shift = (exact&-exact).bit_length()-1
    return [max(errors),bound,delta,bit_bound(delta),hex(exact>>shift),shift-1074]


def compare_routes(log):
    forward = {(i,t):sel for back,i,t,sel in log if not back}
    reverse = {(i,t):sel for back,i,t,sel in log if back}
    assert forward==reverse
    return forward

def encode(obj):
    return json.dumps(obj,separators=(',',':'),sort_keys=True,allow_nan=False)


def emit(obj):
    print(encode(obj),flush=True)



def ledger(net,n,b,hits,events,caught,sch):
    """Integer arithmetic counts from shapes, hits and measured support sizes."""
    m,d,h,v,l = n*b,D,H,V,net.depth
    e,k,s = net.e,net.k,h//2
    ar = net.ar
    mod = int(net.cap<100)
    a = b*ceilpct(n,net.cap)
    t,w = m*d,h*(R+A)
    q = m if net.skip else min(m,CHUNK)
    scratch = (2*e+3*k+(2*(1+k)+3)*h)+2*n*mod
    gfw = e*(2*h+2)+4*k+int(k>0)+(k+1)*(2*w+h)+2*k*h+2*h
    if e and net.t<net.family_until:
        gfw += 2
    gbw = h+k*(2*h+4)+k*(3+4*h)+(k+1)*(3*h+4*w)+k*h
    gops = 2*l*(a*(gfw+2*mod)+mod*m*(2*h+1))+ar.grows*(gbw+mod*(6*h+4))
    c = sum(SUPPORT)
    bank = v*(2*c+CODE)+2*CODE*d
    lm = m*(6*v+10+8*d)+2
    lm += m*(6*v*c+2*c+v+6*CODE*(v+2*d)+CODE)+ar.projs*CODE*(v+d)
    skip = m-ar.kept if ar.pack else 0
    lm -= skip*(5*d+1+4*c*v+4*CODE*(v+d))
    head_live = 2*t+q*(d+1+v+CODE)+ar.maxproj*CODE+4*m*bool(net.skip)
    if net.sem:
        one,two,cand,pairs,*_ = hits
        hits = one+two
        j = len(RADICES)
        vectors = 2*l*s+v*(WIDTH+2)+(2*v+1)*U
        ctrl = (10*U+11)*two+m+2*hits+5*ar.hhits+ar.headgain
        ctrl += 1+m*(7*WIDTH+j+7)+cand*(3*j+3)+pairs*(14*U+19)
        lm += one*bool(net.skip)
    else:
        ctrl = 2*(hits+ar.hhits)
        vectors = l*(2*s+2*v)+v
        lm += hits*bool(net.skip)
    trunk = l*w+vectors
    p = n.bit_length()-1
    links = b*(2*n-2-p)
    fwd = 2*m*w+2*m*h+s*(p+8+m+2*links)+hits*(2*s if net.sem else 4+s)
    back = (4*w+h)*ar.frows+l*s*(2*links+4*m+2*(m-b)+14)
    back += ar.fhits*(4*s+(1 if net.sem else 5))
    size = min(n,BLOCK)
    j,u = n//size,size.bit_length()-1
    extra = ar.endrows*(h+2*h*A+2*s*R)+b*l*2*s*(j-1)*(size-1-u)
    body = 2*l*fwd+back+extra+gops
    branch = (p+j+p-u+1)*s+size*(h+int(not net.sem))+3*min(size,TILE)*h
    live = max(head_live,2*t+max(branch,scratch))
    cache = max(2*v+4*m,8*v+WIDTH,6*m+live) if net.sem else m+max(v,live)
    params = bank+trunk+l*((e+mod)*h+(1+e)*w)
    active = params-l*(e-k)*w
    catch = caught*(w+(3 if sch=='flat' else 1))
    scalar = vectors+l*(e+mod)*h
    rows = 3*v+2*CODE+2*h*l*(2+e)
    state = params+scalar+rows
    num = bank+w*l*2
    groups = 3*v+2*CODE+4*h*l
    opt = 15+4*l+10+(l+4 if net.sem else 2*l+1)+(mod+bool(e))*l
    opt += 14*scalar+9*num+5*groups
    if e:
        opt += 3+events*(15+9*w+10*h)
    opt += l*e+{'flat':0,'cos':5,'taper':2}[sch]
    peak = 2*params+state+5*l*e+2*m+cache
    return dict(params=params,active=active,state=state,peak=peak,model=body+lm+ctrl+catch,
                update=opt,events=events,caught=caught,network=body+lm+ctrl,
                keep=ar.kept,f=ar.frows,g=ar.grows,fg=m*l,gg=a*l,
                confident=ar.confident,border=ar.border)


def counted(case):
    global SCALAR,ZERO,EXP,LOG,TANH,SQRT,COS
    task,moe,skip,cap,n = case
    saved = SCALAR,ZERO,EXP,LOG,TANH,SQRT,COS
    try:
        SCALAR,ZERO = Count,Count(0.)
        def wrap(f):
            return lambda x:Count.op(f(x))
        EXP,LOG,TANH,SQRT,COS = map(wrap,saved[2:])
        net = Net(task,moe,303,4,skip,True,cap)
        log = []
        for i in range(2):
            batch = [s[:n+1] for s in corpus(task,20001+i,1,max(64,n))]
            Count.ops = Count.loads = Count.stores = Count.integers = 0
            loss,spec = net.step(batch,Count(.04),'taper' if net.sem else 'flat',True)
            log.append([Count.ops,spec['events'],spec['caught']])
        return [case,log,spec['params'],spec['peak'],spec['network']]
    finally:
        SCALAR,ZERO,EXP,LOG,TANH,SQRT,COS = saved


def lift(net,split=True):
    """Out-of-place copy. No data arithmetic. Zero final legs open new paths."""
    assert not net.sparse or net.e==2
    assert net.ar.live==net.resident
    new = Net(net.task,net.sparse,0,2*net.depth,net.skip,net.protect,net.cap,8,True)
    new.t,new.prefix,new.sched,new.base = net.t,net.prefix,net.sched,net.base
    new.audit = net.audit
    if net.sparse:
        new.family_until = net.t+16
    inherited = 0
    for key,mat in new.p.items():
        source = key
        old = True
        if key[0].isdigit():
            i = int(key[0])
            j = i//2
            role = key[1:]
            isg = role.startswith(('G','router','depth'))
            old = i%2==int(isg and split)
            if role[0]=='G' and len(role)==3:
                role = 'G'+str(int(role[1])//4)+role[2]
            source = str(j)+role
        for dest,orig in zip((mat,*new.state[key]),(net.p[source],*net.state[source])):
            for r,row in enumerate(dest):
                src = orig[r//4 if key.endswith('router') else r]
                if old or (dest is mat and not (isleg(key) and key[-1]=='b')):
                    row[:] = src
                    assert row==src and row is not src
                    if dest is not mat:
                        inherited += len(row)
                else:
                    assert not any(row)
    for i in range(new.depth):
        j = i//2
        if i%2==0:
            new.af[i] = net.af[j]
        if i%2==int(split):
            new.ag[i] = net.ag[j]
        if net.sparse:
            for c in range(8):
                new.bias[i][c] = net.bias[j][c//4]
                if i%2==int(split):
                    for dst,src in ((new.visits,net.visits),(new.last_step,net.last_step),
                                    (new.snapshot,net.snapshot)):
                        dst[i][c] = src[j][c//4]
                        assert dst[i][c]==src[j][c//4]
                else:
                    new.last_step[i][c],new.snapshot[i][c] = net.t,net.prefix
    assert inherited>=net.states
    return new,inherited


def boundary(old,new,batch):
    x,y = [],[]
    a = old.model(old.view(),None,batch,watch=x)
    b = new.model(new.view(),None,batch,watch=y)
    assert x==y and a==b
    return abs(a-b),max(abs(u-v) for row,col in zip(x,y) for u,v in zip(row,col))


class HeteroMetrics:
    def __init__(self,n):
        self.n = n
        self.total = self.right = 0
        self.loss = [0.,0.]
        self.count = [0,0]

    def observe(self,t,loss,correct,tok):
        if t>=self.n-8 and t%2:
            self.total += 1
            self.right += correct
        j = int(24<=tok<40)
        self.loss[j] += loss
        self.count[j] += 1


def evaluate(net,batch):
    n = len(batch[0])-1
    metrics = (AliasMetrics(batch) if net.sem else HeteroMetrics(n)
               if net.task=='48' else Metrics(n))
    loss = net.model(net.view(),None,batch,metrics)
    assert net.ar.live==net.resident and math.isfinite(loss)
    if net.task=='48':
        counts = [[metrics.total,metrics.right]]
        assert metrics.total==4*len(batch)
        detail = [a/b for a,b in zip(metrics.loss,metrics.count)]
        good = loss<=1.05 and metrics.total==metrics.right
    elif net.sem:
        counts = [r[:2] for r in metrics.rows[:3]]
        good = all(a==b for a,b in counts)
        detail = metrics.result(loss)[1:4]
    else:
        vals = metrics.result(loss)
        counts = [[metrics.num[0],metrics.correct[0]]]
        good = qualifies(vals,1.03 if net.task=='16' else 2.,V)
        detail = vals[1:5]
    return dict(ce=loss,rec=counts,ok=good,detail=detail)


def samples(task,off,pilot=False):
    if pilot:
        return corpus(task,30000,8),corpus(task,31000,8),corpus(task,32000,6,128)
    sem = task=='24'
    val = corpus(task,off+5000,8)
    short = corpus(task,off+(160000 if sem else 6000),24)
    long = corpus(task,off+(180000 if sem else 7000),12 if sem or task=='48' else 6,128)
    return val,short,long


def trial(job):
    task,moe,depth,arm,base,seed,off = job
    pilot = seed==303
    growing = 'G' in arm
    skip = int(arm[1:3]) if arm[0] in 'PS' else 0
    cap = int(arm[1:3]) if arm[0]=='M' else 100
    net = Net(task,moe,seed,depth//2 if growing else depth,skip,arm[0]=='P',cap,2 if growing else 8)
    val,short,long = samples(task,off,pilot)
    steps = 128 if net.sem else STEPS
    h = hashlib.sha256()
    milestones = {'16':(1.22,1.03),'32':(2.,1.8),'24':(1.3,1.2),'48':(1.2,1.05,1.)}[task]
    hits = [None]*(1+len(milestones))
    curve = []
    phases = [0,0,0]
    totals = Counter()
    work = peak = 0
    crossing = release = None
    for t in range(1,steps+1):
        if growing and t==steps//2+1:
            new,inherited = lift(net)
            crossing = [*boundary(net,new,val[:1]),inherited]
            peak = max(peak,net.resident+new.resident)
            net = new
        if t==net.family_until and net.sparse:
            # Frozen-weight jump at the *next* evaluation after this update
            # measured below by toggling the one-child constraint.
            release = True
        loss,s = net.step(corpus(task,off+t),base,'taper' if net.sem else 'flat')
        h.update(struct.pack('>d',loss))
        cost = s['model']+s['update']
        work += cost
        phases[2 if growing and t>steps//2 else 0] += cost
        peak = max(peak,s['peak'])
        for k in ('network','update','events','caught','keep','f','g','fg','gg','confident','border'):
            totals[k] += s[k]
        if release is True:
            after = net.model(net.view(),None,val[:1])
            net.family_until += 1
            before = net.model(net.view(),None,val[:1])
            net.family_until -= 1
            release = after-before
        if t%INTERVAL==0:
            result = evaluate(net,val)
            correct = all(a==b for a,b in result['rec'])
            flags = [result['ok']]+[correct and result['ce']<=goal for goal in milestones]
            curve.append([t,work,result['ce'],sum(a-b for a,b in result['rec'][:2]),int(result['ok'])])
            for j,ok in enumerate(flags):
                if ok and hits[j] is None:
                    hits[j] = [t,work]
    assert sum(phases)==work
    if net.family_until:
        net.raw_children = True
        totals['raw_routes'],totals['raw_delta'] = certificate(net,True)
        net.raw_children = False
    return dict(case=job,work=work,counts=totals,peak=peak,params=s['params'],phases=phases,
                active=s['active'],state=s['state'],hits=hits,curve=curve,release=release,
                lift=crossing,final=result,short=evaluate(net,short),long=evaluate(net,long),
                recovered=recovered(net.p) if net.sem else None,train=h.hexdigest(),
                future=future_test(net,val[:2]),cert=certificate(net))


def pilots():
    return [('48',moe,4,arm,.09,303,20000) for moe in (0,1) for arm in
            ('B','S35','S50','S65','P35','P50','P65','M50','M65','G')]

def future_test(net,batch):
    """Replace only the second half, compare the unchanged prefix logits."""
    n = len(batch[0])-1
    x,y = [],[]
    other = [a[:n//2]+b[n//2:] for a,b in zip(batch,batch[1:]+batch[:1])]
    p = net.view()
    net.model(p,None,batch,watch=x)
    net.model(p,None,other,watch=y)
    change = [max(abs(a-b) for a,b in zip(row,col)) for i,(row,col) in enumerate(zip(x,y))
              if i%n<n//2]
    if net.cap==100:
        assert max(change)==0.
    return [sum(a>0 for a in change),len(change),max(change)]


def cases():
    for task in ('16','32','24','48'):
        for moe in (0,1):
            for depth in ((4,6) if task=='48' else (4,)):
                base = {'16':.125,'24':.115,'32':.125 if moe else .09,'48':.09}[task]
                for arm in ('B','S35','P35','M50' if moe else 'M65','G','S35G'):
                    yield task,moe,depth,arm,base


PLAN = tuple(cases())


def distinct(task):
    configure_task(task)
    seen = set()
    for seed,off in SEEDS+(((303,20000),) if task=='48' else ()):
        def add(batch):
            for seq in batch:
                assert seq[:64] not in seen
                seen.add(seq[:64])
        for t in range(1,1+(128 if task=='24' else STEPS)):
            add(corpus(task,off+t))
        for group in samples(task,off,seed==303):
            add(group)
    return len(seen)


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def lock():
    prefix = Path(__file__).read_bytes().split(b'\n# END OF EXPERIMENT\n')[0]
    return dict(plan=PLAN,seeds=SEEDS,pilot=pilots(),prefix=digest(prefix),
                samples={task:distinct(task) for task in ('16','32','24','48')})


def run_training(mode,pool):
    jobs = pilots() if mode=='pilot' else [
        (*case,*seed) for case in PLAN if (case[0]=='48')==(mode=='hetero')
        for seed in SEEDS]
    for item in pool.imap(trial,jobs,1):
        emit(item)


# END OF EXPERIMENT
FROZEN = '19c7f9b63409b40c98e7b0f6762c0b95e7d9c13cbac84b894fdd7b5df5f7bfb1'

# Each physical coefficient gets its own five-point test. The seed, witness
# and step ladder are deterministic. Only stable cells are differentiable.
def fd_job(case):
    global BLOCK
    task,moe,depth,part = case
    original,BLOCK = BLOCK,2
    net = Net(task,moe,303,depth,35,part%2==1,65 if part%2 else 50)
    ar,p = net.ar,net.p
    net.audit = net.objective = True
    if net.sem:
        for t,row in enumerate(p['address']):
            cell,off = (t+1)%V,WIDTH
            for r in reversed(RADICES):
                off -= r
                for j in range(r):
                    row[off+j] = .35*(j==cell%r)+.01*row[off+j]
                cell //= r
    for row in p['boost']:
        row[:] = [.35,.55][:len(row)]
    groups = {}
    for key,w in p.items():
        for i,row in enumerate(w):
            for j in range(len(row)):
                t = i%V
                if key.endswith('gate'):
                    t = (j-2*i)%V
                elif key[0].isdigit() or key in ('inputproj','proj'):
                    t = (i+3*j)%16
                if t%8!=part:
                    continue
                pair = (i//2 if key.endswith('router') else int(key[2])//2
                        if isleg(key) and len(key)>3 else t%4)
                groups.setdefault((t,pair),[]).append((key,i,j))
    worst = absolute = 0.
    where = None
    changes = probes = weak = 0
    per = Counter()
    for (t,pair),coords in groups.items():
        if moe:
            for bias in net.bias:
                for j in range(net.e):
                    bias[j] = 2.1 if j//2==pair else -2.1
        for attempt in range(48):
            # Rotate fillers and outcomes until masked CE has a nonflat
            # witness. The first pattern also exercises BOS context keys.
            a,u,v = (t+1)%V,(t+2)%V,(t+3+attempt)%V
            seq = (a,u,t,a,v,t,t,t,(u+attempt)%V)
            if attempt:
                rng = random.Random(100000*t+attempt)
                vals = [rng.randrange(V) for _ in range(9)]
                seq = rng.choice(((t,u,t,v,t,a,t,vals[1],vals[2]),
                                  (a,u,t,a,v,t,t,t,vals[2]),
                                  (a,u,t,a,v,t,a,t,vals[3]),
                                  (t,u,vals[2],t,v,t,t,u,vals[3]),
                                  (a,u,t,a,v,t,t,u,t)))
                if net.sem and attempt%2:
                    seq = (a,vals[0],t,vals[2],a,vals[4],t,vals[5],vals[6])
            g = gradients(ar,p)
            cells,net.logging = [],[]
            net.model(p,g,[seq],aux=True,log=cells)
            chosen = compare_routes(net.logging)
            mask = ar.mask
            assert sum(mask)==6
            next_coords = []
            for key,i,j in coords:
                target = g[key][i][j]
                assert math.isfinite(target)
                if abs(target)<(1e-5 if attempt<4 else 2.e-7):
                    weak += 1
                    next_coords.append((key,i,j))
                    continue
                row = p[key][i]
                old = row[j]
                def value(delta):
                    nonlocal probes
                    row[j] = old+delta
                    new,net.logging = [],[]
                    loss = net.model(p,None,[seq],aux=True,log=new)
                    probes += 1
                    same = new==cells and ar.mask==mask and {
                        (l,u):s for _,l,u,s in net.logging}==chosen
                    return loss,same
                h = .001 if abs(target)>1.e-5 else .003
                for _ in range(6):
                    results = [value(q*h) for q in (1,-1,2,-2)]
                    row[j] = old
                    if all(same for _,same in results):
                        break
                    changes += 1
                    h *= .25
                else:
                    next_coords.append((key,i,j))
                    continue
                if h*abs(target)<3.e-10:
                    next_coords.append((key,i,j))
                    continue
                x,y,z,w = (r[0] for r in results)
                est = (8*(x-y)-(z-w))/(12*h)
                err = abs(target-est)
                rel = err/max(abs(est),abs(target))
                assert math.isfinite(rel) and rel<1.e-5,(case,key,i,j,target,est,h,rel)
                if rel>worst:
                    worst,where = rel,(key,i,j,target,est,h)
                absolute = max(absolute,err)
                per[key] += 1
            ar.free(*g.values())
            assert ar.live==net.resident
            coords = next_coords
            if not coords:
                break
        assert not coords,(case,t,pair,coords)
    BLOCK = original
    return worst,absolute,where,per,probes,changes,weak


def differences(pool):
    for task,moe,d in [(t,m,l) for t,m,l,a,_ in PLAN if a=='B']:
        net = Net(task,moe,303,d,35,False,50)
        expected = Counter({k:len(w)*len(w[0]) for k,w in net.p.items()})
        results = pool.map(fd_job,[(task,moe,d,j) for j in range(8)])
        actual = sum((r[3] for r in results),Counter())
        assert actual==expected and sum(actual.values())==net.params
        worst = max(results,key=lambda r:r[0])
        emit(dict(case=[task,moe,d],coefficients=net.params,passed=sum(actual.values()),
                  relative=worst[0],absolute=max(r[1] for r in results),where=worst[2],
                  evaluations=sum(r[4] for r in results),crossings=sum(r[5] for r in results),
                  weak=sum(r[6] for r in results),per=actual))


def packed_check(job):
    task,moe,depth,skip,cap,protect,n = job
    net = Net(task,moe,303,depth,skip,protect,cap)
    net.audit = True
    for j in range(3):
        net.step(corpus(task,20001+j),.09,'flat')
    p,ar = net.view(),net.ar
    batch = corpus(task,30000,1,n)
    def grad(pack):
        ar.pack = pack
        g = gradients(ar,p)
        net.logging = []
        value = net.model(p,g,batch,aux=True)
        routes = compare_routes(net.logging)
        vec = [v for mat in g.values() for row in mat for v in row]
        ar.free(*g.values())
        assert ar.live==net.resident and len(vec)==net.params
        return vec,value,routes,ar.mask,ar.frows,ar.grows
    x,y = grad(True),grad(False)
    assert x[1:4]==y[1:4]
    diff = max(abs(a-b) for a,b in zip(x[0],y[0]))
    assert diff<1.e-14 and x[4]<=y[4] and x[5]<=y[5]
    assert y[4:]==(n*depth,ceilpct(n,cap)*depth)
    exact = all(struct.pack('>d',a)==struct.pack('>d',b) for a,b in zip(x[0],y[0]))
    return dict(case=job,error=diff,bitwise=exact,checked=net.params,kept=sum(x[3]),
                packed=x[4:],full=y[4:])


def lift_check(job):
    task,moe,d,split = job
    net = Net(task,moe,303,d//2,35,False,65,2)
    net.audit = True
    for t in range(1,5):
        net.step(corpus(task,20000+t),.09,'flat')
    pre = certificate(net)
    new,count = lift(net,split)
    batch = corpus(task,30000,2,128)
    change = boundary(net,new,batch)
    post = certificate(new)
    naive = None
    if moe:
        new.family_until = 0
        naive = new.model(new.view(),None,batch)-net.model(net.view(),None,batch)
        assert abs(naive)>1.e-14
        new.family_until = net.t+16
    loss,spec = new.step(corpus(task,20005),.09,'flat')
    return dict(case=job,delta=change,naive=naive,inherited=count,old=net.states,
                post_loss=loss,pre=pre,post=post,first=spec)


def tie_check():
    net = Net('16',False,303,4,0,False,50)
    ar = net.ar
    row = net.p['0depth'][0]
    row[:] = [0.]*H
    def read(w):
        row[0] = w
        x = ar.alloc('witness',2,D)
        x[0][0],x[1][0] = 1.,-1.
        net.logging = []
        net.second(net.p,None,x,None,0,2,None)
        value = tuple(x[0][H:])
        dx = ar.alloc('cotangent',2,D)
        g = gradients(ar,net.p)
        net.second(net.p,g,x,dx,0,2,None)
        assert not any(a for r in x for a in r[H:])
        which = compare_routes(net.logging)[0,-1]
        ar.free(x,dx,*g.values())
        return which,value
    left,tie,right = (read(w) for w in (-1.e-9,0.,1.e-9))
    assert left[0]==(1,) and tie[0]==right[0]==(0,)
    gap = max(abs(x-y) for x,y in zip(left[1],right[1]))
    assert gap>1.e-4
    return dict(tie=[left,tie,right],jump=gap)


def lift_counted(moe):
    global SCALAR,ZERO,EXP,LOG,TANH,SQRT,COS
    saved = SCALAR,ZERO,EXP,LOG,TANH,SQRT,COS
    try:
        SCALAR,ZERO = Count,Count(0.)
        def wrap(f):
            return lambda x:Count.op(f(x))
        EXP,LOG,TANH,SQRT,COS = map(wrap,saved[2:])
        net = Net('48',moe,303,3,35,False,65,2)
        Count.ops = 0
        net.step(corpus('48',20001),Count(.09),'flat',True)
        Count.ops = 0
        new,_ = lift(net)
        assert Count.ops==0
        _,s = new.step(corpus('48',20002),Count(.09),'flat',True)
        return dict(moe=moe,lift_ops=0,step_ops=Count.ops,spec=s)
    finally:
        SCALAR,ZERO,EXP,LOG,TANH,SQRT,COS = saved


def audits(pool):
    emit(tie_check())
    for x in pool.imap(lift_counted,[0,1]):
        emit(x)
    jobs = [(t,m,s,c,n) for t in ('16','24','32','48') for m in (0,1)
            for s,c,n in ((0,100,64),(35,65,64),(50,50,128),(65,100,64))]
    for x in pool.imap(counted,jobs):
        emit(x)
    tests = [(t,m,d,s,c,p,n) for t,m,d,arm,_ in PLAN if arm=='B'
             for s,c,p,n in ((35,100,False,64),(50,50,True,128),(65,65,False,64))]
    for x in pool.imap(packed_check,tests):
        assert x['packed'][0]>x['kept']*x['case'][2]
        emit(x)
    checks = [(t,m,d,split) for t,m,d,arm,_ in PLAN if arm=='B' for split in (True,False)]
    for x in pool.imap(lift_check,checks):
        emit(x)


# Hardware is a user-specified scenario, not a measurement. Use exact
# fractional parameters for ideal striping and round physical bytes up.
Q = Fraction
GB,TF = 10**9,10**12
SHAPES = ((30,800,3072,32),(30,3000,3072,32),(80,1500,4096,48),
          (80,5000,4096,48),(90,3000,4096,48),(90,6000,4096,48),
          (120,4000,5120,64),(120,8000,5120,64),(180,6000,6144,80))
BUDGETS = (10,100,200,1000)
FORMATS = {'master32':Q(806,100),'sr8':Q(306,100)}
# FP16, INT8 operations/P. 8P includes forward, reconstruction, dX and dW.
REGIMES = {'fp8P':(8,0),'fp6P':(6,0),'mix8P':(2,6),'int8P':(0,8)}
HARDWARE = dict(cards=[2,4,4,4],vram=[48,128,128,128],bw=[1872,4096,4096,4096],
                host=[24,12,12,12],peer=[56,48,48,48],ddr=[220,'281.6'],ram=768,
                fp16=[142,284,'107.2'],int8=[568,'214.4'])


def evidence(directory):
    """Acceptance test, frozen before Hetero confirmation. Never multiply arms."""
    if directory is None:
        return dict(selected='none',ratio='1',reason='no evidence supplied')
    rows,hashes = {},{}
    for mode in ('certified','hetero'):
        raw = (Path(directory)/mode).read_bytes()
        hashes[mode] = digest(raw)
        cases = [(*job,*seed) for job in PLAN if (job[0]=='48')==(mode=='hetero')
                 for seed in SEEDS]
        lines = raw.splitlines()
        assert len(lines)==len(cases)
        for line,job in zip(lines,cases):
            r = json.loads(line)
            assert tuple(r['case'])==job and r['work']==sum(r['phases'])
            assert r['cert'][2]<1.e-12 and r['curve'][-1][1]==r['work']
            t,m,l,a,_,seed,_ = job
            if m and seed not in (17,1001):
                rows[t,l,a,seed] = r
    reject = {}
    eligible = [(Q(1),'none')]
    for arm in ('S35','P35','M50','G','S35G'):
        reasons = Counter()
        ratios = []
        for t,l in (('16',4),('32',4),('24',4),('48',4),('48',6)):
            pairs = [(rows[t,l,'B',s],rows[t,l,arm,s]) for s,_ in SEEDS[2:]]
            for ref,r in pairs:
                if r['future'][0]:
                    reasons['leak'] += 1
                for length in ('final','short','long'):
                    if any(a!=b for a,b in r[length]['rec']):
                        reasons['recall'] += 1
                if t=='48':
                    a,b = ref['hits'][0],r['hits'][0]
                    if not a or not b or b[1]>a[1]:
                        reasons['goal'] += 1
            if t!='48':
                continue
            for length in ('short','long'):
                delta = sum(Q(r[length]['ce'])-Q(ref[length]['ce']) for ref,r in pairs)
                if delta>Q(6,100):
                    reasons['mean CE'] += 1
            ratios.append(Q(sum(r['work'] for _,r in pairs),sum(ref['work'] for ref,_ in pairs)))
        if max(ratios)>=1:
            reasons['work'] += 1
        if not reasons:
            eligible.append((max(ratios),arm))
        reject[arm] = dict(reasons=reasons,fixed_budget=list(map(str,ratios)))
    ratio,chosen = min(eligible)
    return dict(hashes=hashes,tests=reject,selected=chosen,ratio=str(ratio))


def region(shape,pipe,fmt,n,micro,regime):
    size,act,d,l = shape
    p,a,tokens = size*GB,act*10**6,n*micro
    fp,integer = REGIMES[regime]
    rev = (fp+integer)==8
    # Uniform layers in the pipeline. More cold experts per MI stage.
    if pipe:
        weights = [Q(p,9)]+[Q(8*p,27)]*3
        active = [Q(a,4)]*4
        layers = [l//4]*4
        flight = [min(micro,4-i) for i in range(4)]
    else:
        weights = [Q(a,3)]+[(p-Q(a,3))/3]*3
        active = [Q(a,3)]+[Q(2*a,9)]*3
        layers = [l]*4
        flight = [1]*4
    assert sum(weights)==p and sum(active)==a and all(x>=y for x,y in zip(weights,active))
    # Reserve 2 GB/card, one 16-slot working tile per element, plus
    # boundary or activation caches. Within an island this payload is sharded.
    reserved = [c*2*GB+2*d*n*(16+out*(2 if rev else 6*depth))
                for c,out,depth in zip(HARDWARE['cards'],flight,layers)]
    capacities = [v*GB for v in HARDWARE['vram']]
    # Keep a BF16 gradient accumulator on device if it fits everywhere.
    # Otherwise stream one BF16 gradient per microbatch and accumulate
    # in 1 byte/param (+.02 scale) on CPU. Both are accuracy assumptions.
    stream = any(4*w+r>limit for w,r,limit in zip(weights,reserved,capacities))
    device = [math.ceil((2 if stream else 4)*w)+r for w,r in zip(weights,reserved)]
    state = FORMATS[fmt]*p
    accum = Q(102,100)*p if stream else Q(0)
    host = state+accum+16*GB
    oom = ['stage'+str(i) for i,(x,y) in enumerate(zip(device,capacities)) if x>y]
    if host>768*GB:
        oom.append('host')
    # Inter-island host-staged traffic. One primal forward and two rails
    # (primal and cotangent tensors) backward, per cut in a reversible stack.
    packet = d+8
    messages = tokens*l*2
    vectors = 6 if rev else 4
    if pipe:
        cut = tokens*d*(6 if rev else 4)
        crossing = [cut,2*cut,2*cut,cut]
        assert sum(crossing)==2*3*cut
        dispatch = [Q(messages*packet*vectors,4)]*4
        # The two-GPU island has half remote routes. PEX has 3/4.
        remote = [x*f for x,f in zip(dispatch,[Q(1,2)]+[Q(3,4)]*3)]
    else:
        crossing = [Q(messages*packet*vectors)]+[Q(messages*packet*vectors,3)]*3
        assert sum(crossing)==2*messages*packet*vectors
        remote = [Q(0)]+[Q(messages*packet*vectors,4)]*3
    # Two tensor-parallel collectives per trunk forward or backward,
    # implemented as an island-wide ring with a half-width BF16 vector.
    ring = [tokens*d*depth*vectors*2*(c-1) if pipe or i==0 else 0
            for i,(depth,c) in enumerate(zip(layers,HARDWARE['cards']))]
    peer = [x+y for x,y in zip(remote,ring)]
    main,tail,volume = {},{},{}
    for j,w in enumerate(weights):
        name = 'NV' if j==0 else 'PEX'+str(j)
        # Assume all experts are touched on each microbatch. The same
        # parameters are refreshed once per optimizer step in all regimes.
        grads = 2*w*(micro if stream else 1)
        update = 2*w
        main_bytes = crossing[j]+(grads if stream else 0)
        tail_bytes = update+(0 if stream else grads)
        volume[name] = [str(x) for x in (crossing[j],grads,update,peer[j])]
        main[name+'.host'] = Q(main_bytes,HARDWARE['host'][j]*GB)
        tail[name+'.host'] = Q(tail_bytes,HARDWARE['host'][j]*GB)
        main[name+'.peer'] = Q(peer[j],HARDWARE['peer'][j]*GB)
        # BF16 weight reads for forward, replay and dX. Gradient RMW,
        # activation reads/writes, peer staging and host DMA are explicit.
        memory = (2*(2+int(rev))+(2 if stream else 4))*micro*w
        memory += 16*tokens*d*layers[j]+2*peer[j]+main_bytes
        main[name+'.mem'] = Q(memory,HARDWARE['bw'][j]*GB)
        tail[name+'.mem'] = Q(tail_bytes,HARDWARE['bw'][j]*GB)
    assert sum(Q(row[1]) for row in volume.values())==2*p*(micro if stream else 1)
    assert sum(Q(row[2]) for row in volume.values())==2*p
    # Each host-staged crossing is written and read. For CPU accumulation,
    # account for the staging write/read, accumulator RMW and a final read.
    body_ddr = sum(crossing)+(micro*(4*p+2*accum) if stream else 0)
    tail_ddr = 2*state+4*p+(accum if stream else 4*p)
    main['DDR'] = Q(body_ddr,220*GB)
    tail['DDR'] = Q(tail_ddr,220*GB)
    assert all(isinstance(x,Q) for x in (*main.values(),*tail.values()))
    return dict(stage=device,host=int(host),state=int(state),stream=stream,oom=oom,
                bytes=volume,ddr=list(map(str,(body_ddr,tail_ddr)))),main,tail,active


def timing(shape,pipe,fmt,n,micro,regime,peak,factor):
    region_data,main,tail,active = region(shape,pipe,fmt,n,micro,regime)
    steps = 4 if pipe else 1
    bubble = Q(steps-1,micro+steps-1)
    eff = 1-bubble
    assert eff==Q(micro,micro+steps-1)
    f,i8 = REGIMES[regime]
    tokens = n*micro
    utilization = Q(1) if peak else Q(35,100)
    fp_rate = [2*(142 if peak else 71)]+[4*Q(268,10)]*3
    int_rate = [568]+[4*Q(536,10)]*3
    assert sum(int_rate)==Q(12112,10)
    assert sum(fp_rate[1:])==Q(3216,10)
    for j,(a,fp,iq) in enumerate(zip(active,fp_rate,int_rate)):
        t = (Q(f,fp)+Q(i8,iq))*a*tokens/(TF*utilization)
        main['compute'+str(j)] = t*factor
    critical,barrier = max(main,key=main.get),max(tail,key=tail.get)
    # Ideal overlap within each of two serial phases. Also expose the
    # mathematical roof with no optimizer barrier, and fully serial services.
    body = main[critical]/eff
    seconds = body+tail[barrier]
    serial = sum(main.values())/eff+sum(tail.values())
    roof = max(body,tail[barrier])
    assert 0<roof<=seconds<=serial
    rates = Q(tokens,seconds)
    days = [seconds*Q(b*GB,86400*tokens) for b in BUDGETS]
    assert days[0]*rates*86400==10*GB and days[-1]==100*days[0]
    return dict(placement=region_data,critical=[critical,barrier],bubble=str(bubble),
                main={k:str(v) for k,v in main.items()},tail={k:str(v) for k,v in tail.items()},
                roof=str(roof),serial=str(serial),seconds=str(seconds),tps=str(rates),
                days=list(map(str,days)))


def rig14(directory):
    decision = evidence(directory)
    scale = Q(decision['ratio'])
    assert 0<scale<=1
    assert sum(HARDWARE['vram'])==432 and sum(HARDWARE['host'][1:])==36
    assert sum(HARDWARE['cards'])==14 and 2*384==HARDWARE['ram']
    assert Q(8,2+6*Q(1,2))==Q(8,5)
    capacity = {k:[int(768/v),int(752/v)] for k,v in FORMATS.items()}
    # State-only overlay illustration. No capacity or throughput promise.
    cold = 235-180
    assert Q(306,100)*235<752 and 2*180<432 and 2*235>432
    emit(dict(hardware=HARDWARE,state_GB_limits=capacity,overlay_cold_B=cold,
              overlay_state_GB=str(FORMATS['sr8']*235),evidence=decision,budgets=BUDGETS))
    for shape in SHAPES:
        for fmt in FORMATS:
            for n,micro in ((4096,32),(8192,32),(4096,8)):
                for pipe in (False,True):
                    for peak in (False,True):
                        ids = [*shape,fmt,n,micro,'pipe' if pipe else 'ping','peak' if peak else 'sust']
                        schemes = {}
                        for regime in REGIMES:
                            args = shape,pipe,fmt,n,micro,regime,peak
                            base = timing(*args,Q(1))
                            stack = timing(*args,scale) if scale!=1 else base
                            assert Q(stack['seconds'])<=Q(base['seconds'])
                            schemes[regime] = (base,stack)
                            emit(dict(id=ids+[regime],hardware=base,
                                      c2={k:stack[k] for k in ('seconds','critical','days','tps')}))
                        # First half INT8, third quarter mixed, last quarter FP16.
                        progressive = {}
                        for index,label in enumerate(('hardware','c2')):
                            rows = [schemes[k][index] for k in ('int8P','mix8P','fp8P')]
                            def weighted(v):
                                x,y,z = map(Q,v)
                                return (2*x+y+z)/4
                            seconds = weighted([r['seconds'] for r in rows])
                            days = [weighted([r['days'][i] for r in rows]) for i in range(4)]
                            assert days[0]==seconds*Q(10*GB,86400*n*micro)
                            assert len({str(r['placement']) for r in rows})==1
                            progressive[label] = dict(seconds=str(seconds),days=list(map(str,days)),
                                                      tps=str(n*micro/seconds))
                        emit(dict(id=ids+['progressive'],oom=rows[0]['placement']['oom'],**progressive))


def main():
    if not __debug__:
        raise SystemExit('assertions required')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('lock','pilot','certified','hetero','audit','fd','rig14'))
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--evidence',help='directory containing certified and hetero stdout for rig14')
    args = parser.parse_args()
    record = lock()
    stamp = digest(encode(record).encode())
    assert stamp==FROZEN,(stamp,record['prefix'])
    if args.mode=='lock':
        emit(dict(record,sha256=stamp))
        return
    with mp.get_context('spawn').Pool(args.workers) as pool:
        if args.mode in ('pilot','certified','hetero'):
            run_training(args.mode,pool)
        elif args.mode=='audit':
            audits(pool)
        elif args.mode=='fd':
            differences(pool)
        else:
            rig14(args.evidence)


if __name__=='__main__':
    main()
