#!/usr/bin/env python3
# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord
"""Chord v5-MoE. Binary64 toy experiments and exact hypothetical rig model.

Standalone derivative of the repository's Chord v5-Arch revision 3 kernels,
objective, witnesses and instrumentation. No runtime reference-file access.
Run with assertions enabled. See report.md for definitions and limits.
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

def configure_task(task):
    global BANK_RATES
    if task=='24':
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


def linear_back(ar,x,w,dw,dy):
    dx = ar.alloc('projection adjoint',len(x),len(w[0]))
    matmul(len(w))(dy,tuple(zip(*w)),dx)
    matmul(len(x))(zip(*dy),tuple(zip(*x)),dw)
    return dx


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


@lru_cache(None)
def head_ops(h):
    # Row-local scalars only. Keep the exact term order of the reference.
    ran = range(h*D//HEADS,(h+1)*D//HEADS)
    f = 'def forward(x,k,v,y,w,rel,i,start,off,scale,EXP):\n'
    b = 'def reverse(x,k,v,dq,dk,dv,t,w,rel,i,start,off,scale,dw,aux):\n'
    for j in ran:
        f += f' x{j} = x[{j}]\n y{j} = 0.0\n'
        b += f' x{j} = x[{j}]\n t{j} = t[{j}]\n u{j} = 0.0\n'
    f += ''' mx = -math.inf
 for j in range(start,i+1):
  a = k[j]
  score = (0.0''' + ''.join(f'+x{j}*a[{j}]' for j in ran) + ''')*scale+rel[BUCKET]
  w[off+j-start] = score
  if score>mx:
   mx = score
 total = 0.0
 for j in range(off,off+i-start+1):
  w[j] = EXP(w[j]-mx)
  total += w[j]
 inv = 1.0/total
 for j in range(start,i+1):
  z = w[off]*inv
  w[off] = z
  off += 1
  a = v[j]
'''
    b += ''' mu = 0.0
 for j in range(start,i+1):
  a = v[j]
  d = 0.0''' + ''.join(f'+t{j}*a[{j}]' for j in ran) + '''
  if aux is not None and aux[0][j]==aux[1][i]:
   d += aux[2][0][i]
  dw[j-start] = d
  mu += d*w[off+j-start]
 for j in range(start,i+1):
  z = w[off]
  off += 1
  e = (dw[j-start]-mu)*z
  rel[BUCKET] += e
  e *= scale
  a,b,c = k[j],dk[j],dv[j]
'''
    for j in ran:
        f += f'  y{j} += z*a[{j}]\n'
        b += f'  u{j} += e*a[{j}]\n  b[{j}] += e*x{j}\n  c[{j}] += z*t{j}\n'
    for j in ran:
        f += f' y[{j}] = y{j}\n'
        b += f' dq[{j}] = u{j}\n'
    env = {'math':math}
    code = (f+b).replace('BUCKET',f'i-j if i-j<{BUCKETS} else {BUCKETS-1}')
    exec(code,env)
    return env['forward'],env['reverse']


def attention(ar,q,k,v,bias,n):
    m = len(q)
    y = ar.alloc('heads',m,D)
    probs = ar.alloc('causal probabilities',HEADS,m*(n+1)//2)
    for h,rel in enumerate(bias):
        emit,_ = head_ops(h)
        off = 0
        for i,x in enumerate(q):
            start = i-i%n
            emit(x,k,v,y[i],probs[h],rel,i,start,off,ATT_SCALE,EXP)
            off += i-start+1
    return y,probs


def att_back(ar,q,k,v,probs,dy,db,n,aux):
    m = len(q)
    dq,dk,dv = (ar.alloc(label,m,D) for label in ('dQ','dK','dV'))
    tmp = ar.alloc('score adjoint',1,n)
    for h,rel in enumerate(db):
        _,push = head_ops(h)
        off = 0
        for i,x in enumerate(q):
            start = i-i%n
            push(x,k,v,dq[i],dk,dv,dy[i],probs[h],rel,i,start,off,ATT_SCALE,tmp[0],aux)
            off += i-start+1
    ar.free(tmp)
    return dq,dk,dv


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
    f,fb = leg_ops(A)
    k,kb = leg_ops(R)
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
            sparse_head(y,chunk,p,name)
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
                sparse_head(y,chunk,p,name,g,dy)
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


# The controller always reads E nonlinear features. In the active-size
# dense control they reduce into two logits. Neither dense arm skips a leg.
ARMS = ('MO','MA','DO','DA')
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


class Net:
    def __init__(self,task,arm,seed,e=8,k=TOP):
        configure_task(task)
        self.task,self.arm,self.e = task,arm,e
        self.tr = arm=='TA'
        self.sparse = arm[0] in 'MT'
        self.opt = arm[1]=='O'
        self.sem = task=='24'
        self.k = e if arm=='WO' else k
        self.num = e if self.sparse else self.k
        self.lazy = self.sparse and self.opt
        assert e%self.k==0 and 1<=self.k<=e
        self.h = D if self.tr else H
        self.ar = ar = Arena()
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
        if self.tr:
            matrix('embedding',V,D,.35)
            matrix('head',V,D,D**-.5)
        else:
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
            if self.tr:
                for tag in 'qkv':
                    matrix(z+tag,D,D,D**-.5)
                matrix(z+'pos',HEADS,BUCKETS,.02)
                matrix(z+'o',D,D,(2*L*D)**-.5)
            else:
                legs(z+'F')
                scan = p[z+'scan'] = ar.alloc('scan',2,H//2)
                for j in range(H//2):
                    rho = math.exp(-1./(1.25*16**(j/(H//2-1))))
                    scan[0][j] = SCALAR(math.log(rho/(1.-rho))/SPEED)
                    scan[1][j] = SCALAR(1.)
                if not self.sem:
                    matrix(z+'gate',2,V,.1)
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
        for i in range(L):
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
        ar.free(routing,mix,workspace)

    def transformer(self,p,x,i,n):
        ar,z = self.ar,str(i)
        u,iu = norm(ar,x)
        q,k,v = (linear(ar,u,p[z+t],t) for t in 'qkv')
        y,w = attention(ar,q,k,v,p[z+'pos'],n)
        t = linear(ar,y,p[z+'o'],'projection')
        accumulate(x,t)
        ar.free(t)
        r,ir = norm(ar,x)
        self.second(p,None,r,None,i,x,None,None)
        return u,iu,q,k,v,y,w,r,ir

    def transformer_back(self,p,g,dx,i,n,tape):
        ar,z = self.ar,str(i)
        u,iu,q,k,v,y,w,r,ir = tape
        def lin(tag,x,d):
            return linear_back(ar,x,p[z+tag],g[z+tag],d)
        dr = ar.alloc('ffn adjoint',len(dx),D)
        self.second(p,g,r,dr,i,None,dx,None)
        norm_back(r,ir,dr)
        accumulate(dx,dr)
        ar.free(dr,ir,r)
        dy = lin('o',y,dx)
        dq,dk,dv = att_back(ar,q,k,v,w,dy,g[z+'pos'],n,None)
        ar.free(q,k,v,y,w,dy)
        du = lin('q',u,dq)
        ar.free(dq)
        for tag,dt in [('k',dk),('v',dv)]:
            extra = lin(tag,u,dt)
            accumulate(du,extra)
            ar.free(dt,extra)
        norm_back(u,iu,du)
        accumulate(dx,du)
        ar.free(u,iu,du)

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
            if self.tr:
                tape = self.transformer(p,x,i,n)
                if g is None:
                    ar.free(*tape)
                else:
                    tapes.append(tape)
            else:
                first(ar,x,None,p,None,str(i)+'F',ids,pi,n,increments)
                self.second(p,None,x,None,i,x,None,increments)
                assert ar.live==boundary
            capture(trace,x)
        loss,dx = head(ar,x,p,g,labels,n,metrics,False,'v5',ids,pi,None)
        if self.tr:
            ar.free(x)
        if g is not None:
            for i in reversed(range(L)):
                if self.tr:
                    self.transformer_back(p,g,dx,i,n,tapes.pop())
                else:
                    self.second(p,g,x,dx,i,x,dx,increments)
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

    def step(self,batch,base,sch,checking=False):
        global SHIFT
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
        try:
            loss = self.model(p,g,batch,aux=True)
        finally:
            self.training = False
            SHIFT = 0.
        before = Count.ops
        eta = schedule(base,t,sch)
        if self.opt:
            path_update(self.common,g,self.state,eta,t,'opt')
        else:
            adam(p,g,self.state,eta,t)
        events = 0
        if self.sparse:
            if self.lazy:
                self.prefix *= 1.-eta*WD
            for i,counts in enumerate(self.active):
                assert sum(counts)==m*self.k
                for j,c in enumerate(counts):
                    target = m*self.k
                    self.bias[i][j] += BALANCE*((c*self.e<target)-(c*self.e>target))
                    if c:
                        events += 1
                        if self.lazy:
                            self.last_step[i][j] = t
                            self.visits[i][j] += 1
                            self.snapshot[i][j] = self.prefix
                            event_pair(p,g,self.state,self.names[i][j],eta,self.visits[i][j])
        self.t = t
        ar.free(*g.values(),self.active)
        self.active = None
        spec = ledger(self,n,len(batch),hits,events,self.caught,sch)
        assert math.isfinite(loss) and ar.live==self.resident
        assert (self.params,self.states,ar.peak)==(spec['params'],spec['state'],spec['peak']),(
            self.arm,self.task,ar.at_peak,ar.peak,self.params,self.states,spec)
        if checking:
            assert before==spec['model'],(before,before-spec['model'],spec)
            assert Count.ops-before==spec['update'],(Count.ops-before,Count.ops-before-spec['update'],spec)
        return loss,spec


def schedule(base,t,sch):
    if sch=='taper':
        return base*min(SCALAR(1.),SCALAR(129-t)/32)
    return rate(base,t,sch=='cos')


def domains(seed,batch,n):
    # Each latent grammar draws from an overlapping alphabet. Two independent
    # halves of the alphabet alternate. Edge permutations depend on the grammar.
    rng = random.Random(seed)
    samples,tags = [],[]
    for _ in range(batch):
        d = rng.randrange(8)
        tags.append(d)
        keys = list(range(8))
        rng.shuffle(keys)
        seq = []
        mem = {}
        for key in keys:
            val = 8+(d+rng.choice((0,0,0,1,3)))%8
            mem[key] = val
            seq.extend((key,val))
        s = rng.randrange(8)
        while len(seq)<n-15:
            seq.append(16+s)
            seq.append(24+((s*3+d)%8))
            s = (s+rng.choice((1,1,3,5)))%8
        del seq[n-15:]
        rng.shuffle(keys)
        for key in keys:
            seq.extend((key,mem[key]))
        samples.append(tuple(seq))
    return samples,tags


def corpus(task,seed,b=1,n=N):
    if task=='mix':
        return domains(seed,b,n)
    return (semantic if task=='24' else data)(seed,b,n),[0]*b

def ledger(net,n,b,hits,events,caught,sch):
    # Symbolic work and live slots. No dependence on tensor shapes in p,
    # allocation traces or measured Count totals.
    m,d,h,v,l = n*b,D,net.h,V,L
    e,k,r = net.e,net.k,net.num
    t,q = m*d,min(m,CHUNK)
    w = h*(R+h//R)
    scratch = 3*e+3*k+(2*(1+k)+3)*h
    gfw = e*(2*h+2)+4*k+1+(k+1)*(2*w+h)+2*k*h+2*h
    gbw = h+k*(2*h+4)+e*(3+4*h)+(k+1)*(3*h+4*w)+k*h
    gops = m*(2*gfw+gbw-2*h*net.tr)
    chunks = (m+q-1)//q
    lm = m*(6*v+10+8*d)+2
    head_live = 2*t+q*(d+1+v)
    ctrl = 0
    if net.tr:
        bank = 2*v*d
        lm += m*(6*v*d+d)+chunks*v*d
        tri = b*HEADS*n*(n+1)//2
        att = 4*d*d
        trunk = l*(att+HEADS*BUCKETS)
        fwd = 2*m*att+2*m*(3*d+4)+t+tri*(4*(d//HEADS)+6)+m*HEADS
        back = 4*m*att+2*m*(5*d+1)+4*t+tri*(8*(d//HEADS)+6)
        tape = m*(6*d+2)+tri
        cache = l*tape+max(head_live,2*t+scratch,4*t+n-m)
        body = l*(fwd+back+gops)
    else:
        s = h//2
        c = sum(SUPPORT)
        bank = v*(2*c+CODE)+2*CODE*d
        lm += m*(6*v*c+2*c+v+6*CODE*(v+2*d)+CODE)+chunks*CODE*(v+d)
        head_live += 2*q*CODE
        if net.sem:
            one,two,cand,pairs,*_ = hits
            hits = one+two
            j = len(RADICES)
            vectors = 2*l*s+v*(WIDTH+2)+(2*v+1)*U
            ctrl = (10*U+11)*two+m+7*hits
            ctrl += 1+m*(7*WIDTH+j+7)+cand*(3*j+3)+pairs*(14*U+19)
        else:
            ctrl = 4*hits
            vectors = l*(2*s+2*v)+v
        trunk = l*w+vectors
        p = n.bit_length()-1
        links = b*(2*n-2-p)
        fwd = 2*m*w+2*m*h+s*(p+8+m+2*links)+hits*(2*s if net.sem else 4+s)
        back = 4*m*w+m*h+s*(2*links+4*m+2*(m-b)+14)+hits*(4*s+(1 if net.sem else 5))
        size = min(n,BLOCK)
        j,u = n//size,size.bit_length()-1
        extra = b*(((j-1)*size+1)*(h+2*h*A+2*s*R)+2*s*(j-1)*(size-1-u)) if j>1 else 0
        body = l*(2*fwd+back+extra+gops)
        branch = (p+j+p-u+1)*s+size*(h+int(not net.sem))+3*min(size,TILE)*h
        live = max(head_live,2*t+max(branch,scratch))
        cache = max(2*v+4*m,8*v+WIDTH,6*m+live) if net.sem else m+max(v,live)
    params = bank+trunk+l*(e*h+(1+r)*w)
    active = params-l*(r-k)*w
    clocks = 3*l*e if net.lazy else 0
    balancing = l*e if net.sparse else 0
    catch = caught*(w+(3 if sch=='flat' else 1))
    if net.opt:
        scalar = vectors+l*e*h
        rows = 3*v+2*CODE+2*h*l*(2+r)
        state = params+scalar+rows
        common = 0 if net.lazy else r
        num = bank+w*l*(2+common)
        groups = 3*v+2*CODE+2*h*l*(2+common)
        opt = 15+2*l*(2+common)+10+(l+4 if net.sem else 2*l+1)+l
        opt += 14*scalar+9*num+5*groups
        if net.lazy:
            opt += 3+events*(15+9*w+10*h)
    else:
        state = 2*params
        opt = 15*params+8
    opt += balancing+{'flat':0,'cos':5,'taper':2}[sch]
    peak = 2*params+state+clocks+2*balancing+2*m+cache
    return dict(params=params,active=active,state=state,peak=peak,model=body+lm+ctrl+catch,
                update=opt,events=events,caught=caught,network=body+lm+ctrl)


def counted(case):
    global SCALAR,ZERO,EXP,LOG,TANH,SQRT,COS
    task,arm,sch,e,n,b = case
    saved = SCALAR,ZERO,EXP,LOG,TANH,SQRT,COS
    try:
        SCALAR,ZERO = Count,Count(0.)
        def wrap(f):
            return lambda x:Count.op(f(x))
        EXP,LOG,TANH,SQRT,COS = map(wrap,saved[2:])
        net = Net(task,arm,303,e)
        log = []
        for i in range(3):
            batch = [s[:n+1] for s in corpus(task,20001+i,b)[0]]
            Count.ops = Count.loads = Count.stores = Count.integers = 0
            loss,spec = net.step(batch,Count(.04),sch,True)
            log.append([Count.ops,spec['events'],spec['caught']])
        return [case,log,spec['params'],spec['peak'],spec['network']]
    finally:
        SCALAR,ZERO,EXP,LOG,TANH,SQRT,COS = saved

def health(hist,task):
    if hist is None:
        return None
    entropy = purity = imbalance = dead = 0
    for layer in hist:
        counts = [sum(row) for row in layer]
        total = sum(counts)
        entropy -= sum(c/total*math.log2(c/total) for c in counts if c)
        imbalance = max(imbalance,max(counts)*len(counts)/total)
        dead += counts.count(0)
        purity += sum(max(row) for row in layer)/total
    return [entropy/L,imbalance,dead,purity/L if task=='mix' else None]


def evaluate(net,bundle):
    batch,dom = bundle
    n = len(batch[0])-1
    metrics = AliasMetrics(batch) if net.sem else Metrics(n)
    hist = [[[0]*8 for _ in range(net.e)] for _ in range(L)] if net.sparse else None
    if net.sparse:
        net.hist = hist,dom,n
    loss = net.model(net.view(),None,batch,metrics)
    net.hist = None
    assert net.ar.live==net.resident and math.isfinite(loss)
    vals = metrics.result(loss)
    if net.sem:
        counts = [row[:2] for row in metrics.rows[:3]]
        good = all(a==b for a,b in counts)
    else:
        counts = [[metrics.num[0],metrics.correct[0]]]
        good = (vals[0]<=2.0 and vals[1]==1.) if net.task=='mix' else qualifies(
            vals,1.03 if net.task=='16' else 2.,V)
    return dict(ce=loss,rec=counts,ok=good,health=health(hist,net.task),
                detail=vals[1:5] if not net.sem else vals[1:4])


def certificate(net):
    n,r = 4,4*D
    p,ar = net.view(),net.ar
    trace,inc = [],[]
    g = gradients(ar,p)
    net.logging = []
    net.model(p,g,[(0,1,0,1,0)]*r,trace=trace,probe=True,increments=inc)
    compare_routes(net.logging)
    net.logging = None
    ar.free(*g.values())
    assert ar.live==net.resident and r==64 and all(
        a==float(i==j) for i in range(r) for j,a in
        enumerate(v for row in trace[0][i*n:(i+1)*n] for v in row))
    exact = increment_bound(inc,r*n)
    errors = []
    for i in range(L):
        err2 = sum((units(a)-units(b))**2 for x,y in zip(trace[i],trace[2*L-i])
                   for a,b in zip(x,y))
        assert err2<exact**2
        errors.append(math.sqrt(float(Fraction(err2,1<<2148))))
    bound = upper(Fraction(exact,1<<1074))
    delta = bound/8
    assert Fraction(delta)*(8<<1074)>=exact and delta<.125
    # Odd integer * 2^exponent, lossless even with subnormals.
    shift = (exact&-exact).bit_length()-1
    return [max(errors),bound,delta,bit_bound(delta),hex(exact>>shift),shift-1074]


def compare_routes(log):
    forward = {(i,t):sel for back,i,t,sel in log if not back}
    reverse = {(i,t):sel for back,i,t,sel in log if back}
    assert forward==reverse
    return forward


def cases():
    for task in ('16','32','24','mix'):
        for sch in (('taper',) if task=='24' else ('flat',) if task=='mix' else ('flat','cos')):
            for arm in (('MO','MA','DO','WO','TA') if task=='mix' else ARMS):
                yield task,sch,arm


def grid(task,arm):
    if arm=='TA':
        return (.004,.009,.018)
    if task=='24':
        return (.062,.115,.16)
    return (.062,.09,.125) if task!='mix' else (.04,.08,.12)


def pilot(job):
    task,sch,arm,base = job
    net = Net(task,arm,303)
    steps = 16 if net.sem else 32 if task=='mix' else 24
    val = corpus(task,30000,4 if net.sem else 6)
    scores = []
    for t in range(1,steps+1):
        net.step(corpus(task,20000+t)[0],base,sch)
        if t in (steps//2,steps):
            scores.append(evaluate(net,val))
    return job,sum(v['ce'] for v in scores)/2,scores[-1]['health']


def pilots(pool):
    results = pool.map(pilot,[(*case,lr) for case in cases() for lr in grid(case[0],case[2])],1)
    return results,tuple(min((s,job[3]) for job,s,_ in results if job[:3]==case)[1]
                         for case in cases())
# Rates selected solely by the seed-303 pilot. Order is cases().
RATES = (.125,.062,.125,.062, .125,.062,.125,.062,
         .125,.125,.125,.125, .125,.125,.125,.125,
         .115,.16,.115,.115, .12,.12,.12,.12,.018)
PLAN = tuple((*case,r) for case,r in zip(cases(),RATES))


def samples(task,off):
    sem = task=='24'
    val = corpus(task,off+5000,8)
    short = corpus(task,off+(160000 if sem else 6000),24)
    long = corpus(task,off+(180000 if sem else 7000),12 if sem or task=='mix' else 6,128)
    return val,short,long


def check_splits(task):
    configure_task(task)
    seen = set()
    def include(bundle):
        for seq in bundle[0]:
            assert seq[:64] not in seen
            seen.add(seq[:64])
    for i in range(1,1+(16 if task=='24' else 32 if task=='mix' else 24)):
        include(corpus(task,20000+i))
    include(corpus(task,30000,4 if task=='24' else 6))
    for _,off in SEEDS:
        for t in range(1,(128 if task=='24' else STEPS)+1):
            include(corpus(task,off+t))
        for bundle in samples(task,off):
            include(bundle)
    return len(seen)


def trial(job):
    task,sch,arm,base,seed,off = job
    net = Net(task,arm,seed)
    val,short,long = samples(task,off)
    hit = cehit = None
    steps = 128 if net.sem else STEPS
    work = network = events = caught = 0
    h = hashlib.sha256()
    for t in range(1,steps+1):
        loss,s = net.step(corpus(task,off+t)[0],base,sch)
        h.update(struct.pack('>d',loss))
        work += s['model']+s['update']
        network += s['network']
        events += s['events']
        caught += s['caught']
        if t%INTERVAL==0:
            result = evaluate(net,val)
            if result['ok'] and hit is None:
                hit = [t,work]
            if result['ce']<={'16':1.22,'32':1.8,'24':1.3,'mix':2.0}[task] and cehit is None:
                cehit = [t,work]
    return dict(case=job,work=work,network=network,peak=s['peak'],params=s['params'],
                active=s['active'],state=s['state'],events=events,caught=caught,hit=hit,
                cehit=cehit,final=result,short=evaluate(net,short),long=evaluate(net,long),
                recovered=recovered(net.p) if net.sem else None,train=h.hexdigest(),
                cert=None if net.tr else certificate(net))


def encode(obj):
    return json.dumps(obj,separators=(',',':'),sort_keys=True,allow_nan=False)


def emit(obj):
    print(encode(obj),flush=True)


def experiment(mode,pool):
    if mode=='pilot':
        results,chosen = pilots(pool)
        assert chosen==RATES
        for item in results:
            emit(item)
        emit(chosen)
    else:
        jobs = [(*case,*seed) for case in PLAN if (case[0]=='mix')==(mode=='mix')
                for seed in SEEDS]
        pairs = {}
        for item in pool.imap(trial,jobs,1):
            task,sch,arm,_,seed,_ = item['case']
            key = task,sch,seed
            if arm=='MO':
                pairs[key] = item
            ref = pairs[key]
            if arm in ('DO','DA','MA'):
                assert item['active']==ref['active']
                if task!='24':
                    assert item['network']==ref['network']
            if arm=='WO':
                assert item['params']==ref['params']
            emit(item)


def lock():
    prefix = Path(__file__).read_bytes().split(b'\n# END OF EXPERIMENT\n')[0]
    return dict(plan=PLAN,seeds=SEEDS,samples={task:check_splits(task) for task in
                ('16','32','24','mix')},prefix=hashlib.sha256(prefix).hexdigest())


# END OF EXPERIMENT
FROZEN = '1c3b9fccec397569ee2f10927c26bb4ad12fd9faf56256a4ac1bffc3794edb47'


def fd_job(job):
    """Every physical coefficient gets a non-flat directional witness."""
    global BLOCK
    task,arm,part = job
    net = Net(task,arm,303)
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
                elif name[0].isdigit() or name in ('inputproj','proj'):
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
    return worst,absolute,where,per,tries,perturbations


def differences(pool):
    for task,arm in [('16','MO'),('32','MO'),('24','MO'),('mix','DO'),
                     ('mix','WO'),('mix','TA')]:
        results = pool.map(fd_job,[(task,arm,i) for i in range(8)],1)
        rel,_,where,*_ = max(results,key=lambda v:v[0])
        per = sum((x[3] for x in results),Counter())
        net = Net(task,arm,303)
        assert per=={name:len(w)*len(w[0]) for name,w in net.p.items()}
        assert sum(per.values())==net.params
        retries = sum(v[4] for v in results)
        tests = sum(v[5] for v in results)
        assert tests==4*net.params+40*retries
        absolute = max(v[1] for v in results)
        emit(dict(task=task,arm=arm,rel=rel,absolute=absolute,worst=where,
                  checked=sum(per.values()),per=per,retries=retries,probes=tests))
        assert rel<1.e-4 and absolute<1.e-7


def clock_check(sch):
    """Compare every virtual time slice, including all never-visited rows.

    Keep four independent copies. The first two use event moments, the
    second two apply ordinary v5-Opt at every global index, even on zeros.
    Only the diagnostic oracles and their read-only snapshots scan idle rows.
    """
    from copy import deepcopy
    rng = random.Random(31337)
    base = .11
    horizon = 128 if sch=='taper' else 192
    count = 8
    template = Net('16','MO',303)
    names = template.names[0]
    rates = [None]+[schedule(base,t,sch) for t in range(1,horizon+1)]
    def image(j):
        return ({key:deepcopy(template.p[key]) for key in names[j]},
                {key:deepcopy(template.state[key]) for key in names[j]})
    lazy = [image(j) for j in range(count)]
    eager,dense,deferred = (deepcopy(lazy) for _ in range(3))
    zero = {key:[[0.]*len(row) for row in template.p[key]]
            for pair in names for key in pair}
    last,age,snap = [0]*count,[0]*count,[1.]*count
    prefix = 1.
    def advance(slot,j,t,grad,visit):
        p,state = slot
        event_pair(p,grad,state,names[j],rates[t],visit)
    def multiply(slot,factor):
        rescale(slot[0].values(),factor)
    def unfold(slot,j,end):
        gap = end-last[j]
        if gap:
            multiply(slot,idle_factor(sch,base,gap,prefix,snap[j]))
    def replay(slot,j,end):
        for u in range(last[j]+1,end+1):
            advance(slot,j,u,zero,u)
    def values(slot):
        p,state = slot
        return [x for w in p.values() for row in w for x in row]+[
            x for pair in state.values() for w in pair for row in w for x in row]
    def bits(a):
        return struct.pack('>'+str(len(a))+'d',*a)
    worst = traditional = product = 0.
    unequal = drift = idle = catch = maxgap = visits = compared = 0
    for t in range(1,horizon+1):
        selected = rng.sample(range(count if t<20 or t>100 else 3),TOP)
        # This loop is the only mutating access to lazy optimizer state.
        for j in selected:
            gap = t-1-last[j]
            if gap:
                catch += 1
                maxgap = max(maxgap,gap)
                f = idle_factor(sch,base,gap,prefix,snap[j])
                f0 = math.prod(1.-r*WD for r in rates[last[j]+1:t])
                product = max(product,abs(f-f0))
            unfold(lazy[j],j,t-1)
            replay(deferred[j],j,t-1)
            assert bits(values(deferred[j]))==bits(values(dense[j]))
            age[j] += 1
            visits += 1
            grad = {key:[[rng.uniform(-1.,1.) for _ in row] for row in zero[key]]
                    for key in names[j]}
            for slot in (eager,lazy):
                advance(slot[j],j,t,grad,age[j])
            for slot in (dense,deferred):
                advance(slot[j],j,t,grad,t)
            last[j] = t
        prefix *= 1.-WD*rates[t]
        for j in selected:
            snap[j] = prefix
        for j in range(count):
            if j not in selected:
                idle += 1
                multiply(eager[j],1.-WD*rates[t])
                advance(dense[j],j,t,zero,t)
            logical,full = deepcopy(lazy[j]),deepcopy(deferred[j])
            unfold(logical,j,t)
            replay(full,j,t)
            a,b,c = values(logical),values(eager[j]),values(dense[j])
            assert bits(values(full))==bits(c)
            w = H*(A+R)
            assert bits(a[w:])==bits(b[w:])
            unequal += sum(bits([x])!=bits([y]) for x,y in zip(a[:w],b[:w]))
            drift += sum(bits([x])!=bits([y]) for x,y in zip(a[:w],c[:w]))
            compared += w
            worst = max(worst,max(abs(x-y) for x,y in zip(a,b)))
            traditional = max(traditional,max(abs(x-y) for x,y in zip(a[:w],c[:w])))
    assert visits==TOP*horizon and idle==(count-TOP)*horizon
    assert product<5e-15 and worst<1e-13 and traditional>1.e-5
    return dict(schedule=sch,visits=visits,idle=idle,caught=catch,max_gap=maxgap,
                compared_weights=compared,event_bit_diffs=unequal,dense_bit_diffs=drift,
                max_event_error=worst,max_product_error=product,max_dense_error=traditional,
                eager_moment_bit_diffs=0,deferred_full_bit_diffs=0,
                idle_ops_lazy=0,idle_writes_lazy=0,caught_ops=catch*(w+(3 if sch=='flat' else 1)))


def endpoint(e):
    net = Net('32','MO',303,e)
    for t in range(1,25):
        net.step(corpus('32',20000+t)[0],.125,'flat')
    batch = corpus('32',30000,6)
    result = evaluate(net,batch)
    p = net.view()
    seq = batch[0][0]
    def record(seq):
        trace = []
        net.logging = []
        net.model(p,None,[seq],trace=trace)
        return trace,net.logging
    ref,route = record(seq)
    for i in range(1,N):
        changed = list(seq)
        changed[i] = (changed[i]+1)%V
        new,log = record(changed)
        assert all(a[:i]==b[:i] for a,b in zip(ref,new))
        assert [v for v in route if v[2]<i]==[v for v in log if v[2]<i]
    return dict(e=e,cert=certificate(net),result=result,prefixes=N-1)


def audits(pool):
    cases0 = [(task,arm,sch,8,64,1) for task,arm,sch in (
        ('16','MO','flat'),('32','MO','cos'),('24','MO','taper'),
        ('24','DO','taper'),('24','MA','taper'),('16','DA','cos'),
        ('mix','WO','flat'),('mix','TA','flat'))]
    cases0 += [('32','MO','flat',4,8,2),('16','MO','cos',16,8,2),
               ('24','MO','taper',16,8,1),('32','MO','flat',8,32,2)]
    for result in pool.imap(counted,cases0,1):
        emit(result)
    for result in pool.imap(clock_check,('flat','cos','taper'),1):
        emit(result)
    for result in pool.imap(trajectory_check,('flat','cos','taper'),1):
        emit(result)
    for result in pool.imap(endpoint,(4,8,16),1):
        emit(result)


# Integer bytes, scalar ops and exact rational seconds. Decimal bandwidths.
GB = 10**9
TF = 10**12
# nominal billions, target active millions, width, depth, expert count
SHAPES = ((1,300,1024,16,16),(7,1250,2048,24,32),(30,3000,3072,32,64),
          (80,5000,4096,40,64),(120,8000,5120,48,128),(235,12000,6144,64,128))
LENGTHS = (4096,32768,131072)


def ceil_div(a,b):
    return -(-a//b)


def placement(shape,model,n):
    size,millions,d,l,e = shape
    p,k = size*GB,2
    w = (p-millions*10**6)//((e-k)*l*256)*256
    sparse,tr = model!='D',model=='T'
    a = 4 if sparse else 0
    b = 0
    if sparse:
        # Whole experts, four equal owner counts. Double buffered FP32
        # gradient tiles and 16-bit cold weights even in the all-hot case.
        for candidate in range(4,e-a+1,4):
            if 2*(candidate//4)*w*l+GB+12*w<=32*GB:
                b = candidate
        cold = e-a-b
    else:
        e = k = cold = 0
    c = p-e*l*w
    active = c+k*l*w
    h = d if tr else d//2
    assert c>0 and e==a+b+cold and w%256==0
    if sparse:
        assert 0<=active-millions*10**6<(e-k)*l*256
        assert b%4==0 and b>0
    pa,pb,ph = c+a*l*w,b*l*w,cold*l*w
    assert p==pa+pb+ph
    groups = ceil_div(p,64)
    opt = 12*p if tr else 8*p+4*groups
    clocks = 24*l*e if model=='M' else 0
    host = opt+clocks+2*ph+2*GB
    # Exact allocated bytes per card for the declared sharded schedule.
    per_token = ((l+8)*d+4*(d//64) if tr else 2*d+12)+2*k*(8+h)
    base_nv = pa+GB+8*w
    mi = pb//2+GB+12*w if sparse else 0
    nv = base_nv+per_token*n
    max_tokens = max(0,(24*GB-base_nv)//per_token)
    assert 2*nv==2*pa+2*GB+16*w+2*n*per_token
    assert not sparse or 4*mi==2*pb+4*GB+48*w
    assert not cold or mi+2*w*l>32*GB
    assert (n<=max_tokens)==(nv<=24*GB)
    fit = {}
    for ram in (256,512):
        fail = [tag for tag,use,limit in [('NV',nv,24),('MI',mi,32),('RAM',host,ram)]
                if use>limit*GB]
        fit[str(ram)] = '+'.join(fail) or 'OK'
    # Each off-island event sends input and output twice and both
    # cotangents once. Two host legs per message. No cross-vendor P2P.
    assignments = Fraction(k*l*(b+cold),e or 1)
    messages = assignments*n
    assert messages.denominator==1 and messages%4==0
    messages = int(messages)
    packet = 2*h+8
    dispatch = 3*packet*messages
    ret = 3*packet*messages
    crossing = dispatch+ret
    prefetch = 4*ph
    gradient = 4*p
    refresh = 2*(pa+pb)
    fixed = prefetch+gradient+refresh
    uplink = fixed+2*crossing
    assert fixed==6*p+2*ph
    assert uplink==6*pa+6*pb+8*ph+12*packet*messages
    # Uniform striping at MI ingress. Three fourths of packets take
    # one extra switch hop. NV uses six two-rank ring reductions.
    switch = 3*crossing//4
    pair = 6*4*n*h*l
    ddr = 2*(opt+clocks)+2*(gradient+refresh)+6*ph+2*crossing
    assert ddr==2*(opt+clocks)+12*p+2*ph+2*crossing
    gddr = 16*pa+12*d*l*n+crossing+pair
    hbm = 16*pb+18*ph+crossing+switch
    # Streamed attention: triangular QK and PV, both replayed, two
    # matrix adjoints per product. Other baseline terms are MACs only.
    attention_cost = 8*l*d*(n+1) if tr else 0
    assert n*attention_cost==(16*l*d*(n*(n+1)//2) if tr else 0)
    mi_active = assignments*w
    assert mi_active.denominator==1
    mi_active = int(mi_active)
    assert n*(active-mi_active)==n*c+(n*k*l-messages)*w
    return dict(id=[model,size,n],width=d,depth=l,experts=[a,b,cold],unit=w,trunk=c,
                total=p,active=active,active_mi=mi_active,lower=6*active,
                flops=8*active+attention_cost,attn=attention_cost,
                nv=nv,mi=mi,cpu=host,state=opt,fit=fit,max_m=max_tokens,
                boundary=0 if tr else 4*d*n,dispatch=dispatch,ret=ret,
                prefetch=prefetch,gradient=gradient,refresh=refresh,
                const=fixed,up=uplink,switch=switch,pair=pair,ddr=ddr,gddr=gddr,hbm=hbm)


def roof(row,up,mfu,nv=71,mi10=268,pair=56,peer=None,mult=8,ddr=160,
         gddr=936,hbm=1024):
    """Ideal pipeline and serialized service. The model treats link rates
    as aggregate service rates. None is infinity in threshold fields."""
    n = row['id'][2]
    peer = peer or up
    mf = Fraction(mfu,100)
    b = row['active_mi']*mult
    a = (row['active']-row['active_mi'])*mult+row['attn']
    assert a+b==row['flops']+(mult-8)*row['active']
    service = dict(CUDA=Fraction(n*a,2*nv*TF)/mf,
                   ROCm=Fraction(10*n*b,4*mi10*TF)/mf,
                   GDDR=Fraction(row['gddr'],2*gddr*GB),
                   HBM=Fraction(row['hbm'],4*hbm*GB),
                   DDR=Fraction(row['ddr'],ddr*GB),
                   PCIe=Fraction(row['up'],up*GB),
                   NVpair=Fraction(row['pair'],pair*GB),
                   MIpeer=Fraction(row['switch'],4*peer*GB))
    comp = max(service['CUDA'],service['ROCm'])
    comm = service['PCIe']
    slack = (comp*up*GB-(row['up']-row['const']))/n
    mstar = None if slack<=0 else math.ceil(row['const']/slack)
    rounded = n*ceil_div(mstar,n) if mstar is not None else None
    if mstar is not None:
        assert (mstar-1)*slack<row['const']<=mstar*slack
        assert rounded>=mstar and rounded-n<mstar
    assert (comm<=comp)==(mstar is not None and n>=mstar)
    critical = max(service,key=service.get)
    best = service[critical]
    serialized = sum(service.values())
    assert 0<best<=serialized
    rate = Fraction(n,best)
    days = Fraction(10**11,86400)/rate
    assert days*rate*86400==10**11
    # Rational strings preserve every bit of the specified model.
    return dict(id=row['id'],scenario=[up,mfu,nv,mi10,pair,peer,mult,ddr,gddr,hbm],
                times={k:str(v) for k,v in service.items()},rho=str(comm/comp),
                mstar=mstar,quantized=rounded,
                overlap_fits_512=bool(rounded and row['fit']['512']=='OK' and rounded<=row['max_m']),
                bottleneck=critical,seconds=str(best),serial_seconds=str(serialized),
                roof_tps=str(rate),serial_tps=str(n/serialized),days100=str(days),
                days1000=str(days*10),serial_days100=str(Fraction(10**11,86400*n)*serialized),
                serial_days1000=str(Fraction(10**12,86400*n)*serialized))


def rig():
    for shape in SHAPES:
        for n in LENGTHS:
            emit(occupancy(shape,n))
            for model in ('T','D','M'):
                row = placement(shape,model,n)
                emit(row)
                for up in (12,24):
                    for mfu in (35,60):
                        emit(roof(row,up,mfu))
                # One-at-a-time sensitivity from Gen4, 35% baseline.
                for kwargs in (dict(nv=142),dict(mi10=134),dict(pair=24),dict(peer=12),
                               dict(mult=9),dict(ddr=80),dict(gddr=468),dict(hbm=512)):
                    emit(roof(row,24,35,**kwargs))


def trajectory_check(sch):
    """End-to-end differential test, including lazy pre-read and the real VJP."""
    base = .065
    lazy,eager = (Net('16','MO',303,16) for _ in range(2))
    def sparse_state(net,i,j):
        data = [net.last_step[i][j],net.visits[i][j],net.snapshot[i][j]]
        for key in net.names[i][j]:
            for w in (net.p[key],*net.state[key]):
                data.extend(a for row in w for a in row)
        return struct.pack('>'+str(len(data))+'d',*data)
    worst = 0.
    skipped = caught = 0
    for t in range(1,41):
        before = {(i,j):sparse_state(lazy,i,j) for i in range(L) for j in range(16)}
        seq = tuple((t%4+i%3)%V for i in range(9))
        lazy.logging,eager.logging = [],[]
        loss,stats = lazy.step([seq],base,sch)
        reference,baseline = eager.step([seq],base,sch)
        assert lazy.logging==eager.logging and baseline['caught']==0
        compare_routes(lazy.logging)
        caught += stats['caught']
        decay = 1.-schedule(base,t,sch)*WD
        for (i,j),old in before.items():
            if lazy.last_step[i][j]!=t:
                assert old==sparse_state(lazy,i,j)
                skipped += 1
                rescale([eager.p[key] for key in eager.names[i][j]],decay)
                eager.last_step[i][j],eager.snapshot[i][j] = t,eager.prefix
        logical = lazy.view()
        worst = max(worst,abs(loss-reference))
        for key in logical:
            for x,y in zip((logical[key],*lazy.state[key]),(eager.p[key],*eager.state[key])):
                worst = max(worst,max(abs(a-b) for r,s in zip(x,y) for a,b in zip(r,s)))
        assert lazy.visits==eager.visits
    assert worst<1.e-10 and caught and skipped
    return dict(real_steps=40,schedule=sch,skipped=skipped,caught=caught,
                max_loss_weight_moment_error=worst)


def occupancy(shape,n):
    """Sensitivity for a fixed working set. All selected rows are visited.
    Unused experts stay allocated. Include one pre-use catch-up upload for
    returning resident routed experts on the cold-start variant."""
    row = placement(shape,'M',n)
    a,b,cold = row['experts']
    l,p,w = row['depth'],row['total'],row['unit']
    h = row['width']//2
    cases0 = []
    for active in ((a,b,cold),(a,(1<<((a+b//2).bit_length()-1))-a,0),(a,0,0)):
        x,y,z = active
        used = row['trunk']+(x+y+z)*l*w
        remote = Fraction(n*2*l*(y+z),x+y+z)
        assert remote.denominator==1
        dispatch_both = 12*(2*h+8)*int(remote)
        sync = 6*used+2*z*l*w
        pre_read = 2*(x+y)*l*w
        entry = dict(visiting=active,touched=used,skipped=p-used,links=dispatch_both,
                     steady=sync+dispatch_both,returning=sync+dispatch_both+pre_read)
        if active==(a,b,cold):
            assert entry['steady']==row['up']
        assert entry['steady']<=row['up']
        cases0.append(entry)
    return dict(occupancy=row['id'],cases=cases0)


def main():
    if not __debug__:
        raise SystemExit('Assertions required')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('lock','pilot','fixed','mix','fd','audit','rig'))
    parser.add_argument('--workers',type=int,default=1)
    args = parser.parse_args()
    record = lock()
    digest = hashlib.sha256(encode(record).encode()).hexdigest()
    assert digest==FROZEN,digest
    if args.mode=='lock':
        emit(record)
        emit(dict(sha256=digest))
    elif args.mode=='rig':
        rig()
    else:
        with mp.Pool(args.workers) as pool:
            if args.mode=='fd':
                differences(pool)
            elif args.mode=='audit':
                audits(pool)
            else:
                experiment(args.mode,pool)


if __name__=='__main__':
    main()
