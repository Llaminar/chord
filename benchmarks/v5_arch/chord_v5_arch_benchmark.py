#!/usr/bin/env python3
# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord
"""Chord v5-Arch revision 3 • standalone CPython 3.10 benchmark.

The arithmetic kernels, synthetic languages, historical replay hashes, inversion
audits and reference optimizers derive from the supplied Chord v4a/b/c scripts.
Run with assertions enabled. See --help for independent deterministic shards.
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
SEEDS = ((17,10000),(1001,40000),(2027,70000),(4099,100000),(6007,130000),(8191,160000),(10007,190000),(12289,220000),(15013,250000),(17389,280000))
GRID = (.032,.05,.08,.125,.18)


SWEEP = ('l2Cap','l1only','oldRates','noCycle','g1','g15','g3','short','slow',
         'two','rank4','wide4','smallU','strongWD')
ROUTED_TESTS = tuple('r_'+k for k in SWEEP)
HYBRID = ('v5','routed','withNorm','noBound','noCopy')+SWEEP+ROUTED_TESTS
PATH = ('opt','rows','undamped','independent','damped')
SPARSE = ('Ports','Ports6','Ports4')
STRESS = SPARSE[1:]
POLAR = ('mu','row')
ROWCOL = ('row',)
DEPTH = 4
COPY = 6.
EPS = .08

def bank_of(kind):
    k = kind.removeprefix('dense-')
    if k in HYBRID:
        return 'v5'
    return k if k in SPARSE or k=='SharedU' else 'v2'


def task_setup(task,kind,layout=3):
    global ALPHA,L
    global CODE, SUPPORT, INIT, KIND, BANK_RATES, GMAX, LAST, L2, CYCLE, WD
    KIND = kind.removeprefix('r_')
    GMAX = dict(g1=1.,g15=1.5,g3=3.).get(KIND,AMP)
    LAST = dict(short=4.,slow=40.).get(KIND,MAX_TAU)
    L2 = KIND=='l2Cap'
    CYCLE = KIND not in ('l2Cap','l1only','g1','g15','g3','short','slow','noCycle')
    WD = .05 if KIND=='strongWD' else .01
    CODE, SUPPORT, INIT = OPTIONS.get(KIND,DEFAULT)
    L = DEPTH
    ALPHA = 1./L
    if task in ('24','512'):
        configure(int(task),layout)
    else:
        set_task(task)
    # Fold vocabulary-dependent hyperparameters into each matrix rate once.
    shrink = min(1.,(32/V)**.25)
    old = KIND in ('l2Cap','l1only','g1','g15','g3','short','slow','oldRates')
    write,read = (2.,1.35) if old else (WRITE,READ)
    BANK_RATES = dict(write=write*shrink,read=read*shrink,head=shrink,proj=.75,inputproj=.8)


AMP, MAX_TAU, SPEED = 2.,20.,.4
WRITE, READ = 1.5,1.
DILATION = .4
PHASE = (-DILATION,0.,DILATION)
SHIFT = 0.
CYCLE = True
CAP_RHO = .85
L2 = False
DEFAULT = (2,(3,2),1.)
OPTIONS = dict(two=(2,(2,2),1.),rank4=(4,(2,2),1.),wide4=(4,(3,2),1.),
               smallU=(2,(3,2),.5))
CODE, SUPPORT, INIT = DEFAULT
KIND = 'v5'
CTX = 3.
RAMP = .000003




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


def dense_layer(ar,x,p,z,n):
    u,iu = norm(ar,x)
    q,k,v = (linear(ar,u,p[z+t],t) for t in 'qkv')
    y,w = attention(ar,q,k,v,p[z+'pos'],n)
    t = linear(ar,y,p[z+'o'],'attention output')
    accumulate(x,t)
    ar.free(t)
    r,ir = norm(ar,x)
    hid = linear(ar,r,p[z+'f'],'hidden')
    for row in hid:
        for j,a in enumerate(row):
            row[j] = TANH(a)
    t = linear(ar,hid,p[z+'g'],'ff output')
    accumulate(x,t)
    ar.free(t)
    return u,iu,q,k,v,y,w,r,ir,hid


def dense_back(ar,dx,p,g,z,n,tape,aux=None):
    u,iu,q,k,v,y,w,r,ir,hid = tape
    def lin(tag,x,d):
        return linear_back(ar,x,p[z+tag],g[z+tag],d)
    dh = lin('g',hid,dx)
    for row,t in zip(hid,dh):
        for j,vv in enumerate(row):
            t[j] *= 1.0-vv*vv
    dr = lin('f',r,dh)
    ar.free(hid,dh)
    norm_back(r,ir,dr)
    accumulate(dx,dr)
    ar.free(dr,ir,r)
    dy = lin('o',y,dx)
    dq,dk,dv = att_back(ar,q,k,v,w,dy,g[z+'pos'],n,aux)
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



def dense_copy(ar,ids,labels,weights,n,back):
    """Mean of final-head probabilities, same raw successor likelihood as v3a."""
    m = len(ids)
    scale = SCALAR(.3)/m
    per_head = scale*INV_HEADS
    d = ar.alloc('copy derivative',1,m) if back else None
    loss = ZERO
    off = 0
    for i,label in enumerate(labels):
        start = i-i%n
        mass = ZERO
        for r in range(start,i+1):
            if ids[r]==label:
                for w in weights:
                    mass += w[off+r-start]
        den = .01+mass*INV_HEADS
        loss -= scale*LOG(den)
        if back:
            d[0][i] = -per_head/den
        off += i-start+1
    return loss,d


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
V4 = ('v4','routed')+ROUTED_TESTS
ROUTED = V4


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


def sigmoid(t):
    return 1.0/(1.0+EXP(-t))


def mix(ar,x,p,z,ids,pi,n):
    m = len(x)
    theta,gain = p[z+'scan']
    s = len(theta)
    y = ar.alloc('mixer',m,H)
    powers = ar.alloc('dyadic powers',n.bit_length()-1,s)
    for j,t in enumerate(theta):
        powers[0][j] = sigmoid(t)
        for r in range(1,len(powers)):
            a = powers[r-1][j]
            powers[r][j] = a*a
    gates = None
    if pi is not None:
        gates = ar.alloc('sigmoid gates',1,m)
        read,write = p[z+'gate']
    for i,row in enumerate(y):
        for j in range(s):
            row[j] = gain[j]*x[i][H+j]
        if pi is not None:
            r = pi[0][i]
            if r>=0:
                g = sigmoid(read[ids[i]]+write[ids[r]])
                gates[0][i] = g
                for j in range(s,H):
                    row[j] = g*x[r][H+j]
    for start in range(0,m,n):
        for a,b,t in edges(n):
            u,v = y[start+a],y[start+b]
            for j,c in enumerate(powers[t]):
                v[j] += c*u[j]
    return y,powers,gates


def route_back(x,dx,buf,p,g,z,ids,pi,dy,start):
    gates = buf[2]
    s = H//2
    if pi is not None:
        dr,dw = g[z+'gate']
        for i,row in enumerate(dy,start):
            r = pi[0][i]
            if r>=0:
                a = gates[0][i]
                da = ZERO
                for j in range(s,H):
                    dx[r][H+j] += a*row[j]
                    da += x[r][H+j]*row[j]
                da *= a*(1.0-a)
                dr[ids[i]] += da
                dw[ids[r]] += da

def scan_back(x,dx,buf,p,g,z,n,dy,off):
    y,powers,_ = buf
    _,gain = p[z+'scan']
    dtheta,dgain = g[z+'scan']
    s = len(gain)
    for start in range(0,len(x),n):
        for a,b,t in edges(n,True):
            u,v = dy[start+a],dy[start+b]
            for j,c in enumerate(powers[t]):
                u[off+j] += c*v[off+j]
        for i in range(start,start+n):
            for j in range(s):
                adj = dy[i][off+j]
                dx[i][H+j] += gain[j]*adj
                dgain[j] += adj*x[i][H+j]
                if i>start:
                    dtheta[j] += adj*y[i-1][j]
    for j,r in enumerate(powers[0]):
        dtheta[j] *= r*(1.0-r)


@lru_cache(None)
def leg_ops(blocks):
    # Symbolically unroll only the fixed-size block GEMVs and their VJPs.
    width = H//blocks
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


def shear(ar,x,dx,p,g,z,ids,pi,n,legacy,increments):
    # x and dx hold both halves throughout. A reverse call replays one shear.
    m = len(x)
    is_f = z[-1]=='F'
    shift = 0 if is_f else H
    if increments is not None:
        changes = []
        increments.append((z,changes))
    if is_f:
        buf = mix4(ar,x,p,z[:-1],ids,pi,n) if isinstance(pi,tuple) else mix(ar,x,p,z[:-1],ids,pi,n)
        src = buf[0]
    else:
        src = x
    q = m if legacy else TILE
    f,fb = leg_ops(A)
    k,kb = leg_ops(R)
    wa,wb = p[z+'a'],p[z+'b']
    for start in range(0,m,q):
        end = min(start+q,m)
        count = end-start
        t = ar.alloc('first leg',count,H)
        y = ar.alloc('second leg',count,H)
        for i,row in enumerate(x[start:end]):
            f(src[start+i],wa,t[i])
            k(t[i],wb,y[i])
            for j,v in enumerate(y[i]):
                if not is_f:
                    v = TANH(v)
                inc = v*ALPHA
                if dx is None:
                    row[shift+j] += inc
                else:
                    row[shift+j] -= inc
                    da = dx[start+i][shift+j]*ALPHA
                    y[i][j] = da if is_f else da*(1.0-v*v)
                if increments is not None:
                    changes.append((inc,math.ulp(row[shift+j])))
        if dx is None:
            ar.free(t,y)
            continue
        dt = ar.alloc('leg adjoint',count,H)
        for a,b,c in zip(t,y,dt):
            kb(a,wb,b,g[z+'b'],c)
        ar.free(t,y)
        ds = ar.alloc('mixer adjoint',count,H) if is_f else dx[start:end]
        for a,b,c in zip(src[start:end],dt,ds):
            fb(a,wa,b,g[z+'a'],c)
        ar.free(dt)
        if is_f:
            if not isinstance(pi,tuple):
                route_back(x,dx,buf,p,g,z[:-1],ids,pi,ds,start)
            if not legacy:
                # Last use of the route lanes was fb. Preserve the scan prefixes.
                for i,row in enumerate(ds,start):
                    for j in range(H//2):
                        src[i][H//2+j] = row[j]
                ar.free(ds)
    if is_f:
        if dx is not None:
            if isinstance(pi,tuple):
                mix_back4(x,dx,buf,p,g,z[:-1],ids,pi,n,ds)
                ar.free(ds)
            elif legacy:
                scan_back(x,dx,buf,p,g,z[:-1],n,ds,0)
                ar.free(ds)
            else:
                scan_back(x,dx,buf,p,g,z[:-1],n,src,H//2)
        ar.free(*buf)


@lru_cache(None)
def follower(c):
    a = 'def emit(y,x,w):\n'
    b = 'def push(y,x,w,dx):\n d = ZERO\n'
    for j in range(H-c,H):
        a += f' y[{j}] += w*x[{H+j}]\n'
        b += f' dx[{H+j}] += w*y[{j}]\n d += y[{j}]*x[{H+j}]\n'
    env = {"ZERO":0.0}
    exec(a+b+' return d\n',env)
    return env['emit'],env['push']


def mix4(ar,x,p,z,ids,pi,n):
    m = len(x)
    theta,gain = p[z+'scan']
    s = len(theta)
    y = ar.alloc('mixer',m,H)
    powers = ar.alloc('dyadic powers',n.bit_length()-1,s)
    for j,t in enumerate(theta):
        powers[0][j] = sigmoid(t*DECAY_SCALE)
        for r in range(1,len(powers)):
            a = powers[r-1][j]
            powers[r][j] = a*a
    gates = None
    bank = isinstance(pi,tuple)
    if bank:
        emit,_ = follower(H-s)
    elif pi is not None:
        gates = ar.alloc('sigmoid gates',1,m)
        read,write = p[z+'gate']
    for i,row in enumerate(y):
        for j in range(s):
            row[j] = gain[j]*x[i][H+j]
        if bank:
            for r,a in zip(pi[0][i],pi[1][i]):
                if r>=0:
                    emit(row,x[r],a)
        elif pi is not None:
            r = pi[0][i]
            if r>=0:
                g = sigmoid(read[ids[i]]+write[ids[r]])
                gates[0][i] = g
                for j in range(s,H):
                    row[j] = g*x[r][H+j]
    for start in range(0,m,n):
        for a,b,t in edges(n):
            u,v = y[start+a],y[start+b]
            for j,c in enumerate(powers[t]):
                v[j] += c*u[j]
    return y,powers,gates


def mix_back4(x,dx,buf,p,g,z,ids,pi,n,dy):
    y,powers,gates = buf
    _,gain = p[z+'scan']
    dtheta,dgain = g[z+'scan']
    s = len(gain)
    if isinstance(pi,tuple):
        _,push = follower(H-s)
        for i,(src,w,dc) in enumerate(zip(pi[0],pi[1],pi[3])):
            for j,r in enumerate(src):
                if r>=0:
                    dc[j] += push(dy[i],x[r],w[j],dx[r])
    elif pi is not None:
        dr,dw = g[z+'gate']
        for i,r in enumerate(pi[0]):
            if r>=0:
                a = gates[0][i]
                da = ZERO
                for j in range(s,H):
                    dx[r][H+j] += a*dy[i][j]
                    da += x[r][H+j]*dy[i][j]
                da *= a*(1.0-a)
                dr[ids[i]] += da
                dw[ids[r]] += da
    for start in range(0,len(x),n):
        for a,b,t in edges(n,True):
            u,v = dy[start+a],dy[start+b]
            for j,c in enumerate(powers[t]):
                u[j] += c*v[j]
        for i in range(start,start+n):
            for j in range(s):
                adj = dy[i][j]
                dx[i][H+j] += gain[j]*adj
                dgain[j] += adj*x[i][H+j]
                if i>start:
                    dtheta[j] += adj*y[i-1][j]
    for j,r in enumerate(powers[0]):
        dtheta[j] *= r*(1.0-r)*DECAY_SCALE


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


def rms(x,start,size):
    return 1./SQRT(dotfun(size,start)(x,x)/size+EPS)


def route_vjp(x,dx,row,a,s,pre):
    da = ZERO
    for j in range(s,H):
        da += x[H+j]*row[j]
    if pre:
        u = rms(x,H+s,s)
        da *= u
        mu = da*u/s
        adj = a*u
        for j in range(s,H):
            dx[H+j] += adj*(row[j]-mu*x[H+j])
    else:
        for j in range(s,H):
            dx[H+j] += a*row[j]
    return da


def normalized_g(ar,x,dx,p,g,z,increments,watch):
    if increments is not None:
        changes = []
        increments.append((z,changes))
    if watch is not None:
        midlog,ylog = [],[]
        watch['states'].extend((midlog,ylog))
        inputs = []
        watch['states'].append(inputs)
    f,fb = leg_ops(A)
    k,kb = leg_ops(R)
    wa,wb = p[z+'a'],p[z+'b']
    for start in range(0,len(x),TILE):
        size = min(TILE,len(x)-start)
        src = ar.alloc('G normalized',size,H)
        inv = ar.alloc('G inverse RMS',1,size)
        mid = ar.alloc('G first',size,H)
        y = ar.alloc('G second',size,H)
        for i,row in enumerate(src):
            t = start+i
            u = inv[0][i] = rms(x[t],0,H)
            for j in range(H):
                row[j] = x[t][j]*u
            if watch is not None:
                inputs.append(row.copy())
            f(row,wa,mid[i])
            k(mid[i],wb,y[i])
            if watch is not None:
                midlog.append(mid[i].copy())
                ylog.append(y[i].copy())
            for j,a in enumerate(y[i]):
                v = TANH(a)
                inc = v*ALPHA
                if dx is None:
                    x[t][H+j] += inc
                else:
                    x[t][H+j] -= inc
                    y[i][j] = dx[t][H+j]*ALPHA*(1.-v*v)
                if increments is not None:
                    changes.append((inc,math.ulp(x[t][H+j])))
        if dx is not None:
            dt = ar.alloc('G mid adjoint',size,H)
            for a,b,c in zip(mid,y,dt):
                kb(a,wb,b,g[z+'b'],c)
            for i,row in enumerate(src):
                adj = y[i]
                for j in range(H):
                    adj[j] = ZERO
                fb(row,wa,dt[i],g[z+'a'],adj)
                mu = dotfun(H)(row,adj)/H
                for j in range(H):
                    dx[start+i][j] += inv[0][i]*(adj[j]-mu*row[j])
            ar.free(dt)
        ar.free(src,inv,mid,y)


def branch(ar,x,dx,p,g,z,ids,pi,n,legacy,increments,kind,watch=None):
    if kind not in HYBRID:
        if z.endswith('G') or kind in ('v2','v4'):
            return shear(ar,x,dx,p,g,z,ids,pi,n,legacy,increments)
    pre = kind=='withNorm'
    bounded = kind in HYBRID and kind!='noBound'
    routed = isinstance(pi,tuple)
    if z.endswith('G'):
        if pre:
            return normalized_g(ar,x,dx,p,g,z,increments,watch)
        return shear(ar,x,dx,p,g,z,ids,pi,n,legacy,increments)
    if watch is not None:
        midlog,ylog = [],[]
        watch['states'].extend((midlog,ylog))
        mixes = []
        watch['states'].append(mixes)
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
    coeff = ar.alloc('bounded gains',1,s) if bounded else None
    lam = coeff[0] if bounded else gain
    if dx is not None:
        dtheta,dgain = g[tag+'scan']
        if not routed:
            dr,dw = g[tag+'gate']
    powers = ar.alloc('dyadic powers',q+levels,s)
    for j,t in enumerate(theta):
        if bounded and not L2:
            logit = SPEED*t
            rho = powers[0][j] = sigmoid(logit+SHIFT if CYCLE else logit)
            lam[j] = GMAX*(1.-rho)*TANH(gain[j])
        elif bounded:
            rho = powers[0][j] = CAP_RHO*sigmoid(t*DECAY_SCALE)
            lam[j] = SQRT(1.-rho*rho)*TANH(gain[j])
        else:
            rho = powers[0][j] = sigmoid(t)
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
                u = rms(x[i],H,s) if pre else None
                for j,a in enumerate(lam):
                    row[j] = a*(x[i][H+j]*u if pre else x[i][H+j])
                if routed:
                    for r,a in zip(pi[0][i],pi[1][i]):
                        if r>=0:
                            v = rms(x[r],H+s,s) if pre else None
                            for j in range(s,H):
                                row[j] += a*(x[r][H+j]*v if pre else x[r][H+j])
                else:
                    r = pi[0][i]
                    if r>=0:
                        a = gates[0][t] = sigmoid(read[ids[i]]+write[ids[r]])
                        v = rms(x[r],H+s,s) if pre else None
                        for j in range(s,H):
                            row[j] = a*(x[r][H+j]*v if pre else x[r][H+j])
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
            if watch is not None:
                mixes.extend(row.copy() for row in buf)
            for lo in range(0,length,TILE):
                size = min(TILE,length-lo)
                mid = ar.alloc('first leg',size,H)
                y = ar.alloc('second leg',size,H)
                for t in range(size):
                    i = start+lo+t
                    f(buf[lo+t],wa,mid[t])
                    k(mid[t],wb,y[t])
                    if watch is not None:
                        midlog.append(mid[t].copy())
                        ylog.append(y[t].copy())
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
                                pi[3][i][slot] += route_vjp(x[r],dx[r],row,pi[1][i][slot],s,pre)
                    else:
                        r = pi[0][i]
                        if r>=0:
                            a = gates[0][t]
                            da = route_vjp(x[r],dx[r],row,a,s,pre)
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
                    if pre:
                        u = rms(x[i],H,s)
                        dot = ZERO
                    for j in range(s):
                        adj = row[s+j]
                        v = x[i][H+j]
                        if pre:
                            row[s+j] = lam[j]*adj
                            dot += v*row[s+j]
                            v *= u
                        else:
                            dx[i][H+j] += lam[j]*adj
                        dgain[j] += adj*v
                        if i>seq:
                            dtheta[j] += adj*prev[j]
                    if pre:
                        mu = dot*u*u/s
                        for j in range(s):
                            dx[i][H+j] += u*(row[s+j]-mu*x[i][H+j])
            # The endpoint adjoint is dead. Its slots become a prefix.
            for j in range(s):
                end[j] = buf[-1][j]
            ar.free(buf,gates)
    if dx is not None:
        for j,r in enumerate(powers[0]):
            if bounded and not L2:
                a = TANH(gain[j])
                dtheta[j] -= dgain[j]*GMAX*a
                dgain[j] *= GMAX*(1.-r)*(1.-a*a)
                dtheta[j] *= SPEED
            elif bounded:
                a = TANH(gain[j])
                scale = SQRT(1.-r*r)
                dtheta[j] -= dgain[j]*r*a/scale
                dgain[j] *= scale*(1.-a*a)
                dtheta[j] *= DECAY_SCALE
            dtheta[j] *= r*(1.0-r/CAP_RHO) if bounded and L2 else r*(1.0-r)
    ar.free(cp,stack,powers,coeff)


def sparse_shape(d,v,name='Ports',support=None):
    if name=='v5':
        return SUPPORT if d==16 else (d//128 if d>=2048 else 8,max(2,d//512))
    if support is not None:
        # Explicit g and f for the constant-fraction production sensitivity.
        g,f = support
        assert name=='Ports' and 0<g and 0<f and g+f<d
        return g,f
    if name in STRESS:
        assert d==16
        return {'Ports4':(2,2),'Ports6':(4,2)}[name]
    assert name=='Ports'
    i = 4
    return 2*i, max(2,i//2)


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


def setup(ar,kind,opt,seed):
    model_kind = kind
    kind = bank_of(kind)
    rng = random.Random(seed)
    p = {}
    def random_matrix(name,n,w,std):
        z = ar.alloc(name,n,w)
        for row in z:
            for j in range(w):
                row[j] = SCALAR(rng.gauss(0.0,std))
        p[name] = z
    if kind in SPARSE or kind=='v5':
        # Retain v2 physical draws for nested-width tests.
        for tag,std in [('write',.35),('read',D**-.5)]:
            p[tag] = ar.alloc(tag,V,sum(sparse_shape(D,V,kind)))
            for tok,row in enumerate(p[tag]):
                index = tuple(ports(tok,tag=='write',kind))
                for j in range(D):
                    a = rng.gauss(0.,std)
                    if j in index:
                        row[index.index(j)] = SCALAR(a)
    if kind=='v2':
        random_matrix('embedding',V,D,.35)
        random_matrix('head',V,D,D**-.5)
    if kind in ('v5','SharedU'):
        if kind=='SharedU':
            for _ in range(2*V*D):
                rng.gauss(0.,1.)
        body_rng = rng
        rng = random.Random(seed+900000)
        rank = CODE if kind=='v5' else D//2
        random_matrix('head',V,rank,rank**-.5*(INIT if kind=='v5' else 1.))
        random_matrix('proj',rank,D,D**-.5)
        random_matrix('inputproj',rank,D,D**-.5)
        rng = body_rng
    for i in range(L):
        z = str(i)
        if is_dense(model_kind):
            for tag in 'qkv':
                random_matrix(z+tag,D,D,D**-.5)
            random_matrix(z+'pos',HEADS,BUCKETS,.02)
            random_matrix(z+'o',D,D,(2*L*D)**-.5)
            random_matrix(z+'f',FF,D,D**-.5)
            random_matrix(z+'g',D,FF,(2*L*FF)**-.5)
        else:
            for t in ('F','G'):
                random_matrix(z+t+'a',H,R,R**-.5)
                random_matrix(z+t+'b',H,A,A**-.5)
            s = H//2
            if model_kind=='v4':
                random_matrix(z+'scan',2,s,.6)
                continue
            scan = p[z+'scan'] = ar.alloc('scan weights',2,s)
            for j in range(s):
                tau = 1.25*16**(j/(s-1))
                r = math.exp(-1.0/tau)
                scan[0][j] = SCALAR(math.log(r/(1-r)))
                scan[1][j] = SCALAR(math.sqrt(1-r*r))
                if model_kind in HYBRID and model_kind!='noBound':
                    tau = 1.25*(LAST/1.25)**(j/(s-1))
                    rho = math.exp(-1./tau)
                    scan[0][j] = SCALAR(4. if L2 else math.log(rho/(1-rho))/SPEED)
                    scan[1][j] = SCALAR(1.)
            if model_kind not in V4:
                random_matrix(z+'gate',2,V,.1)
    if model_kind in V4:
        random_matrix('address',V,WIDTH,.08)
        random_matrix('contextQ',V,U,.25)
        random_matrix('contextK',V+1,U,.25)
        if model_kind!='v4' and opt!='independent':
            for q,b in zip(p['contextQ'],p['contextK']):
                for j,t0 in enumerate(q):
                    b[j] = SCALAR(CTX*t0)
        p['boost'] = ar.alloc('copy logit',V,2)
    elif model_kind in HYBRID and model_kind!='noCopy':
        p['boost'] = ar.alloc('copy logit',V,1)
    state = {}
    if opt!='none':
        for name,w in p.items():
            n,k = len(w),len(w[0])
            def bank():
                return ar.alloc(name+' state',n,k)
            if opt in PATH and compressed(name):
                state[name] = (bank(),ar.alloc('group second moment',1,n))
            elif opt in POLAR and isleg(name):
                state[name] = (bank(),)
            elif opt in ROWCOL and not name[0].isdigit():
                state[name] = (bank(),ar.alloc('row sums',1,n),ar.alloc('col sums',1,k))
            elif opt in ROWCOL and not isleg(name):
                state[name] = (bank(),)
            else:
                state[name] = (bank(),bank())
    return p,state


def polar(ar,m,x,steps):
    """One square block. Reuse the gradient for X, with two temporary matrices."""
    k = len(x)
    ss = ZERO
    for row in m:
        for a in row:
            ss += a*a
    inv = 1.0/max(SQRT(ss),SCALAR(1e-30))
    for row,u in zip(x,m):
        for j,a in enumerate(u):
            row[j] = inv*a
    gram = ar.alloc('Gram',k,k)
    new = ar.alloc('NS iterate',k,k)
    f = dotfun(k)
    for _ in range(steps):
        for t,u in zip(gram,x):
            for j,v in enumerate(x):
                t[j] = f(u,v)
        for j,col in enumerate(zip(*x)):
            for t,u,y in zip(gram,x,new):
                y[j] = 1.5*u[j]-.5*f(t,col)
        for u,y in zip(x,new):
            u[:] = y
    ar.free(gram,new)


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
        if leg=='mixed':
            # Row-group control. Keep the physical step multipliers identical.
            by_source = (lr[0]/denom,lr[1]/denom)
        else:
            mul0 = eta/denom
        for t in range(k):
            y,j = (start+t,i%k) if second else (i,t)
            if leg=='mixed':
                mul0 = by_source[int(t>=k//2)]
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
                           name.endswith('b') and opt!='rows',
                           'mixed' if name.endswith('Fb') and opt=='rows' else name[1])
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


def update(ar,p,g,state,opt,lr,step):
    if opt in PATH:
        return path_update(p,g,state,lr,step,opt)
    bc1 = 1.0/(1.0-SCALAR(.9)**step)
    bc2 = 1.0/(1.0-SCALAR(.999)**step)
    decay = 1.0-lr*.01
    for name,w in p.items():
        grad = g[name]
        rate = lr
        if opt in POLAR and isleg(name):
            m, = state[name]
            for u,du in zip(m,grad):
                for j,a in enumerate(du):
                    u[j] = .9*u[j]+.1*a
            k = len(w[0])
            # One sqrt and one multiplication per packed leg, not per block.
            rate = lr*SQRT(k)
            for off in range(0,len(w),k):
                polar(ar,m[off:off+k],grad[off:off+k],NS)
        elif opt in ROWCOL and not name[0].isdigit():
            m,rr,cc = state[name]
            r,c = rr[0],cc[0]
            for j,a in enumerate(c):
                c[j] = .999*a
            total = ZERO
            for i,(u,du) in enumerate(zip(m,grad)):
                a = ZERO
                for j,t in enumerate(du):
                    u[j] = .9*u[j]+.1*t
                    sq = .001*t*t
                    a += sq
                    c[j] += sq
                r[i] = .999*r[i]+a
                total += r[i]
            scale = bc2/max(total,SCALAR(1e-30))
            for a,u,du in zip(r,m,grad):
                for j,b in enumerate(c):
                    du[j] = (bc1*u[j])/(SQRT(scale*a*b)+1e-8)
        elif opt in ROWCOL and not isleg(name):
            v, = state[name]
            for y,du in zip(v,grad):
                for j,t in enumerate(du):
                    y[j] = .999*y[j]+.001*t*t
                    du[j] = t/(SQRT(bc2*y[j])+1e-8)
        else:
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


def model(ar,p,g,kind,batch,metrics=None,trace=None,probe=False,
          increments=None,aux=False,watch=None,override=None,log=None,mode='material'):
    n = len(batch[0])-1
    m = n*len(batch)
    dense = is_dense(kind)
    legacy = kind in ('v2','v4')
    name = bank_of(kind)
    tokens = ar.alloc('inputs and targets',2,m)
    ids,labels = tokens
    for b,seq in enumerate(batch):
        for t in range(n):
            ids[b*n+t],labels[b*n+t] = seq[t],seq[t+1]
    if override is not None:
        labels[:] = override
    if kind in V4:
        pi = greedy(ar,p,ids,n,log=log)
        if watch is not None:
            capture(watch['states'],pi[0])
            capture(watch['states'],pi[1])
    else:
        pi = None if dense else plan(ar,ids,n)
    x = ar.alloc('residual state',m,D)
    embed(x,p,ids,probe,n,name)
    capture(trace,x)
    tapes = []
    copy = None
    for i in range(L):
        z = str(i)
        if dense:
            tape = dense_layer(ar,x,p,z,n)
            if kind=='denseaux' and aux and i==L-1:
                copy,dc = dense_copy(ar,ids,labels,tape[6],n,g is not None)
            if g is None:
                ar.free(*tape)
            else:
                tapes.append(tape)
        else:
            for t in ('F','G'):
                branch(ar,x,None,p,None,z+t,ids,pi,n,legacy,increments,kind,watch)
                if watch is not None:
                    capture(watch['states'],x)
        capture(trace,x)
    loss,dx = head(ar,x,p,g,labels,n,metrics,legacy or dense,name,ids,pi,watch)
    if copy is not None:
        loss += copy
    if dense:
        ar.free(x)
    if dx is not None:
        for i in reversed(range(L)):
            z = str(i)
            if dense:
                last = i==L-1 and copy is not None
                dense_back(ar,dx,p,g,z,n,tapes.pop(),(ids,labels,dc) if last else None)
                if last:
                    ar.free(dc)
            else:
                for t in ('G','F'):
                    branch(ar,x,dx,p,g,z+t,ids,pi,n,legacy,increments,kind)
                capture(trace,x)
        embed_back(dx,p,g,ids,name)
        ar.free(dx)
    if not dense:
        ar.free(x)
    if kind in V4:
        if g is not None:
            greedy_back(p,g,ids,n,pi)
        ar.free(*pi)
        pi = None
        if aux:
            loss = sparse_copy(ar,p,g,ids,labels,n,loss)
    ar.free(tokens,pi)
    return loss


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


def is_dense(kind):
    return kind.startswith('dense')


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
    if kind=='denseaux':
        hits = 0
        for seq in batch:
            prefix = {}
            for x,y in zip(seq,seq[1:]):
                prefix[x] = prefix.get(x,0)+1
                hits += prefix.get(y,0)
        return 0,0,hits
    if kind not in ROUTED:
        return (matches(batch) if kind=='chord' else 0,0,0)
    active = double = matching = occupied = 0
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


def block_cost(k):
    return 9*k*k+2+NS*(4*k**3+3*k*k)


def bank_ledger(name,d,v,m,q,width=None,support=None):
    chunks = (m+q-1)//q
    if name=='v2':
        return [(v,d)]*2, m*(6*v*d+d)+chunks*v*d,0
    shapes = []
    linear_ops = features = 0
    if name in SPARSE or name=='v5':
        c = sum(sparse_shape(d,v,name,support))
        shapes += [(v,c)]*2
        linear_ops = m*(6*v*c+c)
        if name=='v5':
            linear_ops += m*(v+c)
    if name in ('v5','SharedU'):
        r = (width or (CODE if d==D else d//16)) if name=='v5' else d//2
        shapes += [(v,r),(r,d),(r,d)]
        linear_ops += m*(6*r*(v+2*d)+r)+chunks*r*(v+d)
        features = 2*q*r
    assert shapes
    return shapes,linear_ops,features


def ledger(kind,opt,hits,n=N,d=D,l=L,b=B,heads=HEADS,ff=FF,a=A,r=R,
           vocab=None,chunk=CHUNK,buckets=BUCKETS,mode='material',tile=TILE,block=None,
           width=None,support=None,cosine=False):
    v = V if vocab is None else vocab
    dense = is_dense(kind)
    legacy = kind in ('v2','v4')
    l = L if d==D else l
    bounded = kind in HYBRID and kind!='noBound'
    pre = kind=='withNorm'
    routed = kind in V4
    indexing = (0,0,0)
    ctrl = 0

    m,h,p = n*b,d//2,n.bit_length()-1
    assert n==2**p and h==a*r and d%heads==0 and h%2==0
    c = s = h//2
    t = m*d
    q,u = min(chunk,m),min(tile,m)
    shapes,linear_ops,features = bank_ledger(bank_of(kind),d,v,m,q,width,support)
    bank = sum(x*y for x,y in shapes)
    lm = linear_ops+m*(6*v+10+8*d)+2
    head_live = 2*t+q*(d+1+v)+features
    if legacy or (dense and mode=='material'):
        head_live = 3*t+m+q*v+features
    extra = branch_live = 0
    if dense:
        assert opt=='adam'
        e = b*heads*(n*(n+1)//2)
        w = 4*d*d+2*d*ff
        params = l*(w+heads*buckets)+bank
        fwd = 2*m*w+2*m*(3*d+4)+2*t+m*ff+e*(4*(d//heads)+6)+m*heads
        back = 4*m*w+2*m*(5*d+1)+4*t+3*m*ff+e*(8*(d//heads)+6)
        stream = mode!='material'
        if stream:
            back += e*(2*(d//heads)+5)
        replay = fwd if mode=='checkpoint' else 0
        tape = m*(6*d+ff+2)+(2*m*heads if stream else e)
        scratch = max(2*t+m*ff,5*t+n*(1+int(stream))-m*(d+ff+1))
        if mode=='checkpoint':
            cache = max(l*t+head_live,(l-1)*t+tape+max(scratch,3*t))
        else:
            cache = l*tape+max(scratch,head_live)
        if kind=='denseaux':
            assert mode=='material'
            cache += m
            ctrl = 3+6*m+2*heads*hits[2]
    else:
        assert mode=='material'
        w = 2*h*(a+r)
        vectors = l*(2*s+2*v)
        if routed:
            one,two,z0,pairs,ev,tail,nonempty = hits
            hits = one+two
            j,wd = len(RADICES),WIDTH
            vectors = 2*l*s+v*(wd+2)+(2*v+1)*U
            ctrl = (10*U+11)*two + m+7*hits
            ctrl += 1+m*(7*wd+j+7)+z0*(3*j+3)+pairs*(14*U+19)
            pushes = m-2*b
            indexing = (2*b*v+pushes+z0*(6+9*j),3*pushes+2*ev+2*m+8*z0,
                        4*b*v+5*pushes+ev+tail+nonempty)
        elif kind in HYBRID and kind!='noCopy':
            vectors += v
            ctrl = 4*hits
        params = l*w+vectors+bank
        links = b*(2*n-2-p)
        fwd = 2*m*w+5*m*h+s*(p+2+m+2*links)+hits*(4+c)
        back = 4*m*w+5*m*h+s*(2*links+4*m+2*(m-b)+3)+hits*(4*c+5)
        if routed:
            fwd += hits*(c-4)
            back -= 4*hits
        if kind=='v4':
            fwd += s
            back += s
        if bounded:
            fwd += (7 if L2 else 5+int(CYCLE))*s
            back += (14 if L2 else 11)*s
        if pre:
            fwd += (m+hits)*(3*s+4)+m*(3*h+4)
            back += m*(8*s+7+6*h+1)+hits*(4*s+8)
        replay = fwd
        if legacy:
            branch_live = 2*t+m*h+p*s+(0 if routed else m)+3*m*h
        else:
            z = min(n,block or BLOCK)
            j = n//z
            e = z.bit_length()-1
            assert z==2**e and z>=2
            if j>1:
                extra = b*(((j-1)*z+1)*(h+2*h*a+2*s*r)+2*s*(j-1)*(z-1-e))
                replay += extra
            aux = (p+j+p-e)*s
            branch_live = 2*t+max((4*h+1 if pre else 3*h)*u,
                                   aux+bounded*s+z*(h+int(not routed))+3*min(z,tile)*h)
        cache = m+max(v,head_live,branch_live)
        if routed:
            cache = max(2*v+4*m,8*v+WIDTH,6*m+max(head_live,branch_live))
    ns = work = 0
    if opt=='adam':
        state = 2*params
        optim = 15*params+8
    elif opt in PATH:
        rows = l*4*h+sum(x for x,y in shapes)
        state = params+vectors+rows
        # Scalar corrections, decay, three rates, one scale per matrix.
        optim = 12+3*(opt!="undamped")+4*l+2*len(shapes)+(l+4 if routed else 2*l+int(kind!='noCopy'))
        optim += 14*vectors+9*(bank+l*w)+5*rows+l*h*(opt=="rows")
    else:
        assert opt in ('row','mu') and not dense
        work = 2*max(a,r)**2
        ns = 2*l*(a*block_cost(r)+r*block_cost(a))+8*l
        state = params+sum(x+y for x,y in shapes)
        optim = 8+ns+11*vectors+16*bank+sum(3*x+y+1 for x,y in shapes)
        if opt=='mu':
            state = l*w+2*(bank+vectors)
            optim = 8+ns+15*(bank+vectors)
    parts = (l*fwd,l*replay,l*back,lm,ctrl,optim+5*cosine)
    peak = 2*params+state+max(2*m+cache,work)
    return dict(cost=sum(parts),parts=parts,params=params,state=state,bank=bank,
                peak=peak,cache=cache,indexing=indexing,ns=ns,work=work,linear=linear_ops,
                head=head_live,branch=branch_live,extra=l*extra)


def targets(v):
    if v==16:
        return JOINT,LOSS_ONLY
    return (2.4,2.2,2.),(2.6,2.4,2.2,2.,1.8)


def qualifies(s,goal,v):
    ctx,theme = (.70,.75) if v==16 else (.35,.50)
    return s[0]<=goal and s[1]==1.0 and s[2]>=ctx and s[4]>=theme



OMEGA = math.pi/(STEPS-1)


def rate(lr,step,cosine):
    return lr*(.5+.5*COS(SCALAR(OMEGA)*(step-1))) if cosine else lr


REPLAY = {
    17:(73697792,1.0422804313605665,(48,64,128),
        '5348a29558d1b1f9540a5efd3ec6175c19e228d342e242b1c1522f20a4c44686'),
    1001:(73700160,.9709977180797269,(32,48,80),
          '8cbc86f1b1ad98cf75dd01ea460f91862d9e0714e49c730f64e371f428e3203e')
}


V4_REPLAY = {
    (24, 3, 17): (59344368, 11304, 'b41e0cd12c34602bc8e336e0399f431ffd69153f583f9d53873ead89ab973a28'),
    (24, 3, 1001): (59354279, 11304, '12a4a7a05970f2be5365120e3cca56c9dfa9a4ff3194809118155e57cad8d3c1'),
    (24, 7, 17): (59318640, 11304, '3461642e13cf50dd9a98b09e87808abcc4c68a9654fab93f1c9585c7f975864b'),
    (24, 7, 1001): (59321961, 11304, '4c17da00129201d6d4f5fbf749e84f4774de7324daa6258c8549d563f3fb0aad'),
    (24, 91, 17): (59347644, 11304, '6d98c33bf21f08d41d545f513728eea8fc0c26cf01a5036b640a30b213f138b5'),
    (24, 91, 1001): (59356698, 11304, '850b97e21f32fd554adc11ad251701dbd926d047ccb1cdb3cb45aa0bd657a56c'),
    (24, 228, 17): (59326087, 11304, 'c636cc3ff8585aecc71b0b889d551345d6ce8420554f7a6e18318bf5becb0ce6'),
    (24, 228, 1001): (59312722, 11304, 'f23018539a3122f5677716545ac1b3f47bdfeef0f94517efd276b061048d1b6e'),
    (24, 270, 17): (59341680, 11304, '53d8e008b800de8a933eecf8220714425bbdbdccbbbc54ba0159435295863e45'),
    (24, 270, 1001): (59344993, 11304, 'c3b50bfb7ba679753a7a499eca69de981dc9776f731f7c6192636bc8bfbfa26d'),
    (512, 3, 17): (533351640, 148688, '3c54137f185928314afa7a249e5021cda991cbaf2f9dc758b0f6d82ccf409123'),
    (512, 3, 1001): (533332365, 148688, 'bf9ee7699ec855a54b831724864182312c4818d9a76aecbb204a787b2f23882f'),
}


def hash_step(h,loss,p,state,validation):
    h.update(struct.pack('>d',loss))
    for name,w in p.items():
        for mat in (w,*state[name]):
            for row in mat:
                h.update(struct.pack('>'+str(len(row))+'d',*row))
    if validation:
        h.update(struct.pack('>9d',*validation))


def qr_rank(rows):
    """Unnormalized, fraction-free QR with arbitrary precision integer columns.
    Removing a common factor after each projection preserves the column span."""
    basis = []
    for col in zip(*rows):
        rational = [v.as_integer_ratio() for v in col]
        d = max(b for a,b in rational)
        v = [a*(d//b) for a,b in rational]
        for q,qq in basis:
            dot = sum(map(mul,q,v))
            if dot:
                v = [qq*a-dot*b for a,b in zip(v,q)]
                gcd = math.gcd(*v)
                if gcd==0:
                    break
                v = [a//gcd for a in v]
        norm2 = sum(map(mul,v,v))
        if norm2:
            basis.append((v,norm2))
    return len(basis)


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


def exact_ranks(p):
    """Both the exact polynomial in stored dyadics and its rounded row materialization."""
    result = []
    for inp in (True,False):
        sparse = p['write' if inp else 'read']
        proj = p['inputproj' if inp else 'proj']
        exact,rounded = [],[]
        for i,u in enumerate(p['head']):
            a,b = [Fraction(0)]*D,[0.]*D
            for t,z in zip(u,proj):
                for j,w in enumerate(z):
                    a[j] += Fraction(t)*Fraction(w)
                    b[j] += t*w
            for j,t in zip(ports(i,inp,'v5'),sparse[i]):
                a[j] += Fraction(t)
                b[j] += t
            assert all(a) and all(b)
            exact.append(a)
            rounded.append(b)
        result.extend((qr_rank(exact),qr_rank(rounded)))
    assert result==[D]*4
    return result


def certificate(ar,p,kind):
    n = 4
    r = n*D
    batch = [(0,1,0,1,0)]*r
    base = ar.live
    trace,inc = [],[]
    g = gradients(ar,p)
    model(ar,p,g,kind,batch,trace=trace,probe=True,increments=inc)
    ar.free(*g.values())
    assert ar.live==base
    assert r==64 and all(a==float(i==j) for i in range(r) for j,a in
                         enumerate(v for row in trace[0][i*n:(i+1)*n] for v in row))
    exact = increment_bound(inc,r*n)
    errors = []
    for i in range(L):
        err2 = sum((units(a)-units(b))**2 for x,y in zip(trace[i],trace[2*L-i])
                   for a,b in zip(x,y))
        assert err2 < exact**2
        errors.append(math.sqrt(float(Fraction(err2,1<<2148))))
    bound = upper(Fraction(exact,1<<1074))
    delta = bound/8
    assert Fraction(delta)*(8<<1074)>=exact and delta<.125
    return [max(errors),bound,delta,bit_bound(delta),hex(exact)]


def diagnostic(ar,p,kind,batch):
    """Interventions keep the table of source positions and the head fixed."""
    n = len(batch[0])-1
    ids = [tok for seq in batch for tok in seq[:-1]]
    pi = plan(ar,ids,n)
    keys = [i for i in range(len(ids)) if i%n>=n-16 and i%2]
    assert all(0<=pi[0][i]<i and ids[pi[0][i]]==batch[i//n][i%n+1] for i in keys)
    ar.free(pi)
    ts = [p[str(l)+'scan'] for l in range(L)]
    saved = [t[0] for t in ts]
    def observe():
        trace = []
        metrics = Metrics(n)
        loss = model(ar,p,None,kind,batch,metrics,trace=trace)
        norms = [sum(math.hypot(*x[i]) for i in keys)/len(keys) for x in trace]
        return [loss,metrics.result(loss)[1],norms]
    raw = observe()
    for t,row in zip(ts,saved):
        t[0] = [min(3.,v) for v in row]
    cap = observe()
    for t,row in zip(ts,saved):
        t[0] = row
    ts[-1][0] = [min(3.,v) for v in saved[-1]]
    last = observe()
    ts[-1][0] = saved[-1]
    gains = []
    for row,g in ts:
        gains.append(max((sigmoid(a),abs(b),abs(b)*sum(sigmoid(a)**j for j in range(n)))
                         for a,b in zip(row,g)))
    return [gains,raw,cap,last]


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


def corpus(seed,count=1,n=N):
    return (semantic if V in (24,512) else data)(seed,count,n)


def scan_stats(p,k):
    # Inference lane norms computed before the extra rank-only continuation.
    if is_dense(k):
        return None
    lanes = []
    for layer in range(L):
        theta,gain = p[str(layer)+'scan']
        for t,u in zip(theta,gain):
            if k in HYBRID and k!='noBound':
                if L2:
                    r = CAP_RHO*sigmoid(t*DECAY_SCALE)
                    a = SQRT(1.-r*r)*TANH(u)
                else:
                    r = sigmoid(SPEED*t)
                    a = GMAX*(1.-r)*TANH(u)
            else:
                r = sigmoid(t*DECAY_SCALE if k=='v4' else t)
                a = u
            assert 0<r<1
            lanes.append([r,abs(a)/(1.-r)])
    norms = [max(g*(1.-r**n) for r,g in lanes) for n in (64,128,1048576)]
    if k in HYBRID and k!='noBound' and not L2:
        assert max(norms)<=GMAX+math.ulp(GMAX)
    return min(x[0] for x in lanes),max(x[0] for x in lanes),*norms


def validate(ar,p,kind,batch,detail=None):
    m = AliasMetrics(batch) if V in (24,512) else Metrics(len(batch[0])-1)
    base = ar.live
    if detail is not None:
        # Observer only. Split fixed Other and semantic non-recall loss
        # without changing the model, objective or historical metrics.
        n = len(batch[0])-1
        parts = [[],[]]
        record = m.observe
        def observe(i,ce,hit,y):
            record(i,ce,hit,y)
            if V in (24,512):
                if i<n-18 or not 16<=m.enc.index(y)<20:
                    parts[int(i>=23)].append(ce)
            elif i<16 or (i>=n-16 and i%2==0):
                parts[int(i>=16)].append(ce)
        m.observe = observe
    loss = model(ar,p,None,kind,batch,m)
    assert ar.live==base
    metrics = m.result(loss)
    if detail is not None:
        del m.observe
        counts = [len(v) for v in parts]
        assert counts==([23*len(batch),(n-31)*len(batch)] if V in (24,512)
                        else [16*len(batch),8*len(batch)])
        sums = [math.fsum(v) for v in parts]
        assert abs(sum(sums)/sum(counts)-metrics[12 if V in (24,512) else 7])<1e-11
        detail.append([t/c for t,c in zip(sums,counts)])
    return metrics


def step_once(ar,p,state,base,kind,opt,lr,t,batch,schedule):
    counts = volume(batch,kind,p,t) if kind in V4 or kind=='denseaux' else matches(batch)
    cosine = schedule=='cos'
    spec = ledger(kind,opt,counts,n=len(batch[0])-1,b=len(batch),cosine=cosine)
    if schedule=='taper':
        spec['cost'] += 2
    assert base==spec['params']+spec['state']
    ar.begin(base)
    g = gradients(ar,p)
    global SHIFT
    # The same temporary log-odds shift for all lanes, layers and positions.
    # No access to sequence length. Forward and reverse see the same shift.
    SHIFT = PHASE[t%3]
    try:
        loss = model(ar,p,g,kind,batch,aux=True)
    finally:
        SHIFT = 0.
    eta = lr*min(1.,SCALAR(129-t)/32) if schedule=='taper' else rate(lr,t,cosine)
    update(ar,p,g,state,opt,eta,t)
    ar.free(*g.values())
    assert ar.live==base and ar.peak==spec['peak'] and math.isfinite(loss),(kind,ar.peak,spec)
    return loss,spec


FIXED = ('16','32','shuffle')
ROUTE = ('24','512')
MAIN = (('v2','adam'),('v5','adam'),('v5','opt'),('dense','adam'),('denseaux','adam'))
LEARNED = (('denseaux','adam'),('v4','adam'),('routed','adam'),('routed','opt'))
LAYOUTS = (3,7,91,228,270)


def search_cases():
    for task in FIXED:
        for k,o in MAIN:
            for sched in ('flat','cos'):
                yield task,k,o,sched
    for k,o in LEARNED:
        yield '24',k,o,'taper'


def grid(task,k,o,sched):
    if is_dense(k):
        return (.003,.009,.020,.040,.08)
    if k=='routed':
        return (.025,.062,.090,.115,.17)
    if k=='v5':
        return (.032,.062,.090,.125,.28)
    if sched=='taper':
        return (.025,.048,.062,.090,.155)
    if k=='v2' and task=='shuffle':
        return (.032,.05,.08,.125,.24)
    return GRID


def tune(job):
    task,k,o,sched,lr = job
    task_setup(task,k)
    ar = Arena()
    p,state = setup(ar,k,o,303)
    base = ar.live
    ranks = [exact_ranks(p)] if bank_of(k)=='v5' else []
    steps = 16 if sched=='taper' else 24
    val = corpus(30000,4 if steps==16 else 6)
    losses = []
    cost = 0
    for t in range(1,steps+1):
        _,spec = step_once(ar,p,state,base,k,o,lr,t,corpus(20000+t),sched)
        cost += spec['cost']
        if t in (steps//2,steps):
            losses.append(validate(ar,p,k,val)[0])
    cert = None if is_dense(k) else certificate(ar,p,k)
    if ranks:
        ranks.append(exact_ranks(p))
    return sum(losses)/2,cost,cert,ranks


# Selected from the final seed-303 pilots. The pilot command recomputes all 170 fits.
RATES = {
    '16': (.05,.08, .09,.09, .125,.125, .009,.009, .009,.009),
    '32': (.125,.125, .125,.125, .09,.09, .009,.009, .020,.020),
    'shuffle': (.05,.05, .125,.125, .125,.125, .040,.040, .020,.020),
    '24': (.020,.062,.115,.115)
}
PLAN = tuple((*arm,lr) for arm,lr in zip(search_cases(),sum(RATES.values(),())))


def pilot(pool):
    jobs = [(*a,eta) for a in search_cases() for eta in grid(*a)]
    scores = pool.map(tune,jobs,1)
    assert len(scores)==5*len(PLAN)==170
    for i,(*arm,lr) in enumerate(PLAN):
        rates = grid(*arm)
        group = scores[5*i:5*i+5]
        loss = [s[0] for s in group]
        j = loss.index(min(loss))
        emit('PILOT',[arm,rates,group,lr])
        assert 0<j<4 and loss.count(loss[j])==1 and rates[j]==lr


def check_samples(task,layout,seeds):
    task_setup(task,'v5',layout)
    routed = task in ROUTE
    lengths = (128,24,12) if routed else (192,24,6)
    samples = [corpus(20000+t)[0] for t in range(1,1+(16 if routed else 24))]
    samples += corpus(30000,4 if routed else 6)
    for _,off in seeds:
        samples.extend(corpus(off+t)[0] for t in range(1,lengths[0]+1))
        if not routed:
            samples.extend(corpus(off+5000,8))
        samples.extend(corpus(off+(160000 if routed else 6000),lengths[1]))
        samples.extend(corpus(off+(180000 if routed else 7000),lengths[2],128))
    if task=='24':
        enc = vocabulary()
        assert len({x//6 for x in enc[:6]})==4 and len({x%6 for x in enc[:6]})==6
    if routed:
        for _,off in seeds:
            samples.extend(corpus(off+t)[0] for t in range(129,193))
    assert len({seq[:64] for seq in samples})==len(samples)
    return len(samples)


def trial(job):
    task,k,o,sched,lr,layout,seed,off = job
    task_setup(task,k,layout)
    sem = task in ROUTE
    ar = Arena()
    p,state = setup(ar,k,o,seed)
    base = ar.live
    steps = 128 if sem else STEPS
    replay = (task,k,o,sched,lr)==('16','v2','adam','flat',.05) and seed in REPLAY
    replay4 = k=='v4' and (V,layout,seed) in V4_REPLAY
    digest = hashlib.sha256()
    if not sem:
        val = corpus(off+5000,8)
    short = corpus(off+(160000 if sem else 6000),24)
    long = corpus(off+(180000 if sem else 7000),12 if sem else 6,128)
    ranks = [exact_ranks(p)] if bank_of(k)=='v5' else []
    hist = []
    diagnostics = []
    total = peak = 0
    parts = [0]*6
    for t in range(1,steps+1):
        loss,spec = step_once(ar,p,state,base,k,o,lr,t,corpus(off+t),sched)
        total += spec['cost']
        peak = max(peak,spec['peak'])
        for j,cost in enumerate(spec['parts']):
            parts[j] += cost
        s = None
        if not sem and t%INTERVAL==0:
            s = validate(ar,p,k,val)
            assert all(map(math.isfinite,s))
            hist.append((t,total,s))
        if replay or replay4:
            hash_step(digest,loss,p,state,s)
        if task=='16' and seed in REPLAY and sched=='flat' and t in (96,192) and (
                replay or (k,o) in (('v2','mu'),('Ports','row'),('Ports','adam'))):
            diagnostics.append([t,diagnostic(ar,p,k,short),diagnostic(ar,p,k,long)])
    if sem:
        parts[-1] += 2*steps
    assert sum(parts)==total
    hits = []
    if not sem:
        for i,goals in enumerate(targets(V)):
            for goal in goals:
                hits.append(next(((t,c) for t,c,v in hist if
                                  (v[0]<=goal if i else qualifies(v,goal,V))),None))
    check = None
    if replay:
        check = total,hist[-1][2][0],tuple(x[0] for x in hits[:3]),digest.hexdigest()
        assert check==REPLAY[seed],check
    if ranks:
        ranks.append(exact_ranks(p))
    detail = []
    final = [validate(ar,p,k,seq,detail) for seq in (short,long)]
    scan = scan_stats(p,k)
    cert = None if is_dense(k) else certificate(ar,p,k)
    if replay4:
        for metrics in final:
            digest.update(struct.pack('>14d',*metrics))
        check = total,peak,digest.hexdigest()
        assert check==V4_REPLAY[V,layout,seed],check
    recovered_ids = recovered(p) if k in V4 else None
    if sem and bank_of(k)=='v5':
        for t in range(129,193):
            # Separate rank-only continuation, using a nonzero training rate.
            step_once(ar,p,state,base,k,o,lr,t,corpus(off+t),'flat')
        ranks.append(exact_ranks(p))
        extension = certificate(ar,p,k)
    else:
        extension = None
    assert ar.live==base
    return dict(job=job,total=total,parts=parts,other=detail,scan=scan,peak=peak,params=spec['params'],
                state=spec['state'],hits=hits,hist=hist,final=final,cert=cert,
                ranks=ranks,addresses=recovered_ids,replay=check,diagnostic=diagnostics,extension=extension)


CONTROLS = (('v5','rows'),('v5','undamped'),('noBound','opt'),
            ('withNorm','opt'),('noCopy','opt'))
ROUTER_BASES = ('l2Cap','l1only','oldRates')


def jobs_for(task,group):
    if task in ROUTE:
        for layout in (LAYOUTS if task=='24' else (3,)):
            for v,k,o,s,lr in PLAN:
                if v=='24':
                    if group=='routercheck':
                        if k=='routed' and o=='opt':
                            for case in (SWEEP if layout==3 else ROUTER_BASES):
                                for seed,off in SEEDS[:2]:
                                    yield task,'r_'+case,o,s,lr,layout,seed,off
                            for variation in ('independent','damped'):
                                for seed,off in SEEDS[:2]:
                                    yield task,k,variation,s,lr,layout,seed,off
                        continue
                    if group=='semcommon':
                        if k!='routed' or lr==RATES['24'][1]:
                            continue
                        lr = RATES['24'][1]
                    for seed,off in SEEDS[:6 if task=='24' else 4]:
                        yield task,k,o,s,lr,layout,seed,off
    elif group=='common':
        for v,k,o,sch,lr in PLAN:
            ref = RATES[task][int(sch=='cos')]
            if v==task and k=='v5' and lr!=ref:
                for seed,off in SEEDS:
                    yield task,k,o,sch,ref,0,seed,off
    elif group=='controls':
        tests = CONTROLS+tuple((k,'opt') for k in (SWEEP if task=='16' else ROUTER_BASES))
        for k,o in tests:
            for seed,off in SEEDS[:2]:
                yield task,k,o,'flat',RATES[task][4],0,seed,off
        if task=='16':
            for k,o,lr in [('v2','mu',.08),('Ports','row',.08),('Ports','adam',.125)]:
                for seed,off in SEEDS[:2]:
                    yield task,k,o,'flat',lr,0,seed,off
    else:
        for v,k,o,s,lr in PLAN:
            if v==task and (group=='dense')==is_dense(k):
                for seed,off in SEEDS:
                    yield v,k,o,s,lr,0,seed,off


# END OF LOCKED EXPERIMENT


class Extent:
    """One symbolic payload, for dry runs only."""
    def __init__(self,size):
        self.size = size

    def __len__(self):
        return self.size

    def clear(self):
        self.size = 0


class ShapeArena(Arena):
    def rows(self,n,w):
        return [Extent(n*w)]


def dry_run(spec,kind,opt,n=N,d=D,l=L,b=B,heads=HEADS,ff=FF,a=A,r=R,vocab=None,
            chunk=CHUNK,mode='material',tile=TILE,block=None,
            width=None,support=None,buckets=BUCKETS):
    """Replay tensor lifetimes. Identical successive tiles need one representative."""
    ar = ShapeArena()
    def take(name,size):
        return ar.alloc(name,1,size)
    h,s,m = d//2,d//4,b*n
    v = vocab or V
    q,t = min(chunk,m),m*d
    if d==D:
        l = L
    chord = not is_dense(kind)
    legacy = kind in ('v2','v4')
    pre = kind=='withNorm'
    bounded = kind in HYBRID and kind!='noBound'
    routed = kind in V4
    ck,stream = mode=='checkpoint',mode!='material'
    # Independently construct body and bank allocations, including tied storage.
    legs = l*2*h*(a+r)
    if chord:
        vectors = 2*l*s
        if routed:
            vectors += v*WIDTH+(v+1)*U+v*U+2*v
        else:
            vectors += 2*l*v
            if kind in HYBRID and kind!='noCopy':
                vectors += v
        body = legs+vectors
    else:
        body = l*(4*d*d+2*d*ff+heads*buckets)
    name = bank_of(kind)
    feat = 0
    matrices = []
    if name in SPARSE or name=='v5':
        g,f = sparse_shape(d,v,name,support)
        matrices.extend(((v,g+f),(v,g+f)))
    if name in ('v5','SharedU'):
        feat = d//2 if name=='SharedU' else width or (CODE if d==D else d//16)
        matrices.extend(((v,feat),(feat,d),(feat,d)))
    if name=='v2':
        matrices = [(v,d),(v,d)]
    take('body',body)
    for x,y in matrices:
        ar.alloc('bank',x,y)
    p = ar.live
    assert p==spec['params'] and p-body==spec['bank']
    if opt in PATH:
        take('vector moments',2*vectors)
        for _ in range(2*l):
            for k in (a,r):
                take('leg momentum',h*k)
                take('leg row energy',h)
        for x,y in matrices:
            take('vocabulary momentum',x*y)
            take('vocabulary row energy',x)
    elif opt=='mu':
        take('leg momentum',legs)
        take('AdamW state',2*(p-legs))
    elif opt=='row':
        take('body state',body)
        for x,y in matrices:
            ar.alloc('first moment',x,y)
            take('row state',x)
            take('column state',y)
    else:
        take('AdamW moments',2*p)
    assert ar.live-p==spec['state']
    base = ar.live
    ar.begin(base)
    grad = take('gradients',p)
    ids = take('input and target',2*m)
    pi = None
    if routed:
        fifo = take('FIFO',v*K)
        pi = take('positions and weights',2*m*K)
        ar.free(fifo)
        dpi = take('slot adjoints',m*K)
    elif chord:
        last = take('last',v)
        pi = take('plan',m)
        ar.free(last)
    x = take('state',t)

    def branch(f,reverse):
        mixbuf = []
        u = m if legacy else min(m,tile)
        if f:
            mixbuf.append(take('powers',(n.bit_length()-1)*s))
            if bounded:
                mixbuf.append(take('gain',s))
            if legacy:
                mixbuf.extend((take('mix',m*h),take('gates',0 if routed else m)))
            else:
                z = min(block or BLOCK,n)
                j = n//z
                u = min(z,tile)
                mixbuf.extend((take('endpoints',j*s),take('stack',(j.bit_length()-1)*s)))
                if reverse and j>1:
                    ar.free(take('suffix',z*s),take('leg auxiliaries',2*h))
                mixbuf.extend((take('local mix',z*h),take('local gates',0 if routed else z)))
        elif pre:
            mixbuf.extend((take('normalized',u*h),take('scale',u)))
        mid = take('first leg',u*h)
        y = take('second leg',u*h)
        dt = take('leg adjoint',u*h) if reverse else None
        ar.free(mid,y)
        if reverse and f:
            ar.free(take('tile mixer adjoint',u*h))
        ar.free(dt,*mixbuf)

    def dense_forward():
        tape = [take('norm',t+m),take('QKV',3*t),take('heads',t)]
        tape.append(take('statistics' if stream else 'probabilities',
                         2*m*heads if stream else heads*m*(n+1)//2))
        if stream:
            ar.free(take('row',n))
        ar.free(take('output',t))
        tape.extend([take('norm2',t+m),take('hidden',m*ff)])
        ar.free(take('ff output',t))
        return tape

    tapes = []
    for _ in range(l):
        if chord:
            branch(True,False)
            branch(False,False)
        elif ck:
            tapes.append(x)
            x = take('working copy',t)
            ar.free(*dense_forward())
        else:
            tapes.append(dense_forward())
    aux = take('auxiliary',m) if kind=='denseaux' else None
    dx = take('state adjoint',t)
    full = legacy or not stream and not chord
    outputs = [take('norm', (m if full else q)*(d+1))]
    if feat:
        outputs.append(take('features',q*feat))
    outputs.append(take('logits',q*v))
    if feat:
        outputs.append(take('feature adjoint',q*feat))
    ar.free(*outputs)
    if not chord:
        ar.free(x)
    for _ in range(l):
        if chord:
            branch(False,True)
            branch(True,True)
        else:
            tape = tapes.pop()
            if ck:
                boundary = tape
                tape = dense_forward()
                ar.free(boundary)
            dh = take('hidden adjoint',m*ff)
            dr = take('projection adjoint',t)
            ar.free(dh,dr,tape.pop(),tape.pop())
            att = [take('head adjoint',t),take('QKV adjoints',3*t),
                   take('rows',n*(1+int(stream)))]
            ar.free(*att,*tape,aux)
            aux = None
    ar.free(dx,pi)
    if chord:
        ar.free(x)
    if routed:
        ar.free(dpi)
        ar.free(take('inverted lists',8*v),take('digits',WIDTH))
    ar.free(ids)
    if spec['work']:
        k = max(a,r)
        ar.free(take('Gram',k*k),take('NS iterate',k*k))
    ar.free(grad)
    assert ar.live==base and ar.peak==spec['peak'],(kind,n,d,ar.peak,spec)
    return ar.at_peak


def production():
    """Equal-depth per-update accounting, no training or performance projection."""
    labels = (('v5','opt','material'),('v5','adam','material'),('v2','adam','material'),
              ('dense','adam','material'),('dense','adam','stream'),
              ('dense','adam','checkpoint'),('dense-v5','adam','checkpoint'))
    names = ('v5opt','v5adam','v2','material','stream','full','matched')
    totals = Counter()
    for n in (4096,32768,131072,1048576):
        for d,l,a,r in ((768,12,16,24),(2048,24,32,32),(4096,48,32,64),(8192,80,64,64)):
            v = 32768
            hits = n-min(v,n//2)
            common,tail = sparse_shape(d,v,'v5')
            assert common<d//4 and common+tail<d and 0<d//16<=d//4
            # Explicit two-sided sparse perfect matchings and all-positive
            # rank-one fill. Both cyclic complements enumerate d-g channels.
            for first in (d//2,0):
                chosen = [j if j<first else j+common for j in range(d-common)]
                chosen.extend(range(first,first+common))
                assert sorted(chosen)==list(range(d)) and v>=d
            assert d//16>=1
            if d==8192:
                assert (common,tail)==(64,16)
            cases = {}
            for key,(kind,opt,mode) in zip(names,labels):
                kw = dict(n=n,d=d,l=l,a=a,r=r,vocab=v,heads=d//64,buckets=128,
                          ff=4*d,chunk=128,tile=128,block=1024,mode=mode)
                spec = ledger(kind,opt,hits,**kw)
                spec['site'] = dry_run(spec,kind,opt,**kw)
                assert spec['peak']==2*spec['params']+spec['state']+2*n+spec['cache']
                cases[key] = spec
            assert cases['v5opt']['bank']==cases['matched']['bank']
            assert cases['v5opt']['parts'][3]==cases['matched']['parts'][3]
            for key in names[:2]:
                for ref in names[1 if key=='v5opt' else 2:]:
                    for scale in (1,100,1000,10000):
                        totals[key,ref,scale] += all(cases[ref][j]>=scale*cases[key][j]
                                                     for j in ('cost','peak'))
            emit('SHAPE',[n,d,l,a,r,hits,common,tail,d//16,cases])
    emit('CROSS',[[*k,x] for k,x in sorted(totals.items())])


@lru_cache(None)
def stream_head_ops(h):
    ran = range(h*D//HEADS,(h+1)*D//HEADS)
    forward = 'def f(y,s,v):\n'
    reverse = 'def b(dq,dk,dv,q,k,dy,s,e):\n'
    for j in ran:
        forward += f' y[{j}] += s*v[{j}]\n'
        reverse += (f' dq[{j}] += e*k[{j}]\n dk[{j}] += e*q[{j}]\n'
                    f' dv[{j}] += s*dy[{j}]\n')
    env = {}
    exec(forward+reverse,env)
    return dotfun(D//HEADS,h*D//HEADS),env['f'],env['b']


def stream_attention(ar,q,k,v,bias,n,stream):
    m = len(q)
    y = ar.alloc('heads',m,D)
    if stream:
        probs = ar.alloc('row statistics',HEADS,2*m)
        work = ar.alloc('streamed row',1,n)
    else:
        probs = ar.alloc('causal probabilities',HEADS,m*(n+1)//2)
    scale = ATT_SCALE
    for head in range(HEADS):
        dot,emit,_ = stream_head_ops(head)
        w,rel = work[0] if stream else probs[head],bias[head]
        off = 0
        for i,row in enumerate(q):
            start = i-i%n
            if stream:
                off = 0
            mx = -math.inf
            for j in range(start,i+1):
                s = dot(row,k[j])*scale+rel[i-j if i-j<BUCKETS else BUCKETS-1]
                w[off+j-start] = s
                if s>mx:
                    mx=s
            total = ZERO
            for j in range(off,off+i-start+1):
                w[j] = EXP(w[j]-mx)
                total += w[j]
            inv = 1.0/total
            if stream:
                probs[head][2*i],probs[head][2*i+1] = mx,inv
            for j in range(start,i+1):
                w[off] *= inv
                emit(y[i],w[off],v[j])
                off += 1
    if stream:
        ar.free(work)
    return y,probs


def stream_att_back(ar,q,k,v,probs,dy,db,n,bias,stream):
    m = len(q)
    dq,dk,dv = (ar.alloc(label,m,D) for label in ('dQ','dK','dV'))
    tmp = ar.alloc('score adjoint',1,n)
    dw = tmp[0]
    work = ar.alloc('recovered row',1,n) if stream else None
    scale = ATT_SCALE
    for head in range(HEADS):
        dot,_,push = stream_head_ops(head)
        w,rel = work[0] if stream else probs[head],db[head]
        off = 0
        for i,t in enumerate(dy):
            start = i-i%n
            if stream:
                off = 0
                mx,inv = probs[head][2*i],probs[head][2*i+1]
                for j in range(start,i+1):
                    s = dot(q[i],k[j])*scale+bias[head][min(i-j,BUCKETS-1)]
                    w[j-start] = EXP(s-mx)*inv
            mu = ZERO
            for j in range(start,i+1):
                dw[j-start] = dot(t,v[j])
                mu += dw[j-start]*w[off+j-start]
            for j in range(start,i+1):
                s = w[off]
                e = (dw[j-start]-mu)*s
                rel[i-j if i-j<BUCKETS else BUCKETS-1] += e
                push(dq[i],dk[j],dv[j],q[i],k[j],t,s,e*scale)
                off += 1
    ar.free(tmp,work)
    return dq,dk,dv


def stream_dense_layer(ar,x,p,z,n,stream=False):
    u,iu = norm(ar,x)
    q,k,v = (linear(ar,u,p[z+t],t) for t in 'qkv')
    y,w = stream_attention(ar,q,k,v,p[z+'pos'],n,stream)
    t = linear(ar,y,p[z+'o'],'attention output')
    accumulate(x,t)
    ar.free(t)
    r,ir = norm(ar,x)
    hid = linear(ar,r,p[z+'f'],'hidden')
    for row in hid:
        for j,a in enumerate(row):
            row[j] = TANH(a)
    t = linear(ar,hid,p[z+'g'],'ff output')
    accumulate(x,t)
    ar.free(t)
    return u,iu,q,k,v,y,w,r,ir,hid


def stream_dense_back(ar,dx,p,g,z,n,tape,stream=False):
    u,iu,q,k,v,y,w,r,ir,hid = tape
    def lin(tag,x,d):
        return linear_back(ar,x,p[z+tag],g[z+tag],d)
    dh = lin('g',hid,dx)
    for row,t in zip(hid,dh):
        for j,vv in enumerate(row):
            t[j] *= 1.0-vv*vv
    dr = lin('f',r,dh)
    ar.free(hid,dh)
    norm_back(r,ir,dr)
    accumulate(dx,dr)
    ar.free(dr,ir,r)
    dy = lin('o',y,dx)
    dq,dk,dv = stream_att_back(ar,q,k,v,w,dy,g[z+'pos'],n,p[z+'pos'],stream)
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


def dense_replay(ar,p,g,kind,batch,mode):
    """Executable streaming schedules for small dimension audits."""
    n = len(batch[0])-1
    m = n*len(batch)
    name = bank_of(kind)
    ck = mode=='checkpoint'
    tokens = ar.alloc('inputs and targets',2,m)
    ids,labels = tokens
    for b,seq in enumerate(batch):
        for i in range(n):
            ids[b*n+i],labels[b*n+i] = seq[i:i+2]
    x = ar.alloc('state',m,D)
    embed(x,p,ids,False,n,name)
    tapes = []
    for i in range(L):
        if ck:
            tapes.append(x)
            x = ar.alloc('working copy',m,D)
            for a,b in zip(x,tapes[-1]):
                a[:] = b
        tape = stream_dense_layer(ar,x,p,str(i),n,True)
        if ck:
            ar.free(*tape)
        else:
            tapes.append(tape)
    loss,dx = head(ar,x,p,g,labels,n,None,False,name,ids,None,None)
    ar.free(x)
    for i in reversed(range(L)):
        tape = tapes.pop()
        if ck:
            boundary = tape
            tape = stream_dense_layer(ar,boundary,p,str(i),n,True)
            ar.free(boundary)
        stream_dense_back(ar,dx,p,g,str(i),n,tape,True)
    embed_back(dx,p,g,ids,name)
    ar.free(dx,tokens)
    return loss


def packed(values):
    return struct.pack('>'+str(len(values))+'d',*values)


def pack_model(loss,g,trace=()):
    return packed([loss]+[v for mat in (*g.values(),*trace) for row in mat for v in row])


def counted(case):
    global SCALAR,ZERO,EXP,LOG,TANH,SQRT,COS,BLOCK
    task,k,opt,sch,n,b,mode,size = case
    task_setup(task,k)
    saved = SCALAR,ZERO,EXP,LOG,TANH,SQRT,COS,BLOCK
    def wrap(f):
        return lambda x:Count.op(f(x))
    try:
        SCALAR,ZERO,BLOCK = Count,Count(0.),size
        EXP,LOG,TANH,SQRT,COS = map(wrap,saved[2:-1])
        ar = Arena()
        p,state = setup(ar,k,opt,17)
        base = ar.live
        batch = [s[:n+1] for s in corpus(10001,b)]
        hits = volume(batch,k,p,1) if k in V4 or k=='denseaux' else matches(batch)
        spec = ledger(k,opt,hits,n=n,b=b,mode=mode,cosine=sch=='cos')
        site = dry_run(spec,k,opt,n=n,b=b,mode=mode)
        assert base==spec['params']+spec['state']
        Count.ops = Count.loads = Count.stores = Count.integers = 0
        ar.begin(base)
        g = gradients(ar,p)
        if mode=='material':
            loss = model(ar,p,g,k,batch,aux=True)
        else:
            loss = dense_replay(ar,p,g,k,batch,mode)
        before = Count.ops
        assert before==sum(spec['parts'][:-1]),(case,before,spec)
        digest = hashlib.sha256(pack_model(loss,g)).hexdigest()
        lr = Count(.05)
        eta = lr*min(1.,SCALAR(128)/32) if sch=='taper' else rate(lr,1,sch=='cos')
        update(ar,p,g,state,opt,eta,1)
        ar.free(*g.values())
        assert ar.live==base and spec['peak']==ar.peak,(case,ar.peak,spec)
        index = (Count.integers,Count.loads,Count.stores)
        assert index==spec['indexing'],(case,index,spec)
        assert Count.ops==spec['cost']+2*(sch=='taper'),(case,Count.ops,spec)
        return [case,hits,Count.ops,ar.peak,site,index,digest]
    finally:
        SCALAR,ZERO,EXP,LOG,TANH,SQRT,COS,BLOCK = saved


def schedule(case):
    global BLOCK,SHIFT
    task,k = case
    task_setup(task,k)
    n = 128
    ar = Arena()
    p,state = setup(ar,k,'opt',17)
    base = ar.live
    saved = BLOCK
    rows = []
    rank = []
    for step in (0,1):
        SHIFT = DILATION if step else 0.
        rank.append(exact_ranks(p))
        batch = []
        for seq in corpus(10001,2,n):
            # Leave the last query's chosen cell with one early successor.
            key = seq[-2]
            if k=='routed':
                log = []
                tmp = greedy(ar,p,[key],1,log=log)
                ar.free(*tmp)
                key = log[0]
            batch.append((key,)+tuple((t+1)%V if t==key else t for t in seq[1:-2])+seq[-2:])
        ids = [t for seq in batch for t in seq[:-1]]
        if k=='v5':
            pi = plan(ar,ids,n)
            sources = [[r] for r in pi[0]]
            ar.free(pi)
        else:
            pi = greedy(ar,p,ids,n)
            sources = [row[:] for row in pi[0]]
            ar.free(*pi)
        assert all(r<0 or r<i and r//n==i//n for i,t in enumerate(sources) for r in t)
        reference = None
        for size in (128,64,32,16,8,4,2):
            BLOCK = size
            cross = [sum(i//n==b and r>=0 and r//size!=i//size
                         for i,row in enumerate(sources) for r in row) for b in range(2)]
            if size<n:
                assert min(cross)>0,(case,step,size,cross)
            hits = matches(batch) if k=='v5' else volume(batch,k,p,1)
            spec = ledger(k,'opt',hits,n=n,b=2)
            dry_run(spec,k,'opt',n=n,b=2)
            ar.begin(base)
            trace = []
            g = gradients(ar,p)
            loss = model(ar,p,g,k,batch,trace=trace,aux=True)
            buf = pack_model(loss,g,trace)
            if reference is None:
                reference = buf
            assert buf==reference,(case,step,size)
            assert ar.peak==spec['peak']
            ar.free(*g.values())
            assert ar.live==base
            rows.append([step,size,cross,spec['params'],ar.peak,spec['extra'],
                         len(buf),hashlib.sha256(buf).hexdigest()])
        BLOCK = saved
        SHIFT = 0.
        if not step:
            step_once(ar,p,state,base,k,'opt',.05,1,corpus(10002,2),'flat')
    return case,rows,rank,certificate(ar,p,k)


def leakage(task):
    task_setup(task,'routed')
    seq = corpus(170001)[0]
    ar = Arena()
    p,state = setup(ar,'routed','opt',17)
    base = ar.live
    initial = exact_ranks(p)
    for t in range(1,129):
        step_once(ar,p,state,base,'routed','opt',RATES['24'][3],t,corpus(10000+t),'taper')
    def run(seq,train=True,labels=None):
        watch = dict(states=[],norm=[],base=[],logits=[])
        trace = []
        g = gradients(ar,p) if train else None
        cells = []
        model(ar,p,g,'routed',[seq],trace=trace,watch=watch,aux=train,override=labels,log=cells)
        if g is not None:
            ar.free(*g.values())
        assert ar.live==base
        matrices = trace[:1]+[[[a] for a in cells]]+watch['states']+[watch[k] for k in ('norm','base','logits')]
        return [packed([v for mat in matrices for v in mat[i]]) for i in range(N)]
    original = run(seq)
    assert original==run(seq,False)==run(seq,True,[(a+1)%V for a in seq[1:]])
    assert min(map(len,original))>=2272
    for i in range(1,N+1):
        alt = seq[:i]+((seq[i]+1)%V,)+seq[i+1:]
        assert run(alt)[:i]==original[:i]
    return [task,len(original[0]),N,hashlib.sha256(b''.join(original)).hexdigest(),
            [initial,exact_ranks(p)],certificate(ar,p,'routed')]


def path_audit(task):
    """Independent coordinate enumeration by hidden (block, offset)."""
    kind = 'routed' if task in ROUTE else 'v5'
    task_setup(task,kind)
    ar = Arena()
    p,state = setup(ar,kind,'opt',17)
    groups = []
    for layer in range(L):
        for leg in 'FG':
            z = str(layer)+leg
            for i in range(A):
                role = 2 if leg=='G' else int(i>=A//2)
                for j in range(R):
                    # Hidden j of input block i enters output block j at column i.
                    groups.append((z+'a',i*R+j,[(i*R+j,k) for k in range(R)],LEG_RATES[role]))
                    groups.append((z+'b',j*A+i,[(j*A+k,i) for k in range(A)],LEG_RATES[role]))
    for key,factor in BANK_RATES.items():
        for i,row in enumerate(p[key]):
            groups.append((key,i,[(i,j) for j in range(len(row))],factor))
    coordinates = [(key,i,j) for key,_,pairs,_ in groups for i,j in pairs]
    assert len(set(coordinates))==len(coordinates)==sum(
        len(row) for key,w in p.items() if compressed(key) for row in w)
    rng = random.Random(303)
    h = hashlib.sha256()
    for t in (1,2,3):
        g = gradients(ar,p)
        for matrix in g.values():
            for row in matrix:
                for j in range(len(row)):
                    row[j] = rng.uniform(-1.,1.)
        before = []
        for key,index,pairs,factor in groups:
            v = .999*state[key][1][0][index]
            for i,j in pairs:
                v += g[key][i][j]*g[key][i][j]
            c = .001/(1.-.999**t)+(.005+t*t*.000003)
            scale = (.08*(factor/4))/(math.sqrt((c/len(pairs))*v)+1e-8)
            for i,j in pairs:
                a = g[key][i][j]
                m = .9*state[key][0][i][j]+a
                w = (1.-.08*.01)*p[key][i][j]-scale*((.3/(1.-.9**t))*m+a)
                before.append((key,i,j,index,w,m,v))
        update(ar,p,g,state,'opt',.08,t)
        for key,i,j,index,w,m,v in before:
            buf = packed((p[key][i][j],state[key][0][i][j],state[key][1][0][index]))
            assert buf==packed((w,m,v))
            h.update(buf)
        ar.free(*g.values())
    return [task,len(groups),len(coordinates),3,h.hexdigest()]


def audits(pool):
    for task in ('16','24','512'):
        emit('PATH',path_audit(task))
    jobs = []
    for k,opt in CONTROLS+tuple((k,'opt') for k in SWEEP)+(('v2','mu'),('Ports','row'),('Ports','adam')):
        jobs.append(('16',k,opt,'flat',16,1,'material',16))
    for task in ('16','32','shuffle','24','512'):
        for opt in ('adam','opt'):
            learned = task in ROUTE
            jobs.append((task,'routed' if learned else 'v5',opt,'taper' if learned else 'cos',
                         64,1,'material',16))
        if task in ROUTE:
            jobs.append((task,'v4','adam','taper',64,1,'material',16))
    for task in FIXED+ROUTE:
        for arm,opt in (LEARNED if task in ROUTE else MAIN):
            for sch in (('taper',) if task in ROUTE else ('cos','flat')):
                jobs.append((task,arm,opt,sch,64,1,'material',32))
    for task,k in [('16','v5'),('32','v5'),('24','routed'),('512','routed')]:
        for size in (2,4,8,16,32,64):
            jobs.append((task,k,'opt','flat',64,2,'material',size))
    for k in ROUTED_TESTS:
        jobs.append(('24',k,'opt','taper',64,1,'material',32))
    for opt in ('independent','damped'):
        jobs.append(('24','routed',opt,'taper',64,1,'material',32))
    jobs.append(('24','denseaux','adam','taper',16,1,'material',16))
    for k in ('dense','dense-v5'):
        for mode in ('material','stream','checkpoint'):
            jobs.append(('32',k,'adam','cos',16,2,mode,16))
    results = pool.map(counted,list(dict.fromkeys(jobs)),1)
    for row in results:
        emit('COUNT',row)
    for k in ('dense','dense-v5'):
        assert len({row[-1] for row in results if row[0][1]==k and row[0][4:6]==(16,2)})==1
    for row in pool.map(schedule,[('16','v5'),('32','v5'),('24','routed'),('512','routed')]):
        emit('BLOCK',row)
    for row in pool.map(leakage,ROUTE):
        emit('LEAK',row)


def margins(job):
    """Post-lock explanatory replays on the two development seeds only."""
    kind,opt,lr,seed,off = job
    assert (seed,off) in SEEDS[:2]
    task_setup('16',kind)
    ar = Arena()
    p,state = setup(ar,kind,opt,seed)
    base = ar.live
    for t in range(1,STEPS+1):
        step_once(ar,p,state,base,kind,opt,lr,t,corpus(off+t),'flat')

    def assay(batch):
        n = len(batch[0])-1
        trace = []
        m = Metrics(n)
        loss = model(ar,p,None,kind,batch,metrics=m,trace=trace)
        ids = [a for seq in batch for a in seq[:-1]]
        lab = [a for seq in batch for a in seq[1:]]
        pi = plan(ar,ids,n)
        sites = [i for i in range(len(ids)) if i%n>=n-16 and i%2]
        assert all(ids[pi[0][i]]==lab[i] and pi[0][i]>=0 for i in sites)
        def measure(x):
            watch = dict(norm=[],base=[],logits=[])
            head(ar,x,p,None,lab,n,None,False,kind,ids,pi,watch)
            out = watch['logits']
            delta = [out[i][lab[i]]-max(v for j,v in enumerate(out[i]) if j!=lab[i]) for i in sites]
            assert all(delta)
            return [sum(x>0 for x in delta),min(delta),math.fsum(delta)/len(delta)]
        observed = measure(trace[-1])
        assert observed[0]/len(sites)==m.result(loss)[1]
        results = []
        for mask in ('route','scan','last scan'):
            x = [row.copy() for row in trace[0]]
            norms = []
            for i in range(L):
                z = str(i)
                buf = mix(ar,x,p,z,ids,pi,n)
                a,_ = leg_ops(A)
                b,_ = leg_ops(R)
                norms.append([])
                mid,y = [0.]*H,[0.]*H
                for t,row in enumerate(buf[0]):
                    if mask=='route':
                        row[H//2:] = [0.]*(H//2)
                    elif mask=='scan' or i==L-1:
                        row[:H//2] = [0.]*(H//2)
                    a(row,p[z+'Fa'],mid)
                    b(mid,p[z+'Fb'],y)
                    for j,v in enumerate(y):
                        x[t][j] += ALPHA*v
                    if t%n>=n-16 and t%2:
                        norms[-1].append(ALPHA*math.hypot(*y))
                ar.free(*buf)
                shear(ar,x,None,p,None,z+'G',ids,pi,n,kind=='v2',None)
            results.append([measure(x),[math.fsum(a)/len(a) for a in norms]])
        ar.free(pi)
        assert ar.live==base
        return [len(sites),observed,*results]
    return [job,assay(corpus(off+6000,24)),assay(corpus(off+7000,6,128)),certificate(ar,p,kind)]


def interventions(pool):
    tasks = [(k,o,eta,seed,off) for k,o,eta in
             [('v2','adam',.05),('v2','mu',.08),('Ports','adam',.125),('Ports','row',.08)]
             for seed,off in SEEDS[:2]]
    for result in pool.map(margins,tasks):
        emit('MARGIN',result)


def fd_job(job):
    """One exact assignment of coordinates to non-flat, causal witnesses."""
    global BLOCK
    task,index,parts = job
    k = 'routed' if task in ROUTE else 'v5'
    task_setup(task,k)
    original,BLOCK = BLOCK,2
    ar = Arena()
    p,_ = setup(ar,k,'none',303)
    count = ar.live
    # Well-separated hard winners. Both one- and two-slot reads are exercised.
    if k=='routed':
        for t,row in enumerate(p['address']):
            cell = (t+1)%V
            off = WIDTH
            for radix in reversed(RADICES):
                off -= radix
                for j in range(radix):
                    row[off+j] = .35*(j==cell%radix)+.01*row[off+j]
                cell //= radix
    for row in p['boost']:
        row[:] = [.35,.55][:len(row)]
    jobs = {}
    for name,w in p.items():
        for i,row in enumerate(w):
            for j in range(len(row)):
                if name.endswith('gate'):
                    t = (j-2*i)%V
                elif name in ('inputproj','proj') or name[0].isdigit():
                    t = (i+j*3)%min(16,V)
                else:
                    t = i%V
                if t%parts!=index:
                    continue
                a,u,v = (t+1)%V,(t+2)%V,(t+3)%V
                seq = (a,u,t,a,v,t,t,t,u)
                jobs.setdefault(seq,[]).append((name,i,j))
    worst = absolute = 0.
    where = None
    checked = retries = 0
    per = Counter()
    for seq,coords in jobs.items():
        g = gradients(ar,p)
        log = []
        model(ar,p,g,k,[seq],aux=True,log=log)
        for name,i,j in coords:
            target = g[name][i][j]
            assert target and math.isfinite(target),(job,name,i,j,target)
            row = p[name][i]
            val0 = row[j]
            def val(h):
                row[j] = val0+h
                if V==512 and name=='address':
                    # LM forward is locally constant in the address logits.
                    pi = []
                    bank = greedy(ar,p,seq[:-1],8,log=pi)
                    ar.free(*bank)
                    assert pi==log
                    return sparse_copy(ar,p,None,seq[:-1],seq[1:],8,0.)
                new = []
                loss = model(ar,p,None,k,[seq],aux=True,log=new)
                assert log==new
                return loss
            def estimate(h):
                return (8*(val(h)-val(-h))-(val(2*h)-val(-2*h)))/(12*h)
            h = .0005 if abs(target)>1e-5 else .003
            est = estimate(h)
            if abs(est-target)>4e-7*max(abs(target),abs(est)):
                retries += 1
                # Pick by consistency of two spacings, not closeness to backprop.
                candidates = []
                for dh in (.00015,.0012,.007,.02,.06):
                    v1,v2 = estimate(dh),estimate(dh/2)
                    candidates.append((abs(v1-v2)+1e-16/dh,v2))
                est = min(candidates)[1]
            row[j] = val0
            err = abs(est-target)
            rel = err/max(abs(target),abs(est))
            assert math.isfinite(rel)
            if rel>worst:
                worst,where = rel,[name,i,j,target,est]
            absolute = max(absolute,err)
            checked += 1
            per[name] += 1
        ar.free(*g.values())
        assert ar.live==count
    BLOCK = original
    return task,count,checked,worst,absolute,where,retries,per


def differences(pool,selected=None,part=0,shards=1):
    for task,parts in [('16',8),('32',8),('shuffle',8),('24',8),('512',32)]:
        if selected and selected!=task:
            continue
        jobs = [(task,j,parts) for j in range(parts)]
        if part:
            jobs = jobs[part-1::shards]
        rows = pool.map(fd_job,jobs,1)
        worst = max(rows,key=lambda x:x[3])
        params = rows[0][1]
        checked = sum(x[2] for x in rows)
        per = sum((x[-1] for x in rows),Counter())
        emit('FD_PART' if part else 'FD',[task,params,checked,worst[3],max(x[4] for x in rows),worst[5],
                   sum(x[6] for x in rows),dict(sorted(per.items()))])
        assert (0<checked<=params if part else checked==params) and worst[3]<1e-6


def emit(label,item):
    print(label,json.dumps(item,separators=(',',':'),allow_nan=False),flush=True)


def stamp():
    src = Path(__file__).read_bytes().split(b'# END OF LOCKED EXPERIMENT')[0]
    return hashlib.sha256(src+repr(PLAN).encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,epilog="""
lock                         Print the SHA-256 stamp and the selected plan.
pilot                        Recompute 34 five-rate searches on seed 303.
audit                        Count, arena, block replay and leakage tests.
fd [task]                    Five-point derivatives, all tasks by default.
grid                         Symbolic production cases and crossings.
intervene                    Remove scan or route on two dev trajectories.
main 16|32|shuffle           Ten-seed v2 and v5 races, both schedules.
dense 16|32|shuffle          Dense with and without auxiliary supervision.
common 16|32|shuffle         Additional v5 trials to match the v2 rates.
routercheck 24               Development checks on context initialization and damping.
semcommon 24|512             Additional v5 trials to match the v4a rate.
semantic 24|512              Alias and homonym experiments.
controls 16|32|shuffle       Development ablations and predecessor models.

Use --part 1 --shards 5 through --part 5 --shards 5 for shorter Dense runs.
For fd 512, --part i --shards 4 distributes the 32 disjoint coordinate groups
by index mod 4. Sum checked counts and take maxima across the four outputs.
The recommended reproduction order is lock, pilot, then the experiments.
""")
    ap.add_argument('mode',choices=['intervene','lock','pilot','audit','fd','grid','main','common','dense','semantic','semcommon','routercheck','controls'])
    ap.add_argument('task',choices=FIXED+ROUTE,nargs='?')
    ap.add_argument('--stamp',help='Required for all runs involving confirmation seeds. Use lock to see the SHA-256.')
    ap.add_argument('--part',type=int,default=0,help='1-based shard index, 0 runs every shard')
    ap.add_argument('--shards',type=int,default=1)
    ap.add_argument('--workers',type=int,default=8)
    args = ap.parse_args()
    if not __debug__:
        ap.error('assertions required')
    label = stamp()
    mode,task = args.mode,args.task
    if mode in ('main','common','dense','semantic','semcommon') and args.stamp!=label:
        ap.error('frozen source/plan SHA-256 mismatch')
    if mode in ('main','common','dense','controls') and task not in FIXED:
        ap.error('choose 16, 32 or shuffle')
    if mode=='routercheck' and task!='24':
        ap.error('choose 24 for controller development checks')
    if mode in ('semantic','semcommon') and task not in ROUTE:
        ap.error('choose 24 or 512')
    if args.workers<1 or not (args.shards>=1 and 0<=args.part<=args.shards):
        ap.error('invalid shard or worker count')
    if args.part and mode not in ('main','common','controls','semantic','semcommon','routercheck','dense','fd'):
        ap.error('this mode is not sharded')
    if mode=='fd' and args.part and (task!='512' or args.shards>32):
        ap.error('choose fd 512 for up to 32 shards')
    emit('STAMP',[label,mode,task,args.part,args.shards])
    if mode=='lock':
        emit('PLAN',PLAN)
        return
    if mode=='grid':
        return production()
    with mp.Pool(args.workers) as pool:
        if mode=='intervene':
            return interventions(pool)
        if mode=='pilot':
            return pilot(pool)
        if mode=='audit':
            return audits(pool)
        if mode=='fd':
            return differences(pool,task,args.part,args.shards)
        if mode in ('controls','routercheck'):
            seeds = SEEDS[:2]
        elif task in ROUTE:
            seeds = SEEDS[:6 if task=='24' else 4]
        else:
            seeds = SEEDS
        for layout in (LAYOUTS if task=='24' else (3,)):
            emit('SPLIT',[layout,check_samples(task,layout,seeds)])
        jobs = list(jobs_for(task,mode))
        if args.part:
            jobs = jobs[args.part-1::args.shards]
        assert jobs or mode in ('common','semcommon')
        for row in pool.imap(trial,jobs,1):
            emit('RUN',row)
        assert stamp()==label


if __name__=='__main__':
    main()


