#!/usr/bin/env python3
# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord
"""Chord v5-Opt revision 2. CPython 3.10 standard library, assertions required.
Adapted from the supplied v4c (v2 full bank) and v4a numerical kernels.
See --help. Commands re-derive their own training costs and memory peaks.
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
V, N, B, L = 16, 64, 1, 4
CHUNK = 16
INV_D, ALPHA = 1.0/D, 1.0/L
EXP, LOG, TANH, SQRT, COS = math.exp, math.log, math.tanh, math.sqrt, math.cos
SCALAR = float
ZERO = 0.0
STEPS, INTERVAL = 192, 16
JOINT = (1.20,1.10,1.03)
LOSS_ONLY = (1.36,1.28,1.22)



DEV = ((17,10000),(1001,40000))
PRIOR = ((2027,70000),(4099,100000),(6007,130000),(8191,160000))
VIRGIN = ((10007,190000),(12289,220000))
HELD = PRIOR+VIRGIN
TRANSFER_HELD = PRIOR[:2]
TASKS = ('16','32','shuffle')
LAYOUTS = (3,7,91,228,270)
GRID = (.032,.05,.08,.125,.18)
SHUFFLE_GRID = (.02,.05,.08,.125,.20)
TRANSFER_GRID = (.028,.048,.062,.09,.18)
K,U = 2,4
DECAY_SCALE = .4
BETA,BOOST,FLOOR = 2.,4.,.01
RADICES,WIDTH = (4,6),10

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


@lru_cache(None)
def edges(n):
    assert n>=2 and n&(n-1)==0
    links = []
    j = 1
    while j<n:
        links.extend((i-j,i,j.bit_length()-1) for i in range(2*j-1,n,2*j))
        j *= 2
    j //= 4
    while j:
        links.extend((i-j,i,j.bit_length()-1) for i in range(3*j-1,n,2*j))
        j //= 2
    return links


def sigmoid(t):
    return 1.0/(1.0+EXP(-t))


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


def mix(ar,x,p,z,ids,pi,n):
    m = len(x)
    theta,gain = p[z+'scan']
    s = len(theta)
    y = ar.alloc('mixer',m,H)
    powers = ar.alloc('dyadic powers',n.bit_length()-1,s)
    for j,t in enumerate(theta):
        powers[0][j] = sigmoid(t*DECAY_SCALE if V==24 else t)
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


def mix_back(x,dx,buf,p,g,z,ids,pi,n,dy):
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
        for a,b,t in reversed(edges(n)):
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
        dtheta[j] *= r*(1.0-r)
        if V==24:
            dtheta[j] *= DECAY_SCALE


@lru_cache(None)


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


def shear(ar,x,dx,p,g,z,ids,pi,n,increments):
    # x and dx hold both halves throughout. A reverse call replays one shear.
    if increments is not None:
        changes = []
        increments.append((z,changes))
    m = len(x)
    is_f = z[-1]=='F'
    shift = 0 if is_f else H
    if is_f:
        buf = mix(ar,x,p,z[:-1],ids,pi,n)
        src = buf[0]
    else:
        src = x
    t = ar.alloc('first leg',m,H)
    y = ar.alloc('second leg',m,H)
    f,fb = leg_ops(A)
    k,kb = leg_ops(R)
    wa,wb = p[z+'a'],p[z+'b']
    for i,row in enumerate(x):
        f(src[i],wa,t[i])
        k(t[i],wb,y[i])
        for j,v in enumerate(y[i]):
            if not is_f:
                v = TANH(v)
            if dx is None:
                row[shift+j] += v*ALPHA
            else:
                row[shift+j] -= v*ALPHA
                da = dx[i][shift+j]*ALPHA
                y[i][j] = da if is_f else da*(1.0-v*v)
            if increments is not None:
                changes.append((v*ALPHA,math.ulp(row[shift+j])))
    if dx is not None:
        dt = ar.alloc('leg adjoint',m,H)
        for a,b,c in zip(t,y,dt):
            kb(a,wb,b,g[z+'b'],c)
        ar.free(t,y)
        ds = ar.alloc('scan adjoint',m,H) if is_f else dx
        for a,b,c in zip(src,dt,ds):
            fb(a,wa,b,g[z+'a'],c)
        ar.free(dt)
        if is_f:
            mix_back(x,dx,buf,p,g,z[:-1],ids,pi,n,ds)
            ar.free(ds)
    else:
        ar.free(t,y)
    if is_f:
        ar.free(*buf)


def head(ar,y,p,g,labels,n,metrics,ids,pi):
    m = len(y)
    w = p['head']
    scale = SCALAR(1.0)/m
    dy = ar.alloc('d hidden',m,D) if g is not None else None
    loss = ZERO
    for start in range(0,m,CHUNK):
        cnt = min(CHUNK,m-start)
        chunk = ar.alloc('vocabulary chunk',cnt,V)
        matmul(D)(y[start:start+cnt],w,chunk)
        for i,row in enumerate(chunk,start):
            if 'boost' in p:
                two = int(len(pi[0][i])==2 and pi[0][i][1]>=0)
                gain = BOOST*p['boost'][ids[i]][two]
                for r,a in zip(pi[0][i],pi[1][i]):
                    if r>=0:
                        row[ids[r]] += gain*a
            tok = labels[i]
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
                metrics.observe(i%n,err,hit,tok)
            if dy is not None:
                inv = 1.0/total
                for j in range(V):
                    row[j] = (row[j]*inv-int(j==tok))*scale
                if 'boost' in p:
                    dg = g['boost'][ids[i]]
                    for j,r in enumerate(pi[0][i]):
                        if r>=0:
                            dz = row[ids[r]]
                            dg[two] += BOOST*dz*pi[1][i][j]
                            pi[3][i][j] += gain*dz
        if dy is not None:
            f = dotfun(V)
            for j,col in enumerate(zip(*w)):
                for i,row in enumerate(chunk,start):
                    dy[i][j] = f(col,row)
            f = dotfun(cnt)
            columns = tuple(zip(*y[start:start+cnt]))
            for t,row in zip(zip(*chunk),g['head']):
                for j,col in enumerate(columns):
                    row[j] += f(col,t)
        ar.free(chunk)
    return loss*scale,dy


def isleg(name):
    return name[-1] in 'ab' and name[0].isdigit()



def initialize(ar,seed):
    rng = random.Random(seed)
    p = {}
    def draw(name,n,w,std):
        z = p[name] = ar.alloc(name,n,w)
        for row in z:
            for j in range(w):
                row[j] = SCALAR(rng.gauss(0.,std))
    draw('embedding',V,D,.35)
    draw('head',V,D,D**-.5)
    for i in range(L):
        z = str(i)
        for t in 'FG':
            draw(z+t+'a',H,R,R**-.5)
            draw(z+t+'b',H,A,A**-.5)
        s = H//2
        if V==24:
            draw(z+'scan',2,s,.6)
        else:
            scan = p[z+'scan'] = ar.alloc('scan weights',2,s)
            for j in range(s):
                tau = 1.25*16**(j/(s-1))
                r = math.exp(-1./tau)
                scan[0][j] = SCALAR(math.log(r/(1-r)))
                scan[1][j] = SCALAR(math.sqrt(1-r*r))
            draw(z+'gate',2,V,.1)
    if V==24:
        draw('address',V,WIDTH,.08)
        draw('contextQ',V,U,.25)
        draw('contextK',V+1,U,.25)
        p['boost'] = ar.alloc('copy logit',V,2)
    return p


def capture(trace,x):
    if trace is not None:
        trace.append([row.copy() for row in x])



def model(ar,p,g,batch,metrics=None,trace=None,probe=False,increments=None):
    n = len(batch[0])-1
    m = n*len(batch)
    tokens = ar.alloc('inputs and targets',2,m)
    ids,labels = tokens
    for b,seq in enumerate(batch):
        for t in range(n):
            ids[b*n+t],labels[b*n+t] = seq[t],seq[t+1]
    pi = greedy(ar,p,ids,n) if V==24 else plan(ar,ids,n)
    x = ar.alloc('residual state',m,D)
    for i,row in enumerate(x):
        if probe:
            row[(i//n)%D] = float((i//n)//D==i%n)
        else:
            row[:] = p['embedding'][ids[i]]
    capture(trace,x)
    for i in range(L):
        for tag in 'FG':
            shear(ar,x,None,p,None,str(i)+tag,ids,pi,n,increments)
        capture(trace,x)
    y,inv = norm(ar,x)
    loss,dx = head(ar,y,p,g,labels,n,metrics,ids,pi)
    if dx is not None:
        norm_back(y,inv,dx)
    ar.free(y,inv)
    if dx is not None:
        for i in reversed(range(L)):
            for tag in 'GF':
                shear(ar,x,dx,p,g,str(i)+tag,ids,pi,n,increments)
            capture(trace,x)
        for i,row in enumerate(dx):
            d = g['embedding'][ids[i]]
            for j,a in enumerate(row):
                d[j] += a
        ar.free(dx)
    ar.free(x)
    if V==24:
        if g is not None:
            greedy_back(p,g,ids,n,pi)
        ar.free(*pi)
        if g is not None and not probe and trace is None:
            loss = sparse_copy(ar,p,g,ids,labels,n,loss)
    else:
        ar.free(pi)
    ar.free(tokens)
    return loss


def gradients(ar,p):
    return {k:ar.alloc('gradient',len(w),len(w[0])) for k,w in p.items()}



def configure(task,layout=3):
    global V,PERM,UNDO,LAYOUT
    V = 32 if task=='shuffle' else int(task)
    LAYOUT = layout
    vocabulary.cache_clear()
    PERM = list(range(V))
    if task=='shuffle':
        random.Random(20261209).shuffle(PERM)
    UNDO = [PERM.index(t) for t in range(V)]


def data(seed,batch,n=N):
    if V==24:
        return semantic(seed,batch,n)
    return [tuple(PERM[t] for t in row) for row in canonical(seed,batch,n)]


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


# Only the generator and diagnostics know this language.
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


class SemanticMetrics:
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



def validate(ar,p,batch):
    metrics = SemanticMetrics(batch) if V==24 else Metrics(len(batch[0])-1)
    base = ar.live
    loss = model(ar,p,None,batch,metrics)
    assert ar.live==base
    result = metrics.result(loss)
    assert all(map(math.isfinite,result))
    return result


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


def targets(v):
    if v==16:
        return JOINT,LOSS_ONLY
    return (2.4,2.2,2.),(2.6,2.4,2.2,2.,1.8)


def qualifies(s,goal,v):
    ctx,theme = (.70,.75) if v==16 else (.35,.50)
    return s[0]<=goal and s[1]==1.0 and s[2]>=ctx and s[4]>=theme



def frob(x):
    return math.sqrt(math.fsum(a*a for row in x for a in row))


def distance(x,y):
    return math.sqrt(math.fsum((a-b)**2 for s,t in zip(x,y) for a,b in zip(s,t)))


def absnorm(w,lanes):
    # Each input-output coordinate pair has one path through two blocks.
    mat = [[abs(w[1][k*A+i][i0]*w[0][i0*R+k][j])*lanes[i0*R+j]
            for i0 in range(A) for j in range(R)] for i in range(A) for k in range(R)]
    return 1.01*math.sqrt(max(map(sum,mat))*max(map(sum,zip(*mat))))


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


def sparse_norm(rows):
    # A^T A is entrywise nonnegative. Certify the final Collatz quotient
    # in rationals on exactly the stored dyadic weights.
    from fractions import Fraction
    n = len(rows)
    def gram(x,edges):
        y = [0]*n
        for row in edges:
            t = sum(a*x[i] for i,a in row)
            for i,a in row:
                y[i] += a*t
        return y
    v = [1.]*n
    for _ in range(64):
        y = gram(v,rows)
        mx = max(y)
        if not mx:
            return 0.,0.
        v = [max(z/mx,1e-12) for z in y]
    x = list(map(Fraction,v))
    y = gram(x,[[(i,Fraction(a)) for i,a in row] for row in rows])
    lower = sum(a*b for a,b in zip(x,y))/sum(a*a for a in x)
    upper = max(a/b for a,b in zip(y,x))
    hi = math.sqrt(float(upper))
    while Fraction(hi)**2<upper:
        hi = math.nextafter(hi,math.inf)
    lo = math.sqrt(float(lower))
    while Fraction(lo)**2>lower:
        lo = math.nextafter(lo,0.)
    return lo,hi


# From independent unmodified Chord v2 runs. Feed the step loss, the ordered
# weights and both moment banks per tensor, then the nine validation fields.
REPLAY = {
    17:(73697792,1.0422804313605665,(48,64,128),
        '5348a29558d1b1f9540a5efd3ec6175c19e228d342e242b1c1522f20a4c44686'),
    1001:(73700160,.9709977180797269,(32,48,80),
          '8cbc86f1b1ad98cf75dd01ea460f91862d9e0714e49c730f64e371f428e3203e')
}


def hash_step(h,loss,p,state,validation):
    h.update(struct.pack('>d',loss))
    for name,w in p.items():
        for mat in (w,*state[name]):
            for row in mat:
                h.update(struct.pack('>'+str(len(row))+'d',*row))
    if validation:
        h.update(struct.pack('>9d',*validation))


def hits(hist,v):
    for j,goals in enumerate(targets(v)):
        for goal in goals:
            yield next(((t,c) for t,s,_,c in hist if
                        (s[0]<=goal if j else qualifies(s,goal,v))),None)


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


def readout(p):
    def win(row):
        start = cell = 0
        for b in RADICES:
            z = row[start:start+b]
            cell = cell*b+z.index(max(z))
            start += b
        return cell
    enc = vocabulary()
    a = [win(p['address'][enc[i]]) for i in range(6,14)]
    dot = dotfun(U)
    q,w = p['contextQ'],p['contextK']
    gap = [dot(q[enc[i]],w[enc[i]])-dot(q[enc[i]],w[enc[29-i]]) for i in (14,15)]
    target = [enc[MAPPING.index(i)] for i in range(6)]
    hits = tuple(sum(f(l)==f(r) for l,r in zip(a,target)) for f in
                 (lambda x:x//(V//RADICES[0]), lambda x:x%RADICES[-1], lambda x:x))
    return a,tuple(round(v,5) for v in gap),hits


# Optimizer primitives. Each matrix argument is an Arena array or a row view.
SUBSETS = dict(main=('A','E','D','X','B','U','H','N'),
               geometry=('L0','L1','L2','L','LE'),spectral=('M','S','P','R','Q'))
ARMS = sum(SUBSETS.values(),())
TRANSFER = ('A','X','Y','N')
SPARSE = ('E','LE','X','B','U','H','N','Y')
PATH = ('L0','L1','L2','L','LE','D','X','U','H','N','Y')
AUG = ('D','X','B','U','H','N','Y')
# Controllers with token-major rows. Gate controllers are token-minor.
CONTROLLERS = ('address','contextQ','contextK','boost')
LOGIT_LIMIT = 1./BETA
POLARS = ('M','S','P','R')
PERIOD = 16
CUBICS = ((2.565414748851512,2.501318463231212),
          (2.513764915681963,2.353261603544459),
          (2.3853993495419985,2.010849264639443))
SIN,ATAN = math.sin,math.atan2


def init_state(ar,p,opt,v,shapes=None):
    state = {}
    for name,w in p.items():
        n,k = (len(w),len(w[0])) if shapes is None else shapes[name]
        def bank():
            return ar.alloc(name+' state',n,k)
        if not isleg(name):
            state[name] = (bank(),bank())
        elif opt in PATH:
            state[name] = (bank(),ar.alloc('path variance',1,n))
        elif opt in ('S','P'):
            state[name] = (bank(),ar.alloc('block variance',1,n//k))
        elif opt=='R':
            state[name] = (bank(),ar.alloc('marginals',2,n))
        elif opt=='M':
            state[name] = (bank(),)
        elif opt=='Q':
            state[name] = tuple(bank() for _ in range(6))
            if not isinstance(ar,ShapeArena):
                for q in state[name][4:]:
                    for i,row in enumerate(q):
                        row[i%k] = SCALAR(1.)
        else:
            state[name] = (bank(),bank())
    if opt in SPARSE:
        age = ar.alloc('event clock',1,v)
        if not isinstance(ar,ShapeArena):
            for j in range(v):
                age[0][j] = 0
        state['clock'] = (age,)
    return state


def polar2(m,out):
    # Orthogonal completion with positive determinant at a tie.
    (a,b),(c,d) = m
    proper = a*d-b*c>=0
    x,y = (a+d,b-c) if proper else (a-d,b+c)
    norm = SQRT(x*x+y*y)
    inv = 1./(norm if norm else SCALAR(1.))
    x,y = x*inv,y*inv
    out[0][0],out[0][1] = x,y
    out[1][0],out[1][1] = (-y,x) if proper else (y,-x)


def mm(a,b,out):
    dot = dotfun(len(b))
    for j,col in enumerate(zip(*b)):
        for u,row in zip(a,out):
            row[j] = dot(u,col)


def length(m):
    total = ZERO
    for row in m:
        for a in row:
            total += a*a
    return SQRT(total)


def polynomial(ar,x,norm,fast):
    k = len(x)
    inv = 1./max(norm,SCALAR(1e-30))
    for row in x:
        for j,z in enumerate(row):
            row[j] = z*inv
    gram = ar.alloc('Gram',k,k)
    y = ar.alloc('iterate',k,k)
    dot = dotfun(k)
    for a,b in CUBICS if fast else ((1.5,.5),)*5:
        if fast:
            for i,u in enumerate(x):
                for j in range(i+1):
                    z = -b*dot(u,x[j])
                    gram[i][j] = gram[j][i] = z+a if i==j else z
            mm(gram,x,y)
        else:
            mm(x,tuple(zip(*x)),gram)
            for j,col in enumerate(zip(*x)):
                for t,u,w in zip(gram,x,y):
                    w[j] = a*u[j]-b*dot(t,col)
        for row,src in zip(x,y):
            row[:] = src
    ar.free(gram,y)


def marginal(m,g,stats,off,bc1,bc2):
    # Variance from the maximum entropy table with the EMA marginals.
    k = len(g)
    r,c = stats
    for j in range(off,off+k):
        c[j] = .999*c[j]
    total = ZERO
    for i,row in enumerate(g,off):
        z = ZERO
        for j,t in enumerate(row,off):
            h = .001*t*t
            z += h
            c[j] += h
        r[i] = .999*r[i]+z
        total += r[i]
    scale = bc2/max(total,SCALAR(1e-30))
    for i,(u,row) in enumerate(zip(m,g),off):
        y = scale*r[i]
        for j,t in enumerate(u):
            row[j] = (bc1*t)/(SQRT(y*c[off+j])+1e-8)


def polar_leg(ar,w,g,state,opt,lr,decay,b1,b2):
    k = len(w[0])
    rate0 = lr*SQRT(k)
    for b,start in enumerate(range(0,len(w),k)):
        x = g[start:start+k]
        m = state[0][start:start+k]
        ss = ZERO
        for row,u in zip(x,m):
            for j,t in enumerate(row):
                u[j] = .9*u[j]+.1*t
                if opt in ('S','P'):
                    ss += t*t
        if opt=='R':
            marginal(m,x,state[1],start,b1,b2)
        else:
            for row,u in zip(x,m):
                row[:] = u
        norm = length(x)
        rate1 = rate0
        if opt in ('S','P'):
            track = state[1][0]
            track[b] = .999*track[b]+.001*ss
            gamma = min(SCALAR(1.),(b1*norm)/(SQRT(b2*track[b])+1e-8))
            rate1 = rate0*gamma
        if opt=='R':
            rate1 = rate0*min(SCALAR(1.),norm/k)
        if k==2 and opt in ('P','R'):
            polar2(x,x)
        else:
            polynomial(ar,x,norm,opt in ('P','R'))
        for row,du in zip(w[start:start+k],x):
            for j,t in enumerate(du):
                row[j] = decay*row[j]-rate1*t


def jacobi(a,q):
    """Fixed work symmetric eigensolver. Destroys a, columns of q are eigenvectors."""
    k = len(a)
    for i,row in enumerate(q):
        for j in range(k):
            row[j] = SCALAR(i==j)
    for _ in range(1 if k==2 else 6):
        for i in range(k):
            for j in range(i+1,k):
                angle = .5*ATAN(2.*a[i][j],a[i][i]-a[j][j])
                c,s = COS(angle),SIN(angle)
                for mat in (a,q):
                    for u in mat:
                        x,y = u[i],u[j]
                        u[i],u[j] = c*x+s*y,c*y-s*x
                for l in range(k):
                    x,y = a[i][l],a[j][l]
                    a[i][l],a[j][l] = c*x+s*y,c*y-s*x
                a[i][j] = a[j][i] = ZERO


def soap(ar,w,g,state,lr,decay,b1,b2,refresh):
    k = len(w[0])
    def temp():
        return ar.alloc('SOAP scratch',k,k)
    def tr(mat):
        return tuple(zip(*mat))
    x,y = temp(),temp()
    for off in range(0,len(w),k):
        m,v,left,right,ql,qr = [a[off:off+k] for a in state]
        z = g[off:off+k]
        for side,cov,q in ((0,left,ql),(1,right,qr)):
            mm(z,tr(z),x) if not side else mm(tr(z),z,x)
            for row,d in zip(cov,x):
                for j,val in enumerate(d):
                    row[j] = .95*row[j]+.05*val
                    d[j] = row[j]
            if refresh:
                prev = temp()
                for old,u in zip(prev,q):
                    old[:] = u
                jacobi(x,q)
                mm(tr(q),prev,x)
                ar.free(prev)
                # Transport diagonal second moment by squared basis overlaps.
                for row in x:
                    for j,t in enumerate(row):
                        row[j] = t*t
                mm(x,v,y) if not side else mm(v,tr(x),y)
                for row,u in zip(v,y):
                    row[:] = u
        for row,d in zip(m,z):
            for j,t in enumerate(d):
                row[j] = .9*row[j]+.1*t
        mm(tr(ql),z,x)
        mm(x,qr,z)
        mm(tr(ql),m,x)
        mm(x,qr,y)
        for row,d,u in zip(v,z,y):
            for j,t in enumerate(d):
                row[j] = .999*row[j]+.001*t*t
                d[j] = b1*u[j]/(SQRT(b2*row[j])+1e-8)
        mm(ql,z,x)
        mm(x,tr(qr),z)
        apply(w[off:off+k],z,lr,decay)
    ar.free(x,y)


def apply(w,g,lr,decay):
    for row,d in zip(w,g):
        for j,t in enumerate(d):
            row[j] = decay*row[j]-lr*t


def corrections(t,fast,damped=True):
    if fast:
        # m and v store unscaled sums. The gradient term has coefficient one.
        c = .001/(1.-SCALAR(.999)**t)
        return .3/(1.-SCALAR(.9)**t),c+.005 if damped else c
    return 1./(1.-SCALAR(.9)**t),1./(1.-SCALAR(.999)**t)


def adaptive(row,d,m,v,b1,b2,lr,decay,fast,indices):
    for j in indices:
        t = d[j]
        if fast:
            m[j] = .9*m[j]+t
            v[j] = .999*v[j]+t*t
            z = (b1*m[j]+t)/(SQRT(b2*v[j])+1e-8)
        else:
            m[j] = .9*m[j]+.1*t
            v[j] = .999*v[j]+.001*t*t
            z = (b1*m[j])/(SQRT(b2*v[j])+1e-8)
        row[j] = decay*row[j]-lr*z


def adam_path(name,w,g,state,b1,b2,lr,decay):
    # L0 changes only the variance groups of AdamW.
    m,var = state
    k = len(w[0])
    rows = name[-1]=='a'
    for i in range(len(w)):
        start = i-i%k
        ss = ZERO
        for l in range(k):
            u,j = (i,l) if rows else (start+l,i%k)
            t = g[u][j]
            ss += t*t
            m[u][j] = .9*m[u][j]+.1*t
        var[0][i] = .999*var[0][i]+.001*(ss/k)
        den = SQRT(b2*var[0][i])+1e-8
        for l in range(k):
            u,j = (i,l) if rows else (start+l,i%k)
            w[u][j] = decay*w[u][j]-lr*((b1*m[u][j])/den)


def path_leg(name,w,g,state,b1,b2,rates,decay):
    # One adaptive radius per hidden coordinate on either side of P.
    m,var = state
    k = len(w[0])
    first = name[-1]=='a'
    scale = b2/k
    for i in range(len(w)):
        start = i-i%k
        lane = i if first else (i%k)*(H//k)
        lr = rates[2 if name[1]=='G' else int(lane>=H//2)]
        v = .999*var[0][i]
        for l in range(k):
            u,j = (i,l) if first else (start+l,i%k)
            t = g[u][j]
            v += t*t
            m[u][j] = .9*m[u][j]+t
        var[0][i] = v
        mul = lr/(SQRT(scale*v)+1e-8)
        for l in range(k):
            u,j = (i,l) if first else (start+l,i%k)
            w[u][j] = decay*w[u][j]-mul*(b1*m[u][j]+g[u][j])


def events(ar,batch,age):
    # Compact once; named counter traffic only, separate from FP Count.
    marks = ar.alloc('active bits',1,V)
    ids = ar.alloc('active tokens',1,min(V,(len(batch[0])-1)*len(batch)))
    used = reads = adds = 0
    writes = V
    # In Count mode also wrap the actual integer payload and additions.
    check = SCALAR is Count
    if check:
        Count.integers = Count.loads = Count.stores = 0
        used = IndexWord(0)
        marks[0] = IndexRow(marks[0])
        ids[0] = IndexRow(ids[0])
        age = IndexRow(age)
        for j in range(V):
            marks[0][j] = 0
    for seq in batch:
        source = IndexRow(seq) if check else seq
        for i in range(len(seq)-1):
            tok = source[i]
            reads += 2
            if not marks[0][tok]:
                marks[0][tok] = 1
                ids[0][used] = tok
                used += 1
                adds += 1
                writes += 2
    if check:
        marks[0] = marks[0].row
    ar.free(marks)
    for j in range(used):
        i = ids[0][j]
        if check:
            age[i] = IndexWord(age[i])+1
        else:
            age[i] += 1
        adds += 1
        reads += 2
        writes += 1
    return ids,used,(adds,reads+2*used,writes)


def update(ar,p,g,state,opt,lr,t,batch):
    fast = opt in AUG
    sparse = opt in SPARSE
    damped = opt!='N'
    b1,b2 = corrections(t,fast,damped)
    decay = 1.-lr*.01
    soft = fast and opt not in ('U','H')
    if soft:
        shrink = lr*.5
    if opt in PATH and opt!='L0':
        c1,c2 = (b1,b2) if fast else corrections(t,True,opt!='L1')
        if opt in ('L1','L2'):
            rates = (lr*.25,)*3
        else:
            slow,route = lr*.125,lr*.5
            rates = slow,route,slow
    if opt=='B':
        a1,a2 = corrections(t,False)
    controllers = tuple(name for name in CONTROLLERS if name in p)
    gates = tuple(name for name in p if name.endswith('gate'))
    def token(i,eta,bc,vc):
        ew,eg = p['embedding'],g['embedding']
        em,ev = state['embedding']
        # Three relative rates, after dividing the blended numerator by four.
        rate = eta*.5 if fast else eta
        adaptive(ew[i],eg[i],em[i],ev[i],bc,vc,rate,decay,fast,range(D))
        for name in gates:
            for w,d,x,y in zip(p[name],g[name],*state[name]):
                adaptive(w,d,x,y,bc,vc,rate,decay,fast,(i,))
        for name in controllers:
            row = p[name][i]
            m,v = state[name]
            adaptive(row,g[name][i],m[i],v[i],bc,vc,rate,decay,fast,range(len(row)))
            if fast and name=='address' and opt!='Y':
                for j,x in enumerate(row):
                    row[j] = max(-LOGIT_LIMIT,min(LOGIT_LIMIT,x))
    meta = (0,0,0)
    if sparse:
        age = state['clock'][0][0]
        aux = Count.integers,Count.loads,Count.stores
        ids,used,meta = events(ar,batch,age)
        if SCALAR is Count:
            age = IndexRow(age)
        for j in range(used):
            i = ids[0][j]
            h = age[i]
            bc,vc = corrections(h,fast,damped)
            eta = lr*SQRT(SCALAR(t)/h) if fast else lr
            token(i,eta,bc,vc)
        if SCALAR is Count:
            assert (Count.integers,Count.loads,Count.stores)==meta
            Count.integers,Count.loads,Count.stores = aux
            ids[0] = ids[0].row
        ar.free(ids)
    else:
        for i in range(V):
            token(i,lr,b1,b2)
    for name,w in p.items():
        if name=='embedding' or name.endswith('gate'):
            continue
        d,s = g[name],state[name]
        if name in controllers:
            # Any controller suffix (the BOS context key) runs on global time.
            for i in range(V,len(w)):
                adaptive(w[i],d[i],s[0][i],s[1][i],b1,b2,lr*.5 if fast else lr,
                         decay,fast,range(len(w[i])))
            continue
        if isleg(name):
            if opt=='L0':
                adam_path(name,w,d,s,b1,b2,lr,decay)
                continue
            if opt=='B':
                for row,du,x,y in zip(w,d,*s):
                    adaptive(row,du,x,y,a1,a2,lr,decay,False,range(len(row)))
                continue
            if opt in PATH:
                path_leg(name,w,d,s,c1,c2,rates,decay)
                continue
            if opt in POLARS:
                polar_leg(ar,w,d,s,opt,lr,decay,b1,b2)
                continue
            if opt=='Q':
                soap(ar,w,d,s,lr,decay,b1,b2,(t-1)%PERIOD==0)
                continue
        assert name=='head' or name.endswith('scan') or (isleg(name) and not fast)
        eta = lr*.25 if fast else lr
        for row,du,x,y in zip(w,d,*s):
            adaptive(row,du,x,y,b1,b2,eta,decay,fast,range(len(row)))
        if fast and opt!='U' and name.endswith('scan'):
            for j,val in enumerate(w[0]):
                if soft:
                    w[0][j] = val-shrink*max(ZERO,val-2.)
                else:
                    w[0][j] = min(val,SCALAR(3.35))
    return meta


def volume(batch,p):
    # Independent prefix enumeration of the v4a greedy and auxiliary traffic.
    active = double = candidates = pairs = evicted = behind = linked = 0
    for seq in batch:
        hist = {}
        for i,t in enumerate(seq[:-1]):
            if i>=2:
                old = hist.get(seq[i-2],())
                evicted += len(old)==2
                if len(old)==2:
                    behind += any(j<old[1] and seq[j]==seq[old[1]]
                                  for cells in hist.values() for j in cells)
                hist[seq[i-2]] = (i-1,)+old[:1]
                linked += any(j!=i-1 and seq[j]==seq[i-1]
                              for cells in hist.values() for j in cells)
            row = p['address'][t]
            win = start = 0
            for r in RADICES:
                sub = row[start:start+r]
                win = win*r+sub.index(max(sub))
                start += r
            for cells in hist.values():
                for j in cells:
                    if seq[j]==seq[i+1]:
                        candidates += 1
                        pairs += len(cells)==2
            active += win in hist
            double += len(hist.get(win,()))==2
    return active,double,candidates,pairs,evicted,behind,linked


def block(k,o,refresh):
    # (ops, persistent slots, workspace) per square.
    z = k*k
    if o=='L0':
        return 10*z+7*k,z+k,0
    if o in PATH:
        return 9*z+5*k,z+k,0
    if o=='Q':
        rotations = (1 if k==2 else 6)*k*(k-1)//2
        extra = 2*(rotations*(6+18*k)+4*k**3+z)
        return 16*k**3+21*z+refresh*extra,6*z,(2+refresh)*z
    if o not in POLARS:
        return 15*z,2*z,0
    ops = 8*z+1  # first moment, length and weight update
    slots = z
    if o in ('S','P'):
        ops += 2*z+9
        slots += 1
    if o=='R':
        ops += 9*z+5*k+3
        slots += 2*k
    if o in ('P','R') and k==2:
        return ops+12,slots,0
    iteration = (3*k**3+3*k*(k+1)//2) if o in ('P','R') else (4*k**3+3*z)
    return ops+z+1+iteration*(3 if o in ('P','R') else 5),slots,2*z


def ledger(opt,schedule,t,hits,active,n=N,d=D,l=L,a=A,r=R,v=None,chunk=CHUNK):
    v = V if v is None else v
    h,s,j = d//2,d//4,n.bit_length()-1
    assert 2**j==n and a*r==h and h%2==0 and 0<active<=min(n,v)
    sem = v==24
    sparse,fast = opt in SPARSE,opt in AUG
    w = 2*h*(a+r)
    gates = 0 if sem else 2*l
    extras = (v*(WIDTH+2)+(2*v+1)*U) if sem else 0
    params = l*(w+h)+v*(2*d+gates)+extras
    tok = active if sparse else v
    used = tok*(d+gates)+v*d+l*h+extras-sem*(v-tok)*(WIDTH+2+2*U)
    index = (2*tok,2*n+4*tok,v+3*tok) if sparse else (0,0,0)
    sched = {'flat':0,'cos':5,'taper':2}[schedule]
    damping = fast and opt!='N'
    shared = 8+damping+sched+6*(opt=='B')
    if sparse:
        shared += tok*(9+damping if fast else 6)
    if fast:
        shared += tok+l+1+sem
        if opt not in ('U','H'):
            shared += 1+3*l*s
    if opt in PATH and opt!='L0':
        shared += (1 if opt in ('L1','L2') else 2)+4*l
        if not fast:
            shared += 6+(opt!='L1')
    if opt in POLARS:
        shared += 8*l
    leg = leg_state = work = 0
    for k,count in ((r,2*l*a),(a,2*l*r)):
        ops,slots,tmp = block(k,opt,(t-1)%PERIOD==0)
        leg += ops*count
        leg_state += slots*count
        work = max(work,tmp)
    state = leg_state+2*(params-l*w)+v*sparse
    optim = shared+leg+(14 if fast else 15)*used
    links = 2*n-2-j
    fwd = 2*n*w+5*n*h+s*(j+2+sem+n+2*links)
    back = 4*n*w+5*n*h+s*(2*links+4*n+2*(n-1)+3+sem)
    ctrl = 0
    aux_index = (0,0,0)
    if sem:
        x,y,z,pairs,ev,tail,nonempty = hits
        fwd += (x+y)*2*s
        back += (x+y)*(4*s+1)
        digits = len(RADICES)
        ctrl = (10*U+11)*y+n+7*(x+y)
        ctrl += 1+n*(7*WIDTH+digits+7)+z*(3*digits+3)+pairs*(14*U+19)
        pushes = n-2
        aux_index = (2*v+pushes+z*(6+9*digits),3*pushes+2*ev+2*n+8*z,
                     4*v+5*pushes+ev+tail+nonempty)
    else:
        fwd += hits*(4+s)
        back += hits*(4*s+5)
    lm = n*(6*v*d+6*v+10+9*d)+((n+chunk-1)//chunk)*d*v+2
    parts = (l*fwd,l*fwd,l*back,ctrl,lm,optim)
    head_live = 3*n*d+n+min(chunk,n)*v
    rev_live = 2*n*d+4*n*h+j*s+(0 if sem else n)
    cache = max(head_live,rev_live)
    temporary = max(2*v+2*n*K,8*v+WIDTH,3*n*K+cache) if sem else n+max(v,cache)
    peak = 2*params+state+max(2*n+temporary,work,(v+min(v,n))*sparse)
    return dict(params=params,state=state,leg_state=leg_state,leg=leg,opt=optim,peak=peak,
                cost=sum(parts),parts=parts,index=index,aux_index=aux_index,work=work)


def setup(opt,seed):
    ar = Arena()
    p = initialize(ar,seed)
    state = init_state(ar,p,opt,V)
    return ar,p,state,ar.live


def schedule_rate(lr,t,sch,end):
    if sch=='cos':
        return lr*(.5+.5*COS(SCALAR(math.pi/(end-1))*(t-1)))
    if sch=='taper':
        return lr*min(SCALAR(1.),SCALAR(end+1-t)/(end//4))
    assert sch=='flat'
    return lr


def once(ctx,opt,sch,lr,t,batch,diag=None):
    ar,p,state,base = ctx
    n = len(batch[0])-1
    assert len(batch)==1
    traffic = volume(batch,p) if V==24 else matches(batch)
    active = len(set(batch[0][:-1]))
    spec = ledger(opt,sch,t,traffic,active,n)
    assert base==spec['params']+spec['state']
    ar.begin(base)
    g = gradients(ar,p)
    Count.ops = Count.integers = Count.loads = Count.stores = 0
    loss = model(ar,p,g,batch)
    before = Count.ops
    eta = schedule_rate(lr,t,sch,128 if V==24 else STEPS)
    if diag is not None:
        for i in range(L):
            for u in g[str(i)+'Fb']:
                for j,x in enumerate(u):
                    diag[j] += x*x
    meta = update(ar,p,g,state,opt,eta,t,batch)
    assert meta==spec['index']
    if SCALAR is Count:
        assert (Count.integers,Count.loads,Count.stores)==spec['aux_index']
        assert Count.ops-before==spec['opt'],(V,opt,t,Count.ops-before,spec)
        assert Count.ops==spec['cost'],(V,opt,t,Count.ops,spec)
    ar.free(*g.values())
    assert math.isfinite(loss) and ar.live==base and ar.peak==spec['peak'],(ar.peak,spec)
    return spec,loss,active


def audit(job):
    global SCALAR,ZERO,EXP,LOG,TANH,SQRT,COS,SIN,ATAN
    task,sch,opt = job
    configure(task)
    orig = SCALAR,ZERO,EXP,LOG,TANH,SQRT,COS,SIN,ATAN
    def wrap(f):
        return lambda *args: Count.op(f(*args))
    try:
        SCALAR,ZERO = Count,Count(0.)
        EXP,LOG,TANH,SQRT,COS,SIN,ATAN = map(wrap,orig[2:])
        ctx = setup(opt,303)
        ar,p,state,_ = ctx
        rows = []
        for t,n in enumerate((N,8),1):
            batch = [data(20000+t,1)[0][:n+1]]
            spec,_,active = once(ctx,opt,sch,Count(.05),t,batch)
            rows.append((n,active,spec,ar.at_peak))
        ar.free(*p.values(),*(a for arrays in state.values() for a in arrays))
        assert not ar.owned and ar.live==0
        return job,rows
    finally:
        SCALAR,ZERO,EXP,LOG,TANH,SQRT,COS,SIN,ATAN = orig


def profile(ar,p,ids):
    n = len(ids)
    if V==24:
        bank = greedy(ar,p,ids,n)
        rows = [[(i,w) for i,w in zip(rr,ww) if i>=0] for rr,ww in zip(bank[0],bank[1])]
        route = sparse_norm(rows)[1]
        ar.free(*bank)
    else:
        pi = plan(ar,ids,n)
        pairs = [(t,j) for t,j in enumerate(pi[0]) if j>=0]
        fan = max(Counter(j for _,j in pairs).values(),default=0)
        ar.free(pi)
    rows = []
    for i in range(L):
        z = str(i)
        theta,gain = p[z+'scan']
        rho = [sigmoid(t*DECAY_SCALE if V==24 else t) for t in theta]
        lanes = [abs(a)*math.fsum(r**j for j in range(n)) for r,a in zip(rho,gain)]
        if V!=24:
            read,write = p[z+'gate']
            route = math.sqrt(fan)*max((sigmoid(read[ids[t]]+write[ids[j]])
                                        for t,j in pairs),default=0.)
        f = absnorm((p[z+'Fa'],p[z+'Fb']),lanes+[route]*(H-len(lanes)))
        g = absnorm((p[z+'Ga'],p[z+'Gb']),[1.]*H)
        rows.append((f,g,max(lanes),route,max(rho)))
    return tuple(map(max,zip(*rows)))


def certificate(ar,p):
    base = ar.live
    if V==24:
        seq = tuple(vocabulary()[j] for j in (14,12,16,15,12,17,14,12,16))
    else:
        seq = (0,1,0,1,0)
    n = len(seq)-1
    rank = n*D
    trace,inc = [],[]
    g = gradients(ar,p)
    model(ar,p,g,[seq]*rank,trace=trace,probe=True,increments=inc)
    ar.free(*g.values())
    assert all(a==float(i==j) for i in range(rank) for j,a in
               enumerate(v for row in trace[0][i*n:(i+1)*n] for v in row))
    exact = increment_bound(inc,n*rank)
    errors = [sum((units(a)-units(b))**2 for x,y in zip(trace[i],trace[2*L-i])
                  for a,b in zip(x,y)) for i in range(L)]
    assert max(errors)<=exact**2
    bt = upper(Fraction(exact,1<<1074))
    def root(q):
        u = math.sqrt(float(q))
        while Fraction(u)**2<q:
            u = math.nextafter(u,math.inf)
        return u
    delta = root(Fraction(exact**2,rank<<2148))
    assert delta<.125
    result = dict(B=bt,units=hex(exact),delta=delta,bits=bit_bound(delta),
                  err=root(Fraction(errors[0],rank<<2148)),rank=rank,
                  probe=profile(ar,p,seq[:-1]),K=profile(ar,p,data(7819,1)[0][:-1]))
    assert ar.live==base
    return result


def diagnose(ar,p,batch,t):
    # Decompose F on the original incoming residual of layer 3 at recall queries.
    base = ar.live
    trace = []
    met = Metrics(128)
    loss = model(ar,p,None,batch,metrics=met,trace=trace)
    ids = [x for seq in batch for x in seq[:-1]]
    pi = plan(ar,ids,128)
    buf = mix(ar,trace[-2],p,'3',ids,pi,128)
    powers = []
    for subset in (range(4),range(4,8),(3,)):
        total = 0.
        for i,u in enumerate(buf[0]):
            if i%128>=112 and i%2:
                x = [v if j in subset else 0. for j,v in enumerate(u)]
                y,z = [0.]*8,[0.]*8
                leg_ops(A)[0](x,p['3Fa'],y)
                leg_ops(R)[0](y,p['3Fb'],z)
                total += sum((v/L)**2 for v in z)
        powers.append(math.sqrt(total/(len(batch)*8)))
    ar.free(*buf,pi)
    theta,gain = p['3scan']
    result = dict(t=t,base=met.result(loss)[:3],norms=powers,rho=sigmoid(theta[3]),
                  gain=gain[3],K=profile(ar,p,batch[0][:-1]))
    if t==192:
        def change(key,j,new):
            old = key[j]
            key[j] = new
            try:
                return validate(ar,p,batch)[:3]
            finally:
                key[j] = old
        result.update(cap=change(theta,3,min(3.35,theta[3])),
                      unit=change(gain,3,math.sqrt(1-sigmoid(theta[3])**2)),
                      mute=[change(p[str(i)+'scan'][1],j,0.) for i in range(L) for j in range(4)])
    assert ar.live==base
    return result


def dry_run(spec,opt,n,d,l,a,r,v,refresh):
    ar = ShapeArena()
    h = d//2
    def take(name,size):
        return ar.alloc(name,1,size)
    shapes = {'embedding':(v,d),'head':(v,d)}
    for i in range(l):
        z = str(i)
        for t in 'FG':
            shapes[z+t+'a'] = (h,r)
            shapes[z+t+'b'] = (h,a)
        shapes[z+'scan'] = (2,h//2)
        shapes[z+'gate'] = (2,v)
    p = {k:ar.alloc(k,*shape) for k,shape in shapes.items()}
    assert ar.live==spec['params']
    state = init_state(ar,p,opt,v,shapes)
    legs = sum(ar.owned[id(x)][1] for key,banks in state.items() if isleg(key) for x in banks)
    assert legs==spec['leg_state'] and ar.live==spec['params']+spec['state']
    base = ar.live
    ar.begin(base)
    grads = [ar.alloc('gradient',*s) for s in shapes.values()]
    ids,last,pi = take('examples',2*n),take('last',v),take('plan',n)
    ar.free(last)
    x = take('state',n*d)
    def branch(f,back):
        buf = []
        if f:
            buf = [take('mix',n*h),take('powers',(n.bit_length()-1)*(h//2)),take('gates',n)]
        u,y = take('leg',n*h),take('leg',n*h)
        dt = take('leg adjoint',n*h) if back else None
        ar.free(u,y)
        if f and back:
            ar.free(take('mixer adjoint',n*h))
        ar.free(dt,*buf)
    for _ in range(l):
        branch(True,False)
        branch(False,False)
    dx = take('state adjoint',n*d)
    ar.free(take('norm',n*d),take('RMS',n),take('logits',min(n,128)*v))
    for _ in range(l):
        branch(False,True)
        branch(True,True)
    ar.free(ids,pi,x,dx)
    if opt in SPARSE:
        marks,active = take('bits',v),take('active',min(n,v))
        ar.free(marks,active)
    if opt in POLARS or opt=='Q':
        ar.free(*(take('temporary',max(a,r)**2) for _ in range(2+int(opt=='Q' and refresh))))
    ar.free(*grads)
    assert ar.live==base and ar.peak==spec['peak']
    return ar.at_peak


def production():
    v = 32768
    for n in (4096,32768,1048576):
        for d,l,a,r in ((768,12,16,24),(2048,24,32,32),(4096,48,32,64),(8192,80,64,64)):
            # Cyclic IDs with exactly two or more visits and no adjacent duplicates.
            active = min(v,n//2)
            for opt in ARMS:
                for t in ((1,2) if opt=='Q' else (1,)):
                    z = ledger(opt,'flat',t,n-active,active,n,d,l,a,r,v,128)
                    site = dry_run(z,opt,n,d,l,a,r,v,t==1)
                    emit('shape',dict(n=n,d=d,l=l,a=a,r=r,v=v,optname=opt,t=t,
                                      active=active,site=site,**z))


def unit_tests():
    rng = random.Random(303)
    def empty(k):
        return [[0.]*k for _ in range(k)]
    def tr(x):
        return tuple(zip(*x))
    def product(x,y):
        return [[math.fsum(a*b for a,b in zip(u,v)) for v in tr(y)] for u in x]
    def eye(k):
        return [[float(i==j) for j in range(k)] for i in range(k)]
    def frame(x,s):
        c,t = math.cos(x),math.sin(x)
        return [[c,-s*t],[t,s*c]]
    # SVD generated independently, both signs and a one-million condition number.
    worst = ortho = 0.
    for parity in (1,-1):
        for ratio in (1.,.5,.01,1e-6):
            for _ in range(32):
                u,v = frame(rng.random()*6,parity),frame(rng.random()*6,1)
                m = product(product(u,[[1.,0.],[0.,ratio]]),tr(v))
                q = empty(2)
                polar2(m,q)
                worst = max(worst,distance(q,product(u,tr(v))))
                ortho = max(ortho,distance(product(q,tr(q)),eye(2)))
    assert max(worst,ortho)<1e-15,(worst,ortho)
    for m,expected in (([[1.,0.],[0.,0.]],eye(2)),(empty(2),empty(2))):
        polar2(m,m)
        assert m==expected
    # Directed rational interval proof on singular values; PSD by principal minors.
    lo = Fraction(1,40)
    slope = Fraction(1)
    for a,b in CUBICS:
        a,b = map(Fraction,(a,b))
        assert a>b>0 and 4*a**3<27*b  # squared interior maximum < 1
        lo2 = min(a-b,lo*(a-b*lo**2))
        assert lo<lo2<1
        lo = lo2
        slope *= a
    assert slope>15 and lo>Fraction(37,100)
    def psd(x):
        k = len(x)
        q = [[Fraction(int(i==j))-sum(Fraction(row[i])*Fraction(row[j]) for row in x)
              for j in range(k)] for i in range(k)]
        for i in range(k):
            assert q[i][i]>0
            for j in range(i+1,k):
                for t in range(i+1,k):
                    q[j][t] -= q[i][j]*q[i][t]/q[i][i]
    ar = Arena()
    for k in (4,64):
        x = eye(k)
        x[-1][-1] = 1e-6
        scale = length(x)
        polynomial(ar,x,scale,True)
        for i,row in enumerate(x):
            s = (1. if i<k-1 else 1e-6)/scale
            for a,b in CUBICS:
                s = s*(a-b*s*s)
            assert abs(row[i]-s)<3e-15
        assert x[-1][-1]*scale>15e-6
        psd(x)
    for _ in range(12):
        x = [[rng.uniform(-1,1) for _ in range(4)] for _ in range(4)]
        polynomial(ar,x,length(x),True)
        psd(x)
    assert not ar.live
    eigen = 0.
    for k in (2,4):
        for _ in range(24):
            x = [[rng.gauss(0.,1.) for _ in range(k)] for _ in range(k)]
            y = product(x,tr(x))
            ref = [row.copy() for row in y]
            q = empty(k)
            jacobi(y,q)
            eigen = max(eigen,distance(product(q,tr(q)),eye(k)),
                        distance(product(tr(q),product(ref,q)),y)/frob(ref))
            assert max(abs(y[i][j]) for i in range(k) for j in range(k) if i!=j)<1e-12
        assert eigen<1e-13
    # SOAP first update in a known basis, with a refresh from identity.
    w,g = empty(2),[[3.,0.],[0.,2.]]
    st = [empty(2) for _ in range(4)]+[eye(2),eye(2)]
    soap(ar,w,g,st,1.,1.,10.,1000.,True)
    assert distance(w,[[-3/(3+1e-8),0.],[0.,-2/(2+1e-8)]])<1e-15
    # Test outer-product moments against full EMA row and column sums.
    m = [[1.,2.],[3.,-4.]]
    stats = [[0.,0.],[0.,0.]]
    full = empty(2)
    for a in (1.,4.,.5):
        g = [[a,2.],[-3.,-a]]
        full = [[.999*u+.001*t*t for u,t in zip(r,d)] for r,d in zip(full,g)]
        marginal(m,g,stats,0,1.,1.)
        for i in range(2):
            for j in range(2):
                f = sum(full[i])*sum(tr(full)[j])/sum(map(sum,full))
                assert abs(g[i][j]-m[i][j]/(math.sqrt(f)+1e-8))<1e-13
    for leg in 'ab':
        k = 4 if leg=='a' else 2
        w = [[0.]*k for _ in range(H)]
        g = [[float(i+j+1) for j in range(k)] for i in range(H)]
        st = ([[0.]*k for _ in range(H)],[[0.]*H])
        path_leg('0F'+leg,w,g,st,2.,1.,(1.,2.,3.),1.)
        for i,row in enumerate(g):
            for j,t in enumerate(row):
                lane = i if leg=='a' else j*R+i//A
                vec = row if leg=='a' else [g[l][j] for l in range(i-i%k,i-i%k+k)]
                expected = -(1+(lane>=4))*3*t/(math.sqrt(sum(a*a for a in vec)/k)+1e-8)
                assert abs(w[i][j]-expected)<4e-15
        # Compare L0 with an independent dense Adam implementation followed
        # by averaging second moments over the same incoming/outgoing fiber.
        w = [[0.]*k for _ in range(H)]
        st = ([[0.]*k for _ in range(H)],[[0.]*H])
        m,v,ref = ([[0.]*k for _ in range(H)] for _ in range(3))
        for t in range(1,5):
            g = [[rng.uniform(-1,1) for _ in row] for row in w]
            adam_path('0F'+leg,w,g,st,*corrections(t,False),.08,.9992)
            for i,row in enumerate(g):
                for j,x in enumerate(row):
                    m[i][j] = .9*m[i][j]+.1*x
                    v[i][j] = .999*v[i][j]+.001*x*x
            for i,row in enumerate(g):
                for j,x in enumerate(row):
                    vec = v[i] if leg=='a' else [v[l][j] for l in range(i-i%k,i-i%k+k)]
                    den = math.sqrt(math.fsum(vec)/k/(1-.999**t))+1e-8
                    ref[i][j] = .9992*ref[i][j]-.08*(m[i][j]/(1-.9**t))/den
                    assert abs(w[i][j]-ref[i][j])<1e-15
    for t in (1,17,192):
        b,c = corrections(t,True)
        _,v = corrections(t,True,False)
        assert abs(c/v-(1+5*(1-.999**t)))<1e-15
        assert abs(b*(1-.9**t)-.3)<1e-15
    configure('24')
    ar,p,state,base = setup('X',303)
    g = gradients(ar,p)
    def controller(i):
        return tuple(x for key in CONTROLLERS for mat in (p[key],*state[key]) for x in mat[i])
    p['0scan'][0][:] = [-3.,1.,3.,5.]
    p['address'][1][:2] = [-.8,.8]
    for key in CONTROLLERS:
        g[key][1][-1] = 1.
        p[key][1][-1] = 0.
    p['embedding'][1][-1] = 0.
    g['embedding'][1][-1] = 1.
    g['contextK'][V][0] = 1.
    bos = p['contextK'][V][0]
    update(ar,p,g,state,'X',.1,1,[(1,1,2,4)])
    assert p['address'][1][:2]==[-LOGIT_LIMIT,LOGIT_LIMIT]
    assert p['0scan'][0]==[x-.05*max(0.,x-2.) for x in (-3*.999,.999,3*.999,5*.999)]
    assert p['0scan'][0][-1]>3.35
    assert len({p[key][1][-1] for key in (*CONTROLLERS,'embedding')})==1
    assert abs(p['contextK'][V][0]-.999*bos-p['boost'][1][-1])<1e-15
    seen = controller(1)
    update(ar,p,g,state,'X',.1,2,[(2,2,2,1)])
    assert controller(1)==seen and state['clock'][0][0]==[0,1,2]+[0]*(V-3)
    assert state['contextK'][0][V][0]==1.9
    ar.free(*g.values())
    assert ar.live==base
    configure('16')
    for opt in ('E','X'):
        ar,p,state,base = setup(opt,303)
        g = gradients(ar,p)
        def snap(i):
            return tuple(v for name in ('embedding','0gate','3gate')
                         for mat in (p[name],*state[name])
                         for v in (mat[i] if name=='embedding' else [row[i] for row in mat]))
        for name in ('embedding','0gate','3gate'):
            for row in g[name]:
                row[:] = [1.]*len(row)
        start = snap(1)
        for t,seq in enumerate(((1,1,2,3,4),(2,2,2,3,1),(1,2,3,3,4)),1):
            update(ar,p,g,state,opt,.05,t,[seq])
            if t==1:
                seen = snap(1)
                assert seen!=start
            if t==2:
                assert seen==snap(1)
        assert state['clock'][0][0]==[0,2,3,3]+[0]*12 and snap(1)!=seen
        ar.free(*g.values())
        assert ar.live==base
    emit('tests',dict(polar=worst,orthogonality=ortho,eigen=eigen,
                      slope=float(slope),lower=float(lo),psd=True,events=True,path=True,
                      singular=list(x64()),marginal=True,L0=True,controller=True,shrink=True))


def x64():
    for s in (1/8,1e-6):
        y = z = s
        for a,b in CUBICS:
            y = y*(a-b*y*y)
        for _ in range(5):
            z = z*(1.5-.5*z*z)
        yield s,y,z


def encode(obj):
    return json.dumps(obj,sort_keys=True,allow_nan=False,separators=(',',':'))


def emit(name,obj):
    print(encode([name,obj]),flush=True)


def grid(task,opt):
    return TRANSFER_GRID if task=='24' else SHUFFLE_GRID if task=='shuffle' else GRID


def plan_cases():
    return [(task,sch,opt) for task in TASKS+('24',)
            for sch in (('flat','cos','taper') if task=='24' else ('flat','cos'))
            for opt in (TRANSFER if task=='24' else ARMS)]


def tune(job):
    task,sch,opt,lr = job
    configure(task)
    ctx = setup(opt,303)
    n = 16 if V==24 else 24
    dev = data(30000,4 if V==24 else 6)
    work = 0
    scores = []
    for t in range(1,n+1):
        spec,_,_ = once(ctx,opt,sch,lr,t,data(20000+t,1))
        work += spec['cost']
        if t in (n//2,n):
            scores.append(validate(*ctx[:2],dev)[0])
    return dict(lr=lr,score=sum(scores)/2,ce=scores,work=work,cert=certificate(*ctx[:2]))


def select(group,task,opt):
    values = [item['score'] for item in group]
    assert tuple(item['lr'] for item in group)==grid(task,opt) and len(values)==5
    j = values.index(min(values))
    assert 0<j<4 and values.count(values[j])==1,(task,values)
    return grid(task,opt)[j]


def source_id():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def stamp(doc):
    return hashlib.sha256(encode(doc).encode('ascii')).hexdigest()


def lock(pool):
    doc = dict(source=source_id(),primary='X',baseline='A',dev=DEV,held=HELD,
               prior=PRIOR,virgin=VIRGIN,transfer_held=TRANSFER_HELD,
               transfer_dev=TRANSFER,transfer_confirm=('A','X'),subsets=SUBSETS,
               layouts=LAYOUTS,pilots=[])
    stream = pool.imap(tune,[(*case,lr) for case in plan_cases() for lr in grid(case[0],case[2])])
    for case in plan_cases():
        group = [next(stream) for _ in range(5)]
        doc['pilots'].append(dict(case=case,group=group,lr=select(group,case[0],case[2])))
    assert source_id()==doc['source']
    print(encode(dict(stamp=stamp(doc),plan=doc)),flush=True)


def load_lock(path):
    obj = json.loads(Path(path).read_text(encoding='ascii'))
    doc = obj['plan']
    assert stamp(doc)==obj['stamp'] and doc['source']==source_id()
    assert [tuple(r['case']) for r in doc['pilots']]==plan_cases()
    for r in doc['pilots']:
        assert r['lr']==select(r['group'],r['case'][0],r['case'][2])
    return obj['stamp'],{tuple(r['case']):r['lr'] for r in doc['pilots']}


def check_splits(task,layout):
    configure(task,layout)
    sem = V==24
    batches = [data(30000,4 if sem else 6)]
    batches += [data(20000+t,1) for t in range(1,17 if sem else 25)]
    for _,off in DEV+(TRANSFER_HELD if sem else HELD):
        batches += [data(off+t,1) for t in range(1,129 if sem else STEPS+1)]
        batches += [data(off+5000,8),data(off+(160000 if sem else 6000),24),
                    data(off+(180000 if sem else 7000),12 if sem else 6,128)]
    seqs = [seq[:64] for batch in batches for seq in batch]
    assert len(set(seqs))==len(seqs)
    emit('split',[task,layout,len(seqs),vocabulary() if sem else PERM])


def trial(job):
    task,sch,opt,lr,layout,seed,offset = job
    configure(task,layout)
    ctx = setup(opt,seed)
    ar,p,state,base = ctx
    sem = V==24
    end = 128 if sem else STEPS
    val = data(offset+5000,8)
    short = data(offset+(160000 if sem else 6000),24)
    long = data(offset+(180000 if sem else 7000),12 if sem else 6,128)
    replay = task=='16' and sch=='flat' and opt=='A' and lr==.05 and seed in REPLAY
    mechanism = V==16 and opt in ('A','M','S','X') and sch=='flat' and seed in REPLAY
    digest = hashlib.sha256()
    hist,diagnostics,controller = [],[],[]
    total = optim = tokens = peak = lastbad = 0
    energy = [0.,0.]
    early = None
    counts = Counter()
    for t in range(1,end+1):
        batch = data(offset+t,1)
        counts.update(batch[0][:-1])
        spec,loss,num = once(ctx,opt,sch,lr,t,batch,energy)
        total += spec['cost']
        tokens += num
        optim += spec['opt']
        peak = max(peak,ar.peak)
        if sem:
            dest,gaps,correct = readout(p)
            if t%INTERVAL==0:
                controller.append((t,dest,gaps,correct))
            if correct[2]<6 or dest[-2:]!=list(vocabulary()[12:14]) or min(gaps)<=0.:
                lastbad = t
        s = None
        if t%INTERVAL==0:
            s = validate(ar,p,val)
            hist.append((t,s,loss,total))
            if early is None and not sem and qualifies(s,targets(V)[0][-1],V):
                early = t,validate(ar,p,short),validate(ar,p,long)
        if replay:
            hash_step(digest,loss,p,state,s)
        if mechanism and t in (48,96,144,192):
            diagnostics.append(diagnose(ar,p,long,t))
    final = (end,validate(ar,p,short),validate(ar,p,long))
    if sem:
        events_hit = [next(((t,c) for t,s,_,c in hist if s[1]==s[2]==1.),None),
                      next(((t,c) for t,s,_,c in hist if s[0]<=1.40),None)]
    else:
        events_hit = tuple(hits(hist,V))
    check = None
    if replay:
        check = total,hist[-1][1][0],tuple(x[0] for x in events_hit[:3]),digest.hexdigest()
        assert check==REPLAY[seed],check
    cert = certificate(ar,p)
    assert ar.live==base
    if opt in SPARSE:
        ages = state['clock'][0][0]
        assert sum(ages)==tokens and max(ages)<=end
    return dict(job=job,hits=events_hit,total=total,optim=optim,peak=peak,
                state=spec['state'],leg_state=spec['leg_state'],active=tokens,
                counts=[counts[i] for i in range(V)],hist=hist,cert=cert,
                early=early,final=final,diag=diagnostics,v2=check,energy=energy,
                controller=controller,stable=lastbad+1 if sem else None)


def race(pool,path,task,sch,subset):
    sig,choices = load_lock(path)
    sem = task=='24'
    assert sch!='taper' or sem
    assert not sem or subset=='all'
    arms = TRANSFER if sem else ARMS if subset=='all' else SUBSETS[subset]
    emit('lock',[sig,source_id(),task,sch,arms])
    for layout in LAYOUTS if sem else (3,):
        check_splits(task,layout)
    stages = ([('dev',DEV),('transfer-held',TRANSFER_HELD)] if sem else
              [('dev',DEV),('prior',PRIOR),('virgin',VIRGIN)])
    groups = []
    for stage,seeds in stages:
        if stage=='transfer-held':
            arms = ('A','X')
        jobs = [(task,sch,opt,choices[task,sch,opt],sh,seed,off)
                for sh in (LAYOUTS if sem else (3,)) for opt in arms for seed,off in seeds]
        groups.append((stage,seeds,jobs))
    assert sig==load_lock(path)[0]
    stream = pool.imap(trial,[job for _,_,jobs in groups for job in jobs],1)
    for stage,seeds,jobs in groups:
        emit('stage',[stage,seeds])
        for job in jobs:
            row = next(stream)
            assert row['job']==job
            if row['job'][:3]==('16','flat','A') and stage=='dev':
                assert row['v2']==REPLAY[row['job'][5]]
            emit('run',row)


def main():
    if not __debug__:
        sys.exit('Assertions are mandatory.')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=8)
    cmd = parser.add_subparsers(dest='cmd',required=True)
    cmd.add_parser('audit',help='primitive tests, both historical replays, counters and shapes')
    cmd.add_parser('lock',help='run 303 pilots and redirect stdout to freeze.json')
    race_parser = cmd.add_parser('run',help='verify the lock, run one task and schedule')
    race_parser.add_argument('lock_file')
    race_parser.add_argument('task',choices=TASKS+('24',))
    race_parser.add_argument('schedule',choices=('flat','cos','taper'))
    race_parser.add_argument('--subset',choices=('all',*SUBSETS),default='all')
    args = parser.parse_args()
    with mp.Pool(args.workers) as pool:
        if args.cmd=='audit':
            unit_tests()
            for row in pool.imap(audit,plan_cases()):
                emit('audit',row)
            for row in pool.imap(trial,[('16','flat','A',.05,3,*s) for s in DEV]):
                assert row['v2']==REPLAY[row['job'][5]]
                emit('replay',row)
            production()
        elif args.cmd=='lock':
            lock(pool)
        else:
            race(pool,args.lock_file,args.task,args.schedule,args.subset)


if __name__=='__main__':
    main()
