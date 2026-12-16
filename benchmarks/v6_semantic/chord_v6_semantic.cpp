// Copyright (c) 2026 David Sanftenberg. All rights reserved.
// Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
// SPDX-License-Identifier: AGPL-3.0-or-later
// Source: https://github.com/Llaminar/chord

// Track D. No third-party libraries. All random streams are indexed by job.
// Usage and the arithmetic ledger are described in report.md.
#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <vector>
using namespace std;
using U = uint64_t;
using Vec = vector<double>;
using IDs = vector<int>;
using Clock = chrono::steady_clock;
constexpr int H=16, D=32, L=4, W=16, P=8, R=4, Chunk=16;
constexpr double Cap=.995, Alpha=1./L;
using X = array<double,H>;
using XY = array<double,D>;
using Rows = vector<X>;
using State = array<X,P>;
static_assert(numeric_limits<double>::is_iec559 && sizeof(double)==8);
void check(bool ok,const string &msg) { if(!ok) throw runtime_error(msg); }
struct RNG {
    U s;
    U next() {
        U z=(s+=0x9e3779b97f4a7c15ULL);
        z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;
        z=(z^(z>>27))*0x94d049bb133111ebULL;
        return z^(z>>31);
    }
    int pick(int n) { return int(next()%n); }
    double uni(){return double(next()>>11)*0x1p-52-1;}
};
double sig(double a){return 1/(1+exp(-a));}
template<class A,class B> double dot(const A &a,const B &b,int n=H) {
    double y=0;
    for(int j=0;j<n;++j) y+=a[j]*b[j];
    return y;
}
template<class A,class B> void axpy(A &y,double s,const B &x,int n=H) {
    for(int j=0;j<n;++j) y[j]+=s*x[j];
}
X scaled(X a,double s){for(auto &v:a)v*=s; return a;}
double invrms(const X& x){return 1/sqrt(dot(x,x)/H+1e-5);}
X unit(const X &x,double &scale){
    double r=dot(x,x);
    scale=r?1/sqrt(r):0;
    if(!r) return X{1};
    return scaled(x,scale);
}
void unitBack(X &out,const X &x,const X &g,double scale){
    axpy(out,scale,g);
    axpy(out,-scale*dot(x,g),x);
}
struct Phase {
    X c{},s{};
    explicit Phase(int t) {
        for(int j=0;j<H;j+=2) {
            double a=t*pow(10000.,-double(j)/H);
            c[j]=cos(a); s[j]=sin(a);
        }
    }
    X rotate(const X &x,int dir=1) const {
        X y;
        for(int j=0;j<H;j+=2){
            double a=dir*s[j];
            y[j]=c[j]*x[j]-a*x[j+1]; y[j+1]=a*x[j]+c[j]*x[j+1];
        }
        return y;
    }
};
const vector<Phase> phases=[](){vector<Phase> v;for(int t=0;t<=1024;t++) v.emplace_back(t);return v;}();
enum Arm {Dense,V5,V6,NoWin,NoDelta,NoPtr,DenseQK,Opt4,LSH,NoBoost,MonoRaw,Arms};
const string names[]={"Dense","v5","v6","noWin","noDelta","noPtr","DenseQK","Opt4","LSH","noBoost","MonoRaw"};
struct Arch {
    Arm arm;
    bool v5,denseQ,win,delta,ptr,boost,cent,hash;
    explicit Arch(Arm a):arm(a),v5(a==V5),denseQ(a==Dense||a==DenseQK),
        win(!v5 && a!=NoWin),delta(a!=Dense&&!v5&&a!=NoDelta&&a!=Opt4&&a!=LSH),
        ptr(a!=NoPtr&&a!=Dense),boost(ptr&&a!=NoBoost),cent(a==Opt4),hash(a==LSH){}
};
struct Param {
    Vec w,g,m,v;
    RNG rng;
    explicit Param(U seed):rng{seed}{}
    int add(int count,double range=0) {
        int p=w.size();
        for(int i=0;i<count;i++) w.push_back(range*rng.uni());
        return p;
    }
    void init(){g.resize(w.size());m=g;v=g;}
    void adam(int step,double lr,double scale) {
        double a=lr/(1-pow(.9,step)), b=1/(1-pow(.999,step));
        for(size_t i=0;i<w.size();i++){
            double d=g[i]*scale;
            m[i]=.9*m[i]+.1*d; v[i]=.999*v[i]+.001*d*d;
            w[i]-=a*m[i]/(sqrt(b*v[i])+1e-8);
            g[i]=0;
        }
    }
};
// Monarch legs. Coordinates (i,j) -> (i,k) -> (l,k).
X project(const double *w,const X &x,bool full=false){
    X y{};
    if(full){for(int j=0;j<H;j++)y[j]=dot(w+j*H,x);return y;}
    X t;
    for(int i=0;i<4;i++)for(int k=0;k<4;k++)
        t[4*i+k]=dot(w+16*i+4*k,x.data()+4*i,4);
    for(int k=0;k<4;k++)for(int l=0;l<4;l++)for(int i=0;i<4;i++)
        y[4*l+k]+=w[64+16*k+4*l+i]*t[4*i+k];
    return y;
}
void projBack(Param &p,int o,const X &x,const X &dy,X &dx,bool full=false){
    const double *w=p.w.data()+o;
    double *g=p.g.data()+o;
    if(full){
        for(int j=0;j<H;j++){
            for(int i=0;i<H;i++){g[H*j+i]+=dy[j]*x[i];dx[i]+=dy[j]*w[H*j+i];}
        }
        return;
    }
    for(int i=0;i<4;i++)for(int k=0;k<4;k++){
        int a=i*16+4*k;
        double t=dot(w+a,x.data()+4*i,4),dt=0;
        for(int l=0;l<4;l++){
            int b=64+16*k+4*l+i;
            g[b]+=dy[4*l+k]*t;dt+=dy[4*l+k]*w[b];
        }
        for(int j=0;j<4;j++){g[a+j]+=dt*x[4*i+j];dx[4*i+j]+=dt*w[a+j];}
    }
}
// A fixed parameter budget. Spend surplus on pointwise features of G.
// Each full group of 256 cycles through all input/output pairs exactly once.
struct Layer {
    int q=-1,k=-1,nullKey=-1,gates=-1,proto=-1,scan=-1,gate5=-1,f,g,extra,nextra;
    Layer(Param &p,const Arch &a,int depth,int budget){
        int start=p.w.size();
        f=p.add(128,.8);g=p.add(128,.8);
        if(a.v5){
            scan=p.add(16);
            for(int j=0;j<P;j++){
                double r=exp(-1/(1.25*pow(16.,j/7.)));
                p.w[scan+j]=log(r/(1-r))/.4;
                p.w[scan+8+j]=1;
            }
            if(!depth)gate5=p.add(2,.2);
        } else {
            int n=a.denseQ?256:128;
            double r=a.denseQ?.35:.8;
            q=p.add(n,r);k=p.add(n,r);
            if(a.win)nullKey=p.add(H,.2);
            if(a.delta){
                gates=p.add(34,.12);
                p.w[gates+32]=3.8;p.w[gates+33]=-1;
            }
            if(a.cent)proto=p.add(R*H,.3);
        }
        nextra=budget-(int(p.w.size())-start);
        check(nextra>=0&&nextra<=768,"budget");
        extra=p.add(nextra,.05);
    }
    X ff(const Param &p,const X &u) const {
        X y=project(&p.w[g],u);
        for(int i=0;i<nextra;i++){
            double z=u[((i/16)+i)&15];
            if(i>=512)z=tanh(z);else if(i>=256)z*=z;
            y[i&15]+=p.w[extra+i]*z;
        }
        for(double &v:y)v=tanh(v);
        return y;
    }
    void ffBack(Param &p,const X &u,const X &y,X dy,X &du)const{
        for(int i=0;i<H;i++)dy[i]*=1-y[i]*y[i];
        projBack(p,g,u,dy,du);
        for(int i=0;i<nextra;i++){
            int j=((i/16)+i)&15;
            double z=u[j],d=1;
            if(i>=512){z=tanh(z);d=1-z*z;}else if(i>=256){d=2*z;z*=z;}
            p.g[extra+i]+=dy[i&15]*z;
            du[j]+=dy[i&15]*p.w[extra+i]*d;
        }
    }
};
struct Slot { int i=-1,j=-1; double prob=1; };
vector<Slot> routes(const IDs &id,int vocab,bool two) {
    vector<Slot> bank(vocab),out(id.size());
    for(int t=0;t<int(id.size());t++){
        if(t>=2){
            Slot &s=bank[id[t-2]];
            if(two)s.j=s.i;
            s.i=t-1;
        }
        out[t]=bank[id[t]];
    }
    return out;
}
struct Token {
    X x{},q{},k{},rq{},rk{},mix{},read{},uq{},uk{},value{};
    double norm=1,qs=0,ks=0,carry=0,beta=0;
};
struct Center {X k{},v{}; double m=0;};
using Bank=array<Center,R>;
using Assign=array<double,R>;
struct Attention {
    IDs src; Vec prob; // packed rows, source -1 is null, -2-b is center b
    IDs start;
    vector<Bank> summary;
    vector<Assign> assign;
    vector<int> decisions;
    void clear(int n,bool cent){
        src.clear();prob.clear();decisions.clear();start.resize(n+1);
        if(cent){summary.resize(n);assign.resize(n);}
    }
};
struct Ring {
    array<int,16> slots{};
    int n=0;
    void put(int t){slots[(n++)&15]=t;}
    int get(int age)const{return slots[(n-1-age)&15];}
    bool has(int pos)const{
        for(int i=0;i<min(16,n);i++)if(get(i)==pos)return true;
        return false;
    }
};
int bucket(const X &x){return (x[0]>0)+2*(x[1]>0)+4*(x[2]>0);}
struct Ledger {
    // Scalar arithmetic at the algorithm level, including replay and nonlinearities.
    U fwd=0,bwd=0,edges=0;
    void add(U f,U b){fwd+=f;bwd+=b;}
};
struct Trace {
    // Intervene at the final query or at the two B payload positions b[],
    // c[] the positions of C payloads addressed by B0 and B1, respectively.
    int b[2]{},c[2]{},target=-1;
    bool patch=false,cut=false,patchSource=false,cutSource=false;
    X q2{};
    double bridge=0,deltaDiff=0;
    int lshHits=0,admit=0,survive=0;
    double att[2]{};
};
struct Tape {
    vector<Token> z;
    Rows df,dg;
    vector<Slot> slot;
    Attention att;
    vector<State> checkpoint;
};
void softmax(double *p,int n){
    double mx=*max_element(p,p+n),s=0;
    for(int i=0;i<n;i++){p[i]=exp(p[i]-mx);s+=p[i];}
    for(int i=0;i<n;i++)p[i]/=s;
}
void addOld(const double *w,const Token &z,Assign &a,Bank &s,Bank &means){
    for(int b=0;b<R;b++)a[b]=.25*dot(w+H*b,z.k);
    softmax(a.data(),R);
    for(int b=0;b<R;b++){
        auto &c=s[b];
        c.m+=a[b]; axpy(c.k,a[b],z.rk);axpy(c.v,a[b],z.x);
        check(c.m>0,"centroid underflow");
        means[b]={scaled(c.k,1/c.m),scaled(c.v,1/c.m),c.m};
    }
}
void attend(const Arch &a,const Layer &l,const Param &p,Tape &t,Trace *tr,int depth,Ledger &cost){
    Attention &at=t.att;
    int n=t.z.size();
    at.clear(n,a.cent);
    Bank sum{};
    Ring fifo[8];
    U old=0;
    for(int i=0;i<n;i++){
        auto &z=t.z[i];
        int lo=a.arm==Dense?0:max(0,i-W+1);
        at.start[i]=at.src.size();
        auto push=[&](int j,double score){at.src.push_back(j);at.prob.push_back(score);};
        push(-1,.25*dot(z.rq,&p.w[l.nullKey]));
        auto item=[&](int j){push(j,.25*dot(z.rq,t.z[j].rk));};
        for(int j=lo;j<=i;j++)item(j);
        if(a.cent&&lo){
            ++old;
            addOld(&p.w[l.proto],t.z[lo-1],at.assign[lo-1],sum,at.summary[i]);
            for(int b=0;b<R;b++){
                auto &c=at.summary[i][b];
                push(-2-b,log(c.m)+.25*dot(z.rq,c.k));
            }
        }
        if(a.hash){
            int h=bucket(z.q),k=bucket(z.k);
            at.decisions.push_back(h); at.decisions.push_back(k);
            fifo[k].put(i);
            for(int mask:{0,1,2,4}){
                Ring &r=fifo[h^mask];
                for(int u=0;u<min(r.n,16);u++)if(r.get(u)<lo)item(r.get(u));
            }
            if(tr&&i==n-1&&tr->target>=0){
                int code=bucket(t.z[tr->target].k);
                bool hit=__builtin_popcount(h^code)<=1,live=fifo[code].has(tr->target);
                tr->admit+=hit;tr->survive+=live;tr->lshHits+=hit&&live;
            }
        }
        int first=at.start[i],end=at.src.size();
        softmax(at.prob.data()+first,end-first);
        for(int j=first+1;j<end;j++){
            int s=at.src[j];
            double w=at.prob[j];
            axpy(z.read,w,s>=0?t.z[s].x:at.summary[i][-2-s].v);
            if(tr&&i==n-1&&depth==1)
                for(int r=0;r<2;r++)if(s==tr->c[r])tr->att[r]+=w;
        }
        z.mix=z.read;
    }
    at.start[n]=at.src.size();
    U e=at.src.size();cost.edges+=e;
    // Q.K, scale, stable softmax, value product (null contributes no value).
    cost.add(e*(2*H+5)+(e-n)*2*H, e*(4*H+3)+(e-n)*4*H+n*2*H);
    cost.add(old*R*(8*H+10),old*R*(14*H+15));
}
struct Adjoint {X x{},q{},k{},rq{},rk{},mix{},uq{},uk{};};
void attendBack(const Arch &a,const Layer &l,Param &p,Tape &t,vector<Adjoint> &d){
    Attention &at=t.att;
    Bank ds{};
    for(int i=int(t.z.size())-1;i>=0;i--){
        const auto &z=t.z[i];
        auto &g=d[i];
        double mean=dot(z.read,g.mix);
        for(int j=at.start[i];j<at.start[i+1];j++){
            int s=at.src[j];
            double w=at.prob[j],dv=0;
            if(s>=0){
                dv=dot(g.mix,t.z[s].x);
                axpy(d[s].x,w,g.mix);
            }else if(s<-1)dv=dot(g.mix,at.summary[i][-2-s].v);
            double db=w*(dv-mean),dc=.25*db;
            if(s>=0){
                axpy(g.rq,dc,t.z[s].rk);axpy(d[s].rk,dc,z.rq);
            }else if(s==-1){
                axpy(g.rq,dc,&p.w[l.nullKey]);
                for(int k=0;k<H;k++)p.g[l.nullKey+k]+=dc*z.rq[k];
            }else{
                int b=-s-2;
                auto &c=at.summary[i][b];auto &v=ds[b];
                axpy(g.rq,dc,c.k);
                axpy(v.k,dc/c.m,z.rq);axpy(v.v,w/c.m,g.mix);
                v.m+=(db-dc*dot(c.k,z.rq)-w*dv)/c.m;
            }
        }
        if(a.cent&&i>=W){
            int j=i-W;
            const auto &v=t.z[j];
            const auto &w=at.assign[j];
            Assign da{};
            for(int b=0;b<R;b++){
                da[b]=ds[b].m+dot(ds[b].k,v.rk)+dot(ds[b].v,v.x);
                axpy(d[j].x,w[b],ds[b].v);axpy(d[j].rk,w[b],ds[b].k);
            }
            double avg=dot(w,da,R);
            for(int b=0;b<R;b++){
                double u=.25*w[b]*(da[b]-avg);
                axpy(d[j].k,u,&p.w[l.proto+b*H]);
                for(int k=0;k<H;k++)p.g[l.proto+b*H+k]+=u*v.k[k];
            }
        }
    }
    for(size_t i=0;i<d.size();i++){
        axpy(d[i].q,1,phases[i].rotate(d[i].rq,-1));
        axpy(d[i].k,1,phases[i].rotate(d[i].rk,-1));
    }
}
// Strict-past delta read. Only every Chunk-th state survives the forward sweep.
void writeDelta(State &s,const Token &z){
    for(int j=0;j<P;j++){
        double e=z.beta*(z.value[j]-z.carry*dot(s[j],z.uk));
        for(int k=0;k<H;k++)s[j][k]=z.carry*s[j][k]+e*z.uk[k];
    }
}
void delta(const Layer &l,const Param &p,Tape &t,Trace *tr,int depth,Ledger &cost){
    State s{};
    t.checkpoint.clear();
    const double *w=&p.w[l.gates];
    for(int i=0;i<int(t.z.size());i++){
        if(i%Chunk==0)t.checkpoint.push_back(s);
        auto &z=t.z[i];
        z.uq=unit(z.q,z.qs);z.uk=unit(z.k,z.ks);
        z.carry=Cap*sig(w[32]+dot(w,z.x));z.beta=sig(w[33]+dot(w+H,z.x));
        for(int j=0;j<P;j++){
            z.value[j]=tanh(z.x[j]);
            z.mix[j]+=dot(s[j],z.uq);
        }
        writeDelta(s,z);
    }
    double norm=0;for(auto &row:s)norm+=dot(row,row);
    check(norm<=P/(1-Cap*Cap)+1e-8,"delta bound");
    if(tr&&depth==1){
        // Exact signed sensitivity of the second read to each C write, gates/keys fixed.
        X r=t.z.back().uq;
        for(int i=int(t.z.size())-2;i>=0;i--){
            auto &z=t.z[i];
            double coeff=z.beta*dot(r,z.uk);
            for(int j=0;j<2;j++)if(i==tr->c[j])tr->deltaDiff+=(j?-1:1)*coeff;
            axpy(r,-coeff,z.uk);r=scaled(r,z.carry);
        }
    }
    U n=t.z.size();
    cost.add(n*(10*H+13+P*(7*H+5)),n*(20*H+11+P*(22*H+17)));
}
void deltaBack(const Layer &l,Param &p,Tape &t,vector<Adjoint> &d){
    State ds{};
    array<State,Chunk+1> buf;
    int end=t.z.size();
    while(end>0){
        int b=(end-1)/Chunk,base=b*Chunk;
        buf[0]=t.checkpoint[b];
        for(int i=base;i<end;i++){
            buf[i-base+1]=buf[i-base];writeDelta(buf[i-base+1],t.z[i]);
        }
        for(int i=end-1;i>=base;i--){
            auto &z=t.z[i];auto &g=d[i];
            double da=0,db=0;
            for(int j=0;j<P;j++){
                auto &v=buf[i-base][j];auto &dv=ds[j];
                double pred=dot(v,z.uk),err=z.value[j]-z.carry*pred;
                double de=dot(dv,z.uk),du=de*z.beta,dp=-du*z.carry;
                da+=dot(dv,v)-du*pred;db+=de*err;
                g.x[j]+=du*(1-z.value[j]*z.value[j]);
                axpy(g.uk,z.beta*err,dv);axpy(g.uk,dp,v);axpy(g.uq,g.mix[j],v);
                dv=scaled(dv,z.carry);axpy(dv,dp,z.uk);axpy(dv,g.mix[j],z.uq);
            }
            unitBack(g.q,z.uq,g.uq,z.qs);unitBack(g.k,z.uk,g.uk,z.ks);
            double gateGrad[]={da*z.carry*(1-z.carry/Cap),db*z.beta*(1-z.beta)};
            for(int j=0;j<2;j++){
                int pos=l.gates+j*H;
                p.g[l.gates+32+j]+=gateGrad[j];
                axpy(g.x,gateGrad[j],&p.w[pos]);
                for(int k=0;k<H;k++)p.g[pos+k]+=gateGrad[j]*z.x[k];
            }
        }
        end=base;
    }
}
void scan5(const Layer &l,Param &p,Tape &t,double shift,vector<Adjoint> *d){
    for(int j=0;j<(l.gate5<0?H:P);j++){
        int o=l.scan+j%P;
        double r=sig(.4*p.w[o]+shift),v=tanh(p.w[o+P]),a=2*(1-r)*v;
        double z=0;
        if(!d)for(auto &x:t.z){z=r*z+a*x.x[j];x.mix[j]=z;}
        else {
            double dr=0,da=0;
            for(int i=int(t.z.size())-1;i>=0;i--){
                auto &g=(*d)[i];
                z=r*z+g.mix[j];g.x[j]+=z*a;
                dr+=z*(i?t.z[i-1].mix[j]:0);da+=z*t.z[i].x[j];
            }
            p.g[o]+=.4*r*(1-r)*(dr-2*v*da);
            p.g[o+P]+=da*2*(1-r)*(1-v*v);
        }
    }
}
double contextScore(const vector<Token> &z,int i,int s){
    return s<2?0:.5*dot(z[i-1].x,z[s-2].x,4);
}
struct Model {
    Arch a;
    Param p;
    int vocab,emb,out,boost;
    vector<Layer> layers;
    Ledger cost;
    double shift=0;
    Model(Arm arm,int v,U seed):a(arm),p(seed),vocab(v){
        emb=p.add(D*v,.32);out=p.add(D*v,.16);
        boost=p.add(a.boost?(a.v5?1:2):0);
        for(int l=0;l<L;l++){
            int base=arm==MonoRaw?592:848;
            int spare=(!a.boost?2:a.v5?1:0);
            layers.emplace_back(p,a,l,base+(l==0?spare:0));
        }
        p.init();
    }
    void mix(Tape &t,int depth,const Rows &v,const vector<Slot> &slots,Trace *tr){
        const Layer &l=layers[depth];
        int n=v.size();
        t.z.assign(n,Token{});t.slot=slots;
        for(int i=0;i<n;i++){
            auto &z=t.z[i];
            z.norm=a.v5?1:invrms(v[i]);
            z.x=scaled(v[i],z.norm);
            if(!a.v5){
                z.q=project(&p.w[l.q],z.x,a.denseQ);
                z.k=project(&p.w[l.k],z.x,a.denseQ);
                if(a.win){z.rq=phases[i].rotate(z.q);z.rk=phases[i].rotate(z.k);}
            }
        }
        if(tr&&depth==1)tr->q2=t.z.back().q;
        if(a.win)attend(a,l,p,t,tr,depth,cost);
        if(a.delta)delta(l,p,t,tr,depth,cost);
        if(a.v5)scan5(l,p,t,shift,nullptr);
        U singles=0,pairs=0,bos=0;
        if(a.ptr&&(!a.v5||!depth))for(int i=0;i<n;i++){
            auto &s=t.slot[i];if(s.i<0)continue;
            auto &m=t.z[i].mix;
            if(a.v5){
                double r=sig(p.w[l.gate5]+p.w[l.gate5+1]);
                for(int j=P;j<H;j++)m[j]=r*t.z[s.i].x[j];
                singles++;continue;
            }
            if(s.j>=0){
                s.prob=sig(contextScore(t.z,i,s.i)-contextScore(t.z,i,s.j));
                pairs++;bos+=s.j<2;
            }else singles++;
            // At an A-table B token the first-layer pointer can already
            // fetch C. Swap only those two local read results, leaving the
            // C table, scores, A query and output boost intact.
            if(tr&&tr->patchSource&&depth==0&&(i==tr->b[0]||i==tr->b[1])){
                check(s.j<0&&(s.i==tr->c[0]||s.i==tr->c[1]),"unexpected B pointer");
                axpy(m,1,t.z[s.i==tr->c[0]?tr->c[1]:tr->c[0]].x);
                continue;
            }
            bool patch=tr&&tr->patch&&depth==0&&i==n-1;
            if(patch)swap(s.i,s.j);
            axpy(m,s.prob,t.z[s.i].x);
            if(s.j>=0)axpy(m,1-s.prob,t.z[s.j].x);
            if(patch)swap(s.i,s.j);
        }
        t.df.resize(n);
        for(int i=0;i<n;i++)t.df[i]=project(&p.w[l.f],t.z[i].mix);
        U mat=a.denseQ?256:128;
        if(!a.v5)cost.add(n*(3*H+4+4*mat+(a.win?6*H:0)),n*(6*H+1+8*mat+(a.denseQ?0:256)+(a.win?10*H:0)));
        else cost.add((depth?H:P)*(9+4*n),(depth?H:P)*(24+8*n));
        if(a.v5)cost.add(singles*(4+P),singles*(12+4*P));
        else cost.add(singles*2*H+pairs*(23+4*H)-9*bos,singles*2*H+pairs*(39+8*H)-16*bos);
        int e=l.nextra;
        cost.add(n*(512+H+2*e+max(e-256,0)+4*H),
                 n*(1280+5*H+5*e+2*max(e-256,0)+max(e-512,0)));
    }
    void mixBack(Tape &t,int depth,Rows &du,Rows &dv,const Vec &probGrad){
        const Layer &l=layers[depth];
        int n=t.z.size();
        vector<Adjoint> d(n);
        for(int i=0;i<n;i++)projBack(p,l.f,t.z[i].mix,scaled(du[i],Alpha),d[i].mix);
        if(a.ptr&&(!a.v5||!depth))for(int i=0;i<n;i++){
            auto s=t.slot[i];if(s.i<0)continue;
            auto &m=d[i].mix;
            if(a.v5){
                int o=l.gate5;
                double r=sig(p.w[o]+p.w[o+1]),dr=0;
                for(int j=P;j<H;j++){dr+=m[j]*t.z[s.i].x[j];d[s.i].x[j]+=r*m[j];}
                p.g[o]+=dr*r*(1-r);p.g[o+1]+=dr*r*(1-r);
                continue;
            }
            axpy(d[s.i].x,s.prob,m);
            if(s.j>=0){
                axpy(d[s.j].x,1-s.prob,m);
                double g=dot(m,t.z[s.i].x)-dot(m,t.z[s.j].x)+(depth?0:probGrad[i]);
                double dd=.5*g*s.prob*(1-s.prob);
                for(int j:{s.i,s.j})if(j>=2){
                    axpy(d[i-1].x,j==s.i?dd:-dd,t.z[j-2].x,4);
                    axpy(d[j-2].x,j==s.i?dd:-dd,t.z[i-1].x,4);
                }
            }
        }
        if(a.v5)scan5(l,p,t,shift,&d);
        if(a.win)attendBack(a,l,p,t,d);
        if(a.delta)deltaBack(l,p,t,d);
        for(int i=0;i<n;i++){
            auto &z=t.z[i];auto &b=d[i];
            if(!a.v5){
                projBack(p,l.q,z.x,b.q,b.x,a.denseQ);projBack(p,l.k,z.x,b.k,b.x,a.denseQ);
                axpy(b.x,-dot(b.x,z.x)/H,z.x);
            }
            axpy(dv[i],z.norm,b.x);
        }
    }

    // Last-token classification or next byte at every position. No teacher
    // information is used by the body or the route planner.
    struct Result {
        double ce=0;
        Vec logits;
        int best=0;
        IDs decisions;
    };
    Result run(const IDs &ids,const IDs &targets,bool train=false,Trace *tr=nullptr,
               bool routeAudit=false, vector<Vec> *all=nullptr){
        int n=ids.size(),m=targets.size();
        check(n>=m&&m>0&&n<=1024,"sequence length");
        Rows u(n),v(n),du(n),dv(n);
        for(int i=0;i<n;i++){
            const double *w=&p.w[emb+ids[i]*D];
            copy_n(w,H,u[i].begin());copy_n(w+H,H,v[i].begin());
        }
        vector<Slot> bank=a.ptr?routes(ids,vocab,!a.v5):vector<Slot>(n),first;
        Tape t;
        Result result;
        Ledger before=cost;
        // Preserve hard supports for the LSH control via stored forward rails.
        array<Rows,L> saved;
        for(int l=0;l<L;l++){
            if(train&&a.hash)saved[l]=v;
            mix(t,l,v,bank,tr);
            if(l==0)first=t.slot;
            if(routeAudit){
                auto &r=result.decisions;
                for(auto &s:t.slot){r.push_back(s.i);r.push_back(s.j);}
                r.insert(r.end(),t.att.decisions.begin(),t.att.decisions.end());
                r.insert(r.end(),t.att.src.begin(),t.att.src.end());
            }
            for(int i=0;i<n;i++){
                X old=u[i];
                axpy(u[i],Alpha,t.df[i]);
                X g=layers[l].ff(p,u[i]);
                if(tr&&tr->cutSource&&l==0&&(i==tr->b[0]||i==tr->b[1]))
                    g=layers[l].ff(p,old);
                if(tr&&l==0&&i==n-1){
                    X prior=layers[l].ff(p,old);
                    X diff=g;axpy(diff,-1,prior);
                    tr->bridge=Alpha*sqrt(dot(diff,diff));
                    if(tr->cut)g=prior;
                }
                axpy(v[i],Alpha,g);
            }
        }
        U body=cost.fwd-before.fwd;
        Vec probGrad(n),logits(vocab);
        for(int i=n-m;i<n;i++){
            XY h{},dx{};
            copy(u[i].begin(),u[i].end(),h.begin());copy(v[i].begin(),v[i].end(),h.begin()+H);
            double r=1/sqrt(dot(h,h,D)/D+1e-5);
            for(auto &z:h)z*=r;
            for(int j=0;j<vocab;j++)logits[j]=dot(&p.w[out+j*D],h,D);
            Slot s=first[i];
            int b=boost+(s.j>=0);
            double scale=a.v5?6:4;
            if(a.boost&&s.i>=0){
                logits[ids[s.i]]+=scale*p.w[b]*s.prob;
                if(s.j>=0)logits[ids[s.j]]+=scale*p.w[b]*(1-s.prob);
                cost.add(s.j>=0?7:3,9);
            }
            if(all)all->push_back(logits);
            if(i==n-1){
                result.logits=logits;
                result.best=max_element(logits.begin(),logits.end())-logits.begin();
            }
            int target=targets[i-(n-m)];
            softmax(logits.data(),vocab);
            result.ce-=log(logits[target]);
            if(!train)continue;
            logits[target]-=1;
            for(auto &z:logits)z/=m;
            if(a.boost&&s.i>=0){
                double gi=logits[ids[s.i]],gj=s.j>=0?logits[ids[s.j]]:0;
                p.g[b]+=scale*(s.prob*gi+(1-s.prob)*gj);
                probGrad[i]=scale*p.w[b]*(gi-gj);
            }
            for(int j=0;j<vocab;j++){
                int o=out+j*D;
                for(int k=0;k<D;k++){p.g[o+k]+=logits[j]*h[k];dx[k]+=logits[j]*p.w[o+k];}
            }
            axpy(dx,-dot(dx,h,D)/D,h,D);
            for(int j=0;j<H;j++){du[i][j]=r*dx[j];dv[i][j]=r*dx[H+j];}
        }
        result.ce/=m;
        check(isfinite(result.ce),"loss");
        cost.add(m*(3*D+6+vocab*(2*D+4))+1,m*(vocab*(4*D+1)+1+5*D+1)+n*D);
        if(!train){cost.bwd=before.bwd;return result;}
        Ledger counted=cost;
        for(int l=L-1;l>=0;l--){
            for(int i=0;i<n;i++){
                X g=layers[l].ff(p,u[i]);
                axpy(v[i],-Alpha,g);
                layers[l].ffBack(p,u[i],g,scaled(dv[i],Alpha),du[i]);
            }
            if(a.hash)v=saved[l];
            mix(t,l,v,bank,nullptr);
            for(int i=0;i<n;i++)axpy(u[i],-Alpha,t.df[i]);
            mixBack(t,l,du,dv,probGrad);
        }
        cost=counted;cost.bwd+=body; // recomputed increments plus inverse shears
        for(int i=0;i<n;i++){
            int o=emb+D*ids[i];
            for(int j=0;j<H;j++){p.g[o+j]+=du[i][j];p.g[o+H+j]+=dv[i][j];}
        }
        return result;
    }
};
void fdSize(Arm arm,int vocab){
    // Use several deterministic interiors to avoid a nearly stationary coordinate.
    // Every coordinate must receive a nonzero witness, no denominator floor.
    const IDs pattern={0,1,2,0,3,4,0,5,1,3,4,2,5,2,1,4,3,1,5,0,2,4,0,2,5};
    const int groups=(vocab+5)/6;
    const int count=Model(arm,vocab,1).p.w.size();
    vector<bool> passed(count);
    int todo=count,retries=0,probes=0,changed=0,active=0;
    double worst=0,minGrad=1;
    // Rotate six active IDs through the entire embedding and output banks.
    // Each point still computes the full 48- or 256-way softmax.
    for(int w=0;w<groups*12&&todo;w++){
        IDs x=pattern;
        for(int &i:x)i=(i+6*(w%groups))%vocab;
        IDs y(x.rbegin(),x.rend());
        Model m(arm,vocab,187+w*104729);
        if(m.a.boost){m.p.w[m.boost]=.4;if(!m.a.v5)m.p.w[m.boost+1]=-.3;}
        auto ref=m.run(x,y,true,nullptr,true);
        for(int j=0;j<count;j++)if(!passed[j]){
            double g=m.p.g[j],v=m.p.w[j];
            if(j<2*vocab*D&&find(x.begin(),x.end(),(j/D)%vocab)==x.end())continue;
            if(abs(g)<4e-6)continue;
            double h=abs(g)<1e-4?.001:.00025;
            for(int a=0;a<4;a++,h*=.25){
                bool same=true;
                auto f=[&](double s){
                    m.p.w[j]=v+s*h;
                    auto r=m.run(x,y,false,nullptr,true);
                    same&=ref.decisions==r.decisions;
                    probes++;
                    return r.ce;
                };
                double hi=f(1),lo=f(-1),hh=f(2),ll=f(-2);
                m.p.w[j]=v;
                if(!same){changed++;continue;}
                double d=(8*(hi-lo)-(hh-ll))/(12*h);
                double e=abs(g-d)/max(abs(g),abs(d));
                if(e>=1e-6){retries++;continue;}
                worst=max(worst,e);minGrad=min(minGrad,abs(g));
                passed[j]=true;todo--;active=max(w+1,active);break;
            }
        }
    }
    check(!todo,"FD failed "+names[arm]+" "+to_string(todo));
    cout<<"FD "<<names[arm]<<" vocab "<<vocab<<" coords "<<count<<" skips "<<todo<<" rel "<<worst
        <<" minGrad "<<minGrad<<" witnesses "<<active<<" probes "<<probes<<" boundaryRetries "<<changed
        <<" smoothRetries "<<retries<<'\n';
}
void fd(Arm arm){for(int vocab:{48,256})fdSize(arm,vocab);}
// The split is a manifest of complete source documents. Retain English
// paragraphs, remove inline formulae, links and code. Never join documents.
const vector<vector<string>> manifest={
    {"qfn_attention_projections","qfn_activation_hc_traffic","qfn_canonical_dag_and_transactional_mtp",
     "qfn_codebook_grid_and_cross_arch","qfn_gdn_advances","qfn_gqa_discovery_entropy_and_roofline",
     "qfn_moe_ffn_hc_optimizations","qfn_nearlinear_full_gqa"},
    {"qfn_decode_seeded_single_pass_indexer","qfn_interior_wo_and_router_parity"},
    {"qfn_mla_constrained_and_disaggregated","qfn_gqa_peel_rope_and_whitney_fmm",
     "qfn_reversible_undo_stripe_and_carry","qfn_qsa_moonshot_research",
     "qfn_mi50_hc_fusion_and_prefill_moe","qfn_moe_prefetch_sampling_and_serving"}};
using Docs=vector<vector<string>>;
U fingerprint(const string &s){
    U h=14695981039346656037ULL;
    for(unsigned char c:s)h=(h^c)*1099511628211ULL;
    return h;
}
string prose(const string &line){
    if(line.size()<90||line.find('|')!=string::npos||
       string(" #>$[!").find(line[0])!=string::npos)return {};
    string s;
    for(size_t i=0;i<line.size();i++){
        unsigned char c=line[i];
        if(c=='$'||c=='\x60'||c=='['){
            auto end=line.find(c=='['?']':c,i+1);
            if(end==string::npos)return {};
            if(c=='['&&end+1<line.size()&&line[end+1]=='('){
                end=line.find(')',end+2);if(end==string::npos)return {};
            }
            i=end;c=' ';
        }
        if(c=='*')continue;
        if(c>=127||c<32)c=' ';
        if(c==' '&&(s.empty()||s.back()==' '))continue;
        s+=c;
    }
    int letters=0,words=0,run=0;
    for(unsigned char c:s){
        if(isalpha(c))letters++;
        if(c==' ')words++;
        run=isxdigit(c)?run+1:0;
        if(run>=16||strchr("{}=_\\<>/~",c))return {};
    }
    if(words<15||letters<.68*s.size()||s.find("http")!=string::npos)return {};
    return s+"\n";
}
Docs corpus(bool verbose){
    Docs docs(3);
    set<string> previous,files;
    for(int split=0;split<3;split++){
        int dropped=0;
        for(const string &name:manifest[split]){
            check(files.insert(name).second,"duplicate document");
            ifstream in("/home/dbsanfte/ml-research/docs/"+name+".md");
            check(bool(in),name);
            string line,s;
            bool fence=false;
            while(getline(in,line)){
                if(line.rfind("\x60\x60\x60",0)==0){fence=!fence;continue;}
                if(fence)continue;
                string p=prose(line);
                if(p.empty())continue;
                bool repeat=false;
                for(size_t i=0;i+64<=p.size()&&!repeat;i++)
                    repeat=previous.count(p.substr(i,64));
                if(repeat){dropped++;continue;}
                s+=p;
            }
            if(verbose)cout<<"DOC "<<split<<" "<<name<<" "<<s.size()<<" "<<hex<<fingerprint(s)<<dec<<"\n";
            check(s.size()>1024,"short document "+name);
            for(size_t i=0;i+64<=s.size();i++)check(!previous.count(s.substr(i,64)),"passage across boundary");
            docs[split].push_back(s);
        }
        for(auto &s:docs[split])for(size_t j=0;j+64<=s.size();j++)previous.insert(s.substr(j,64));
        if(verbose)cout<<"SPLIT "<<split<<" dropped "<<dropped<<" overlaps64 0\n";
    }
    return docs;
}
IDs bytes(const string &s){return IDs(s.begin(),s.end());}
struct Sample {
    IDs x;
    int y=0,source=-1;
    Trace link;
};
constexpr int Vocab=48;
void pad(IDs &x,int n,RNG &r){
    while(int(x.size())<n)x.push_back(40+r.pick(8));
}
void shuffleIds(IDs &x,RNG &r){
    for(int i=int(x.size())-1;i>0;i--)swap(x[i],x[r.pick(i+1)]);
}
Sample capacity(RNG &r,int m,int index=-1){
    Sample e;
    IDs order(m);iota(order.begin(),order.end(),4);shuffleIds(order,r);
    if(index<0)index=r.pick(m);
    for(int j=0;j<m;j++){
        int y=r.pick(2);
        e.x.insert(e.x.end(),{order[j],y});
        if(index==j){e.y=y;e.source=int(e.x.size())-1;}
    }
    pad(e.x,2*m+64,r);e.x.push_back(order[index]);
    e.link.target=e.source;
    return e;
}
Sample indirect(RNG &rng,int code,bool reverse=false){
    // code = p,r,j,orderBC,orderAB in increasing bit significance.
    Sample e;
    int p=code&1,r=(code>>1)&1,j=(code>>2)&1;
    auto bc=[&](){
        for(int u=0;u<2;u++){
            int k=u^((code>>3)&1);
            e.x.insert(e.x.end(),{4+k,k^r});e.link.c[k]=e.x.size()-1;
        }
    };
    auto ab=[&](){
        for(int u=0;u<2;u++){
            int k=u^((code>>4)&1);
            e.x.insert(e.x.end(),{6+k,8,4+(k^p)});e.link.b[k]=e.x.size()-1;
        }
    };
    if(reverse){ab();bc();}else{bc();ab();}
    pad(e.x,76,rng);e.x.insert(e.x.end(),{6+j,8});e.y=j^p^r;
    return e;
}
// Lexicon in role order. All symbols denote words, including the two atomic codes.
const string words[]={"F7","J2","physician","mariner","attorney","chef",
    "doctor","sailor","lawyer","cook","telephoned","thanked","received","call",
    "gratitude","from","·"};
Sample fuzzy(RNG &r,int code,bool held,bool far){
    int a=held?((code>>4)&1):((code>>4)&3);
    int b=held?a+2:(a+1)%4;
    int rel=code&1,order=(code>>1)&1,swapCode=(code>>2)&1,query=(code>>3)&1;
    Sample e;
    for(int i=0;i<2;i++){
        int dir=i^order;
        e.x.insert(e.x.end(),{2+(dir?b:a),10+rel,2+(dir?a:b),16,dir^swapCode});
        if(dir==query)e.source=int(e.x.size())-1;
    }
    if(far)pad(e.x,75,r);
    e.x.insert(e.x.end(),{6+(query?a:b),12,13+rel,15,6+(query?b:a)});
    e.y=query^swapCode;
    e.link.target=e.source;
    for(int j=0;j<10;j++)for(int k=int(e.x.size())-5;k<int(e.x.size());k++)
        check(e.x[j]!=e.x[k],"T3 lexical overlap");
    return e;
}
// Two disjoint label ranges implement count and mean questions via a shared head.
constexpr double means[]={-1,-.5,-1./3,0,1./3,.5,1};
Sample subset(RNG &r,int mode,bool count){
    int color=r.pick(2);
    IDs sign;
    if(mode==1)sign={0,1};
    if(mode==2)sign={0,1,0,1};
    if(mode==3)sign={1,1,0};
    if(mode>=4)for(int i=0;i<mode-2;i++)sign.push_back(r.pick(2));
    vector<array<int,2>> pairs;
    int total=0;
    for(int i:sign){pairs.push_back({20+color,22+i});total+=2*i-1;}
    while(pairs.size()<6)pairs.push_back({21-color,22+r.pick(2)});
    for(int i=5;i;i--)swap(pairs[i],pairs[r.pick(i+1)]);
    Sample e;
    for(auto p:pairs)e.x.insert(e.x.end(),p.begin(),p.end());
    pad(e.x,76,r);e.x.insert(e.x.end(),{24+int(count),20+color});
    if(count)e.y=sign.size();
    else if(sign.empty())e.y=5;
    else{
        e.y=-1;
        for(int j=0;j<7;j++)if(abs(means[j]*sign.size()-total)<1e-8)e.y=6+j;
        check(e.y>=0,"mean support");
    }
    return e;
}
Sample topic(RNG &r,int fork,int x,int y,int z){
    Sample e;
    e.x={6,x,7,y,8,6,z,9,r.pick(4)};
    pad(e.x,75,r);
    if(fork==6){e.x.push_back(6);e.y=z;return e;}
    int op=fork/2,key=fork%2;
    e.x.insert(e.x.end(),{10+op,6+key});
    e.y=op==1?4:(key?y:(op==2?z:x));
    return e;
}
Sample generate(RNG &r,int task){
    int c=r.pick(64);
    if(task==1)return capacity(r,(c%2)?24:16);
    if(task==2)return indirect(r,c);
    if(task==3)return fuzzy(r,c,false,r.pick(2));
    if(task==4)return subset(r,r.pick(7),r.pick(2));
    int x=r.pick(4),y=r.pick(4),z=(x+1+r.pick(3))%4;
    return topic(r,r.pick(7),x,y,z);
}
// Interventions and nested forks are paired using a private, fixed stream.
using Stats=vector<pair<string,double>>;
void evaluate(Model &m,int task,Stats &s){
    RNG rng{U(70100+task)};
    auto add=[&](string key,double x,double n){s.emplace_back(key,x/n);};
    auto score=[&](const Sample &e,Trace *t=nullptr){return m.run(e.x,{e.y},false,t);};
    if(task==1){
        for(int n:{16,24,32}){
            int ok=0,hit=0,live=0,admit=0;
            for(int j=0;j<32;j++){
                auto e=capacity(rng,n,j<16?0:-1);
                check(int(e.x.size())-1-e.source>L*(W-1),"short gap");
                ok+=score(e,&e.link).best==e.y;
                if(j<16){
                    hit+=e.link.lshHits;live+=e.link.survive;admit+=e.link.admit;
                }
            }
            add("M"+to_string(n),ok,32);
            if(m.a.hash){
                add("hash"+to_string(n),admit,16*L);
                add("survive"+to_string(n),live,16*L);
                add("both"+to_string(n),hit,16*L);
            }
        }
        int longOK=0;
        for(int j=0;j<8;j++){
            auto e=capacity(rng,24,0);
            int key=e.x.back();e.x.pop_back();pad(e.x,511,rng);e.x.push_back(key);
            longOK+=score(e).best==e.y;
        }
        add("N512",longOK,8);
    }else if(task==2){
        double transfer=0,dq=0,dc=0,addr=0,patchAddr=0;
        int sourceFlip=0,sourceCut=0;
        int ok=0,cut=0,patched=0,flip=0,rev=0,ps=0,rs=0,paired=0;
        array<double,32> margin{};
        array<int,32> pred{};
        for(int i=0;i<32;i++){
            RNG common{U(6000+i/8)};
            auto e=indirect(common,i);
            Trace a=e.link,b=a,c=a;
            b.patch=m.a.ptr&&!m.a.v5;c.cut=true;
            pred[i]=score(e,&a).best;
            ok+=pred[i]==e.y;
            cut+=score(e,&c).best==e.y;
            if(m.a.ptr&&!m.a.v5){
                Trace sw=e.link,off=e.link;
                sw.patchSource=true;off.cutSource=true;
                sourceFlip+=score(e,&sw).best==(e.y^1);
                sourceCut+=score(e,&off).best==e.y;
            }
            int alt=score(e,&b).best;patched+=alt==(e.y^1);flip+=alt!=pred[i];
            transfer+=a.bridge;
            axpy(b.q2,-1,a.q2);dq+=sqrt(dot(b.q2,b.q2));
            auto diff=[&](const Trace &t){return m.a.delta?t.deltaDiff:t.att[0]-t.att[1];};
            margin[i]=diff(a);dc+=abs(diff(a)-diff(b));
            int target=((i>>2)^i)&1;
            addr+=(target?-1:1)*diff(a)>0;
            patchAddr+=diff(a)*diff(b)<0;
            RNG same{U(6000+i/8)};
            rev+=score(indirect(same,i,true)).best==e.y;
        }
        for(int i=0;i<32;i++){
            ps+=margin[i]*margin[i^1]<0;rs+=margin[i]*margin[i^2]>0;
            int y=(i^(i>>1)^(i>>2))&1;
            paired+=pred[i]==y&&pred[i^1]==(1-y);
        }
        add("acc",ok,32);add("cut",cut,32);add("reverse",rev,32);add("pBoth",paired,32);
        add("bridge",transfer,32);add("addr",addr,32);add("pSwitch",ps,32);add("rStay",rs,32);
        if(m.a.ptr&&!m.a.v5){
            add("sourceSwapAlt",sourceFlip,32);add("sourceCut",sourceCut,32);
            add("patchAlt",patched,32);add("flip",flip,32);add("patchSwitch",patchAddr,32);
            add("dq",dq,32);add("dMargin",dc,32);
            if(m.a.delta)check(dq>0&&dc>0,"dead transfer");
        }
    }else if(task==3){
        for(bool far:{false,true}){
            int ok=0,paired=0,hit=0,conditional=0,covered=0;
            for(int i=0;i<32;i++){
                RNG common{U(4100+(i&~8))};
                auto e=fuzzy(common,i,true,far);
                if(far)check(int(e.x.size())-1-e.source>L*(W-1),"T3 reach");
                int right=score(e,&e.link).best==e.y;
                ok+=right;hit+=e.link.lshHits;
                if(e.link.lshHits){covered++;conditional+=right;}
                if(i&8){
                    RNG same{U(4100+(i&~8))};
                    auto alt=fuzzy(same,i^8,true,far);
                    paired+=right&&score(alt).best==alt.y;
                }
            }
            string tag=far?"far":"near";
            add(tag,ok,32);add(tag+"Pair",paired,16);
            if(far&&m.a.hash){
                add("hit",hit,32*L);add("any",covered,32);
                add("conditional",conditional,max(1,covered));
            }
        }
    }else if(task==4){
        int count=0,mean=0,empty=0,both=0,invariant=0;
        double err=0;
        for(int j=0;j<12;j++){
            bool pair=true,zero=true;
            for(int mode=0;mode<7;mode++){
                RNG a{U(911+j*17+(mode==2?1:mode))},b=a;
                auto x=subset(a,mode,true),y=subset(b,mode,false);
                auto cx=score(x),my=score(y);
                count+=cx.best==x.y;
                if(!mode){empty+=my.best!=5;continue;}
                mean+=my.best==y.y;
                if(mode==1||mode==2){pair&=cx.best==x.y;zero&=my.best==y.y;}
                double value=0;
                softmax(my.logits.data()+6,7);
                for(int k=0;k<7;k++)value+=my.logits[k+6]*means[k];
                err+=abs(value-means[y.y-6]);
            }
            both+=pair;invariant+=zero;
        }
        add("count",count,84);add("mean",mean,72);add("mae",err,72);
        add("emptyFP",empty,12);add("dupCount",both,12);add("dupZero",invariant,12);
    }else{
        double change=0;
        int ok[7]{},cache=0;
        for(int j=0;j<16;j++)for(int f=0;f<7;f++){
            RNG a{U(917+j)},b=a;
            int x=j%4,y=j/4,z=(x+1+j/4%3)%4;
            auto e=topic(a,f,x,y,z);auto base=score(e);ok[f]+=base.best==e.y;
            if(f==2||f==3){
                auto alt=topic(b,f,(x+1)%4,(y+2)%4,(z+1)%4);
                check(equal(e.x.begin()+9,e.x.end(),alt.x.begin()+9),"reset suffix");
                auto other=score(alt);
                double d=0;
                for(int k=0;k<Vocab;k++)d=max(d,abs(base.logits[k]-other.logits[k]));
                change+=d;
                if(m.a.ptr){
                    auto sl=routes(e.x,Vocab,!m.a.v5).back();
                    cache+=sl.i>=0&&e.x[sl.i]!=alt.x[sl.i];
                }
            }
        }
        for(int i=0;i<7;i++)add("fork"+to_string(i),ok[i],16);
        add("resetLogit",change,32);if(m.a.ptr)add("stale",cache,32);
    }
}
Sample passage(const string &doc,int pos,int n,IDs &y){
    Sample e;
    e.x=bytes(doc.substr(pos,n));y=bytes(doc.substr(pos+1,n));return e;
}
double validation(Model &m,const Docs &docs,int task){
    RNG rnd{U(5050+task)};
    double loss=0;
    for(int j=0;j<12;j++){
        if(task){
            auto e=generate(rnd,task);
            loss+=m.run(e.x,{e.y}).ce;
        }else{
            auto &doc=docs[1][j%2];
            IDs y;auto e=passage(doc,250*(j/2),128,y);
            loss+=m.run(e.x,y).ce;
        }
    }
    return loss/12;
}
void proseTest(Model &m,const Docs &docs,Stats &stats){
    for(int n:{128,512}){
        double loss=0;
        auto before=m.cost.fwd;
        for(int j=0;j<6;j++){
            double part=0;
            for(int i=0;i<1024;i+=n){
                IDs y;auto e=passage(docs[2][j],i,n,y);
                part+=m.run(e.x,y).ce*n/1024;
            }
            stats.emplace_back("doc"+to_string(n)+"_"+to_string(j),part);
            loss+=part/6;
        }
        stats.emplace_back("CE"+to_string(n),loss);
        stats.emplace_back("F"+to_string(n),m.cost.fwd-before);
    }
    // Each variant differs only by the order of the two names. Score entire
    // equal-byte answers with punctuation, cancelling any common prefix.
    int hits=0,one=0;
    double signal=0;
    const string people[]={"Alice","David","Nancy","Peter","Helen","James","Maria","Simon"};
    for(int i=0;i<12;i++){
        string a=people[i%8],b=people[(i+3)%8];
        string suffix="\n"+docs[2][i%6].substr(1200+256*(i/6),i<6?96:256)
                     +"\nWho sent the letter? The sender was ";
        auto odds=[&](string fact){
            auto prob=[&](const string &name){
                IDs x=bytes(fact+suffix+name);
                return -6*m.run(x,bytes(name+".")).ce;
            };
            return prob(a)-prob(b);
        };
        double x=odds(a+" sent a letter to "+b+"."),y=odds(b+" sent a letter to "+a+".");
        hits+=x>0&&y<0;one+=(x>0)+(y<0);signal+=x-y;
        if(i==5){stats.emplace_back("both96",hits/6.);hits=0;}
    }
    stats.emplace_back("both256",hits/6.);
    stats.emplace_back("single",one/24.);
    stats.emplace_back("oddsShift",signal/12);
}
// Unsigned base-2^32 integer for exact dyadic certificates. Finite binary64
// magnitudes use units of 2^-1074. No conversion through decimal or long double.
U bits(double x){U w;memcpy(&w,&x,8);return w;}
struct Big {
    array<uint32_t,136> d{};
    int lo=136,hi=-1;
    void put(int i,U a){
        while(a){
            check(i<136,"big integer overflow");
            U v=U(d[i])+uint32_t(a);
            d[i]=uint32_t(v);a=(a>>32)+(v>>32);
            lo=min(lo,i);hi=max(hi,i);i++;
        }
    }
    static Big mag(double x,bool ulp=false){
        check(isfinite(x),"nonfinite rail");
        U v=bits(x);
        int e=(v>>52)&2047;
        U f=ulp?1:((v&((U(1)<<52)-1))|(U(e>0)<<52));
        int s=max(0,e-1);
        Big b;
        b.put(s/32,U(uint32_t(f))<<(s%32));b.put(s/32+1,(f>>32)<<(s%32));
        return b;
    }
    void add(const Big &b){
        for(int i=b.lo;i<=b.hi;i++)put(i,b.d[i]);
    }
    static Big diff(double x,double y){
        if(x==y)return {};
        if(abs(x)<abs(y))swap(x,y);
        Big a=mag(x),b=mag(y);
        if(signbit(x)!=signbit(y))a.add(b);
        else{
            U borrow=0;
            a.lo=min(a.lo,b.lo);
            for(int i=a.lo;i<=a.hi;i++){
                U z=U(a.d[i])-b.d[i]-borrow;
                borrow=z>>63;a.d[i]=uint32_t(z);
            }
            check(!borrow,"negative magnitude");
        }
        return a;
    }
    Big sq()const{
        Big r;
        for(int i=lo;i<=hi;i++)for(int j=lo;j<=hi;j++)r.put(i+j,U(d[i])*d[j]);
        return r;
    }
    bool le(const Big &b)const{
        for(int i=max(hi,b.hi);i>=0;i--)if(d[i]!=b.d[i])return d[i]<b.d[i];
        return true;
    }
    string exact()const{
        int i=hi,j=lo;
        while(i>=0&&!d[i])i--;
        if(i<0)return "0";
        while(!d[j])j++;
        ostringstream ss;ss<<"0x"<<hex<<d[i];
        while(i>j)ss<<setw(8)<<setfill('0')<<d[--i];
        ss<<"p"<<dec<<32*j-1074;
        return ss.str();
    }
    double frobenius()const{
        // This integer is the sum of squares in 2^-2148 units.
        // Round only for presentation, after the integer check.
        if(hi<0)return 0;
        double x=0;
        for(int j=hi;j>=max(0,hi-3);j--)x+=ldexp(double(d[j]),32*(j-hi));
        return ldexp(sqrt(x),16*hi-1074);
    }
    double upper()const{
        string z=exact();double x=stod(z);
        if(!le(mag(x)))x=nextafter(x,INFINITY);
        return x;
    }
};
using Words=vector<array<U,H>>;
U encode(double x){
    check(abs(x)<0x1p21,"lattice headroom");
    return U(llround(x*0x1p40));
}
double decode(U w){
    double x=(w>>63)?-double(~w+1):double(w);
    check(abs(x)<0x1p62,"signed lattice overflow");
    return x*0x1p-40;
}
struct Rail {
    Rows x;Words w;
    explicit Rail(int n):x(n),w(n){}
    void quantize(){
        for(size_t i=0;i<x.size();i++)for(int j=0;j<H;j++)x[i][j]=decode(w[i][j]=encode(x[i][j]));
    }
    void shear(const Rows &inc,bool lattice,bool undo){
        for(size_t i=0;i<x.size();i++)for(int j=0;j<H;j++){
            double d=inc[i][j]*Alpha;
            if(lattice){
                U a=encode(d);
                w[i][j]+=undo?U(0)-a:a;
                x[i][j]=decode(w[i][j]);
            }else x[i][j]+=undo?-d:d;
        }
    }
};
struct Audit {
    Big bound,error,inputError;
    U words=0,mismatch=0,flips=0,incBad=0,routeBad=0;
    Vec stored,replayed;
    void compare(const Rail &old,const Rail &now,const Rail &post,const Rows &inc,const Rows &re,
                 bool lattice,bool input){
        for(size_t i=0;i<old.x.size();i++)for(int j=0;j<H;j++){
            double x=old.x[i][j],y=now.x[i][j];
            U a=lattice?old.w[i][j]:bits(x),b=lattice?now.w[i][j]:bits(y);
            words++;mismatch+=a!=b;flips+=__builtin_popcountll(a^b);
            incBad+=bits(inc[i][j])!=bits(re[i][j]);
            if(!lattice){
                bound.add(Big::diff(Alpha*inc[i][j],Alpha*re[i][j]));
                bound.add(Big::mag(post.x[i][j],true));bound.add(Big::mag(y,true));
                auto sq=Big::diff(x,y).sq();
                error.add(sq);
                if(input)inputError.add(sq);
            }
        }
    }
    void audit(Model &m,const IDs &x,bool lattice,int basis=-1){
        int n=x.size();
        Rail u(n),v(n);
        auto plan=routes(x,m.vocab,true);
        if(basis>=0){
            int k=basis%D;
            (k<H?u:v).x[basis/D][k%H]=1;
        }else for(int i=0;i<n;i++){
            auto w=&m.p.w[m.emb+D*x[i]];
            copy_n(w,H,u.x[i].begin());copy_n(w+H,H,v.x[i].begin());
        }
        if(lattice){u.quantize();v.quantize();}
        vector<Rail> us{u},vs{v};
        array<Tape,L> tape;
        for(int l=0;l<L;l++){
            auto &t=tape[l];
            m.mix(t,l,v.x,plan,nullptr);u.shear(t.df,lattice,false);
            for(auto &z:u.x)t.dg.push_back(m.layers[l].ff(m.p,z));
            v.shear(t.dg,lattice,false);
            us.push_back(u);vs.push_back(v);
        }
        // Test the same fixed nonzero output cotangent, treating quantization
        // as identity in the two VJPs. This is not a derivative of rounding.
        auto vjp=[&](bool replay){
            fill(m.p.g.begin(),m.p.g.end(),0.);
            Rows du(n),dv(n);Vec prob(n);
            RNG rnd{177};
            for(int i=0;i<n;i++)for(int j=0;j<H;j++){
                du[i][j]=rnd.uni();dv[i][j]=rnd.uni();
            }
            for(int l=L-1;l>=0;l--){
                Tape t;
                const auto &ref=tape[l];
                if(replay){
                    for(auto &z:u.x)t.dg.push_back(m.layers[l].ff(m.p,z));
                    v.shear(t.dg,lattice,true);
                    compare(vs[l],v,vs[l+1],ref.dg,t.dg,lattice,l==0);
                    m.mix(t,l,v.x,plan,nullptr);
                    routeBad+=t.att.decisions!=ref.att.decisions||t.att.src!=ref.att.src;
                    for(int i=0;i<n;i++)
                        routeBad+=t.slot[i].i!=ref.slot[i].i||t.slot[i].j!=ref.slot[i].j;
                }
                auto &active=replay?t:tape[l];
                const Rows &left=replay?u.x:us[l+1].x;
                for(int i=0;i<n;i++)m.layers[l].ffBack(m.p,left[i],active.dg[i],scaled(dv[i],Alpha),du[i]);
                m.mixBack(active,l,du,dv,prob);
                if(replay){
                    u.shear(t.df,lattice,true);
                    compare(us[l],u,us[l+1],ref.df,t.df,lattice,l==0);
                }
            }
            Vec r=m.p.g;
            for(auto &row:du)r.insert(r.end(),row.begin(),row.end());
            for(auto &row:dv)r.insert(r.end(),row.begin(),row.end());
            return r;
        };
        if(lattice||basis<0)stored=vjp(false);
        replayed=vjp(true);
        check(error.le(bound.sq()),"dyadic envelope");
        if(lattice){
            check(flips+incBad+routeBad==0,"lattice drift");
            check(stored.size()==replayed.size()&&!memcmp(stored.data(),replayed.data(),stored.size()*8),"STE mismatch");
        }
    }
    string line() const {
        double d=0,n=0;
        for(size_t i=0;i<stored.size();i++){
            double x=stored[i]-replayed[i];d+=x*x;n+=stored[i]*stored[i];
        }
        ostringstream ss;
        ss<<setprecision(12)<<" words "<<words<<" mismatch "<<mismatch<<" flips "<<flips
          <<" incBad "<<incBad<<" routeBad "<<routeBad<<" BT "<<bound.exact()<<" upper "<<bound.upper()
          <<" inputFrob "<<inputError.frobenius()<<" vjpRel "<<(n?sqrt(d/n):0);
        return ss.str();
    }
};
constexpr int steps=128, batch=4, proseSteps=256;
const int seeds[]={1001,2027,4099,6007,10007,12289};
const double candidates[]={.004,.014};
void train(Model &m,const Docs &docs,int task,U seed,double lr,bool pilot){
    RNG rng{seed*1000003+U(task)*98731};
    int total=task?steps:proseSteps;
    int b=task?batch:1;
    for(int step=1;step<=(pilot?(task?16:40):total);step++){
        if(m.a.v5)m.shift=step%3==1?0:(step%3==2?.4:-.4);
        for(int k=0;k<b;k++){
            if(task){
                auto e=generate(rng,task);
                m.run(e.x,{e.y},true);
            }else{
                const auto &doc=docs[0][rng.pick(docs[0].size())];
                IDs y;
                auto e=passage(doc,rng.pick(doc.size()-128),128,y);
                m.run(e.x,y,true);
            }
        }
        m.p.adam(step,lr*(step*4<=total*3?1:.5),1./b);
    }
    m.shift=0;
}
template<class F> void parallel(int n,F run){
    atomic<int> next{0};
    vector<thread> threads;
    for(int i=0;i<4;i++)threads.emplace_back([&](){
        while(true){int j=next++;if(j>=n)return;run(j);}
    });
    for(auto &t:threads)t.join();
}
string plan(const Docs &docs){
    ostringstream out;
    out<<setprecision(14)<<"PLAN d 32 depth 4 W 16 cap "<<Cap<<" batch "<<batch<<" steps "<<steps
       <<" LM128 "<<proseSteps<<" pilot 303 seeds";
    for(int x:seeds)out<<" "<<x;
    out<<"\n";
    vector<double> scores(6*Arms*2);
    parallel(scores.size(),[&](int i){
        int task=i/(Arms*2),a=(i/2)%Arms;
        Model m(Arm(a),task?Vocab:256,303);
        train(m,docs,task,303,candidates[i%2],true);
        scores[i]=validation(m,docs,task);
    });
    for(int i=0;i<6*Arms;i++){
        int win=scores[2*i+1]<scores[2*i];
        out<<"LR "<<i/Arms<<" "<<names[i%Arms]<<" "<<scores[2*i]<<" "<<scores[2*i+1]<<" "<<candidates[win]<<"\n";
    }
    return out.str();
}
void confirm(const Docs &docs,string file){
    ifstream in(file);
    string line,key,name;getline(in,line);
    check(line.rfind("PLAN ",0)==0,"plan header");
    double lr[6][Arms];
    for(int task=0;task<6;task++)for(int a=0;a<Arms;a++){
        double low,high;int t;
        in>>key>>t>>name>>low>>high>>lr[task][a];
        check(in&&key=="LR"&&t==task&&name==names[a]&&lr[task][a]==candidates[high<low],"bad plan");
    }
    constexpr int jobs=6*Arms*6;
    vector<string> rows(jobs),timing(jobs);
    parallel(jobs,[&](int i){
        int task=(i/Arms)%6,si=i/(Arms*6);
        int seed=seeds[si];
        Arm a=Arm(i%Arms);
        Model m(a,task?Vocab:256,seed);
        Stats stats;
        auto start=Clock::now();
        train(m,docs,task,seed,lr[task][a],false);
        auto finish=Clock::now();
        Ledger work=m.cost;
        if(task)evaluate(m,task,stats);
        else proseTest(m,docs,stats);
        auto end=Clock::now();
        ostringstream os,tm;
        tm<<"TIME "<<task<<" "<<seed<<" "<<names[a]<<" "<<chrono::duration<double>(finish-start).count()
          <<" "<<chrono::duration<double>(end-finish).count()<<"\n";
        timing[i]=tm.str();
        os<<setprecision(13)<<"FIT "<<task<<" "<<(si<2?"dev":"test")<<" "<<seed<<" "<<names[a]
          <<" P "<<m.p.w.size()<<" F "<<work.fwd<<" B "<<work.bwd<<" E "<<work.edges;
        for(auto &kv:stats)os<<" "<<kv.first<<" "<<kv.second;
        os<<"\n";
        if(a==V6||(!task&&a==LSH)){
            RNG r{401};
            IDs x=task?generate(r,task).x:bytes(docs[2][0].substr(0,128));
            Audit f,q;
            f.audit(m,x,false);q.audit(m,x,true);
            os<<"RAIL "<<task<<" "<<seed<<" "<<names[a]<<" float"<<f.line()<<"\n";
            os<<"RAIL "<<task<<" "<<seed<<" "<<names[a]<<" lattice"<<q.line()<<"\n";
            if(a==V6){
                Audit basis,integer;
                for(int j=0;j<64;j++){
                    basis.audit(m,{0,1},false,j);
                    integer.audit(m,{0,1},true,j);
                }
                os<<"RAIL "<<task<<" "<<seed<<" v6 latticeBasis"<<integer.line()<<"\n";
                os<<"BASIS "<<task<<" "<<seed<<basis.line()<<" delta "<<basis.bound.upper()/8<<" actual "<<basis.inputError.frobenius()/8<<"\n";
            }
        }
        rows[i]=os.str();
        cerr<<timing[i];
    });
    for(int i=0;i<jobs;i++){cout<<rows[i];}
}
void regression(){
    using V=array<double,2>;
    for(double angle:{90.,45.,10.}){
        for(int rev=0;rev<2;rev++){
            double error[5]{},norm=0,interference=0,base=0;
            RNG gen{999};
            double rad=angle*acos(-1.)/180;
            V k[2]={{1,0},{angle==90?0:cos(rad),angle==90?1:sin(rad)}};
            if(rev)swap(k[0],k[1]);
            for(int trial=0;trial<4096;trial++){
                V A[2]={{gen.uni(),gen.uni()},{gen.uni(),gen.uni()}};
                auto apply=[&](V q){return V{dot(A[0],q,2),dot(A[1],q,2)};};
                V v[2]={apply(k[0]),apply(k[1])};
                V mat[2][2]{},lane[2]{};
                for(int i=0;i<2;i++)for(int j=0;j<2;j++){
                    // Static and adaptive scans are raw two-lane payload filters.
                    double r=exp(-1/(j?20.:1.25)),g=2*tanh(1.);
                    lane[0][j]=r*lane[0][j]+(1-r)*g*v[i][j];
                    double a=sig(2*k[i][j]);
                    lane[1][j]=a*lane[1][j]+(1-a)*g*v[i][j];
                    for(int c=0;c<2;c++){
                        double decay=c?1:Cap;
                        auto &s=mat[c][j];
                        double e=v[i][j]-decay*dot(s,k[i],2);
                        for(int b=0;b<2;b++)s[b]=decay*s[b]+e*k[i][b];
                    }
                }
                double theta=gen.uni()*acos(-1.);
                for(V q:{V{sqrt(.5),-sqrt(.5)},V{cos(theta),sin(theta)}}){
                    auto target=apply(q);
                    double p[]={dot(q,k[0],2)/sqrt(2.),dot(q,k[1],2)/sqrt(2.),0};
                    softmax(p,3);
                    for(int j=0;j<2;j++){
                        double y[]={lane[0][j],lane[1][j],dot(mat[0][j],q,2),dot(mat[1][j],q,2),
                                    p[0]*v[0][j]+p[1]*v[1][j]};
                        for(int b=0;b<5;b++)error[b]+=pow(y[b]-target[j],2);
                        norm+=target[j]*target[j];
                    }
                }
                for(int j=0;j<2;j++){
                    interference+=pow(dot(mat[0][j],k[0],2)-v[0][j],2);
                    base+=v[0][j]*v[0][j];
                }
            }
            cout<<"T6 "<<angle<<" "<<rev;
            for(double v:error)cout<<" "<<v/norm;
            cout<<" revisit "<<interference/base<<"\n";
            if(angle==90)check(abs(interference/base-pow(1-Cap,2))<1e-14,"cap penalty");
        }
    }
}
void operators(){
    for(double q:{0.,1.})for(int drop:{0,1}){
        double p[4]{},ds[4]{},dv[4]{};
        X query{};query[4]=q;
        for(int j=0;j<4;j++){
            X key{};key[j]=1;p[j]=dot(query,key);
        }
        softmax(p+drop,4-drop);
        for(int i=0;i<4;i++){ds[i]=-p[i]*((i==0)-p[0]);dv[i]=-p[i];}
        check(ds[0]==(drop?0:-3./16)&&ds[1]==(drop?0:1./16),"step one");
        cout<<"T0 orthogonalQ "<<q<<" omitted "<<drop<<" score "<<ds[0]<<" "<<ds[1]
            <<" dK "<<q*ds[0]<<" dV "<<dv[0]<<"\n";
    }
    for(int n:{2,3}){
        Vec p(n);softmax(p.data(),n);
        set<int> support={1,1,0};
        check(support.size()==2&&p[0]==1./n,"null mass");
        cout<<"T0 null+items "<<n<<" output "<<p[0]<<"\n";
    }
    // Controlled forced collisions, independent of the learned keys.
    for(int n:{15,16,17}){
        Ring r;r.put(0);
        for(int j=1;j<=n;j++)r.put(j);
        check(r.has(0)==(n<16),"FIFO cliff");
        cout<<"T1 hotWrites "<<n<<" retained "<<r.has(0)<<"\n";
    }
    for(int n:{2,16,17,128,1024})for(int gap:{0,512,8192,131072}){
        // Identity-address selector on independent values. Repeat with two
        // queries of each table on the tiny exhaustive case.
        int hits=0,total=0;
        for(int table=0;table<(n==2?4:1);table++){
            IDs x;
            for(int i=0;i<n;i++)x.insert(x.end(),{4+i,(i<2?(table>>i):i)&1});
            x.insert(x.end(),gap,3);
            vector<Slot> index;
            // Add all queries to one suffix. Distinct query IDs cannot interfere.
            for(int i=0;i<n;i++)x.push_back(i+4);
            index=routes(x,n+4,true);
            for(int i=0;i<n;i++){
                auto slot=index[x.size()-n+i];
                hits+=slot.i==2*i+1;total++;
            }
        }
        cout<<"T1 selector "<<n<<" gap "<<gap<<" hits "<<hits<<"/"<<total<<"\n";
    }
    for(int n:{0,2,3,4,15,16,17,64}){
        Vec p(n+1);softmax(p.data(),n+1);
        double count=1/p[0]-1;
        check(abs(count-n)<1e-12,"count reference");
        cout<<"T4 n "<<n<<" null "<<p[0]<<" count "<<count<<" fifoMiss "<<max(0,n-16)*p[0]<<"\n";
    }
    // Equal-key centroid exactness, heterogeneous-key error on a rare exception.
    for(double spread:{0.,3.}){
        double total=0;
        Bank sums{},means{}; Assign assignment{};array<double,R*H> w{};
        w[0]=1;w[H]=-1;
        for(int j=0;j<17;j++){
            Token z;z.k[0]=z.rk[0]=j?0:spread;z.x[0]=j==0;
            addOld(w.data(),z,assignment,sums,means);
        }
        double logits[R+1]{};
        for(int b=0;b<R;b++)logits[b]=log(means[b].m)+means[b].k[0];
        softmax(logits,R+1);
        for(int b=0;b<R;b++)total+=logits[b]*means[b].v[0];
        double exact=exp(spread)/(17+exp(spread));
        cout<<"OPT4 spread "<<spread<<" exact "<<exact<<" approx "<<total<<"\n";
        if(spread==0)check(abs(total-exact)<1e-15,"centroid mass");
    }
    regression();
    for(int lag:{1,3}){
        double maxDrift=0,prob=0;
        for(int offset:{0,7,63,512}){
            X k{1},q=phases[3+offset-lag].rotate(k);
            double p[]={8*dot(q,phases[offset].rotate(k)),8*dot(q,phases[offset+2].rotate(k)),0};
            softmax(p,3);double y=p[lag==3?0:1];
            if(offset)maxDrift=max(maxDrift,abs(y-prob));else prob=y;
            check(y>.99,"lag");
        }
        X same{1}; double noPos[]={8*dot(same,same),8*dot(same,same),0};
        softmax(noPos,3);
        check(noPos[0]==noPos[1],"symmetric occurrences");
        cout<<"T7 lag "<<lag<<" target "<<prob<<" shift "<<maxDrift<<" noposGap "<<noPos[0]-noPos[1]<<"\n";
    }
    for(bool full:{false,true}){
        array<double,256> w{};
        if(full){w[0]=1;w[H*4+1]=1;}else{w[0]=1;w[64]=1;}
        double err=0;
        for(int j=0;j<2;j++){
            X x{};x[j]=1;X y=project(w.data(),x,full);
            for(int i=0;i<2;i++)err+=pow(y[i*4]-(i==j),2);
        }
        check(err==(full?0:1),"slice");
        cout<<"T7 "<<(full?"dense":"Monarch")<<" error "<<sqrt(err)<<"\n";
    }
    // A binary64 nextafter witness. At the halfway case tie-to-even
    // restores 1, which crosses the strict >1 branch.
    double x=nextafter(1.,2.);
    auto branch=[](double z){return z>1?1.:-1.;};
    volatile double y=x+1.;
    double recovered=y-1.;
    U X0=U(llround(x*0x1p52)),one=U(1)<<52;
    auto jump=[&](U z){return z>one?one:U(0)-one;};
    U u=jump(X0),v=X0+one;
    v-=one;u-=jump(v);
    check(recovered==1&&u==0&&v==X0,"ULP");
    for(double original:{nextafter(1.,0.),1.,nextafter(1.,2.)}){
        U w=U(llround(original*0x1p53)),before=w;
        U inc=w>(U(1)<<53)?one:U(0)-one;
        U other=UINT64_MAX-7,after=other+inc;
        w+=one;w-=one;
        after-=w>(U(1)<<53)?one:U(0)-one;
        check(after==other&&w==before,"lattice boundary");
    }
    cout<<"T8 hard floatShift "<<branch(x)-branch(recovered)<<" latticeFlips "
        <<__builtin_popcountll(u| (v^X0))<<"\n";
    for(int a=0;a<Arms;a++){
        Model m(Arm(a),Vocab,401);
        RNG rnd{44};
        IDs x=generate(rnd,1).x;vector<Vec> p,q;
        m.run(x,IDs(x.size(),1),false,nullptr,false,&p);
        for(int i=64;i<int(x.size());i++)x[i]=(x[i]+7)%Vocab;
        m.run(x,IDs(x.size(),0),false,nullptr,false,&q);
        for(int i=0;i<64;i++)check(!memcmp(p[i].data(),q[i].data(),Vocab*8),"future leak");
    }
    cout<<"T8 prefixAllArms 64 unchanged\n";
}
int main(int argc,char **argv){
    cout<<setprecision(13);
    string cmd=argc>=2?argv[1]:"";
    if(cmd=="audit")operators();
    else if(cmd=="fd"){
        if(argc==3){
            int i=stoi(argv[2]);check(i>=0&&i<Arms,"arm");fd(Arm(i));
        }else for(int i=0;i<Arms;i++)fd(Arm(i));
    }else if(cmd=="corpus")corpus(true);
    else if(cmd=="pilot")cout<<plan(corpus(false));
    else if(cmd=="confirm"&&argc==3)confirm(corpus(false),argv[2]);
    else {cerr<<"audit | fd [arm-number] | corpus | pilot | confirm PLAN\n";return 1;}
}
