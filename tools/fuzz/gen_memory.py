"""Random kernels over memory features for the differential fuzzer: global and threadgroup atomics, shared arrays, bf16
and half buffers, and elementwise (ctx) kernels. gen_memory.py <seed> <count> <out.inc>; FUZZ_HALF=1 adds half buffers
(build fuzz.cpp with -DFUZZ_HALF: Metal, OpenCL and CUDA only).
"""
import gen, sys, os
from gen import V, K, R, UMAX, IMAX, IMIN, FX
HALF=os.environ.get('FUZZ_HALF')=='1'
class K3(K):
    def __init__(s, idx):
        s.ctx=R.random()<.35
        if not s.ctx:
            super().__init__(idx); s.ar,s.base='ar','base + ar'
            s.M=R.choice([16,64,100,256]); s.lines+=[f'    auto h1 = t.template shared<int, {s.M}>();',f'    auto h2 = t.template shared<unsigned, {s.M}>();']
        else:
            s.idx=idx; s.lines=[]; s.n=0; s.ind='    '; s.T,s.Vw,s.N=0,1,1024; s.ar=s.base='gid'; s.sorts=9
            s.vars=[V('p.sn','i',False,-9,9),V('p.su','u',False,0,11),V('p.sf','f',False,-4,4,1),V('gid','u',False,0,1023)]
            for e,t,lo,hi,g in (('t.load(p.a, gid)','i',-1000,1000,0),('t.load(p.b, gid)','u',0,UMAX,0),('t.load(p.c, gid)','f',-16,16,2),('cast<int>(t.load(p.q, gid))','i',-128,127,0),('cast<int>(t.load(p.w, gid + 1u))','i',0,255,0),('t.load(p.b, gid + 5u, gid < p.lim, 7u)','u',0,UMAX,0),('t.load(p.a, gid * 2u, gid < 500u, -3)','i',-1000,1000,0)): s.let(e,t,False,lo,hi,g)
        t=not s.ctx
        s.let(f'cast<float>(t.load(p.bx, {s.base}))','f',t,-32,32,1)
        if HALF: s.let(f'cast<float>(t.load(p.hx, {s.base}))','f',t,-64,64,2)
        s.k3=0
    def narrow(s):
        if not s.ctx: return super().narrow()
        e,lo,hi=R.choice([('cast<int>(t.load(p.q, gid ^ 3u))',-128,127),('cast<int>(t.load(p.w, (gid * 5u) & 1023u))',0,255),('cast<int>(t.load(p.q, gid + 1u, gid < p.lim, -5))',-128,127)])
        return s.let(e,'i',False,lo,hi)
    def ix(s,m):
        a=s.pick('iu',litp=0,f=lambda v:not v.masked and (v.tile or R.random()<.3 or s.ctx))
        if not a: return None
        return V(f'(cast<unsigned>({a.e}) % {m}u)' if R.random()<.7 or m&(m-1) else f'(cast<unsigned>({a.e}) & {m-1}u)','u',a.tile,0,m-1)
    def mask(s,tile): return s.pick('b',litp=0,f=lambda v:v.tile<=tile)
    def step(s,loop=False):
        x=R.random()
        if x>.3: return super().step(loop)
        op=R.choice((['gadd']*3 if s.ctx else ['sadd']*5+['sload']*4+['gadd']*3)+(['half']*3+['hload'] if HALF else []))
        if op=='half':
            a=s.pick('f',litp=0,f=lambda v:max(abs(v.lo),abs(v.hi))<=60000)
            return a and s.let(f'rh({a.e})','f',a.tile,a.lo*1.01-1,a.hi*1.01+1,a.g,a.masked)
        if op=='hload': return s.let(f'cast<float>(t.load(p.hx, {s.base} + 3u, {s.ar} < p.lim, 1.5f))','f',not s.ctx,-64,64,2,None if s.ctx else ('x',))
        if op=='sload':
            h,t=R.choice([('h1','i'),('h2','u')]); i=s.ix(s.M)
            if not i: return
            if R.random()<.3:
                m=s.mask(True)
                if m: return s.let(f't.load({h}, {i.e}, {m.e}, {"-1" if t=="i" else "9u"})',t,i.tile or m.tile,*((0,UMAX) if t=='u' else (IMIN,IMAX)),0,('x',) if m.tile else None)
            return s.let(f't.load({h}, {i.e})',t,i.tile,*((0,UMAX) if t=='u' else (IMIN,IMAX)))
        if op=='sadd': b,t=R.choice([('h1','i'),('h2','u')]); i=s.ix(s.M)
        else:
            b,t=R.choice([('p.gi','i'),('p.gu','u'),('p.gf','f')]); i=s.ix(64)
            if loop and t=='f': return
        if not i: return
        v=s.pick(t,litp=.2,f=lambda v:not v.masked and v.tile<=i.tile and (t!='f' or max(abs(v.lo),abs(v.hi))*2**v.g<=512))
        if not v: return
        if t=='f':
            if s.k3>=2: return
            s.k3+=1
        m=s.mask(i.tile) if R.random()<.4 else None
        s.lines.append(f'{s.ind}t.atomic_add({b}, {i.e}, {v.e}{", "+m.e if m else ""});')
    def code(s):
        if not s.ctx:
            c=super().code()
            if HALF:
                f=[v for v in s.vars if v.t=='f' and max(abs(v.lo),abs(v.hi))<=60000][-1]
                e=f.e if f.tile else f't.template full<{s.N}>({f.e} * 1.0f)'
                c=c.replace('\n}\nconstexpr void fz',f'\n    t.store(p.hy, base + ar, tohalf({e}));\n}}\nconstexpr void fz',1)
            c=c.replace(f', {s.N}>([](auto& t',f', {s.N}, 4>([](auto& t')
            return c
        n=R.randint(8,22); at=R.randint(3,n-1) if R.random()<.6 else -1
        for i in range(n): s.loop() if i==at else s.step()
        o=[]
        for t,buf in (('i','yi'),('u','yu'),('f','yf')):
            for j,v in enumerate([v for v in s.vars if v.t==t][-3:]):
                e=v.e if not v.e.startswith('p.') else f'cast<{dict(i="int",u="unsigned",f="float")[t]}>({v.e})'
                o.append(f'    t.store(p.{buf}, gid * 3u + {j}u, {e}{R.choice(["","",", gid < p.lim"])});')
        b=[v for v in s.vars if v.t=='b'][-3:]
        bits=' + '.join(f'where({v.e}, {2**(3*j+2)}, {2**(3*j)})' for j,v in enumerate(b))
        if bits: o.append(f'    t.store(p.ym, gid, {bits});')
        if HALF:
            f=[v for v in s.vars if v.t=='f' and max(abs(v.lo),abs(v.hi))<=60000][-1]; o.append(f'    t.store(p.hy, gid, tohalf({f.e} * 1.0f));')
        nl='\n'
        return f'''template <class T, class P> constexpr void body{s.idx}(T& t, const P& p) {{
    constexpr int kMin = std::numeric_limits<int>::min();
    auto gid = t.global_id();
{nl.join(s.lines+o)}
}}
constexpr void fz{s.idx}(plgpu::ctx& t, const Args& p) {{ body{s.idx}(t, p); }}
template <class Dev> void run{s.idx}(Run<Dev>& r) {{ r.template go<fz{s.idx}, 1, 1024>([](auto& t, const auto& p) {{ body{s.idx}(t, p); }}); }}
'''
n=int(sys.argv[2]); ks=[K3(i).code() for i in range(n)]
open(sys.argv[3],'w').write(''.join(ks)+'template <class Dev> void run_all(Run<Dev>& r) {\n'+''.join(f'    run{i}(r);\n' for i in range(n))+'}\n')
