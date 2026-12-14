"""Random 2-D tile kernels (staged blocks, dot, row reductions) for the differential fuzzer: gen_blocks.py <seed> <count>
<out.inc>. Built with fuzz_blocks.cpp.
"""
import gen, random, sys
from gen import V, K, R, UMAX, OPS
CFG=[(32,32,32,128),(64,32,16,256),(32,16,16,128),(64,16,16,256),(32,32,16,32),(64,64,16,256),(16,32,32,128),(32,64,16,128),(32,16,32,256),(32,32,8,64),(64,64,16,128)]
class K2(K):
    def __init__(s, idx):
        s.idx=idx; s.lines=[]; s.n=0; s.ind='    '; s.R,s.C,s.Kk,s.T=R.choice(CFG); r,c=s.R,s.C; s.N=r*c
        s.vars=[V('p.sn','i',0,-9,9),V('p.su','u',0,0,11),V('p.sf','f',0,-4,4,1),V('pr','u',0,0,1),V('pc','u',0,0,1)]
        s.pure = R.random()<.25   # no elementwise 2-D math: the fragment layout all the way
        s.ntr=0
    def opA(s,r,k,row,kk):   # an operand r x k: element (i,j) from p.a at [row+i, kk+j]
        ci=lambda e: e[:-1] if e[:-1].isdigit() else f'cast<int>({e})'  # cast<int> takes traced values, not literals
        f=R.choice(['p','p','t','b','bt','s','st','h'])
        buf=R.choice(['p.a','p.b'])
        if f=='p': return f't.template load_block<{r}, {k}>({buf}, {row}, {kk}, p.ld)'
        if f=='t': return f't.template load_block_transposed<{r}, {k}>({buf}, {kk}, {row}, p.ld)'
        lo=R.choice(['0','p.sn','3']); hi=R.choice(['p.ld - 100','40','p.ld'])
        o=R.choice(['0','3','9'])
        if f=='b': return f't.template load_block<{r}, {k}>({buf}, {ci(row)} - {o}, {ci(kk)} - 2, p.ld, bd<T>({lo if lo!="p.sn" else "plmax(p.sn, 0)"}, {hi}), bd<T>(0, {hi}), {R.choice(["0.0f","2.0f"])})'
        if f=='bt': return f't.template load_block_transposed<{r}, {k}>({buf}, {ci(kk)} - {o}, {ci(row)} - 2, p.ld, bd<T>({lo if lo!="p.sn" else "plmax(p.sn, 0)"}, {hi}), bd<T>(1, {hi}), {R.choice(["0.0f","2.0f"])})'
        e=R.choice([f'({buf}, ({row} + x) * cast<unsigned>(p.ld) + {kk} + y)',f'({buf}, ({row} + x) * 256u + ({kk} + (y ^ 1u)))'])
        post=R.choice(['','* 2.0f',' + cast<float>((x + y) & 3u)',' * cast<float>(p.su & 1)'])
        q=R.choice([f't.load{e}{post}',f'cast<float>((cast<int>(t.load(p.w, (({row} + x) * 256u + {kk} + y) / 2u)) >> cast<int>(((y & 1u) * 4u))) & 15) - 8.0f',f'where(x < y, t.load{e}, 1.0f)'])
        fn='stage' if f!='st' else 'stage_transposed'
        a1,a2=('auto x','auto y') if f!='st' else ('auto y','auto x')
        return f't.template {fn}<{r}, {k}>([&]({a1}, {a2}) {{ return {q}; }})'
    def dotloop(s):
        r,c,k=s.R,s.C,s.Kk; s.n+=1; q=s.n
        init=R.choice(['0.0f','1.0f','p.sf']); a=s.opA(r,k,'row',f'k{q}'); b=s.opA(k,c,f'k{q}','col')
        lo,hi=R.choice([('0u','p.kn'),('0u','p.kn'),('0',f'{k}'),(f'{k}u','p.kn')])
        if R.random()<.2 and not s.pure:  # no loop
            s.lines.append(f'    auto k{q} = pr * {k}u;'); e=f'dot({a}, {b}, t.template full<float, {r}, {c}>({init}))'; tr=1
            return s.let(e,'f',2,-60*k-4,60*k+4,4)
        a=a.replace(f'k{q}',f'cast<unsigned>(k{q})') if lo=='0' else a; b=b.replace(f'k{q}',f'cast<unsigned>(k{q})') if lo=='0' else b
        return s.let(f't.for_range({lo}, {hi}, {k}, t.template full<float, {r}, {c}>({init}), [&](auto k{q}, auto acc) {{\n        return dot({a}, {b}, acc); }})','f',2,-400*2*k-4,400*2*k+4,4)
    def step2(s):
        r,c=s.R,s.C
        op=R.choice(['row_sum','row_max','gather','scale','row','col','dot2','mask','k','k','k','k','k','k','k','k'])
        if op in('row_sum','row_max'):
            a=s.pick('f',litp=0,f=lambda v:v.tile==2)
            if not a: return
            m=c if op=='row_sum' else 1
            if max(abs(a.lo),abs(a.hi))*m*2**a.g>2**23: return
            return s.let(f'{op}({a.e})','f',1,min(a.lo*m,a.lo),max(a.hi*m,a.hi),a.g)
        if op=='gather': return s.let(f't.load(p.v, {R.choice(["col","row"])} + t.template col_index<{r}, {c}>())','f',2,-16,16,2)
        if op=='scale': return s.let(f't.load(p.v, row + t.template row_index<{r}, 1>())','f',1,-16,16,2)
        if op=='row': return s.let(f't.template row_index<{r}, {c}>() + 0u','u',2,0,r-1)
        if op=='col': return s.let(f't.template col_index<{r}, {c}>() * 1u','u',2,0,c-1)
        if op=='mask': return s.let(R.choice([f't.template col_index<{r}, {c}>() <= t.template row_index<{r}, {c}>()',f'(col + t.template col_index<{r}, {c}>()) < p.su']),'b',2,0,1)
        if op=='dot2':
            if s.ntr or c>32: return
            a=s.pick('f',litp=0,f=lambda v:v.tile==2 and max(abs(v.lo),abs(v.hi))*2**v.g<=2**11)
            if not a: return
            s.ntr=1; b=s.opA(c,c,'col','row') if R.random()<.5 else s.opA(c,c,'8u','col')
            m=max(abs(a.lo),abs(a.hi))*16*c+1
            if m*2**(a.g+2)>2**23: return
            return s.let(f'dot({a.e}, {b}, t.template full<float, {r}, {c}>(0.5f))','f',2,-m,m,a.g+2)
        s.step()
    def step(s,loop=False):
        # 2-D kernels take only gen's elementwise ops: draw until the op isn't a reduction, a tile op or a narrow load,
        # then let gen draw the same op again.
        while True:
            st=R.getstate(); op=R.choice(OPS)
            if op not in('red','tile','narrow'): R.setstate(st); return K.step(s)
    def code(s):
        s.dotloop()
        if not s.pure:
            for _ in range(R.randint(4,14)): s.step2()
            if R.random()<.4: s.dotloop()
            for _ in range(R.randint(0,4)): s.step2()
        c=[v for v in s.vars if v.tile and v.t in 'iufb' and v.e[0]=='v']
        c=[v for v in c if v.tile==2 and v.t!='b'][-2:]+[v for v in c if v.tile==1 and v.t!='b'][-1:]+[v for v in c if v.t=='b' and v.tile][-1:]
        if s.pure: c=[v for v in s.vars if v.t=='f' and v.tile==2]
        o=[]
        for j in range(3):
            v=c[j%len(c)]; e=v.e
            if v.t=='b': e=f'where({e}, 5.0f, 1.0f)'
            elif v.t=='u': e=f'cast<float>({e} & 0xfffffu)' 
            elif v.t=='i': e=f'cast<float>({e} & 0xfffff)'
            if v.tile==1: e=f'{e} + cast<float>(t.template col_index<{s.R}, {s.C}>())'
            o.append(f'    t.store_block(p.c{j}, row, col, p.ld, {e});')
            if s.pure and j==0 and len(c)==1: o=o[:1]; break
        body='\n'.join(s.lines+o)
        return f'''template <class T, class P> constexpr void body{s.idx}(T& t, const P& p) {{
    constexpr int kMin = std::numeric_limits<int>::min();
    auto pc = t.program_id(0); auto pr = t.program_id(1); auto col = pc * {s.C}u; auto row = pr * {s.R}u;
{body}
}}
constexpr void fz{s.idx}(plgpu::program<{s.T}>& t, const Args& p) {{ body{s.idx}(t, p); }}
template <class Dev> void run{s.idx}(Run<Dev>& r) {{ r.template go<fz{s.idx}, {s.R}, {s.C}, {s.Kk}>([](auto& t, const auto& p) {{ body{s.idx}(t, p); }}); }}
'''
if __name__=='__main__':
    n=int(sys.argv[2])
    ks=[K2(i).code() for i in range(n)]
    open(sys.argv[3],'w').write(''.join(ks)+'template <class Dev> void run_all(Run<Dev>& r) {\n'+''.join(f'    run{i}(r);\n' for i in range(n))+'}\n')
