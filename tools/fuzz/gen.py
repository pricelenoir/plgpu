"""Random 1-D tile kernels for the differential fuzzer: gen.py <seed> <count> <out.inc>.

Each kernel is one templated body that runs twice: traced by plgpu (on every backend) and on host.hpp's plain vectors.
Values stay exact (small integers, dyadic floats; ranges are tracked so nothing overflows or rounds), so results must be
equal bit for bit. gen_blocks.py and gen_memory.py extend the classes here.
"""
import random, sys
seed, count, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
R = random.Random(seed)
IMIN, IMAX, UMAX = -2**31, 2**31-1, 2**32-1
FX = 2**22  # ints converted to float stay below this, so they convert exactly
OPS = ['arith']*8+['bit']*3+['shift']*2+['cmp']*4+['mask']*2+['where']*3+['cast']*3+['neg','minmax','minmax','divmod','divmod','red','red','red','tile','tile','narrow']
class V:
    def __init__(s, e, t, tile, lo, hi, g=0, masked=None, const=False): s.e, s.t, s.tile, s.lo, s.hi, s.g, s.masked, s.const = e, t, tile, lo, hi, g, masked, const
def lit(t):
    if t == 'i':
        v = R.choice([0,1,2,3,5,7,8,-1,-2,-7,16,100,255,-100,1000,IMAX,IMIN] if R.random() < .8 else [R.randint(-5000,5000)])
        return V(f'({v})' if v != IMIN else 'kMin', 'i', False, v, v, const=True)
    if t == 'u':
        v = R.choice([0,1,2,3,7,8,16,31,255,1000,65535,UMAX,2**31]); return V(f'{v}u', 'u', False, v, v, const=True)
    v = R.randint(-64, 64)/4; return V(f'({v}f)', 'f', False, v, v, 2, const=True)
def rng(t, lo, hi):  # fits type?
    return {'i': IMIN <= lo and hi <= IMAX, 'u': 0 <= lo and hi <= UMAX}[t]
class K:
    def __init__(s, idx):
        s.idx = idx; s.lines = []; s.n = 0; s.ind = '    '
        s.T, s.Vw, s.N = R.choice([(32,1,32),(32,1,64),(32,4,128),(32,8,256),(64,1,64),(64,4,256),(128,1,128),(128,4,512),(256,1,256)])
        N = s.N
        s.vars = [V('p.sn','i',False,-9,9), V('p.su','u',False,0,11), V('p.sf','f',False,-4,4,1), V('pid','u',False,0,3), V('ar','u',True,0,N-1)]
        ld = lambda e,t,lo,hi,g=0: s.let(e,t,True,lo,hi,g)
        ld('t.load(p.a, base + ar)','i',-1000,1000); ld('t.load(p.b, base + ar)','u',0,UMAX); ld('t.load(p.c, base + ar)','f',-16,16,2)
        ld(R.choice(['cast<int>(t.load(p.q, base + ar))','t.load(p.q, base + ar) + 0','t.load(p.q, base + ar) * 1']),'i',-128,127)
        ld(R.choice(['cast<int>(t.load(p.w, base + ar))','t.load(p.w, base + ar) - 0']),'i',0,255)
        ld('t.load(p.b, base + ar, ar < p.lim, 7u)','u',0,UMAX); s.vars[-1].masked=('0',)
        ld('t.load(p.a, base + ar, ar >= p.lim, 3)','i',-1000,1000); s.vars[-1].masked=('1',)
        s.vars.append(V('t.load(p.a, pid + 1)','i',False,-1000,1000))
    def let(s, e, t, tile, lo, hi, g=0, masked=None):
        s.n += 1; nm = f'v{s.n}'
        s.lines.append(f'{s.ind}auto {nm} = {e};')
        v = V(nm, t, tile, lo, hi, g, masked); s.vars.append(v); return v
    def pick(s, ts, f=lambda v: True, litp=.2):
        if R.random() < litp:
            v = lit(R.choice(ts))
            if f(v): return v
        c = [v for v in s.vars if v.t in ts and f(v)]
        return R.choice(c[-12:] if R.random() < .6 and c[-12:] else c) if c else None
    def shrink(s, v):
        if v.t == 'i':
            m = R.choice([7, 100, 1023, 5000]); e = R.choice([f'{v.e} % {m}', f'({v.e} & {m})'])
            return s.let(e, 'i', v.tile, 0 if '&' in e else -m, m, 0, v.masked)
        if v.t == 'u':
            m = R.choice([7, 255, 1023]); return s.let(R.choice([f'{v.e} & {m}u', f'{v.e} % {m+1}u', f'({v.e} >> 22) & {m}']), 'u', v.tile, 0, m, 0, v.masked)
        return s.let(f'plmax(plmin({v.e}, 32.0f), (-32.0f))', 'f', v.tile, -32, 32, v.g, v.masked)
    def step(s, loop=False):
        op = R.choice(OPS)
        mk = lambda a,b=None: (a.masked or (b.masked if b else None))
        if op in ('arith','minmax'):
            a = s.pick('iuf'); b = s.pick('iuf')
            if not a or not b or (a.const and b.const): return
            t = 'f' if 'f' in (a.t,b.t) else 'u' if 'u' in (a.t,b.t) else 'i'
            if t == 'f' and any(v.t != 'f' and max(abs(v.lo),abs(v.hi)) > FX for v in (a,b)): return
            c = []
            for v in (a,b): c.append((0,UMAX) if t == 'u' and v.lo < 0 else (v.lo,v.hi))
            (al,ah),(bl,bh) = c; g = max(a.g,b.g)
            if op == 'minmax':
                f = R.choice(['plmax','plmin']); F = max if f == 'plmax' else min
                if t=='f' and max(map(abs,(al,ah,bl,bh)))*2**g > 2**24: return
                return s.let(f'{f}({a.e}, {b.e})', t, max(a.tile,b.tile), F(al,bl), F(ah,bh), g if t=='f' else 0, mk(a,b))
            o = R.choice('+-*')
            lo,hi = {'+':(al+bl,ah+bh),'-':(al-bh,ah-bl),'*':(min(al*bl,al*bh,ah*bl,ah*bh),max(al*bl,al*bh,ah*bl,ah*bh))}[o]
            if t == 'f':
                if o == '*': g = a.g+b.g
                if max(abs(lo),abs(hi))*2**g > 2**23: return
            elif t == 'u':
                if not rng('u',lo,hi): lo,hi = 0,UMAX
            elif not rng('i',lo,hi): return s.shrink(R.choice([v for v in (a,b) if not v.const])) and None
            return s.let(f'{a.e} {o} {b.e}', t, max(a.tile,b.tile), lo, hi, g if t=='f' else 0, mk(a,b))
        if op == 'divmod':
            a = s.pick('iu'); b = s.pick('iu')
            if not a or not b: return
            if b.lo <= 0 <= b.hi or (b.t=='i' and b.lo<0 and a.lo==IMIN):
                if b.const: return
                b = V(f'(({b.e} & 15) + {R.choice([1,3])})', b.t, b.tile, 1, 18, 0, b.masked)
            if a.const and (b.const or not 0 <= a.lo <= IMAX): return  # Apple miscompiles huge constant dividends
            t = 'u' if 'u' in (a.t,b.t) else 'i'
            if a.lo == IMIN and t=='i': return
            o = R.choice('/%'); m = max(abs(a.lo),abs(a.hi)); d = max(abs(b.lo),abs(b.hi))
            if t == 'u': lo,hi = 0,UMAX
            else:
                q = m if o=='/' else min(m,d); lo,hi = -q,q
            return s.let(f'{a.e} {o} {b.e}', t, max(a.tile,b.tile), lo, hi, 0, mk(a,b))
        if op == 'bit':
            a = s.pick('iu'); b = s.pick('iu')
            if not a or not b or (a.const and b.const): return
            t = 'u' if 'u' in (a.t,b.t) else 'i'; o = R.choice('&|^')
            return s.let(f'({a.e} {o} {b.e})', t, max(a.tile,b.tile), *((0,UMAX) if t=='u' else (IMIN,IMAX)), 0, mk(a,b))
        if op == 'shift':
            a = s.pick('iu',litp=0); b = s.pick('iu')
            if not a or not b: return
            if b.const: b = V(R.choice(['3','1u','0','31u','7']),'i',False,0,0)
            else: b = V(f'({b.e} & {R.choice([7,31])})', b.t, b.tile, 0, 31, 0, b.masked)
            o = R.choice(['<<','>>'])
            if o=='<<' and a.t=='i': a = V(f'cast<unsigned>({a.e})','u',a.tile,0,UMAX,0,a.masked)
            return s.let(f'{a.e} {o} {b.e}', a.t, max(a.tile,b.tile), *((0,UMAX) if a.t=='u' else (min(a.lo,0),max(a.hi,0))), 0, mk(a,b))
        if op == 'cmp':
            a = s.pick('iuf',litp=0); b = s.pick('iuf',litp=.5)
            if not a or not b or a.e == b.e: return
            if 'f' in (a.t,b.t) and any(v.t != 'f' and max(abs(v.lo),abs(v.hi)) > FX for v in (a,b)): return
            if R.random()<.3 and b.t!='f' and a.t!='f':
                c = s.pick('iu',litp=.5); x = [f'{a.e} >= {b.e}', f'{a.e} < {c.e}']; 
                if R.random()<.5: x.reverse()
                return s.let(f'({x[0]}) & ({x[1]})','b',max(a.tile,b.tile,c.tile),0,1)
            x,y=(a,b) if R.random()<.6 else (b,a)
            return s.let(f'{x.e} {R.choice(["<","<=",">",">=","==","!="])} {y.e}','b',max(a.tile,b.tile),0,1)
        if op == 'mask':
            a = s.pick('b',litp=0); b = s.pick('b',litp=0)
            if not a: return
            if R.random()<.25: return s.let(f'!{a.e}','b',a.tile,0,1)
            return s.let(R.choice([f'({a.e} & {b.e})',f'({a.e} | {b.e})',f'({a.e} ^ {b.e})',f'(!{a.e} | {b.e})']),'b',max(a.tile,b.tile),0,1)
        if op == 'where':
            m = s.pick('b',litp=0); a = s.pick('iuf'); b = s.pick('iuf')
            if not m or not a or not b: return
            t = 'f' if 'f' in (a.t,b.t) else 'u' if 'u' in (a.t,b.t) else 'i'
            if t == 'f' and any(v.t != 'f' and max(abs(v.lo),abs(v.hi)) > FX for v in (a,b)): return
            lo,hi = min(a.lo,b.lo),max(a.hi,b.hi)
            if t=='u' and lo<0: lo,hi=0,UMAX
            return s.let(f'where({m.e}, {a.e}, {b.e})', t, max(m.tile,a.tile,b.tile), lo, hi, max(a.g,b.g) if t=='f' else 0, mk(a,b))
        if op == 'cast':
            a = s.pick('iuf',litp=0); t = R.choice('iuf')
            if not a: return
            if t=='f' and a.t!='f' and max(abs(a.lo),abs(a.hi))>FX: return
            if t=='u' and a.t=='f' and a.lo<0: return
            lo,hi = a.lo,a.hi
            if t!='f' and a.t=='f': lo,hi=int(lo),int(hi)
            if t=='u' and lo<0: lo,hi=0,UMAX
            if t=='i' and hi>IMAX: lo,hi=IMIN,IMAX
            return s.let(f'cast<{dict(i="int",u="unsigned",f="float")[t]}>({a.e})',t,a.tile,lo,hi,a.g if t=='f' else 0,a.masked)
        if op == 'neg':
            a = s.pick('if',litp=0,f=lambda v:v.lo>IMIN)
            return a and s.let(f'-{a.e}' if R.random()<.5 else f'0 - (-{a.e})' if a.t=='i' else f'-(-{a.e})',a.t,a.tile,-max(abs(a.lo),abs(a.hi)),max(abs(a.lo),abs(a.hi)),a.g,a.masked)
        if op == 'narrow':
            return s.narrow()
        if op == 'red':
            a = s.pick('iuf',litp=0,f=lambda v:v.tile)
            if not a: return
            e = a.e
            f = R.choice(['sum','sum','plmax1','plmin1','argmax','elem'])
            if a.masked: return  # plgpu rejects reductions over masked-off lanes
            N=s.N
            if f=='sum':
                if a.t=='u': return s.let(f'sum({e})','u',False,0,UMAX)
                m=max(abs(a.lo),abs(a.hi))*N
                if a.t=='i' and m>IMAX or a.t=='f' and m*2**a.g>2**23: return
                return s.let(f'sum({e})',a.t,False,-m,m,a.g)
            if f=='elem': return s.let(f'{e}[{R.choice([0,1,N//2,N-1])}]',a.t,False,a.lo,a.hi,a.g)
            if f=='argmax':
                s.n+=1; k=s.n; s.lines.append(f'{s.ind}auto [b{k}, i{k}] = argmax({e});')
                s.vars.append(V(f'b{k}',a.t,False,a.lo,a.hi,a.g)); s.vars.append(V(f'i{k}','u',False,0,N-1)); return
            return s.let(f'{f}({e})',a.t,False,a.lo,a.hi,a.g)
        if op == 'tile':
            a = s.pick('iuf',litp=0,f=lambda v:v.tile and not v.masked and v.e!='ar')
            if not a: return
            f=R.choice(['cumsum','sort','sortd','kv','perm','full']); N=s.N
            if f=='cumsum':
                if a.t=='u': return s.let(f'cumsum({a.e})','u',True,0,UMAX)
                m=max(abs(a.lo),abs(a.hi))*N
                if a.t=='i' and m>IMAX or a.t=='f' and m*2**a.g>2**23: return
                return s.let(f'cumsum({a.e})',a.t,True,-m,m,a.g)
            if f=='full':
                b=s.pick('iuf',f=lambda v:not v.tile,litp=.1); return s.let(f't.template full<{N}>({b.e})',b.t,True,b.lo,b.hi,b.g)
            if getattr(s,'sorts',0)>=2 or N>256: return
            s.sorts=getattr(s,'sorts',0)+1
            if f=='perm':
                b=s.pick('iu',litp=0,f=lambda v:v.tile and not v.masked)
                return b and s.let(f'permute({a.e}, {b.e})',a.t,True,a.lo,a.hi,a.g)
            if a.t=='f': a=V(f'({a.e} + 0.0f)','f',True,a.lo,a.hi,a.g)
            if f=='kv':
                b=s.pick('iuf',litp=0,f=lambda v:v.tile and not v.masked)
                if a.t=='f' or not b: return
                s.n+=1;k=s.n; s.lines.append(f'{s.ind}auto [k{k}, w{k}] = sort_by_key({a.e}, {b.e}{R.choice(["",", descending"])});')
                s.vars.append(V(f'k{k}',a.t,True,a.lo,a.hi,a.g)); s.vars.append(V(f'w{k}',b.t,True,b.lo,b.hi,b.g)); return
            return s.let(f'sort({a.e}{", descending" if f=="sortd" else ""})',a.t,True,a.lo,a.hi,a.g)
    def narrow(s):
        e,lo,hi,tile=R.choice([('cast<int>(t.load(p.q, base + (ar ^ 3u)))',-128,127,True),(f'cast<int>(t.load(p.w, base + ((ar * 5u) & {s.N-1}u)))',0,255,True),('cast<int>(t.load(p.w, pid * 3u + 1u))',0,255,False),('cast<int>(t.load(p.q, base + ar + 1u, ar < p.lim, -5))',-128,127,True)])
        return s.let(e,'i',tile,lo,hi,0,('x',) if 'lim' in e else None)
    def loop(s):
        a=s.pick('iu',litp=0,f=lambda v:not v.masked); b=s.pick('iu',litp=0,f=lambda v:not v.masked)
        if a.t=='i': a=s.let(f'{a.e} % 1000','i',a.tile,-999,999)
        if b.t=='i': b=s.let(f'{b.e} % 1000','i',b.tile,-999,999)
        s.n+=1;k=s.n; lo,hi,st=R.choice([('0','3','1'),('0','p.su','1'),('p.sn','5','2'),('1u','p.su','3'),('0','p.sn','1')])
        s.lines.append(f'{s.ind}auto [c{k}, d{k}] = t.for_range({lo}, {hi}, {st}, std::tuple{{{a.e}, {b.e}}}, [&](auto q{k}, auto x{k}, auto y{k}) {{')
        save,ind,srt=list(s.vars),s.ind,getattr(s,'sorts',0); s.ind+='    '; s.sorts=9
        s.vars=[v for v in s.vars if not v.masked]
        tu=lambda t:(0,UMAX) if t=='u' else (-999,999)
        s.vars+=[V(f'q{k}','u' if 'u' in lo+hi else 'i',False,0 if 'u' in lo+hi else -9,11),V(f'x{k}',a.t,a.tile,*tu(a.t)),V(f'y{k}',b.t,b.tile,*tu(b.t))]
        for _ in range(R.randint(2,7)): s.step(True)
        res=[]
        for c,nm in ((a,f'x{k}'),(b,f'y{k}')):
            o=s.pick(c.t,litp=0,f=lambda v:v.tile<=c.tile and not v.masked)
            if R.random()<.15 and a.t==b.t and a.tile==b.tile: res.append(f'y{k}' if nm[0]=='x' else f'x{k}')
            elif c.t=='u' and not c.tile and R.random()<.7 and (tile:=s.pick('u',litp=0,f=lambda v:v.tile and not v.masked)):
                res.append(f'{nm} + sum({tile.e})')  # the form the emitters sum once, after the loop
            elif c.t=='u': res.append(f'{nm} + {o.e}')
            else: res.append(f'({nm} - {o.e} % 1000) % 1000')
        s.lines.append(f'{s.ind}return std::tuple{{{res[0]}, {res[1]}}};'); s.ind=ind; s.lines.append(f'{ind}}});')
        s.vars=save+[V(f'c{k}',a.t,a.tile,*tu(a.t)),V(f'd{k}',b.t,b.tile,*tu(b.t))]; s.sorts=srt
    def code(s):
        n=R.randint(8,22); at=R.randint(3,n-1) if R.random()<.6 else -1
        for i in range(n):
            if i==at: s.loop()
            else: s.step()
        o=[]
        for t,buf in (('i','yi'),('u','yu'),('f','yf')):
            c=[v for v in s.vars if v.t==t][-3:]
            for j,v in enumerate(c):
                e=v.e if not v.e.startswith('p.') else f'cast<{dict(i="int",u="unsigned",f="float")[t]}>({v.e})'
                off=f'(pid * 3u + {j}u) * {s.N}u + ar'
                m=R.choice(['','',f', ar < p.lim'])
                if not v.tile: e=f't.template full<{s.N}>({e})'
                o.append(f'    t.store(p.{buf}, {off}, {e}{m});')
        b=[v for v in s.vars if v.t=='b'][-3:]
        body='\n'.join(s.lines+o)
        bits=' + '.join(f'where({v.e}, {2**(3*j+2)}, {2**(3*j)})' for j,v in enumerate(b))
        if bits: body+=f'\n    t.store(p.ym, pid * {s.N}u + ar, {bits if any(v.tile for v in b) else f"t.template full<{s.N}>({bits})"});'
        return f'''template <class T, class P> constexpr void body{s.idx}(T& t, const P& p) {{
    constexpr int kMin = std::numeric_limits<int>::min();
    auto ar = t.template arange<{s.N}>(); auto pid = t.program_id(); auto base = pid * {s.N}u;
{body}
}}
constexpr void fz{s.idx}(plgpu::program<{s.T}, {s.Vw}>& t, const Args& p) {{ body{s.idx}(t, p); }}
template <class Dev> void run{s.idx}(Run<Dev>& r) {{ r.template go<fz{s.idx}, {s.N}>([](auto& t, const auto& p) {{ body{s.idx}(t, p); }}); }}
'''
if __name__=='__main__':
  ks=[K(i).code() for i in range(count)]
  open(out,'w').write(''.join(ks)+'template <class Dev> void run_all(Run<Dev>& r) {\n'+''.join(f'    run{i}(r);\n' for i in range(count))+'}\n')
