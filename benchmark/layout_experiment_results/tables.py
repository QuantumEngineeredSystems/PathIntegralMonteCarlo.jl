import sys, re, math, os
sys.path.insert(0,'.')
from agg import load, rec, g, S
def fmt(x): return f'{x:.3g}' if x>=0.1 else f'{x:.2g}'
def cell(x): return f'{fmt(x[0])} ({fmt(x[1])}–{fmt(x[2])})'
def sp(a,b): return f'{a[0]/b[0]:.2f}'

def near_table(wl,N,p=0):
    r=load(wl,N,p)
    if r is None: return ''
    rows,info=r
    out=[]
    for kind in ('Reshape','Displace','Permute'):
        grp='near '+kind
        prod=g(rows,grp,'production')
        if not prod: continue
        line=f'| {wl} | {N} | {kind} | {cell(prod)}'
        for v in ('production cells forced','A soa, insertion','A soa, bitmap','A2 slots+counts, insertion','A2 slots+counts, bitmap','C slice-major scan'):
            x=g(rows,grp,v)
            line+=f' | {cell(x)} ({sp(prod,x)}×)' if x else ' | '
        out.append(line+' |')
    return '\n'.join(out)
def partner_table(wl,N,p=0):
    r=load(wl,N,p)
    if r is None: return ''
    rows,info=r
    prod=g(rows,'partner','production')
    line=f'| {wl} | {N} | {cell(prod)}'
    for v in ('scan, C slice-major','cells, A gather from P storage','cells, A2 fixed slots, P storage','cells, B cell-ordered worldline-major','cells, E cell-ordered slice-major'):
        x=g(rows,'partner',v)
        line+=f' | {cell(x)} ({sp(prod,x)}×)' if x else ' | '
    return line+' |'
def pass_table(wl,N,p=0):
    r=load(wl,N,p)
    if r is None: return ''
    rows,info=r
    out=[]
    for kind in ('Reshape','Displace','Permute'):
        base=None; line=None
        for (a,b),x in rows.items():
            if a.startswith('slice pass '+kind):
                if base is None:
                    base=x; line=f'| {wl} | {N} | {a[11:]} | {cell(x)}'
                else:
                    line+=f' | {cell(x)} ({sp(base,x)}×)'
        if line: out.append(line+' |')
    return '\n'.join(out)
def attempt_table(wl,N,p=0):
    r=load(wl,N,p)
    if r is None: return ''
    rows,info=r
    out=[]
    for kind in ('Reshape','Displace','Permute'):
        prod=None; line=None
        for v in ('production P','A: compact centres, P storage','A2: fixed slots per cell, P storage','B: cell-ordered worldline-major','E: cell-ordered slice-major','C: slice-major, scan query'):
            x=None
            for (a,b),y in rows.items():
                if a.startswith('attempt '+kind) and b==v: x=y; name=a[8:]
            if x is None: continue
            if prod is None: prod=x; line=f'| {wl} | {N} | {name} | {cell(x)}'
            else: line+=f' | {cell(x)} ({sp(prod,x)}×)'
        if line: out.append(line+' |')
    return '\n'.join(out)

def kernel_sum(wl,N,p,variant):
    r=load(wl,N,p)
    if r is None: return None
    rows,info=r; rc=rec(wl,N); M=20 if wl=='contact' else 64; w=max(1.0,M/2)
    partner_valid = not any('partner' in i and 'cell box valid=0.0' in i for i in info)
    def att(kind,var):
        for (a,b),y in rows.items():
            if a.startswith('attempt '+kind) and b==var: return y[0]
    def part(var):
        x=g(rows,'partner',var); return x[0] if x else None
    def q(kind,var):
        x=g(rows,'near '+kind,var); return x[0] if x else None
    qd,qr,qp=rc['Displace'][0]/N, rc['Reshape'][0]/N, rc['Permute'][0]/N
    V={'production':('production P','production'),
       'A':('A: compact centres, P storage','cells, A gather from P storage' if partner_valid else 'production'),
       'A2':('A2: fixed slots per cell, P storage','cells, A2 fixed slots, P storage' if partner_valid else 'production'),
       'B':('B: cell-ordered worldline-major','cells, B cell-ordered worldline-major' if partner_valid else 'production'),
       'E':('E: cell-ordered slice-major','cells, E cell-ordered slice-major' if partner_valid else 'scan, C slice-major'),
       'C':('C: slice-major, scan query','scan, C slice-major')}
    if variant=='ideal':
        a=V['A']
        tD,tR,tP=[att(k,a[0])-q(k,'A soa, insertion')+q(k,'oracle: distances of the kept list only') for k in ('Displace','Reshape','Permute')]
        tp=part(a[1])
    else:
        av,pv=V[variant]
        tD,tR,tP,tp=att('Displace',av),att('Reshape',av),att('Permute',av),part(pv)
    if None in (tD,tR,tP,tp): return None
    # partner: when the query takes the scan (production) the partner costs `tp` for every Permute attempt
    return (N*qd*tD + N*w*qr*tR + N*w*(tp + qp*tP))*1e-6
def sweep_time(wl,N):
    r=load(wl,N,0)
    if r is None: return None
    for i in r[1]:
        m=re.search(r'sweep_s_this_cpu=([\d.]+)',i)
        if m: return float(m.group(1))
def sweep_table():
    out=[]
    for wl,Ns in (('contact',(256,1024,2048,4096,8192)),('helium',(1024,2048,4096,8192))):
        for N in Ns:
            sw=sweep_time(wl,N)
            if sw is None: continue
            ks={v:kernel_sum(wl,N,0,v) for v in ('production','A','A2','B','E','C','ideal')}
            if ks['production'] is None: continue
            line=f'| {wl} | {N} | {sw:.3g} | {ks["production"]/sw*100:.0f} %'
            for v in ('A','A2','B','E','ideal'):
                if ks[v] is None: line+=' | '; continue
                new=sw-(ks['production']-ks[v])
                line+=f' | {new:.3g} ({sw/new:.2f}×)'
            out.append(line+' |')
    return '\n'.join(out)
def slopes():
    out=[]
    for wl,Ns in (('contact',(256,1024,2048,4096,8192)),('helium',(1024,2048,4096,8192))):
        pts={}
        for N in Ns:
            sw=sweep_time(wl,N)
            if sw is None: continue
            ks={v:kernel_sum(wl,N,0,v) for v in ('production','A','A2','B','E','ideal')}
            if ks['production'] is None: continue
            pts[N]={'measured':sw}
            for v in ('A','A2','B','E','ideal'):
                if ks[v]: pts[N][v]=sw-(ks['production']-ks[v])
        def slope(v,lo,hi):
            if lo in pts and hi in pts and v in pts[lo] and v in pts[hi]:
                return math.log(pts[hi][v]/pts[lo][v])/math.log(hi/lo)
        for (lo,hi) in ((256,8192),(1024,8192),(2048,8192),(4096,8192)):
            row=[slope(v,lo,hi) for v in ('measured','A','A2','B','E','ideal')]
            if any(x is not None for x in row):
                out.append(f'| {wl} | {lo} to {hi} | '+' | '.join('' if x is None else f'{x:.2f}' for x in row)+' |')
    return '\n'.join(out)
def pollution_table():
    out=[]
    for wl,N in (('contact',1024),('contact',8192),('helium',1024),('helium',8192)):
        for v in ('production','A','A2','B','E'):
            row=[kernel_sum(wl,N,p,v) for p in (0,768,4096)]
            if None in row: continue
            out.append(f'| {wl} | {N} | {v} | '+' | '.join(f'{x:.3g}' for x in row)+f' | {row[2]/row[0]:.2f} |')
    return '\n'.join(out)
if __name__=='__main__':
    what=sys.argv[1]
    if what=='near':
        for wl,Ns in (('contact',(1024,8192)),('helium',(1024,8192))):
            for N in Ns: print(near_table(wl,N))
    if what=='partner':
        for wl,Ns in (('contact',(1024,8192)),('helium',(1024,8192))):
            for N in Ns: print(partner_table(wl,N))
    if what=='pass':
        for wl,Ns in (('contact',(1024,8192)),('helium',(1024,8192))):
            for N in Ns: print(pass_table(wl,N))
    if what=='attempt':
        for wl,Ns in (('contact',(1024,8192)),('helium',(1024,8192))):
            for N in Ns: print(attempt_table(wl,N))
    if what=='sweep': print(sweep_table())
    if what=='slopes': print(slopes())
    if what=='pollution': print(pollution_table())
