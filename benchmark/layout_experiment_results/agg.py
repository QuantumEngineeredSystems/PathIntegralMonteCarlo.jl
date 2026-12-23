import sys, re, math, os, glob
S=os.environ.get('LAYOUT_RESULTS', '.')
def rec(wl,N):
    d={}
    for l in open(f'{S}/{wl}_{N}.rec.log'):
        m=re.search(r'recorded_(\w+)\s+near=(\d+) partner=(\d+) size=([\d.]+)',l)
        if m: d[m.group(1)]=(int(m.group(2)),int(m.group(3)),float(m.group(4)))
    return d
def load(wl,N,p=0):
    f=f'{S}/{wl}_{N}.p{p}.txt'
    if not os.path.exists(f): return None
    rows={}; info=[]
    for l in open(f):
        q=l.rstrip('\n').split('\t')
        if q[0]=='row': rows[(q[3],q[4])]=(float(q[5]),float(q[6]),float(q[7]))
        elif q[0]=='info': info.append(q[3])
    return rows,info
def g(rows,grp,var):
    for (a,b),x in rows.items():
        if a.startswith(grp) and b==var: return x
    return None
def best(*xs):
    xs=[x for x in xs if x]; return min(xs,key=lambda x:x[0]) if xs else None
def sweep_est(wl,N,p=0):
    r=load(wl,N,p)
    if r is None: return None
    rows,info=r; rc=rec(wl,N); M=20 if wl=='contact' else 64; w=max(1.0,M/2)
    partner_valid = not any('partner' in i and 'cell box valid=0.0' in i for i in info)
    def att(kind,var):
        x=g(rows,'attempt '+kind,var); return x[0] if x else None
    def part(var):
        x=g(rows,'partner',var); return x[0] if x else None
    qd,qr,qp=rc['Displace'][0]/N, rc['Reshape'][0]/N, rc['Permute'][0]/N
    out={}
    combos={'production':('production P','production'),
        'A (compact centres, P storage)':('A: compact centres, P storage','cells, A gather from P storage' if partner_valid else 'production'),
        'B (cell-ordered worldline-major)':('B: cell-ordered worldline-major','cells, B cell-ordered worldline-major' if partner_valid else 'production'),
        'E (cell-ordered slice-major)':('E: cell-ordered slice-major','cells, E cell-ordered slice-major' if partner_valid else 'scan, C slice-major'),
        'C (slice-major, scan query)':('C: slice-major, scan query','scan, C slice-major')}
    for name,(av,pv) in combos.items():
        tD,tR,tP,tp=att('Displace',av),att('Reshape',av),att('Permute',av),part(pv)
        if None in (tD,tR,tP,tp): out[name]=None; continue
        out[name]=(N*qd*tD + N*w*qr*tR + N*w*(tp + qp*tP))*1e-6
    return out
def sweep_time(wl,N):
    r=load(wl,N,0)
    if r is None: return None
    for i in r[1]:
        m=re.search(r'sweep_s_this_cpu=([\d.]+)',i)
        if m: return float(m.group(1))
if __name__=='__main__':
    for wl,Ns in (('contact',(256,1024,2048,4096,8192)),('helium',(1024,2048,4096,8192))):
        for N in Ns:
            for p in (0,768,4096):
                e=sweep_est(wl,N,p)
                if e: print(wl,N,'pollute',p,'sweep',sweep_time(wl,N) if p==0 else '', {k:(round(v,3) if v else None) for k,v in e.items()})
