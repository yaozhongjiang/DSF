#!/usr/bin/env python3
"""Conservative shared-index BA intervals from per-seed confusion matrices only.

Provenance for the CD and claims intervals in the paper's Appendix E. Only per-seed
confusion matrices were available locally, which do not say which cases each seed gets
right; within each class the seeds' correct cases are aligned so that they are nested,
the alignment that maximizes between-seed correlation and hence the bootstrap variance.
The resulting intervals are conservative and exact when the seeds agree. The column
"indep" reproduces the earlier (anti-conservative) per-seed-independent method.
Superseded by scripts/exact_shared_ci.py once per-case predictions are available.

Usage: python scripts/conservative_shared_ci.py \
  paper/generated/sp27_gapfill/balanced_recompute/balanced_metrics_per_seed.json \
  paper/generated/sp27_gapfill/ba_ci_nested_conservative.json
"""
import json,sys,collections
import numpy as np
d=json.load(open(sys.argv[1]))
groups=collections.defaultdict(dict)
for r in d: groups[(r['suite'],r['method'],r['budget'],r['split'])][r['seed']]=np.array(r['proxy_cm'])
rng=np.random.default_rng(2027); B=10000
def ba_from_counts(cm):  # rows true [approve,reject], cols pred
    return 0.5*(cm[0,0]/cm[0].sum()+cm[1,1]/cm[1].sum())
def indep(cms):
    out=np.zeros(B)
    for cm in cms:
        n=cm.sum(); p=cm.flatten()/n
        s=rng.multinomial(n,p,size=B).reshape(B,2,2)
        with np.errstate(invalid='ignore',divide='ignore'):
            ba=0.5*(s[:,0,0]/s[:,0].sum(1)+s[:,1,1]/s[:,1].sum(1))
        out+=ba
    return out/len(cms)
def nested(cms):
    # build per-case k (number of seeds correct) under nested alignment, per class
    cases=[]  # (class, k)
    for c in (0,1):
        n_c=cms[0][c].sum(); corr=sorted(int(cm[c,c]) for cm in cms)
        k=np.zeros(n_c,int)
        for a in corr: k[:a]+=1
        cases+= [(c,x) for x in k]
    cls=np.array([c for c,_ in cases]); kk=np.array([x for _,x in cases]); S=len(cms); n=len(cases)
    idx=rng.integers(0,n,size=(B,n))
    cs=cls[idx]; ks=kk[idx]
    out=np.zeros(B)
    for c in (0,1):
        m=(cs==c); out+=0.5*(ks*m).sum(1)/(S*m.sum(1))
    return out
want=[('sp27_cd_factor_cov',m,2000,sp) for m in ['cd-seq-kd','cd-factor-kd','cd-boundary-kd','cd-factor-dsf','cd-factor-pairwise'] for sp in ['cd','hold:verified-structural','hold:unverified-lookup']]
want+=[('sp27_claims_methods',m,b,'ALL') for m in ['claims-random-kd','claims-factor-cov-kd','claims-active-pairwise','claims-dsf-actmid'] for b in (500,2000)]
res={}
for k in want:
    cms=[groups[k][s] for s in sorted(groups[k])]
    pt=np.mean([ba_from_counts(c) for c in cms])
    a=np.nanpercentile(indep(cms),[2.5,97.5]); b=np.nanpercentile(nested(cms),[2.5,97.5])
    res['|'.join(map(str,k))]=dict(BA=round(pt,3),indep=[round(x,3) for x in a],nested=[round(x,3) for x in b],n=int(cms[0].sum()))
    print(f"{k[1]:24s}{k[2]:5d} {k[3]:26s} BA={pt:.3f} indep=[{a[0]:.3f},{a[1]:.3f}] shared-nested=[{b[0]:.3f},{b[1]:.3f}] n={cms[0].sum()}")
json.dump(res,open(sys.argv[2],'w'),indent=1)
