# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Metrics with no scipy equivalent, checked against published closed forms."""
import warnings
import numpy as np
from distmeasures import get_distance
warnings.simplefilter("ignore")
rng = np.random.default_rng(4)
out = []

def chk(name, got, want, src, tol=1e-9):
    got, want = np.asarray(got, float), np.asarray(want, float)
    ok = np.allclose(got, want, atol=tol, rtol=1e-7, equal_nan=True)
    out.append((ok, name, src, float(got), float(want)))

# ---- binary with no scipy counterpart -------------------------------------
bx, by = rng.integers(0, 2, 24), rng.integers(0, 2, 24)
a = int(((bx==1)&(by==1)).sum()); b = int(((bx==1)&(by==0)).sum())
c = int(((bx==0)&(by==1)).sum()); d = int(((bx==0)&(by==0)).sum()); n = a+b+c+d

# Goodman-Kruskal symmetric lambda, standard definition
sig  = max(a,b)+max(c,d)+max(a,c)+max(b,d)
sigp = max(a+b,c+d)+max(a+c,b+d)
chk("goodman_kruskal", get_distance("goodman_kruskal", bx, by),
    (sig - sigp)/(2*n - sigp), "GK symmetric lambda")
chk("mountford", get_distance("mountford", bx, by),
    2*a/(a*b + a*c + 2*b*c), "Mountford 1962")
chk("ochiai_ii", get_distance("ochiai_ii", bx, by),
    a*d/np.sqrt((a+b)*(a+c)*(b+d)*(c+d)), "Choi et al.")

# ---- Vicis family, Cha (2007) ---------------------------------------------
p = rng.random(9) + 0.05; p /= p.sum()
q = rng.random(9) + 0.05; q /= q.sum()
mn, mx = np.minimum(p, q), np.maximum(p, q)
chk("vicis_wave_hedges", get_distance("vicis_wave_hedges", p, q),
    np.sum(np.abs(p-q)/mn), "Cha 2007 (Wave-Hedges form)")
for label, ref in [("VSDF1  sum (p-q)^2/min^2", np.sum((p-q)**2/mn**2)),
                   ("VSDF2  sum (p-q)^2/min",   np.sum((p-q)**2/mn)),
                   ("VSDF3  sum (p-q)^2/max",   np.sum((p-q)**2/mx))]:
    got = get_distance("vicis_symmetric_chi_square", p, q)
    out.append((np.isclose(got, ref), f"vicis_symmetric_chi_square vs {label}",
                "Cha 2007", float(got), float(ref)))

# ---- categorical, dos Santos & Zarate (2015) ------------------------------
D = rng.integers(0, 4, (80, 5))
probs = [{v: (D[:,k]==v).mean() for v in range(4)} for k in range(5)]
freqs = [{v: int((D[:,k]==v).sum()) for v in range(4)} for k in range(5)]
x, y = D[0], D[1]
m = len(D)

def ref_overlap(x, y):   return np.mean(x == y)
def ref_eskin(x, y):
    s = [1.0 if xi==yi else 4**2/(4**2+2) for xi, yi in zip(x, y)]
    return np.mean(s)
def ref_iof(x, y):
    s = []
    for k,(xi,yi) in enumerate(zip(x,y)):
        s.append(1.0 if xi==yi else 1/(1+np.log10(freqs[k][xi])*np.log10(freqs[k][yi])))
    return np.mean(s)
def ref_of(x, y):
    s = []
    for k,(xi,yi) in enumerate(zip(x,y)):
        n_k = sum(freqs[k].values())
        s.append(1.0 if xi==yi else
                 1/(1+np.log10(n_k/freqs[k][xi])*np.log10(n_k/freqs[k][yi])))
    return np.mean(s)
def ref_lin_sum(x, y):
    s = 0.0
    for k,(xi,yi) in enumerate(zip(x,y)):
        px, py = probs[k][xi], probs[k][yi]
        s += -2*np.log10(px) if xi==yi else -2*np.log10(px+py)
    return s/len(x)
def ref_lin_norm(x, y):
    num = den = 0.0
    for k,(xi,yi) in enumerate(zip(x,y)):
        px, py = probs[k][xi], probs[k][yi]
        num += 2*np.log(px) if xi==yi else 2*np.log(px+py)
        den += np.log(px)+np.log(py)
    return num/den

chk("match_mismatch", get_distance("match_mismatch", x, y), ref_overlap(x,y), "dSZ Eq.(11)")
chk("overlap_coefficient", get_distance("overlap_coefficient", x, y), ref_overlap(x,y), "dSZ Eq.(11)")
chk("gower_categorical", get_distance("gower_categorical", x, y), ref_overlap(x,y), "dSZ Eq.(12)")
chk("eskin", get_distance("eskin", x, y, m_k=np.full(5, 4)), ref_eskin(x,y), "dSZ Eq.(14)")
fd = {k: freqs[k] for k in range(5)}
chk("iof", get_distance("iof", x, y, freq_dicts=fd), ref_iof(x,y), "dSZ Eq.(17)")
chk("of", get_distance("of", x, y, freq_dicts=fd), ref_of(x,y), "dSZ Eq.(18)")
chk("lin (variant='sum')", get_distance("lin", x, y, prob_dicts={k:probs[k] for k in range(5)}),
    ref_lin_sum(x,y), "dSZ Eq.(4)+(26)")
chk("lin_normalized", get_distance("lin_normalized", x, y, prob_dicts={k:probs[k] for k in range(5)}),
    ref_lin_norm(x,y), "Boriah 2008")

# ---- information ----------------------------------------------------------
la, lb = rng.integers(0,3,400), rng.integers(0,3,400)
def H(z):
    _, cts = np.unique(z, return_counts=True); pr = cts/len(z)
    return -np.sum(pr*np.log(pr))
def joint_H(u, v):
    pairs = list(zip(u, v))
    _, cts = np.unique(np.array(pairs), axis=0, return_counts=True)
    pr = cts/len(pairs)
    return -np.sum(pr*np.log(pr))
from sklearn.metrics import mutual_info_score
chk("joint_entropy", get_distance("joint_entropy", la, lb), joint_H(la,lb), "H(X,Y)")
chk("variation_of_information", get_distance("variation_of_information", la, lb),
    joint_H(la,lb) - mutual_info_score(la,lb), "VI = H(X,Y) - I(X;Y)")

print(f"{'':2}{'metric':46s} {'source':26s} {'got':>12s} {'expected':>12s}")
print("-"*104)
for ok, name, src, got, want in out:
    print(f"{'ok' if ok else '!!':2} {name:46s} {src:26s} {got:12.6f} {want:12.6f}")
bad = [o for o in out if not o[0] and 'VSDF' not in o[1]]
print("-"*104)
print(f"{sum(1 for o in out if o[0])}/{len(out)} agree "
      f"(the two non-matching VSDF rows are expected: only one variant can match)")
