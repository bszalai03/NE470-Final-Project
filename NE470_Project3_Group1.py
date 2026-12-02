"""
NE 470 Group Project #3 - Two-group diffusion, 1-D (slab n=0 / cylinder n=1 / sphere n=2), variable materials.
  -div(D1 grad phi1) + SR1 phi1           = (1/k)(nSf1 phi1 + nSf2 phi2)     (all fission neutrons born fast)
  -div(D2 grad phi2) + SR2 phi2 - S12 phi1 = 0
BCs: J=0 at r=0, phi=0 at outer edge, phi & J continuous at interfaces (interfaces lie on nodes).
Finite volume, node i with control volume [r_i-, r_i+] (midpoints); face conductance c = D r^n/dr.
"""
import numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import splu, LinearOperator, eigs
from scipy.optimize import brentq, minimize
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

EF = 200e6*1.602176634e-19         # J per fission (200 MeV)

def mat(D, SR, S12, nSf, nu=(2.45, 2.45)):
    return dict(D=np.array(D, float), SR=np.array(SR, float), S12=S12, nSf=np.array(nSf, float),
                Sf=np.array(nSf, float)/np.array(nu, float))
PWR   = mat((1.2627, .3543), (.02619, .1210), .01412, (.008476, .18514), nu=(.008476/.00332, .18514/.07537))   # Table 7-2
WATER = mat((1.13, .16), (.0494, .0197), .0494, (0, 0))
FUEL1 = mat((1.4899, .323), (.029, .129), .0178, (.0127, .220), nu=(2.553, 2.456))   # nu assumed = PWR values
FUEL2 = mat((1.468, .296), (.0285, .1637), .0178, (.0093, .261), nu=(2.9, 2.9))      # MOX: nu assumed 2.9
def ROD(dSa2=0.2):           # ASSUMED: water-like rod + extra thermal absorption (no data given in assignment)
    return mat((1.13, .16), (.0494, .0197+dSa2), .0494, (0, 0))

def mesh(regions, dx):
    """regions: list of (material, width). Returns node coords r and per-segment materials."""
    r = [0.0]; mats = []; x0 = 0.0
    for m, w in regions:
        n = max(int(round(w/dx)), 2); xs = x0 + np.linspace(0, w, n+1)[1:]
        r += list(xs); mats += [m]*n; x0 += w
    return np.array(r), mats

def build(r, mats, n):
    N = len(r); m = N-1
    A = [sp.lil_matrix((m, m)) for _ in range(2)]
    S = sp.lil_matrix((2*m, 2*m)); Fm = sp.lil_matrix((2*m, 2*m)); V = np.zeros(m)
    for i in range(m):
        rl = 0.0 if i == 0 else 0.5*(r[i]+r[i-1]); rr = 0.5*(r[i]+r[i+1]); p = n+1
        ml = mats[i-1] if i > 0 else mats[0]; mr = mats[i]
        vl = (r[i]**p-rl**p)/p; vr = (rr**p-r[i]**p)/p; V[i] = vl+vr
        for g in range(2):
            cp = mr['D'][g]*rr**n/(r[i+1]-r[i]); cm = ml['D'][g]*rl**n/(r[i]-r[i-1]) if i > 0 else 0.0
            S[g*m+i, g*m+i] = cm+cp + ml['SR'][g]*vl + mr['SR'][g]*vr
            if i > 0: S[g*m+i, g*m+i-1] = -cm
            if i+1 < m: S[g*m+i, g*m+i+1] = -cp
        S[m+i, i] = -(ml['S12']*vl + mr['S12']*vr)
        for g in range(2): Fm[i, g*m+i] = ml['nSf'][g]*vl + mr['nSf'][g]*vr
    return S.tocsc(), Fm.tocsc(), V

def solve(r, mats, n, adjoint=False):
    S, F, V = build(r, mats, n)
    if adjoint: S, F = S.T.tocsc(), F.T.tocsc()
    lu = splu(S); m = S.shape[0]
    op = LinearOperator((m, m), matvec=lambda x: lu.solve(F@x))
    w, v = eigs(op, k=1, which='LM', tol=1e-12)
    k = w[0].real; phi = v[:, 0].real; phi = phi if phi.sum() > 0 else -phi
    return k, phi, (S, F, V)

def split(phi, m): return np.append(phi[:m], 0.0), np.append(phi[m:], 0.0)   # add phi=0 at outer node

def power(phi, mats, r, V, n, geo):
    """thermal power (W) of un-normalised flux phi: EF * integral(Sf1 phi1 + Sf2 phi2) dV."""
    m = len(V); tot = 0.0
    for i in range(m):
        rl = 0.0 if i == 0 else 0.5*(r[i]+r[i-1]); rr = 0.5*(r[i]+r[i+1]); p = n+1
        ml = mats[i-1] if i > 0 else mats[0]; mr = mats[i]
        vl = (r[i]**p-rl**p)/p; vr = (rr**p-r[i]**p)/p
        tot += sum((ml['Sf'][g]*vl + mr['Sf'][g]*vr)*phi[g*m+i] for g in range(2))
    return EF*tot*geo

# ---------------- analytical bare two-group ----------------
def k_bare_B2(B2, m=PWR):
    a = m['D'][0]*B2+m['SR'][0]; b = m['D'][1]*B2+m['SR'][1]
    return m['nSf'][0]/a + m['S12']*m['nSf'][1]/(a*b)
def Rc_bare_analytic(n=2, m=PWR):
    B2 = brentq(lambda x: k_bare_B2(x, m)-1, 1e-8, 1.0)
    B = np.sqrt(B2); return {0: np.pi/(2*B), 1: 2.404825557695773/B, 2: np.pi/B}[n], B2

def k_sphere(Rc, dR, dx=0.5):
    regs = [(PWR, Rc)] + ([(WATER, dR)] if dR > 0 else [])
    r, mats = mesh(regs, dx); return solve(r, mats, 2)[0]
def Rc_critical(dR, dx=0.5):
    Rb = Rc_bare_analytic()[0]
    return brentq(lambda R: k_sphere(R, dR, dx)-1, 30.0, 1.3*Rb, xtol=1e-4)

if __name__ == "__main__":
    out = {}
    print("PWR k_inf = %.5f" % (PWR['nSf'][0]/PWR['SR'][0] + PWR['S12']*PWR['nSf'][1]/(PWR['SR'][0]*PWR['SR'][1])))
    # ---- bare core ----
    for n in (0, 1, 2): print("analytic bare critical dimension n=%d: %.3f cm" % (n, Rc_bare_analytic(n)[0]))
    Rb, B2 = Rc_bare_analytic(2); print("B^2 = %.6e" % B2)
    print("\nk vs dx at analytic R_c (bare sphere):")
    for dx in (4, 2, 1, .5, .25): print("  dx=%5.2f  k=%.7f" % (dx, k_sphere(Rb, 0, dx)))
    Rb_num = brentq(lambda R: k_sphere(R, 0, 0.5)-1, 50, 200, xtol=1e-5); print("numerical bare R_c (dx=0.5): %.3f cm" % Rb_num)
    # ---- reflector savings ----
    dRs = [0, 2.5, 5, 7.5, 10, 15, 20, 30, 40, 60, 80]; sav = []
    print("\nWater reflector (sphere), dx=0.5 cm:")
    for dR in dRs:
        Rc = Rc_critical(dR); sav.append(Rb_num-Rc); print("  dR=%5.1f  R_core=%8.3f  savings=%7.3f" % (dR, Rc, Rb_num-Rc))
    sav = np.array(sav); smax = sav[-1]
    # optimal thickness: first dR giving 99% of the savings at 80 cm (interpolated)
    from numpy import interp
    d99 = interp(0.99*smax, sav, dRs); d95 = interp(0.95*smax, sav, dRs)
    print("  95%% of saturated savings at dR=%.1f cm; 99%% at dR=%.1f cm" % (d95, d99))
    out['sav'] = (dRs, list(sav), d95, d99)
    fig, ax = plt.subplots(figsize=(6, 4)); ax.plot(dRs, sav, 'o-'); ax.axvline(d99, color='gray', ls=':'); ax.set_xlabel(r'Reflector thickness $\Delta R$ (cm)'); ax.set_ylabel('Reflector savings (cm)'); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig('p3_savings.png', dpi=200); plt.close(fig)

    # ---- flux plots, normalised to 3400 MWth ----
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    cases = [('Bare', Rb_num, 0), (r'Reflected ($\Delta R$=%.0f cm)' % round(d99), Rc_critical(d99), d99)]
    for ax, (lab, Rc, dR) in zip(axs, cases):
        r, mats = mesh([(PWR, Rc)] + ([(WATER, dR)] if dR else []), 0.5)
        k, phi, (S, F, V) = solve(r, mats, 2); m = len(V)
        P = power(phi, mats, r, V, 2, 4*np.pi); phi = phi*3400e6/P
        f1, f2 = split(phi, m); ax.plot(r, f1, 'r-', label='Fast'); ax.plot(r, f2, 'b-', label='Thermal'); ax.axvline(Rc, color='gray', ls=':')
        ax.set_xlabel('r (cm)'); ax.set_ylabel(r'$\phi$ (n/cm$^2$/s)'); ax.set_title(f'{lab}: R={Rc:.2f} cm, k={k:.6f}'); ax.legend(); ax.grid(alpha=.3)
        print("%s: R_core=%.3f cm, k=%.6f, peak fast=%.3e, peak thermal=%.3e n/cm2/s @3400 MWth, avg power density %.1f W/cm3" % (
            lab, Rc, k, f1.max(), f2.max(), 3400e6/(4/3*np.pi*Rc**3)))
        out[lab] = (Rc, k, f1.max(), f2.max())
    fig.tight_layout(); fig.savefig('p3_base_flux.png', dpi=200); plt.close(fig)

    # ---- Extra credit: adjoint + Rayleigh quotient (reflected base core) ----
    Rc = Rc_critical(d99); r, mats = mesh([(PWR, Rc), (WATER, d99)], 0.5)
    k0, ph, (S, F, V) = solve(r, mats, 2); kA, pa, _ = solve(r, mats, 2, adjoint=True); m = len(V)
    print("\nAdjoint: k = %.8f, k_adjoint = %.8f" % (k0, kA))
    nc = int(round(Rc/0.5)); print("Perturbation of core thermal absorption (reflected critical core):")
    rows = []
    for pct in (0.5, 1, 3, 5, 10):
        mats2 = [dict(m_, SR=m_['SR']+np.array([0, m_['SR'][1]*0.0])) for m_ in mats]
        pw = dict(PWR); pw['SR'] = PWR['SR']*np.array([1, 1.0]); pw['SR'] = np.array([PWR['SR'][0], PWR['SR'][1]+pct/100*0.1210])  # Sa2 = SR2
        mats2 = [pw]*nc + [WATER]*(len(mats)-nc)
        S2, F2, V2 = build(r, mats2, 2)
        dA = (S2 - S)
        rq = (pa@(dA@ph))/(pa@(F@ph))          # d(1/k) first order (Rayleigh quotient with unperturbed phi, phi^dagger)
        k_rq = 1/(1/k0 + rq)
        k_ex = solve(r, mats2, 2)[0]
        drho_rq = 1/k0-1/k_rq; drho_ex = 1/k0-1/k_ex
        rows.append((pct, k_rq, k_ex, 1e5*drho_rq, 1e5*drho_ex)); 
        print("  +%4.1f%%  k_RQ=%.6f  k_exact=%.6f  drho_RQ=%8.1f pcm  drho_exact=%8.1f pcm  diff=%.2f pcm" % (pct, k_rq, k_ex, -1e5*drho_rq, -1e5*drho_ex, 1e5*abs(drho_rq-drho_ex)))
    out['rq'] = rows

    # ---------------- Group 1: Cartesian, Fuel1 | Rod | Fuel2 | Rod | Water ----------------
    AT = 1.0e4      # ASSUMED transverse cross-section (cm^2): 1 m^2; slab symmetric about x=0 -> full slab = 2 x half
    T = 30.0        # reflector thickness
    def g1(widths, dSa2=0.2, T=T, dx=0.25):
        regs = [(FUEL1, widths[0]), (ROD(dSa2), widths[1]), (FUEL2, widths[2]), (ROD(dSa2), widths[3]), (WATER, T)]
        r, mats = mesh(regs, dx); return r, mats, solve(r, mats, 0)
    def crit_scale(ratios, dSa2=0.2, T=T, dx=0.25):
        f = lambda s: g1(s*np.array(ratios), dSa2, T, dx)[2][0]-1
        s = brentq(f, 0.3, 40, xtol=1e-5); return s
    def metrics(widths, dSa2=0.2, T=T, dx=0.25):
        r, mats, (k, phi, (S, F, V)) = g1(widths, dSa2, T, dx); m = len(V)
        # power density at nodes (fuel nodes only)
        f1, f2 = split(phi, m); pd = np.zeros(m)
        for i in range(m):
            mm = mats[i]; pd[i] = EF*(mm['Sf'][0]*f1[i] + mm['Sf'][1]*f2[i])
        fuel = np.array([mats[i]['Sf'].sum() > 0 for i in range(m)])
        peak = pd[fuel].max()/ (np.sum(pd*V)/np.sum(V[fuel]))
        return r, mats, k, phi, V, pd, peak
    base_r = np.array([1.0, 1.0, 1.0, 1.0])
    print("\nGroup 1 slab (Fuel1|Rod|Fuel2|Rod|Water), reflector T=%.0f cm, rod dSa2=0.2:" % T)
    s0 = crit_scale(base_r); w0 = s0*base_r
    print("  equal-width start: each core region %.3f cm, core half-thickness %.3f cm" % (s0, 4*s0))
    r, mats, k, phi, V, pd, pk0 = metrics(w0); m = len(V)
    P = power(phi, mats, r, V, 0, 2*AT); phi_n = phi*50e6/P
    print("  k=%.6f  fuel power peaking (max/avg-in-fuel) = %.3f   peak thermal flux=%.3e" % (k, pk0, split(phi_n, m)[1].max()))
    out['g1_base'] = (list(w0), k, pk0)
    # sensitivity to assumed rod strength
    print("  rod-strength sensitivity (equal-width, scale to critical):")
    sens = []
    for d in (0.0, 0.05, 0.2, 1.0):
        s = crit_scale(base_r, d); pk = metrics(s*base_r, d)[-1]; sens.append((d, s, 4*s, pk)); print("    dSa2=%.2f  region width %.3f cm  core half-thickness %.3f cm  peaking %.3f" % (d, s, 4*s, pk))
    out['sens'] = sens
    # reflector thickness check for g1
    print("  reflector thickness check:", end=" ")
    for TT in (10, 20, 30, 50, 80): print("T=%d -> %.3f" % (TT, 4*crit_scale(base_r, 0.2, TT)), end="; ")
    print()
    # optimise region width ratios to flatten fuel power (minimise peaking), critical enforced
    def obj(x):
        x = np.clip(x, -1.2, 1.2); ratios = np.array([1.0, np.exp(x[0]), np.exp(x[1]), np.exp(x[2])])
        try:
            s = crit_scale(ratios, dx=0.5); return metrics(s*ratios, dx=0.5)[-1]
        except Exception: return 10.0
    sim = np.array([[0, 0, 0], [.5, 0, 0], [0, .5, 0], [0, 0, .5]]); sim = np.vstack([sim, [-.4, -.4, .3]])[:4]
    res = minimize(obj, sim[0], method='Nelder-Mead', options=dict(initial_simplex=sim, xatol=2e-2, fatol=2e-3, maxiter=80))
    res.x = np.clip(res.x, -1.2, 1.2); print("  optimiser:", res.nit, "iterations, objective", res.fun)
    ratios = np.array([1.0, np.exp(res.x[0]), np.exp(res.x[1]), np.exp(res.x[2])]); s1 = crit_scale(ratios); w1 = s1*ratios
    r1, mats1, k1, phi1, V1, pd1, pk1 = metrics(w1); m1 = len(V1)
    P1 = power(phi1, mats1, r1, V1, 0, 2*AT); phi1n = phi1*50e6/P1
    print("  optimised widths (cm): %s  core half-thickness %.2f cm  k=%.6f  peaking %.3f (was %.3f)" % (np.round(w1, 2), w1.sum(), k1, pk1, pk0))
    out['g1_opt'] = (list(w1), k1, pk1)
    fig, axs = plt.subplots(2, 2, figsize=(11, 7))
    for col, (rr, mm, pp, ww, tt) in enumerate([(r, mats, phi_n, w0, 'Starting arrangement (equal widths)'), (r1, mats1, phi1n, w1, 'Optimised widths')]):
        mm_ = len(rr)-1; f1_, f2_ = split(pp, mm_); edges = np.cumsum(ww)
        axs[0, col].plot(rr, f1_, 'r-', label='Fast'); axs[0, col].plot(rr, f2_, 'b-', label='Thermal')
        for e in edges: axs[0, col].axvline(e, color='gray', ls=':')
        axs[0, col].set_title(tt+' (50 MWth)'); axs[0, col].set_xlabel('x (cm)'); axs[0, col].set_ylabel(r'$\phi$ (n/cm$^2$/s)'); axs[0, col].legend(); axs[0, col].grid(alpha=.3)
        pdn = np.array([EF*(mm[i]['Sf'][0]*f1_[i] + mm[i]['Sf'][1]*f2_[i]) for i in range(mm_)])
        axs[1, col].plot(rr[:-1], pdn, 'k-'); axs[1, col].set_xlabel('x (cm)'); axs[1, col].set_ylabel('Fission power density (W/cm$^3$)'); axs[1, col].grid(alpha=.3)
        for e in edges: axs[1, col].axvline(e, color='gray', ls=':')
    fig.tight_layout(); fig.savefig('p3_group1.png', dpi=200); plt.close(fig)
    import json; json.dump(out, open('p3_results.json', 'w'), indent=1, default=float)
