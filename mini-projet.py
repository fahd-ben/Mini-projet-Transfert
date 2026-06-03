"""
Mini Projet - UNIFAC Thermodynamique appliqué au transfert de masse
Université Hassan 1er - FST Settat
Pr. BAKHER Zineelabidine - PIC9

Méthode : GRG (Gradient Réduit Généralisé) via scipy.optimize.minimize (method='SLSQP')
Contrainte : AUCUNE boucle for ou while
"""

import numpy as np
import sys
from scipy.optimize import minimize
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
from matplotlib.gridspec import GridSpec  # noqa: kept for compatibility

# ─────────────────────────────────────────────
# DONNÉES DU PROBLÈME
# ─────────────────────────────────────────────
T       = 313.13          # Température [K]
Xa_fit  = 0.35            # Fraction molaire pour fitting
D_exp   = 1.33e-5         # Valeur expérimentale [cm²/s]

# Paramètres UNIFAC de volume (r) et surface (q)
ra, rb  = 1.4311, 0.92
qa, qb  = 1.432,  1.4

# Coefficients de diffusion aux dilutions infinies [cm²/s]
D0_AB   = 2.10e-5         # D°_AB  (A dilué dans B)
D0_BA   = 2.67e-5         # D°_BA  (B dilué dans A)

# λ_i = r_i^(1/3)
lam_a = ra**(1/3)
lam_b = rb**(1/3)

# ─────────────────────────────────────────────
# MODÈLE UNIFAC  (vectorisé — 0 boucle)
# ─────────────────────────────────────────────
def unifac_D(Xa, a12, a21):
    """
    Calcule D_AB pour un tableau de fractions molaires Xa (numpy array).
    a12 = a_AB,  a21 = a_BA
    a11 = a22 = 0  (donné)
    """
    Xb = 1.0 - Xa

    # ── volumes fractionnels ϕ_i ──────────────────────────────────────
    sum_xlam   = Xa * lam_a + Xb * lam_b
    phi_a      = Xa * lam_a / sum_xlam          # ϕ_A
    phi_b      = Xb * lam_b / sum_xlam          # ϕ_B

    # ── fractions de surface θ_j ──────────────────────────────────────
    sum_xq     = Xa * qa + Xb * qb
    theta_a    = Xa * qa / sum_xq               # θ_A
    theta_b    = Xb * qb / sum_xq               # θ_B

    # ── facteurs de Boltzmann τ_ji = exp(-a_ji / T) ───────────────────
    # a11=0 → τ_AA=1,  a22=0 → τ_BB=1
    tau_AB = np.exp(-a12 / T)    # τ_AB = exp(-a12/T)
    tau_BA = np.exp(-a21 / T)    # τ_BA = exp(-a21/T)
    tau_AA = 1.0
    tau_BB = 1.0

    # ── θ_ji = θ_j * τ_ji / Σ_k θ_k τ_ki ────────────────────────────
    # Pour i=A : dénominateur = θ_A*τ_AA + θ_B*τ_BA
    denom_A   = theta_a * tau_AA + theta_b * tau_BA
    theta_AA  = theta_a * tau_AA / denom_A   # θ_AA
    theta_BA  = theta_b * tau_BA / denom_A   # θ_BA   (NB: indice = ji)

    # Pour i=B : dénominateur = θ_A*τ_AB + θ_B*τ_BB
    denom_B   = theta_a * tau_AB + theta_b * tau_BB
    theta_AB  = theta_a * tau_AB / denom_B   # θ_AB
    theta_BB  = theta_b * tau_BB / denom_B   # θ_BB

    # ── terme combinatoire ────────────────────────────────────────────
    # 2(xA ln(xA/φA) + xB ln(xB/φB))
    # Évite log(0) aux extrémités avec np.where
    safe_a = np.where(Xa > 1e-12, Xa / phi_a, 1.0)
    safe_b = np.where(Xb > 1e-12, Xb / phi_b, 1.0)
    comb1  = 2.0 * (Xa * np.log(safe_a) + Xb * np.log(safe_b))

    # 2 xA xB { (φA/xA)(1 - λA/λB) + (φB/xB)(1 - λB/λA) }
    term_a = np.where(Xa > 1e-12, phi_a / Xa, lam_a / (lam_a + lam_b))
    term_b = np.where(Xb > 1e-12, phi_b / Xb, lam_b / (lam_a + lam_b))
    comb2  = 2.0 * Xa * Xb * (term_a * (1 - lam_a/lam_b)
                               + term_b * (1 - lam_b/lam_a))

    # ── terme résiduel ────────────────────────────────────────────────
    # xB qA [(1-θ_BA²) ln τ_BA  +  (1-θ_BB²) τ_AB ln τ_AB]   ← ligne A
    # xA qB [(1-θ_AB²) ln τ_AB  +  (1-θ_AA²) τ_BA ln τ_BA]   ← ligne B
    ln_tau_AB = np.log(tau_AB) if tau_AB > 0 else 0.0
    ln_tau_BA = np.log(tau_BA) if tau_BA > 0 else 0.0

    res_A = Xb * qa * ((1 - theta_BA**2) * ln_tau_BA
                       + (1 - theta_BB**2) * tau_AB * ln_tau_AB)
    res_B = Xa * qb * ((1 - theta_AB**2) * ln_tau_AB
                       + (1 - theta_AA**2) * tau_BA * ln_tau_BA)

    # ── ln D_AB ───────────────────────────────────────────────────────
    ln_D = (Xb * np.log(D0_AB) + Xa * np.log(D0_BA)
            + comb1 + comb2 + res_A + res_B)

    return np.exp(ln_D)


# ─────────────────────────────────────────────
# FONCTION OBJECTIF  (GRG / SLSQP)
# ─────────────────────────────────────────────
def objective(params):
    a12, a21 = params
    D_calc = unifac_D(np.array([Xa_fit]), a12, a21)[0]
    # Minimise l'écart relatif au carré
    return ((D_calc - D_exp) / D_exp) ** 2


# ─────────────────────────────────────────────
# OPTIMISATION GRG  (SLSQP = GRG dans scipy)
# ─────────────────────────────────────────────
x0     = [300.0, 300.0]          # valeurs initiales
bounds = [(-2000, 2000), (-2000, 2000)]

result = minimize(
    objective,
    x0,
    method  = 'SLSQP',           # ← GRG (Gradient Réduit Généralisé)
    bounds  = bounds,
    options = {'ftol': 1e-14, 'maxiter': 10000, 'disp': True}
)

a12_opt, a21_opt = result.x
D_calc_opt = unifac_D(np.array([Xa_fit]), a12_opt, a21_opt)[0]
ecart_rel  = abs(D_calc_opt - D_exp) / D_exp * 100   # %
ecart_abs  = abs(D_calc_opt - D_exp)                  # cm²/s

# ─────────────────────────────────────────────
# COURBE  D_AB  vs  Xa  (0 → 0.7)
# ─────────────────────────────────────────────
Xa_range = np.linspace(1e-6, 0.70, 500)   # vectorisé — 0 boucle
D_range  = unifac_D(Xa_range, a12_opt, a21_opt)

# ─────────────────────────────────────────────
# AFFICHAGE CONSOLE
# ─────────────────────────────────────────────
sep = "─" * 55
print(f"\n{sep}")
print("  UNIFAC — Méthode GRG (SLSQP) — Résultats")
print(sep)
print(f"  Convergence  : {'✓ Succès' if result.success else '✗ Échec'}")
print(f"  Itérations   : {result.nit}")
print(f"  a₁₂  (a_AB)  : {a12_opt:.6f}  K")
print(f"  a₂₁  (a_BA)  : {a21_opt:.6f}  K")
print(f"  D_calc(Xa=0.35) = {D_calc_opt:.4e}  cm²/s")
print(f"  D_exp (Xa=0.35) = {D_exp:.4e}  cm²/s")
print(f"  Écart absolu : {ecart_abs:.4e}  cm²/s")
print(f"  Écart relatif: {ecart_rel:.4f} %")
print(sep, "\n")

# ─────────────────────────────────────────────
# FIGURE
# ─────────────────────────────────────────────
plt.rcParams.update({
    'font.family'    : 'DejaVu Serif',
    'font.size'      : 11,
    'axes.spines.top': False,
    'axes.spines.right': False,
})

fig, ax_main = plt.subplots(figsize=(10, 6), facecolor='#0d1117')

dark_bg  = '#0d1117'
col_main = '#00d4ff'
col_exp  = '#ff6b6b'
txt_col  = '#e0e0e0'

ax_main.set_facecolor('#161b22')
ax_main.tick_params(colors=txt_col)
ax_main.xaxis.label.set_color(txt_col)
ax_main.yaxis.label.set_color(txt_col)
ax_main.title.set_color(txt_col)
for spine in ax_main.spines.values():
    spine.set_edgecolor('#30363d')

# ── Courbe principale ─────────────────────────
ax_main.plot(Xa_range, D_range * 1e5, color=col_main, lw=2.5,
             label=r'$D_{AB}$ UNIFAC–GRG')
ax_main.axvline(Xa_fit, color=col_exp, ls='--', lw=1.5, alpha=0.8)
ax_main.plot(Xa_fit, D_exp * 1e5, 'o', color=col_exp, ms=9,
             zorder=5, label=f'Exp. Xa=0.35  ({D_exp*1e5:.2f}×10⁻⁵)')
ax_main.plot(Xa_fit, D_calc_opt * 1e5, 's', color='#a8ff3e', ms=8,
             zorder=6, label=f'Calc. Xa=0.35  ({D_calc_opt*1e5:.4f}×10⁻⁵)')

ax_main.set_xlabel(r'Fraction molaire $X_A$ (méthanol)', fontsize=12)
ax_main.set_ylabel(r'$D_{AB} \times 10^5$  [cm²/s]', fontsize=12)
ax_main.set_title('Coefficient de diffusion Méthanol–Eau  (UNIFAC / GRG)',
                  fontsize=13, fontweight='bold', pad=10)
ax_main.legend(facecolor='#1c2128', edgecolor='#30363d',
               labelcolor=txt_col, fontsize=10)
ax_main.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.3f'))

# annotation écart
ax_main.annotate(f'Écart = {ecart_rel:.3f} %\na₁₂={a12_opt:.2f} K, a₂₁={a21_opt:.2f} K',
                 xy=(0.60, 0.12), xycoords='axes fraction',
                 fontsize=10, color='#ffd166',
                 bbox=dict(boxstyle='round,pad=0.4', fc='#1c2128', ec='#ffd166'))


plt.show()