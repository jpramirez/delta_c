# DELTA C COSMOLOGY: PROJECT DOSSIER
## Four-Model Comparison Framework for Type Ia Supernovae
### Prepared for Implementation Agent

---

## DOCUMENT CONTROL

| Field | Value |
|-------|-------|
| **Document Version** | 1.2 |
| **Date** | 2026-01-09 |
| **Author** | JP / Epiphyte Corp |
| **Status** | Development |

### Model Version History

| Model | Version | Date | Changes |
|-------|---------|------|---------|
| **ΛCDM** | 1.0 | 2026-01-09 | Standard implementation (reference) |
| **Timescape** | 1.0 | 2026-01-09 | Wiltshire formalism, tracker solution |
| **Delta C (fitted)** | 1.1 | 2026-01-09 | Added max acceleration constraint, refined c(z) |
| **Delta C (derived)** | 1.0 | 2026-01-09 | Self-consistent c from γ (NEW) |

### Theory Iteration Log

| Iteration | Description | Key Insight |
|-----------|-------------|-------------|
| **v0.1** | Initial c(Φ,v) formulation | c varies with gravitational potential and systemic velocity |
| **v0.2** | Added max acceleration constraint | Bounds c variation rate to prevent causality issues |
| **v0.3** | Timescape-inspired γ(z) | Connected to Wiltshire's void fraction evolution |
| **v1.0** | Unified γ→c derivation | If time dilates (γ), c must vary: c = d/t |
| **v1.1** | Two-version framework | Fitted (α free) + Derived (α=1 fixed) for robustness |

### Code Files

| File | Version | Description |
|------|---------|-------------|
| `delta_c_cosmology.py` | 1.0 | Original three-model framework |
| `unified_delta_c.py` | 1.1 | Timescape-Delta C unification with γ→c |
| `validation.py` | 1.0 | Benchmark validation framework |
| `PROJECT_DOSSIER.md` | 1.2 | This document |

---

## EXECUTIVE SUMMARY

This dossier specifies a complete pipeline to test **four cosmological models** against Type Ia supernova data:

1. **ΛCDM** (Standard Model) - Baseline with dark energy
2. **Timescape** (Wiltshire 2007) - Inhomogeneous cosmology, no dark energy
3. **Delta C Fitted** (Novel, JP/Epiphyte) - Variable c with fitted coupling α
4. **Delta C Derived** (Novel, JP/Epiphyte) - Variable c derived directly from γ

**Key Innovation**: Delta C proposes that if Timescape's time dilation γ(z) is real, then c must vary because c = distance/time. This unifies two approaches:
- Timescape: γ varies, c constant (INCONSISTENT)
- Delta C: γ varies → c varies (CONSISTENT)

**Two Delta C Formulations**:

| Version | Formula | Free params | Use case |
|---------|---------|-------------|----------|
| **Fitted** | c(z) = c₀ × (γ/γ₀)^α | α fitted | Diagnostic: does data prefer α ≠ 0? |
| **Derived** | c(z) = c₀ × (γ/γ₀) | α = 1 fixed | Theoretically consistent |

**Why both?** Timescape has numerical issues (validated). If γ calculation is wrong, derived c inherits errors. Fitted α provides diagnostic. Keep both for robustness.

---

## DATA REQUIREMENTS

### Primary Dataset: Pantheon+

**Repository**: https://github.com/PantheonPlusSH0ES/DataRelease

**Download Commands**:
```bash
git clone https://github.com/PantheonPlusSH0ES/DataRelease.git
cd DataRelease/Pantheon+_Data/4_DISTANCES_AND_COVAR/
```

**Required Files**:
| File | Size | Description |
|------|------|-------------|
| `Pantheon+SH0ES.dat` | ~200KB | Main data (1701 SNe) |
| `Pantheon+SH0ES_STAT+SYS.cov` | ~23MB | Full covariance matrix |

**Data Columns to Use**:
- `zHD` — Hubble diagram redshift (CMB-corrected)
- `m_b_corr` — Standardized apparent magnitude
- `MU_SH0ES` — Distance modulus with SH0ES calibration (optional)

**Loading Code**:
```python
import numpy as np
import pandas as pd

# Load data
data = pd.read_csv('Pantheon+SH0ES.dat', delim_whitespace=True)
z = data['zHD'].values
mu_obs = data['m_b_corr'].values

# Load covariance
with open('Pantheon+SH0ES_STAT+SYS.cov', 'r') as f:
    n = int(f.readline().strip())
    cov_flat = np.array([float(x) for line in f for x in line.split()])
    cov = cov_flat.reshape(n, n)

# Invert for chi-squared
cov_inv = np.linalg.inv(cov)
```

### Redshift Cuts

Apply statistical homogeneity scale cuts as in Seifert et al. 2024:
- z_min = 0.033 (primary)
- z_min = 0.05 (robustness check)
- z_min = 0.075 (upper bound)

```python
mask = z >= z_min
z_cut = z[mask]
mu_cut = mu_obs[mask]
cov_cut = cov[np.ix_(mask, mask)]
```

---

## MODEL IMPLEMENTATIONS

### Version Constants

Add these to your implementation for tracking:

```python
MODEL_VERSIONS = {
    'LCDM': '1.0',
    'Timescape': '1.0', 
    'DeltaC_Fitted': '1.1',
    'DeltaC_Derived': '1.0',
    'Framework': '1.2'
}

THEORY_VERSION = 'Delta-C-v1.1'
DOSSIER_VERSION = '1.2'
```

### Model 1: ΛCDM (Baseline) — v1.0

```python
import numpy as np
from scipy.integrate import quad

C_KMS = 299792.458  # km/s

class LCDM:
    def __init__(self, H0=70.0, Omega_m=0.3):
        self.H0 = H0
        self.Omega_m = Omega_m
        self.name = "LCDM"
        self.n_params = 2  # Omega_m, H0 (or 1 if marginalizing over M)
    
    def E(self, z):
        """Dimensionless Hubble parameter"""
        return np.sqrt(self.Omega_m * (1+z)**3 + (1 - self.Omega_m))
    
    def luminosity_distance(self, z):
        """D_L in Mpc"""
        integrand = lambda zp: 1.0 / self.E(zp)
        result, _ = quad(integrand, 0, z, epsrel=1e-8)
        return (1 + z) * (C_KMS / self.H0) * result
    
    def distance_modulus(self, z):
        """μ = 5 log10(D_L/Mpc) + 25"""
        d_L = self.luminosity_distance(z)
        return 5 * np.log10(d_L) + 25
```

**Expected Results (Pantheon+ only)**:
- Ω_m = 0.334 ± 0.018
- H_0 = 73.5 ± 1.1 km/s/Mpc (with SH0ES)
- χ²/dof ≈ 1.0

### Model 2: Timescape — v1.0

**Key Parameters**:
- f_v0: Present void fraction (~0.695)
- H̄_0: Bare (volume-average) Hubble constant (~50 km/s/Mpc)
- γ̄_0: Lapse function at present

**Core Equations**:
```python
class Timescape:
    def __init__(self, f_v0=0.695, H0_bare=50.0):
        self.f_v0 = f_v0
        self.H0_bare = H0_bare
        self.name = "Timescape"
        self.n_params = 2
        self._update_derived()
    
    def _update_derived(self):
        # Lapse function: γ² = 2(1-f_v)/(2-f_v)
        self.gamma_0 = np.sqrt(2 * (1 - self.f_v0) / (2 - self.f_v0))
        # Dressed Hubble constant (what we measure locally)
        self.H0_dressed = self.H0_bare / self.gamma_0
    
    def f_v(self, z):
        """Void fraction evolution (tracker solution)"""
        # Simplified: f_v ~ f_v0 * a^(3/2) = f_v0 / (1+z)^(3/2)
        return self.f_v0 / (1 + z)**1.5
    
    def gamma(self, z):
        """Lapse function at redshift z"""
        fv = self.f_v(z)
        if fv >= 1:
            return 0.01
        return np.sqrt(2 * (1 - fv) / (2 - fv))
    
    def luminosity_distance(self, z):
        """Timescape luminosity distance"""
        # Full implementation requires numerical integration
        # See arXiv:0909.0749 for complete equations
        # Use Lane et al. code for production: github.com/ZacharyLane1204/SNe-PantheonPlus-Analysis
        pass
```

**Expected Results** (Seifert et al. 2024):
- f_v0 = 0.695 (+0.041/-0.051)
- ln(Bayes factor) > 5 vs ΛCDM ("decisive" evidence)

**CRITICAL**: Use the Lane et al. implementation from:
https://github.com/ZacharyLane1204/SNe-PantheonPlus-Analysis

### Model 3: Delta C Fitted — v1.1

**Core Innovation**: Derive c from Timescape's γ

```python
class DeltaC:
    """
    Variable speed of light derived from time dilation.
    
    If Timescape is correct that γ(z) varies between voids and walls,
    and c = distance/time, then c must vary as:
    
    c(z) = c_0 × (γ(z)/γ_0)^α
    
    where α is the coupling strength (0 = constant c, 1 = full coupling)
    """
    
    def __init__(self, H0=70.0, Omega_m=0.28, f_v0=0.76, alpha=0.25):
        self.H0 = H0
        self.Omega_m = Omega_m
        self.f_v0 = f_v0
        self.alpha = alpha  # c-γ coupling exponent
        self.name = "DeltaC"
        self.n_params = 4
        self._update_derived()
    
    def _update_derived(self):
        self.gamma_0 = np.sqrt(2 * (1 - self.f_v0) / (2 - self.f_v0))
    
    def gamma(self, z):
        """Time dilation from Timescape formalism"""
        fv = self.f_v0 / (1 + z)**1.5
        if fv >= 1:
            return 0.01
        return np.sqrt(2 * (1 - fv) / (2 - fv))
    
    def c_effective(self, z):
        """Speed of light at redshift z"""
        return C_KMS * (self.gamma(z) / self.gamma_0)**self.alpha
    
    def delta_c_percent(self, z):
        """Percentage change in c from local value"""
        return (self.c_effective(z) / C_KMS - 1) * 100
    
    def luminosity_distance(self, z):
        """Modified luminosity distance with variable c"""
        def integrand(zp):
            c_eff = self.c_effective(zp)
            E = np.sqrt(self.Omega_m * (1+zp)**3 + (1 - self.Omega_m))
            return c_eff / (self.H0 * E)
        
        result, _ = quad(integrand, 0, z, epsrel=1e-8)
        c_ratio = self.c_effective(z) / C_KMS
        return (1 + z) * result * c_ratio
    
    def distance_modulus(self, z):
        d_L = self.luminosity_distance(z)
        if d_L <= 0:
            return 50.0
        return 5 * np.log10(d_L) + 25
    
    def hubble_tension_prediction(self):
        """
        Key prediction: Hubble tension from c miscalibration
        
        If c(local) ≠ c(CMB), then measurements at different epochs
        will give different H0 even for the same expansion rate.
        """
        z_CMB = 1089
        c_ratio = C_KMS / self.c_effective(z_CMB)  # c_local / c_CMB
        
        H0_CMB = 67.4  # Planck
        H0_predicted_local = H0_CMB / c_ratio
        
        return {
            'c_local_over_c_CMB': c_ratio,
            'H0_CMB': H0_CMB,
            'H0_local_predicted': H0_predicted_local,
            'H0_local_measured': 73.04,  # SH0ES
        }
```

**Key Predictions to Test**:
1. Best-fit α should be ~0.2-0.3 to explain Hubble tension
2. c at CMB era was 10-15% higher than today
3. Hubble tension resolved if H0_predicted ≈ 73 km/s/Mpc

### Model 4: Delta C Derived (Self-Consistent) — v1.0

**Core Principle**: c is NOT fitted—it's calculated directly from γ

```python
class DeltaC_Derived:
    """
    Self-consistent Delta C: c derived from Timescape's γ
    
    If γ = dt_wall / dt_void, and c = distance/time,
    then c must scale with γ. No free coupling parameter.
    
    c(z) = c_0 × γ(z) / γ_0
    
    This is the theoretically consistent version.
    """
    
    def __init__(self, H0=70.0, Omega_m=0.28, f_v0=0.76):
        self.H0 = H0
        self.Omega_m = Omega_m
        self.f_v0 = f_v0
        # NO alpha parameter - c is derived, not fitted
        self.name = "DeltaC_Derived"
        self.n_params = 3  # One fewer than fitted version
        self._update_derived()
    
    def _update_derived(self):
        self.gamma_0 = np.sqrt(2 * (1 - self.f_v0) / (2 - self.f_v0))
    
    def gamma(self, z):
        """Time dilation from Timescape formalism"""
        fv = self.f_v0 / (1 + z)**1.5
        if fv >= 1:
            return 0.01
        return np.sqrt(2 * (1 - fv) / (2 - fv))
    
    def c_effective(self, z):
        """
        Speed of light DERIVED from γ (not fitted)
        
        Physical reasoning:
        - γ = dt_wall / dt_void (clocks in walls run slower)
        - c = distance / time
        - If we're in a wall, our time runs slow, so we measure higher c
        - c_local = c_void × γ
        """
        return C_KMS * (self.gamma(z) / self.gamma_0)
    
    def delta_c_percent(self, z):
        """Percentage change in c from local value"""
        return (self.c_effective(z) / C_KMS - 1) * 100
    
    def luminosity_distance(self, z):
        """Modified luminosity distance with derived variable c"""
        def integrand(zp):
            c_eff = self.c_effective(zp)
            E = np.sqrt(self.Omega_m * (1+zp)**3 + (1 - self.Omega_m))
            return c_eff / (self.H0 * E)
        
        result, _ = quad(integrand, 0, z, epsrel=1e-8)
        c_ratio = self.c_effective(z) / C_KMS
        return (1 + z) * result * c_ratio
    
    def distance_modulus(self, z):
        d_L = self.luminosity_distance(z)
        if d_L <= 0:
            return 50.0
        return 5 * np.log10(d_L) + 25
    
    def hubble_tension_prediction(self):
        """
        Self-consistent Hubble tension prediction
        No free parameters to tune - prediction is fixed by f_v0
        """
        z_CMB = 1089
        c_ratio = C_KMS / self.c_effective(z_CMB)
        
        H0_CMB = 67.4
        H0_predicted_local = H0_CMB / c_ratio
        
        return {
            'c_local_over_c_CMB': c_ratio,
            'H0_CMB': H0_CMB,
            'H0_local_predicted': H0_predicted_local,
            'H0_local_measured': 73.04,
            'tension_resolved': abs(H0_predicted_local - 73.04) < 3.0
        }
```

**Why This Version Matters**:
- **Fewer parameters** (3 vs 4) → BIC favors it if fit is comparable
- **No tuning** — c variation is predicted, not fitted
- **Falsifiable** — if H0 prediction is wrong, theory is wrong
- **Self-consistent** — same physics determines both γ and c

---

## STATISTICAL METHODS

### Chi-Squared with Full Covariance

```python
def chi_squared(model, z, mu_obs, cov_inv, params):
    """
    χ² = Δμᵀ C⁻¹ Δμ
    where Δμ = μ_obs - μ_model
    """
    model.set_params(params)
    mu_model = np.array([model.distance_modulus(zi) for zi in z])
    delta = mu_obs - mu_model
    return delta @ cov_inv @ delta
```

### Marginalizing Over M_B

The absolute magnitude M_B is degenerate with H0. Marginalize analytically:

```python
def chi_squared_marginalized(model, z, mu_obs, cov_inv, params):
    """
    Analytically marginalize over nuisance parameter M_B
    """
    model.set_params(params)
    mu_model = np.array([model.distance_modulus(zi) for zi in z])
    delta = mu_obs - mu_model
    
    # Analytical marginalization
    ones = np.ones(len(z))
    A = ones @ cov_inv @ ones
    B = ones @ cov_inv @ delta
    C = delta @ cov_inv @ delta
    
    return C - B**2 / A
```

### Bayesian Evidence (Nested Sampling)

Use `dynesty` for pure Python or `PyMultiNest` for speed:

```python
import dynesty

def run_nested_sampling(model_class, z, mu_obs, cov_inv, prior_bounds):
    """
    Returns log-evidence and parameter posteriors
    """
    ndim = len(prior_bounds)
    
    def log_likelihood(params):
        return -0.5 * chi_squared_marginalized(model_class(), z, mu_obs, cov_inv, params)
    
    def prior_transform(u):
        """Unit cube → parameter space"""
        return [lo + (hi - lo) * ui for ui, (lo, hi) in zip(u, prior_bounds)]
    
    sampler = dynesty.DynamicNestedSampler(log_likelihood, prior_transform, ndim)
    sampler.run_nested()
    
    return sampler.results

# Bayes factor = exp(ln Z_1 - ln Z_2)
# ln(B) > 5 is "decisive" evidence
```

### Information Criteria

```python
def compute_IC(chi2_min, n_params, n_data):
    """AIC and BIC"""
    log_L = -0.5 * chi2_min
    AIC = 2 * n_params - 2 * log_L
    BIC = n_params * np.log(n_data) - 2 * log_L
    return AIC, BIC
```

---

## VALIDATION BENCHMARKS

After fitting, compare to these published values:

| Model | Parameter | Published Value | Source |
|-------|-----------|-----------------|--------|
| ΛCDM | Ω_m | 0.334 ± 0.018 | Brout+ 2022 |
| ΛCDM | χ²/dof | ~1.0 | Brout+ 2022 |
| Timescape | f_v0 | 0.695 (+0.041/-0.051) | Seifert+ 2024 |
| Timescape | γ_0 | 1.348 ± 0.021 | Wiltshire 2009 |
| Timescape | ln(B) vs ΛCDM | > 5 | Seifert+ 2024 |

**If ΛCDM Ω_m deviates by >2σ from 0.334**, check:
- Covariance matrix loading
- Integration precision
- Redshift cuts

---

## EXECUTION SEQUENCE

```
1. Download Pantheon+ data
2. Load and validate data (check n=1701)
3. Load covariance matrix (check shape 1701×1701)
4. Apply redshift cut z > 0.033
5. Fit ΛCDM → validate Ω_m ≈ 0.334
6. Fit Timescape → validate f_v0 ≈ 0.695
7. Fit Delta C (fitted) → report best-fit α
8. Fit Delta C (derived) → compare with fewer params
9. Compute Bayesian evidence for all four
10. Compare: Does fitted α ≈ 1? If yes, derived version is correct
11. Compute Hubble tension predictions from both Delta C versions
12. Generate comparison plots
13. Output: parameter posteriors, Bayes factors, Hubble tension analysis
```

---

## EXPECTED OUTCOMES

### Scenario A: α → 0 (constant c preferred)
- Standard physics confirmed
- Both Delta C versions ruled out
- Hubble tension unexplained by c variation
- ΛCDM remains best model

### Scenario B: α > 0 but α ≠ 1
- Variable c preferred
- Fitted version outperforms derived version
- Partial coupling between γ and c
- Physics is novel but mechanism unclear

### Scenario C: α ≈ 1 (derived version correct)
- Full γ-c coupling confirmed
- Derived version matches or beats fitted (fewer params)
- **Theoretical prediction validated**
- Check Hubble tension resolution

### Scenario D: Timescape fails, Delta C succeeds
- γ calculation from Timescape has issues
- But c variation still improves fit
- Need to investigate alternative γ sources

### Key Comparison Table:

| Comparison | Tests |
|------------|-------|
| ΛCDM vs Timescape | Replicates Seifert et al. 2024 |
| ΛCDM vs Delta C (fitted) | Does c variation improve fit? |
| ΛCDM vs Delta C (derived) | Does self-consistent theory work? |
| Timescape vs Delta C (fitted) | Does adding c help Timescape? |
| Delta C (fitted) vs (derived) | Is α ≈ 1? Is theory correct? |

### Hubble Tension Test

With both Delta C versions, compute:
```python
# Fitted version
dc_fitted = DeltaC(best_fit_params)
ht_fitted = dc_fitted.hubble_tension_prediction()

# Derived version (no α to fit)
dc_derived = DeltaC_Derived(f_v0=0.76, Omega_m=0.28, H0=70)
ht_derived = dc_derived.hubble_tension_prediction()

print(f"Fitted: H0 predicted = {ht_fitted['H0_local_predicted']:.1f}")
print(f"Derived: H0 predicted = {ht_derived['H0_local_predicted']:.1f}")
print(f"Measured: H0 = 73.04 ± 1.04")
```

**Success criterion**: |H0_predicted - 73| < 3 km/s/Mpc for EITHER version

---

## DELIVERABLES

1. **Parameter fits** for all three models
2. **Bayesian evidence** comparison table
3. **Hubble tension** prediction from Delta C
4. **c(z) variation** plot showing δc/c vs z
5. **Corner plots** of parameter posteriors
6. **Residual plots** (data - model) vs z

---

## COMPUTATIONAL REQUIREMENTS

```
Python 3.8+
numpy >= 1.20
scipy >= 1.7
pandas >= 1.3
matplotlib >= 3.4
emcee >= 3.1 (MCMC)
dynesty >= 2.0 (nested sampling)
corner >= 2.2 (plotting)
```

**Runtime estimates**:
- Single model fit: 1-2 minutes
- Full MCMC (10,000 steps): 30-60 minutes per model
- Nested sampling: 2-6 hours per model
- Complete analysis: 12-24 hours on laptop

---

## CHANGELOG

### v1.2 (2026-01-09)
- Added Delta C Derived (self-consistent) model
- Four-model comparison framework
- Version tracking added

### v1.1 (2026-01-09)
- Unified Timescape γ with Delta C c variation
- Added Hubble tension prediction
- Refined c(z) formulation

### v1.0 (2026-01-09)
- Initial three-model framework
- Basic ΛCDM, Timescape, Delta C implementations

---

## CONTACT & ATTRIBUTION

**Theory Development**: JP / Epiphyte Corp  
**Document Version**: 1.2  
**Theory Version**: Delta-C-v1.1  

**Reference Papers**:
- Timescape: arXiv:0709.0732, arXiv:0909.0749, arXiv:2412.15143
- VSL: arXiv:astro-ph/9811018 (Magueijo), arXiv:2412.05262
- Pantheon+: arXiv:2112.03863, arXiv:2202.04077

---

*Document generated: 2026-01-09*  
*Framework version: 1.2*  
*Theory iteration: Delta-C-v1.1*`