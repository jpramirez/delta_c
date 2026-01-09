# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a cosmology research project implementing a **four-model comparison framework** for testing cosmological models against Type Ia supernova data (Pantheon+). The project tests novel "Delta C" theories proposing variable speed of light alongside standard ΛCDM and Timescape models.

## Core Models

1. **ΛCDM** - Standard cosmological model with dark energy
2. **Timescape** - Inhomogeneous cosmology without dark energy (Wiltshire formalism)
3. **Delta C Fitted** - Variable c with fitted coupling parameter α
4. **Delta C Derived** - Variable c derived directly from time dilation γ (α=1 fixed)

## Key Commands

### Data Setup
```bash
# Download Pantheon+ supernova data
git clone https://github.com/PantheonPlusSH0ES/DataRelease.git
cd DataRelease/Pantheon+_Data/4_DISTANCES_AND_COVAR/
```

### Python Dependencies
```bash
pip install numpy scipy pandas matplotlib emcee dynesty corner
```

### Running Analysis
No specific run scripts exist yet. Models should be implemented following the patterns in README.md sections:
- Model 1: ΛCDM (lines 149-177)
- Model 2: Timescape (lines 184-225) - use Lane et al. GitHub implementation
- Model 3: Delta C Fitted (lines 234-314)  
- Model 4: Delta C Derived (lines 321-408)

## Architecture & Key Concepts

### Theory Foundation
- **Core Innovation**: If Timescape's time dilation γ(z) varies, then c must vary (c = distance/time)
- Two Delta C versions test whether coupling parameter α is fitted or derived (α=1)
- Success criterion: Resolving Hubble tension (H0 prediction within 3 km/s/Mpc of 73.04)

### Data Processing Pipeline
1. Load Pantheon+ data (`Pantheon+SH0ES.dat`, 1701 SNe)
2. Load covariance matrix (`Pantheon+SH0ES_STAT+SYS.cov`)
3. Apply redshift cuts (z > 0.033 primary)
4. Fit models using chi-squared with full covariance
5. Compute Bayesian evidence via nested sampling
6. Compare models via Bayes factors and information criteria

### Statistical Methods
- **Chi-squared**: Full covariance matrix approach (lines 420-432)
- **Marginalization**: Analytical marginalization over M_B (lines 434-454)
- **Bayesian Evidence**: Nested sampling with dynesty/PyMultiNest (lines 456-483)
- **Information Criteria**: AIC/BIC calculation (lines 485-494)

### Validation Benchmarks
Expected ΛCDM results to validate implementation:
- Ω_m = 0.334 ± 0.018
- H0 = 73.5 ± 1.1 km/s/Mpc (with SH0ES)
- χ²/dof ≈ 1.0

### Critical Implementation Notes
- **Timescape**: Must use Lane et al. implementation from https://github.com/ZacharyLane1204/SNe-PantheonPlus-Analysis
- **Integration precision**: Use `epsrel=1e-8` for numerical integration
- **Covariance**: Must properly handle 1701×1701 matrix inversion
- **Version tracking**: Use MODEL_VERSIONS dict (lines 135-145)

## Expected Outcomes

Four scenarios based on fitted α value:
- **α → 0**: Standard physics confirmed, ΛCDM best
- **α > 0, α ≠ 1**: Variable c preferred but mechanism unclear
- **α ≈ 1**: Derived version correct, theoretical prediction validated
- **Timescape fails, Delta C succeeds**: Need alternative γ source

## File Status

Currently only README.md exists. Implementation files mentioned in README are planned but not yet created:
- `delta_c_cosmology.py` - Original three-model framework
- `unified_delta_c.py` - Timescape-Delta C unification
- `validation.py` - Benchmark validation framework