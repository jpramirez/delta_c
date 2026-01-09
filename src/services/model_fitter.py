"""
Model Fitting Service with Statistical Methods
Implements chi-squared fitting, MCMC, and Bayesian evidence calculation
"""

import numpy as np
from scipy.optimize import minimize
from typing import Dict, Tuple, Optional, List, Any
import logging
import json
from pathlib import Path
import emcee
import dynesty
from dynesty import utils as dyfunc

from ..models.cosmology_models import CosmologyModel, create_model

logger = logging.getLogger(__name__)


class ModelFitter:
    """Fits cosmological models to supernova data"""
    
    def __init__(
        self,
        z_data: np.ndarray,
        mu_data: np.ndarray,
        cov_inv: np.ndarray,
        results_dir: str = "results"
    ):
        """
        Initialize model fitter
        
        Args:
            z_data: Redshift array
            mu_data: Distance modulus array
            cov_inv: Inverse covariance matrix
            results_dir: Directory to save results
        """
        self.z_data = z_data
        self.mu_data = mu_data
        self.cov_inv = cov_inv
        self.n_data = len(z_data)
        
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(exist_ok=True)
        
        self.results = {}
        
    def chi_squared(
        self, 
        model: CosmologyModel, 
        params: Dict[str, float]
    ) -> float:
        """
        Calculate chi-squared statistic
        
        χ² = Δμᵀ C⁻¹ Δμ where Δμ = μ_obs - μ_model
        
        Args:
            model: Cosmology model
            params: Model parameters
            
        Returns:
            Chi-squared value
        """
        model.set_params(**params)
        mu_model = model.distance_modulus(self.z_data)
        delta = self.mu_data - mu_model
        return float(delta @ self.cov_inv @ delta)
    
    def chi_squared_marginalized(
        self,
        model: CosmologyModel,
        params: Dict[str, float]
    ) -> float:
        """
        Calculate chi-squared with analytical marginalization over M_B
        
        Args:
            model: Cosmology model
            params: Model parameters
            
        Returns:
            Marginalized chi-squared value
        """
        model.set_params(**params)
        mu_model = model.distance_modulus(self.z_data)
        delta = self.mu_data - mu_model
        
        # Analytical marginalization
        ones = np.ones(self.n_data)
        A = ones @ self.cov_inv @ ones
        B = ones @ self.cov_inv @ delta
        C = delta @ self.cov_inv @ delta
        
        return float(C - B**2 / A)
    
    def fit_model(
        self,
        model_name: str,
        initial_params: Optional[Dict[str, float]] = None,
        method: str = 'minimize',
        marginalize_MB: bool = True
    ) -> Dict:
        """
        Fit a cosmological model to the data
        
        Args:
            model_name: Name of model to fit
            initial_params: Initial parameter guesses
            method: Fitting method ('minimize', 'mcmc', 'nested')
            marginalize_MB: Whether to marginalize over M_B
            
        Returns:
            Fitting results dictionary
        """
        logger.info(f"Fitting {model_name} using {method}")
        
        # Create model
        model = create_model(model_name, **(initial_params or {}))
        
        # Choose chi-squared function
        chi2_func = (self.chi_squared_marginalized if marginalize_MB 
                    else self.chi_squared)
        
        if method == 'minimize':
            result = self._fit_minimize(model, chi2_func)
        elif method == 'mcmc':
            result = self._fit_mcmc(model, chi2_func)
        elif method == 'nested':
            result = self._fit_nested(model, chi2_func)
        else:
            raise ValueError(f"Unknown fitting method: {method}")
            
        # Store results
        self.results[model_name] = result
        
        # Save results to file
        self._save_results(model_name, result)
        
        return result
    
    def _fit_minimize(
        self,
        model: CosmologyModel,
        chi2_func: callable
    ) -> Dict:
        """
        Fit using scipy.optimize.minimize
        
        Args:
            model: Cosmology model
            chi2_func: Chi-squared function
            
        Returns:
            Fitting results
        """
        # Get parameter bounds
        param_bounds = model.get_param_bounds()
        param_names = list(param_bounds.keys())
        bounds = [param_bounds[p] for p in param_names]
        
        # Initial guess (middle of bounds)
        x0 = [(b[0] + b[1]) / 2 for b in bounds]
        
        # Objective function
        def objective(x):
            params = {name: val for name, val in zip(param_names, x)}
            return chi2_func(model, params)
        
        # Minimize
        result = minimize(
            objective,
            x0,
            method='L-BFGS-B',
            bounds=bounds
        )
        
        # Calculate statistics
        chi2_min = result.fun
        dof = self.n_data - len(param_names)
        chi2_dof = chi2_min / dof
        
        # AIC and BIC
        log_L = -0.5 * chi2_min
        AIC = 2 * len(param_names) - 2 * log_L
        BIC = len(param_names) * np.log(self.n_data) - 2 * log_L
        
        # Best-fit parameters
        best_params = {name: val for name, val in zip(param_names, result.x)}
        
        return {
            'method': 'minimize',
            'best_params': best_params,
            'chi2_min': chi2_min,
            'dof': dof,
            'chi2_dof': chi2_dof,
            'AIC': AIC,
            'BIC': BIC,
            'success': result.success,
            'message': result.message
        }
    
    def _fit_mcmc(
        self,
        model: CosmologyModel,
        chi2_func: callable,
        nwalkers: int = 32,
        nsteps: int = 5000
    ) -> Dict:
        """
        Fit using MCMC (emcee)
        
        Args:
            model: Cosmology model
            chi2_func: Chi-squared function
            nwalkers: Number of MCMC walkers
            nsteps: Number of MCMC steps
            
        Returns:
            Fitting results with posterior samples
        """
        # Get parameter info
        param_bounds = model.get_param_bounds()
        param_names = list(param_bounds.keys())
        ndim = len(param_names)
        
        # Log likelihood function
        def log_likelihood(x):
            params = {name: val for name, val in zip(param_names, x)}
            return -0.5 * chi2_func(model, params)
        
        # Log prior (uniform within bounds)
        def log_prior(x):
            for i, name in enumerate(param_names):
                lo, hi = param_bounds[name]
                if not (lo <= x[i] <= hi):
                    return -np.inf
            return 0.0
        
        # Log posterior
        def log_posterior(x):
            lp = log_prior(x)
            if not np.isfinite(lp):
                return -np.inf
            return lp + log_likelihood(x)
        
        # Initialize walkers
        pos = []
        for _ in range(nwalkers):
            p0 = []
            for name in param_names:
                lo, hi = param_bounds[name]
                p0.append(np.random.uniform(lo, hi))
            pos.append(p0)
        
        # Run MCMC
        logger.info(f"Running MCMC with {nwalkers} walkers for {nsteps} steps")
        sampler = emcee.EnsembleSampler(nwalkers, ndim, log_posterior)
        sampler.run_mcmc(pos, nsteps, progress=True)
        
        # Get samples (discard burn-in)
        burn_in = nsteps // 5
        samples = sampler.chain[:, burn_in:, :].reshape((-1, ndim))
        
        # Calculate statistics
        best_idx = np.argmax(sampler.lnprobability[:, burn_in:])
        best_params = {
            name: samples.reshape(-1, ndim)[best_idx, i]
            for i, name in enumerate(param_names)
        }
        
        chi2_min = -2 * np.max(sampler.lnprobability[:, burn_in:])
        dof = self.n_data - ndim
        
        # Parameter statistics
        param_stats = {}
        for i, name in enumerate(param_names):
            param_samples = samples[:, i]
            param_stats[name] = {
                'mean': np.mean(param_samples),
                'std': np.std(param_samples),
                'median': np.median(param_samples),
                'q16': np.percentile(param_samples, 16),
                'q84': np.percentile(param_samples, 84)
            }
        
        return {
            'method': 'mcmc',
            'best_params': best_params,
            'param_stats': param_stats,
            'chi2_min': chi2_min,
            'dof': dof,
            'chi2_dof': chi2_min / dof,
            'samples': samples,
            'acceptance_fraction': np.mean(sampler.acceptance_fraction),
            'autocorr_time': np.mean(sampler.get_autocorr_time(quiet=True))
        }
    
    def _fit_nested(
        self,
        model: CosmologyModel,
        chi2_func: callable,
        nlive: int = 500
    ) -> Dict:
        """
        Fit using nested sampling (dynesty)
        
        Args:
            model: Cosmology model
            chi2_func: Chi-squared function
            nlive: Number of live points
            
        Returns:
            Fitting results with Bayesian evidence
        """
        # Get parameter info
        param_bounds = model.get_param_bounds()
        param_names = list(param_bounds.keys())
        ndim = len(param_names)
        
        # Log likelihood function
        def log_likelihood(x):
            params = {name: val for name, val in zip(param_names, x)}
            return -0.5 * chi2_func(model, params)
        
        # Prior transform (unit cube to parameter space)
        def prior_transform(u):
            x = np.zeros(ndim)
            for i, name in enumerate(param_names):
                lo, hi = param_bounds[name]
                x[i] = lo + (hi - lo) * u[i]
            return x
        
        # Run nested sampling
        logger.info(f"Running nested sampling with {nlive} live points")
        sampler = dynesty.DynamicNestedSampler(
            log_likelihood,
            prior_transform,
            ndim,
            nlive=nlive
        )
        sampler.run_nested()
        
        # Get results
        results = sampler.results
        
        # Best-fit parameters (maximum likelihood)
        best_idx = np.argmax(results.logl)
        best_params = {
            name: results.samples[best_idx, i]
            for i, name in enumerate(param_names)
        }
        
        # Parameter statistics from posterior
        weights = np.exp(results.logwt - results.logz[-1])
        param_stats = {}
        for i, name in enumerate(param_names):
            param_samples = results.samples[:, i]
            mean = np.sum(param_samples * weights)
            var = np.sum((param_samples - mean)**2 * weights)
            param_stats[name] = {
                'mean': mean,
                'std': np.sqrt(var),
                'median': dyfunc.quantile(param_samples, 0.5, weights),
                'q16': dyfunc.quantile(param_samples, 0.16, weights),
                'q84': dyfunc.quantile(param_samples, 0.84, weights)
            }
        
        chi2_min = -2 * results.logl[best_idx]
        dof = self.n_data - ndim
        
        return {
            'method': 'nested',
            'best_params': best_params,
            'param_stats': param_stats,
            'chi2_min': chi2_min,
            'dof': dof,
            'chi2_dof': chi2_min / dof,
            'log_evidence': results.logz[-1],
            'log_evidence_err': results.logzerr[-1],
            'samples': results.samples,
            'weights': weights
        }
    
    def compare_models(
        self,
        model_names: List[str],
        reference_model: str = 'LCDM'
    ) -> Dict:
        """
        Compare multiple models using Bayes factors and information criteria
        
        Args:
            model_names: List of model names to compare
            reference_model: Reference model for Bayes factors
            
        Returns:
            Comparison results
        """
        comparison = {
            'models': {},
            'bayes_factors': {},
            'rankings': {}
        }
        
        # Collect results for each model
        for name in model_names:
            if name not in self.results:
                logger.warning(f"Model {name} not fitted yet")
                continue
                
            result = self.results[name]
            comparison['models'][name] = {
                'chi2_dof': result.get('chi2_dof'),
                'AIC': result.get('AIC'),
                'BIC': result.get('BIC'),
                'log_evidence': result.get('log_evidence')
            }
        
        # Calculate Bayes factors (if evidence available)
        if reference_model in self.results:
            ref_evidence = self.results[reference_model].get('log_evidence')
            if ref_evidence is not None:
                for name in model_names:
                    if name == reference_model:
                        continue
                    if name in self.results:
                        model_evidence = self.results[name].get('log_evidence')
                        if model_evidence is not None:
                            ln_bayes = model_evidence - ref_evidence
                            comparison['bayes_factors'][name] = {
                                'ln_B': ln_bayes,
                                'B': np.exp(ln_bayes),
                                'interpretation': self._interpret_bayes_factor(ln_bayes)
                            }
        
        # Rank models by different criteria
        for criterion in ['chi2_dof', 'AIC', 'BIC']:
            values = [
                (name, comparison['models'][name].get(criterion))
                for name in comparison['models']
                if comparison['models'][name].get(criterion) is not None
            ]
            if values:
                # Lower is better for these criteria
                values.sort(key=lambda x: x[1])
                comparison['rankings'][criterion] = [name for name, _ in values]
        
        # Rank by evidence (higher is better)
        evidence_values = [
            (name, comparison['models'][name].get('log_evidence'))
            for name in comparison['models']
            if comparison['models'][name].get('log_evidence') is not None
        ]
        if evidence_values:
            evidence_values.sort(key=lambda x: x[1], reverse=True)
            comparison['rankings']['evidence'] = [name for name, _ in evidence_values]
        
        return comparison
    
    def _interpret_bayes_factor(self, ln_B: float) -> str:
        """
        Interpret Bayes factor according to Jeffreys scale
        
        Args:
            ln_B: Natural log of Bayes factor
            
        Returns:
            Interpretation string
        """
        if ln_B < 0:
            return "Negative"
        elif ln_B < 1:
            return "Weak"
        elif ln_B < 2.5:
            return "Moderate"
        elif ln_B < 5:
            return "Strong"
        else:
            return "Decisive"
    
    def _save_results(self, model_name: str, results: Dict):
        """
        Save fitting results to file
        
        Args:
            model_name: Name of model
            results: Fitting results
        """
        # Convert numpy arrays to lists for JSON serialization
        save_dict = {}
        for key, value in results.items():
            if isinstance(value, np.ndarray):
                save_dict[key] = value.tolist()
            elif isinstance(value, (np.integer, np.floating)):
                save_dict[key] = float(value)
            else:
                save_dict[key] = value
        
        # Save to JSON
        output_file = self.results_dir / f"{model_name}_results.json"
        with open(output_file, 'w') as f:
            json.dump(save_dict, f, indent=2)
        
        logger.info(f"Saved results to {output_file}")
    
    def fit_all_models(
        self,
        method: str = 'minimize',
        marginalize_MB: bool = True
    ) -> Dict:
        """
        Fit all four cosmological models
        
        Args:
            method: Fitting method
            marginalize_MB: Whether to marginalize over M_B
            
        Returns:
            Dictionary with all results
        """
        model_names = ['LCDM', 'Timescape', 'DeltaC_Fitted', 'DeltaC_Derived']
        
        for name in model_names:
            logger.info(f"Fitting {name}...")
            self.fit_model(name, method=method, marginalize_MB=marginalize_MB)
        
        # Compare models
        comparison = self.compare_models(model_names)
        
        # Save comparison
        with open(self.results_dir / 'model_comparison.json', 'w') as f:
            json.dump(comparison, f, indent=2)
        
        return {
            'individual_results': self.results,
            'comparison': comparison
        }


if __name__ == "__main__":
    # Test with synthetic data
    logging.basicConfig(level=logging.INFO)
    
    # Create synthetic data
    np.random.seed(42)
    n_sn = 100
    z = np.linspace(0.01, 1.0, n_sn)
    
    # Generate synthetic distance moduli (ΛCDM-like)
    from ..models.cosmology_models import LCDM
    true_model = LCDM(H0=70, Omega_m=0.3)
    mu_true = true_model.distance_modulus(z)
    
    # Add noise
    sigma = 0.15
    mu_obs = mu_true + np.random.normal(0, sigma, n_sn)
    
    # Simple diagonal covariance
    cov = np.eye(n_sn) * sigma**2
    cov_inv = np.linalg.inv(cov)
    
    # Create fitter
    fitter = ModelFitter(z, mu_obs, cov_inv)
    
    # Fit models
    print("Fitting LCDM...")
    result = fitter.fit_model('LCDM', method='minimize')
    print(f"Best-fit parameters: {result['best_params']}")
    print(f"χ²/dof = {result['chi2_dof']:.3f}")
    
    print("\nFitting DeltaC_Fitted...")
    result = fitter.fit_model('DeltaC_Fitted', method='minimize')
    print(f"Best-fit parameters: {result['best_params']}")
    print(f"χ²/dof = {result['chi2_dof']:.3f}")