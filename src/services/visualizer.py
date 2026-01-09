"""
Visualization Service for Cosmological Model Results
Creates plots for Hubble diagrams, residuals, parameter distributions, etc.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import logging
import corner

from ..models.cosmology_models import create_model

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

logger = logging.getLogger(__name__)


class ModelVisualizer:
    """Creates visualizations for cosmological model analysis"""
    
    # Color scheme for models
    MODEL_COLORS = {
        'LCDM': '#1f77b4',
        'Timescape': '#ff7f0e',
        'DeltaC_Fitted': '#2ca02c',
        'DeltaC_Derived': '#d62728'
    }
    
    # Model display names
    MODEL_LABELS = {
        'LCDM': 'ΛCDM',
        'Timescape': 'Timescape',
        'DeltaC_Fitted': 'Delta C (fitted α)',
        'DeltaC_Derived': 'Delta C (α=1)'
    }
    
    def __init__(
        self,
        z_data: np.ndarray,
        mu_data: np.ndarray,
        results_dir: str = "results"
    ):
        """
        Initialize visualizer
        
        Args:
            z_data: Redshift array
            mu_data: Distance modulus array
            results_dir: Directory to save plots
        """
        self.z_data = z_data
        self.mu_data = mu_data
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(exist_ok=True)
        
    def plot_hubble_diagram(
        self,
        model_results: Dict[str, Dict],
        save_name: str = "hubble_diagram.png",
        show_data: bool = True,
        z_range: Optional[Tuple[float, float]] = None
    ) -> Path:
        """
        Plot Hubble diagram with model fits
        
        Args:
            model_results: Dictionary of model names to fitting results
            save_name: Filename for saved plot
            show_data: Whether to show data points
            z_range: Optional redshift range for model curves
            
        Returns:
            Path to saved plot
        """
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Plot data points
        if show_data:
            ax.scatter(
                self.z_data, self.mu_data,
                c='gray', s=2, alpha=0.3,
                label=f'Pantheon+ ({len(self.z_data)} SNe)',
                zorder=1
            )
        
        # Determine z range for model curves
        if z_range is None:
            z_min = max(0.01, self.z_data.min())
            z_max = min(2.0, self.z_data.max() * 1.2)
        else:
            z_min, z_max = z_range
        z_model = np.logspace(np.log10(z_min), np.log10(z_max), 200)
        
        # Plot model curves
        for model_name, result in model_results.items():
            if not result or 'best_params' not in result:
                continue
                
            # Create model with best-fit parameters
            model = create_model(model_name, **result['best_params'])
            mu_model = model.distance_modulus(z_model)
            
            # Get chi2/dof for label
            chi2_dof = result.get('chi2_dof', np.nan)
            
            ax.plot(
                z_model, mu_model,
                color=self.MODEL_COLORS.get(model_name, 'black'),
                linewidth=2,
                label=f"{self.MODEL_LABELS.get(model_name, model_name)} (χ²/dof={chi2_dof:.3f})",
                zorder=2
            )
        
        ax.set_xlabel('Redshift z', fontsize=12)
        ax.set_ylabel('Distance Modulus μ', fontsize=12)
        ax.set_title('Hubble Diagram: Type Ia Supernovae', fontsize=14, fontweight='bold')
        ax.set_xscale('log')
        ax.grid(True, alpha=0.3)
        ax.legend(loc='lower right', fontsize=10)
        
        # Set x-axis limits
        ax.set_xlim(z_min, z_max)
        
        plt.tight_layout()
        
        # Save plot
        save_path = self.results_dir / save_name
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Saved Hubble diagram to {save_path}")
        return save_path
    
    def plot_residuals(
        self,
        model_results: Dict[str, Dict],
        save_name: str = "residuals.png",
        reference_model: Optional[str] = None
    ) -> Path:
        """
        Plot residuals (data - model) vs redshift
        
        Args:
            model_results: Dictionary of model names to fitting results
            save_name: Filename for saved plot
            reference_model: Optional reference model to subtract
            
        Returns:
            Path to saved plot
        """
        n_models = len(model_results)
        fig, axes = plt.subplots(n_models, 1, figsize=(12, 3*n_models), sharex=True)
        
        if n_models == 1:
            axes = [axes]
        
        # Calculate reference if specified
        reference_mu = None
        if reference_model and reference_model in model_results:
            ref_result = model_results[reference_model]
            if ref_result and 'best_params' in ref_result:
                ref_model = create_model(reference_model, **ref_result['best_params'])
                reference_mu = ref_model.distance_modulus(self.z_data)
        
        # Plot residuals for each model
        for idx, (model_name, result) in enumerate(model_results.items()):
            ax = axes[idx]
            
            if not result or 'best_params' not in result:
                continue
            
            # Calculate model predictions
            model = create_model(model_name, **result['best_params'])
            mu_model = model.distance_modulus(self.z_data)
            
            # Calculate residuals
            if reference_mu is not None and model_name != reference_model:
                residuals = self.mu_data - mu_model - (self.mu_data - reference_mu)
                ylabel = f'Δμ relative to {self.MODEL_LABELS.get(reference_model, reference_model)}'
            else:
                residuals = self.mu_data - mu_model
                ylabel = 'Δμ (data - model)'
            
            # Plot residuals
            ax.scatter(
                self.z_data, residuals,
                c=self.MODEL_COLORS.get(model_name, 'black'),
                s=1, alpha=0.5
            )
            
            # Add zero line
            ax.axhline(y=0, color='black', linestyle='--', alpha=0.5)
            
            # Add RMS info
            rms = np.sqrt(np.mean(residuals**2))
            ax.text(
                0.98, 0.95,
                f'RMS = {rms:.3f}',
                transform=ax.transAxes,
                ha='right', va='top',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8)
            )
            
            ax.set_ylabel(ylabel, fontsize=10)
            ax.set_title(
                f'{self.MODEL_LABELS.get(model_name, model_name)} Residuals',
                fontsize=11
            )
            ax.grid(True, alpha=0.3)
            ax.set_xscale('log')
        
        axes[-1].set_xlabel('Redshift z', fontsize=12)
        
        plt.suptitle('Model Residuals', fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        # Save plot
        save_path = self.results_dir / save_name
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Saved residuals plot to {save_path}")
        return save_path
    
    def plot_c_variation(
        self,
        model_name: str,
        result: Dict,
        save_name: str = "c_variation.png"
    ) -> Path:
        """
        Plot speed of light variation for Delta C models
        
        Args:
            model_name: Name of Delta C model
            result: Fitting result with best parameters
            save_name: Filename for saved plot
            
        Returns:
            Path to saved plot
        """
        if model_name not in ['DeltaC_Fitted', 'DeltaC_Derived']:
            raise ValueError(f"c variation only available for Delta C models, not {model_name}")
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
        
        # Create model with best-fit parameters
        best_params = result.get('best_params', {})
        model = create_model(model_name, **best_params)
        
        # Generate redshift arrays
        z_local = np.linspace(0, 2, 200)
        z_cosmic = np.logspace(0, 3.1, 200)  # Up to z=1100 (CMB)
        
        # Calculate c variation
        delta_c_local = model.delta_c_percent(z_local)
        delta_c_cosmic = model.delta_c_percent(z_cosmic)
        
        # Plot 1: Local universe (z < 2)
        ax1.plot(z_local, delta_c_local, 'b-', linewidth=2)
        ax1.axhline(y=0, color='black', linestyle='--', alpha=0.5)
        ax1.fill_between(z_local, 0, delta_c_local, alpha=0.3)
        
        # Add key redshift markers
        z_markers = [0.1, 0.5, 1.0, 1.5]
        for z_mark in z_markers:
            delta_c_mark = model.delta_c_percent(z_mark)
            ax1.plot(z_mark, delta_c_mark, 'ro', markersize=8)
            ax1.annotate(
                f'z={z_mark}\nΔc/c={delta_c_mark:.2f}%',
                xy=(z_mark, delta_c_mark),
                xytext=(10, 10),
                textcoords='offset points',
                fontsize=9,
                bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7)
            )
        
        ax1.set_xlabel('Redshift z', fontsize=12)
        ax1.set_ylabel('Δc/c (%)', fontsize=12)
        ax1.set_title('Speed of Light Variation: Local Universe', fontsize=13)
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Cosmic evolution (log scale, up to CMB)
        ax2.semilogx(z_cosmic, delta_c_cosmic, 'r-', linewidth=2)
        ax2.axhline(y=0, color='black', linestyle='--', alpha=0.5)
        ax2.fill_between(z_cosmic, 0, delta_c_cosmic, alpha=0.3, color='red')
        
        # Mark CMB epoch
        z_cmb = 1089
        delta_c_cmb = model.delta_c_percent(z_cmb)
        ax2.plot(z_cmb, delta_c_cmb, 'ko', markersize=10)
        ax2.annotate(
            f'CMB (z={z_cmb})\nΔc/c={delta_c_cmb:.1f}%',
            xy=(z_cmb, delta_c_cmb),
            xytext=(-60, -30),
            textcoords='offset points',
            fontsize=10,
            fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='cyan', alpha=0.8),
            arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0.3')
        )
        
        ax2.set_xlabel('Redshift z (log scale)', fontsize=12)
        ax2.set_ylabel('Δc/c (%)', fontsize=12)
        ax2.set_title('Speed of Light Variation: Cosmic Evolution', fontsize=13)
        ax2.grid(True, alpha=0.3)
        
        # Add model info
        if model_name == 'DeltaC_Fitted':
            alpha = best_params.get('alpha', 0)
            info_text = f'Model: {self.MODEL_LABELS[model_name]}\nα = {alpha:.3f}'
        else:
            info_text = f'Model: {self.MODEL_LABELS[model_name]}\nα = 1 (fixed)'
        
        fig.text(
            0.98, 0.98, info_text,
            ha='right', va='top',
            fontsize=11,
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8)
        )
        
        # Add Hubble tension prediction
        ht = model.hubble_tension_prediction()
        ht_text = (
            f"Hubble Tension Prediction:\n"
            f"H₀(local) = {ht['H0_local_predicted']:.1f} km/s/Mpc\n"
            f"H₀(measured) = 73.04 km/s/Mpc\n"
            f"Tension resolved: {ht['tension_resolved']}"
        )
        fig.text(
            0.02, 0.02, ht_text,
            ha='left', va='bottom',
            fontsize=10,
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.9)
        )
        
        plt.suptitle(
            'Variable Speed of Light in Delta C Cosmology',
            fontsize=14, fontweight='bold'
        )
        plt.tight_layout()
        
        # Save plot
        save_path = self.results_dir / save_name
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Saved c variation plot to {save_path}")
        return save_path
    
    def plot_corner(
        self,
        model_name: str,
        result: Dict,
        save_name: Optional[str] = None
    ) -> Optional[Path]:
        """
        Plot corner plot of parameter posteriors (requires MCMC/nested samples)
        
        Args:
            model_name: Name of model
            result: Fitting result with samples
            save_name: Filename for saved plot
            
        Returns:
            Path to saved plot or None if no samples
        """
        if 'samples' not in result or result['samples'] is None:
            logger.warning(f"No samples available for {model_name} corner plot")
            return None
        
        samples = result['samples']
        if isinstance(samples, str):  # Samples not included in response
            logger.warning("Samples not available in result")
            return None
        
        # Get parameter names
        model = create_model(model_name)
        param_names = list(model.get_param_bounds().keys())
        
        # Create labels with better formatting
        labels = []
        for name in param_names:
            if name == 'Omega_m':
                labels.append(r'$\Omega_m$')
            elif name == 'H0':
                labels.append(r'$H_0$')
            elif name == 'H0_bare':
                labels.append(r'$\bar{H}_0$')
            elif name == 'f_v0':
                labels.append(r'$f_{v0}$')
            elif name == 'alpha':
                labels.append(r'$\alpha$')
            else:
                labels.append(name)
        
        # Create corner plot
        fig = corner.corner(
            samples,
            labels=labels,
            quantiles=[0.16, 0.5, 0.84],
            show_titles=True,
            title_kwargs={"fontsize": 12},
            label_kwargs={"fontsize": 14},
            color=self.MODEL_COLORS.get(model_name, 'black'),
            truth_color='red',
            plot_contours=True,
            fill_contours=True,
            levels=[0.68, 0.95],
            smooth=1.0
        )
        
        # Add title
        fig.suptitle(
            f'{self.MODEL_LABELS.get(model_name, model_name)} Parameter Posteriors',
            fontsize=14, fontweight='bold', y=1.02
        )
        
        # Save plot
        if save_name is None:
            save_name = f"{model_name}_corner.png"
        save_path = self.results_dir / save_name
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Saved corner plot to {save_path}")
        return save_path
    
    def plot_model_comparison(
        self,
        comparison: Dict,
        save_name: str = "model_comparison.png"
    ) -> Path:
        """
        Plot model comparison summary
        
        Args:
            comparison: Model comparison dictionary
            save_name: Filename for saved plot
            
        Returns:
            Path to saved plot
        """
        fig = plt.figure(figsize=(15, 10))
        gs = gridspec.GridSpec(2, 2, figure=fig)
        
        # Extract data
        models = list(comparison['models'].keys())
        
        # Plot 1: Chi-squared per DOF
        ax1 = fig.add_subplot(gs[0, 0])
        chi2_values = [comparison['models'][m].get('chi2_dof', np.nan) for m in models]
        colors = [self.MODEL_COLORS.get(m, 'gray') for m in models]
        bars1 = ax1.bar(range(len(models)), chi2_values, color=colors, alpha=0.7)
        ax1.axhline(y=1.0, color='red', linestyle='--', label='χ²/dof = 1')
        ax1.set_xticks(range(len(models)))
        ax1.set_xticklabels([self.MODEL_LABELS.get(m, m) for m in models], rotation=45)
        ax1.set_ylabel('χ²/dof', fontsize=12)
        ax1.set_title('Goodness of Fit', fontsize=13, fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Add values on bars
        for bar, val in zip(bars1, chi2_values):
            if not np.isnan(val):
                ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                        f'{val:.3f}', ha='center', va='bottom', fontsize=9)
        
        # Plot 2: Information Criteria
        ax2 = fig.add_subplot(gs[0, 1])
        aic_values = [comparison['models'][m].get('AIC', np.nan) for m in models]
        bic_values = [comparison['models'][m].get('BIC', np.nan) for m in models]
        
        x = np.arange(len(models))
        width = 0.35
        bars2a = ax2.bar(x - width/2, aic_values, width, label='AIC', alpha=0.7)
        bars2b = ax2.bar(x + width/2, bic_values, width, label='BIC', alpha=0.7)
        
        ax2.set_xticks(x)
        ax2.set_xticklabels([self.MODEL_LABELS.get(m, m) for m in models], rotation=45)
        ax2.set_ylabel('Information Criterion', fontsize=12)
        ax2.set_title('Model Selection Criteria', fontsize=13, fontweight='bold')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Plot 3: Bayes Factors
        ax3 = fig.add_subplot(gs[1, 0])
        if comparison['bayes_factors']:
            bf_models = list(comparison['bayes_factors'].keys())
            ln_B_values = [comparison['bayes_factors'][m]['ln_B'] for m in bf_models]
            colors_bf = [self.MODEL_COLORS.get(m, 'gray') for m in bf_models]
            
            bars3 = ax3.barh(range(len(bf_models)), ln_B_values, color=colors_bf, alpha=0.7)
            
            # Add interpretation zones
            ax3.axvline(x=0, color='black', linestyle='-', linewidth=1)
            ax3.axvline(x=1, color='gray', linestyle='--', alpha=0.5)
            ax3.axvline(x=2.5, color='gray', linestyle='--', alpha=0.5)
            ax3.axvline(x=5, color='gray', linestyle='--', alpha=0.5)
            
            # Add zone labels
            ax3.text(0.5, len(bf_models)-0.5, 'Weak', ha='center', fontsize=9, alpha=0.7)
            ax3.text(1.75, len(bf_models)-0.5, 'Moderate', ha='center', fontsize=9, alpha=0.7)
            ax3.text(3.75, len(bf_models)-0.5, 'Strong', ha='center', fontsize=9, alpha=0.7)
            ax3.text(6, len(bf_models)-0.5, 'Decisive', ha='center', fontsize=9, alpha=0.7)
            
            ax3.set_yticks(range(len(bf_models)))
            ax3.set_yticklabels([self.MODEL_LABELS.get(m, m) for m in bf_models])
            ax3.set_xlabel('ln(Bayes Factor) vs ΛCDM', fontsize=12)
            ax3.set_title('Bayesian Model Comparison', fontsize=13, fontweight='bold')
            ax3.grid(True, alpha=0.3, axis='x')
            
            # Add values
            for bar, val, interp in zip(bars3, ln_B_values, 
                                        [comparison['bayes_factors'][m]['interpretation'] 
                                         for m in bf_models]):
                ax3.text(val + 0.1, bar.get_y() + bar.get_height()/2,
                        f'{val:.2f} ({interp})', va='center', fontsize=9)
        else:
            ax3.text(0.5, 0.5, 'Bayes factors not available\n(requires nested sampling)',
                    ha='center', va='center', transform=ax3.transAxes, fontsize=12)
            ax3.set_title('Bayesian Model Comparison', fontsize=13, fontweight='bold')
        
        # Plot 4: Summary Table
        ax4 = fig.add_subplot(gs[1, 1])
        ax4.axis('tight')
        ax4.axis('off')
        
        # Create ranking summary
        ranking_text = "Model Rankings:\n\n"
        for criterion, ranking in comparison.get('rankings', {}).items():
            if ranking:
                ranking_text += f"{criterion}:\n"
                for i, model in enumerate(ranking[:3], 1):  # Top 3
                    ranking_text += f"  {i}. {self.MODEL_LABELS.get(model, model)}\n"
                ranking_text += "\n"
        
        ax4.text(0.1, 0.9, ranking_text, transform=ax4.transAxes,
                fontsize=11, verticalalignment='top', fontfamily='monospace')
        ax4.set_title('Model Rankings', fontsize=13, fontweight='bold')
        
        plt.suptitle('Cosmological Model Comparison', fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        # Save plot
        save_path = self.results_dir / save_name
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Saved comparison plot to {save_path}")
        return save_path


if __name__ == "__main__":
    # Test visualization with synthetic data
    import sys
    sys.path.append(str(Path(__file__).parent.parent.parent))
    
    # Create synthetic data
    np.random.seed(42)
    z = np.linspace(0.01, 1.0, 100)
    mu = 42.5 + 5 * np.log10(z) + np.random.normal(0, 0.1, 100)
    
    # Create visualizer
    viz = ModelVisualizer(z, mu)
    
    # Create dummy results
    dummy_results = {
        'LCDM': {
            'best_params': {'H0': 70, 'Omega_m': 0.3},
            'chi2_dof': 1.05
        },
        'DeltaC_Fitted': {
            'best_params': {'H0': 70, 'Omega_m': 0.28, 'f_v0': 0.76, 'alpha': 0.25},
            'chi2_dof': 0.98
        }
    }
    
    # Test plots
    print("Generating test plots...")
    viz.plot_hubble_diagram(dummy_results)
    viz.plot_residuals(dummy_results)
    viz.plot_c_variation('DeltaC_Fitted', dummy_results['DeltaC_Fitted'])
    print("Test plots saved to results/")