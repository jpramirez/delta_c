"""
Cosmological Models for Supernova Fitting
Implements ΛCDM, Timescape, and Delta C models
"""

import numpy as np
from scipy.integrate import quad
from abc import ABC, abstractmethod
from typing import Union, Dict, Tuple, Optional
import logging

logger = logging.getLogger(__name__)

# Constants
C_KMS = 299792.458  # Speed of light in km/s


class CosmologyModel(ABC):
    """Abstract base class for cosmological models"""
    
    def __init__(self, name: str):
        self.name = name
        self.params = {}
        self.param_bounds = {}
        self.n_params = 0
        
    @abstractmethod
    def luminosity_distance(self, z: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """Calculate luminosity distance at redshift z"""
        pass
    
    def distance_modulus(self, z: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """
        Calculate distance modulus μ = 5 log10(D_L/Mpc) + 25
        
        Args:
            z: Redshift(s)
            
        Returns:
            Distance modulus
        """
        d_L = self.luminosity_distance(z)
        
        # Handle edge cases
        if isinstance(d_L, np.ndarray):
            d_L = np.maximum(d_L, 1e-10)  # Avoid log of zero/negative
        else:
            d_L = max(d_L, 1e-10)
            
        return 5 * np.log10(d_L) + 25
    
    def set_params(self, **kwargs):
        """Set model parameters"""
        for key, value in kwargs.items():
            if key in self.param_bounds:
                self.params[key] = value
            else:
                logger.warning(f"Unknown parameter {key} for model {self.name}")
                
    def get_params(self) -> Dict:
        """Get current parameters"""
        return self.params.copy()
    
    def get_param_bounds(self) -> Dict[str, Tuple[float, float]]:
        """Get parameter bounds for fitting"""
        return self.param_bounds.copy()


class LCDM(CosmologyModel):
    """Standard ΛCDM cosmological model"""
    
    def __init__(self, H0: float = 70.0, Omega_m: float = 0.3):
        """
        Initialize ΛCDM model
        
        Args:
            H0: Hubble constant in km/s/Mpc
            Omega_m: Matter density parameter
        """
        super().__init__("LCDM")
        self.H0 = H0
        self.Omega_m = Omega_m
        
        self.params = {
            'H0': H0,
            'Omega_m': Omega_m
        }
        
        self.param_bounds = {
            'H0': (50.0, 100.0),
            'Omega_m': (0.0, 1.0)
        }
        
        self.n_params = 2
        
    def E(self, z: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """
        Dimensionless Hubble parameter E(z) = H(z)/H0
        
        Args:
            z: Redshift
            
        Returns:
            E(z)
        """
        return np.sqrt(self.Omega_m * (1 + z)**3 + (1 - self.Omega_m))
    
    def luminosity_distance(self, z: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """
        Calculate luminosity distance in Mpc
        
        Args:
            z: Redshift(s)
            
        Returns:
            Luminosity distance in Mpc
        """
        if isinstance(z, np.ndarray):
            return np.array([self._single_luminosity_distance(zi) for zi in z])
        else:
            return self._single_luminosity_distance(z)
            
    def _single_luminosity_distance(self, z: float) -> float:
        """Calculate luminosity distance for single redshift"""
        if z <= 0:
            return 0.0
            
        integrand = lambda zp: 1.0 / self.E(zp)
        result, _ = quad(integrand, 0, z, epsrel=1e-8)
        return (1 + z) * (C_KMS / self.H0) * result
    
    def set_params(self, **kwargs):
        """Set model parameters"""
        super().set_params(**kwargs)
        if 'H0' in kwargs:
            self.H0 = kwargs['H0']
        if 'Omega_m' in kwargs:
            self.Omega_m = kwargs['Omega_m']


class Timescape(CosmologyModel):
    """Timescape cosmological model (Wiltshire formalism)"""
    
    def __init__(self, f_v0: float = 0.695, H0_bare: float = 50.0):
        """
        Initialize Timescape model
        
        Args:
            f_v0: Present void fraction
            H0_bare: Bare (volume-average) Hubble constant
        """
        super().__init__("Timescape")
        self.f_v0 = f_v0
        self.H0_bare = H0_bare
        
        self.params = {
            'f_v0': f_v0,
            'H0_bare': H0_bare
        }
        
        self.param_bounds = {
            'f_v0': (0.5, 0.9),
            'H0_bare': (30.0, 70.0)
        }
        
        self.n_params = 2
        self._update_derived()
        
    def _update_derived(self):
        """Update derived parameters"""
        # Lapse function at present
        self.gamma_0 = np.sqrt(2 * (1 - self.f_v0) / (2 - self.f_v0))
        # Dressed Hubble constant (what we measure locally)
        self.H0_dressed = self.H0_bare / self.gamma_0
        
    def f_v(self, z: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """
        Void fraction evolution (tracker solution)
        
        Args:
            z: Redshift
            
        Returns:
            Void fraction at z
        """
        return self.f_v0 / (1 + z)**1.5
    
    def gamma(self, z: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """
        Lapse function at redshift z
        
        Args:
            z: Redshift
            
        Returns:
            Lapse function γ(z)
        """
        fv = self.f_v(z)
        
        # Handle edge cases
        if isinstance(fv, np.ndarray):
            gamma = np.zeros_like(fv)
            valid = fv < 1
            gamma[valid] = np.sqrt(2 * (1 - fv[valid]) / (2 - fv[valid]))
            gamma[~valid] = 0.01  # Small value for fv >= 1
            return gamma
        else:
            if fv >= 1:
                return 0.01
            return np.sqrt(2 * (1 - fv) / (2 - fv))
    
    def luminosity_distance(self, z: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """
        Calculate luminosity distance (simplified version)
        
        Note: Full implementation requires numerical integration of
        coupled differential equations. See arXiv:0909.0749 for details.
        For production, use Lane et al. implementation.
        
        Args:
            z: Redshift(s)
            
        Returns:
            Luminosity distance in Mpc
        """
        # Simplified approximation for testing
        # Full implementation would integrate the Timescape equations
        logger.warning(
            "Using simplified Timescape implementation. "
            "For accurate results, use Lane et al. code from "
            "github.com/ZacharyLane1204/SNe-PantheonPlus-Analysis"
        )
        
        if isinstance(z, np.ndarray):
            return np.array([self._single_luminosity_distance(zi) for zi in z])
        else:
            return self._single_luminosity_distance(z)
            
    def _single_luminosity_distance(self, z: float) -> float:
        """Simplified luminosity distance calculation"""
        if z <= 0:
            return 0.0
            
        # Simplified integral using dressed parameters
        # This is an approximation - full version needs proper integration
        integrand = lambda zp: 1.0 / np.sqrt(
            0.27 * (1 + zp)**3 + 0.73  # Effective parameters
        )
        result, _ = quad(integrand, 0, z, epsrel=1e-8)
        return (1 + z) * (C_KMS / self.H0_dressed) * result
    
    def set_params(self, **kwargs):
        """Set model parameters"""
        super().set_params(**kwargs)
        if 'f_v0' in kwargs:
            self.f_v0 = kwargs['f_v0']
        if 'H0_bare' in kwargs:
            self.H0_bare = kwargs['H0_bare']
        self._update_derived()


class DeltaC_Fitted(CosmologyModel):
    """Delta C model with fitted coupling parameter α"""
    
    def __init__(
        self, 
        H0: float = 70.0, 
        Omega_m: float = 0.28, 
        f_v0: float = 0.76, 
        alpha: float = 0.25
    ):
        """
        Initialize Delta C model with fitted coupling
        
        Args:
            H0: Hubble constant
            Omega_m: Matter density parameter
            f_v0: Present void fraction
            alpha: c-γ coupling exponent (0 = constant c, 1 = full coupling)
        """
        super().__init__("DeltaC_Fitted")
        self.H0 = H0
        self.Omega_m = Omega_m
        self.f_v0 = f_v0
        self.alpha = alpha
        
        self.params = {
            'H0': H0,
            'Omega_m': Omega_m,
            'f_v0': f_v0,
            'alpha': alpha
        }
        
        self.param_bounds = {
            'H0': (50.0, 100.0),
            'Omega_m': (0.0, 1.0),
            'f_v0': (0.5, 0.9),
            'alpha': (0.0, 1.0)
        }
        
        self.n_params = 4
        self._update_derived()
        
    def _update_derived(self):
        """Update derived parameters"""
        self.gamma_0 = np.sqrt(2 * (1 - self.f_v0) / (2 - self.f_v0))
        
    def gamma(self, z: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """Time dilation from Timescape formalism"""
        fv = self.f_v0 / (1 + z)**1.5
        
        if isinstance(fv, np.ndarray):
            gamma = np.zeros_like(fv)
            valid = fv < 1
            gamma[valid] = np.sqrt(2 * (1 - fv[valid]) / (2 - fv[valid]))
            gamma[~valid] = 0.01
            return gamma
        else:
            if fv >= 1:
                return 0.01
            return np.sqrt(2 * (1 - fv) / (2 - fv))
    
    def c_effective(self, z: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """
        Speed of light at redshift z
        
        Args:
            z: Redshift
            
        Returns:
            Effective speed of light in km/s
        """
        return C_KMS * (self.gamma(z) / self.gamma_0)**self.alpha
    
    def delta_c_percent(self, z: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """
        Percentage change in c from local value
        
        Args:
            z: Redshift
            
        Returns:
            Percentage change in c
        """
        return (self.c_effective(z) / C_KMS - 1) * 100
    
    def luminosity_distance(self, z: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """
        Modified luminosity distance with variable c
        
        Args:
            z: Redshift(s)
            
        Returns:
            Luminosity distance in Mpc
        """
        if isinstance(z, np.ndarray):
            return np.array([self._single_luminosity_distance(zi) for zi in z])
        else:
            return self._single_luminosity_distance(z)
            
    def _single_luminosity_distance(self, z: float) -> float:
        """Calculate luminosity distance for single redshift"""
        if z <= 0:
            return 0.0
            
        def integrand(zp):
            c_eff = self.c_effective(zp)
            E = np.sqrt(self.Omega_m * (1 + zp)**3 + (1 - self.Omega_m))
            return c_eff / (self.H0 * E)
        
        result, _ = quad(integrand, 0, z, epsrel=1e-8)
        c_ratio = self.c_effective(z) / C_KMS
        return (1 + z) * result * c_ratio
    
    def hubble_tension_prediction(self) -> Dict:
        """
        Predict Hubble tension resolution
        
        Returns:
            Dictionary with Hubble tension predictions
        """
        z_CMB = 1089
        c_ratio = C_KMS / self.c_effective(z_CMB)  # c_local / c_CMB
        
        H0_CMB = 67.4  # Planck value
        H0_predicted_local = H0_CMB / c_ratio
        
        return {
            'c_local_over_c_CMB': c_ratio,
            'H0_CMB': H0_CMB,
            'H0_local_predicted': H0_predicted_local,
            'H0_local_measured': 73.04,  # SH0ES value
            'tension_resolved': abs(H0_predicted_local - 73.04) < 3.0,
            'alpha': self.alpha
        }
    
    def set_params(self, **kwargs):
        """Set model parameters"""
        super().set_params(**kwargs)
        if 'H0' in kwargs:
            self.H0 = kwargs['H0']
        if 'Omega_m' in kwargs:
            self.Omega_m = kwargs['Omega_m']
        if 'f_v0' in kwargs:
            self.f_v0 = kwargs['f_v0']
        if 'alpha' in kwargs:
            self.alpha = kwargs['alpha']
        self._update_derived()


class DeltaC_Derived(CosmologyModel):
    """Delta C model with self-consistent c derivation (α=1)"""
    
    def __init__(
        self, 
        H0: float = 70.0, 
        Omega_m: float = 0.28, 
        f_v0: float = 0.76
    ):
        """
        Initialize Delta C model with derived coupling (α=1 fixed)
        
        Args:
            H0: Hubble constant
            Omega_m: Matter density parameter
            f_v0: Present void fraction
        """
        super().__init__("DeltaC_Derived")
        self.H0 = H0
        self.Omega_m = Omega_m
        self.f_v0 = f_v0
        
        self.params = {
            'H0': H0,
            'Omega_m': Omega_m,
            'f_v0': f_v0
        }
        
        self.param_bounds = {
            'H0': (50.0, 100.0),
            'Omega_m': (0.0, 1.0),
            'f_v0': (0.5, 0.9)
        }
        
        self.n_params = 3  # One fewer than fitted version
        self._update_derived()
        
    def _update_derived(self):
        """Update derived parameters"""
        self.gamma_0 = np.sqrt(2 * (1 - self.f_v0) / (2 - self.f_v0))
        
    def gamma(self, z: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """Time dilation from Timescape formalism"""
        fv = self.f_v0 / (1 + z)**1.5
        
        if isinstance(fv, np.ndarray):
            gamma = np.zeros_like(fv)
            valid = fv < 1
            gamma[valid] = np.sqrt(2 * (1 - fv[valid]) / (2 - fv[valid]))
            gamma[~valid] = 0.01
            return gamma
        else:
            if fv >= 1:
                return 0.01
            return np.sqrt(2 * (1 - fv) / (2 - fv))
    
    def c_effective(self, z: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """
        Speed of light DERIVED from γ (not fitted)
        c(z) = c_0 × γ(z) / γ_0
        
        Args:
            z: Redshift
            
        Returns:
            Effective speed of light in km/s
        """
        return C_KMS * (self.gamma(z) / self.gamma_0)  # α = 1 fixed
    
    def delta_c_percent(self, z: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """Percentage change in c from local value"""
        return (self.c_effective(z) / C_KMS - 1) * 100
    
    def luminosity_distance(self, z: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """Modified luminosity distance with derived variable c"""
        if isinstance(z, np.ndarray):
            return np.array([self._single_luminosity_distance(zi) for zi in z])
        else:
            return self._single_luminosity_distance(z)
            
    def _single_luminosity_distance(self, z: float) -> float:
        """Calculate luminosity distance for single redshift"""
        if z <= 0:
            return 0.0
            
        def integrand(zp):
            c_eff = self.c_effective(zp)
            E = np.sqrt(self.Omega_m * (1 + zp)**3 + (1 - self.Omega_m))
            return c_eff / (self.H0 * E)
        
        result, _ = quad(integrand, 0, z, epsrel=1e-8)
        c_ratio = self.c_effective(z) / C_KMS
        return (1 + z) * result * c_ratio
    
    def hubble_tension_prediction(self) -> Dict:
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
            'tension_resolved': abs(H0_predicted_local - 73.04) < 3.0,
            'alpha': 1.0  # Fixed
        }
    
    def set_params(self, **kwargs):
        """Set model parameters"""
        super().set_params(**kwargs)
        if 'H0' in kwargs:
            self.H0 = kwargs['H0']
        if 'Omega_m' in kwargs:
            self.Omega_m = kwargs['Omega_m']
        if 'f_v0' in kwargs:
            self.f_v0 = kwargs['f_v0']
        self._update_derived()


# Model factory
def create_model(model_name: str, **kwargs) -> CosmologyModel:
    """
    Create a cosmology model by name
    
    Args:
        model_name: Name of model ('LCDM', 'Timescape', 'DeltaC_Fitted', 'DeltaC_Derived')
        **kwargs: Model-specific parameters
        
    Returns:
        Initialized model instance
    """
    models = {
        'LCDM': LCDM,
        'Timescape': Timescape,
        'DeltaC_Fitted': DeltaC_Fitted,
        'DeltaC_Derived': DeltaC_Derived
    }
    
    if model_name not in models:
        raise ValueError(f"Unknown model: {model_name}. Available: {list(models.keys())}")
        
    return models[model_name](**kwargs)


if __name__ == "__main__":
    # Test models
    import matplotlib.pyplot as plt
    
    # Create test redshift array
    z_test = np.linspace(0.01, 2.0, 100)
    
    # Create models
    models = [
        LCDM(H0=70, Omega_m=0.3),
        Timescape(f_v0=0.695, H0_bare=50),
        DeltaC_Fitted(H0=70, Omega_m=0.28, f_v0=0.76, alpha=0.25),
        DeltaC_Derived(H0=70, Omega_m=0.28, f_v0=0.76)
    ]
    
    # Plot distance modulus
    plt.figure(figsize=(10, 6))
    for model in models:
        mu = model.distance_modulus(z_test)
        plt.plot(z_test, mu, label=model.name)
    
    plt.xlabel('Redshift z')
    plt.ylabel('Distance Modulus μ')
    plt.title('Cosmological Model Comparison')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig('results/model_comparison.png')
    print("Saved model comparison plot to results/model_comparison.png")
    
    # Print Hubble tension predictions
    for model in [models[2], models[3]]:  # Delta C models
        ht = model.hubble_tension_prediction()
        print(f"\n{model.name} Hubble Tension Prediction:")
        print(f"  α = {ht.get('alpha', 'N/A')}")
        print(f"  c_local/c_CMB = {ht['c_local_over_c_CMB']:.4f}")
        print(f"  H0_predicted = {ht['H0_local_predicted']:.2f} km/s/Mpc")
        print(f"  Tension resolved: {ht['tension_resolved']}")