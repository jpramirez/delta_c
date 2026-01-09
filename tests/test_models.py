"""Tests for cosmological models"""

import numpy as np
import pytest
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.cosmology_models import (
    LCDM, Timescape, DeltaC_Fitted, DeltaC_Derived, create_model
)


class TestLCDM:
    """Test ΛCDM model"""
    
    def test_initialization(self):
        """Test model initialization"""
        model = LCDM(H0=70, Omega_m=0.3)
        assert model.H0 == 70
        assert model.Omega_m == 0.3
        assert model.name == "LCDM"
        assert model.n_params == 2
    
    def test_hubble_parameter(self):
        """Test E(z) calculation"""
        model = LCDM(H0=70, Omega_m=0.3)
        
        # At z=0, E(0) = 1
        assert np.isclose(model.E(0), 1.0)
        
        # At high z, matter dominated
        z_high = 1000
        E_high = model.E(z_high)
        E_matter = np.sqrt(0.3 * (1 + z_high)**3)
        assert np.isclose(E_high, E_matter, rtol=0.01)
    
    def test_luminosity_distance(self):
        """Test luminosity distance calculation"""
        model = LCDM(H0=70, Omega_m=0.3)
        
        # At z=0, D_L = 0
        assert np.isclose(model.luminosity_distance(0), 0)
        
        # Test monotonicity
        z_array = np.array([0.1, 0.5, 1.0])
        d_L = model.luminosity_distance(z_array)
        assert np.all(np.diff(d_L) > 0)  # Increasing with z
    
    def test_distance_modulus(self):
        """Test distance modulus calculation"""
        model = LCDM(H0=70, Omega_m=0.3)
        
        # Test at z=0.1
        z = 0.1
        mu = model.distance_modulus(z)
        assert 38 < mu < 42  # Reasonable range for z=0.1


class TestTimescape:
    """Test Timescape model"""
    
    def test_initialization(self):
        """Test model initialization"""
        model = Timescape(f_v0=0.695, H0_bare=50)
        assert model.f_v0 == 0.695
        assert model.H0_bare == 50
        assert model.name == "Timescape"
        
        # Check derived parameters
        assert 0 < model.gamma_0 < 2
        assert model.H0_dressed > model.H0_bare
    
    def test_void_fraction_evolution(self):
        """Test void fraction evolution"""
        model = Timescape(f_v0=0.695)
        
        # At z=0, f_v = f_v0
        assert np.isclose(model.f_v(0), model.f_v0)
        
        # f_v should decrease with z
        assert model.f_v(1) < model.f_v(0)
        assert model.f_v(10) < model.f_v(1)
    
    def test_gamma_function(self):
        """Test lapse function γ(z)"""
        model = Timescape(f_v0=0.695)
        
        # γ should be positive and finite
        z_test = np.array([0, 0.5, 1, 2, 5])
        gamma = model.gamma(z_test)
        assert np.all(gamma > 0)
        assert np.all(np.isfinite(gamma))


class TestDeltaCFitted:
    """Test Delta C model with fitted coupling"""
    
    def test_initialization(self):
        """Test model initialization"""
        model = DeltaC_Fitted(H0=70, Omega_m=0.28, f_v0=0.76, alpha=0.25)
        assert model.alpha == 0.25
        assert model.n_params == 4
        assert model.name == "DeltaC_Fitted"
    
    def test_c_variation(self):
        """Test speed of light variation"""
        model = DeltaC_Fitted(alpha=0.5)
        
        # At z=0, c should be c_0
        assert np.isclose(model.c_effective(0) / 299792.458, 1.0, rtol=0.01)
        
        # c should vary with z when α > 0
        c_z1 = model.c_effective(1)
        c_z0 = model.c_effective(0)
        assert c_z1 != c_z0
    
    def test_alpha_zero(self):
        """Test that α=0 gives constant c"""
        model = DeltaC_Fitted(alpha=0)
        
        # c should be constant
        z_test = np.array([0, 1, 2, 5])
        c_values = model.c_effective(z_test)
        assert np.allclose(c_values, c_values[0])
    
    def test_hubble_tension_prediction(self):
        """Test Hubble tension prediction"""
        model = DeltaC_Fitted(alpha=0.25)
        ht = model.hubble_tension_prediction()
        
        assert 'H0_local_predicted' in ht
        assert 'c_local_over_c_CMB' in ht
        assert 'tension_resolved' in ht
        assert ht['alpha'] == 0.25


class TestDeltaCDerived:
    """Test Delta C model with derived coupling"""
    
    def test_initialization(self):
        """Test model initialization"""
        model = DeltaC_Derived(H0=70, Omega_m=0.28, f_v0=0.76)
        assert model.n_params == 3  # One fewer than fitted
        assert model.name == "DeltaC_Derived"
        assert not hasattr(model, 'alpha')  # No alpha parameter
    
    def test_c_derived_from_gamma(self):
        """Test that c is properly derived from γ"""
        model = DeltaC_Derived(f_v0=0.76)
        
        # c(z)/c_0 should equal γ(z)/γ_0
        z_test = 1.0
        c_ratio = model.c_effective(z_test) / model.c_effective(0)
        gamma_ratio = model.gamma(z_test) / model.gamma_0
        assert np.isclose(c_ratio, gamma_ratio)
    
    def test_self_consistency(self):
        """Test self-consistency of the model"""
        model = DeltaC_Derived()
        ht = model.hubble_tension_prediction()
        
        # Alpha should be fixed at 1
        assert ht['alpha'] == 1.0


class TestModelFactory:
    """Test model creation factory"""
    
    def test_create_all_models(self):
        """Test creating all model types"""
        models = ['LCDM', 'Timescape', 'DeltaC_Fitted', 'DeltaC_Derived']
        
        for model_name in models:
            model = create_model(model_name)
            assert model is not None
            assert model.name == model_name
    
    def test_invalid_model(self):
        """Test error on invalid model name"""
        with pytest.raises(ValueError):
            create_model('InvalidModel')
    
    def test_create_with_params(self):
        """Test creating models with custom parameters"""
        model = create_model('LCDM', H0=73, Omega_m=0.334)
        assert model.H0 == 73
        assert model.Omega_m == 0.334


class TestModelComparison:
    """Test model comparisons"""
    
    def test_model_differences(self):
        """Test that different models give different results"""
        z_test = np.linspace(0.1, 1.0, 10)
        
        lcdm = LCDM(H0=70, Omega_m=0.3)
        delta_c = DeltaC_Fitted(H0=70, Omega_m=0.3, alpha=0.25)
        
        mu_lcdm = lcdm.distance_modulus(z_test)
        mu_delta = delta_c.distance_modulus(z_test)
        
        # Results should differ when α > 0
        assert not np.allclose(mu_lcdm, mu_delta)
    
    def test_parameter_bounds(self):
        """Test that all models have valid parameter bounds"""
        models = [LCDM(), Timescape(), DeltaC_Fitted(), DeltaC_Derived()]
        
        for model in models:
            bounds = model.get_param_bounds()
            assert len(bounds) == model.n_params
            
            # All bounds should be tuples of (min, max)
            for param, (low, high) in bounds.items():
                assert low < high
                assert np.isfinite(low) and np.isfinite(high)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])