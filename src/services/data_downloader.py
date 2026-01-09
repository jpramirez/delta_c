"""
Data Download Service for Pantheon+ Supernova Dataset
Downloads and validates the required data files for cosmological model fitting
"""

import os
import hashlib
import logging
import requests
import subprocess
from pathlib import Path
from typing import Dict, Tuple, Optional
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class PantheonDataDownloader:
    """Downloads and manages Pantheon+ supernova data"""
    
    GITHUB_REPO = "https://github.com/PantheonPlusSH0ES/DataRelease.git"
    DATA_FILES = {
        'supernova_data': 'Pantheon+_Data/4_DISTANCES_AND_COVAR/Pantheon+SH0ES.dat',
        'covariance_matrix': 'Pantheon+_Data/4_DISTANCES_AND_COVAR/Pantheon+SH0ES_STAT+SYS.cov'
    }
    
    EXPECTED_SN_COUNT = 1701  # Expected number of supernovae
    
    def __init__(self, data_dir: str = "data/raw"):
        """
        Initialize the data downloader
        
        Args:
            data_dir: Directory to store downloaded data
        """
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.repo_dir = self.data_dir / "DataRelease"
        
    def download_data(self, force: bool = False) -> Dict[str, Path]:
        """
        Download Pantheon+ data from GitHub
        
        Args:
            force: Force re-download even if data exists
            
        Returns:
            Dictionary with paths to downloaded files
        """
        if self._data_exists() and not force:
            logger.info("Data already exists. Use force=True to re-download.")
            return self._get_data_paths()
            
        logger.info("Downloading Pantheon+ data from GitHub...")
        
        # Clone or update repository
        if self.repo_dir.exists():
            if force:
                logger.info("Removing existing repository...")
                subprocess.run(['rm', '-rf', str(self.repo_dir)], check=True)
                self._clone_repository()
            else:
                self._update_repository()
        else:
            self._clone_repository()
            
        # Verify downloaded files
        data_paths = self._get_data_paths()
        self._validate_data(data_paths)
        
        logger.info("Data download completed successfully")
        return data_paths
    
    def _clone_repository(self):
        """Clone the Pantheon+ data repository"""
        logger.info(f"Cloning repository to {self.repo_dir}")
        subprocess.run(
            ['git', 'clone', '--depth', '1', self.GITHUB_REPO, str(self.repo_dir)],
            check=True,
            cwd=str(self.data_dir)
        )
        
    def _update_repository(self):
        """Update existing repository"""
        logger.info("Updating existing repository...")
        subprocess.run(['git', 'pull'], check=True, cwd=str(self.repo_dir))
        
    def _data_exists(self) -> bool:
        """Check if required data files exist"""
        if not self.repo_dir.exists():
            return False
            
        for file_key, file_path in self.DATA_FILES.items():
            full_path = self.repo_dir / file_path
            if not full_path.exists():
                return False
        return True
    
    def _get_data_paths(self) -> Dict[str, Path]:
        """Get paths to data files"""
        return {
            key: self.repo_dir / path 
            for key, path in self.DATA_FILES.items()
        }
    
    def _validate_data(self, data_paths: Dict[str, Path]):
        """
        Validate downloaded data files
        
        Args:
            data_paths: Dictionary of data file paths
        """
        logger.info("Validating downloaded data...")
        
        # Check supernova data
        sn_path = data_paths['supernova_data']
        if not sn_path.exists():
            raise FileNotFoundError(f"Supernova data not found at {sn_path}")
            
        # Load and validate supernova count
        sn_data = pd.read_csv(sn_path, delim_whitespace=True, comment='#')
        n_sn = len(sn_data)
        
        if n_sn != self.EXPECTED_SN_COUNT:
            logger.warning(
                f"Expected {self.EXPECTED_SN_COUNT} supernovae, found {n_sn}"
            )
        else:
            logger.info(f"Validated {n_sn} supernovae in dataset")
            
        # Check covariance matrix
        cov_path = data_paths['covariance_matrix']
        if not cov_path.exists():
            raise FileNotFoundError(f"Covariance matrix not found at {cov_path}")
            
        # Validate covariance matrix dimensions
        with open(cov_path, 'r') as f:
            n_cov = int(f.readline().strip())
            
        if n_cov != n_sn:
            raise ValueError(
                f"Covariance matrix size ({n_cov}) doesn't match "
                f"supernova count ({n_sn})"
            )
        else:
            logger.info(f"Validated {n_cov}×{n_cov} covariance matrix")
            
    def load_supernova_data(self) -> pd.DataFrame:
        """
        Load the supernova data
        
        Returns:
            DataFrame with supernova data
        """
        data_paths = self._get_data_paths()
        if not self._data_exists():
            raise FileNotFoundError(
                "Data not found. Run download_data() first."
            )
            
        sn_path = data_paths['supernova_data']
        logger.info(f"Loading supernova data from {sn_path}")
        
        # Load data with proper column handling
        data = pd.read_csv(sn_path, delim_whitespace=True, comment='#')
        
        # Ensure required columns exist
        required_cols = ['zHD', 'm_b_corr']
        for col in required_cols:
            if col not in data.columns:
                raise ValueError(f"Required column '{col}' not found in data")
                
        logger.info(f"Loaded {len(data)} supernovae")
        return data
    
    def load_covariance_matrix(self) -> np.ndarray:
        """
        Load the covariance matrix
        
        Returns:
            Covariance matrix as numpy array
        """
        data_paths = self._get_data_paths()
        if not self._data_exists():
            raise FileNotFoundError(
                "Data not found. Run download_data() first."
            )
            
        cov_path = data_paths['covariance_matrix']
        logger.info(f"Loading covariance matrix from {cov_path}")
        
        with open(cov_path, 'r') as f:
            n = int(f.readline().strip())
            cov_flat = []
            for line in f:
                cov_flat.extend([float(x) for x in line.split()])
                
        cov = np.array(cov_flat).reshape(n, n)
        
        # Validate symmetry
        if not np.allclose(cov, cov.T):
            logger.warning("Covariance matrix is not perfectly symmetric")
            cov = (cov + cov.T) / 2  # Force symmetry
            
        logger.info(f"Loaded {n}×{n} covariance matrix")
        return cov
    
    def prepare_data(
        self, 
        z_min: float = 0.033
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Prepare data for model fitting with redshift cut
        
        Args:
            z_min: Minimum redshift for statistical homogeneity
            
        Returns:
            Tuple of (redshifts, distance_moduli, inverse_covariance)
        """
        logger.info(f"Preparing data with z_min={z_min}")
        
        # Load data
        sn_data = self.load_supernova_data()
        cov = self.load_covariance_matrix()
        
        # Extract arrays
        z = sn_data['zHD'].values
        mu = sn_data['m_b_corr'].values
        
        # Apply redshift cut
        mask = z >= z_min
        z_cut = z[mask]
        mu_cut = mu[mask]
        
        # Cut covariance matrix
        cov_cut = cov[np.ix_(mask, mask)]
        
        # Compute inverse covariance
        try:
            cov_inv = np.linalg.inv(cov_cut)
        except np.linalg.LinAlgError:
            logger.warning("Covariance matrix singular, using pseudo-inverse")
            cov_inv = np.linalg.pinv(cov_cut)
            
        logger.info(
            f"Prepared {len(z_cut)} supernovae "
            f"(cut {len(z) - len(z_cut)} with z < {z_min})"
        )
        
        return z_cut, mu_cut, cov_inv
    
    def get_data_summary(self) -> Dict:
        """
        Get summary statistics of the data
        
        Returns:
            Dictionary with data summary
        """
        if not self._data_exists():
            return {"status": "Data not downloaded"}
            
        sn_data = self.load_supernova_data()
        z = sn_data['zHD'].values
        
        return {
            "status": "Data available",
            "n_supernovae": len(sn_data),
            "z_min": float(z.min()),
            "z_max": float(z.max()),
            "z_median": float(np.median(z)),
            "columns": list(sn_data.columns)
        }


if __name__ == "__main__":
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Test download
    downloader = PantheonDataDownloader()
    
    # Download data
    data_paths = downloader.download_data()
    print(f"Downloaded data to: {data_paths}")
    
    # Get summary
    summary = downloader.get_data_summary()
    print(f"Data summary: {summary}")
    
    # Prepare data for fitting
    z, mu, cov_inv = downloader.prepare_data()
    print(f"Prepared {len(z)} supernovae for fitting")