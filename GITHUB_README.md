# Delta C Cosmology

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![Flask](https://img.shields.io/badge/Flask-2.0+-green.svg)](https://flask.palletsprojects.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Four-Model Cosmological Analysis Framework for Type Ia Supernovae

A comprehensive web-based analysis system for testing cosmological models against the Pantheon+ supernova dataset, featuring a novel variable speed of light (Delta C) theory.

![Delta C Cosmology Dashboard](https://via.placeholder.com/800x400.png?text=Delta+C+Cosmology+Analysis)

## 🚀 Features

- **Automated Data Pipeline**: Downloads and processes Pantheon+ dataset (1701 SNe)
- **Four Cosmological Models**:
  - ΛCDM (Standard model with dark energy)
  - Timescape (Inhomogeneous cosmology)
  - Delta C Fitted (Variable c with fitted coupling α)
  - Delta C Derived (Self-consistent model with α=1)
- **Multiple Fitting Methods**: Minimize, MCMC, Nested Sampling
- **Web-Based Interface**: Interactive dashboard with real-time visualization
- **Bayesian Model Comparison**: Calculate Bayes factors and information criteria
- **Hubble Tension Analysis**: Test if variable c resolves H₀ discrepancy

## 📦 Installation

### Quick Start

```bash
# Clone the repository
git clone git@github.com:jpramirez/delta_c.git
cd delta_c

# Run the application
chmod +x run.sh
./run.sh
```

### Manual Installation

```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Start the server
python app.py
```

## 🖥️ Usage

1. **Access the web interface**: http://localhost:5000

2. **Download Data**: Click "Download Data" in the Data tab to fetch Pantheon+ dataset

3. **Prepare Data**: Apply redshift cuts (default z > 0.033)

4. **Fit Models**: Choose fitting method and run analysis:
   - **Minimize**: Fast (~1 minute)
   - **MCMC**: With uncertainties (~30 minutes)
   - **Nested**: With Bayes factors (~2 hours)

5. **View Results**: Compare models, view plots, export data

## 🔬 Scientific Background

### The Theory

Delta C proposes that if Timescape's time dilation γ(z) is real, then the speed of light must vary according to:

```
c(z) = c₀ × (γ(z)/γ₀)^α
```

Where:
- α = 0: Constant c (standard physics)
- α = 1: Full coupling (theoretically consistent)
- 0 < α < 1: Partial coupling

### Key Predictions

1. **Hubble Tension Resolution**: If α ≈ 0.2-0.3, explains H₀ discrepancy
2. **CMB Era**: c was ~10-15% higher at z=1089
3. **Model Selection**: Bayes factors determine best model

## 📊 API Endpoints

```python
GET  /api/status                          # Server status
POST /api/data/download                   # Download Pantheon+ data
POST /api/data/prepare                    # Prepare with redshift cuts
POST /api/models/fit/<model_name>         # Fit specific model
POST /api/models/fit_all                  # Fit all models
GET  /api/models/compare                  # Compare models
GET  /api/models/hubble_tension/<model>   # Hubble tension prediction
GET  /api/plots/<plot_type>              # Generate visualizations
GET  /api/results/export                  # Export JSON results
```

## 📁 Project Structure

```
delta_c/
├── app.py                  # Flask web server
├── src/
│   ├── models/            # Cosmological models
│   │   └── cosmology_models.py
│   ├── services/          # Core services
│   │   ├── data_downloader.py
│   │   ├── model_fitter.py
│   │   └── visualizer.py
│   └── utils/            # Utilities
├── templates/            # Web interface
│   └── index.html
├── data/                # Data storage
│   ├── raw/            # Downloaded data
│   └── processed/      # Prepared data
├── results/            # Output files
├── requirements.txt    # Dependencies
└── run.sh             # Startup script
```

## 📈 Expected Results

### Validation Benchmarks
- **ΛCDM**: Ω_m = 0.334 ± 0.018
- **Timescape**: f_v0 = 0.695 (+0.041/-0.051)
- **χ²/dof**: Should be close to 1.0

### Model Comparison
Models are ranked by:
- Chi-squared per degree of freedom
- Akaike Information Criterion (AIC)
- Bayesian Information Criterion (BIC)
- Bayes factors (ln B > 5 is "decisive")

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📚 References

- **Pantheon+**: [Brout et al. 2022, ApJ, 938, 110](https://arxiv.org/abs/2202.04077)
- **Timescape**: [Wiltshire 2007, Phys. Rev. Lett., 99, 251101](https://arxiv.org/abs/0709.0732)
- **Variable c**: [Albrecht & Magueijo 1999](https://arxiv.org/abs/astro-ph/9811018)
- **Data Source**: [PantheonPlusSH0ES GitHub](https://github.com/PantheonPlusSH0ES/DataRelease)

## 📝 Citation

If you use this code in your research, please cite:

```bibtex
@software{deltac2025,
  author       = {JP Ramirez},
  title        = {Delta C Cosmology: Four-Model Analysis Framework},
  year         = {2025},
  publisher    = {GitHub},
  url          = {https://github.com/jpramirez/delta_c}
}
```

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 👤 Author

**JP Ramirez / Epiphyte Corp**

- GitHub: [@jpramirez](https://github.com/jpramirez)
- Project: [delta_c](https://github.com/jpramirez/delta_c)

## 🙏 Acknowledgments

- Pantheon+ team for the supernova dataset
- David Wiltshire for Timescape cosmology insights
- Open source cosmology community

---

**Note**: This is active research code. Results should be validated against published values. For production use, consider using the full Timescape implementation from [Lane et al.](https://github.com/ZacharyLane1204/SNe-PantheonPlus-Analysis).