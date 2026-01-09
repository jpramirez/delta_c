# Delta C Cosmology Analysis - Run Instructions

## Quick Start

### 1. Install Dependencies & Start Server

```bash
# Make the script executable (first time only)
chmod +x run.sh

# Run the application
./run.sh
```

Or manually:

```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Run the Flask server
python app.py
```

### 2. Access the Web Interface

Open your browser and navigate to:
```
http://localhost:5000
```

## Using the Application

### Step-by-Step Workflow

1. **Download Data**
   - Go to the "Data" tab
   - Click "Download Data" to fetch Pantheon+ dataset from GitHub
   - This downloads ~25MB of supernova data

2. **Prepare Data**
   - Set the minimum redshift cutoff (default: 0.033)
   - Click "Prepare Data" to apply cuts and load covariance matrix

3. **Fit Models**
   - Go to the "Models" tab
   - Choose fitting method:
     - **Minimize**: Fast (~1 minute per model)
     - **MCMC**: Slower but provides uncertainties (~30 minutes)
     - **Nested**: Slowest but calculates Bayes factors (~2 hours)
   - Click "Fit All Models" or fit individually

4. **View Results**
   - "Results" tab shows:
     - Best-fit parameters
     - χ²/dof values
     - Model comparison statistics
     - Bayes factors (if using nested sampling)

5. **Visualizations**
   - "Visualization" tab provides:
     - Hubble diagram with all models
     - Residual plots
     - Speed of light variation for Delta C models
     - Hubble tension predictions

## API Endpoints

The server provides REST API endpoints:

- `GET /api/status` - Server status
- `POST /api/data/download` - Download Pantheon+ data
- `POST /api/data/prepare` - Prepare data with redshift cuts
- `POST /api/models/fit/<model_name>` - Fit specific model
- `POST /api/models/fit_all` - Fit all models
- `GET /api/models/compare` - Compare fitted models
- `GET /api/models/hubble_tension/<model_name>` - Get Hubble tension prediction
- `GET /api/plots/<plot_type>` - Generate plots
- `GET /api/results/export` - Export results as JSON

## Model Details

### 1. ΛCDM (Standard Model)
- Parameters: H₀, Ω_m
- Expected: Ω_m ≈ 0.334

### 2. Timescape
- Parameters: f_v0, H̄₀
- Expected: f_v0 ≈ 0.695
- Note: Using simplified implementation

### 3. Delta C (Fitted)
- Parameters: H₀, Ω_m, f_v0, α
- Tests variable speed of light with fitted coupling

### 4. Delta C (Derived)
- Parameters: H₀, Ω_m, f_v0
- Self-consistent model with α=1 fixed

## Expected Results

### Validation Benchmarks
- ΛCDM: Ω_m = 0.334 ± 0.018
- Timescape: f_v0 = 0.695 (+0.041/-0.051)
- χ²/dof should be close to 1.0 for all models

### Hubble Tension
Delta C models predict:
- If α ≈ 0.2-0.3: Hubble tension can be resolved
- H₀(local) should approach 73 km/s/Mpc

## Troubleshooting

### Port Already in Use
If port 5000 is busy:
```bash
# Use a different port
python app.py --port 5001
```

### Memory Issues
For large MCMC runs, you might need to:
- Reduce number of walkers/steps
- Use 'minimize' method instead
- Process models one at a time

### Data Download Fails
If GitHub clone fails:
- Check internet connection
- Try "Force Re-download" option
- Manually clone: `git clone https://github.com/PantheonPlusSH0ES/DataRelease.git data/raw/DataRelease`

## Output Files

Results are saved in:
- `results/` - JSON files with fitting results
- `results/` - PNG plots
- Export via web interface for complete analysis

## Development

### Running in Debug Mode
The server runs in debug mode by default, auto-reloading on code changes.

### Modifying Models
Edit `src/models/cosmology_models.py` to:
- Adjust model parameters
- Add new cosmological models
- Modify distance calculations

### Adding Visualizations
Edit `src/services/visualizer.py` to create new plots.

## Citation

If using this code, please cite:
- Pantheon+: Brout et al. 2022, ApJ, 938, 110
- Timescape: Wiltshire 2007, Phys. Rev. Lett., 99, 251101
- Delta C theory: JP/Epiphyte Corp (this work)