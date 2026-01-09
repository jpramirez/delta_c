"""
Flask Web Application for Delta C Cosmology Analysis
Provides API endpoints and web interface for model fitting and visualization
"""

from flask import Flask, render_template, jsonify, request, send_file
from flask_cors import CORS
import numpy as np
import logging
from pathlib import Path
import json
from datetime import datetime
import traceback

# Import our services
from src.services.data_downloader import PantheonDataDownloader
from src.services.model_fitter import ModelFitter
from src.models.cosmology_models import create_model
from src.services.visualizer import ModelVisualizer

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Create Flask app
app = Flask(__name__)
CORS(app)

# Global variables for data and fitter
data_downloader = None
model_fitter = None
visualizer = None
current_data = {}


@app.route('/')
def index():
    """Render main dashboard"""
    return render_template('index.html')


@app.route('/api/status')
def api_status():
    """Get application status"""
    status = {
        'server': 'running',
        'timestamp': datetime.now().isoformat(),
        'data_loaded': data_downloader is not None,
        'models_available': ['LCDM', 'Timescape', 'DeltaC_Fitted', 'DeltaC_Derived']
    }
    
    if data_downloader:
        status['data_summary'] = data_downloader.get_data_summary()
    
    return jsonify(status)


@app.route('/api/data/download', methods=['POST'])
def download_data():
    """Download Pantheon+ data"""
    global data_downloader, current_data
    
    try:
        force = request.json.get('force', False) if request.json else False
        
        logger.info("Initializing data download...")
        data_downloader = PantheonDataDownloader()
        
        # Download data
        data_paths = data_downloader.download_data(force=force)
        
        # Get summary
        summary = data_downloader.get_data_summary()
        
        return jsonify({
            'success': True,
            'message': 'Data downloaded successfully',
            'summary': summary,
            'paths': {k: str(v) for k, v in data_paths.items()}
        })
        
    except Exception as e:
        logger.error(f"Error downloading data: {str(e)}")
        return jsonify({
            'success': False,
            'error': str(e),
            'traceback': traceback.format_exc()
        }), 500


@app.route('/api/data/prepare', methods=['POST'])
def prepare_data():
    """Prepare data for fitting with redshift cut"""
    global model_fitter, current_data, visualizer
    
    try:
        if not data_downloader:
            return jsonify({
                'success': False,
                'error': 'Data not downloaded. Please download data first.'
            }), 400
        
        # Get redshift cut parameter
        z_min = request.json.get('z_min', 0.033) if request.json else 0.033
        
        logger.info(f"Preparing data with z_min={z_min}")
        
        # Prepare data
        z, mu, cov_inv = data_downloader.prepare_data(z_min=z_min)
        
        # Store current data
        current_data = {
            'z': z.tolist(),
            'mu': mu.tolist(),
            'n_supernovae': len(z),
            'z_min': z_min,
            'z_range': [float(z.min()), float(z.max())]
        }
        
        # Initialize fitter
        model_fitter = ModelFitter(z, mu, cov_inv)
        
        # Initialize visualizer
        visualizer = ModelVisualizer(z, mu, results_dir="results")
        
        return jsonify({
            'success': True,
            'message': f'Data prepared with {len(z)} supernovae',
            'data_info': current_data
        })
        
    except Exception as e:
        logger.error(f"Error preparing data: {str(e)}")
        return jsonify({
            'success': False,
            'error': str(e),
            'traceback': traceback.format_exc()
        }), 500


@app.route('/api/models/fit/<model_name>', methods=['POST'])
def fit_model(model_name):
    """Fit a specific model"""
    try:
        if not model_fitter:
            return jsonify({
                'success': False,
                'error': 'Data not prepared. Please prepare data first.'
            }), 400
        
        # Get fitting parameters
        data = request.json or {}
        method = data.get('method', 'minimize')
        marginalize_MB = data.get('marginalize_MB', True)
        initial_params = data.get('initial_params')
        
        logger.info(f"Fitting {model_name} with method={method}")
        
        # Fit model
        result = model_fitter.fit_model(
            model_name,
            initial_params=initial_params,
            method=method,
            marginalize_MB=marginalize_MB
        )
        
        # Clean up result for JSON serialization
        clean_result = {}
        for key, value in result.items():
            if isinstance(value, np.ndarray):
                clean_result[key] = value.tolist()
            elif isinstance(value, (np.integer, np.floating)):
                clean_result[key] = float(value)
            elif key == 'samples':  # Skip large arrays
                clean_result[key] = 'Available but not included in response'
            else:
                clean_result[key] = value
        
        return jsonify({
            'success': True,
            'model': model_name,
            'result': clean_result
        })
        
    except Exception as e:
        logger.error(f"Error fitting model {model_name}: {str(e)}")
        return jsonify({
            'success': False,
            'error': str(e),
            'traceback': traceback.format_exc()
        }), 500


@app.route('/api/models/fit_all', methods=['POST'])
def fit_all_models():
    """Fit all models and compare"""
    try:
        if not model_fitter:
            return jsonify({
                'success': False,
                'error': 'Data not prepared. Please prepare data first.'
            }), 400
        
        # Get fitting parameters
        data = request.json or {}
        method = data.get('method', 'minimize')
        marginalize_MB = data.get('marginalize_MB', True)
        
        logger.info(f"Fitting all models with method={method}")
        
        # Fit all models
        results = model_fitter.fit_all_models(
            method=method,
            marginalize_MB=marginalize_MB
        )
        
        # Clean up results for JSON
        clean_results = {
            'comparison': results['comparison'],
            'individual_results': {}
        }
        
        for model_name, model_result in results['individual_results'].items():
            clean_model = {}
            for key, value in model_result.items():
                if isinstance(value, np.ndarray):
                    if key == 'samples':
                        clean_model[key] = 'Available but not included'
                    else:
                        clean_model[key] = value.tolist()
                elif isinstance(value, (np.integer, np.floating)):
                    clean_model[key] = float(value)
                else:
                    clean_model[key] = value
            clean_results['individual_results'][model_name] = clean_model
        
        return jsonify({
            'success': True,
            'results': clean_results
        })
        
    except Exception as e:
        logger.error(f"Error fitting all models: {str(e)}")
        return jsonify({
            'success': False,
            'error': str(e),
            'traceback': traceback.format_exc()
        }), 500


@app.route('/api/models/compare')
def compare_models():
    """Compare fitted models"""
    try:
        if not model_fitter:
            return jsonify({
                'success': False,
                'error': 'No models fitted yet'
            }), 400
        
        model_names = request.args.getlist('models') or ['LCDM', 'Timescape', 'DeltaC_Fitted', 'DeltaC_Derived']
        reference = request.args.get('reference', 'LCDM')
        
        comparison = model_fitter.compare_models(model_names, reference)
        
        return jsonify({
            'success': True,
            'comparison': comparison
        })
        
    except Exception as e:
        logger.error(f"Error comparing models: {str(e)}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/api/models/hubble_tension/<model_name>')
def hubble_tension(model_name):
    """Get Hubble tension prediction for Delta C models"""
    try:
        if model_name not in ['DeltaC_Fitted', 'DeltaC_Derived']:
            return jsonify({
                'success': False,
                'error': f'{model_name} does not have Hubble tension predictions'
            }), 400
        
        # Get best-fit parameters if available
        best_params = {}
        if model_fitter and model_name in model_fitter.results:
            best_params = model_fitter.results[model_name].get('best_params', {})
        
        # Create model with best-fit or default parameters
        model = create_model(model_name, **best_params)
        
        # Get Hubble tension prediction
        ht_prediction = model.hubble_tension_prediction()
        
        return jsonify({
            'success': True,
            'model': model_name,
            'prediction': ht_prediction,
            'parameters': best_params
        })
        
    except Exception as e:
        logger.error(f"Error getting Hubble tension: {str(e)}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/api/plots/<plot_type>')
def get_plot(plot_type):
    """Generate and return plots"""
    try:
        if not visualizer:
            return jsonify({
                'success': False,
                'error': 'Visualizer not initialized. Please prepare data first.'
            }), 400
        
        # Generate plot based on type
        if plot_type == 'hubble_diagram':
            models = request.args.getlist('models') or ['LCDM']
            plot_path = visualizer.plot_hubble_diagram(
                {name: model_fitter.results.get(name, {}) for name in models}
            )
            
        elif plot_type == 'residuals':
            models = request.args.getlist('models') or ['LCDM']
            plot_path = visualizer.plot_residuals(
                {name: model_fitter.results.get(name, {}) for name in models}
            )
            
        elif plot_type == 'c_variation':
            model_name = request.args.get('model', 'DeltaC_Fitted')
            if model_name not in ['DeltaC_Fitted', 'DeltaC_Derived']:
                return jsonify({
                    'success': False,
                    'error': 'c variation only available for Delta C models'
                }), 400
            plot_path = visualizer.plot_c_variation(
                model_name,
                model_fitter.results.get(model_name, {})
            )
            
        elif plot_type == 'corner':
            model_name = request.args.get('model', 'LCDM')
            if model_name not in model_fitter.results:
                return jsonify({
                    'success': False,
                    'error': f'Model {model_name} not fitted yet'
                }), 400
            plot_path = visualizer.plot_corner(
                model_name,
                model_fitter.results[model_name]
            )
            
        else:
            return jsonify({
                'success': False,
                'error': f'Unknown plot type: {plot_type}'
            }), 400
        
        if plot_path and Path(plot_path).exists():
            return send_file(plot_path, mimetype='image/png')
        else:
            return jsonify({
                'success': False,
                'error': 'Plot generation failed'
            }), 500
            
    except Exception as e:
        logger.error(f"Error generating plot: {str(e)}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/api/results/export')
def export_results():
    """Export all results as JSON"""
    try:
        if not model_fitter:
            return jsonify({
                'success': False,
                'error': 'No results to export'
            }), 400
        
        export_data = {
            'timestamp': datetime.now().isoformat(),
            'data_info': current_data,
            'results': {},
            'comparison': None
        }
        
        # Add individual model results
        for model_name, result in model_fitter.results.items():
            clean_result = {}
            for key, value in result.items():
                if isinstance(value, np.ndarray):
                    if key != 'samples':  # Skip large arrays
                        clean_result[key] = value.tolist()
                elif isinstance(value, (np.integer, np.floating)):
                    clean_result[key] = float(value)
                else:
                    clean_result[key] = value
            export_data['results'][model_name] = clean_result
        
        # Add comparison if available
        if len(model_fitter.results) > 1:
            export_data['comparison'] = model_fitter.compare_models(
                list(model_fitter.results.keys())
            )
        
        return jsonify(export_data)
        
    except Exception as e:
        logger.error(f"Error exporting results: {str(e)}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors"""
    return jsonify({'error': 'Endpoint not found'}), 404


@app.errorhandler(500)
def internal_error(error):
    """Handle 500 errors"""
    return jsonify({'error': 'Internal server error'}), 500


if __name__ == '__main__':
    # Create necessary directories
    for dir_path in ['data/raw', 'data/processed', 'results', 'static', 'templates']:
        Path(dir_path).mkdir(parents=True, exist_ok=True)
    
    # Run the app
    app.run(debug=True, host='0.0.0.0', port=5000)