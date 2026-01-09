#!/bin/bash

# Delta C Cosmology Analysis - Startup Script

echo "========================================="
echo "Delta C Cosmology Analysis System"
echo "Four-Model Comparison Framework"
echo "========================================="
echo ""

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Install/upgrade dependencies
echo "Installing dependencies..."
pip install -q --upgrade pip
pip install -q -r requirements.txt

# Create necessary directories
echo "Setting up directories..."
mkdir -p data/raw data/processed results static/css static/js templates

# Check if data exists
if [ -d "data/raw/DataRelease" ]; then
    echo "✓ Pantheon+ data found"
else
    echo "⚠ Pantheon+ data not found. You'll need to download it from the web interface."
fi

# Start the Flask application
echo ""
echo "Starting web server..."
echo "========================================="
echo "Access the application at:"
echo "  http://localhost:5000"
echo ""
echo "API endpoints available at:"
echo "  http://localhost:5000/api/status"
echo ""
echo "Press Ctrl+C to stop the server"
echo "========================================="
echo ""

# Run the Flask app
python app.py