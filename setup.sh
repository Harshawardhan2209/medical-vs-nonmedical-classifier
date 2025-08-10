#!/bin/bash

# setup.sh - Create and setup Python virtual environment for Python 3.12

set -e  # Exit on any error

echo "Setting up Python virtual environment..."

# Check if Python 3.12 is available
if ! command -v python3.12 &> /dev/null; then
    echo "Python 3.12 not found. Trying python3..."
    if ! command -v python3 &> /dev/null; then
        echo "Error: Python 3 not found. Please install Python 3.12 first."
        exit 1
    fi
    PYTHON_CMD="python3"
else
    PYTHON_CMD="python3.12"
fi

# Verify Python version
PYTHON_VERSION=$($PYTHON_CMD --version 2>&1)
echo "Using $PYTHON_VERSION"

# Create virtual environment
echo "Creating virtual environment 'venv'..."
$PYTHON_CMD -m venv venv

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
echo "Upgrading pip..."
pip install --upgrade pip

# Install requirements
echo "Installing packages from requirements.txt..."
pip install -r requirements.txt

echo ""
echo "Setup complete! 🎉"
echo ""
echo "To activate the virtual environment in the future, run:"
echo "  source venv/bin/activate"
echo ""
echo "To deactivate the virtual environment, run:"
echo "  deactivate"
