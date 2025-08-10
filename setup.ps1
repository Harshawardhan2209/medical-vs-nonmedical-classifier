# setup.ps1 - Create and setup Python virtual environment for Python 3.12

# Enable strict mode for better error handling
Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

Write-Host "Setting up Python virtual environment..." -ForegroundColor Green

# Check if Python 3.12 is available
$pythonCmd = $null
if (Get-Command "python3.12" -ErrorAction SilentlyContinue) {
    $pythonCmd = "python3.12"
    Write-Host "Found python3.12" -ForegroundColor Yellow
} elseif (Get-Command "python" -ErrorAction SilentlyContinue) {
    $pythonCmd = "python"
    Write-Host "Using python command" -ForegroundColor Yellow
} else {
    Write-Host "Error: Python not found. Please install Python 3.12 first." -ForegroundColor Red
    Write-Host "Download from: https://www.python.org/downloads/" -ForegroundColor Red
    exit 1
}

# Verify Python version
try {
    $pythonVersion = & $pythonCmd --version
    Write-Host "Using $pythonVersion" -ForegroundColor Yellow
} catch {
    Write-Host "Error: Failed to get Python version" -ForegroundColor Red
    exit 1
}

# Create virtual environment
Write-Host "Creating virtual environment 'venv'..." -ForegroundColor Green
try {
    & $pythonCmd -m venv venv
} catch {
    Write-Host "Error: Failed to create virtual environment" -ForegroundColor Red
    exit 1
}

# Activate virtual environment
Write-Host "Activating virtual environment..." -ForegroundColor Green
try {
    & ".\venv\Scripts\Activate.ps1"
} catch {
    Write-Host "Error: Failed to activate virtual environment" -ForegroundColor Red
    Write-Host "You may need to enable script execution: Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser" -ForegroundColor Yellow
    exit 1
}

# Upgrade pip
Write-Host "Upgrading pip..." -ForegroundColor Green
try {
    & python -m pip install --upgrade pip
} catch {
    Write-Host "Warning: Failed to upgrade pip, continuing..." -ForegroundColor Yellow
}

# Install requirements
Write-Host "Installing packages from requirements.txt..." -ForegroundColor Green
try {
    & pip install -r requirements.txt
} catch {
    Write-Host "Error: Failed to install requirements" -ForegroundColor Red
    exit 1
}

Write-Host ""
Write-Host "Setup complete! 🎉" -ForegroundColor Green
Write-Host ""
Write-Host "To activate the virtual environment in the future, run:" -ForegroundColor Cyan
Write-Host "  .\venv\Scripts\Activate.ps1" -ForegroundColor White
Write-Host ""
Write-Host "To deactivate the virtual environment, run:" -ForegroundColor Cyan
Write-Host "  deactivate" -ForegroundColor White
Write-Host ""
Write-Host "Note: If you encounter execution policy errors, run:" -ForegroundColor Yellow
Write-Host "  Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser" -ForegroundColor White
