#!/bin/bash

# Professional Multi-Agent Genie System Setup
# ===========================================
# 
# This script sets up a complete development environment with:
# - Python virtual environment
# - Required dependencies
# - VS Code configuration
# - Environment configuration
# - Git configuration
#
# Usage: ./setup.sh [--clean] [--skip-vscode]
#
# Author: Multi-Agent Systems Team
# Version: 2.0

set -euo pipefail  # Exit on error, undefined vars, pipe failures

# Configuration
readonly SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
readonly VENV_DIR=".venv"
readonly PYTHON_MIN_VERSION="3.8"

# Color codes for output
readonly RED='\033[0;31m'
readonly GREEN='\033[0;32m'
readonly YELLOW='\033[1;33m'
readonly BLUE='\033[0;34m'
readonly NC='\033[0m' # No Color

# Parse command line arguments
CLEAN_INSTALL=false
SKIP_VSCODE=false

while [[ $# -gt 0 ]]; do
    case $1 in
        --clean)
            CLEAN_INSTALL=true
            shift
            ;;
        --skip-vscode)
            SKIP_VSCODE=true
            shift
            ;;
        -h|--help)
            echo "Usage: $0 [--clean] [--skip-vscode]"
            echo "  --clean      Clean install (remove existing .venv)"
            echo "  --skip-vscode Skip VS Code configuration"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

# Utility functions
log_info() {
    echo -e "${BLUE}ℹ️  $1${NC}"
}

log_success() {
    echo -e "${GREEN}✅ $1${NC}"
}

log_warning() {
    echo -e "${YELLOW}⚠️  $1${NC}"
}

log_error() {
    echo -e "${RED}❌ $1${NC}"
}

log_step() {
    echo -e "\n${BLUE}📋 $1${NC}"
}

check_python_version() {
    if ! command -v python3 &> /dev/null; then
        log_error "Python 3 is required but not found"
        log_info "Please install Python ${PYTHON_MIN_VERSION}+ from https://python.org"
        exit 1
    fi
    
    local python_version
    python_version=$(python3 -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
    
    if ! python3 -c "import sys; exit(0 if sys.version_info >= (3, 8) else 1)" 2>/dev/null; then
        log_error "Python ${python_version} found, but ${PYTHON_MIN_VERSION}+ required"
        exit 1
    fi
    
    log_success "Python ${python_version} detected"
}

cleanup_existing() {
    if [[ "$CLEAN_INSTALL" == true ]] && [[ -d "$VENV_DIR" ]]; then
        log_step "Cleaning existing virtual environment"
        rm -rf "$VENV_DIR"
        log_success "Cleaned existing environment"
    fi
}

setup_virtual_environment() {
    log_step "Setting up Python virtual environment"
    
    if [[ ! -d "$VENV_DIR" ]]; then
        python3 -m venv "$VENV_DIR"
        log_success "Virtual environment created"
    else
        log_success "Virtual environment already exists"
    fi
    
    # Activate virtual environment
    source "$VENV_DIR/bin/activate"
    log_success "Virtual environment activated"
    
    # Upgrade pip
    pip install --upgrade pip --quiet
    log_success "pip upgraded to latest version"
}

install_dependencies() {
    log_step "Installing project dependencies"
    
    if [[ ! -f "requirements.txt" ]]; then
        log_error "requirements.txt not found"
        exit 1
    fi
    
    pip install -r requirements.txt --quiet
    log_success "Dependencies installed successfully"
}

create_environment_file() {
    log_step "Setting up environment configuration"
    
    if [[ ! -f ".env" ]]; then
        if [[ -f ".env.example" ]]; then
            cp .env.example .env
            log_success "Environment file created from template"
            log_warning "Please edit .env with your Databricks credentials"
        else
            # Create minimal .env file inline
            cat > .env << 'EOF'
# Databricks Configuration
DATABRICKS_HOST=https://your-workspace.cloud.databricks.com
DATABRICKS_TOKEN=your_databricks_token_here

# MLflow Configuration
MLFLOW_TRACKING_URI=databricks
MLFLOW_EXPERIMENT_NAME=Multi-Agent-Genie-Demo

# Application Configuration
LOG_LEVEL=INFO
TIMEOUT_SECONDS=300
EOF
            log_success "Basic environment file created"
            log_warning "Please edit .env with your actual Databricks credentials"
        fi
    else
        log_success "Environment file already exists"
    fi
}

setup_gitignore() {
    log_step "Setting up Git configuration"
    
    if [[ ! -f ".gitignore" ]]; then
        cat > .gitignore << 'EOF'
# Virtual Environment
.venv/
__pycache__/
*.pyc
*.pyo
*.pyd

# Environment and Secrets
.env
*.log

# IDE Files
.vscode/settings.json.local
.idea/
*.swp
*.swo

# OS Files
.DS_Store
Thumbs.db

# MLflow
mlruns/

# Jupyter
.ipynb_checkpoints/
EOF
        log_success "Git ignore file created"
    else
        log_success "Git ignore file already exists"
    fi
}

setup_vscode_config() {
    if [[ "$SKIP_VSCODE" == true ]]; then
        log_step "Skipping VS Code configuration (--skip-vscode flag)"
        return
    fi
    
    log_step "Setting up VS Code configuration"
    
    mkdir -p .vscode
    
    # VS Code settings
    cat > .vscode/settings.json << 'EOF'
{
    "python.defaultInterpreterPath": "./.venv/bin/python",
    "python.terminal.activateEnvironment": true,
    "python.linting.enabled": true,
    "python.linting.pylintEnabled": false,
    "python.linting.flake8Enabled": true,
    "python.formatting.provider": "black",
    "python.formatting.blackArgs": ["--line-length", "88"],
    "python.envFile": "${workspaceFolder}/.env",
    "files.exclude": {
        "**/__pycache__": true,
        "**/*.pyc": true,
        ".venv": false
    },
    "editor.formatOnSave": true,
    "editor.codeActionsOnSave": {
        "source.organizeImports": true
    }
}
EOF
    
    # VS Code launch configuration
    cat > .vscode/launch.json << 'EOF'
{
    "version": "0.2.0",
    "configurations": [
        {
            "name": "🚀 Run Multi-Agent Demo",
            "type": "python",
            "request": "launch",
            "program": "${workspaceFolder}/main.py",
            "console": "integratedTerminal",
            "envFile": "${workspaceFolder}/.env",
            "cwd": "${workspaceFolder}",
            "justMyCode": true
        },
        {
            "name": "🐛 Debug Demo (Full)",
            "type": "python",
            "request": "launch",
            "program": "${workspaceFolder}/main.py",
            "console": "integratedTerminal",
            "envFile": "${workspaceFolder}/.env",
            "cwd": "${workspaceFolder}",
            "justMyCode": false,
            "stopOnEntry": false
        }
    ]
}
EOF
    
    log_success "VS Code configuration created"
}

validate_installation() {
    log_step "Validating installation"
    
    # Check virtual environment
    if [[ ! -d "$VENV_DIR" ]]; then
        log_error "Virtual environment not found"
        return 1
    fi
    
    # Check Python in venv
    if [[ ! -f "$VENV_DIR/bin/python" ]]; then
        log_error "Python interpreter not found in virtual environment"
        return 1
    fi
    
    # Check if main dependencies are installed
    source "$VENV_DIR/bin/activate"
    if ! python -c "import os, sys; import dotenv" 2>/dev/null; then
        log_error "Required dependencies not properly installed"
        return 1
    fi
    
    log_success "Installation validated successfully"
}

print_completion_summary() {
    echo ""
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    log_success "🎉 Professional Multi-Agent Genie System Setup Complete!"
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    echo ""
    echo "📋 Next Steps:"
    echo "   1. Edit configuration: nano .env"
    echo "   2. Activate environment: source .venv/bin/activate"
    echo "   3. Run the demo: python main.py"
    echo ""
    echo "🔧 Development Options:"
    echo "   • VS Code: Press F5 to run with debugging"
    echo "   • Terminal: python main.py"
    echo "   • Clean setup: ./setup.sh --clean"
    echo ""
    echo "📁 Project Structure:"
    echo "   ├── main.py           # Main application"
    echo "   ├── .env              # Your configuration"
    echo "   ├── .venv/            # Virtual environment"
    echo "   └── .vscode/          # VS Code settings"
    echo ""
    log_info "Environment ready for development!"
}

# Main execution
main() {
    echo "🚀 Professional Multi-Agent Genie System Setup"
    echo "=============================================="
    echo ""
    
    check_python_version
    cleanup_existing
    setup_virtual_environment
    install_dependencies
    create_environment_file
    setup_gitignore
    setup_vscode_config
    validate_installation
    print_completion_summary
}

# Error handling
trap 'log_error "Setup failed at line $LINENO. Check the error above."' ERR

# Run main function
main "$@"
