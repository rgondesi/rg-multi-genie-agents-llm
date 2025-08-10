# Professional Multi-Agent Genie System

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![Databricks](https://img.shields.io/badge/platform-Databricks-red.svg)](https://databricks.com/)
[![MLflow](https://img.shields.io/badge/tracking-MLflow-green.svg)](https://mlflow.org/)

A streamlined, production-ready multi-agent system showcasing intelligent routing and orchestration with Databricks MLflow integration.

## ✨ Features

- 🎯 **Intelligent Agent Routing** - Automatic query classification and agent selection
- 📊 **MLflow Integration** - Complete experiment tracking and monitoring
- 🔧 **Professional Setup** - One-command development environment
- 🐛 **VS Code Integration** - Ready-to-use debugging configuration
- 🔒 **Environment Security** - Secure credential management
- 📈 **Comprehensive Reporting** - Detailed execution metrics and summaries

## 🚀 Quick Start

### 1. Setup Environment

```bash
chmod +x setup.sh && ./setup.sh
```

### 2. Configure Credentials

```bash
nano .env
```

Add your Databricks workspace URL and token:

```env
DATABRICKS_HOST=https://your-workspace.cloud.databricks.com
DATABRICKS_TOKEN=your_databricks_token_here
```

### 3. Run Demo

```bash
source .venv/bin/activate
python main.py
```

## 🏗️ Project Structure

```
ultra-minimal-demo/
├── 📁 .vscode/           # VS Code configuration
├── 📁 .venv/             # Virtual environment (auto-created)
├── 📄 main.py            # Complete application
├── 📄 requirements.txt   # Dependencies
├── 📄 .env               # Your configuration
├── 📄 setup.sh           # One-command setup
└── 📄 README.md          # This file
```

## 🎯 Demo Agents

| Agent                 | Purpose                    | Example Query                       |
| --------------------- | -------------------------- | ----------------------------------- |
| 🍞 **BakehouseGenie** | Sales & product analytics  | "Top selling bakery products"       |
| 🌤️ **WeatherGenie**   | Weather & climate analysis | "Weather forecast for NYC"          |
| 🚕 **TaxiGenie**      | Transportation insights    | "Busiest taxi pickup locations"     |
| 💻 **Coder**          | Code generation & analysis | "Write a Python factorial function" |

## 📊 MLflow Integration

All interactions are automatically tracked in Databricks MLflow:

- **Query Routing Decisions** - Which agent was selected and why
- **Performance Metrics** - Response times and success rates
- **Agent Distribution** - Usage patterns across agents
- **Error Tracking** - Failed queries with detailed diagnostics

View in Databricks: `Machine Learning → Experiments → Multi-Agent-Genie-Demo`

## 🔧 Development

### VS Code Setup

The setup script automatically configures VS Code with:

- Python interpreter path
- Environment variable loading
- Debugging configurations
- Code formatting (Black)

**Run with debugging:** Press `F5` in VS Code

### Clean Installation

```bash
./setup.sh --clean
```

### Skip VS Code Config

```bash
./setup.sh --skip-vscode
```

## 📈 System Requirements

- **Python:** 3.8 or higher
- **Platform:** Databricks workspace with MLflow
- **Dependencies:** See `requirements.txt`
- **Credentials:** Databricks personal access token

## 🎭 Demo Scenarios

The system demonstrates 5 comprehensive scenarios:

1. **Bakehouse Analytics** - Product sales analysis
2. **Weather Intelligence** - Forecast and climate data
3. **Transportation Analysis** - NYC taxi patterns
4. **Code Generation** - Python function creation
5. **Cross-Domain Query** - Multi-agent coordination

## 🔍 Troubleshooting

### Environment Issues

```bash
# Check Python version
python3 --version

# Recreate environment
./setup.sh --clean

# Verify dependencies
source .venv/bin/activate && python -c "import mlflow, databricks"
```

### Databricks Connection

- Verify your workspace URL format: `https://your-workspace.cloud.databricks.com`
- Check token permissions and expiration
- Ensure MLflow is enabled in your workspace

### Performance

- Demo responses are simulated for speed
- Real agents would connect to actual Databricks Genie spaces
- Processing time includes MLflow logging overhead

## 🏆 Professional Standards

This implementation follows enterprise-grade practices:

- ✅ **Type Safety** - Full type hints throughout
- ✅ **Error Handling** - Comprehensive exception management
- ✅ **Configuration** - Environment-driven setup
- ✅ **Logging** - Professional structured logging
- ✅ **Documentation** - Complete inline documentation
- ✅ **Testing** - Built-in validation and health checks
- ✅ **Security** - Secure credential handling

## 📝 License

MIT License - See LICENSE file for details.

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

---

**🎯 Ready to explore multi-agent intelligence?**  
Run `./setup.sh` and start your journey!
