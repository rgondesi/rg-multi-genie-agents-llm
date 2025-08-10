# LangGraph Search Agent

A powerful search agent built with LangGraph Studio that combines Tavily web search with Azure OpenAI to provide intelligent, up-to-date answers to your questions.

## 🌟 Features

- **Web Search Integration**: Uses Tavily API for real-time web search
- **AI-Powered Analysis**: Leverages Azure OpenAI for intelligent response generation
- **Graph-Based Workflow**: Built with LangGraph for structured, maintainable AI workflows
- **Interactive Interface**: Command-line interface for easy testing
- **Comprehensive Logging**: Detailed process tracking for debugging

## 🏗️ Architecture

The search agent follows a three-stage workflow:

1. **Search**: Query Tavily API for relevant web results
2. **Analyze**: Process and evaluate search results
3. **Respond**: Generate comprehensive answers using Azure OpenAI

```
User Query → Search (Tavily) → Analyze → Respond (Azure OpenAI) → Final Answer
```

## 📋 Prerequisites

- Python 3.8 or higher
- Tavily API key (free tier available)
- Azure OpenAI subscription and deployment
- Git (for version control)

## 🚀 Quick Start

### 1. Clone and Setup

```bash
# Clone the repository
git clone <your-repo-url>
cd langgraph-studio-poc

# Create virtual environment
python -m venv venv

# Activate virtual environment
# On macOS/Linux:
source venv/bin/activate
# On Windows:
# venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Environment Configuration

Create a `.env` file in the project root with your API credentials:

```env
# Tavily API Key (Get from: https://tavily.com/)
TAVILY_API_KEY=your_tavily_api_key_here

# Azure OpenAI Configuration
AZURE_OPENAI_API_KEY=your_azure_openai_api_key
AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/
AZURE_DEPLOYMENT_NAME=your-gpt-deployment-name

# Optional: LangSmith Tracing (for debugging)
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=your_langsmith_api_key
LANGCHAIN_PROJECT=langgraph-studio-demo
```

### 3. Run the Application

```bash
python search_agent.py
```

## 🔧 Detailed Setup Instructions

### Step 1: Get Tavily API Key

1. Visit [Tavily.com](https://tavily.com/)
2. Sign up for a free account
3. Navigate to your dashboard
4. Copy your API key
5. Add it to your `.env` file

### Step 2: Configure Azure OpenAI

1. **Azure Portal Setup**:
   - Go to [Azure Portal](https://portal.azure.com/)
   - Create an "Azure OpenAI" resource
   - Note the endpoint URL and API key

2. **Deploy a Model**:
   - In your Azure OpenAI resource, go to "Model Deployments"
   - Deploy a GPT model (e.g., gpt-4, gpt-35-turbo)
   - Note the deployment name

3. **Update Environment Variables**:
   ```env
   AZURE_OPENAI_API_KEY=your_api_key_from_azure
   AZURE_OPENAI_ENDPOINT=https://your-resource-name.openai.azure.com/
   AZURE_DEPLOYMENT_NAME=your-deployment-name
   ```

### Step 3: Optional - LangSmith Integration

For advanced debugging and monitoring:

1. Visit [LangSmith](https://smith.langchain.com/)
2. Create an account and get your API key
3. Add to `.env`:
   ```env
   LANGCHAIN_TRACING_V2=true
   LANGCHAIN_API_KEY=your_langsmith_key
   LANGCHAIN_PROJECT=your_project_name
   ```

## 💻 Usage Examples

### Basic Search

```bash
$ python search_agent.py
🌟 LangGraph Search Agent Demo
Powered by Tavily Search + Azure OpenAI
--------------------------------------------------
✅ Agent initialized successfully!

==================================================
Enter your search query (or 'quit' to exit): What are the latest developments in AI?

🚀 Processing query: What are the latest developments in AI?
🔍 Searching for information...
Found 3 search results
🧠 Analyzing search results...
💬 Generating response...

📝 Response:
Based on the latest information, here are some key developments in AI:

1. **Large Language Models Evolution**: Recent advances in models like GPT-4 and Claude have shown improved reasoning capabilities...

[Detailed response continues...]
```

### Sample Queries

- "What are the latest tech trends in 2024?"
- "How does climate change affect renewable energy adoption?"
- "What are the best practices for Python development?"
- "Latest news about space exploration"

## 📁 Project Structure

```
langgraph-studio-poc/
├── .env                    # Environment variables (not in repo)
├── .gitignore             # Git ignore rules
├── requirements.txt       # Python dependencies
├── search_agent.py       # Main application code
├── README.md             # This file
└── langgraph.json        # LangGraph Studio configuration
```

## 🔧 Configuration

### LangGraph Studio Configuration

The `langgraph.json` file configures the LangGraph Studio environment:

```json
{
  "dependencies": [
    "langchain",
    "langgraph",
    "langchain-community",
    "langchain-openai",
    "tavily-python",
    "python-dotenv"
  ],
  "graphs": {
    "search_agent": "./search_agent.py:SearchAgent"
  }
}
```

### Customization Options

1. **Search Parameters**: Modify `max_results` in Tavily configuration
2. **AI Model Settings**: Adjust `temperature` and other parameters
3. **Response Format**: Customize the system prompt for different response styles
4. **Workflow Logic**: Add new nodes to the graph for additional processing steps

## 🐛 Troubleshooting

### Common Issues

1. **Import Errors**:
   ```bash
   # Make sure virtual environment is activated
   source venv/bin/activate
   pip install -r requirements.txt
   ```

2. **API Key Issues**:
   - Verify all keys are correctly set in `.env`
   - Check that `.env` file is in the project root
   - Ensure no extra spaces in API keys

3. **Azure OpenAI Errors**:
   - Verify your deployment name matches the one in Azure
   - Check that your model is deployed and available
   - Ensure your Azure subscription has sufficient quota

4. **Tavily Search Errors**:
   - Verify your Tavily API key is valid
   - Check your Tavily usage limits

### Debug Mode

To enable detailed logging:

```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

## 🚀 Advanced Usage

### Programmatic Usage

```python
from search_agent import SearchAgent

# Initialize agent
agent = SearchAgent()

# Get response
response = agent.search_and_respond("Your question here")
print(response)
```

### Batch Processing

```python
queries = [
    "What is quantum computing?",
    "Latest news in renewable energy",
    "Best practices for machine learning"
]

for query in queries:
    response = agent.search_and_respond(query)
    print(f"Q: {query}")
    print(f"A: {response}\n")
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🆘 Support

If you encounter any issues or have questions:

1. Check the troubleshooting section above
2. Review the [LangGraph documentation](https://langchain-ai.github.io/langgraph/)
3. Check [Tavily API documentation](https://docs.tavily.com/)
4. Review [Azure OpenAI documentation](https://docs.microsoft.com/en-us/azure/cognitive-services/openai/)

## 🔮 Future Enhancements

- [ ] Web interface using Streamlit or Gradio
- [ ] Support for multiple search engines
- [ ] Conversation memory and context
- [ ] Export results to different formats
- [ ] Advanced filtering and ranking of search results
- [ ] Integration with more LangChain tools

---

**Happy Searching! 🔍✨**
