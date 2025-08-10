# LangGraph Studio Input Guide
# ==========================

# ✅ CORRECT: Input formats that work in LangGraph Studio

## Option 1: Simple string input
"What are the best selling products in the bakehouse?"

## Option 2: Dictionary with 'input' key
{
  "input": "What's the weather forecast for New York?"
}

## Option 3: Dictionary with 'query' key  
{
  "query": "Show me taxi pickup data for Manhattan"
}

## Option 4: Message format
{
  "messages": [
    {
      "content": "Tell me about sales performance"
    }
  ]
}

# 🎯 Test Queries for LangGraph Studio:

# Bakehouse Agent Tests:
- "What are the top 5 best-selling products?"
- "Show me bakery sales data"
- "Tell me about bread revenue"

# Weather Agent Tests:  
- "What's the weather forecast for NYC?"
- "Show me climate data"
- "Tell me about temperature trends"

# Taxi Agent Tests:
- "Show me taxi pickup locations in Manhattan"
- "What are the busiest transportation routes?"
- "Tell me about NYC taxi patterns"

# General Tests:
- "Tell me about sales performance"
- "Show me business metrics"
- "What data do you have available?"

# 🚀 Studio Usage:
# 1. Open: https://smith.langchain.com/studio/?baseUrl=http://127.0.0.1:2024
# 2. Select "multi_agent_genie" graph
# 3. Enter any of the above inputs
# 4. Watch the workflow execute step-by-step
# 5. Debug by clicking on each node to see state changes
