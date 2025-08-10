#!/usr/bin/env python3
"""
Test script to verify the LangGraph search agent works locally.
This helps debug issues before running in LangGraph Studio.
"""

import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

def test_search_agent():
    """Test the search agent locally."""
    try:
        # Import our search agent
        from search_agent_module.search_agent import graph
        
        print("✅ Successfully imported the graph")
        print(f"Graph type: {type(graph)}")
        print(f"Graph nodes: {list(graph.nodes.keys())}")
        
        # Test with a simple query
        test_query = "What is the latest news about AI in 2024?"
        print(f"\n🔍 Testing with query: {test_query}")
        
        # Run the graph with correct input format
        from langchain_core.messages import HumanMessage
        initial_state = {
            "messages": [HumanMessage(content=test_query)],
            "search_results": []
        }
        
        result = graph.invoke(initial_state)
        
        print("\n✅ Graph execution successful!")
        print(f"Result keys: {list(result.keys())}")
        
        # Get the final AI response
        if "messages" in result and result["messages"]:
            final_message = result["messages"][-1]
            print(f"Final response: {final_message.content[:200]}...")
        else:
            print("No messages found in result")
        
        return True
        
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return False
    except Exception as e:
        print(f"❌ Execution error: {e}")
        print(f"Error type: {type(e)}")
        return False

def check_environment():
    """Check if all required environment variables are set."""
    required_vars = [
        'TAVILY_API_KEY',
        'AZURE_OPENAI_API_KEY', 
        'AZURE_OPENAI_ENDPOINT',
        'AZURE_DEPLOYMENT_NAME'
    ]
    
    print("🔧 Checking environment variables:")
    all_set = True
    
    for var in required_vars:
        value = os.getenv(var)
        if value:
            # Mask sensitive values
            masked_value = value[:8] + "..." if len(value) > 8 else "***"
            print(f"  ✅ {var}: {masked_value}")
        else:
            print(f"  ❌ {var}: Not set")
            all_set = False
    
    return all_set

if __name__ == "__main__":
    print("🚀 Testing LangGraph Search Agent")
    print("=" * 50)
    
    # Check environment
    if not check_environment():
        print("\n❌ Missing required environment variables. Please check your .env file.")
        exit(1)
    
    # Test the graph
    print("\n" + "=" * 50)
    if test_search_agent():
        print("\n🎉 All tests passed! The graph is working correctly.")
        print("You can now try running LangGraph Studio.")
    else:
        print("\n❌ Tests failed. Please check the error messages above.")
