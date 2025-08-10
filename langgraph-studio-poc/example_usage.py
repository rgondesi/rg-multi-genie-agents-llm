#!/usr/bin/env python3
"""
Example usage of the LangGraph Search Agent
"""

import os
import sys
from search_agent import SearchAgent

def run_examples():
    """Run example queries to demonstrate the search agent capabilities"""
    
    print("🌟 LangGraph Search Agent - Example Demo")
    print("=" * 50)
    
    # Check environment variables
    required_vars = [
        "TAVILY_API_KEY",
        "AZURE_OPENAI_API_KEY", 
        "AZURE_OPENAI_ENDPOINT",
        "AZURE_DEPLOYMENT_NAME"
    ]
    
    missing_vars = [var for var in required_vars if not os.getenv(var)]
    if missing_vars:
        print(f"❌ Missing environment variables: {', '.join(missing_vars)}")
        print("Please check your .env file")
        return
    
    try:
        # Initialize agent
        agent = SearchAgent()
        print("✅ Agent initialized successfully!\n")
        
        # Example queries
        examples = [
            "What are the latest developments in artificial intelligence?",
            "How does renewable energy compare to fossil fuels in 2024?", 
            "What are the best programming languages to learn this year?"
        ]
        
        for i, query in enumerate(examples, 1):
            print(f"\n🔍 Example {i}: {query}")
            print("-" * 60)
            
            try:
                response = agent.search_and_respond(query)
                print(f"📝 Response:\n{response}")
                
            except Exception as e:
                print(f"❌ Error: {str(e)}")
            
            print("\n" + "=" * 60)
            
    except Exception as e:
        print(f"❌ Failed to initialize agent: {str(e)}")

if __name__ == "__main__":
    run_examples()
