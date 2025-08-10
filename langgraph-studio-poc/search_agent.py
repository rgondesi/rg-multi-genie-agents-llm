import os
from typing import Dict, Any, List
from dotenv import load_dotenv

from langchain_openai import AzureChatOpenAI
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict, Annotated

# Load environment variables
load_dotenv()

class State(TypedDict):
    """Define the state structure for our graph"""
    messages: Annotated[List[Any], add_messages]
    search_results: List[Dict[str, Any]]

class SearchAgent:
    """A simple search agent using LangGraph, Tavily, and Azure OpenAI"""
    
    def __init__(self):
        # Initialize Azure OpenAI
        self.llm = AzureChatOpenAI(
            azure_deployment=os.getenv("AZURE_DEPLOYMENT_NAME"),
            azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
            api_key=os.getenv("AZURE_OPENAI_API_KEY"),
            api_version="2024-02-01",
            temperature=0.1
        )
        
        # Initialize Tavily search tool
        self.search_tool = TavilySearchResults(
            api_key=os.getenv("TAVILY_API_KEY"),
            max_results=3
        )
        
        # Build the graph
        self.graph = self._build_graph()
    
    def _build_graph(self):
        """Build the LangGraph workflow"""
        workflow = StateGraph(State)
        
        # Add nodes
        workflow.add_node("search", self._search_node)
        workflow.add_node("analyze", self._analyze_node)
        workflow.add_node("respond", self._respond_node)
        
        # Define the flow
        workflow.set_entry_point("search")
        workflow.add_edge("search", "analyze")
        workflow.add_edge("analyze", "respond")
        workflow.add_edge("respond", END)
        
        return workflow.compile()
    
    def _search_node(self, state: State) -> State:
        """Search for information using Tavily"""
        print("🔍 Searching for information...")
        
        # Get the last user message
        user_message = state["messages"][-1].content
        
        # Perform search
        search_results = self.search_tool.invoke({"query": user_message})
        
        print(f"Found {len(search_results)} search results")
        
        return {
            "messages": state["messages"],
            "search_results": search_results
        }
    
    def _analyze_node(self, state: State) -> State:
        """Analyze search results to determine relevance"""
        print("🧠 Analyzing search results...")
        
        # For now, we'll just pass through the results
        # You could add more sophisticated analysis here
        return state
    
    def _respond_node(self, state: State) -> State:
        """Generate a response based on search results"""
        print("💬 Generating response...")
        
        user_question = state["messages"][-1].content
        search_results = state["search_results"]
        
        # Format search results for the LLM
        formatted_results = "\n\n".join([
            f"Source: {result.get('url', 'Unknown')}\n"
            f"Title: {result.get('title', 'No title')}\n"
            f"Content: {result.get('content', 'No content')}"
            for result in search_results
        ])
        
        # Create system prompt
        system_prompt = """You are a helpful AI assistant that provides accurate, well-researched answers based on current information from web searches. 

When answering:
1. Synthesize information from the provided search results
2. Cite your sources by mentioning the titles or URLs
3. Be concise but comprehensive
4. If the search results don't contain enough information, acknowledge this limitation
5. Provide helpful context and explanations"""

        # Create messages for the LLM
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=f"""
User Question: {user_question}

Search Results:
{formatted_results}

Please provide a comprehensive answer to the user's question based on the search results above.
""")
        ]
        
        # Generate response
        response = self.llm.invoke(messages)
        
        # Add the response to messages
        updated_messages = state["messages"] + [AIMessage(content=response.content)]
        
        return {
            "messages": updated_messages,
            "search_results": state["search_results"]
        }
    
    def search_and_respond(self, query: str) -> str:
        """Main method to search and respond to a query"""
        print(f"🚀 Processing query: {query}")
        
        initial_state = {
            "messages": [HumanMessage(content=query)],
            "search_results": []
        }
        
        # Run the graph
        result = self.graph.invoke(initial_state)
        
        # Return the final AI response
        return result["messages"][-1].content

def main():
    """Interactive demo of the search agent"""
    print("🌟 LangGraph Search Agent Demo")
    print("Powered by Tavily Search + Azure OpenAI")
    print("-" * 50)
    
    # Check for required environment variables
    required_vars = [
        "TAVILY_API_KEY",
        "AZURE_OPENAI_API_KEY",
        "AZURE_OPENAI_ENDPOINT",
        "AZURE_DEPLOYMENT_NAME"
    ]
    
    missing_vars = [var for var in required_vars if not os.getenv(var)]
    if missing_vars:
        print(f"❌ Missing required environment variables: {', '.join(missing_vars)}")
        print("Please check your .env file and ensure all required variables are set.")
        return
    
    try:
        # Initialize the agent
        agent = SearchAgent()
        print("✅ Agent initialized successfully!")
        
        # Interactive loop
        while True:
            print("\n" + "="*50)
            query = input("Enter your search query (or 'quit' to exit): ").strip()
            
            if query.lower() in ['quit', 'exit', 'q']:
                print("👋 Goodbye!")
                break
            
            if not query:
                print("Please enter a valid query.")
                continue
            
            try:
                print("\n" + "-"*30)
                response = agent.search_and_respond(query)
                print("\n📝 Response:")
                print(response)
                
            except Exception as e:
                print(f"❌ Error processing query: {str(e)}")
                
    except Exception as e:
        print(f"❌ Failed to initialize agent: {str(e)}")
        print("Please check your API keys and configuration.")

if __name__ == "__main__":
    main()

# Export the graph for LangGraph Studio
def create_graph():
    """Create and return a graph instance for LangGraph Studio"""
    agent = SearchAgent()
    return agent.graph

# Make the graph available for LangGraph Studio
graph = create_graph()
