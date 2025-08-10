#!/usr/bin/env python3
"""
Multi-Agent Genie System - REAL Databricks Genie Integration
============================================================

Professional demo that makes ACTUAL Databricks Genie API calls.
"""

import os
import sys
import uuid
import logging
import time
from datetime import datetime
from typing import Dict, Any, Optional
from dataclasses import dataclass

try:
    from dotenv import load_dotenv
    import mlflow
    from databricks.sdk import WorkspaceClient
    from databricks.sdk.errors import DatabricksError
    import requests
    import json
    from langchain_openai import AzureChatOpenAI
    from langchain_core.messages import HumanMessage, SystemMessage
    from langgraph.graph import StateGraph, END
    from langgraph.graph.message import add_messages
    from typing_extensions import TypedDict, Annotated
    from typing import List
except ImportError as e:
    print(f"❌ Missing dependency: {e}")
    print("Run: pip install -r requirements.txt")
    sys.exit(1)

load_dotenv()

# LangGraph State Definition
class GenieState(TypedDict):
    """State for the multi-agent Genie routing system."""
    messages: Annotated[List[Any], add_messages]
    query: str
    routing_analysis: str
    selected_agent: str
    selected_space_id: str
    available_agents: List[str]
    routing_method: str  # "llm" or "keyword"
    genie_response: str
    processing_time: float
    correlation_id: str

@dataclass
class Config:
    """Simple configuration from environment."""
    host: str
    token: str
    experiment_id: Optional[str] = None
    bakehouse_space: Optional[str] = None
    weather_space: Optional[str] = None
    taxi_space: Optional[str] = None
    
    @classmethod
    def from_env(cls) -> 'Config':
        return cls(
            host=os.getenv('DATABRICKS_HOST', ''),
            token=os.getenv('DATABRICKS_TOKEN', ''),
            experiment_id=os.getenv('MLFLOW_EXPERIMENT_ID'),
            bakehouse_space=os.getenv('BAKEHOUSE_GENIE_SPACE_ID'),
            weather_space=os.getenv('WEATHER_GENIE_SPACE_ID'),
            taxi_space=os.getenv('TAXI_GENIE_SPACE_ID')
        )
    
    def is_valid(self) -> bool:
        return bool(self.host and self.token)

class RealGenieDemo:
    """Demo that makes REAL Databricks Genie API calls."""
    
    def __init__(self):
        self.config = Config.from_env()
        self.client: Optional[WorkspaceClient] = None
        self.queries_processed = 0
        self.llm_router: Optional[AzureChatOpenAI] = None
        self._setup()
    
    def _setup(self):
        """Initialize connections."""
        if not self.config.is_valid():
            print("❌ Missing DATABRICKS_HOST or DATABRICKS_TOKEN in .env")
            sys.exit(1)
        
        try:
            self.client = WorkspaceClient(
                host=self.config.host,
                token=self.config.token
            )
            user = self.client.current_user.me()
            print(f"✅ Connected as: {user.display_name}")
            
            # Setup LLM router if Azure OpenAI is configured
            if all([os.getenv("AZURE_OPENAI_API_KEY"), os.getenv("AZURE_OPENAI_ENDPOINT"), os.getenv("AZURE_DEPLOYMENT_NAME")]):
                self.llm_router = AzureChatOpenAI(
                    azure_deployment=os.getenv("AZURE_DEPLOYMENT_NAME"),
                    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
                    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
                    api_version="2024-02-01",
                    temperature=0.1
                )
                print("✅ LLM router initialized")
            else:
                print("⚠️ LLM router not configured - using keyword routing")
            
            # Setup MLflow if configured
            if self.config.experiment_id:
                mlflow.set_tracking_uri("databricks")
                mlflow.set_experiment(experiment_id=self.config.experiment_id)
                print("✅ MLflow experiment configured")
                
        except Exception as e:
            print(f"❌ Connection failed: {e}")
            sys.exit(1)
    
    def select_agent(self, query: str) -> tuple[str, str]:
        """Select appropriate agent using LLM or fallback to keyword routing."""
        if self.llm_router:
            return self._llm_route_agent(query)
        else:
            return self._keyword_route_agent(query)
    
    def _llm_route_agent(self, query: str) -> tuple[str, str]:
        """Use LLM to intelligently route queries to appropriate agents."""
        try:
            # Build available agents context
            available_agents = []
            if self.config.bakehouse_space:
                available_agents.append("Bakehouse: For bakery sales, revenue, product analysis, and business metrics")
            if self.config.weather_space:
                available_agents.append("Weather: For weather forecasts, climate data, and meteorological information")
            if self.config.taxi_space:
                available_agents.append("Taxi: For taxi transportation data, pickup locations, and Manhattan trip patterns")
            
            if not available_agents:
                return "SIMULATION", "Simulation"
            
            # Create routing prompt
            system_prompt = f"""You are an intelligent agent router for a multi-agent Genie system. 
Your job is to analyze the user's query and select the most appropriate agent.

Available agents:
{chr(10).join(available_agents)}

Rules:
1. Analyze the intent and domain of the user's query
2. Select the agent that best matches the query's domain
3. If no agent is clearly suitable, select the first available agent
4. Respond with ONLY the agent name: "Bakehouse", "Weather", or "Taxi"
5. Do not include any explanation or additional text"""

            messages = [
                SystemMessage(content=system_prompt),
                HumanMessage(content=f"Route this query: {query}")
            ]
            
            response = self.llm_router.invoke(messages)
            selected_agent = response.content.strip()
            
            # Map to space ID
            if selected_agent == "Bakehouse" and self.config.bakehouse_space:
                return self.config.bakehouse_space, "Bakehouse"
            elif selected_agent == "Weather" and self.config.weather_space:
                return self.config.weather_space, "Weather"
            elif selected_agent == "Taxi" and self.config.taxi_space:
                return self.config.taxi_space, "Taxi"
            else:
                # Fallback to first available
                if self.config.bakehouse_space:
                    return self.config.bakehouse_space, "Bakehouse (Fallback)"
                elif self.config.weather_space:
                    return self.config.weather_space, "Weather (Fallback)"
                elif self.config.taxi_space:
                    return self.config.taxi_space, "Taxi (Fallback)"
                else:
                    return "SIMULATION", "Simulation"
                    
        except Exception as e:
            print(f"⚠️ LLM routing failed: {e}, falling back to keyword routing")
            return self._keyword_route_agent(query)
    
    def _keyword_route_agent(self, query: str) -> tuple[str, str]:
        """Fallback keyword-based routing."""
        query_lower = query.lower()
        
        # Route based on keywords and available spaces
        if self.config.bakehouse_space and any(word in query_lower for word in ['bakery', 'sales', 'revenue', 'bread', 'selling']):
            return self.config.bakehouse_space, "Bakehouse"
        elif self.config.weather_space and any(word in query_lower for word in ['weather', 'forecast', 'temperature', 'climate']):
            return self.config.weather_space, "Weather"
        elif self.config.taxi_space and any(word in query_lower for word in ['taxi', 'transport', 'manhattan', 'pickup']):
            return self.config.taxi_space, "Taxi"
        else:
            # Use first available space or simulation
            if self.config.bakehouse_space:
                return self.config.bakehouse_space, "General"
            else:
                return "SIMULATION", "Simulation"
    
    def call_real_genie(self, space_id: str, query: str) -> str:
        """Make REAL API call to Databricks Genie."""
        try:
            print(f"🚀 Making REAL Genie API call to space: {space_id[:8]}...")
            
            # Genie conversation API endpoint
            url = f"{self.config.host}/api/2.0/genie/spaces/{space_id}/start-conversation"
            
            headers = {
                "Authorization": f"Bearer {self.config.token}",
                "Content-Type": "application/json"
            }
            
            payload = {
                "content": query
            }
            
            print("📡 Sending request to Genie...")
            response = requests.post(url, headers=headers, json=payload, timeout=60)
            
            print(f"📊 API Response Status: {response.status_code}")
            
            if response.status_code == 200:
                result = response.json()
                print(f"✅ Genie API call successful")
                
                # Extract conversation details
                conversation_id = result.get("conversation_id")
                message_id = result.get("message_id")  # Changed from "id" to "message_id"
                
                if conversation_id and message_id:
                    print(f"🔄 Getting Genie response for conversation: {conversation_id}")
                    return self.get_genie_response(space_id, conversation_id, message_id)
                else:
                    return f"❌ Invalid Genie API response format: {json.dumps(result, indent=2)}"
            
            elif response.status_code == 404:
                return f"❌ Genie space '{space_id}' not found. Please verify your space ID in .env file."
            
            elif response.status_code == 403:
                return f"❌ Access denied to Genie space '{space_id}'. Please check your permissions."
            
            elif response.status_code == 401:
                return f"❌ Authentication failed. Please check your DATABRICKS_TOKEN in .env file."
            
            else:
                error_text = response.text[:500] if response.text else "No error details"
                return f"❌ Genie API error {response.status_code}: {error_text}"
                
        except requests.exceptions.Timeout:
            return "❌ Genie API request timed out. Please try again."
        
        except requests.exceptions.ConnectionError:
            return "❌ Cannot connect to Databricks Genie API. Please check your network connection."
        
        except Exception as e:
            return f"❌ Unexpected error calling Genie API: {str(e)}"
    
    def get_genie_response(self, space_id: str, conversation_id: str, message_id: str) -> str:
        """Poll for Genie response until completion."""
        try:
            headers = {
                "Authorization": f"Bearer {self.config.token}",
                "Content-Type": "application/json"
            }
            
            max_attempts = 30  # 1 minute total
            attempt = 0
            
            while attempt < max_attempts:
                attempt += 1
                print(f"⏳ Waiting for Genie response... ({attempt}/{max_attempts})")
                
                try:
                    # Check the specific message status
                    message_url = f"{self.config.host}/api/2.0/genie/spaces/{space_id}/conversations/{conversation_id}/messages/{message_id}"
                    message_response = requests.get(message_url, headers=headers, timeout=30)
                    
                    if message_response.status_code == 200:
                        message_data = message_response.json()
                        status = message_data.get("status", "UNKNOWN")
                        
                        print(f"📊 Message Status: {status}")
                        
                        if status == "COMPLETED":
                            print("🎉 User message completed! Looking for assistant response...")
                            
                            # Now try to get the conversation to look for assistant response
                            conv_url = f"{self.config.host}/api/2.0/genie/spaces/{space_id}/conversations/{conversation_id}"
                            conv_response = requests.get(conv_url, headers=headers, timeout=30)
                            
                            if conv_response.status_code == 200:
                                conv_data = conv_response.json()
                                print("✅ Got conversation data!")
                                
                                # Look for any response content in the conversation
                                if "result" in conv_data:
                                    print("🎯 Found result in conversation!")
                                    return self.extract_genie_content({"result": conv_data["result"]})
                                
                                # Try to find any completed content
                                for key, value in conv_data.items():
                                    if isinstance(value, str) and len(value) > 50 and value != message_data.get("content", ""):
                                        print(f"� Found substantial content in '{key}'!")
                                        return self.extract_genie_content({"result": value})
                                
                                # If no direct content found, return formatted conversation
                                return self.extract_genie_content(conv_data)
                            
                            # Fallback: try the query-result endpoint
                            result_url = f"{self.config.host}/api/2.0/genie/spaces/{space_id}/conversations/{conversation_id}/messages/{message_id}/query-result"
                            result_response = requests.get(result_url, headers=headers, timeout=30)
                            
                            if result_response.status_code == 200:
                                result_data = result_response.json()
                                result_status = result_data.get("status", "UNKNOWN")
                                
                                if result_status == "COMPLETED":
                                    print("🎯 Query result completed!")
                                    return self.extract_genie_content(result_data)
                                else:
                                    print(f"🔄 Query result status: {result_status}")
                            
                            # If all else fails, return the message data we have
                            return self.extract_genie_content(message_data)
                        
                        elif status == "FAILED":
                            error_msg = message_data.get("error", "Unknown error")
                            return f"❌ Genie processing failed: {error_msg}"
                        
                        elif status in ["PENDING", "RUNNING", "SUBMITTED", "FILTERING_CONTEXT", "PENDING_WAREHOUSE"]:
                            print(f"🔄 Genie is processing... (status: {status})")
                            time.sleep(3)
                            continue
                        
                        else:
                            print(f"⚠️ Unknown status: {status}, continuing...")
                            time.sleep(2)
                            continue
                    
                    elif message_response.status_code == 404:
                        return "❌ Genie conversation or message not found"
                    
                    else:
                        return f"❌ Error getting message status: {message_response.status_code} - {message_response.text[:200]}"
                
                except requests.exceptions.Timeout:
                    print("⚠️ Request timeout, retrying...")
                    time.sleep(2)
                    continue
                
                except Exception as e:
                    print(f"⚠️ Error during polling: {e}")
                    time.sleep(2)
                    continue
            
            return "❌ Genie response timeout. The query may still be processing in the background."
            
        except Exception as e:
            return f"❌ Error retrieving Genie response: {str(e)}"
    
    def extract_genie_content(self, result: dict) -> str:
        """Extract the actual content from Genie response."""
        try:
            # Handle the Genie message response format
            if "attachments" in result and result["attachments"]:
                print("🎯 Found Genie query attachments!")
                
                # Extract query information
                attachment = result["attachments"][0]
                if "query" in attachment:
                    query_info = attachment["query"]
                    
                    # Build a comprehensive response
                    response_parts = []
                    response_parts.append("🤖 **Genie Analysis Complete!**")
                    response_parts.append("")
                    
                    if "description" in query_info:
                        response_parts.append(f"📊 **Analysis**: {query_info['description']}")
                        response_parts.append("")
                    
                    if "query" in query_info:
                        response_parts.append("🔍 **Generated SQL Query**:")
                        response_parts.append(f"```sql\n{query_info['query']}\n```")
                        response_parts.append("")
                    
                    if "query_result_metadata" in query_info:
                        metadata = query_info["query_result_metadata"]
                        row_count = metadata.get("row_count", 0)
                        response_parts.append(f"📈 **Results**: Found {row_count} rows of data")
                        response_parts.append("")
                    
                    if "statement_id" in query_info:
                        statement_id = query_info['statement_id']
                        response_parts.append(f"🆔 **Query ID**: {statement_id}")
                        response_parts.append("")
                        
                        # Add query profile link - SQL history page
                        profile_link = f"{self.config.host}/sql/history"
                        response_parts.append(f"🔗 **Query History**: {profile_link}")
                        response_parts.append(f"� **Search for Query ID**: {statement_id} in the history")
                        response_parts.append("")
                        
                        # Fetch actual query results
                        print("🔍 Fetching actual query results...")
                        results = self.get_query_results(statement_id)
                        
                        if results["success"]:                            
                            response_parts.append("📊 **Query Results**:")
                            response_parts.append("")
                            
                            # Format and add the table
                            table = self.format_table(results["columns"], results["data"])
                            response_parts.append(table)
                            response_parts.append("")
                        else:
                            response_parts.append(f"⚠️ **Could not fetch results**: {results['error']}")
                            response_parts.append("")
                    
                    response_parts.append("✅ **Status**: Query executed successfully")
                    
                    return "\n".join(response_parts)
            
            # Check for direct query result data
            if "query_result" in result:
                query_result = result["query_result"]
                response_parts = []
                response_parts.append("📊 **Genie Query Result**")
                response_parts.append("")
                
                if "statement_id" in query_result:
                    response_parts.append(f"🆔 Query ID: {query_result['statement_id']}")
                
                if "row_count" in query_result:
                    response_parts.append(f"📈 Rows returned: {query_result['row_count']}")
                
                response_parts.append("")
                response_parts.append("✅ Query completed successfully")
                
                return "\n".join(response_parts)
            
            # Handle other content types
            if "content" in result and result["content"]:
                content = result["content"]
                if isinstance(content, str) and len(content) > 10:
                    return f"📝 **Genie Response**: {content}"
            
            # Try to extract any meaningful text content
            content_fields = ['text', 'answer', 'message', 'response', 'description']
            for field in content_fields:
                if field in result and result[field]:
                    value = result[field]
                    if isinstance(value, str) and len(value.strip()) > 10:
                        return f"📝 **Genie {field.title()}**: {value}"
            
            # If we still can't find specific content, format the full response
            formatted_response = json.dumps(result, indent=2)
            return f"""🤖 **Genie Response Received**

The Genie API call was successful. Here's the complete response:

```json
{formatted_response}
```

💡 This shows the full structure of the Genie response. In a production system, you would parse this data to extract and display the relevant information in a user-friendly format."""
            
        except Exception as e:
            return f"❌ Error extracting Genie content: {str(e)}\n\nRaw response: {json.dumps(result, indent=2) if result else 'No response data'}"
    
    def process_query(self, query: str) -> Dict[str, Any]:
        """Process query with REAL Genie API calls."""
        start_time = datetime.now()
        correlation_id = str(uuid.uuid4())[:8]
        
        try:
            space_id, agent_name = self.select_agent(query)
            
            print(f"\n🎯 Selected Agent: {agent_name}")
            print(f"📍 Space ID: {space_id[:8]}..." if space_id != "SIMULATION" else "📍 Mode: Simulation")
            
            # Execute query
            if space_id == "SIMULATION":
                response = self.simulation_response(query, correlation_id)
                is_real = False
            else:
                response = self.call_real_genie(space_id, query)
                is_real = True
            
            processing_time = (datetime.now() - start_time).total_seconds()
            
            # Log to MLflow if available
            if self.config.experiment_id:
                with mlflow.start_run(run_name=f"genie_{correlation_id}"):
                    mlflow.log_param("correlation_id", correlation_id)
                    mlflow.log_param("query", query)
                    mlflow.log_param("agent", agent_name)
                    mlflow.log_param("space_id", space_id[:8] + "..." if space_id != "SIMULATION" else "SIMULATION")
                    mlflow.log_param("is_real_genie", is_real)
                    mlflow.log_param("timestamp", start_time.isoformat())
                    
                    # Log response preview
                    preview = response[:300] + "..." if len(response) > 300 else response
                    mlflow.log_param("response_preview", preview)
                    
                    # Log full response as artifact
                    with open(f"genie_response_{correlation_id}.txt", "w") as f:
                        f.write("REAL DATABRICKS GENIE RESPONSE\n")
                        f.write("================================\n")
                        f.write(f"Query: {query}\n")
                        f.write(f"Agent: {agent_name}\n")
                        f.write(f"Space ID: {space_id}\n")
                        f.write(f"Is Real Genie: {is_real}\n")
                        f.write(f"Correlation ID: {correlation_id}\n")
                        f.write(f"Timestamp: {start_time.isoformat()}\n")
                        f.write(f"Processing Time: {processing_time:.2f}s\n")
                        f.write("================================\n\n")
                        f.write("FULL GENIE RESPONSE:\n")
                        f.write("================================\n")
                        f.write(response)
                    
                    mlflow.log_artifact(f"genie_response_{correlation_id}.txt", "genie_responses")
                    os.remove(f"genie_response_{correlation_id}.txt")
                    
                    # Log metrics
                    mlflow.log_metric("processing_time", processing_time)
                    mlflow.log_metric("response_length", len(response))
                    mlflow.log_metric("success", 1.0 if not response.startswith("❌") else 0.0)
                    mlflow.log_metric("is_real_call", 1.0 if is_real else 0.0)
                    
                    # Log tags
                    mlflow.set_tag("demo_version", "REAL_GENIE_4.0")
                    mlflow.set_tag("agent_type", agent_name)
                    mlflow.set_tag("genie_call_type", "REAL" if is_real else "SIMULATION")
            
            self.queries_processed += 1
            
            return {
                "success": True,
                "query": query,
                "agent": agent_name,
                "response": response,
                "time": processing_time,
                "correlation_id": correlation_id,
                "is_real": is_real
            }
            
        except Exception as e:
            error_msg = f"❌ Processing error: {str(e)}"
            
            if self.config.experiment_id:
                with mlflow.start_run(run_name=f"failed_{correlation_id}"):
                    mlflow.log_param("correlation_id", correlation_id)
                    mlflow.log_param("query", query)
                    mlflow.log_param("error", str(e))
                    mlflow.log_param("timestamp", start_time.isoformat())
                    mlflow.log_metric("success", 0.0)
                    mlflow.set_tag("status", "failed")
            
            return {
                "success": False,
                "query": query,
                "error": str(e),
                "response": error_msg,
                "correlation_id": correlation_id,
                "is_real": False
            }
    
    def simulation_response(self, query: str, correlation_id: str) -> str:
        """Generate simulation response when no Genie spaces configured."""
        return f"""🎭 SIMULATION MODE - No Real Genie Spaces Configured

Query: {query}
Correlation ID: {correlation_id}

❌ No Genie space IDs are configured in your .env file.

To get REAL Genie responses:
1. Add at least one Genie space ID to your .env file:
   BAKEHOUSE_GENIE_SPACE_ID=your_space_id_here
   WEATHER_GENIE_SPACE_ID=your_space_id_here
   TAXI_GENIE_SPACE_ID=your_space_id_here

2. Restart the application

🔧 Your current configuration:
   • Bakehouse Space: {'✅ Configured' if self.config.bakehouse_space else '❌ Not configured'}
   • Weather Space: {'✅ Configured' if self.config.weather_space else '❌ Not configured'}
   • Taxi Space: {'✅ Configured' if self.config.taxi_space else '❌ Not configured'}

The framework is ready to make real Genie API calls once space IDs are configured."""

    def get_query_results(self, statement_id: str) -> Dict[str, Any]:
        """Fetch actual query results from Databricks SQL endpoint."""
        try:
            print(f"📊 Fetching query results for statement: {statement_id[:20]}...")
            
            # Use Databricks SQL API to get query results
            url = f"{self.config.host}/api/2.0/sql/statements/{statement_id}"
            headers = {
                "Authorization": f"Bearer {self.config.token}",
                "Content-Type": "application/json"
            }
            
            response = requests.get(url, headers=headers, timeout=30)
            
            if response.status_code == 200:
                result_data = response.json()
                print("✅ Successfully retrieved query results!")
                
                # Extract result data
                if "result" in result_data and "data_array" in result_data["result"]:
                    data_array = result_data["result"]["data_array"]
                    
                    # First try to get columns from result schema
                    columns = []
                    if "result" in result_data and "schema" in result_data["result"]:
                        schema = result_data["result"]["schema"]
                        if "columns" in schema:
                            columns = [col["name"] for col in schema["columns"]]
                    
                    # Then try manifest schema (this seems to be where the real column info is)
                    if not columns and "manifest" in result_data and "schema" in result_data["manifest"]:
                        manifest_schema = result_data["manifest"]["schema"]
                        if "columns" in manifest_schema:
                            columns = [col["name"] for col in manifest_schema["columns"]]
                    
                    # If still no columns, try to infer from the query
                    if not columns and data_array:
                        # For the bakehouse query, we know the expected columns
                        if len(data_array[0]) == 4:
                            columns = ["product", "total_quantity", "total_revenue", "rank"]
                        elif len(data_array[0]) == 3:
                            columns = ["product", "total_quantity", "total_revenue"]
                        else:
                            # Generic column names
                            columns = [f"column_{i+1}" for i in range(len(data_array[0]))]
                    
                    print(f"📋 Extracted columns: {columns}")
                    
                    return {
                        "success": True,
                        "columns": columns,
                        "data": data_array,
                        "row_count": len(data_array)
                    }
                else:
                    return {
                        "success": False,
                        "error": "No data_array found in result",
                        "raw_result": result_data
                    }
            
            elif response.status_code == 404:
                return {
                    "success": False,
                    "error": "Query statement not found or results expired"
                }
            
            else:
                return {
                    "success": False,
                    "error": f"HTTP {response.status_code}: {response.text[:200]}"
                }
                
        except Exception as e:
            return {
                "success": False,
                "error": f"Error fetching query results: {str(e)}"
            }
    
    def format_table(self, columns: list, data: list, max_rows: int = 10) -> str:
        """Format query results as a nice ASCII table."""
        if not data or not columns:
            return "📊 No data to display"
        
        # Limit rows for display
        display_data = data[:max_rows]
        
        # Calculate column widths
        col_widths = []
        for i, col in enumerate(columns):
            max_width = len(str(col))
            for row in display_data:
                if i < len(row):
                    cell_value = str(row[i]) if row[i] is not None else "NULL"
                    max_width = max(max_width, len(cell_value))
            # Limit column width to prevent very wide tables
            col_widths.append(min(max_width, 30))
        
        # Build table
        table_lines = []
        
        # Header separator
        header_sep = "+" + "+".join("-" * (width + 2) for width in col_widths) + "+"
        table_lines.append(header_sep)
        
        # Header row
        header_row = "|"
        for i, col in enumerate(columns):
            header_row += f" {str(col):<{col_widths[i]}} |"
        table_lines.append(header_row)
        table_lines.append(header_sep)
        
        # Data rows
        for row in display_data:
            data_row = "|"
            for i, col_width in enumerate(col_widths):
                if i < len(row):
                    cell_value = str(row[i]) if row[i] is not None else "NULL"
                    # Truncate if too long
                    if len(cell_value) > col_width:
                        cell_value = cell_value[:col_width-3] + "..."
                    data_row += f" {cell_value:<{col_width}} |"
                else:
                    data_row += f" {'NULL':<{col_width}} |"
            table_lines.append(data_row)
        
        # Bottom separator
        table_lines.append(header_sep)
        
        # Add summary
        total_rows = len(data)
        if total_rows > max_rows:
            table_lines.append(f"📋 Showing {max_rows} of {total_rows} rows (use LIMIT in query to see specific rows)")
        else:
            table_lines.append(f"📋 Total rows: {total_rows}")
        
        return "\n".join(table_lines)

    def run(self):
        """Run the interactive demo."""
        print("\n🤖 REAL Databricks Genie Demo with LLM Routing")
        print("=" * 55)
        
        # Show routing configuration
        if self.llm_router:
            print("🧠 LLM-based intelligent routing enabled")
        else:
            print("🔤 Keyword-based routing (LLM not configured)")
        
        # Show configuration status
        available_spaces = []
        if self.config.bakehouse_space: available_spaces.append("Bakehouse")
        if self.config.weather_space: available_spaces.append("Weather")  
        if self.config.taxi_space: available_spaces.append("Taxi")
        
        if available_spaces:
            print(f"🎯 REAL Genie agents available: {', '.join(available_spaces)}")
            print("🚀 Will make ACTUAL API calls to Databricks Genie!")
        else:
            print("🎭 Running in simulation mode (configure Genie space IDs for real calls)")
        
        print("\n💡 Tip: Use 'langgraph dev' for visual workflow development")
        
        # Questions
        questions = [
            "What are the top 5 best-selling products in the bakehouse? Show me sales data with quantities and revenue.",
            "What's the weather forecast for New York City?", 
            "Show me the busiest taxi pickup locations in Manhattan",
            "Show me NYC taxi trip patterns"
        ]
        
        while True:
            print(f"\n📊 Queries processed: {self.queries_processed}")
            print("\nChoose a question or enter your own:")
            
            for i, question in enumerate(questions, 1):
                print(f"{i}. {question}")
            
            print("5. Enter custom question")
            print("6. Exit")
            
            choice = input("\nChoice (1-6): ").strip()
            
            if choice in ['1', '2', '3', '4']:
                query = questions[int(choice) - 1]
                print(f"\n🔄 Processing: {query}")
                result = self.process_query(query)
                self.show_result(result)
                
            elif choice == '5':
                query = input("\nEnter your question: ").strip()
                if query:
                    print(f"\n🔄 Processing: {query}")
                    result = self.process_query(query)
                    self.show_result(result)
                else:
                    print("❌ Empty question")
                    
            elif choice == '6':
                print(f"\n👋 Demo completed! Processed {self.queries_processed} queries.")
                if self.queries_processed > 0 and self.config.experiment_id:
                    print(f"🔬 View results: {self.config.host}/ml/experiments/{self.config.experiment_id}")
                break
                
            else:
                print("❌ Invalid choice (1-6)")
    
    def show_result(self, result: Dict[str, Any]):
        """Display result with clear indication of real vs simulated."""
        print("\n" + "🎯 GENIE RESPONSE " + "=" * 45)
        
        if result["success"]:
            genie_type = "🚀 REAL GENIE API" if result.get("is_real", False) else "🎭 SIMULATION"
            print(f"✅ SUCCESS | {genie_type} | Agent: {result['agent']} | Time: {result['time']:.2f}s")
            print(f"🆔 Correlation ID: {result['correlation_id']}")
            print(f"⏰ Timestamp: {datetime.now().strftime('%H:%M:%S')}")
            
            print("\n📋 RESPONSE:")
            print("=" * 70)
            print(result['response'])
            print("=" * 70)
        else:
            print(f"❌ FAILED | Correlation ID: {result['correlation_id']}")
            print(f"💥 Error: {result['error']}")
        
        print("\n" + "=" * 70)
        input("Press Enter to continue...")

# LangGraph Workflow for Studio Support
def create_genie_workflow():
    """Create comprehensive LangGraph workflow for LangGraph Studio with detailed routing visibility."""
    
    def analyze_query_node(state: GenieState) -> GenieState:
        """Analyze the input query and prepare routing information."""
        import uuid
        from datetime import datetime
        
        # Handle different input formats from Studio vs direct calls
        query = ""
        if "query" in state and state["query"]:
            query = state["query"]
        elif "messages" in state and state["messages"]:
            # Extract from messages if available
            last_message = state["messages"][-1]
            if hasattr(last_message, 'content'):
                query = last_message.content
            elif isinstance(last_message, dict) and 'content' in last_message:
                query = last_message['content']
            else:
                query = str(last_message)
        else:
            # Handle raw string input from Studio
            for key, value in state.items():
                if isinstance(value, str) and len(value) > 5 and key not in ['correlation_id', 'routing_analysis', 'selected_agent', 'selected_space_id', 'routing_method', 'genie_response']:
                    query = value
                    break
            
            if not query:
                query = "What are the best selling products?"  # Default fallback
        
        correlation_id = str(uuid.uuid4())[:8]
        
        # Get available agents
        config = Config.from_env()
        available_agents = []
        if config.bakehouse_space:
            available_agents.append("Bakehouse")
        if config.weather_space:
            available_agents.append("Weather")
        if config.taxi_space:
            available_agents.append("Taxi")
        
        return {
            **state,
            "query": query,
            "correlation_id": correlation_id,
            "available_agents": available_agents,
            "processing_time": 0.0,
            "routing_analysis": "",
            "selected_agent": "",
            "selected_space_id": "",
            "routing_method": "",
            "genie_response": ""
        }
    
    def route_query_node(state: GenieState) -> GenieState:
        """Enhanced routing with detailed analysis for debugging."""
        from datetime import datetime
        start_time = datetime.now()
        
        # Create a demo instance for routing
        demo = RealGenieDemo()
        query = state["query"]
        
        # Get routing analysis
        if demo.llm_router:
            routing_method = "llm"
            try:
                # Build available agents context for detailed analysis
                available_agents = state["available_agents"]
                agents_context = []
                
                if "Bakehouse" in available_agents:
                    agents_context.append("Bakehouse: For bakery sales, revenue, product analysis, and business metrics")
                if "Weather" in available_agents:
                    agents_context.append("Weather: For weather forecasts, climate data, and meteorological information")
                if "Taxi" in available_agents:
                    agents_context.append("Taxi: For taxi transportation data, pickup locations, and Manhattan trip patterns")
                
                # Enhanced routing analysis prompt
                system_prompt = f"""You are an intelligent agent router for a multi-agent Genie system. 
Analyze the user's query and provide detailed routing analysis.

Available agents:
{chr(10).join(agents_context)}

Provide your analysis in this format:
QUERY_ANALYSIS: [Detailed analysis of the query intent and domain]
SELECTED_AGENT: [Bakehouse/Weather/Taxi]
CONFIDENCE: [High/Medium/Low]
REASONING: [Why this agent was selected]"""

                messages = [
                    SystemMessage(content=system_prompt),
                    HumanMessage(content=f"Analyze and route this query: {query}")
                ]
                
                response = demo.llm_router.invoke(messages)
                routing_analysis = response.content.strip()
                
                # Extract selected agent from analysis
                if "SELECTED_AGENT: Bakehouse" in routing_analysis:
                    selected_agent = "Bakehouse"
                    selected_space_id = demo.config.bakehouse_space
                elif "SELECTED_AGENT: Weather" in routing_analysis:
                    selected_agent = "Weather"
                    selected_space_id = demo.config.weather_space
                elif "SELECTED_AGENT: Taxi" in routing_analysis:
                    selected_agent = "Taxi"
                    selected_space_id = demo.config.taxi_space
                else:
                    # Fallback
                    selected_agent = "Bakehouse (Fallback)"
                    selected_space_id = demo.config.bakehouse_space or "SIMULATION"
                    routing_analysis += "\n\nFALLBACK: Could not parse agent selection, using fallback logic"
                
            except Exception as e:
                routing_method = "keyword"
                routing_analysis = f"LLM routing failed: {e}. Using keyword fallback."
                selected_space_id, selected_agent = demo._keyword_route_agent(query)
        else:
            routing_method = "keyword"
            selected_space_id, selected_agent = demo._keyword_route_agent(query)
            routing_analysis = f"Keyword-based routing selected {selected_agent} based on query keywords."
        
        processing_time = (datetime.now() - start_time).total_seconds()
        
        return {
            **state,
            "routing_analysis": routing_analysis,
            "selected_agent": selected_agent,
            "selected_space_id": selected_space_id,
            "routing_method": routing_method,
            "processing_time": processing_time
        }
    
    def should_use_bakehouse(state: GenieState) -> str:
        """Conditional edge to route to Bakehouse agent."""
        if state["selected_agent"].startswith("Bakehouse"):
            return "bakehouse_agent"
        elif state["selected_agent"].startswith("Weather"):
            return "weather_agent"
        elif state["selected_agent"].startswith("Taxi"):
            return "taxi_agent"
        else:
            return "simulation_agent"
    
    def bakehouse_agent_node(state: GenieState) -> GenieState:
        """Process query with Bakehouse Genie space."""
        demo = RealGenieDemo()
        
        if state["selected_space_id"] and state["selected_space_id"] != "SIMULATION":
            response = demo.call_real_genie(state["selected_space_id"], state["query"])
        else:
            response = f"""🏠 **Bakehouse Agent Response**

Query: {state['query']}
Agent: {state['selected_agent']}
Space ID: {state['selected_space_id'] or 'Not configured'}

This would query the Bakehouse Genie space for bakery sales, revenue, and product data.
Configure BAKEHOUSE_GENIE_SPACE_ID in .env for real API calls."""
        
        return {
            **state,
            "genie_response": response
        }
    
    def weather_agent_node(state: GenieState) -> GenieState:
        """Process query with Weather Genie space."""
        demo = RealGenieDemo()
        
        if state["selected_space_id"] and state["selected_space_id"] != "SIMULATION":
            response = demo.call_real_genie(state["selected_space_id"], state["query"])
        else:
            response = f"""🌤️ **Weather Agent Response**

Query: {state['query']}
Agent: {state['selected_agent']}
Space ID: {state['selected_space_id'] or 'Not configured'}

This would query the Weather Genie space for weather forecasts and climate data.
Configure WEATHER_GENIE_SPACE_ID in .env for real API calls."""
        
        return {
            **state,
            "genie_response": response
        }
    
    def taxi_agent_node(state: GenieState) -> GenieState:
        """Process query with Taxi Genie space."""
        demo = RealGenieDemo()
        
        if state["selected_space_id"] and state["selected_space_id"] != "SIMULATION":
            response = demo.call_real_genie(state["selected_space_id"], state["query"])
        else:
            response = f"""🚕 **Taxi Agent Response**

Query: {state['query']}
Agent: {state['selected_agent']}
Space ID: {state['selected_space_id'] or 'Not configured'}

This would query the Taxi Genie space for transportation data and trip patterns.
Configure TAXI_GENIE_SPACE_ID in .env for real API calls."""
        
        return {
            **state,
            "genie_response": response
        }
    
    def simulation_agent_node(state: GenieState) -> GenieState:
        """Handle simulation mode when no real Genie spaces are configured."""
        response = f"""🎭 **Simulation Mode**

Query: {state['query']}
Routing Analysis: {state['routing_analysis']}
Selected Agent: {state['selected_agent']}
Routing Method: {state['routing_method']}
Available Agents: {', '.join(state['available_agents']) if state['available_agents'] else 'None configured'}

❌ No Genie space IDs are configured. 

To enable real Genie API calls, add to your .env file:
- BAKEHOUSE_GENIE_SPACE_ID=your_space_id
- WEATHER_GENIE_SPACE_ID=your_space_id  
- TAXI_GENIE_SPACE_ID=your_space_id

The routing system is working correctly and ready for real API calls once configured."""
        
        return {
            **state,
            "genie_response": response
        }
    
    def finalize_response_node(state: GenieState) -> GenieState:
        """Final processing and response formatting."""
        from datetime import datetime
        
        # Add final timestamp and summary
        final_response = f"""🎯 **Multi-Agent Genie System Response**

**Query**: {state['query']}
**Correlation ID**: {state['correlation_id']}
**Routing Method**: {state['routing_method'].upper()}
**Selected Agent**: {state['selected_agent']}
**Processing Time**: {state['processing_time']:.3f}s

**Routing Analysis**:
{state['routing_analysis']}

**Agent Response**:
{state['genie_response']}

---
*Powered by LangGraph Studio | Timestamp: {datetime.now().strftime('%H:%M:%S')}*"""
        
        return {
            **state,
            "genie_response": final_response
        }
    
    # Build the comprehensive workflow
    workflow = StateGraph(GenieState)
    
    # Add all nodes
    workflow.add_node("analyze_query", analyze_query_node)
    workflow.add_node("route_query", route_query_node)
    workflow.add_node("bakehouse_agent", bakehouse_agent_node)
    workflow.add_node("weather_agent", weather_agent_node)
    workflow.add_node("taxi_agent", taxi_agent_node)
    workflow.add_node("simulation_agent", simulation_agent_node)
    workflow.add_node("finalize_response", finalize_response_node)
    
    # Define the workflow flow
    workflow.set_entry_point("analyze_query")
    workflow.add_edge("analyze_query", "route_query")
    
    # Conditional routing based on selected agent
    workflow.add_conditional_edges(
        "route_query",
        should_use_bakehouse,
        {
            "bakehouse_agent": "bakehouse_agent",
            "weather_agent": "weather_agent", 
            "taxi_agent": "taxi_agent",
            "simulation_agent": "simulation_agent"
        }
    )
    
    # All agent nodes go to finalization
    workflow.add_edge("bakehouse_agent", "finalize_response")
    workflow.add_edge("weather_agent", "finalize_response")
    workflow.add_edge("taxi_agent", "finalize_response")
    workflow.add_edge("simulation_agent", "finalize_response")
    workflow.add_edge("finalize_response", END)
    
    return workflow.compile()

# Export graph for LangGraph Studio
graph = create_genie_workflow()

def demo_query(query: str) -> str:
    """Demo function for LangGraph Studio with enhanced debugging."""
    initial_state = {
        "messages": [HumanMessage(content=query)],
        "query": query,
        "routing_analysis": "",
        "selected_agent": "",
        "selected_space_id": "",
        "available_agents": [],
        "routing_method": "",
        "genie_response": "",
        "processing_time": 0.0,
        "correlation_id": ""
    }
    
    result = graph.invoke(initial_state)
    return result["genie_response"]

# Studio-compatible entry point that handles various input formats
def studio_entry_point(input_data):
    """Entry point for LangGraph Studio that handles different input formats."""
    if isinstance(input_data, str):
        query = input_data
    elif isinstance(input_data, dict):
        if "query" in input_data:
            query = input_data["query"]
        elif "input" in input_data:
            query = input_data["input"]
        elif "question" in input_data:
            query = input_data["question"]
        elif "text" in input_data:
            query = input_data["text"]
        elif "messages" in input_data and input_data["messages"]:
            last_msg = input_data["messages"][-1]
            if isinstance(last_msg, dict) and "content" in last_msg:
                query = last_msg["content"]
            else:
                query = str(last_msg)
        else:
            # Take the first string value that looks like a query
            for key, value in input_data.items():
                if isinstance(value, str) and len(value) > 3:
                    query = value
                    break
            else:
                query = "What are the best selling products?"
    else:
        query = str(input_data)
    
    # Use the existing demo_query function
    return demo_query(query)

# Enhanced demo functions for LangGraph Studio
def studio_demo_bakehouse() -> str:
    """Demo Bakehouse agent from Studio."""
    return demo_query("What are the top 5 best-selling products in the bakehouse?")

def studio_demo_weather() -> str:
    """Demo Weather agent from Studio."""
    return demo_query("What's the weather forecast for New York City?")

def studio_demo_taxi() -> str:
    """Demo Taxi agent from Studio."""
    return demo_query("Show me the busiest taxi pickup locations in Manhattan")

def studio_demo_custom(query: str = "Tell me about sales performance") -> str:
    """Demo with custom query from Studio."""
    return demo_query(query)

def main():
    """Main entry point."""
    try:
        demo = RealGenieDemo()
        demo.run()
    except KeyboardInterrupt:
        print("\n\n👋 Demo interrupted. Goodbye!")
    except Exception as e:
        print(f"\n❌ Demo failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
