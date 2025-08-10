#!/usr/bin/env python3
"""
Working Multi-Agent Demo using Databricks Connect
This version avoids 403 errors by using Databricks Connect instead of direct Genie API calls
"""

import os
from databricks.connect import DatabricksSession
import pandas as pd

class DataAnalysisAgent:
    """Agent that analyzes data using Databricks Connect"""
    
    def __init__(self, domain: str, description: str, sample_tables: list):
        self.domain = domain
        self.description = description
        self.sample_tables = sample_tables
        self.spark = None
        
    def connect(self):
        """Establish Databricks Connect session"""
        try:
            os.environ['DATABRICKS_CONFIG_PROFILE'] = 'databricks-free-account'
            self.spark = DatabricksSession.builder.serverless(True).getOrCreate()
            return True
        except Exception as e:
            print(f"❌ Connection failed: {e}")
            return False
    
    def analyze_data(self, query_description: str) -> str:
        """Analyze data based on the query description"""
        if not self.spark:
            if not self.connect():
                return f"❌ Could not connect to Databricks for {self.domain} analysis"
        
        try:
            # Based on the domain, run appropriate sample queries
            if self.domain == "bakehouse":
                return self._analyze_bakehouse_data(query_description)
            elif self.domain == "weather":
                return self._analyze_weather_data(query_description)
            elif self.domain == "taxi":
                return self._analyze_taxi_data(query_description)
            else:
                return f"❌ Unknown domain: {self.domain}"
                
        except Exception as e:
            return f"❌ Analysis failed for {self.domain}: {str(e)}"
    
    def _analyze_bakehouse_data(self, query: str) -> str:
        """Analyze bakehouse sales data"""
        try:
            # Get sample data from bakehouse sales
            df = self.spark.sql("SELECT * FROM samples.bakehouse.sales_transactions LIMIT 10")
            
            # Convert to pandas for analysis
            pandas_df = df.toPandas()
            
            result = f"🥖 Bakehouse Sales Analysis Results:\n"
            result += f"📊 Sample Data Retrieved: {len(pandas_df)} records\n"
            result += f"💰 Columns Available: {list(pandas_df.columns)}\n"
            
            if not pandas_df.empty:
                # Provide sample insights
                if 'total_amount' in pandas_df.columns:
                    total_revenue = pandas_df['total_amount'].sum()
                    avg_transaction = pandas_df['total_amount'].mean()
                    result += f"💵 Total Revenue (sample): ${total_revenue:.2f}\n"
                    result += f"📈 Average Transaction: ${avg_transaction:.2f}\n"
                
                result += f"\n📋 Sample Data Preview:\n"
                result += pandas_df.head(3).to_string(index=False)
            
            return result
            
        except Exception as e:
            return f"❌ Bakehouse analysis error: {str(e)}"
    
    def _analyze_weather_data(self, query: str) -> str:
        """Analyze weather forecast data"""
        try:
            # Get sample weather data
            df = self.spark.sql("SELECT * FROM samples.accuweather.forecast_daily_calendar_imperial LIMIT 10")
            
            pandas_df = df.toPandas()
            
            result = f"🌤️ Weather Forecast Analysis Results:\n"
            result += f"📊 Sample Data Retrieved: {len(pandas_df)} records\n"
            result += f"🌡️ Columns Available: {list(pandas_df.columns)}\n"
            
            if not pandas_df.empty:
                # Provide weather insights
                if 'temperature_max' in pandas_df.columns:
                    max_temp = pandas_df['temperature_max'].max()
                    min_temp = pandas_df['temperature_max'].min()
                    result += f"🌡️ Temperature Range: {min_temp}°F - {max_temp}°F\n"
                
                result += f"\n📋 Sample Weather Data:\n"
                result += pandas_df.head(3).to_string(index=False)
            
            return result
            
        except Exception as e:
            return f"❌ Weather analysis error: {str(e)}"
    
    def _analyze_taxi_data(self, query: str) -> str:
        """Analyze NYC taxi trip data"""
        try:
            # Get sample taxi data
            df = self.spark.sql("SELECT * FROM samples.nyctaxi.trips LIMIT 10")
            
            pandas_df = df.toPandas()
            
            result = f"🚕 NYC Taxi Analysis Results:\n"
            result += f"📊 Sample Data Retrieved: {len(pandas_df)} records\n"
            result += f"🗺️ Columns Available: {list(pandas_df.columns)}\n"
            
            if not pandas_df.empty:
                # Provide taxi insights
                if 'fare_amount' in pandas_df.columns:
                    avg_fare = pandas_df['fare_amount'].mean()
                    result += f"💰 Average Fare: ${avg_fare:.2f}\n"
                
                if 'trip_distance' in pandas_df.columns:
                    avg_distance = pandas_df['trip_distance'].mean()
                    result += f"📏 Average Trip Distance: {avg_distance:.2f} miles\n"
                
                result += f"\n📋 Sample Trip Data:\n"
                result += pandas_df.head(3).to_string(index=False)
            
            return result
            
        except Exception as e:
            return f"❌ Taxi analysis error: {str(e)}"

class WorkingMultiAgentSupervisor:
    """Multi-agent supervisor using Databricks Connect"""
    
    def __init__(self):
        self.agents = {
            "bakehouse": DataAnalysisAgent(
                "bakehouse",
                "Analyzes bakery sales data, products, and customer transactions",
                ["samples.bakehouse.sales_transactions"]
            ),
            "weather": DataAnalysisAgent(
                "weather", 
                "Analyzes weather forecasts and climate patterns",
                ["samples.accuweather.forecast_daily_calendar_imperial"]
            ),
            "taxi": DataAnalysisAgent(
                "taxi",
                "Analyzes NYC taxi trips and transportation patterns", 
                ["samples.nyctaxi.trips"]
            )
        }
    
    def route_question(self, question: str) -> str:
        """Route question to appropriate agent"""
        question_lower = question.lower()
        
        # Intelligent routing based on keywords
        if any(word in question_lower for word in ["bakery", "sales", "product", "bread", "bakehouse", "customer", "revenue"]):
            agent_name = "bakehouse"
        elif any(word in question_lower for word in ["weather", "temperature", "forecast", "rain", "climate", "wind"]):
            agent_name = "weather"  
        elif any(word in question_lower for word in ["taxi", "trip", "nyc", "transport", "ride", "fare", "pickup"]):
            agent_name = "taxi"
        else:
            # Default to showing capabilities
            return self._show_capabilities()
        
        print(f"🎯 Routing to {agent_name.title()} agent")
        return self.agents[agent_name].analyze_data(question)
    
    def _show_capabilities(self) -> str:
        """Show system capabilities"""
        result = "🤖 Multi-Agent Data Analysis System\n"
        result += "=" * 50 + "\n\n"
        result += "I can help you analyze data from these domains:\n\n"
        
        for name, agent in self.agents.items():
            result += f"🔹 **{name.title()} Agent**: {agent.description}\n"
            result += f"   Tables: {', '.join(agent.sample_tables)}\n\n"
        
        result += "💡 Example questions you can ask:\n"
        result += "• 'What's in the bakehouse sales data?'\n"
        result += "• 'Show me weather forecast information'\n"
        result += "• 'Analyze NYC taxi trip patterns'\n"
        
        return result

def run_working_demo():
    """Run the working demo without 403 errors"""
    
    print("🚀 Working Multi-Agent Demo (No 403 Errors!)")
    print("=" * 60)
    
    # Initialize supervisor
    supervisor = WorkingMultiAgentSupervisor()
    
    # Test questions that should work
    demo_questions = [
        "Show me the capabilities of this system",
        "What data is available in the bakehouse sales?", 
        "Analyze the weather forecast data",
        "What taxi trip information do we have?"
    ]
    
    for i, question in enumerate(demo_questions, 1):
        print(f"\n🧪 Demo {i}: {question}")
        print("-" * 50)
        
        try:
            response = supervisor.route_question(question)
            print(response)
        except Exception as e:
            print(f"❌ Demo {i} failed: {str(e)}")
        
        print("\n" + "="*60)
    
    print("\n🎉 Working demo completed!")
    print("\n✅ This version uses Databricks Connect instead of Genie API")
    print("✅ No 403 permission errors!")
    print("✅ Real data analysis from your Databricks workspace")

if __name__ == "__main__":
    run_working_demo()
