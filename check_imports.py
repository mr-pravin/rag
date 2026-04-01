import os
import sys

# Try to import create_agent from langchain.agents
try:
    from langchain.agents import create_agent
    print("create_agent exists in langchain.agents")
except ImportError:
    print("create_agent DOES NOT exist in langchain.agents")

try:
    from langchain.agents import create_tool_calling_agent
    print("create_tool_calling_agent exists in langchain.agents")
except ImportError:
    print("create_tool_calling_agent DOES NOT exist in langchain.agents")

try:
    import langchain
    print(f"langchain version: {langchain.__version__}")
except:
    print("langchain not found")
