from langchain_ollama import ChatOllama

try:
    llm = ChatOllama(model=" llama3.1:8b-instruct-q4_K_M")
    print("Model initialized successfully with space")
except Exception as e:
    print(f"Error initializing with space: {e}")

try:
    llm2 = ChatOllama(model="llama3.1:8b-instruct-q4_K_M")
    print("Model initialized successfully without space")
except Exception as e:
    print(f"Error initializing without space: {e}")
