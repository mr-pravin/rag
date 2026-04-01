import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma
from langchain.tools import tool
from langchain.agents import create_agent

# 1. Load and Chunk
file_path = "Think-And-Grow-Rich_2011-06.pdf"
if not os.path.exists(file_path):
    print(f"Error: {file_path} not found.")
    exit(1)

loader = PyPDFLoader(file_path)
docs = loader.load()
print(f"Loaded {len(docs)} pages.")

text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
all_splits = text_splitter.split_documents(docs)
print(f"Split into {len(all_splits)} chunks.")

# 2. Embeddings and Vector Store
embeddings = OllamaEmbeddings(model="llama3.1:8b-instruct-q4_K_M")
persist_dir = "./chroma_db_test"
vector_store = Chroma(
    collection_name="test_collection",
    embedding_function=embeddings,
    persist_directory=persist_dir,
)

if len(vector_store.get()['ids']) == 0:
    print("Indexing documents...")
    vector_store.add_documents(documents=all_splits)
else:
    print("Documents already indexed.")

# 3. Tool and Agent
@tool(response_format="content_and_artifact")
def retrieve_context(query: str):
    """Retrieve info from the book."""
    retrieved_docs = vector_store.similarity_search(query, k=2)
    serialized = "\n\n".join(
        (f"Source: {doc.metadata.get('page')}\nContent: {doc.page_content}")
        for doc in retrieved_docs
    )
    return serialized, retrieved_docs

llm = ChatOllama(model="llama3.1:8b-instruct-q4_K_M", temperature=0)
tools = [retrieve_context]
system_prompt = "You are a helpful assistant. Use the tool to answer."
agent = create_agent(llm, tools, system_prompt=system_prompt)

# 4. Query
query = "What is the secret to success according to the book?"
print(f"Querying: {query}")

# Just run one step or a few to see if it works
try:
    response = agent.invoke({"messages": [{"role": "user", "content": query}]})
    print("\nResult:")
    print(response["messages"][-1].content)
except Exception as e:
    print(f"Error during agent execution: {e}")
