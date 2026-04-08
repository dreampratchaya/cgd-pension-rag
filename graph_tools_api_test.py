import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional

# from qdrant_client import QdrantClient
from langchain_openrouter import ChatOpenRouter

# from langchain_community.vectorstores import Qdrant
from langchain_neo4j import GraphCypherQAChain, Neo4jGraph
from langchain_core.prompts.prompt import PromptTemplate

# --- ตั้งค่า Environment Variables ---
# (ในการใช้งานจริง แนะนำให้โหลดผ่านไฟล์ .env ครับ)
os.environ["OPENROUTER_API_KEY"] = "OPENROUTER_API_KEY_REMOVED"

# การตั้งค่า Neo4j (Graph DB)
os.environ["NEO4J_URI"] = "bolt://localhost:7687"
os.environ["NEO4J_USERNAME"] = "neo4j"
os.environ["NEO4J_PASSWORD"] = "password"

# การตั้งค่า Qdrant (Vector DB)
# QDRANT_URL = "http://localhost:6333" # หรือ URL ของ Qdrant Cloud
# QDRANT_COLLECTION_NAME = "pdf_documents"

app = FastAPI(
    title="Hybrid RAG API", 
    description="API สำหรับดึงข้อมูลจาก Neo4j (Graph) เพื่อใช้งานใน n8n"
)

# --- 1. เริ่มต้นการเชื่อมต่อฐานข้อมูล ---
print("Connecting to Databases...")
graph_db = Neo4jGraph()

# qdrant_client = QdrantClient(url=QDRANT_URL)
# # ใช้ Embedding Model ให้ตรงกับตอนที่คุณ Insert ข้อมูล PDF เข้า Qdrant
# embeddings = OpenAIEmbeddings(model="text-embedding-3-small") 
# vector_db = Qdrant(
#     client=qdrant_client,
#     collection_name=QDRANT_COLLECTION_NAME,
#     embeddings=embeddings
# )

# --- 2. เตรียม Graph Chain ---
CYPHER_GENERATION_TEMPLATE = """Task:Generate Cypher statement to query a graph database.
Instructions:
Use only the provided relationship types and properties in the schema.
Do not use any other relationship types or properties that are not provided.
Schema:
{schema}
Note: Do not include any explanations or apologies in your responses.
Do not respond to any questions that might ask anything else than for you to construct a Cypher statement.
Do not include any text except the generated Cypher statement.

The question is:
{question}"""

CYPHER_GENERATION_PROMPT = PromptTemplate(
    input_variables=["schema", "question"], template=CYPHER_GENERATION_TEMPLATE
)
# ใช้ LLM เพื่อแปลงคำถามของผู้ใช้ให้เป็นคำสั่ง Cypher อัตโนมัติ เพื่อไปดึง Context จากกราฟ
graph_chain = GraphCypherQAChain.from_llm(
    ChatOpenRouter(model="openrouter/free", temperature=0),
    cypher_prompt=CYPHER_GENERATION_PROMPT, 
    graph=graph_db, 
    verbose=True, 
    allow_dangerous_requests=True,
    return_direct=True
)

# --- 3. สร้าง Pydantic Models สำหรับ Request / Response ---
class QueryRequest(BaseModel):
    query: str

class QueryResponse(BaseModel):
    query: str
    graph_context: str

# --- 4. สร้าง Endpoint สำหรับ n8n ---
@app.post("/retrieve-context", response_model=QueryResponse)
async def retrieve_hybrid_context(request: QueryRequest):
    try:
        query = request.query
        
        # Step B: ค้นหาใน Neo4j (Relationship Search)
        print(f"🕸️ Searching Graph DB (Neo4j) for: {query}")
        try:
            # ให้ LangChain รัน Cypher Query เพื่อดึงความสัมพันธ์ที่เกี่ยวข้องออกมา
            graph_result = graph_chain.invoke({"query": query})
            graph_context = str(graph_result.get("result", ""))
        except Exception as e:
            print(f"Graph Error: {e}")
            graph_context = "No direct relationships found."

        return QueryResponse(
            query=query,
            graph_context=graph_context
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    # รันเซิร์ฟเวอร์สำหรับการทดสอบ
    uvicorn.run("graph_tools_api_test:app", host="0.0.0.0", port=3001, reload=True)