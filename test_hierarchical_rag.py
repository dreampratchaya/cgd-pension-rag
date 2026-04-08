import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from qdrant_client import QdrantClient
from langchain_ollama import OllamaEmbeddings
from langchain_qdrant import QdrantVectorStore

QDRANT_URL = "http://localhost:6333" 
QDRANT_COLLECTION_NAME = "hierarchical_pdf_cgd_pension_v1"
OLLAMA_EMBED_MODEL = "bge-m3"

app = FastAPI(title="Qdrant Hierarchical RAG API")

# --- 2. เชื่อมต่อ Qdrant ---
print("กำลังเชื่อมต่อ Qdrant Vector Store...")
embeddings = OllamaEmbeddings(
        model=OLLAMA_EMBED_MODEL, # Use the model you pulled locally
        base_url="http://localhost:11434" # Optional: specify the Ollama server URL if different from default
    )
client = QdrantClient(url=QDRANT_URL)

vector_store = QdrantVectorStore(
    client=client,
    collection_name=QDRANT_COLLECTION_NAME,
    embedding=embeddings,
)

# --- 3. Pydantic Models ---
class QueryRequest(BaseModel):
    query: str

class QueryResponse(BaseModel):
    retrieved_context: str

# --- 4. Endpoint สำหรับให้ n8n ดึงข้อมูล ---
@app.post("/get-context", response_model=QueryResponse)
async def get_raw_context(request: QueryRequest):
    try:
        # ค้นหา Chunk ที่ความหมายตรงกับคำถามที่สุด 5 อันดับแรก
        # เราดึงเผื่อไว้ที่ k=5 เพราะบาง Chunk อาจมาจาก Section เดียวกัน
        docs = vector_store.similarity_search(request.query, k=5)
        
        if not docs:
            return QueryResponse(retrieved_context="ไม่พบข้อมูลที่เกี่ยวข้องในระบบฐานข้อมูล")

        # --- สำคัญ: ระบบป้องกันการส่ง Section ซ้ำ (Deduplication) ---
        # สมมติว่าเจอ Chunk 1 และ Chunk 2 ซึ่งต่างก็มาจาก Section A เหมือนกัน 
        # เราต้องไม่ส่งเนื้อหา Section A กลับไปให้ AI อ่านซ้ำซ้อนสองรอบ
        seen_sections = set()
        formatted_context = "นี่คือข้อมูลที่ดึงมาจากฐานข้อมูลความรู้ (Knowledge Base):\n\n"
        
        for doc in docs:
            # ดึงข้อมูลจาก Payload (Metadata)
            # หมายเหตุ: โค้ดฝั่ง Ingestion ของคุณต้องบันทึก 'section_text' เข้ามาใน metadata ด้วย
            source = doc.metadata.get("source", "ไม่ระบุแหล่งที่มา")
            section_title = doc.metadata.get("section_title", "ไม่ระบุหัวข้อ")
            page_number = doc.metadata.get("page_number", "ไม่ระบุหน้า")
            
            # ดึงเนื้อหาเต็มของ Section มาใช้ (ไม่ใช่แค่เนื้อหาของ Chunk)
            # หากไม่มี section_text ให้ fallback ไปใช้ page_content (Chunk) แทน
            full_section_text = doc.metadata.get("section_text", doc.page_content)
            
            # สร้าง Key ไว้เช็คความซ้ำซ้อน
            unique_key = f"{source}_{section_title}"
            
            if unique_key not in seen_sections:
                seen_sections.add(unique_key)
                formatted_context += f"--- อ้างอิงจาก: {source} หน้าที่ {page_number} ---\n"
                formatted_context += f"เนื้อหา:\n{full_section_text}\n\n"

        return QueryResponse(retrieved_context=formatted_context)

    except Exception as e:
        print(f"Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("test_hierarchical_rag:app", host="0.0.0.0", port=3001, reload=True)