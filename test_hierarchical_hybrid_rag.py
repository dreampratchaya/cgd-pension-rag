import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from qdrant_client import QdrantClient, models
from langchain_ollama import OllamaEmbeddings
from fastembed import SparseTextEmbedding
from pythainlp.tokenize import word_tokenize

QDRANT_URL = "http://localhost:6333"
QDRANT_COLLECTION_NAME = "hierarchical_pdf_cgd_pension_v5"
OLLAMA_EMBED_MODEL = "bge-m3"
SPARSE_EMBED_MODEL = "Qdrant/bm25"  # Sparse model สำหรับ keyword search (รองรับหลายภาษารวมถึงภาษาไทย)

app = FastAPI(title="Qdrant Hierarchical RAG API (Hybrid Search)")

# --- 2. เชื่อมต่อ Qdrant และเตรียม Embedding Models ---
print("กำลังเชื่อมต่อ Qdrant และโหลด Embedding Models...")

# Dense Embedding (Semantic Search) - bge-m3 ผ่าน Ollama
embeddings = OllamaEmbeddings(
        model=OLLAMA_EMBED_MODEL, # Use the model you pulled locally
        base_url="http://localhost:11434" # Optional: specify the Ollama server URL if different from default
    )

# Sparse Embedding (Keyword Search) - BM25 ผ่าน fastembed
sparse_model = SparseTextEmbedding(SPARSE_EMBED_MODEL)

# Qdrant Client
client = QdrantClient(url=QDRANT_URL)

print("เชื่อมต่อ Qdrant และโหลด Models เรียบร้อยแล้ว")

# --- 3. Pydantic Models ---
class QueryRequest(BaseModel):
    query: str

class QueryResponse(BaseModel):
    retrieved_context: str

# --- 4. Endpoint สำหรับให้ n8n ดึงข้อมูล (Hybrid Search: Dense + Sparse + RRF) ---
@app.post("/get-context", response_model=QueryResponse)
async def get_raw_context(request: QueryRequest):
    try:
        query = request.query
        
        # --- สร้าง Dense + Sparse Query Vectors ---
        # Dense: สำหรับค้นหาตาม "ความหมาย" (Semantic)
        query_dense = embeddings.embed_query(query)
        # Sparse: สำหรับค้นหาตาม "คำตรงตัว" (Keyword/BM25)
        # ใช้ PyThaiNLP ตัดคำภาษาไทยก่อน เพื่อให้ BM25 จับ keyword ได้ตรง (ต้องตัดคำเหมือนตอน ingest)
        tokenized_query = " ".join(word_tokenize(query, engine="attacut"))
        query_sparse = list(sparse_model.embed([tokenized_query]))[0]
        
        # --- Hybrid Search ด้วย Prefetch + Reciprocal Rank Fusion (RRF) ---
        # Qdrant จะค้นหาจากทั้ง Dense และ Sparse Vector แยกกัน
        # แล้วรวมผลลัพธ์ด้วย RRF เพื่อให้ได้ผลลัพธ์ที่ดีที่สุดทั้ง semantic และ keyword
        results = client.query_points(
            collection_name=QDRANT_COLLECTION_NAME,
            prefetch=[
                # Prefetch 1: Dense Vector Search (Semantic)
                models.Prefetch(
                    query=query_dense,
                    using="dense",
                    limit=15,
                ),
                # Prefetch 2: Sparse Vector Search (Keyword/BM25)
                models.Prefetch(
                    query=models.SparseVector(
                        indices=query_sparse.indices.tolist(),
                        values=query_sparse.values.tolist()
                    ),
                    using="sparse",
                    limit=15,
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=6,
            with_payload=True,
        )
        
        if not results.points:
            return QueryResponse(retrieved_context="ไม่พบข้อมูลที่เกี่ยวข้องในระบบฐานข้อมูล")

        # --- สำคัญ: ระบบป้องกันการส่ง Section ซ้ำ (Deduplication) ---
        # สมมติว่าเจอ Chunk 1 และ Chunk 2 ซึ่งต่างก็มาจาก Section A เหมือนกัน 
        # เราต้องไม่ส่งเนื้อหา Section A กลับไปให้ AI อ่านซ้ำซ้อนสองรอบ
        seen_sections = set()
        formatted_context = "นี่คือข้อมูลที่ดึงมาจากฐานข้อมูลความรู้ (Knowledge Base) ด้วย Hybrid Search:\n\n"
        
        for point in results.points:
            # ดึงข้อมูลจาก Payload (Metadata)
            payload = point.payload
            metadata = payload.get("metadata", {})
            
            source = metadata.get("source", "ไม่ระบุแหล่งที่มา")
            section_title = metadata.get("section_title", "ไม่ระบุหัวข้อ")
            page_number = metadata.get("page_number", "ไม่ระบุหน้า")
            
            # ดึงเนื้อหาเต็มของ Section มาใช้ (ไม่ใช่แค่เนื้อหาของ Chunk)
            # หากไม่มี section_text ให้ fallback ไปใช้ page_content (Chunk) แทน
            full_section_text = metadata.get("section_text", payload.get("page_content", ""))
            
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
    uvicorn.run("test_hierarchical_hybrid_rag:app", host="0.0.0.0", port=3001, reload=True)