import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from qdrant_client import QdrantClient, models
from langchain_ollama import OllamaEmbeddings
from fastembed import SparseTextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder
from pythainlp.tokenize import word_tokenize

QDRANT_URL = "http://localhost:6333"
QDRANT_COLLECTION_NAME = "hierarchical_pdf_cgd_pension_v5"
OLLAMA_EMBED_MODEL = "bge-m3"
SPARSE_EMBED_MODEL = "Qdrant/bm25"
RERANKER_MODEL = "BAAI/bge-reranker-base" # เพิ่มชื่อโมเดล Reranker (รองรับภาษาไทย)

app = FastAPI(title="Qdrant Hierarchical RAG API (Hybrid Search + Re-ranking)")

print("กำลังเชื่อมต่อ Qdrant และโหลด Embedding/Reranker Models...")

# 1. โหลด Models
embeddings = OllamaEmbeddings(model=OLLAMA_EMBED_MODEL, base_url="http://localhost:11434")
sparse_model = SparseTextEmbedding(SPARSE_EMBED_MODEL)

# โหลด Reranker Model (โหลดครั้งแรกจะมีการดาวน์โหลดน้ำหนักโมเดลเล็กน้อย แต่รัน Local 100%)
# fastembed จะรันบน CPU ได้อย่างมีประสิทธิภาพมาก
reranker = TextCrossEncoder(model_name=RERANKER_MODEL)

client = QdrantClient(url=QDRANT_URL)
print("เชื่อมต่อ Qdrant และโหลด Models เรียบร้อยแล้ว")

class QueryRequest(BaseModel):
    query: str

class QueryResponse(BaseModel):
    retrieved_context: str

@app.post("/get-context", response_model=QueryResponse)
async def get_raw_context(request: QueryRequest):
    try:
        query = request.query
        
        query_dense = embeddings.embed_query(query)
        tokenized_query = " ".join(word_tokenize(query, engine="attacut"))
        query_sparse = list(sparse_model.embed([tokenized_query]))[0]
        
        # [Step 1] ดึงข้อมูลให้ "กว้างขึ้น" จาก Qdrant 
        results = client.query_points(
            collection_name=QDRANT_COLLECTION_NAME,
            prefetch=[
                models.Prefetch(query=query_dense, using="dense", limit=20), # เพิ่ม limit
                models.Prefetch(
                    query=models.SparseVector(
                        indices=query_sparse.indices.tolist(),
                        values=query_sparse.values.tolist()
                    ),
                    using="sparse",
                    limit=20, # เพิ่ม limit
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=20, # ดึงมาเผื่อ Rerank 20 รายการ
            with_payload=True,
        )
        
        if not results.points:
            return QueryResponse(retrieved_context="ไม่พบข้อมูลที่เกี่ยวข้องในระบบฐานข้อมูล")

        # [Step 2] กรองความซ้ำซ้อน (Deduplication) ก่อนนำไป Rerank
        seen_sections = set()
        unique_candidates = []
        
        for point in results.points:
            payload = point.payload
            metadata = payload.get("metadata", {})
            
            source = metadata.get("source", "ไม่ระบุแหล่งที่มา")
            section_title = metadata.get("section_title", "ไม่ระบุหัวข้อ")
            page_number = metadata.get("page_number", "ไม่ระบุหน้า")
            full_section_text = metadata.get("section_text", payload.get("page_content", ""))
            
            unique_key = f"{source}_{section_title}"
            
            if unique_key not in seen_sections:
                seen_sections.add(unique_key)
                # เก็บข้อมูลเข้า List เป็น Candidate สำหรับ Rerank
                unique_candidates.append({
                    "text": full_section_text,
                    "source": source,
                    "page": page_number
                })

        # [Step 3] Re-ranking จัดอันดับใหม่ด้วย Cross-Encoder
        documents = [candidate["text"] for candidate in unique_candidates]
        
        # rerank() จะรีเทิร์น list ของคะแนน (float) ตามลำดับของ documents ที่ส่งเข้าไป
        scores = list(reranker.rerank(query, documents))
        
        # นำคะแนนมาจับคู่กับ candidate ต้นฉบับ
        scored_candidates = []
        for i, score in enumerate(scores):
            scored_candidates.append({
                "candidate": unique_candidates[i],
                "score": score
            })
            
        # จัดเรียง (Sort) ข้อมูลตามคะแนน (score) จากมากไปน้อย
        scored_candidates = sorted(scored_candidates, key=lambda x: x["score"], reverse=True)
        
        # [Step 4] จัดรูปแบบ Output เลือกเฉพาะ Top 5 ที่คะแนนสูงสุด
        formatted_context = "นี่คือข้อมูลที่ดึงมาจากฐานข้อมูลความรู้ด้วยกระบวนการ Hybrid Search + Re-ranking:\n\n"
        
        TOP_K = 5
        # วนลูปเอาเฉพาะ TOP_K อันดับแรกที่คะแนนสูงสุด
        for item in scored_candidates[:TOP_K]:
            best_candidate = item["candidate"]
            score = item["score"]
            
            formatted_context += f"--- อ้างอิงจาก: {best_candidate['source']} หน้าที่ {best_candidate['page']} ---\n"
            # Optional: ลองเปิดคอมเมนต์บรรทัดล่างนี้เพื่อดูว่าแต่ละ Chunk ได้คะแนนเท่าไหร่ (ตอนทดสอบระบบ)
            formatted_context += f"(Re-rank Score: {score:.4f})\n" 
            formatted_context += f"เนื้อหา:\n{best_candidate['text']}\n\n"

        return QueryResponse(retrieved_context=formatted_context)

    except Exception as e:
        print(f"Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("test_hierarchical_hybrid_rag_rerank:app", host="0.0.0.0", port=3001, reload=True)