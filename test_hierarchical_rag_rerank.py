import os
import re
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from qdrant_client import QdrantClient
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_qdrant import QdrantVectorStore
from langchain_core.prompts import (
    ChatPromptTemplate, 
    SystemMessagePromptTemplate, 
    HumanMessagePromptTemplate
)
from langchain_core.output_parsers import StrOutputParser
from tqdm.auto import tqdm

QDRANT_URL = "http://localhost:6333" 
QDRANT_COLLECTION_NAME = "hierarchical_pdf_cgd_pension_v2"
OLLAMA_EMBED_MODEL = "bge-m3"

app = FastAPI(title="Qdrant Hierarchical RAG API with Reranker")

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

# --- 2. ตั้งค่า LangChain สำหรับ ChatOllama Reranker ---
# ประกาศใช้ Chat Model แทน LLM ปกติ
rerank_chat = ChatOllama(
    model="qwen3.5:2b", 
    temperature=0.0,
    reasoning=False,
)

# แยกคำสั่งเป็น System Message และ ข้อมูลเป็น Human Message เพื่อให้โมเดลเข้าใจบทบาทได้ดีขึ้น
system_template = """You are an expert relevance scoring system. Evaluate how well the Document answers the Query.
Reply ONLY with a single integer number from 0 to 100 (0 = completely irrelevant, 100 = perfect match). Do not output any words, explanations, or punctuation."""

human_template = """Query: {query}
Document: {document}"""

# rerank_prompt = ChatPromptTemplate.from_messages([
#     SystemMessagePromptTemplate.from_template(system_template),
#     HumanMessagePromptTemplate.from_template(human_template)
# ])

# สร้าง Chain แบบ LCEL โดยเพิ่ม StrOutputParser() เพื่อสกัดเอาเฉพาะข้อความ String ออกมาจาก AIMessage
# rerank_chain = rerank_prompt | rerank_chat | StrOutputParser()

def get_ollama_rerank_score(query: str, document: str) -> float:
    try:
        rerank_prompt=[
            ("system", system_template),
            ("human", human_template.format(query=query, document=document))
            ]
        # สั่งรัน Chain 
        result = rerank_chat.invoke(rerank_prompt)
        
        # result ตอนนี้เป็น String ธรรมดาแล้ว สามารถใช้ Regex จับตัวเลขได้เลย
        numbers = re.findall(r'\d+', result.content)
        if numbers:
            score = float(numbers[0])
            return min(max(score, 0.0), 100.0) 
        
        return 0.0
    except Exception as e:
        print(f"Reranking error: {e}")
        return 0.0

@app.post("/get-context", response_model=QueryResponse)
async def get_raw_context(request: QueryRequest):
    try:
        query = request.query
        
        # Stage 1: Vector Search (High Recall)
        initial_docs = vector_store.similarity_search(query, k=10)
        if not initial_docs:
            return QueryResponse(retrieved_context="ไม่พบข้อมูลในระบบ")

        unique_sections = []
        seen_keys = set()
        
        for doc in initial_docs:
            source = doc.metadata.get("source", "ไม่ระบุ")
            section_title = doc.metadata.get("section_title", "ไม่ระบุ")
            full_section_text = doc.metadata.get("section_text", doc.page_content)
            page_number = doc.metadata.get("page_number", "ไม่ระบุหน้า")
                
            unique_key = f"{source}_{section_title}"
            if unique_key not in seen_keys:
                seen_keys.add(unique_key)
                unique_sections.append({
                    "source": source,
                    "title": section_title,
                    "text": full_section_text,
                    "page_number": page_number
                })

        # Stage 2: จัดอันดับใหม่ด้วย ChatOllama 
        print(f"กำลังให้ ChatOllama (qwen3.5:2b) ให้คะแนนความเกี่ยวข้อง {len(unique_sections)} ชุด...")
        scored_sections = []
        for sec in tqdm(unique_sections, desc="Reranking"):
            score = get_ollama_rerank_score(query, sec["text"])
            scored_sections.append((score, sec))
            
        scored_sections.sort(key=lambda x: x[0], reverse=True)
        top_3_results = scored_sections[:3]
        
        # Stage 3: แพ็กส่งกลับให้ n8n
        formatted_context = "นี่คือข้อมูลจาก Knowledge Base:\n\n"
        for score, sec in top_3_results:
            formatted_context += f"--- อ้างอิง: {sec['source']} หน้าที่ {sec['page_number']} ---\n"
            formatted_context += f"เนื้อหา:\n{sec['text']}\n\n"

        return QueryResponse(retrieved_context=formatted_context)

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("test_hierarchical_rag_rerank:app", host="0.0.0.0", port=3001, reload=True)