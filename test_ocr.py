import os
import uuid
import fitz  # PyMuPDF สำหรับใช้นับจำนวนหน้าของ PDF
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from typhoon_ocr import ocr_document
import ollama
from langchain_text_splitters import RecursiveCharacterTextSplitter
import time

# ==========================================
# ⚙️ 1. ตั้งค่า Configuration
# ==========================================
PDF_PATH = "Medical_guide_CGD.pdf"
QDRANT_URL = "http://localhost:6333"
COLLECTION_NAME = "pdf_cgd_medical_guide"
OLLAMA_EMBED_MODEL = "bge-m3"


os.environ["TYPHOON_OCR_API_KEY"] = "TYPHOON_API_KEY_REMOVED"

# ==========================================
# 📄 2. ฟังก์ชันดึงข้อความด้วย Typhoon OCR (เก็บแยกหน้า)
# ==========================================
def extract_pages_from_pdf(pdf_path):
    doc = fitz.open(pdf_path)
    num_pages = len(doc)
    pages_data = []
    
    print(f"กำลังทำ OCR ไฟล์ {pdf_path} (ทั้งหมด {num_pages} หน้า)...")
    for page_num in range(1, num_pages + 1):
        print(f"  -> กำลังประมวลผลหน้า {page_num}/{num_pages}")
        
        # ดึงข้อความด้วย Typhoon OCR
        markdown_text = ocr_document(
            pdf_or_image_path=pdf_path,
            page_num=page_num
        )
        
        # เก็บเนื้อหาพร้อมกับ Metadata ของหน้านั้นๆ
        pages_data.append({
            "text": markdown_text,
            "pageNumber": page_num,
            "totalPages": num_pages
        })

        time.sleep(5)
        
    return pages_data

# ==========================================
# 🧠 3. ฟังก์ชันสร้าง Embedding ด้วย Ollama
# ==========================================
def get_embedding(text):
    response = ollama.embeddings(model=OLLAMA_EMBED_MODEL, prompt=text)
    return response['embedding']

# ==========================================
# 🚀 4. Main Pipeline
# ==========================================
def main():
    # 1. ทำ OCR อ่านเนื้อหาและเก็บข้อมูลแยกตามหน้า
    pages_data = extract_pages_from_pdf(PDF_PATH)
    
    # 2. หั่นข้อความ (Chunking) แยกทีละหน้า เพื่อรักษา Metadata
    print("\nกำลังแบ่งข้อความ (Chunking)...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
        separators=["\n\n", "\n", " ", ""]
    )
    
    chunks_with_metadata = []
    
    for page in pages_data:
        # หั่นข้อความเฉพาะของหน้านั้นๆ
        page_chunks = text_splitter.split_text(page["text"])
        
        for chunk_text in page_chunks:
            # สร้างโครงสร้างข้อมูลตามที่ต้องการ
            chunks_with_metadata.append({
                "content": chunk_text,
                "metadata": {
                    "source": "blob",
                    "blobType": "application/pdf",
                    "pageNumber": page["pageNumber"],
                    "totalPages": page["totalPages"]
                }
            })
            
    print(f"แบ่งข้อความได้ทั้งหมด {len(chunks_with_metadata)} chunks")

    # 3. เชื่อมต่อ Qdrant
    print("\nกำลังเชื่อมต่อ Qdrant Database...")
    client = QdrantClient(url=QDRANT_URL)
    
    if not client.collection_exists(collection_name=COLLECTION_NAME):
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=1024, distance=Distance.COSINE),
        )
        print(f"สร้าง Collection '{COLLECTION_NAME}' เรียบร้อยแล้ว")

    # 4. สร้าง Vectors และบันทึกลง Database
    print("\nกำลังสร้าง Embedding และจัดเก็บลง Qdrant...")
    points = []
    
    for i, item in enumerate(chunks_with_metadata):
        # นำ content ของแต่ละ chunk ไปทำ Embedding
        vector = get_embedding(item["content"])
        
        # จัดเตรียมข้อมูล Point สำหรับ Qdrant ด้วย Payload โครงสร้างใหม่
        points.append(
            PointStruct(
                id=str(uuid.uuid4()),
                vector=vector,
                payload={
                    "content": item["content"],
                    "metadata": item["metadata"]
                }
            )
        )
        print(f"  -> เตรียมข้อมูล chunk {i+1}/{len(chunks_with_metadata)} (จากหน้า {item['metadata']['pageNumber']})")
        
    # อัปโหลดรวดเดียว (Upsert)
    client.upsert(
        collection_name=COLLECTION_NAME,
        points=points
    )
    print("\n🎉 บันทึกข้อมูลลง Qdrant พร้อม Metadata โครงสร้างใหม่สำเร็จเรียบร้อย!")

if __name__ == "__main__":
    main()