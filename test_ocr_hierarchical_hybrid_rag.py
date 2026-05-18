import os
import uuid
import json
import hashlib
import fitz  # PyMuPDF สำหรับใช้นับจำนวนหน้าของ PDF
from dotenv import load_dotenv

load_dotenv()  # โหลด TYPHOON_OCR_API_KEY จากไฟล์ .env
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct, SparseVectorParams, SparseIndexParams, SparseVector
from typhoon_ocr import ocr_document
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from fastembed import SparseTextEmbedding
from pythainlp.tokenize import word_tokenize
import time

# ==========================================
# ⚙️ 1. ตั้งค่า Configuration
# ==========================================
PDF_PATH = "pension_file/หลักเกณฑ์และวิธีปฏิบัติในการขอรับและจ่ายฯ.pdf"
QDRANT_URL = "http://localhost:6333"
COLLECTION_NAME = "hierarchical_pdf_cgd_pension_v5"
OLLAMA_EMBED_MODEL = "bge-m3"
SPARSE_EMBED_MODEL = "Qdrant/bm25"  # Sparse model สำหรับ keyword search (รองรับหลายภาษารวมถึงภาษาไทย)
PDF_TITLE = "หลักเกณฑ์และวิธีปฏิบัติในการขอรับและการจ่ายเบี้ยหวัด บำเหน็จบำนาญ และเงินอื่นในลักษณะเดียวกันผ่านระบบบำเหน็จบำนาญและสวัสดิการรักษาพยาบาล (ระบu Digital Pension)"
OCR_CACHE_DIR = "ocr_cache"  # โฟลเดอร์สำหรับเก็บ cache ผลลัพธ์ OCR

# TYPHOON_OCR_API_KEY โหลดจาก .env อัตโนมัติผ่าน load_dotenv() ด้านบน

# ==========================================
# 📄 2. ฟังก์ชันดึงข้อความด้วย Typhoon OCR
# ==========================================
def _get_ocr_cache_path(pdf_path):
    """สร้าง path สำหรับ cache file จากชื่อและ hash ของ PDF"""
    # ใช้ชื่อไฟล์ + MD5 hash ของไฟล์ เพื่อให้ cache ถูก invalidate เมื่อไฟล์เปลี่ยน
    pdf_basename = os.path.splitext(os.path.basename(pdf_path))[0]
    with open(pdf_path, "rb") as f:
        file_hash = hashlib.md5(f.read()).hexdigest()[:10]
    cache_filename = f"{pdf_basename}_{file_hash}.json"
    return os.path.join(OCR_CACHE_DIR, cache_filename)


def _load_ocr_cache(cache_path):
    """โหลดผลลัพธ์ OCR จาก cache file (ถ้ามี)"""
    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        # แปลง list of [page_num, text] กลับเป็น list of tuples
        return [(item[0], item[1]) for item in data]
    return None


def _save_ocr_cache(cache_path, pages):
    """บันทึกผลลัพธ์ OCR ลง cache file"""
    os.makedirs(OCR_CACHE_DIR, exist_ok=True)
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(pages, f, ensure_ascii=False, indent=2)


def extract_pages_from_pdf(pdf_path):
    """ดึงข้อความแต่ละหน้าด้วย Typhoon OCR คืนค่าเป็น list ของ (page_num, text)
    ผลลัพธ์จะถูก cache ไว้ในโฟลเดอร์ ocr_cache/ เพื่อไม่ต้องทำ OCR ซ้ำ
    """
    # ตรวจสอบ cache ก่อน
    cache_path = _get_ocr_cache_path(pdf_path)
    cached_pages = _load_ocr_cache(cache_path)
    if cached_pages is not None:
        print(f"✅ พบ cache ผลลัพธ์ OCR ที่ {cache_path} ({len(cached_pages)} หน้า) — ข้าม OCR")
        return cached_pages

    pages = []
    doc = fitz.open(pdf_path)
    num_pages = len(doc)
    
    print(f"กำลังทำ OCR ไฟล์ {pdf_path} (ทั้งหมด {num_pages} หน้า)...")
    for page_num in range(1, num_pages + 1):
        print(f"  -> กำลังประมวลผลหน้า {page_num}/{num_pages}")
        
        # ดึงข้อความด้วย Typhoon OCR
        markdown_text = ocr_document(
            pdf_or_image_path=pdf_path,
            page_num=page_num,
        )
        
        pages.append((page_num, markdown_text))

        time.sleep(3)
    
    # บันทึก cache สำหรับการรันครั้งถัดไป
    _save_ocr_cache(cache_path, pages)
    print(f"💾 บันทึก cache ผลลัพธ์ OCR ไว้ที่ {cache_path}")
        
    return pages


def setup_qdrant_collection(client: QdrantClient, collection_name: str):
    # เช็คว่ามี Collection นี้หรือยัง ถ้ายังไม่มีให้สร้างใหม่
    if not client.collection_exists(collection_name):
        client.create_collection(
            collection_name=collection_name,
            # ใช้ Named Vector เพื่อรองรับ Hybrid Search (Dense + Sparse)
            vectors_config={
                "dense": VectorParams(
                    size=1024,  # ขนาด Vector ของ bge-m3
                    distance=Distance.COSINE
                )
            },
            sparse_vectors_config={
                "sparse": SparseVectorParams(
                    index=SparseIndexParams(on_disk=False)
                )
            }
        )
        print(f"สร้าง Collection '{collection_name}' (Hybrid: Dense + Sparse) เรียบร้อยแล้ว")
    else:
        print(f"พบ Collection '{collection_name}' พร้อมใช้งาน")


def _build_page_offset_map(page_texts: list) -> tuple:
    """
    รวมข้อความทุกหน้าเป็น string เดียว พร้อมสร้าง offset map
    คืนค่า (raw_text, page_ranges) โดย page_ranges = [(start, end, page_num), ...]
    """
    parts = []
    page_ranges = []  # (start_offset, end_offset, page_num)
    current_offset = 0

    for i, (page_num, text) in enumerate(page_texts):
        if i > 0:
            # เพิ่ม separator "\n\n" ระหว่างหน้า
            separator = "\n\n"
            current_offset += len(separator)
            parts.append(separator)

        start = current_offset
        parts.append(text)
        current_offset += len(text)
        end = current_offset
        page_ranges.append((start, end, page_num))

    raw_text = "".join(parts)
    return raw_text, page_ranges


def _find_pages_by_offset(chunk_text: str, raw_text: str, page_ranges: list, search_from: int = 0) -> tuple:
    """
    หาว่า chunk อยู่หน้าไหน โดยใช้ตำแหน่ง character offset
    คืนค่า (matched_pages, chunk_end_position)
    """
    chunk_start = raw_text.find(chunk_text, search_from)

    if chunk_start == -1:
        # Fallback: ลองหาจากต้น string
        chunk_start = raw_text.find(chunk_text)

    if chunk_start == -1:
        return ([-1], search_from)

    chunk_end = chunk_start + len(chunk_text)

    matched_pages = []
    for (page_start, page_end, page_num) in page_ranges:
        # chunk ซ้อนทับกับหน้านี้หรือไม่
        if chunk_start < page_end and chunk_end > page_start:
            matched_pages.append(page_num)

    return (matched_pages if matched_pages else [-1], chunk_end)


def process_and_save_to_qdrant(pdf_path: str):
    print("1. กำลังอ่านข้อความผ่าน Typhoon OCR...")
    page_texts = extract_pages_from_pdf(pdf_path)
    if not page_texts:
        print("ไม่พบข้อความจาก PDF")
        return

    # รวมข้อความทุกหน้าเป็น string เดียว พร้อมสร้าง offset map สำหรับหา page_number
    raw_text, page_ranges = _build_page_offset_map(page_texts)

    print("2. กำลังแบ่งโครงสร้าง (Section -> Chunk)...")
    # Section (Parent): ตัดเป็นหัวข้อใหญ่ๆ เพื่อใช้เป็น Context ให้ AI อ่าน
    section_splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=200)
    # Chunk (Child): ตัดเป็นประโยคย่อยๆ เพื่อนำไปทำ Vector Search ให้แม่นยำ
    chunk_splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=50)

    sections = section_splitter.split_text(raw_text)
    
    # เตรียม Qdrant Client และ Embedding Model
    client = QdrantClient(url=QDRANT_URL)
    setup_qdrant_collection(client, COLLECTION_NAME)
    embeddings_model = OllamaEmbeddings(
        model=OLLAMA_EMBED_MODEL, # Use the model you pulled locally
        base_url="http://localhost:11434" # Optional: specify the Ollama server URL if different from default
    )
    # เตรียม Sparse Embedding Model (BM25) สำหรับ Keyword Search
    sparse_model = SparseTextEmbedding(SPARSE_EMBED_MODEL)

    points_to_upsert = []
    
    print("3. กำลังสร้าง Dense + Sparse Embeddings และจัดเตรียม Payload...")
    for s_idx, section_text in enumerate(sections):
        section_title = f"Section_{s_idx + 1}"
        
        # หา page range ของ section นี้ก่อน
        section_pages, _ = _find_pages_by_offset(section_text, raw_text, page_ranges)
        
        # หั่น Section เป็น Chunk ย่อย
        chunks = chunk_splitter.split_text(section_text)
        
        # นำ Chunk ย่อยไปทำ Dense Vector (Semantic) ทีละแบตช์
        chunk_dense_vectors = embeddings_model.embed_documents(chunks)
        # นำ Chunk ย่อยไปทำ Sparse Vector (Keyword/BM25) ทีละแบตช์
        # ใช้ PyThaiNLP ตัดคำภาษาไทยก่อน เพราะ BM25 ตัด token ตาม whitespace
        # แต่ภาษาไทยไม่มีเว้นวรรคระหว่างคำ → ตัดคำแล้วเอา space คั่นให้ BM25 จับ keyword ได้
        tokenized_chunks = [" ".join(word_tokenize(chunk, engine="attacut")) for chunk in chunks]
        chunk_sparse_vectors = list(sparse_model.embed(tokenized_chunks))
        
        # ใช้ search_from เพื่อหา chunk ตามลำดับใน raw_text (ป้องกันการ match ซ้ำ)
        search_from = 0
        
        for c_idx, chunk_text in enumerate(chunks):
            # Qdrant ต้องการ ID เป็น UUID หรือ Integer
            point_id = str(uuid.uuid4())
            
            # หาว่า chunk นี้มาจากหน้าไหนของ PDF (ใช้ offset-based approach)
            matched_pages, search_from = _find_pages_by_offset(
                chunk_text, raw_text, page_ranges, search_from
            )
            
            # หัวใจหลัก: สร้าง Payload (Metadata)
            payload = {
                "page_content": chunk_text,  # ใช้ชื่อนี้เลย LangChain จะได้ดึงเนื้อหาอัตโนมัติ
                "metadata": {                # ห่อข้อมูลที่เหลือไว้ในนี้
                    "source": PDF_TITLE,
                    "page_number": matched_pages[0] if len(matched_pages) == 1 else matched_pages,
                    "section_title": section_title,
                    "section_text": section_text,
                    "block_idx": c_idx
                }
            }
            
            # สร้าง Sparse Vector object จาก fastembed output
            sparse_vec = chunk_sparse_vectors[c_idx]
            
            points_to_upsert.append(
                PointStruct(
                    id=point_id,
                    vector={
                        "dense": chunk_dense_vectors[c_idx],  # Semantic vector
                        "sparse": SparseVector(
                            indices=sparse_vec.indices.tolist(),
                            values=sparse_vec.values.tolist()
                        )  # Keyword vector
                    },
                    payload=payload
                )
            )

    print(f"แบ่งได้ทั้งหมด {len(sections)} Sections และ {len(points_to_upsert)} Chunks")

    print("4. กำลังบันทึกลง Qdrant Vector Database...")
    # อัปโหลดข้อมูลลง Qdrant (แบ่งเป็นแบตช์อัตโนมัติหากข้อมูลเยอะ)
    client.upsert(
        collection_name=COLLECTION_NAME,
        points=points_to_upsert
    )
    
    print("✅ นำเข้าข้อมูลเสร็จสมบูรณ์! ข้อมูลพร้อมให้ API ดึงไปใช้ใน n8n แล้ว")


if __name__ == "__main__":
    process_and_save_to_qdrant(PDF_PATH)