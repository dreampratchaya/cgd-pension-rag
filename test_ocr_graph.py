import os
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import ChatOpenAI
from langchain_experimental.graph_transformers import LLMGraphTransformer
from langchain_neo4j import Neo4jGraph
from typhoon_ocr import ocr_document
import time
import fitz

# 1. การตั้งค่า Environment Variables
os.environ["TYPHOON_OCR_API_KEY"] = "TYPHOON_API_KEY_REMOVED"
os.environ["OPENAI_API_KEY"] = "OPENAI_API_KEY_REMOVED" # สำหรับ LLM ที่ใช้สกัด Graph
os.environ["NEO4J_URI"] = "bolt://localhost:7687"
os.environ["NEO4J_USERNAME"] = "neo4j"
os.environ["NEO4J_PASSWORD"] = "password"

# เชื่อมต่อกับ Neo4j Database
graph = Neo4jGraph(enhanced_schema=True)

# 2. ฟังก์ชันดึงข้อความด้วย Typhoon OCR
def extract_text_with_typhoon(pdf_path: str) -> list:
    full_text = ""
    doc = fitz.open(pdf_path)
    num_pages = len(doc)
    
    print(f"กำลังทำ OCR ไฟล์ {pdf_path} (ทั้งหมด {num_pages} หน้า)...")
    for page_num in range(1, num_pages + 1):
        print(f"  -> กำลังประมวลผลหน้า {page_num}/{num_pages}")
        
        # ดึงข้อความด้วย Typhoon OCR
        markdown_text = ocr_document(
            pdf_or_image_path=pdf_path,
            page_num=page_num
        )
        
        full_text += "\n\n" + markdown_text

        time.sleep(3)
        
    return full_text

# 3. ฟังก์ชันหลักสำหรับทำกระบวนการ GraphRAG
def process_pdf_to_graph(pdf_path: str):
    print("1. กำลังสกัดข้อความด้วย Typhoon OCR...")
    raw_text = extract_text_with_typhoon(pdf_path)
    
    if not raw_text:
        print("ไม่พบข้อความจาก PDF")
        return

    print("2. กำลังแบ่งย่อยข้อความ (Text Splitting)...")
    # แบ่งข้อความเป็นส่วนๆ เพื่อไม่ให้ยาวเกิน Context Window ของ LLM
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
        separators=["\n\n", "\n", " ", ""]
    )
    documents = [Document(page_content=raw_text)]
    chunked_docs = text_splitter.split_documents(documents)
    
    print(f"แบ่งข้อความได้ทั้งหมด {len(chunked_docs)} chunks")

    print("3. กำลังสกัดโหนดและความสัมพันธ์ด้วย LLM...")
    # ใช้ LLM ทำหน้าที่แปลง Text เป็น Graph (แนะนำโมเดลที่ฉลาดระดับหนึ่ง เช่น GPT-4o-mini)
    # หากคุณรัน Local LLM ผ่าน Ollama อยู่แล้ว สามารถเปลี่ยน base_url และใช้งานคู่กับ langchain_community.chat_models ได้เลย
    llm = ChatOpenAI(temperature=0, model_name="gpt-5.4-mini")
    
    # LLMGraphTransformer จะจัดการ Prompt เบื้องหลังให้เราอัตโนมัติ
    llm_transformer = LLMGraphTransformer(
        llm=llm,
        # allowed_nodes=["Person", "Organization", "Concept"], # กำหนดประเภทโหนดที่ต้องการให้ชัดเจนได้
        # allowed_relationships=["WORKS_FOR", "RELATES_TO"]
    )
    
    # แปลง Document Chunks เป็น Graph Documents
    graph_documents = llm_transformer.convert_to_graph_documents(chunked_docs)

    print("4. กำลังบันทึกลง Neo4j Database...")
    graph.add_graph_documents(
        graph_documents,
        baseEntityLabel=True, 
        include_source=True # แนะนำให้เปิดเป็น True เพื่อเก็บ Text ต้นฉบับไว้ที่โหนดด้วย
    )
    
    print("เสร็จสิ้น! ข้อมูล Graph ถูกสร้างและบันทึกลงฐานข้อมูลเรียบร้อยแล้ว")

# การเรียกใช้งาน
if __name__ == "__main__":
    # ใส่ Path ของไฟล์ PDF ที่ต้องการ
    process_pdf_to_graph("Medical_guide_CGD.pdf")