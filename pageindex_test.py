import os
import uuid
import json
import hashlib
import fitz  # PyMuPDF สำหรับใช้นับจำนวนหน้าของ PDF
from typhoon_ocr import ocr_document
import time

# ==========================================
# ⚙️ 1. ตั้งค่า Configuration
# ==========================================
PDF_PATH = "pension_file/หลักเกณฑ์และวิธีปฏิบัติในการขอรับและจ่ายฯ.pdf"
# PDF_TITLE = "หลักเกณฑ์และวิธีปฏิบัติในการขอรับและการจ่ายเบี้ยหวัด บำเหน็จบำนาญ และเงินอื่นในลักษณะเดียวกันผ่านระบบบำเหน็จบำนาญและสวัสดิการรักษาพยาบาล (ระบu Digital Pension)"
OCR_CACHE_DIR = "ocr_cache"  # โฟลเดอร์สำหรับเก็บ cache ผลลัพธ์ OCR

os.environ["TYPHOON_OCR_API_KEY"] = "TYPHOON_API_KEY_REMOVED"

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



# ==========================================
# 🚀 4. ฟังก์ชัน Main สำหรับรันระบบทั้งหมด
# ==========================================
def main():
    pdf_path = PDF_PATH
    output_json = "./pension_rules_database.json" # ชื่อไฟล์ Database ที่จะได้
    
    # สเต็ป 1: ทำ OCR (หรือโหลดจาก Cache)
    pages = extract_pages_from_pdf(pdf_path)
    
    # สเต็ป 2: สร้าง Tree Database
    # if pages:
    #     build_json_database(pages, output_json)
    # else:
    #     print("❌ ไม่ได้ข้อความจากการทำ OCR")

if __name__ == "__main__":
    main()