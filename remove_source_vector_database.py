"""
สคริปต์สำหรับลบ records จาก Qdrant Vector Database
ตาม metadata.source ที่ระบุ
"""

from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue

# ==========================================
# ⚙️ Configuration
# ==========================================
QDRANT_URL = "http://localhost:6333"
COLLECTION_NAME = "hierarchical_pdf_cgd_pension_v3"

# source ที่ต้องการลบ
SOURCE_TO_DELETE = "หนังสือกระทรวงการคลัง ด่วนที่สุด ที่ กค 0411.7/ว 14 ลงวันที่ 28 มกราคม 2565 เรื่อง หลักเกณฑ์และวิธีปฏิบัติในการขอรับและการจ่ายเบี้ยหวัด บำเหน็จบำนาญ และเงินอื่นในลักษณะเดียวกันผ่านระบบบำเหน็จบำนาญและสวัสดิการรักษาพยาบาล (ระบบ Digital Pension)"


def main():
    client = QdrantClient(url=QDRANT_URL)

    # สร้าง Filter เพื่อเลือก records ที่มี metadata.source ตรงกับค่าที่ระบุ
    source_filter = Filter(
        must=[
            FieldCondition(
                key="metadata.source",
                match=MatchValue(value=SOURCE_TO_DELETE),
            )
        ]
    )

    # --- ขั้นที่ 1: นับจำนวน records ที่จะลบก่อน ---
    count_result = client.count(
        collection_name=COLLECTION_NAME,
        count_filter=source_filter,
        exact=True,
    )
    print(f"🔍 พบ {count_result.count} records ที่มี source ตรงกัน")

    if count_result.count == 0:
        print("❌ ไม่พบ records ที่ต้องการลบ — ตรวจสอบค่า SOURCE_TO_DELETE อีกครั้ง")
        
        # แสดงตัวอย่าง source ที่มีอยู่ใน collection เพื่อช่วย debug
        print("\n📋 ตัวอย่าง source ที่มีอยู่ใน collection:")
        sample_points, _ = client.scroll(
            collection_name=COLLECTION_NAME,
            limit=10,
            with_payload=True,
            with_vectors=False,
        )
        seen_sources = set()
        for point in sample_points:
            source = point.payload.get("metadata", {}).get("source", "N/A")
            if source not in seen_sources:
                seen_sources.add(source)
                print(f"  - {source}")
        return

    # --- ขั้นที่ 2: ยืนยันก่อนลบ ---
    confirm = input(f"\n⚠️  ต้องการลบ {count_result.count} records จริงหรือไม่? (y/n): ")
    if confirm.lower() != "y":
        print("🚫 ยกเลิกการลบ")
        return

    # --- ขั้นที่ 3: ลบ records ---
    client.delete(
        collection_name=COLLECTION_NAME,
        points_selector=source_filter,
    )

    # --- ขั้นที่ 4: ตรวจสอบผลลัพธ์ ---
    count_after = client.count(
        collection_name=COLLECTION_NAME,
        count_filter=source_filter,
        exact=True,
    )
    print(f"\n✅ ลบเสร็จสิ้น — เหลือ records ที่มี source นี้: {count_after.count}")

    total_after = client.count(
        collection_name=COLLECTION_NAME,
        exact=True,
    )
    print(f"📊 จำนวน records ทั้งหมดใน collection: {total_after.count}")


if __name__ == "__main__":
    main()
