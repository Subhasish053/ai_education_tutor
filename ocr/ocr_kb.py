import os
import json
import re
import fitz
import pytesseract
import cv2
import numpy as np
from PIL import Image

import pytesseract

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

NCERT_ROOT = r"NCERT_BOOKS"
OUTPUT_ROOT = "ocr/knowledge_base"

RAW_TEXT_DIR = os.path.join(OUTPUT_ROOT, "raw_text")
os.makedirs(RAW_TEXT_DIR, exist_ok=True)

TESSERACT_LANG = "eng+hin"
TESSERACT_CONFIG = "--oem 3 --psm 3"

def preprocess_image(pil_img):
    img = np.array(pil_img)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY)[1]
    return gray

def extract_footer_lines(text, n=5):
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    return lines[-n:] if len(lines) >= n else lines


def detect_chapter(footer_lines):
    for line in footer_lines:
        low = line.lower()

        if "chapter" in low:
            parts = re.split(r"chapter\s*\d+[:\-]?", line, flags=re.I)
            if len(parts) > 1:
                return parts[1].strip()

    return None
def ocr_book_pdf(pdf_path, class_no, subject):
    import io
    doc = fitz.open(pdf_path)

    print(f"[START] Class {class_no} | {subject}")

    current_chapter = "Unknown"
    results = []

    for idx, page in enumerate(doc):
        page_no = idx + 1

        pix = page.get_pixmap(dpi=200)
        img_bytes = pix.tobytes("png")
        pil_img = Image.open(io.BytesIO(img_bytes))

        img = preprocess_image(pil_img)

        text = pytesseract.image_to_string(
            img,
            lang=TESSERACT_LANG,
            config=TESSERACT_CONFIG
        )

        footer = extract_footer_lines(text)
        detected_chapter = detect_chapter(footer)

        if detected_chapter:
            current_chapter = detected_chapter

        results.append({
            "class": class_no,
            "subject": subject,
            "chapter": current_chapter,
            "page": page_no,
            "language": "en",
            "text": text.strip()
        })

    doc.close()

    print(f"[END]   Class {class_no} | {subject} | Pages: {len(results)}")
    return results
if __name__ == "__main__":

    for class_folder in os.listdir(NCERT_ROOT):

        if not class_folder.lower().startswith("class"):
            continue

        match = re.search(r"\d+", class_folder)
        if not match:
            continue

        class_no = int(match.group())
        class_path = os.path.join(NCERT_ROOT, class_folder)

        if not os.path.isdir(class_path):
            continue

        for pdf in os.listdir(class_path):
            if not pdf.lower().endswith(".pdf"):
                continue

            subject = os.path.splitext(pdf)[0]

            print(f"\n[PROCESSING] {class_folder} | {subject} | {pdf}")

            pdf_path = os.path.join(class_path, pdf)

            data = ocr_book_pdf(
                pdf_path=pdf_path,
                class_no=class_no,
                subject=subject
            )

            out_dir = os.path.join(RAW_TEXT_DIR, class_folder)
            os.makedirs(out_dir, exist_ok=True)

            out_file = os.path.join(out_dir, f"{subject}.json")

            with open(out_file, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)

            print(f"[DONE] Saved → {out_file}")
