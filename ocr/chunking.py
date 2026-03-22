import os
import json
import uuid

CLEAN_TEXT_DIR = "ocr/knowledge_base/cleaned_text"
CHUNK_DIR = "ocr/knowledge_base/chunks"

os.makedirs(CHUNK_DIR, exist_ok=True)

TARGET_TOKENS = 400
OVERLAP_TOKENS = 65


def approx_token_count(text):
    return len(text.split())


def chunk_pages(pages, class_no, subject):
    chunks = []

    current_text = ""
    current_pages = []

    for page in pages:
        page_text = page["text"]
        page_no = page["page"]

        if not page_text:
            continue

        tentative = current_text + " " + page_text
        token_count = approx_token_count(tentative)

        if token_count <= TARGET_TOKENS:
            current_text = tentative
            current_pages.append(page_no)
        else:
            if current_text.strip():
                chunks.append({
                    "chunk_id": str(uuid.uuid4()),
                    "class": class_no,
                    "subject": subject,
                    "page_range": f"{current_pages[0]}–{current_pages[-1]}",
                    "text": current_text.strip()
                })

            overlap_words = current_text.split()[-OVERLAP_TOKENS:]
            current_text = " ".join(overlap_words) + " " + page_text
            current_pages = [page_no]

    if current_text.strip():
        chunks.append({
            "chunk_id": str(uuid.uuid4()),
            "class": class_no,
            "subject": subject,
            "page_range": f"{current_pages[0]}–{current_pages[-1]}",
            "text": current_text.strip()
        })

    return chunks


def run_chunking():
    for class_folder in os.listdir(CLEAN_TEXT_DIR):
        class_path = os.path.join(CLEAN_TEXT_DIR, class_folder)
        if not os.path.isdir(class_path):
            continue

        out_class_path = os.path.join(CHUNK_DIR, class_folder)
        os.makedirs(out_class_path, exist_ok=True)

        for file in os.listdir(class_path):
            if not file.endswith(".json"):
                continue

            input_path = os.path.join(class_path, file)
            output_path = os.path.join(out_class_path, file)

            with open(input_path, "r", encoding="utf-8") as f:
                pages = json.load(f)

            if not pages:
                continue

            class_no = pages[0]["class"]
            subject = pages[0]["subject"]

            print(f"[CHUNKING] {class_folder} | {file}")

            chunks = chunk_pages(pages, class_no, subject)

            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(chunks, f, ensure_ascii=False, indent=2)

    print("\n[CHUNKING DONE]")


if __name__ == "__main__":
    run_chunking()
