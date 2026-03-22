import os
import json
import re

RAW_TEXT_DIR = "ocr/knowledge_base/raw_text"
CLEAN_TEXT_DIR = "ocr/knowledge_base/cleaned_text"

os.makedirs(CLEAN_TEXT_DIR, exist_ok=True)


def is_junk_line(line, subject):
    low = line.lower().strip()

    if not low:
        return True

    if low.isdigit():
        return True

    if "ncert" in low:
        return True

    if "class" in low:
        return True

    if subject.lower() in low:
        return True

    if len(low) <= 2:
        return True

    return False


def clean_page_text(text, subject):
    lines = text.splitlines()
    cleaned = []

    for line in lines:
        line = line.strip()

        line = re.sub(r"-\s+", "", line)

        if is_junk_line(line, subject):
            continue

        cleaned.append(line)

    text = " ".join(cleaned)

    text = re.sub(r"\s{2,}", " ", text)

    return text.strip()


def clean_file(input_path, output_path):
    with open(input_path, "r", encoding="utf-8") as f:
        pages = json.load(f)

    cleaned_pages = []

    for page in pages:
        cleaned_text = clean_page_text(
            page["text"],
            page["subject"]
        )

        if len(cleaned_text.split()) < 30:
            continue

        page["text"] = cleaned_text
        cleaned_pages.append(page)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(cleaned_pages, f, ensure_ascii=False, indent=2)


def run_cleaning():
    for class_folder in os.listdir(RAW_TEXT_DIR):
        class_path = os.path.join(RAW_TEXT_DIR, class_folder)
        if not os.path.isdir(class_path):
            continue

        out_class_path = os.path.join(CLEAN_TEXT_DIR, class_folder)
        os.makedirs(out_class_path, exist_ok=True)

        for file in os.listdir(class_path):
            if not file.endswith(".json"):
                continue

            input_path = os.path.join(class_path, file)
            output_path = os.path.join(out_class_path, file)

            print(f"[CLEANING] {class_folder} | {file}")
            clean_file(input_path, output_path)

    print("\n[CLEANING DONE]")


if __name__ == "__main__":
    run_cleaning()
