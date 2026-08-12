# ==========================================================
# AI-Based Document Intelligence Platform
# Internship Project
# ==========================================================

import os
import cv2
import easyocr
import pandas as pd
import matplotlib.pyplot as plt
import json

OUTPUT_FOLDER = "output"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)
# ==========================================================
# Dataset Paths
# ==========================================================

TRAIN_IMAGES = "dataset/training_data/images"
TRAIN_ANNOTATIONS = "dataset/training_data/annotations"

TEST_IMAGES = "dataset/testing_data/images"
TEST_ANNOTATIONS = "dataset/testing_data/annotations"

# ==========================================================
# Check Dataset
# ==========================================================

def check_dataset():

    print("=" * 60)
    print("CHECKING DATASET")
    print("=" * 60)

    train_images = os.listdir(TRAIN_IMAGES)
    train_annotations = os.listdir(TRAIN_ANNOTATIONS)

    test_images = os.listdir(TEST_IMAGES)
    test_annotations = os.listdir(TEST_ANNOTATIONS)

    print(f"Training Images      : {len(train_images)}")
    print(f"Training Annotations : {len(train_annotations)}")
    print(f"Testing Images       : {len(test_images)}")
    print(f"Testing Annotations  : {len(test_annotations)}")

# ==========================================================
# OCR on Sample Document
# ==========================================================

def perform_ocr(reader):

    print("\n" + "=" * 60)
    print("OCR TEXT EXTRACTION")
    print("=" * 60)

    image_files = sorted(os.listdir(TRAIN_IMAGES))
    image_path = os.path.join(TRAIN_IMAGES, image_files[0])

    print(f"Image : {image_files[0]}")

    results = reader.readtext(image_path)

    print("\nExtracted Text\n")

    for result in results:
        print(result[1])

# ==========================================================
# Extract Question-Answer Pairs
# ==========================================================

def extract_question_answers():

    print("\n" + "=" * 60)
    print("DOCUMENT INTELLIGENCE")
    print("=" * 60)

    annotation_files = sorted(os.listdir(TRAIN_ANNOTATIONS))
    annotation_path = os.path.join(TRAIN_ANNOTATIONS, annotation_files[0])

    with open(annotation_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    items = {item["id"]: item for item in data["form"]}

    extracted = []

    print("\nExtracted Key Information\n")

    for item in data["form"]:

        if item["label"] == "question" and len(item["linking"]) > 0:

            answer_id = item["linking"][0][1]

            if answer_id in items:

                question = item["text"]
                answer = items[answer_id]["text"]

                print(f"{question} --> {answer}")

                extracted.append([question, answer])

    df = pd.DataFrame(
        extracted,
        columns=["Field", "Value"]
    )

    csv_path = os.path.join(
        OUTPUT_FOLDER,
        "extracted_information.csv"
    )

    df.to_csv(csv_path, index=False)

    print(f"\nCSV saved to: {csv_path}")

# ==========================================================
# Visualize OCR Detection
# ==========================================================

def visualize_ocr(reader):

    print("\n" + "=" * 60)
    print("VISUALIZING OCR")
    print("=" * 60)

    image_files = sorted(os.listdir(TRAIN_IMAGES))
    image_path = os.path.join(TRAIN_IMAGES, image_files[0])

    image = cv2.imread(image_path)
    results = reader.readtext(image_path)

    for result in results:

        box = result[0]

        top_left = tuple(map(int, box[0]))
        bottom_right = tuple(map(int, box[2]))

        cv2.rectangle(
            image,
            top_left,
            bottom_right,
            (0,255,0),
            2
        )

    output_path = os.path.join(
        OUTPUT_FOLDER,
        "document_with_boxes.png"
    )

    cv2.imwrite(output_path, image)

    print(f"Image saved to: {output_path}")

# ==========================================================
# Main
# ==========================================================

def main():

    check_dataset()
    reader = easyocr.Reader(['en'])
    perform_ocr(reader)
    extract_question_answers()
    visualize_ocr(reader)
    print("\n" + "=" * 60)
    print("PROJECT COMPLETED")
    print("=" * 60)
    print("✓ OCR completed successfully.")
    print("✓ Document information extracted.")
    print("✓ Structured data exported to CSV.")
    print("✓ OCR visualization generated.")
    print("✓ Output files saved in the 'output' folder.")

# ==========================================================
# Run
# ==========================================================

if __name__ == "__main__":
    main()