# AI-Based Document Intelligence Platform

This project extracts and analyzes information from scanned documents using OCR and the FUNSD dataset.

## Requirements

```bash
pip install easyocr opencv-python pandas matplotlib
```

## Dataset

Download the **FUNSD** dataset and place it inside the `dataset/` folder.

## Run

```bash
python document_intelligence.py
```

## Output

The project generates:
- `output/extracted_information.csv`
- `output/document_with_boxes.png`

## Author

Ashiq Mohammad Abdul Ali