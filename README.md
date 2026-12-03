
# Industrial Robotic Arm Segmentation AI

An end-to-end computer vision project for industrial robotic arm segmentation, combining Grounding DINO, Segment Anything Model (SAM), a custom PyTorch CNN, and a Retrieval-Augmented Generation (RAG) auditor.

## Project Overview

This project explores an AI-powered pipeline to identify and segment industrial robotic arms from images, evaluate segmentation performance, and audit dataset annotations and training results using a Gemini-powered RAG system.

## Architecture

```text
Industrial Images
       |
       v
Dataset Collection
       |
       v
Grounding DINO + SAM
       |
       v
COCO Annotations
       |
       v
Custom PyTorch CNN
       |
       v
Segmentation Evaluation
       |
       v
RAG-Based AI Auditor
       |
       v
Gemini LLM
```

## Technology Stack

- Python
- PyTorch
- OpenCV
- Grounding DINO
- Segment Anything Model (SAM)
- Hugging Face Transformers
- ChromaDB
- Sentence Transformers
- Google Gemini API

## Current Project Progress

| Component | Current Status |
|---|---|
| Image collection | 75 images collected |
| Image annotation | 20 images annotated |
| COCO annotations | 31 annotations |
| CNN training | 10 epochs completed |
| RAG ingestion | 53 records ingested |
| Semantic retrieval | Tested successfully |
| Gemini AI auditor | Tested successfully |

## Model Evaluation

| Metric | Best observed result |
|---|---:|
| Validation IoU | 0.3800 |
| Validation Dice | 0.5270 |
| Best validation loss | 0.5096 |

**Note:** The validation set contains only 4 images. These results are preliminary and should not be interpreted as evidence of production-ready segmentation performance.

## Project Structure

```text
Augle_AI_Intern_Assignment/
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── annotations/
│
├── models/
│   ├── checkpoints/
│   └── rag_database/
│
├── src/
│   ├── phase1/
│   ├── phase2/
│   └── phase3/
│
├── website/
│   └── index.html
│
├── .gitignore
├── requirements.txt
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/vaishnavikamble-code/Industrial-Robotic-Arm-Segmentation-AI.git
cd Industrial-Robotic-Arm-Segmentation-AI
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Environment Configuration

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_gemini_api_key
```

Never commit your actual API key.

## Run the Project

Refer to the scripts under `src/phase1`, `src/phase2`, and `src/phase3` for the individual pipeline stages.

## Project Showcase

A professional project showcase website is available in the `website/` directory.

## Future Improvements

- Expand the dataset to at least 150 images.
- Increase annotation coverage.
- Improve segmentation performance with additional training and evaluation.
- Evaluate on a larger independent validation set.
- Enhance RAG-based annotation and model auditing.
- Deploy the project showcase website.

## Author

**Vaishnavi Kamble**

- GitHub: https://github.com/vaishnavikamble-code
- LinkedIn: https://linkedin.com/in/vaishnavi-kamble-9b4837259

---

Developed as part of an AI internship assignment.

