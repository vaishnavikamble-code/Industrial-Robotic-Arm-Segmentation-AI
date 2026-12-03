"""LLM-assisted annotation auditing."""

from pathlib import Path
import os

from dotenv import load_dotenv
from google import genai

from retrieval import RoboticArmRetriever


# ==========================================
# 1. CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

load_dotenv(PROJECT_ROOT / ".env")

API_KEY = os.getenv("GEMINI_API_KEY")

MODEL_NAME = "gemini-2.5-flash"


# ==========================================
# 2. INITIALIZE AUDITOR
# ==========================================

class RoboticArmAuditor:

    def __init__(self):

        if not API_KEY:
            raise ValueError(
                "GEMINI_API_KEY not found in project .env file"
            )

        self.client = genai.Client(api_key=API_KEY)

        self.retriever = RoboticArmRetriever()

        print("AI Auditor initialized successfully!")


    # ======================================
    # 3. ASK QUESTION
    # ======================================

    def ask(self, question):

        results = self.retriever.retrieve(
            question,
            top_k=5
        )

        if not results:
            return "No relevant project information found."

        context = "\n\n".join(
            item["content"] for item in results
        )

        prompt = f"""
You are an AI auditor for an industrial robotic arm
segmentation project.

Answer using only the supplied project context.

Rules:
1. Never invent statistics or metrics.
2. Clearly state when information is unavailable.
3. Explain technical concepts simply.
4. Distinguish training and validation metrics.

PROJECT CONTEXT:
{context}

USER QUESTION:
{question}

Give a clear and accurate answer.
"""

        response = self.client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt
        )

        return response.text or "The model returned an empty response."


# ==========================================
# 4. INTERACTIVE APPLICATION
# ==========================================

def main():

    auditor = RoboticArmAuditor()

    print("\n======================================")
    print("      ROBOTIC ARM AI AUDITOR")
    print("======================================")

    print("Ask questions about your project.")
    print("Type 'exit' to stop.")

    while True:

        question = input("\nYour question: ").strip()

        if question.lower() in ["exit", "quit"]:
            print("Auditor stopped.")
            break

        if not question:
            continue

        try:

            answer = auditor.ask(question)

            print("\nAI AUDITOR ANSWER")
            print("-" * 40)
            print(answer)

        except Exception as error:

            print("\nError:", error)


if __name__ == "__main__":
    main()
