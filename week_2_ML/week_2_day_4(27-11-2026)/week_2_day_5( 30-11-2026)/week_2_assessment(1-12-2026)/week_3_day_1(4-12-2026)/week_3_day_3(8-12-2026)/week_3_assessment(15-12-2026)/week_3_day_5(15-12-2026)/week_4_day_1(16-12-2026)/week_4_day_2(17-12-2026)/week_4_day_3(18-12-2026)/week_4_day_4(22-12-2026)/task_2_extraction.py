# Task_2 - Extraction Prompt and Schema (Using Ollama)

import os
import json
import fitz
import ollama
from pydantic import BaseModel

# ---------- file paths ----------
folder = os.path.dirname(os.path.abspath(__file__))
resumes_folder = os.path.join(folder, "resumes")
output_path = os.path.join(folder, "result_task_2_extraction.txt")

# ---------- prompt version & model -----------
PROMPT_VERSION = "v2"
MODEL_NAME = "llama3.2" 

# ------------- JSON schema --------------
class SkillEvidence(BaseModel):
    skill: str
    evidence: str
    confidence: str

class ResumeExtraction(BaseModel):
    candidate_name:str | None
    skills:list[SkillEvidence]
    years_of_experience:int | None
    education:list[str]
    strengths:list[str]
    gaps:list[str]

# ------------- system prompt ---------------
SYSTEM_PROMPT = """You are an AI Resume Analyzer.

Role:
You are a careful, strict resume extraction assistant.

Task:
Extract only the factual information that is explicitly present in the resume text. For every extracted skill, quote the exact sentence from the resume that supports it.

Output format:
Return valid JSON only in this exact structure:
{
  "candidate_name": "Name or null",
  "skills": [
    {
      "skill": "Skill1",
      "evidence": "Exact sentence from resume supporting Skill1",
      "confidence": "High"
    }
  ],
  "years_of_experience": 0,
  "education": [],
  "strengths": ["Strength1"],
  "gaps": ["Gap1"]
}

Constraints:
-> Never invent or assume facts not written in the resume
-> If years_of_experience or candidate_name is missing,use null (not 0)
-> If education,skills,strengths,or gaps are missing,use an empty list []
-> Do not add any extra text,markdown,or explanation outside the JSON"""

# ---------- read resume ------------
def read_resume(path):
    if path.endswith(".pdf"):
        doc = fitz.open(path)
        text = ""
        for page in doc:
            text = text + page.get_text() + "\n"
        doc.close()
        return text
    # normal reading for text files
    if path.endswith(".txt"):
        with open(path, "r", encoding="utf-8", errors="ignore") as file:
            return file.read()
    return ""

# ---------- Extract information using Ollama ----------
def extract_resume(text):
    if not text.strip():
        return ResumeExtraction(
            candidate_name=None,
            skills=[],
            years_of_experience=None,
            education=[],
            strengths=[],
            gaps=["Empty resume file"]
        ).model_dump()

  # running local ollama with temperature 0 and json mode  
    response = ollama.chat(
        model=MODEL_NAME,
        format="json",
        options={
            "temperature": 0
        },
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Extract details from this resume:\n\n{text}"}
        ]
    )

    raw_json = response["message"]["content"]
    parsed_data = json.loads(raw_json)

    # Validate with Pydantic schema
    validated = ResumeExtraction(**parsed_data)
    return validated.model_dump()

# ---------- manually checked values for 3 resumes ----------
expected = {
    "resume_01.txt":{"candidate_name": "Anvika", "skills": ["Python", "Django", "MySQL"], "years_of_experience": 3},
    "resume_02.txt":{"candidate_name": "Maya", "skills": ["Excel", "SQL", "Power BI"], "years_of_experience": 2},
    "resume_03.txt":{"candidate_name": "Amar", "skills": ["Java", "Spring Boot", "HTML"], "years_of_experience": 0},
}

# ---------- Run all 8 resumes ----------
print("Task_2 - Extraction Prompt and Schema")
print("Prompt version:", PROMPT_VERSION)
print("Model:", MODEL_NAME)
print("-" *50)

all_results = {}
result_lines = []
result_lines.append("Task_2 - Extraction Prompt and Schema")
result_lines.append("Prompt version: " + PROMPT_VERSION)
result_lines.append("Model: " + MODEL_NAME)
result_lines.append("")
result_lines.append("JSON Schema:")
result_lines.append(json.dumps(ResumeExtraction.model_json_schema(), indent=2))
result_lines.append("")
result_lines.append("System Prompt:")
result_lines.append(SYSTEM_PROMPT)
result_lines.append("")
result_lines.append("Results (JSON mode, temperature 0):")

file_names = [
    "resume_01.txt","resume_02.txt","resume_03.txt","resume_04.txt",
    "resume_05.txt","resume_06.pdf","resume_07.pdf","resume_08.pdf",
]

for file_name in file_names:
    file_path = os.path.join(resumes_folder, file_name)
    output = extract_resume(read_resume(file_path))
    all_results[file_name] = output
    print("\n" + file_name)
    print(json.dumps(output, indent=2))
    result_lines.append("\n" + file_name)
    result_lines.append(json.dumps(output, indent=2))

# ---------- counting errors for 3 manually checked resumes ----------
print("\nManual Check - 3 Resumes")
print("-" *50)
result_lines.append("\nManual Check - 3 Resumes")
result_lines.append("-" *50)

total_errors=0
for file_name,correct in expected.items():
    output = all_results[file_name]
    errors=0

    if output["candidate_name"] != correct["candidate_name"]:
        errors += 1

   # grab only the skill names to compare with expected list
    extracted_skill_names=[item["skill"] for item in output["skills"]]
    if extracted_skill_names != correct["skills"]:
        errors += 1

    # treat null as 0 when comparing fresher resumes like Amar's
    exp_val = output["years_of_experience"] if output["years_of_experience"] is not None else 0
    if exp_val != correct["years_of_experience"]:
        errors += 1

    total_errors += errors
    line = f"{file_name}: {errors} errors"
    print(line)
    result_lines.append(line)

print("\nTotal errors for 3 resumes:", total_errors)
result_lines.append(f"\nTotal errors for 3 resumes: {total_errors}")

# ---------- Bonus-evidence quotes the sentence supporting each skill ------------
print("\nBonus Challenge - Skill Evidence Summary")
print("-" *50)
result_lines.append("\nBonus Challenge - Skill Evidence Summary")
result_lines.append("-" *50)

for file_name in file_names:
    output=all_results[file_name]
    bonus_data ={
        "candidate_name":output["candidate_name"],
        "skills_with_evidence":output["skills"]
    }
    print("\n" + file_name)
    print(json.dumps(bonus_data,indent=2))
    result_lines.append("\n" + file_name)
    result_lines.append(json.dumps(bonus_data,indent=2))

with open(output_path, "w", encoding="utf-8") as file:
    file.write("\n".join(result_lines))

print("\nSubmission output saved in",output_path)
