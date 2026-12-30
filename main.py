"""
AI Resume-Job Match Analyzer - Python + FastAPI backend.

Real ML/NLP: scikit-learn TfidfVectorizer (tokenization + English stopword
removal + TF-IDF weighting) and cosine_similarity, plus a skills-dictionary
extraction layer. No trained model / no LLM - this is classic NLP, honestly.
"""
import re
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = FastAPI(title="AI Resume-Job Match Analyzer API", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# Canonical skill -> aliases found in resumes / job descriptions
SKILLS = {
    "React": ["react", "react.js", "reactjs"], "Next.js": ["next.js", "nextjs"],
    "JavaScript": ["javascript"], "TypeScript": ["typescript"],
    "Node.js": ["node.js", "nodejs", "node"], "Express": ["express", "express.js"],
    "Python": ["python"], "FastAPI": ["fastapi"], "Java": ["java"],
    "Spring Boot": ["spring boot", "springboot"], "SQL": ["sql"],
    "PostgreSQL": ["postgresql", "postgres"], "MongoDB": ["mongodb", "mongo"],
    "MySQL": ["mysql"], "REST APIs": ["rest api", "rest apis", "restful"],
    "Redux": ["redux"], "Tailwind CSS": ["tailwind"], "HTML5": ["html5", "html"],
    "CSS3": ["css3", "css"], "Git": ["git"], "GitHub": ["github"],
    "Docker": ["docker"], "AWS": ["aws", "amazon web services"],
    "JWT": ["jwt"], "Testing": ["testing", "jest", "pytest", "unit test"],
    "Machine Learning": ["machine learning"], "NLP": ["nlp", "natural language processing"],
    "scikit-learn": ["scikit-learn", "sklearn"], "pandas": ["pandas"],
    "NumPy": ["numpy"], "TF-IDF": ["tf-idf", "tfidf"],
    "Cosine Similarity": ["cosine similarity"], "CI/CD": ["ci/cd", "github actions"],
    "Postman": ["postman"], "Vercel": ["vercel"], "Railway": ["railway"],
}

def extract_skills(text: str) -> set[str]:
    low = " " + re.sub(r"[^a-z0-9+#./-]", " ", text.lower()) + " "
    found = set()
    for skill, aliases in SKILLS.items():
        for a in aliases:
            if re.search(r"(?<![a-z0-9])" + re.escape(a) + r"(?![a-z0-9])", low):
                found.add(skill); break
    return found

def tfidf_cosine(a: str, b: str) -> float:
    if not a.strip() or not b.strip():
        return 0.0
    try:
        vec = TfidfVectorizer(stop_words="english", lowercase=True, ngram_range=(1, 2))
        m = vec.fit_transform([a, b])          # tokenization + stopwords + TF-IDF
        return float(cosine_similarity(m[0], m[1])[0][0])
    except ValueError:                          # empty vocabulary after stopwords
        return 0.0

def ats_checks(resume: str) -> list[dict]:
    low = resume.lower()
    checks = [
        ("Contact email present", bool(re.search(r"[\w.]+@[\w.]+\.\w+", resume))),
        ("Phone number present", bool(re.search(r"(\+?\d[\d -]{8,}\d)", resume))),
        ("Skills section present", "skill" in low),
        ("Experience section present", "experience" in low),
        ("Projects section present", "project" in low),
        ("Education section present", "education" in low or "b.tech" in low),
        ("Resume length 150+ words", len(resume.split()) >= 150),
    ]
    return [{"check": name, "passed": ok} for name, ok in checks]

class AnalyzeRequest(BaseModel):
    resume_text: str = Field(..., min_length=1)
    job_description: str = Field(..., min_length=1)

class SkillGapRequest(BaseModel):
    resume_skills: list[str]
    job_skills: list[str]

@app.get("/health")
def health():
    return {"status": "ok", "service": "ai-resume-job-match-analyzer", "version": "1.0.0"}

@app.post("/analyze")
def analyze(req: AnalyzeRequest):
    cos = tfidf_cosine(req.resume_text, req.job_description)
    resume_skills, job_skills = extract_skills(req.resume_text), extract_skills(req.job_description)
    matched = sorted(resume_skills & job_skills)
    missing = sorted(job_skills - resume_skills)
    coverage = len(matched) / len(job_skills) if job_skills else 0.0
    # Final score: 60% skill coverage (what ATS screens for) + 40% text similarity
    score = round((0.6 * coverage + 0.4 * cos) * 100)
    suggestions = [f"Add '{s}' to your resume only if you genuinely have it; "
                   f"otherwise learn it and build a small project first." for s in missing]
    if score >= 80:
        verdict = "Strong match - apply"
    elif score >= 60:
        verdict = "Good match - tailor resume, then apply"
    elif score >= 40:
        verdict = "Partial match - close the skill gap first"
    else:
        verdict = "Weak match - this role is not a fit yet"
    return {
        "match_score": score, "verdict": verdict,
        "cosine_similarity": round(cos, 4), "skill_coverage": round(coverage, 4),
        "matched_skills": matched, "missing_skills": missing,
        "extra_skills": sorted(resume_skills - job_skills),
        "suggestions": suggestions, "ats_checks": ats_checks(req.resume_text),
    }

@app.post("/skill-gap")
def skill_gap(req: SkillGapRequest):
    resume = {s.strip().lower() for s in req.resume_skills if s.strip()}
    job = [s.strip() for s in req.job_skills if s.strip()]
    if not job:
        return {"match_percent": 100.0, "gap_percent": 0.0, "matched_skills": [],
                "missing_skills": [], "per_skill_gain": []}
    matched = [s for s in job if s.lower() in resume]
    missing = [s for s in job if s.lower() not in resume]
    per_skill = round(100 / len(job), 1)
    match = round(len(matched) / len(job) * 100, 1)
    return {
        "match_percent": match, "gap_percent": round(100 - match, 1),
        "matched_skills": matched, "missing_skills": missing,
        "per_skill_gain": [{"skill": s, "gain_percent": per_skill,
                            "suggestion": f"Learn {s} / add it honestly to resume to gain ~{per_skill}%"}
                           for s in missing],
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
