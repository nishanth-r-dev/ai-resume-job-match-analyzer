# AI Resume-Job Match Analyzer

AI Resume-Job Match Analyzer - Full-stack SaaS with React, TypeScript, SQL, Python FastAPI, scikit-learn TF-IDF and cosine similarity.

## Overview
This project analyzes how well a resume matches a job description. The Python backend uses TF-IDF vectorization and cosine similarity (scikit-learn) to produce a match score and surface relevant skills/keywords.

## Architecture
- Frontend: React + TypeScript
- Backend API: Python FastAPI
- ML/NLP: scikit-learn TF-IDF + cosine similarity
- Database: SQL

## Features
- Resume vs job description matching
- Match score based on TF-IDF and cosine similarity
- Skill and keyword analysis
- REST API built with FastAPI

## Backend code
The Python backend archive `ai-resume-analyzer-python-backend.zip` is included in this repository. Extract it to access the backend source files (such as `main.py` and `requirements.txt`), then commit the extracted files for live deployment.

## How to run the backend
```bash
unzip ai-resume-analyzer-python-backend.zip
pip install -r requirements.txt
uvicorn main:app --reload
```
Then open the FastAPI docs at http://127.0.0.1:8000/docs

## Deployment notes
Deploy the FastAPI backend on a Python host (for example Render, Railway, or Fly.io) using `uvicorn main:app --host 0.0.0.0 --port $PORT`, and deploy the React frontend separately, pointing it to the backend API URL.
