import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# Load dataset
df = pd.read_csv("Resumes.csv")


# Text cleaning
def clean_text(text):
    text = re.sub('<.*?>', '', str(text))
    text = re.sub('[^a-zA-Z ]', ' ', text)
    return text.lower()

df["Resume_str"] = df["Resume_str"].apply(clean_text)


# Job description
job_description = """
Looking for candidate with python, machine learning, sql,
data analysis, excel and communication skills
"""

job_description = clean_text(job_description)


# TF-IDF
vectorizer = TfidfVectorizer(stop_words="english")
tfidf_matrix = vectorizer.fit_transform(df["Resume_str"].tolist() + [job_description])

resume_vectors = tfidf_matrix[:-1]
job_vector = tfidf_matrix[-1]


# Cosine similarity
scores = cosine_similarity(resume_vectors, job_vector)
df["Match_Score"] = scores


# Skills list
skills = ["python", "machine learning", "sql", "excel", "data analysis", "communication"]

def find_skills(text):
    found = [s for s in skills if s in text]
    missing = [s for s in skills if s not in text]
    return found, missing

df["Skills_Found"], df["Missing_Skills"] = zip(*df["Resume_str"].apply(find_skills))


# Rank
ranked = df.sort_values(by="Match_Score", ascending=False).head(5)


# Save CSV
ranked.to_csv("ranked_resumes.csv", index=False)


# ========== CLEAN OUTPUT ==========
print("\n⭐ TOP 5 CANDIDATES\n")

for i, row in ranked.iterrows():
    print(f"Candidate ID      : {row['ID']}")
    print(f"Category          : {row['Category']}")
    print(f"Skills Found      : {', '.join(row['Skills_Found'])}")
    print(f"Missing Skills    : {', '.join(row['Missing_Skills'])}")
    print(f"Match Score       : {round(row['Match_Score'], 3)}")
    print()
