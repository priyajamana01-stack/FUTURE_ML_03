import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load dataset
df = pd.read_csv("Resumes.csv")

# Clean resume text
def clean_text(text):
    text = re.sub('<.*?>', '', str(text))
    return text.lower()

df['Resume_str'] = df['Resume_str'].apply(clean_text)

# Example job description
job_desc = "python machine learning sql data analysis"

# TF-IDF vectorization
texts = df['Resume_str'].tolist() + [job_desc]

vectorizer = TfidfVectorizer(stop_words='english')
tfidf = vectorizer.fit_transform(texts)

# Similarity scoring
scores = cosine_similarity(tfidf[-1], tfidf[:-1])

df['Match_Score'] = scores[0]

# Rank candidates
df = df.sort_values(by='Match_Score', ascending=False)

# Save output
df.to_csv("ranked_Resumes.csv", index=False)

print("Top 5 Candidates:")
print(df[['ID', 'Category', 'Match_Score']].head())