import pandas as pd
import matplotlib.pyplot as plt
import spacy
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load spaCy model
try:
    nlp = spacy.load("en_core_web_sm")
except:
    print("Run: python -m spacy download en_core_web_sm")
    exit()

# Load dataset
df = pd.read_csv("resumes.csv")

# Job description
job_description = "Python Machine Learning SQL Deep Learning NLP"

# Text cleaning
def clean_text(text):
    doc = nlp(text.lower())
    tokens = [token.lemma_ for token in doc if not token.is_stop and token.is_alpha]
    return " ".join(tokens)

df["cleaned_resume"] = df["resume"].apply(clean_text)
cleaned_job = clean_text(job_description)

# TF-IDF
vectorizer = TfidfVectorizer()
vectors = vectorizer.fit_transform(df["cleaned_resume"].tolist() + [cleaned_job])

resume_vectors = vectors[:-1]
job_vector = vectors[-1]

# Similarity scoring
scores = cosine_similarity(resume_vectors, job_vector)
df["score"] = scores

# Ranking
df = df.sort_values(by="score", ascending=False)

print("\nCandidate Ranking:\n")
print(df[["name","score"]])

# Skill gap detection
required_skills = ["python","machine","learning","sql","deep","nlp"]

def missing_skills(resume):
    resume = resume.lower()
    missing = []
    for skill in required_skills:
        if skill not in resume:
            missing.append(skill)
    return missing

print("\nSkill Gap Analysis:\n")
for index,row in df.iterrows():
    print(row["name"], "Missing:", missing_skills(row["resume"]))

# Visualization
plt.bar(df["name"], df["score"])
plt.title("Candidate Ranking")
plt.xlabel("Candidate")
plt.ylabel("Score")
plt.savefig("ranking.png")
plt.show()
