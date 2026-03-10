import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ===============================
# STEP 1: Load Dataset
# ===============================
df = pd.read_csv("data/movies.csv")

print("\nMovie Dataset:\n")
print(df)

# ===============================
# STEP 2: Convert text to vectors
# ===============================
tfidf = TfidfVectorizer(stop_words="english")

tfidf_matrix = tfidf.fit_transform(df["Overview"])

# ===============================
# STEP 3: Calculate similarity
# ===============================
similarity = cosine_similarity(tfidf_matrix)

# ===============================
# STEP 4: Recommendation function
# ===============================
def recommend(movie_name):

    index = df[df["Title"] == movie_name].index[0]

    scores = list(enumerate(similarity[index]))

    sorted_scores = sorted(scores, key=lambda x: x[1], reverse=True)

    print("\nRecommended Movies:\n")

    for i in sorted_scores[1:4]:
        print(df.iloc[i[0]]["Title"])

# ===============================
# STEP 5: Test Recommendation
# ===============================
recommend("Inception")