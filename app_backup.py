import json

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.preprocess import preprocess_text


# ==========================================
# 1. LOAD FAQ DATA
# ==========================================

with open("data/faqs.json", "r", encoding="utf-8") as file:
    faqs = json.load(file)


# ==========================================
# 2. PREPARE QUESTIONS AND PATTERNS
# ==========================================

training_questions = []
faq_indexes = []

for index, faq in enumerate(faqs):

    # Add main FAQ question
    training_questions.append(
        preprocess_text(faq["question"])
    )

    faq_indexes.append(index)

    # Add alternative patterns
    for pattern in faq["patterns"]:

        training_questions.append(
            preprocess_text(pattern)
        )

        faq_indexes.append(index)


# ==========================================
# 3. CREATE TF-IDF MODEL
# ==========================================

vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    token_pattern=r"(?u)\b\w+\b"
)


faq_vectors = vectorizer.fit_transform(
    training_questions
)


# ==========================================
# 4. GET USER QUESTION
# ==========================================

user_question = input("You: ")


# ==========================================
# 5. PREPROCESS USER QUESTION
# ==========================================

cleaned_question = preprocess_text(
    user_question
)


# ==========================================
# 6. CONVERT USER QUESTION TO VECTOR
# ==========================================

user_vector = vectorizer.transform(
    [cleaned_question]
)


# ==========================================
# 7. CALCULATE SIMILARITY
# ==========================================

similarity_scores = cosine_similarity(
    user_vector,
    faq_vectors
)[0]


# ==========================================
# 8. FIND BEST MATCH
# ==========================================

best_match_index = similarity_scores.argmax()

best_score = similarity_scores[
    best_match_index
]

best_faq_index = faq_indexes[
    best_match_index
]


# ==========================================
# 9. SIMILARITY THRESHOLD
# ==========================================

THRESHOLD = 0.70


# ==========================================
# 10. GET BEST FAQ
# ==========================================

best_question = faqs[
    best_faq_index
]["question"]


# ==========================================
# 11. DISPLAY MATCH INFORMATION
# ==========================================

print("\nBest matching FAQ:", best_question)

print(
    "Similarity score:",
    round(best_score, 3)
)


# ==========================================
# 12. GENERATE RESPONSE
# ==========================================

if best_score >= THRESHOLD:

    best_answer = faqs[
        best_faq_index
    ]["answer"]

    print("Bot:", best_answer)

else:

    print(
        "Bot: Sorry, I don't have enough "
        "information to answer that question."
    )