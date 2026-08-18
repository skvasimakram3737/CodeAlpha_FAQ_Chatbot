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
# 2. PREPARE FAQ QUESTIONS
# ==========================================

training_questions = []
faq_indexes = []

for index, faq in enumerate(faqs):

    # Main question
    training_questions.append(
        preprocess_text(faq["question"])
    )

    faq_indexes.append(index)

    # Alternative patterns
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
# 4. TEST QUESTIONS
# ==========================================

test_cases = [

    {
        "question": "What time do you work?",
        "expected": "What are your working hours?"
    },

    {
        "question": "Do you have office hours?",
        "expected": "What are your working hours?"
    },

    {
        "question": "Where is your office?",
        "expected": "Where are you located?"
    },

    {
        "question": "Which city is your company based in?",
        "expected": "Where are you located?"
    },

    {
        "question": "How can I contact you?",
        "expected": "How can I contact you?"
    },

    {
        "question": "What services do you offer?",
        "expected": "What services do you provide?"
    },

    {
        "question": "Do you offer internships?",
        "expected": "Do you provide internships?"
    },

    {
        "question": "I need information about internships.",
        "expected": "Do you provide internships?"
    },

    {
        "question": "How can I apply for an internship?",
        "expected": "How can I apply for an internship?"
    },

    {
        "question": "Where can students apply for an internship?",
        "expected": "How can I apply for an internship?"
    },

    {
        "question": "What programming languages do you use?",
        "expected": "What programming languages do you support?"
    },

    {
        "question": "Do you offer online services?",
        "expected": "Do you offer online services?"
    },

    {
        "question": "What is AI?",
        "expected": "What is artificial intelligence?"
    },

    {
        "question": "Can you tell me what AI is?",
        "expected": "What is artificial intelligence?"
    },

    {
        "question": "What does ML mean?",
        "expected": "What is machine learning?"
    },

    {
        "question": "Can you explain machine learning?",
        "expected": "What is machine learning?"
    },

    {
        "question": "What is the capital of India?",
        "expected": None
    },

    {
        "question": "What is the weather today?",
        "expected": None
    }
]


# ==========================================
# 5. SIMILARITY THRESHOLD
# ==========================================

THRESHOLD = 0.70


# ==========================================
# 6. RUN TESTS
# ==========================================

correct = 0
total = len(test_cases)


print("\n")
print("=" * 60)
print("             FAQ CHATBOT EVALUATION")
print("=" * 60)


for number, test in enumerate(test_cases, start=1):

    question = test["question"]

    expected = test["expected"]

    cleaned_question = preprocess_text(
        question
    )

    user_vector = vectorizer.transform(
        [cleaned_question]
    )

    similarity_scores = cosine_similarity(
        user_vector,
        faq_vectors
    )[0]

    best_match_index = similarity_scores.argmax()

    best_score = similarity_scores[
        best_match_index
    ]

    best_faq_index = faq_indexes[
        best_match_index
    ]

    best_question = faqs[
        best_faq_index
    ]["question"]


    # ======================================
    # CHECK RESULT
    # ======================================

    if best_score >= THRESHOLD:

        predicted = best_question

    else:

        predicted = None


    if predicted == expected:

        result = "PASS"

        correct += 1

    else:

        result = "FAIL"


    print("\nTest", number)

    print("Question :", question)

    print(
        "Expected :",
        expected if expected else "Unknown"
    )

    print(
        "Predicted:",
        predicted if predicted else "Unknown"
    )

    print(
        "Score    :",
        round(best_score, 3)
    )

    print(
        "Result   :",
        result
    )


# ==========================================
# 7. FINAL RESULTS
# ==========================================

accuracy = (correct / total) * 100


print("\n")
print("=" * 60)
print("                FINAL RESULTS")
print("=" * 60)

print("Total tests :", total)

print("Correct     :", correct)

print("Incorrect   :", total - correct)

print(
    "Accuracy    :",
    round(accuracy, 2),
    "%"
)

print("=" * 60)