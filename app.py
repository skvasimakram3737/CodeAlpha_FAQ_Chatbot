import json

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.preprocess import preprocess_text


# ==========================================
# CONFIGURATION
# ==========================================

THRESHOLD = 0.70


# ==========================================
# SPECIAL CONVERSATION RESPONSES
# ==========================================

SPECIAL_RESPONSES = {

    "hello": "Hello! How can I help you today?",

    "hi": "Hi! How can I help you?",

    "hey": "Hey! How can I help you?",

    "good morning": "Good morning! How can I help you?",

    "good afternoon": "Good afternoon! How can I help you?",

    "good evening": "Good evening! How can I help you?",

    "thanks": "You're welcome! Is there anything else I can help you with?",

    "thank you": "You're welcome! Is there anything else I can help you with?",

    "bye": "Goodbye! Have a great day!",

    "goodbye": "Goodbye! Have a great day!"
}


# ==========================================
# LOAD FAQ DATA
# ==========================================

with open("data/faqs.json", "r", encoding="utf-8") as file:
    faqs = json.load(file)


# ==========================================
# PREPARE TRAINING QUESTIONS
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
# CREATE TF-IDF MODEL
# ==========================================

vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    token_pattern=r"(?u)\b\w+\b"
)


faq_vectors = vectorizer.fit_transform(
    training_questions
)


# ==========================================
# CHATBOT RESPONSE FUNCTION
# ==========================================

def get_response(user_question):

    # --------------------------------------
    # Clean user question
    # --------------------------------------

    cleaned_question = preprocess_text(
        user_question
    )


    # --------------------------------------
    # Check special conversation responses
    # --------------------------------------

    if cleaned_question in SPECIAL_RESPONSES:

        return (
            "Conversation",
            1.0,
            SPECIAL_RESPONSES[cleaned_question]
        )


    # --------------------------------------
    # Convert question into TF-IDF vector
    # --------------------------------------

    user_vector = vectorizer.transform(
        [cleaned_question]
    )


    # --------------------------------------
    # Calculate cosine similarity
    # --------------------------------------

    similarity_scores = cosine_similarity(
        user_vector,
        faq_vectors
    )[0]


    # --------------------------------------
    # Find best matching FAQ
    # --------------------------------------

    best_match_index = similarity_scores.argmax()

    best_score = similarity_scores[
        best_match_index
    ]

    best_faq_index = faq_indexes[
        best_match_index
    ]


    # --------------------------------------
    # Get FAQ information
    # --------------------------------------

    best_question = faqs[
        best_faq_index
    ]["question"]

    best_answer = faqs[
        best_faq_index
    ]["answer"]


    # --------------------------------------
    # Apply confidence threshold
    # --------------------------------------

    if best_score >= THRESHOLD:

        return (
            best_question,
            best_score,
            best_answer
        )

    else:

        return (
            None,
            best_score,
            "Sorry, I don't have enough information to answer that question."
        )


# ==========================================
# START CHATBOT
# ==========================================

print()

print("=" * 55)

print("              CODEALPHA FAQ CHATBOT")

print("=" * 55)

print()

print(
    "Ask me a question about our organization."
)

print(
    "You can also say hello, thanks, or goodbye."
)

print(
    "Type 'exit' to quit."
)

print()


# ==========================================
# CHAT LOOP
# ==========================================

while True:

    user_question = input("You: ").strip()


    # --------------------------------------
    # Handle empty input
    # --------------------------------------

    if not user_question:

        print(
            "Bot: Please enter a question."
        )

        print()

        continue


    # --------------------------------------
    # Exit commands
    # --------------------------------------

    if user_question.lower() in [
        "exit",
        "quit"
    ]:

        print()

        print(
            "Bot: Thank you for chatting. Goodbye!"
        )

        break


    # --------------------------------------
    # Get chatbot response
    # --------------------------------------

    best_question, best_score, answer = get_response(
        user_question
    )


    print()


    # ======================================
    # DISPLAY CONVERSATION RESPONSE
    # ======================================

    if best_question == "Conversation":

        print(
            "Bot:",
            answer
        )


    # ======================================
    # DISPLAY UNKNOWN QUESTION
    # ======================================

    elif best_question is None:

        print(
            "Bot:",
            answer
        )


    # ======================================
    # DISPLAY FAQ RESPONSE
    # ======================================

    else:

        print(
            "Best matching FAQ:",
            best_question
        )

        print(
            "Similarity score:",
            round(best_score, 3)
        )

        print(
            "Bot:",
            answer
        )


    print()