import json
import streamlit as st

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.preprocess import preprocess_text


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="CodeAlpha FAQ Chatbot",
    page_icon="🤖",
    layout="centered"
)


# ============================================================
# SETTINGS
# ============================================================

THRESHOLD = 0.70


# ============================================================
# LOAD FAQ DATA
# ============================================================

@st.cache_data
def load_faqs():
    with open("data/faqs.json", "r", encoding="utf-8") as file:
        return json.load(file)


faqs = load_faqs()


# ============================================================
# CREATE TF-IDF MODEL
# ============================================================

@st.cache_resource
def create_model(_faqs):

    training_questions = []
    faq_indexes = []

    for index, faq in enumerate(_faqs):

        # Add main FAQ question
        training_questions.append(
            preprocess_text(faq["question"])
        )

        faq_indexes.append(index)

        # Add alternative question patterns
        for pattern in faq.get("patterns", []):

            training_questions.append(
                preprocess_text(pattern)
            )

            faq_indexes.append(index)

    # Create TF-IDF vectorizer
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2)
    )

    # Convert FAQ questions into vectors
    faq_vectors = vectorizer.fit_transform(
        training_questions
    )

    return vectorizer, faq_vectors, faq_indexes


vectorizer, faq_vectors, faq_indexes = create_model(faqs)


# ============================================================
# CHATBOT FUNCTION
# ============================================================

def get_response(user_question):

    # Clean user's question
    cleaned_question = preprocess_text(user_question)

    # Convert user question into TF-IDF vector
    user_vector = vectorizer.transform(
        [cleaned_question]
    )

    # Calculate cosine similarity
    similarity_scores = cosine_similarity(
        user_vector,
        faq_vectors
    )[0]

    # Find highest similarity
    best_match_index = similarity_scores.argmax()

    # Get similarity score
    best_score = similarity_scores[best_match_index]

    # Find corresponding FAQ
    best_faq_index = faq_indexes[best_match_index]

    best_faq = faqs[best_faq_index]

    # Confidence check
    if best_score < THRESHOLD:

        return (
            "Sorry, I don't have enough information "
            "to answer that question.",
            best_faq["question"],
            best_score,
            False
        )

    # Return successful answer
    return (
        best_faq["answer"],
        best_faq["question"],
        best_score,
        True
    )


# ============================================================
# INITIALIZE CHAT HISTORY
# ============================================================

if "messages" not in st.session_state:

    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Hello! 👋 How can I help you today?"
        }
    ]


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.header("🤖 FAQ Chatbot")

    st.write(
        "This chatbot uses Natural Language Processing "
        "to match your questions with the FAQ knowledge base."
    )

    st.divider()

    st.subheader("🧠 AI Method")

    st.write("• Text preprocessing")
    st.write("• TF-IDF vectorization")
    st.write("• Cosine similarity")
    st.write("• Confidence threshold")

    st.divider()

    st.subheader("📊 Knowledge Base")

    st.write(
        f"Total FAQs: **{len(faqs)}**"
    )

    st.divider()

    # ========================================================
    # CLEAR CHAT BUTTON
    # ========================================================

    if st.button(
        "🗑️ Clear Chat",
        use_container_width=True,
        key="clear_chat_button"
    ):

        st.session_state.messages = [
            {
                "role": "assistant",
                "content": "Hello! 👋 How can I help you today?"
            }
        ]

        st.rerun()


# ============================================================
# MAIN TITLE
# ============================================================

st.title("🤖 CodeAlpha FAQ Chatbot")

st.caption(
    "AI-powered FAQ assistant using TF-IDF and cosine similarity"
)


# ============================================================
# DISPLAY CHAT HISTORY
# ============================================================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.write(message["content"])

        # Show matching information for chatbot responses
        if (
            message["role"] == "assistant"
            and "score" in message
        ):

            with st.expander("🔍 Matching Details"):

                st.write("**Matched FAQ:**")

                st.write(
                    message["matched_question"]
                )

                st.write("**Similarity Score:**")

                st.write(
                    f"{message['score']:.3f}"
                )

                st.write("**Method:**")

                st.write(
                    "TF-IDF + Cosine Similarity"
                )

                if message["confident"]:

                    st.success(
                        "High-confidence match"
                    )

                else:

                    st.warning(
                        "Low-confidence match"
                    )


# ============================================================
# USER INPUT
# ============================================================

user_question = st.chat_input(
    "Ask me a question..."
)


# ============================================================
# PROCESS USER QUESTION
# ============================================================

if user_question:

    # Add user question to chat history
    st.session_state.messages.append(
        {
            "role": "user",
            "content": user_question
        }
    )

    # Display user question
    with st.chat_message("user"):

        st.write(user_question)


    # ========================================================
    # GREETING HANDLING
    # ========================================================

    greetings = [
        "hi",
        "hello",
        "hey",
        "good morning",
        "good afternoon",
        "good evening"
    ]

    normalized_question = (
        user_question
        .lower()
        .strip()
    )


    if normalized_question in greetings:

        response = (
            "Hello! 👋 How can I help you today?"
        )

        matched_question = "Greeting"

        score = 1.0

        confident = True


    # ========================================================
    # NORMAL FAQ QUESTION
    # ========================================================

    else:

        (
            response,
            matched_question,
            score,
            confident
        ) = get_response(
            user_question
        )


    # ========================================================
    # SAVE ASSISTANT RESPONSE
    # ========================================================

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": response,
            "matched_question": matched_question,
            "score": score,
            "confident": confident
        }
    )


    # ========================================================
    # DISPLAY ASSISTANT RESPONSE
    # ========================================================

    with st.chat_message("assistant"):

        st.write(response)

        with st.expander(
            "🔍 Matching Details"
        ):

            st.write(
                "**Matched FAQ:**"
            )

            st.write(
                matched_question
            )

            st.write(
                "**Similarity Score:**"
            )

            st.write(
                f"{score:.3f}"
            )

            st.write(
                "**Method:**"
            )

            st.write(
                "TF-IDF + Cosine Similarity"
            )

            if confident:

                st.success(
                    "High-confidence match"
                )

            else:

                st.warning(
                    "Low-confidence match"
                )