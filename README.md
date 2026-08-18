# 🤖 CodeAlpha FAQ Chatbot

An AI-powered FAQ chatbot developed as part of the **CodeAlpha Artificial Intelligence Internship**.

The chatbot uses **Natural Language Processing (NLP)** techniques to understand user questions and find the most relevant FAQ using **TF-IDF vectorization and Cosine Similarity**.

---

## 📌 Project Overview

The CodeAlpha FAQ Chatbot is designed to provide quick and relevant answers to frequently asked questions.

Instead of using only exact question matching, the chatbot processes the user's input and compares it with a collection of FAQ questions and alternative question patterns.

The system then selects the most similar FAQ and returns its corresponding answer.

If the similarity score is below the confidence threshold, the chatbot avoids giving an unrelated answer and responds with:

> Sorry, I don't have enough information to answer that question.

---

## ✨ Features

- 🤖 AI-powered FAQ chatbot
- 🧠 Natural Language Processing
- 🔤 Text preprocessing
- 📊 TF-IDF vectorization
- 🔍 Cosine similarity matching
- 📝 Multiple FAQ question patterns
- 🎯 Confidence threshold
- 💬 Interactive chat interface
- 📱 Streamlit web application
- 🧹 Clear Chat functionality
- 🔍 Matching Details
- ❓ Unknown-question fallback
- 📚 JSON-based FAQ knowledge base

---

## 🧠 How It Works

The chatbot follows this pipeline:

```text
User Question
      ↓
Text Preprocessing
      ↓
TF-IDF Vectorization
      ↓
Cosine Similarity
      ↓
Find Best FAQ Match
      ↓
Confidence Check
      ↓
Answer / Fallback Response  