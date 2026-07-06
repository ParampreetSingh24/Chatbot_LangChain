# LangChain PDF Chatbot & Quiz System

A modern, high-performance conversational AI application built with **Streamlit** and **LangChain**. It uses free tiers of LLMs (like Google Gemini 1.5 Flash via Gemini API) to provide:
1. **Normal Chatbot**: Speak with the AI assistant, which remembers conversational context.
2. **PDF Q&A (RAG)**: Upload one or more PDF files and ask questions directly related to their contents.
3. **Interactive Quiz Mode**: Generate a custom number of quiz questions based on the uploaded PDF. The app asks questions one-by-one, lets you answer, evaluates your response using the LLM, scores your progress, and reveals the correct answer with explanations.

---

## 🛠️ Setup Instructions

### 1. Prerequisites
Make sure you have **Python 3.9+** installed on your system.

### 2. Clone/Open the Project Directory
Navigate to this directory in your terminal:
```bash
cd C:\Users\vansh\.gemini\antigravity\scratch\langchain-pdf-chatbot
```

### 3. Create a Virtual Environment (Recommended)
Create and activate a virtual environment to keep dependencies isolated:
```bash
# Create the virtual environment
python -m venv venv

# Activate it (Windows PowerShell)
.\venv\Scripts\Activate.ps1

# Or (Windows Command Prompt)
.\venv\Scripts\activate.bat
```

### 4. Install Dependencies
Install all the required Python packages:
```bash
pip install -r requirements.txt
```

---

## 🚀 Running the Application

Start the Streamlit application:
```bash
streamlit run app.py
```
This will start a local server and open the app in your default web browser (usually at `http://localhost:8501`).

---

## 🔑 Obtaining a Free API Key
This app is designed to work with **Google Gemini 1.5 Flash**, which offers a fast, powerful, and free-to-use tier.
1. Visit [Google AI Studio](https://aistudio.google.com/).
2. Log in with your Google account.
3. Click on **Create API Key**.
4. Copy the API Key and paste it into the **Gemini API Key** field in the sidebar of the app.
