import streamlit as st
import json
import random
from pypdf import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenAIEmbeddings, ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage

# Page Config
st.set_page_config(
    page_title="Antigravity AI Chat & Quiz Studio",
    page_icon="🌌",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling (Glassmorphism & Gradient Theme)
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&display=swap');

/* Apply modern font to app */
html, body, [data-testid="stAppViewContainer"], .main {
    font-family: 'Outfit', sans-serif;
    background-color: #0d1117;
    color: #f0f6fc;
}

/* Beautiful custom heading gradients */
.gradient-text {
    font-weight: 800;
    background: linear-gradient(135deg, #a855f7 0%, #6366f1 50%, #3b82f6 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-size: 2.8rem;
    margin-bottom: 0.2rem;
    letter-spacing: -1px;
}

.gradient-subtext {
    color: #8b949e;
    font-size: 1.1rem;
    margin-bottom: 2rem;
    font-weight: 300;
}

/* Sidebar Styling */
[data-testid="stSidebar"] {
    background-color: #161b22;
    border-right: 1px solid #30363d;
}

.sidebar-title {
    font-size: 1.3rem;
    font-weight: 700;
    color: #58a6ff;
    margin-bottom: 1rem;
}

/* Card Styling for Quiz and Info */
.glass-card {
    background: rgba(22, 27, 34, 0.6);
    border: 1px solid #30363d;
    border-radius: 12px;
    padding: 1.5rem;
    margin-bottom: 1.5rem;
    box-shadow: 0 4px 20px rgba(0, 0, 0, 0.15);
}

.question-text {
    font-size: 1.25rem;
    font-weight: 600;
    color: #f0f6fc;
    margin-bottom: 1rem;
    padding-left: 0.5rem;
    border-left: 4px solid #8f57fd;
}

/* Feedback Styling */
.correct-card {
    background: rgba(46, 160, 67, 0.15);
    border: 1px solid #2ea043;
    border-radius: 10px;
    padding: 1rem;
    margin-top: 1rem;
    color: #56d364;
}

.incorrect-card {
    background: rgba(248, 81, 73, 0.15);
    border: 1px solid #f85149;
    border-radius: 10px;
    padding: 1rem;
    margin-top: 1rem;
    color: #ff7b72;
}

/* Buttons styling override */
div.stButton > button {
    background: linear-gradient(135deg, #8f57fd 0%, #6366f1 100%) !important;
    color: white !important;
    font-weight: 600 !important;
    border-radius: 8px !important;
    border: none !important;
    padding: 0.6rem 1.8rem !important;
    transition: all 0.2s ease-in-out !important;
}

div.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 5px 15px rgba(143, 87, 253, 0.4) !important;
}

/* Scrollbar customization */
::-webkit-scrollbar {
    width: 8px;
    height: 8px;
}
::-webkit-scrollbar-track {
    background: #0d1117;
}
::-webkit-scrollbar-thumb {
    background: #30363d;
    border-radius: 4px;
}
::-webkit-scrollbar-thumb:hover {
    background: #8b949e;
}
</style>
""", unsafe_allow_html=True)

# Helper function to extract text from PDFs
def extract_text_from_pdfs(pdf_files):
    text = ""
    for pdf_file in pdf_files:
        pdf_reader = PdfReader(pdf_file)
        for page in pdf_reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    return text

# Helper function to process PDF text into vector store
def process_pdf_text_to_chunks(text, api_key):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_text(text)
    
    embeddings = GoogleGenAIEmbeddings(model="models/embedding-001", google_api_key=api_key)
    vector_store = FAISS.from_texts(chunks, embeddings)
    return vector_store

# Helper to safely clean and parse JSON from Gemini's response
def clean_and_parse_json(response_text):
    text = response_text.strip()
    if text.startswith("```json"):
        text = text[7:]
    if text.startswith("```"):
        text = text[3:]
    if text.endswith("```"):
        text = text[:-3]
    text = text.strip()
    return json.loads(text)

# Initialize Session States
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "pdf_text" not in st.session_state:
    st.session_state.pdf_text = ""
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "pdf_processed" not in st.session_state:
    st.session_state.pdf_processed = False
if "current_files_hash" not in st.session_state:
    st.session_state.current_files_hash = ""

# Quiz state variables
if "quiz_questions" not in st.session_state:
    st.session_state.quiz_questions = []
if "quiz_index" not in st.session_state:
    st.session_state.quiz_index = 0
if "quiz_score" not in st.session_state:
    st.session_state.quiz_score = 0
if "quiz_submitted" not in st.session_state:
    st.session_state.quiz_submitted = False
if "quiz_feedback" not in st.session_state:
    st.session_state.quiz_feedback = None
if "quiz_finished" not in st.session_state:
    st.session_state.quiz_finished = False
if "quiz_running" not in st.session_state:
    st.session_state.quiz_running = False

# Sidebar
with st.sidebar:
    st.markdown('<div class="sidebar-title">⚙️ Control Center</div>', unsafe_allow_html=True)
    
    # API Key input
    api_key = st.text_input(
        "Google Gemini API Key",
        type="password",
        placeholder="Paste your API key here...",
        help="Get your key from Google AI Studio: https://aistudio.google.com/"
    )
    
    st.markdown("---")
    
    # PDF uploader
    uploaded_files = st.file_uploader(
        "📄 Upload PDF Documents",
        type=["pdf"],
        accept_multiple_files=True,
        help="Upload files to enable document chat & interactive quiz modes."
    )
    
    # File processing logic
    if uploaded_files and api_key:
        # Simple hash calculation based on names & sizes to detect changes
        files_hash = str(sum(len(f.getvalue()) for f in uploaded_files)) + str(len(uploaded_files))
        
        if files_hash != st.session_state.current_files_hash:
            with st.spinner("Processing PDF documents..."):
                try:
                    pdf_text = extract_text_from_pdfs(uploaded_files)
                    if not pdf_text.strip():
                        raise ValueError("The uploaded PDF(s) do not contain extractable text. Please ensure they are text-based and not scanned images.")
                    st.session_state.pdf_text = pdf_text
                    
                    vector_store = process_pdf_text_to_chunks(pdf_text, api_key)
                    st.session_state.vector_store = vector_store
                    
                    st.session_state.pdf_processed = True
                    st.session_state.current_files_hash = files_hash
                    st.success("PDFs uploaded and processed successfully!")
                except Exception as e:
                    st.error(f"Error processing files: {str(e)}")
    elif not api_key:
        st.warning("🔑 Please enter a Gemini API Key to enable upload & model functions.")
        st.session_state.pdf_processed = False
        st.session_state.vector_store = None
        st.session_state.pdf_text = ""
        st.session_state.current_files_hash = ""

    st.markdown("---")
    
    # Mode selection
    app_mode = st.radio(
        "🎯 Select Mode",
        ["💬 Conversational Chat", "📝 Interactive Quiz Mode"],
        index=0
    )
    
    if app_mode == "📝 Interactive Quiz Mode":
        st.markdown("### Quiz Settings")
        num_questions = st.slider("Number of Questions", min_value=1, max_value=10, value=3)
        
        if not st.session_state.pdf_processed:
            st.info("Upload a PDF to generate a quiz!")
        else:
            if st.button("🚀 Generate New Quiz"):
                with st.spinner("Generating quiz from document contents..."):
                    try:
                        # Define generator prompt
                        llm = ChatGoogleGenerativeAI(
                            model="gemini-1.5-flash",
                            google_api_key=api_key,
                            temperature=0.7
                        )
                        
                        # Limit text size to prevent excessive input sizes
                        truncated_text = st.session_state.pdf_text[:100000]
                        
                        prompt = f"""You are an educational grader. Your job is to create a quiz based on the provided document.
                        Generate exactly {num_questions} quiz questions. Each question should test understanding of key facts, definitions, or themes.
                        
                        Provide your output as a raw JSON array matching this format (no markdown blocks, no prefix/suffix like ```json):
                        [
                          {{
                            "question": "A clear, concise question?",
                            "correct_answer": "A clear statement of the correct reference answer or key facts expected."
                          }}
                        ]
                        
                        DOCUMENT CONTENT:
                        {truncated_text}
                        """
                        
                        response_obj = llm.invoke(prompt)
                        response = response_obj.content
                        questions = clean_and_parse_json(response)
                        
                        # Reset quiz states
                        st.session_state.quiz_questions = questions
                        st.session_state.quiz_index = 0
                        st.session_state.quiz_score = 0
                        st.session_state.quiz_submitted = False
                        st.session_state.quiz_feedback = None
                        st.session_state.quiz_finished = False
                        st.session_state.quiz_running = True
                        st.rerun()
                        
                    except Exception as e:
                        st.error(f"Failed to generate quiz: {str(e)}")

# Header
st.markdown('<div class="gradient-text">🌌 Antigravity AI</div>', unsafe_allow_html=True)
st.markdown('<div class="gradient-subtext">Chat with your documents, learn with custom quizzes.</div>', unsafe_allow_html=True)

# Main Section - Chat Mode
if app_mode == "💬 Conversational Chat":
    st.markdown("### 💬 Chat Room")
    
    # Check if we have processed documents
    if st.session_state.pdf_processed:
        st.info("📚 **Document context active.** The chatbot will retrieve answers directly from your uploaded PDF files where applicable.")
    else:
        st.info("💡 **Normal Chat active.** Standard chatbot. Upload a PDF in the sidebar to ask questions about your documents.")
        
    # Render chat history
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.write(message["content"])
            
    # Process user query
    if user_query := st.chat_input("Message Antigravity AI..."):
        if not api_key:
            st.error("🔑 API Key is required to chat. Please enter it in the sidebar.")
        else:
            # Display user message
            with st.chat_message("user"):
                st.write(user_query)
            st.session_state.chat_history.append({"role": "user", "content": user_query})
            
            with st.spinner("Thinking..."):
                try:
                    # Get RAG context if applicable
                    context = ""
                    if st.session_state.pdf_processed and st.session_state.vector_store:
                        docs = st.session_state.vector_store.similarity_search(user_query, k=4)
                        context = "\n\n".join([doc.page_content for doc in docs])
                    
                    # Create custom prompt with chat history
                    history_context = ""
                    for msg in st.session_state.chat_history[-6:-1]:  # Last 5 messages before current query
                        history_context += f"{msg['role'].capitalize()}: {msg['content']}\n"
                    
                    llm = ChatGoogleGenerativeAI(
                        model="gemini-1.5-flash",
                        google_api_key=api_key,
                        temperature=0.7
                    )
                    
                    system_instructions = "You are a helpful, professional, and friendly AI assistant. "
                    if context:
                        system_instructions += (
                            "Use the following retrieved context from the uploaded PDF document(s) to answer the user's question. "
                            "If the question cannot be answered using the context, use your general knowledge, but clearly state that the information was not found in the documents."
                        )
                    else:
                        system_instructions += "Provide a helpful, precise answer to the user's conversational query."
                    
                    messages = [
                        SystemMessage(content=system_instructions),
                        SystemMessage(content=f"DOCUMENT CONTEXT:\n{context}" if context else "No document uploaded."),
                        SystemMessage(content=f"RECENT CONTEXT:\n{history_context}" if history_context else ""),
                        HumanMessage(content=user_query)
                    ]
                    
                    response = llm.invoke(messages)
                    response_content = response.content
                    
                    # Display assistant response
                    with st.chat_message("assistant"):
                        st.write(response_content)
                    st.session_state.chat_history.append({"role": "assistant", "content": response_content})
                    st.rerun()
                except Exception as e:
                    st.error(f"Error generating response: {str(e)}")

# Main Section - Quiz Mode
elif app_mode == "📝 Interactive Quiz Mode":
    st.markdown("### 📝 Interactive Document Quiz")
    
    if not st.session_state.pdf_processed:
        st.markdown("""
        <div class="glass-card">
            <h4>No PDF Document Loaded</h4>
            <p style="color: #8b949e;">Please upload at least one PDF file in the sidebar and configure your API key to generate a custom quiz.</p>
        </div>
        """, unsafe_allow_html=True)
    elif not st.session_state.quiz_running:
        st.markdown("""
        <div class="glass-card">
            <h4>Ready to test your knowledge?</h4>
            <p style="color: #8b949e;">To start a quiz:</p>
            <ol style="color: #c9d1d9;">
                <li>Choose the number of questions in the sidebar.</li>
                <li>Click <strong>🚀 Generate New Quiz</strong>.</li>
            </ol>
            <p style="color: #8b949e; font-size: 0.95rem;">The AI will read the PDF contents and formulate custom questions for you.</p>
        </div>
        """, unsafe_allow_html=True)
    elif st.session_state.quiz_finished:
        # Display Final Score Card
        questions_count = len(st.session_state.quiz_questions)
        pct = int((st.session_state.quiz_score / questions_count) * 100) if questions_count > 0 else 0
        
        st.markdown(f"""
        <div class="glass-card" style="text-align: center;">
            <h2 style="color: #8f57fd;">🎉 Quiz Completed!</h2>
            <div style="font-size: 4rem; font-weight: 800; margin: 1rem 0; color: #58a6ff;">
                {st.session_state.quiz_score} / {questions_count}
            </div>
            <p style="font-size: 1.2rem; color: #c9d1d9;">Score: <strong>{pct}%</strong></p>
        </div>
        """, unsafe_allow_html=True)
        
        # Show Detailed Review
        st.markdown("### 🔍 Detailed Review")
        for i, item in enumerate(st.session_state.quiz_history):
            correct_class = "correct-card" if item["is_correct"] else "incorrect-card"
            icon = "✅" if item["is_correct"] else "❌"
            
            st.markdown(f"""
            <div class="glass-card">
                <div style="font-weight: 600; margin-bottom: 0.5rem;">Q{i+1}: {item['question']}</div>
                <div style="margin-bottom: 0.5rem; color: #8b949e;">Your Answer: <span style="color: #f0f6fc;">"{item['user_answer']}"</span></div>
                <div class="{correct_class}">
                    <strong>{icon} Grading Feedback:</strong><br>{item['feedback']}
                </div>
            </div>
            """, unsafe_allow_html=True)
            
        if st.button("🔄 Try Again"):
            st.session_state.quiz_running = False
            st.session_state.quiz_finished = False
            st.rerun()
            
    else:
        # Quiz in progress
        current_idx = st.session_state.quiz_index
        total_questions = len(st.session_state.quiz_questions)
        current_q = st.session_state.quiz_questions[current_idx]
        
        # Progress Bar
        st.progress((current_idx) / total_questions)
        st.markdown(f"<span style='color: #8b949e;'>Question {current_idx + 1} of {total_questions}</span>", unsafe_allow_html=True)
        
        st.markdown(f"""
        <div class="glass-card">
            <div class="question-text">{current_q['question']}</div>
        </div>
        """, unsafe_allow_html=True)
        
        # Answer form using key indexed to the current question index to clear value automatically on change
        with st.form(key=f"quiz_form_{current_idx}"):
            user_answer = st.text_area("Your Answer:", placeholder="Type your answer here...", height=100)
            submit_button = st.form_submit_button(label="Submit Answer")
            
        if submit_button and not st.session_state.quiz_submitted:
            if not user_answer.strip():
                st.warning("⚠️ Please write an answer before submitting.")
            else:
                with st.spinner("Grading your answer..."):
                    try:
                        # Setup evaluation call
                        llm = ChatGoogleGenerativeAI(
                            model="gemini-1.5-flash",
                            google_api_key=api_key,
                            temperature=0.0
                        )
                        
                        eval_prompt = f"""You are an educational grader. Evaluate the user's answer to the given question based on the correct reference answer.
                        Be fair but accurate: if the user's answer captures the main point correctly (even with different wording), mark it correct.
                        
                        Question: {current_q['question']}
                        Correct Reference Answer: {current_q['correct_answer']}
                        User's Answer: {user_answer}
                        
                        Provide your grading in raw JSON format (no markdown blocks or prefixes):
                        {{
                          "is_correct": true or false,
                          "score": 0 to 100,
                          "feedback": "A concise explanation comparing the user's answer with the correct answer, highlighting strengths/weaknesses and clearly stating the complete correct answer."
                        }}
                        """
                        
                        response_obj = llm.invoke(eval_prompt)
                        response = response_obj.content
                        eval_res = clean_and_parse_json(response)
                        
                        # Store feedback and update states
                        st.session_state.quiz_feedback = eval_res
                        st.session_state.quiz_submitted = True
                        
                        if eval_res.get("is_correct", False):
                            st.session_state.quiz_score += 1
                            
                        # Save to history
                        st.session_state.quiz_history.append({
                            "question": current_q['question'],
                            "user_answer": user_answer,
                            "is_correct": eval_res.get("is_correct", False),
                            "feedback": eval_res.get("feedback", "No feedback provided."),
                            "correct_answer": current_q['correct_answer']
                        })
                        st.rerun()
                        
                    except Exception as e:
                        st.error(f"Grading error: {str(e)}")
                        
        # If answer is submitted, display result & show next question button
        if st.session_state.quiz_submitted and st.session_state.quiz_feedback:
            feedback = st.session_state.quiz_feedback
            is_correct = feedback.get("is_correct", False)
            
            if is_correct:
                st.markdown(f"""
                <div class="correct-card">
                    <strong>✅ Correct! (Score: {feedback.get('score', 100)}/100)</strong><br>{feedback.get('feedback')}
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="incorrect-card">
                    <strong>❌ Incorrect (Score: {feedback.get('score', 0)}/100)</strong><br>{feedback.get('feedback')}
                </div>
                """, unsafe_allow_html=True)
                
            # Next button (outside form)
            button_label = "Finish Quiz" if current_idx + 1 == total_questions else "Next Question ➡️"
            if st.button(button_label):
                if current_idx + 1 == total_questions:
                    st.session_state.quiz_finished = True
                else:
                    st.session_state.quiz_index += 1
                    st.session_state.quiz_submitted = False
                    st.session_state.quiz_feedback = None
                st.rerun()
