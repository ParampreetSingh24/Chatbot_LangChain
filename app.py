import streamlit as st

st.set_page_config(
    page_title="Antigravity AI Chat & Quiz Studio",
    page_icon="ðŸŒŒ",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&display=swap');
html, body, [data-testid="stAppViewContainer"], .main {
    font-family: 'Outfit', sans-serif;
    background-color: #0d1117;
    color: #f0f6fc;
}
.gradient-text {
    font-weight: 800;
    background: linear-gradient(135deg, #a855f7 0%, #6366f1 50%, #3b82f6 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-size: 2.8rem;
    margin-bottom: 0.2rem;
}
.gradient-subtext {
    color: #8b949e;
    font-size: 1.1rem;
    margin-bottom: 2rem;
}
[data-testid="stSidebar"] {
    background-color: #161b22;
    border-right: 1px solid #30363d;
}
</style>
""", unsafe_allow_html=True)

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

with st.sidebar:
    st.markdown('### âš™ï¸ Control Center')
    api_key = st.text_input("Google Gemini API Key", type="password")

st.markdown('<div class="gradient-text">ðŸŒŒ Antigravity AI</div>', unsafe_allow_html=True)
st.markdown('<div class="gradient-subtext">Chat with your documents, learn with custom quizzes.</div>', unsafe_allow_html=True)
from pypdf import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenAIEmbeddings

def extract_text_from_pdfs(pdf_files):
    text = ""
    for pdf_file in pdf_files:
        pdf_reader = PdfReader(pdf_file)
        for page in pdf_reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    return text

def process_pdf_text_to_chunks(text, api_key):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_text(text)
    embeddings = GoogleGenAIEmbeddings(model="models/embedding-001", google_api_key=api_key)
    return FAISS.from_texts(chunks, embeddings)
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage

if "pdf_processed" not in st.session_state:
    st.session_state.pdf_processed = False
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

# Sidebar file uploader mock
with st.sidebar:
    uploaded_files = st.file_uploader("Upload PDFs", type=["pdf"], accept_multiple_files=True)
# Quiz layout structures
if "quiz_questions" not in st.session_state:
    st.session_state.quiz_questions = []
if "quiz_index" not in st.session_state:
    st.session_state.quiz_index = 0
if "quiz_score" not in st.session_state:
    st.session_state.quiz_score = 0
if "quiz_submitted" not in st.session_state:
    st.session_state.quiz_submitted = False
if "quiz_finished" not in st.session_state:
    st.session_state.quiz_finished = False

app_mode = "ðŸ’¬ Conversational Chat" # default
# Added helper parser
def clean_and_parse_json(response_text):
    text = response_text.strip()
    if text.startswith("`json"):
        text = text[7:]
    if text.endswith("`"):
        text = text[:-3]
    return json.loads(text.strip())