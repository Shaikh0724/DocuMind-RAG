import streamlit as st
import os
from dotenv import load_dotenv
from pypdf import PdfReader

try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:
    from langchain.text_splitter import RecursiveCharacterTextSplitter

from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS

# --- CONFIG ---
st.set_page_config(
    page_title="DocuMind AI",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)
load_dotenv()

# --- ENHANCED CSS STYLING ---
st.markdown("""
<style>
    /* Main Background */
    .stApp {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    }
    
    /* Sidebar Styling */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1e3c72 0%, #2a5298 100%);
    }
    
    [data-testid="stSidebar"] * {
        color: white !important;
    }
    
    /* Main Container */
    .main-container {
        background: white;
        border-radius: 20px;
        padding: 30px;
        box-shadow: 0 10px 40px rgba(0,0,0,0.2);
        margin: 20px auto;
    }
    
    /* Title Styling */
    .title-container {
        text-align: center;
        padding: 20px;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 15px;
        margin-bottom: 30px;
        box-shadow: 0 5px 15px rgba(0,0,0,0.2);
    }
    
    .main-title {
        color: white;
        font-size: 3em;
        font-weight: bold;
        margin: 0;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
    }
    
    .subtitle {
        color: #e0e0e0;
        font-size: 1.2em;
        margin-top: 10px;
    }
    
    /* Upload Section */
    .upload-section {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        padding: 30px;
        border-radius: 15px;
        margin: 20px 0;
        box-shadow: 0 5px 15px rgba(0,0,0,0.1);
    }
    
    /* Chat Messages */
    .stChatMessage {
        border-radius: 15px;
        padding: 15px;
        margin-bottom: 15px;
        box-shadow: 0 3px 10px rgba(0,0,0,0.1);
    }
    
    /* User Message */
    [data-testid="stChatMessageContent"] {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border-radius: 15px;
        padding: 15px;
    }
    
    /* Buttons */
    .stButton>button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 10px 30px;
        font-weight: bold;
        transition: all 0.3s;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 12px rgba(0,0,0,0.2);
    }
    
    /* Success/Warning Messages */
    .stSuccess, .stWarning, .stError {
        border-radius: 10px;
        padding: 15px;
        font-weight: 500;
    }
    
    /* File Uploader */
    [data-testid="stFileUploader"] {
        background: white;
        border-radius: 10px;
        padding: 20px;
    }
    
    /* Chat Input */
    .stChatInput {
        border-radius: 25px;
    }
    
    /* Spinner */
    .stSpinner > div {
        border-top-color: #667eea !important;
    }
    
    /* Info Box */
    .info-box {
        background: linear-gradient(135deg, #84fab0 0%, #8fd3f4 100%);
        padding: 20px;
        border-radius: 15px;
        margin: 20px 0;
        color: #2c3e50;
        font-weight: 500;
        box-shadow: 0 5px 15px rgba(0,0,0,0.1);
    }
</style>
""", unsafe_allow_html=True)

# --- SIDEBAR ---
with st.sidebar:
    st.markdown("### 🔑 API Configuration")
    
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        api_key = st.text_input("🔐 Enter OpenAI API Key", type="password", help="Your API key is required to process documents")
        if api_key:
            os.environ["OPENAI_API_KEY"] = api_key
    else:
        st.success("✅ API Key Active")
    
    st.markdown("---")
    st.markdown("### 📊 Chat Controls")
    
    if st.button("🔄 Reset Conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    
    if st.button("🗑️ Clear Document", use_container_width=True):
        st.session_state.vector_store = None
        st.session_state.messages = []
        st.rerun()
    
    st.markdown("---")
    st.markdown("### ℹ️ How to Use")
    st.markdown("""
    1. Enter your OpenAI API key
    2. Upload a PDF document
    3. Click 'Process Document'
    4. Ask questions about your document
    """)
    
    st.markdown("---")
    st.markdown("### 📈 Stats")
    if "messages" in st.session_state:
        st.metric("Messages", len(st.session_state.messages))
    if "vector_store" in st.session_state and st.session_state.vector_store:
        st.success("📄 Document Loaded")
    else:
        st.info("📄 No Document")

# --- STATE INITIALIZATION ---
if "messages" not in st.session_state:
    st.session_state.messages = []
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

# --- MAIN APP ---
st.markdown("""
<div class="title-container">
    <h1 class="main-title">🤖 DocuMind AI</h1>
    <p class="subtitle">Your Intelligent Document Assistant</p>
</div>
""", unsafe_allow_html=True)

# Info Box
st.markdown("""
<div class="info-box">
    <strong>💡 Welcome to DocuMind AI!</strong><br>
    Upload any PDF document and start asking questions. Our AI will analyze your document and provide accurate answers based on the content.
</div>
""", unsafe_allow_html=True)

# --- FILE UPLOAD SECTION ---
col1, col2 = st.columns([2, 1])

with col1:
    pdf_file = st.file_uploader("📁 Upload Your PDF Document", type="pdf", help="Select a PDF file to analyze")

with col2:
    st.markdown("<br>", unsafe_allow_html=True)
    process_button = st.button("⚡ Process Document", use_container_width=True, type="primary")

if pdf_file and process_button:
    if not api_key:
        st.error("❌ Please enter your OpenAI API key in the sidebar first!")
    else:
        with st.spinner("🔄 Processing your document... Please wait..."):
            try:
                # PDF Reading
                pdf_reader = PdfReader(pdf_file)
                text = ""
                for page in pdf_reader.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text
                
                if not text.strip():
                    st.error("❌ Could not extract text from PDF. The file might be empty or image-based.")
                else:
                    # Text Splitting
                    splitter = RecursiveCharacterTextSplitter(
                        chunk_size=1000,
                        chunk_overlap=200,
                        length_function=len
                    )
                    chunks = splitter.split_text(text)
                    
                    # Vector Store Creation
                    embeddings = OpenAIEmbeddings()
                    vector_store = FAISS.from_texts(chunks, embeddings)
                    
                    st.session_state.vector_store = vector_store
                    
                    st.success(f"✅ Document processed successfully! {len(chunks)} text chunks created.")
                    st.balloons()
                    
            except Exception as e:
                st.error(f"❌ Error processing document: {str(e)}")

# --- CHAT SECTION ---
st.markdown("---")
st.markdown("### 💬 Chat with Your Document")

# Display Chat History
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# Chat Input
user_input = st.chat_input("💭 Ask me anything about your document...")

if user_input:
    if not st.session_state.vector_store:
        st.warning("⚠️ Please upload and process a PDF document first!")
    else:
        # Display User Message
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.write(user_input)

        # Generate Response
        with st.chat_message("assistant"):
            with st.spinner("🤔 Thinking..."):
                try:
                    # Similarity Search
                    docs = st.session_state.vector_store.similarity_search(user_input, k=4)
                    
                    # Prepare Context
                    context_text = "\n\n".join([doc.page_content for doc in docs])
                    
                    # LLM Call
                    llm = ChatOpenAI(model_name="gpt-3.5-turbo", temperature=0.3)
                    
                    system_prompt = f"""You are DocuMind AI, a helpful and intelligent document assistant. 
                    Use the following context from the uploaded document to answer the user's question accurately.
                    
                    If the answer is not in the context, politely say that you cannot find that information in the document.
                    Be concise but informative. Format your answers clearly.
                    
                    Context from Document:
                    {context_text}
                    """
                    
                    messages = [
                        ("system", system_prompt),
                        ("human", user_input),
                    ]
                    
                    ai_msg = llm.invoke(messages)
                    response = ai_msg.content
                    
                    st.write(response)
                    
                    # Save Assistant Message
                    st.session_state.messages.append({"role": "assistant", "content": response})
                    
                except Exception as e:
                    error_msg = f"❌ Error generating response: {str(e)}"
                    st.error(error_msg)
                    st.session_state.messages.append({"role": "assistant", "content": error_msg})

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: white; padding: 20px;">
    <p>Made with ❤️ using Streamlit & OpenAI | <strong>DocuMind AI v2.0</strong></p>
</div>
""", unsafe_allow_html=True)