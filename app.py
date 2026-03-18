import streamlit as st
import os
import tempfile
from dotenv import load_dotenv
from uuid import uuid4

# LangChain imports
from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings,
)
from langchain_text_splitters import SpacyTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFLoader, UnstructuredFileLoader

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_classic.memory import ConversationBufferWindowMemory
from langchain_core.messages import AIMessage, HumanMessage
# ==============================
# 1️ Environment Setup
# ==============================
load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    st.error("Please set GOOGLE_API_KEY in your .env file")
    st.stop()

os.environ["GOOGLE_API_KEY"] = api_key

st.set_page_config(page_title="PDF AI Assistant", layout="wide")
st.title("📄 PDF AI Assistant")

# ==============================
# 2️ Session Management
# ==============================
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid4())

if "messages" not in st.session_state:
    st.session_state.messages = []

if "memory" not in st.session_state:
    st.session_state.memory = ConversationBufferWindowMemory(
        memory_key="chat_history",  
        k=6,                     
        return_messages=True         
    )

current_session = st.session_state.session_id

memory = st.session_state.memory
messages = st.session_state.messages

# ==============================
# 3️. Cached Vector Store
# ==============================
@st.cache_resource(show_spinner=False)
def get_vectorstore(uploaded_file):

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(uploaded_file.getvalue())
        temp_path = tmp_file.name

    try:
        loader = PyPDFLoader(temp_path)
        docs = loader.load()
        
        embeddings = GoogleGenerativeAIEmbeddings(
            model="gemini-embedding-001"
        )
        splitter = SpacyTextSplitter(chunk_size=1000, chunk_overlap=200)
        splits = splitter.split_documents(docs)

        vectorstore = FAISS.from_documents(
            documents=splits,
            embedding=embeddings
        )

        return vectorstore

    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

# ==============================
# 4️⃣ Sidebar
# ==============================
with st.sidebar:
    st.header("Session Controls")

    st.write(f"Session ID:")
    st.code(current_session)

    uploaded_file = st.file_uploader("Upload a PDF", type=None)

    if st.button("New Session"):
        st.session_state.session_id = str(uuid4())
        st.rerun()

    if st.button("Clear This Session"):
        st.session_state.chat_sessions[current_session] = []
        st.rerun()

# ==============================
# 5️⃣ Main Logic
# ==============================
if uploaded_file:

    with st.spinner("Processing document..."):
        vectorstore = get_vectorstore(uploaded_file)
        retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0.3,
    )

    # Format retrieved docs
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    # SHORT-TERM MEMORY WINDOW (last 6 messages)
    memory = ConversationBufferWindowMemory(
    memory_key="chat_history",  
    k=6,                     
    return_messages=True         
    )

    def format_chat_history(messages, window_size=6):
        messages =memory.chat_memory.messages
        recent_messages = messages[-window_size:]
        formatted = ""
        for msg in recent_messages:
            if isinstance(msg, HumanMessage):
                role = "User"
            elif isinstance(msg, AIMessage):
                role = "Assistant"
            else:
                role = "system"
            formatted += f"{role}: {msg['content']}\n"
        return formatted


    def get_chat_history(memory):
    # Returns the formatted chat history string for the prompt
        mem = memory.load_memory_variables({})
        return mem.get("chat_history", "")
    
    def is_confirmation(text):
        confirmation_words = [
"yes","yeah","yep","yup","ok","okay","sure","alright","right",
"correct","true","indeed","affirmative",
"yes please","yes, please","yes thank you","yes thanks",
"sure please","sure, please","okay please",
"that would be great","that would be helpful",
"please do","go ahead","go ahead please","please continue",
"absolutely","definitely","certainly","of course",
"exactly","perfect","sounds good","looks good","works for me",
"great","great idea","good idea",
"yeah sure","yeah why not","yep sure","yep go ahead",
"sure thing","why not","sounds great","sounds good to me",
"I think so","I agree",
"yes I would","yes I would like that","yes I would like an explanation",
"yes explain","yes please explain","please explain",
"can you explain","tell me more","more detail please"
]
        return any(word in text.lower() for word in confirmation_words)

    def get_previous_question(memory):
        for msg in reversed(memory.chat_memory.messages):
            if msg.type == "human":
                return msg.content
        return None

    # Prompt WITH memory
    prompt = ChatPromptTemplate.from_template("""
You are a helpful assistant.

Use the conversation history and the document context to answer.

If the answer is not found in the context, 
inform the user that the information is not available in the document but give them a related suggestion if possible and
and ask them whether they need explanations on the asked question. if the user says yes, then provide a detailed explanation based on your knowledge.

Conversation History:
{chat_history}

<context>
{context}
</context>

Current Question:
{question}
""")

    # PURE LCEL CHAIN WITH MEMORY
    qa_chain = (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough(),
            "chat_history": RunnableLambda(lambda _: get_chat_history(memory)),
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    # Display chat history
    for msg in messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # User input
    if user_query := st.chat_input("Ask a question about your PDF:"):

        messages.append({"role": "user", "content": user_query})
        memory.chat_memory.add_user_message(user_query)

        with st.chat_message("user"):
            st.markdown(user_query)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    
                    if is_confirmation(user_query):
                        prev_question = get_previous_question(memory)

                        prompt_explain =f""" 
The Previous question was not answerable based on the document context.
The user has asked for an explanation. Please provide a detailed explanation based on your knowledge about the question: {prev_question}"""
                        answer = llm.invoke(prompt_explain).content

                    else:
                        answer = qa_chain.invoke(user_query)
                    st.markdown(answer)

                    messages.append(
                        {"role": "assistant", "content": answer}
                    )
                    memory.chat_memory.add_ai_message(answer)

                except Exception as e:
                    st.error(f"Error: {e}")

else:
    st.info("👋 Please upload a PDF file in the sidebar to start chatting.")