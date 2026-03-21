import streamlit as st
from st_copy_button import st_copy_button
import os
import tempfile
from dotenv import load_dotenv
from uuid import uuid4

# LangChain imports
from langchain_openai import (OpenAI, ChatOpenAI, OpenAIEmbeddings)

from langchain_text_splitters import SpacyTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFLoader, UnstructuredFileLoader

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_classic.memory import ConversationBufferWindowMemory
from langchain_core.messages import AIMessage, HumanMessage
from tomlkit import key
from Vectorstore import (get_vectorstore, get_chat_history, format_retrieved_docs,
is_confirmation, get_previous_question)
from automatic_retry import safe_llm_call
from export_to_pdf import export_chat_pdf
from generate_chat_title import generate_chat_title
import json

CHAT_FILE = "chat_store.json"

def load_chats():
    if os.path.exists(CHAT_FILE):
        with open(CHAT_FILE, "r") as f:
            return json.load(f)
    return {}

def save_chats(chats):
    with open(CHAT_FILE, "w") as f:
        json.dump(chats, f)

# ==============================
# 1️ Environment Setup
# ==============================
load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")
print("API kry: ", api_key)

st.set_page_config(page_title="PDF AI Assistant", layout="wide")
st.title("📄 PDF AI Assistant")

llm = ChatOpenAI(
    model="step-3.5-flash",
    temperature=3,
    api_key=api_key
)
# llm = OpenAI(
#     model_name="openrouter/auto",
#     openai_api_key= os.getenv("OPEN_API_KEY"), 
# )
# ==============================
# 2️ Session Management
# ==============================
if "chats" not in st.session_state:
    st.session_state.chats = load_chats()

if "current_chat" not in st.session_state:
    chat_id = str(uuid4())
    # st.session_state.chats = []
    st.session_state.current_chat = chat_id
if st.session_state.current_chat not in st.session_state.chats:
    st.session_state.chats[st.session_state.current_chat] = []

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid4())

# if "messages" not in st.session_state:
#     st.session_state.messages = []
if "active_branch" not in st.session_state:
    st.session_state.active_branch = []

if "memory" not in st.session_state:
    st.session_state.memory = ConversationBufferWindowMemory(
        memory_key="chat_history",  
        k=6,                     
        return_messages=True         
    )
def get_branch_messages():
    branch_ids = st.session_state.active_branch
    return [msg for msg in st.session_state.messages if msg["id"] in branch_ids]

current_session = st.session_state.session_id

memory = st.session_state.memory
current_chat = st.session_state.current_chat
messages = st.session_state.chats.get(current_chat, [])

# ==============================
# 3️. Cached Vector Store
# ==============================
@st.cache_resource(show_spinner=False)
def get_cached_vectorstore(uploaded_file):
    return get_vectorstore(uploaded_file)

# ==============================
# 4️ Sidebar
# ==============================
with st.sidebar:
    st.header("Session Controls")

    st.write(f"Session ID:")
    st.code(current_session)

    uploaded_file = st.file_uploader("Upload a PDF", type=None)

    # if st.button("New Session"):
    #     st.session_state.session_id = str(uuid4())
    #     st.rerun()
    st.sidebar.subheader("Search Chat")

    search_query = st.sidebar.text_input("Search messages")
    embeddings = OpenAIEmbeddings(
            model="text-embedding-3-small")
    if search_query:

        query_vec = embeddings.embed_query(search_query)

        for msg in messages:
            for v in msg["versions"]:

                msg_vec = embeddings.embed_query(v["question"])

                score = sum(a*b for a,b in zip(query_vec,msg_vec))

                if score > 0.75:
                    st.sidebar.write("🔎", v["question"])
    # Export Chat to pdf
    if st.sidebar.button("📄 Export Chat to PDF"):

        pdf_file = export_chat_pdf(messages)

        with open(pdf_file, "rb") as f:
            st.sidebar.download_button(
                label="Download PDF",
                data=f,
                file_name="chat_history.pdf",
                mime="application/pdf"
            )

    
    if st.sidebar.button("➕ New Chat"):

        chat_id = str(uuid4())

        st.session_state.chats[chat_id] = []
        st.session_state.current_chat = chat_id

        # reset memory
        st.session_state.memory.clear()

        # reset edit UI
        if "edit_index" in st.session_state:
            del st.session_state.edit_index
        st.session_state.active_branch = []
        st.rerun()

    if st.button("Clear This Chat"):
        st.session_state.chats[st.session_state.current_chat] = []
        save_chats(st.session_state.chats)
        st.session_state.memory.clear()
        st.session_state.active_branch = []
        st.rerun()

    st.sidebar.title("Your Chats")
    for chat_id, chat_messages in st.session_state.chats.items():
        if chat_messages and "title" in chat_messages[0]:
            title = chat_messages[0]["title"]

        elif chat_messages and chat_messages[0]["versions"]:
            first_q = chat_messages[0]["versions"][0]["question"]
            title = generate_chat_title(llm, first_q)
            chat_messages[0]["title"] = title
            save_chats(st.session_state.chats)

        else:
            title = "New Chat"


        with st.sidebar.expander(f"💬 {title}", expanded=False):

            if st.button("Open", key = f"open_{chat_id}"):
                st.session_state.current_chat =chat_id
                st.rerun()
            
            if st.button("Delete", key=f"delete_{chat_id}"):

                del st.session_state.chats[chat_id]
                save_chats(st.session_state.chats)
                
                if not st.session_state.chats:
                    new_id = str(uuid4())
                    st.session_state.chats[new_id] = []
                    st.session_state.current_chat = new_id
                else:
                    st.session_state.current_chat = list(st.session_state.chats.keys())[0]

                st.rerun()


        

# ==============================
# 5️ Main Logic
# ==============================
if uploaded_file:

    with st.spinner("Processing document..."):
        vectorstore = get_cached_vectorstore(uploaded_file)
        retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

    # llm 
    # = ChatGoogleGenerativeAI(
    #     model="gemini-2.5-flash",
    #     temperature=0.3,
    # )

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
            "context": retriever |format_retrieved_docs,
            "question": RunnablePassthrough(),
            "chat_history": RunnableLambda(lambda _: get_chat_history(memory)),
        }
        | prompt
        | llm
        | StrOutputParser()
    )


    # Display chat history
    # branch_messages = get_branch_messages()

    # Prevent rendering old UI when chat is empty
    # if not messages:
    #     st.markdown("### 👋 New Chat")
    #     st.write("Ask a question about your PDF.")

    # else:
    #     if len(messages) > 0:
    for i, msg in enumerate(messages):

        if "versions" not in msg:
            msg["versions"] = []
            msg["active_version"] = 0

        if not msg["versions"]:
            continue

        active = msg["active_version"]
        version = msg["versions"][active]
        total = len(msg["versions"])

        with st.chat_message("user"):

            if "edit_index" in st.session_state and st.session_state.edit_index == i:

                edited = st.text_input(
                    "Edit question",
                    value=version["question"],
                    key=f"edit_box_{i}"
                )

                if st.button("update", key=f"update_{i}"):

                    with st.spinner("Updating..."):

                        answer = qa_chain.invoke(edited)

                        msg["versions"].append({
                            "question": edited,
                            "answer": answer
                        })

                        msg["active_version"] = len(msg["versions"]) - 1

                        del st.session_state.edit_index

                        st.rerun()

            else:
                st.markdown(version["question"])

            col1, col2, col3, col4, col5 = st.columns(5)

            with col1:
                st_copy_button(
                    text=version["question"],
                    before_copy_label="📋",
                    after_copy_label="✅",
                    key=f"copy_{i}"
                )

            with col2:
                if st.button("<", key=f"prev_{i}") and active > 0:
                    msg["active_version"] -= 1
                    st.rerun()

            with col3:
                st.write(f"Version {active+1}/{total}")

            with col4:
                if st.button(">", key=f"next_{i}") and active < total-1:
                    msg["active_version"] += 1
                    st.rerun()

            with col5:
                if st.button("✏️", key=f"edit_{i}"):
                    st.session_state.edit_index = i
                    st.rerun()

        with st.chat_message("assistant"):
            st.markdown(version["answer"])


    # User input
    if user_query := st.chat_input("Ask a question about your PDF:"):
        user_message = {
            "id": str(uuid4()),
            "versions": [],
            "active_version": 0
        }


        memory.chat_memory.add_user_message(user_query)

        with st.chat_message("user"):
            st.markdown(user_query)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    answer = None
                    if is_confirmation(user_query):
                        prev_question = get_previous_question(memory)

                        prompt_explain =f""" 
                                    Explain the following question in detail using your knowledge {prev_question}"""
                        # answer = safe_llm_call(llm.invoke, prompt_explain).content
                        answer = llm.invoke(prompt_explain).content

                    else:
                        docs = retriever.invoke(user_query)
                        if len(docs) == 0:
                            answer = llm.invoke(f' Answer using your general knowledge:\{user_query}').content
                            
                        else:
                            answer = qa_chain.invoke(user_query)
                    if answer is None:
                        answer = "Sorry, something went wrong while generating the response"

                    user_message["versions"].append({
                        "question": user_query, 
                        "answer": answer})
                    
                    st.session_state.chats[st.session_state.current_chat].append(user_message)
                    save_chats(st.session_state.chats)

                    memory.chat_memory.add_ai_message(answer)
                    st.markdown(answer)
                    st.rerun()

                except Exception as e:
                    st.error(f"Error: {e}")

else:
    st.info("👋 Please upload a PDF file in the sidebar to start chatting.")