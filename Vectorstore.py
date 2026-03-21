import os
import tempfile
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import SpacyTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.messages import AIMessage, HumanMessage
from langchain_classic.memory import ConversationBufferWindowMemory

# 3. Cached Vector Store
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

    # Format retrieved docs
def format_retrieved_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

memory = ConversationBufferWindowMemory(memory_key="chat_history", k=6, return_messages=True)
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


