
def generate_chat_title(llm, question):
    prompt = f"Generate a short 4 word title for this chat: {question}"
    try:
        return llm.invoke(prompt).content.strip()
    except:
        return question[:40]
