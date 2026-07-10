import streamlit as st

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_ollama import ChatOllama

# --------------------------------------------------
# Page Configuration
# --------------------------------------------------
st.set_page_config(
    page_title="Food Paradise AI Assistant",
    page_icon="🍽️",
    layout="centered"
)

# --------------------------------------------------
# Title
# --------------------------------------------------
st.title("🍽️ Food Paradise AI Assistant")

st.markdown("""
Welcome to **Food Paradise**!

I'm your AI restaurant assistant powered by **Retrieval-Augmented Generation (RAG)** and **Llama 3.2**.

You can ask me about:

- 🍕 Menu
- 🚚 Delivery
- 💳 Payment Methods
- 🕒 Opening Hours
- 📍 Restaurant Information
- ❓ Frequently Asked Questions
- 🎁 Offers & Discounts
""")

# --------------------------------------------------
# Load Resources
# --------------------------------------------------
@st.cache_resource
def load_resources():

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vector_db = FAISS.load_local(
        "vector_db",
        embeddings,
        allow_dangerous_deserialization=True
    )

    llm = ChatOllama(
        model="llama3.2"
    )

    return vector_db, llm


vector_db, llm = load_resources()

# --------------------------------------------------
# Initialize Chat History
# --------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

# --------------------------------------------------
# Sidebar
# --------------------------------------------------
with st.sidebar:

    st.title("🍽️ Food Paradise")

    st.markdown("### AI Restaurant Assistant")

    st.divider()

    st.markdown("### 🤖 Model")
    st.write("Llama 3.2")

    st.markdown("### 📚 Knowledge Base")
    st.write("• Restaurant Information")
    st.write("• Menu")
    st.write("• Delivery")
    st.write("• FAQs")
    st.write("• Offers")

    st.divider()

    st.markdown("### ✨ Features")
    st.write("✅ RAG")
    st.write("✅ Semantic Search")
    st.write("✅ FAISS")
    st.write("✅ Conversation History")

    st.divider()

    if st.button("🗑 Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()

    st.caption("Built with ❤️")
    st.caption("LangChain + FAISS + Ollama + Streamlit")

# --------------------------------------------------
# Display Chat History
# --------------------------------------------------
for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# --------------------------------------------------
# Chat Input
# --------------------------------------------------
user_question = st.chat_input(
    "Ask about menu, delivery, payment methods, offers..."
)

# --------------------------------------------------
# Chat Logic
# --------------------------------------------------
if user_question:

    # Show user message
    with st.chat_message("user"):
        st.markdown(user_question)

    # Save user message
    st.session_state.messages.append(
        {
            "role": "user",
            "content": user_question
        }
    )

    # Retrieve relevant documents
    results = vector_db.similarity_search(
        user_question,
        k=2
    )

    context = "\n\n".join(
        [doc.page_content for doc in results]
    )

    # Build conversation history
    history = ""

    for msg in st.session_state.messages:
        history += f"{msg['role']}: {msg['content']}\n"

    # Prompt
    prompt = f"""
You are the AI assistant for Food Paradise Restaurant.

Answer customer questions politely and accurately.

Rules:

1. Answer ONLY using the restaurant information provided.
2. Never invent menu items, prices, timings, or offers.
3. If the answer is unavailable, reply:

"I'm sorry, I couldn't find that information."

4. Keep answers short, friendly, and professional.
5. Use previous conversation if it helps answer the current question.

Conversation History:

{history}

Restaurant Information:

{context}

Customer Question:

{user_question}
"""

    # Generate answer
    with st.chat_message("assistant"):

        with st.spinner("🤖 Searching restaurant knowledge..."):

            try:

                response = llm.invoke(prompt)

                answer = response.content

            except Exception:

                answer = (
                    "⚠️ Sorry, something went wrong while generating the response. "
                    "Please make sure Ollama is running and try again."
                )

            st.markdown(answer)

    # Save assistant response
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer
        }
    )