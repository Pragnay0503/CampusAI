
import streamlit as st

from rag_v5 import ask_question, MODEL_NAME, chunks


# Page configuration
st.set_page_config(
    page_title="CampusAI Assistant",
    page_icon="🎓",
    layout="wide"
)


# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []


# Sidebar
with st.sidebar:

    st.title("🎓 CampusAI")

    st.caption("On-Device AI Assistant")

    st.divider()

    st.subheader("Model Information")

    st.write("**Model:**", MODEL_NAME)
    st.write("**Runtime:** Ollama")
    st.write("**Retrieval:** TF-IDF")
    st.write("**Similarity:** Cosine Similarity")
    st.write("**Top-K:** 4")

    st.divider()

    st.subheader("Knowledge Base")

    total_pages = len({
        chunk["page"] for chunk in chunks
    })

    st.metric("PDF Pages", total_pages)
    st.metric("Text Chunks", len(chunks))

    st.write("**Document:** JNTUH AI & DS Syllabus")
    st.write("**Regulation:** R22")

    st.divider()

    st.subheader("Privacy")

    st.success("Local AI Inference")

    st.caption(
        "Document retrieval and AI generation "
        "are performed on your device."
    )

    st.divider()

    if st.button("Clear Chat", use_container_width=True):

        st.session_state.messages = []
        st.rerun()


# Main application
st.title("CampusAI Assistant")

st.caption(
    "An on-device AI assistant for university "
    "curriculum information."
)

st.divider()


# Function to display an AI response
def display_response(result):

    st.markdown(result["answer"])

    st.caption(
        f"Response time: "
        f"{result['response_time']} seconds"
    )

    if result["sources"]:

        pages = sorted({
            source["page"]
            for source in result["sources"]
        })

        page_text = ", ".join(
            str(page) for page in pages
        )

        st.caption(
            f"Retrieved pages: {page_text}"
        )

        with st.expander("View retrieved source passages"):

            for source in result["sources"]:

                st.markdown(
                    f"**Page {source['page']} | "
                    f"Chunk {source['chunk_id']}**"
                )

                st.caption(
                    f"Similarity score: "
                    f"{source['score']:.4f}"
                )

                st.text(source["text"])

                st.divider()

    else:

        st.info(
            "No matching passages were retrieved "
            "from the curriculum."
        )


# Welcome message
if not st.session_state.messages:

    with st.chat_message("assistant"):

        st.markdown(
            "Hello! I am CampusAI, your university "
            "curriculum assistant. Ask me about "
            "subjects, credits, course codes, "
            "syllabus topics or laboratory courses."
        )

    st.subheader("Example Questions")

    st.write(
        "- How many credits does Matrices "
        "and Calculus carry?"
    )

    st.write(
        "- What is the course code of "
        "Applied Physics?"
    )

    st.write(
        "- What subjects are taught in "
        "first year first semester?"
    )


# Display previous messages
for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        if message["role"] == "user":

            st.markdown(message["content"])

        else:

            display_response(message["result"])


# Accept user input
question = st.chat_input(
    "Ask a question about your curriculum..."
)


if question:

    # Save user question
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    # Generate AI response
    with st.chat_message("assistant"):

        try:

            with st.spinner(
                "Searching curriculum and generating answer..."
            ):

                result = ask_question(question)

            display_response(result)

            # Save AI response
            st.session_state.messages.append({
                "role": "assistant",
                "result": result
            })

        except Exception as error:

            st.error(
                "Unable to generate an answer. "
                "Make sure Ollama is running "
                "and the model is installed."
            )

            with st.expander("Technical details"):
                st.code(str(error))
