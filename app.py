import streamlit as st

from backend import ConversationMemory, call_model


st.title("PDF QA Tool")

with st.sidebar:
    api_key = st.text_input("DashScope API Key", type="password")
    st.caption("Use your Alibaba DashScope / Qwen API key.")

file = st.file_uploader("Upload a PDF file", type="pdf")
question = st.text_input("Ask a question about the PDF", disabled=not file)

if "memory" not in st.session_state:
    st.session_state["memory"] = ConversationMemory()

if api_key and file and question:
    with st.spinner("Thinking..."):
        response = call_model(
            api_key,
            file,
            st.session_state["memory"],
            question,
        )

    st.subheader("Answer")
    st.write(response["answer"])

if file and not api_key:
    st.info("请输入API Key")

messages = st.session_state["memory"].messages
if messages:
    with st.expander("历史消息", expanded=True):
        for message in messages:
            if message["role"] == "user":
                st.markdown("### Human")
            elif message["role"] == "assistant":
                st.markdown("### AI")
            else:
                st.markdown("### Message")
            st.write(message["content"])
            st.divider()
