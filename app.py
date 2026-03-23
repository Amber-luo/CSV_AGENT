import streamlit as st
from langchain.memory import ConversationBufferMemory
from langchain_core.messages import AIMessage, HumanMessage

from backend import call_model


st.title("PDF QA Tool")

with st.sidebar:
    api_key = st.text_input("DashScope API Key", type="password")
    st.caption("Use your Alibaba DashScope / Qwen API key.")

file = st.file_uploader("Upload a PDF file", type="pdf")
question = st.text_input("Ask a question about the PDF", disabled=not file)

if "memory" not in st.session_state:
    st.session_state["memory"] = ConversationBufferMemory(
        return_messages=True,
        memory_key="chat_history",
        output_key="answer",
    )

if api_key and file and question:
    with st.spinner("Thinking..."):
        response = call_model(
            api_key,
            file,
            st.session_state["memory"],
            question,
        )
    # st.write(len(st.session_state["memory"].chat_memory.messages))
    st.subheader("Answer")
    st.write(response["answer"])

if file and not api_key:
    st.info("请输入API Key")

messages = st.session_state["memory"].chat_memory.messages
if messages:
    with st.expander("## 历史消息", expanded=True):
        for message in messages:
            if isinstance(message, HumanMessage):
                st.markdown("### Human")
                st.write(message.content)
            elif isinstance(message, AIMessage):
                st.markdown("### AI")
                st.write(message.content)
            else:
                st.markdown("### Message")
                st.write(message.content)
            st.divider()
