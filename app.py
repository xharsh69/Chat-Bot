from typing import Annotated, TypedDict
import uuid

import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import START, END, StateGraph, add_messages


load_dotenv()


class Message(TypedDict):
    message: Annotated[list[BaseMessage], add_messages]


@st.cache_resource
def create_workflow():
    model = ChatGroq(
        model="openai/gpt-oss-120b",
        temperature=0,
    )

    def chat_node(state: Message):
        response = None
        for chunk in model.stream(state["message"]):
            response = chunk if response is None else response + chunk
        return {"message": [response]}

    graph = StateGraph(Message)
    graph.add_node("chat_node", chat_node)
    graph.add_edge(START, "chat_node")
    graph.add_edge("chat_node", END)

    return graph.compile(checkpointer=MemorySaver())


st.set_page_config(
    page_title="Chat Bot",
    page_icon=":speech_balloon:",
    layout="centered",
)

st.title("Chat Bot")

if "messages" not in st.session_state:
    st.session_state.messages = []

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())

with st.sidebar:
    st.header("Conversation")
    if st.button("New chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.thread_id = str(uuid.uuid4())
        st.rerun()

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

prompt = st.chat_input("Type your message...")

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("user"):
        st.markdown(prompt)

    config = {"configurable": {"thread_id": st.session_state.thread_id}}
    initial_state = {"message": [HumanMessage(content=prompt)]}

    try:
        with st.chat_message("assistant"):
            answer_placeholder = st.empty()
            answer = ""
            for chunk, _ in create_workflow().stream(
                initial_state,
                config=config,
                stream_mode="messages",
            ):
                if chunk.content:
                    answer += chunk.content
                    answer_placeholder.markdown(answer + "▌")
            answer_placeholder.markdown(answer)

        st.session_state.messages.append({"role": "assistant", "content": answer})
    except Exception as exc:
        st.error(f"Unable to generate a response: {exc}")
