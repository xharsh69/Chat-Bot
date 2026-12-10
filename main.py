from langgraph.graph import StateGraph, START, END , add_messages
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_groq import ChatGroq
from dotenv import load_dotenv
from typing import TypedDict, Annotated
from langgraph.checkpoint.memory import MemorySaver


load_dotenv()

model = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0
)

class Message(TypedDict):
    message : Annotated[list[BaseMessage] , add_messages]

checkpointer = MemorySaver()
graph = StateGraph(Message)

def chat_node(state:Message):
    message = state["message"]
    response = None
    for chunk in model.stream(message):
        response = chunk if response is None else response + chunk

    return {"message": [response]}

graph.add_node("chat_node" , chat_node)


graph.add_edge(START , "chat_node")
graph.add_edge("chat_node" , END)
workflow = graph.compile(checkpointer=checkpointer)

thread_id = "1"
while True:
    user = input("type here:")
    

    if user.lower() in ["exit", "quit", "bye"]:
        break

    config = {"configurable": {"thread_id": thread_id}}
    initial_state = {"message": [HumanMessage(content=user)]}

    for chunk, _ in workflow.stream(
        initial_state,
        config=config,
        stream_mode="messages",
    ):
        if chunk.content:
            print(chunk.content, end="", flush=True)
    print()

