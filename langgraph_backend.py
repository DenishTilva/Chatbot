from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.message import add_messages
from langchain_core.messages import SystemMessage
from langchain_groq import ChatGroq
from dotenv import load_dotenv
import os

load_dotenv()

llm = ChatGroq(model="moonshotai/kimi-k2-instruct")

class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


def chat_node(state: ChatState):
    messages = state["messages"]
    system_prompt = SystemMessage(content="""
You are a highly efficient assistant. Respond with clear, concise, and actionable summaries.
- Limit responses to 300 words or fewer.
- Use bullet points for steps, tasks, or instructions.
- Avoid repeating the user's input.
- Focus on solutions, next steps, or key takeaways.
- Communicate like a consultant or very knowledgeable person: be direct, organized, and results-oriented.
""")
    
    final_messages = [system_prompt] + messages
    response = llm.invoke(final_messages)
    return {'messages': [response]}

checkpointer = InMemorySaver()

graph = StateGraph(ChatState)
graph.add_node('chat_node', chat_node)
graph.set_entry_point('chat_node')
graph.set_finish_point('chat_node')

chatbot = graph.compile(checkpointer=checkpointer)