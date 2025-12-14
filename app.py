from dotenv import load_dotenv
from langgraph.graph import StateGraph, START, END
from google import genai
from openai import OpenAI
import os
from typing_extensions import TypedDict
from pydantic import BaseModel #we want specific response type from AI
from typing import Literal  #while using routing we need to tell what are possible outcome in langGraph_builder
from chat_with_neo4j_mem import chat

load_dotenv()

gemini_key = os.getenv("GEMINI_KEY")
openAi_key = os.getenv("OPENAI_KEY")



class DetectCallResponse(BaseModel):
    is_question_finance: bool

class CodingAIResponse(BaseModel):
    answer: str

class State(TypedDict): #not a regular class, it is a class with type Dict & items inside dict.
    isFinanceQue: bool
    user_message: str
    ai_message: str


# query = input("> ")

def checkIfQueryIsFinanceRelated(state:State):

    system_prompt = '''
    You are an AI assistant, if the user is asking question regarding finance, economy, stock market, business that can generate revenue or something related to wealth & wealth generation
    then you must return TRUE in that case, other wise return FALSE.

    Example: I like cars
    Output: False

    Example: I'm thinking of opening a business related to Food chain, what are the top food chain present in India & their success stories
    from which I can build my empire.
    Output: True

    Strictly follow the boolean output format.
    '''

    query = state.get("user_message")
    client = OpenAI(api_key=gemini_key,
                    base_url="https://generativelanguage.googleapis.com/v1beta/openai/")
    
    response = client.chat.completions.parse(
        model="gemini-2.5-flash",
        response_format= DetectCallResponse, #to tell AI to give response in specific desired format
        messages=[
            {"role":"system", "content":system_prompt},
            {"role":"user", "content":query}
        ]
    )


    state["isFinanceQue"] = response.choices[0].message.parsed.is_question_finance

    return state


def routeQuery(state: State) -> Literal["solve_finance_query","talk_with_user"]:

    if state.get("isFinanceQue"):
        return "solve_finance_query"
    else:
        return "talk_with_user"


def solve_finance_query(state:State):

    user_message = state.get("user_message")

    #OpenAI call to resolve user query
    system_prompt = '''
    You are an AI assistance who is expert in finance.
    Whenever user asks a question, 
    -you think what he is talking about
    -you gather all the information related to it
    -you generate response after validating information
    '''
    openai_client = OpenAI(api_key=openAi_key)
    result = openai_client.chat.completions.parse(
        model="gpt-5.2",
        response_format= CodingAIResponse,
        messages=[
            {"role":"system", "content":system_prompt},
            {"role":"user", "content":user_message}
        ]
    )

    state["ai_message"] = result.choices[0].message.parsed.answer

    return state


def talk_with_user(state:State):

    user_message = state.get("user_message")

    ai_message = chat(user_message)

    state["ai_message"] = ai_message

    return state

graph_builder = StateGraph(State)

#create nodes
graph_builder.add_node("checkIfQueryIsFinanceRelated",checkIfQueryIsFinanceRelated)
graph_builder.add_node("routeQuery",routeQuery)
graph_builder.add_node("solve_finance_query",solve_finance_query)
graph_builder.add_node("talk_with_user",talk_with_user)

#create edges

graph_builder.add_edge(START,"checkIfQueryIsFinanceRelated")
graph_builder.add_conditional_edges("checkIfQueryIsFinanceRelated",routeQuery) #conditional edge me pura function pass
graph_builder.add_edge("solve_finance_query",END)
graph_builder.add_edge("talk_with_user",END)


graph = graph_builder.compile()

# use the graph

def call_graph(user_message:str):
    state = {
        "user_message": user_message,
        "ai_message": "",
        "isFinanceQue": False
    }

    result = graph.invoke(state)

    print("Final result: ",result.get("ai_message"))
while True:
    print("To close a chat press 1")
    user_message = input(">> ")
    if user_message == "1":
        break
    call_graph(user_message)

    




