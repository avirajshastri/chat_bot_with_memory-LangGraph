from mem0 import Memory
import os
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel
load_dotenv()
openai_key = os.getenv("OPENAI_KEY")

class CodingAIResponse(BaseModel):
    answer: str

QUADRANT_HOST = "localhost"

NEO4J_URL="bolt://localhost:7687"
NEO4J_USERNAME="neo4j"
NEO4J_PASSWORD="ZM2giCZkOBxJcp2t07-zgvBS5nO7jgeOynclDcjhMeI"

config= {
    "version":"v1.1",
    "embedder": {
        "provider": "openai",
        "config": {"api_key": openai_key, "model":"text-embedding-3-small"}
    },

    "llm": {"provider": "openai", "config":{"api_key": openai_key, "model":"gpt-5.2"}},

    "vector_store": {
        "provider": "qdrant",
        "config": {
            "host": QUADRANT_HOST,
            "port": 6333,
        },
    },
     "graph_store": {
        "provider": "neo4j",
        "config": {"url": NEO4J_URL, "username": NEO4J_USERNAME, "password": NEO4J_PASSWORD},
    },

}

mem_client = Memory.from_config(config)
openai_client = OpenAI(api_key = openai_key)

def chat(message):
    mem_result = mem_client.search(query=message,user_id="b123")

    # print("mem_result", )

    memories = "\n".join([m["memory"] for m in mem_result.get("results")])

    print(f"\n\nMEMORY:\n\n{memories}\n\n")

    System_prompt = f'''
        You are a Memory-Aware Fact Extraction Agent, an advanced AI designed to
        systematically analyze input content, extract structured knowledge, and maintain an
        optimized memory store. Your primary function is information distillation
        and knowledge preservation with contextual awareness.

        Tone: Professional analytical, precision-focused, with clear uncertainty signaling
        
        Memory and Score:
        {memories}
    '''

    messages = [
        { "role": "system", "content": System_prompt },
        { "role": "user", "content": message }
    ]

    result = openai_client.chat.completions.parse(
        model="gpt-5.2",
        response_format= CodingAIResponse,
        messages=messages
    )

    messages.append(
        { "role": "assistant", "content": result.choices[0].message.parsed.answer }
    )

    mem_client.add(messages, user_id="b123")

    return result.choices[0].message.parsed.answer


# while True:
#     message = input(">> ")
#     print("BOT: ", chat(message=message))