import os
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from ollama import Client

# Load keys.env locally if it exists, but don't crash on Render
load_dotenv('keys.env')

# Initialize Ollama Client
client = Client(
    host='https://ollama.com',
    headers={'Authorization': f"Bearer {os.getenv('OLLAMA_API_KEY', '')}"}
)

SYSTEM_PROMPT = {"role": "system", "content": "You are a helpful and witty ai assistant."}

app = FastAPI()

# Configure CORS for Local Development and Vercel Production
origins = [
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]

# Add your Vercel frontend URL dynamically from Render environment variables
frontend_url = os.getenv("FRONTEND_URL")
if frontend_url:
    origins.append(frontend_url)

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class MessageItem(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1)
    history: list[MessageItem] = []  # Pass full client chat history

class ChatResponse(BaseModel):
    reply: str

@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    try:
        # Reconstruct message chain per request to keep conversations isolated
        formatted_messages = [SYSTEM_PROMPT]
        for msg in request.history:
            formatted_messages.append({"role": msg.role, "content": msg.content})
        formatted_messages.append({"role": "user", "content": request.message})

        # Call Ollama API
        completion = client.chat(
            model='gpt-oss:120b',
            messages=formatted_messages,
            stream=False
        )

        bot_response = completion.message.content
        if not bot_response:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Received empty response from LLM model."
            )

        return ChatResponse(reply=bot_response)

    except HTTPException:
        raise
    except Exception as e:
        # Catch network failures, invalid keys, or Ollama API runtime errors
        print(f"Ollama API Error: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to communicate with LLM server: {str(e)}"
        )