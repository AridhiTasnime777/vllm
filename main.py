from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from groq import Groq
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Initialize FastAPI app
app = FastAPI(title="AI Student Assistant")

# Enable CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pydantic models for request/response
class Question(BaseModel):
    text: str
    mode: str = "chat"

class Answer(BaseModel):
    response: str

# Initialize Groq client
api_key = os.getenv("GROQ_API_KEY")
if not api_key:
    print("⚠️  WARNING: GROQ_API_KEY not found!")

client = Groq(api_key=api_key)

@app.get("/")
async def root():
    return {"message": "AI Student Assistant API is running!"}

@app.post("/ask", response_model=Answer)
async def ask_question(question: Question):
    try:
        if not api_key:
            raise HTTPException(
                status_code=500, 
                detail="API key not configured"
            )
        
        system_prompts = {
            "chat": "You are a helpful AI tutor. Answer questions clearly and concisely.",
            "summarize": "You are an expert at summarizing text. Provide clear, concise summaries.",
            "exam": "You are helping a student prepare for exams. Provide detailed explanations with examples."
        }
        
        system_prompt = system_prompts.get(question.mode, system_prompts["chat"])
        
        # Call Groq API (uses Llama 3 - very fast!)
        chat_completion = client.chat.completions.create(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": question.text}
            ],
            model="llama-3.3-70b-versatile",  # Fast and free!
            max_tokens=1000,
            temperature=0.7
        )
        
        response_text = chat_completion.choices[0].message.content
        return Answer(response=response_text)
    
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error: {str(e)}")

@app.get("/health")
async def health_check():
    return {"status": "healthy", "api_key_configured": bool(api_key)}

@app.on_event("startup")
async def startup_event():
    print("\n" + "="*60)
    print("🎓 AI Student Assistant Backend Starting...")
    print("="*60)
    if api_key:
        print(f"✅ API Key found: {api_key[:20]}...")
        print("🤖 Using Groq (Llama 3.3 - FREE & FAST)")
    else:
        print("❌ API Key NOT found!")
    print("="*60 + "\n")