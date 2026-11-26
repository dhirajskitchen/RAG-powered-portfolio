import re
from typing import Dict, List
from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from rag_api.app import Turn, answer

app = FastAPI(title="KD Persona Chatbot Backend", version="1.0.0")

# Enable CORS so the React app can communicate with this backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000", "*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory storage for chat history. Structure:
# session_histories = { session_id: [{"role": "user"|"bot", "content": str}] }
session_histories: Dict[str, List[Dict[str, str]]] = {}

class ChatRequest(BaseModel):
    session_id: str
    message: str

class ChatResponse(BaseModel):
    reply: str

class PersonaResponse(BaseModel):
    name: str
    role: str
    skills: List[str]
    education: List[Dict[str, str]]

_CITE_RE = re.compile(r"\s*\[C\d{4}\]")


@app.post("/api/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    history = session_histories.setdefault(request.session_id, [])
    turns = [
        Turn(role="user" if m["role"] == "user" else "assistant", content=m["content"][:1500])
        for m in history[-8:]
    ]
    history.append({"role": "user", "content": request.message})

    # Answers come only from context_documents/ via the RAG pipeline in rag_api/.
    result = await answer(request.message.strip()[:500], turns)
    reply = _CITE_RE.sub("", result["reply"])  # this UI has no citation chips

    history.append({"role": "bot", "content": reply})
    return ChatResponse(reply=reply)


@app.get("/api/history")
async def get_history(session_id: str = Query(..., description="Unique chat session ID")):
    if session_id not in session_histories:
        session_histories[session_id] = []
    return {"history": session_histories[session_id]}


@app.delete("/api/history")
async def delete_history(session_id: str = Query(..., description="Unique chat session ID")):
    session_histories[session_id] = []
    return {"status": "success", "message": "History cleared"}


@app.get("/api/persona", response_model=PersonaResponse)
async def get_persona_metadata():
    return PersonaResponse(
        name="K Dhiraj",
        role="AI Engineer Intern at Knight Tech AI",
        skills=[
            "Python", "Java", "JavaScript", "SQL", "LangChain", "RAG",
            "TensorFlow", "FastAPI", "ReactJS", "AWS", "ServiceNow"
        ],
        education=[
            {"institution": "Vellore Institute of Technology", "degree": "B.Tech CSE Data Science", "period": "2023 - 2027"},
            {"institution": "Kendriya Vidyalaya IIT Madras", "degree": "High School Top Scorer", "period": "2015 - 2023"}
        ]
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
