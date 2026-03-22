import json
import os
from datetime import datetime
from typing import Optional, List

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pymongo import MongoClient
from bson import ObjectId


from retriever import Retriever
from qa_pipeline import answer_question
from llm_client import LLMClient

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MONGODB_URI = "mongodb://localhost:27017"
DB_NAME = "ncert_chatbot"

client = MongoClient(MONGODB_URI)
db = client[DB_NAME]

db.users.create_index("email", unique=True)
db.messages.create_index("userId")

retriever = Retriever()
llm_client = LLMClient()

HISTORY_FILE = "feedback_history.json"
chat_history = []

if os.path.exists(HISTORY_FILE):
    with open(HISTORY_FILE, "r", encoding="utf-8") as f:
        try:
            chat_history = json.load(f)
        except (json.JSONDecodeError, IOError):
            chat_history = []

def save_history():
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(chat_history, f, ensure_ascii=False, indent=4)

class ChatRequest(BaseModel):
    query: str
    language: Optional[str] = None
    class_number: Optional[int] = None

class ChatResponse(BaseModel):
    chat_id: int
    response_text: str
    detected_language: str

class FeedbackRequest(BaseModel):
    chat_id: int
    score: int
    comment: Optional[str] = None

@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    if request.language:
        lang_mapping = {
            "english": "en",
            "hindi": "hi",
            "odia": "or",
            "urdu": "ur"
        }
        user_lang = lang_mapping.get(request.language, "en")
    else:
        user_lang = "en"

    query_in_english = request.query

    user_class = request.class_number if request.class_number else 10
    try:
        rag_answer_english, _ = answer_question(
            user_question=query_in_english,
            user_class=user_class,
            retriever=retriever,
            llm_client=llm_client,
            top_k=20
        )
    except Exception as e:
        print(f"[RAG ERROR]: {e}")
        rag_answer_english = (
            "I am unable to generate an answer right now. "
            "Please try again."
        )

    final_response = rag_answer_english

    new_id = len(chat_history) + 1
    log_entry = {
        "id": new_id,
        "timestamp": str(datetime.now()),
        "original_query": request.query,
        "english_query": query_in_english,
        "detected_lang": user_lang,
        "bot_response": final_response,
        "feedback_score": None,
        "feedback_comment": None
    }
    chat_history.append(log_entry)
    save_history()

    return {
        "chat_id": new_id,
        "response_text": final_response,
        "detected_language": user_lang
    }

@app.post("/feedback", responses={404: {"description": "Chat ID not found"}})
async def feedback_endpoint(feedback: FeedbackRequest):
    for entry in chat_history:
        if entry["id"] == feedback.chat_id:
            entry["feedback_score"] = feedback.score
            entry["feedback_comment"] = feedback.comment
            save_history()
            return {"status": "success"}

    raise HTTPException(status_code=404, detail="Chat ID not found")
