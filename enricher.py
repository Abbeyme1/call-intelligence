from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser

class Enricher:

    def __init__(self):
        llm = ChatOllama(model="llama3.2")
        prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a call center analyst.
Read this transcript and return ONLY a JSON object with these exact fields:
- sentiment_score: float from -1.0 (very negative) to 1.0 (very positive)
- dominant_emotion: one of: frustrated, angry, confused, neutral, satisfied, grateful
- topics: list of up to 3 topics from: billing, cancellation, refund, technical_issue, policy_question, complaint, compliment
- escalated: true if customer threatened to cancel or demanded a manager, else false
- summary: one sentence, max 15 words

Return only valid JSON. No explanation. No markdown."""),
            ("human", "{transcript}")
        ])
        self.chain = prompt | llm | JsonOutputParser()

    def enrich(self, text):
        required = ["sentiment_score", "dominant_emotion", "topics", "escalated", "summary"]
        try:
            result = self.chain.invoke({"transcript": text})
            if not all(k in result for k in required):
                raise ValueError("missing required fields")
            return result
        except Exception:
            return {
                "sentiment_score": 0.0,
                "dominant_emotion": "unknown",
                "topics": [],
                "escalated": False,
                "summary": ""
            }
