import ollama
import json

class Enricher:

    def __init__(self):
        self.system_prompt = '''
                          You are a call center analyst. 
Read this transcript and return ONLY a JSON object with these exact fields:
- sentiment_score: float from -1.0 (very negative) to 1.0 (very positive)
- dominant_emotion: one of: frustrated, angry, confused, neutral, satisfied, grateful
- topics: list of up to 3 topics from: billing, cancellation, refund, technical_issue, policy_question, complaint, compliment
- escalated: true if customer threatened to cancel or demanded a manager, else false
- summary: one sentence, max 15 words

Return only valid JSON. No explanation. No markdown.
                         '''
    
    def enrich(self, text):
        required = ["sentiment_score", "dominant_emotion", "topics", "escalated", "summary"]

        
        # takes transcript string
        # production thing to take care of: Truncates it to first 500 words (enough to judge sentiment, keeps it fast), if we keep more, it ll cost more
        # builds the prompt with the transcript inserted
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": text}
        ]
        # Calls ollama.chat()
        response = ollama.chat(
            model="llama3.2",
            messages=messages
        )

        raw = response["message"]["content"]
        # Strips markdown fences
        raw = raw.strip()
        raw = raw.replace("```json", "").replace("```", "")
        # Parses and returns the JSON
        try:
            parsed = json.loads(raw)
            if not all(k in parsed for k in required):
                raise ValueError("missing required fields")
            return parsed
        except (json.JSONDecodeError, ValueError):
            return {
                "sentiment_score": 0.0,
                "dominant_emotion": "unknown",
                "topics": [],
                "escalated": False,
                "summary": ""
            }


# sample_text = "I cannot believe this charge appeared again. I called last week and was told it would be removed. This is completely unacceptable and I want to speak to a manager."

# en = Enricher()
# json = en.enrich(sample_text)
# print(json)