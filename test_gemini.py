import os
from dotenv import load_dotenv
from google import genai

load_dotenv()
key = os.getenv("GEMINI_API_KEY")
client = genai.Client(api_key=key)

results = client.models.generate_content(model="models/gemini-3.5-flash-lite", contents="Hi, Gemini. How are you??")
print(results.text)