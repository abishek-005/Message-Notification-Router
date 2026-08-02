import os
from google import genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv()
client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

print("Testing Image Upload...")
try:
    sample_file = client.files.upload(file='dataset/media/images/img_008.jpg')
    response = client.models.generate_content(
        model='gemini-3.5-flash-lite',
        contents=[sample_file, "Extract all text (OCR) from this image. Summarize any key visual elements like offers or alerts."]
    )
    print("IMAGE RESPONSE:", response.text)
except Exception as e:
    print("IMAGE ERROR:", e)

print("Testing Text Generation...")
try:
    response = client.models.generate_content(
        model='gemini-3.5-flash-lite',
        contents="Just output {\"status\": \"ok\"}",
        config=types.GenerateContentConfig(response_mime_type="application/json")
    )
    print("TEXT RESPONSE:", response.text)
except Exception as e:
    print("TEXT ERROR:", e)
