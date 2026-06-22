import os

import requests
from dotenv import load_dotenv

load_dotenv()

key = os.getenv("TTS_API_KEY")
if not key:
    raise ValueError("TTS_API_KEY is not set in .env")
url = "https://langchain-tts.cognitiveservices.azure.com/tts/cognitiveservices/voices/list"

headers = {
    "Ocp-Apim-Subscription-Key": key
}
# response = requests.post(url=url, headers=headers, data=body.encode("utf-8"))
response = requests.post(url=url, headers=headers)
 
if response.status_code == 200:
    print("OK:")
    print(response.content)
else:
    print("Error, status_code:", response.status_code)
