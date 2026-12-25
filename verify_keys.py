import os
import requests
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

def test_nvidia():
    api_key = os.getenv("NVIDIA_API_KEY")
    model = os.getenv("NVIDIA_MODEL", "meta/llama-3.3-70b-instruct")
    if not api_key:
        print("❌ NVIDIA_API_KEY not found in environment.")
        return False
    
    print(f"Testing NVIDIA API with model: {model}...")
    client = OpenAI(
        base_url="https://integrate.api.nvidia.com/v1",
        api_key=api_key
    )
    
    try:
        completion = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "Say 'NVIDIA OK' if you can read this."}],
            temperature=0.2,
            top_p=0.7,
            max_tokens=20,
        )
        response = completion.choices[0].message.content
        print(f"✅ NVIDIA API Response: {response}")
        return True
    except Exception as e:
        print(f"❌ NVIDIA API Error: {e}")
        return False

def test_news_api():
    api_key = os.getenv("NEWS_API_KEY")
    if not api_key:
        print("❌ NEWS_API_KEY not found in environment.")
        return False
    
    print("Testing NEWS API...")
    # The user mentioned "CURRENT NEWS API". This might be newsapi.org or "currentsapi.services"
    # Looking at the key "2jhWznSiJOogjabdHOzizvJ7wOmM8Ggj0aPLPze6gxz0Lp9S", 
    # NewsAPI.org keys are usually 32 hex chars. This looks longer and different.
    # Let's try CurrentsAPI (currentsapi.services) which uses keys like this.
    
    url = f"https://api.currentsapi.services/v1/latest-news?apiKey={api_key}"
    
    try:
        response = requests.get(url)
        if response.status_code == 200:
            data = response.json()
            print(f"✅ NEWS API OK. Found {len(data.get('news', []))} latest articles.")
            return True
        else:
            print(f"❌ NEWS API Error: {response.status_code} - {response.text}")
            return False
    except Exception as e:
        print(f"❌ NEWS API Exception: {e}")
        return False

if __name__ == "__main__":
    print("--- BUDDHI API VERIFICATION ---")
    test_nvidia()
    print("-" * 30)
    test_news_api()
    print("---------------------------------")
