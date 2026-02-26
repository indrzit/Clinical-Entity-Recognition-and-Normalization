

import os
from dotenv import load_dotenv

def validate_env():
    load_dotenv()  # loads variables from .env

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise RuntimeError("GROQ_API_KEY not found in environment.")

    return api_key
