from dotenv import load_dotenv
import os

load_dotenv()

CHAT_BASE_URL = os.getenv("CHAT_BASE_URL")
API_KEY = os.getenv("API_KEY")
MODE_NAME = os.getenv("MODE_NAME")

REDIS_URL = os.getenv("REDIS_URL")

TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")