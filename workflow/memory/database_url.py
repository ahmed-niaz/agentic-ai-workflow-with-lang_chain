import os

from dotenv import find_dotenv, load_dotenv

load_dotenv(find_dotenv())

db_url = os.getenv("DATABASE_URL")
