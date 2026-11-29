"""EcoPulse source package bootstrap."""
from pathlib import Path

from dotenv import load_dotenv


# Load the ignored local environment before package modules capture settings.
# Hosted services inject environment variables directly and have no .env file.
load_dotenv(Path(__file__).resolve().parents[1] / ".env", override=False)
