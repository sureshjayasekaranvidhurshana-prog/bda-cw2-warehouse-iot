"""Save the Phase 4 AI settings in .env. The key is hidden while you paste it.

Run from the BDA CW folder: python phase4_mlops/setup_env.py
One Azure AI resource gives both the model and Content Safety, so one key is enough.
"""
import sys
from getpass import getpass
from pathlib import Path

from dotenv import set_key

RESOURCE = "foundry-bda-cw2-26"
ENV_FILE = ".env"


def main():
    if not Path("phase4_mlops").is_dir():
        sys.exit("Run this from the BDA CW folder.")
    key = getpass("Paste KEY 1 (nothing will show), then press Enter: ").strip()
    if len(key) < 30 or not key.isalnum():
        sys.exit("That doesn't look like an Azure key, so nothing was saved. Copy KEY 1 and run this again.")
    settings = {
        "LLM_ENDPOINT": f"https://{RESOURCE}.services.ai.azure.com/openai/v1/",
        "LLM_MODEL": "phi-4",  # the deployment name
        "LLM_API_KEY": key,
        "CONTENT_SAFETY_ENDPOINT": f"https://{RESOURCE}.cognitiveservices.azure.com/",
        "CONTENT_SAFETY_KEY": key,
    }
    for name, value in settings.items():
        set_key(ENV_FILE, name, value)  # replaces an old value instead of adding a second one
    print("Saved:", ", ".join(settings))


if __name__ == "__main__":
    main()
