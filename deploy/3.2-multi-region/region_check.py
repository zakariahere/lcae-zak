"""3.2 Multi-region serving: send the SAME LangSmith API key to all five regions.

Each region is a separate LangSmith with its own API URL. Only the region where
your organization signed up knows your key. No model call, nothing is created:
it only asks each region "list one of my projects".
"""

import os

from dotenv import find_dotenv, load_dotenv
from langsmith import Client

load_dotenv(find_dotenv())

REGIONS = {
    "GCP US (default)": "https://api.smith.langchain.com",
    "GCP EU": "https://eu.api.smith.langchain.com",
    "GCP APAC": "https://apac.api.smith.langchain.com",
    "AWS US": "https://aws.api.smith.langchain.com",
    "Azure US": "https://azure.api.smith.langchain.com",
}

key = os.environ["LANGSMITH_API_KEY"]  # read, never printed
print("LANGSMITH_ENDPOINT in .env:", os.environ.get("LANGSMITH_ENDPOINT", "(not set -> GCP US)"))
print()

for name, api_url in REGIONS.items():
    client = Client(api_url=api_url, api_key=key)
    try:
        projects = list(client.list_projects(limit=1))
        print(f"{name:18} {api_url:42} ACCEPTED  (first project: {projects[0].name if projects else '-'})")
    except Exception as e:
        print(f"{name:18} {api_url:42} REJECTED  ({type(e).__name__})")
