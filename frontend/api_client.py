import requests
import os
from typing import Dict, Any

class APIClient:
    def __init__(self, base_url: str = "http://localhost:8000"):
        self.base_url = base_url

    def upload_file(self, file_content: bytes, filename: str) -> Dict[str, Any]:
        url = f"{self.base_url}/api/upload"
        files = {"file": (filename, file_content)}
        response = requests.post(url, files=files)
        response.raise_for_status()
        return response.json()

    def chat(self, query: str) -> Dict[str, Any]:
        url = f"{self.base_url}/api/chat"
        payload = {"query": query}
        response = requests.post(url, json=payload)
        response.raise_for_status()
        return response.json()
