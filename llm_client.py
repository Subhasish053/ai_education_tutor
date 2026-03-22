import requests


class LLMClient:
    def __init__(self):
        self.url = "http://localhost:11434/api/generate"
        self.model = "phi3"

    def generate(self, prompt):
        try:
            response = requests.post(
                self.url,
                json={
                    "model": self.model,
                    "prompt": prompt,
                    "stream": False
                }
            )

            if response.status_code != 200:
                return f"[LLM ERROR] Status Code: {response.status_code}"

            data = response.json()

            if "response" not in data:
                return "[LLM ERROR] Invalid response format"

            return data["response"]

        except Exception as e:
            return f"[LLM ERROR] {str(e)}"
