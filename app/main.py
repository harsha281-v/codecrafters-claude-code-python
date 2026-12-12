```python
import argparse
import os
import json

from openai import OpenAI

API_KEY = os.getenv("OPENROUTER_API_KEY")
BASE_URL = os.getenv(
    "OPENROUTER_BASE_URL",
    default="https://openrouter.ai/api/v1"
)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("-p", required=True)
    args = p.parse_args()

    if not API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is not set")

    client = OpenAI(
        api_key=API_KEY,
        base_url=BASE_URL
    )

    chat = client.chat.completions.create(
        model="nvidia/nemotron-3-ultra-550b-a55b:free",
        max_tokens=1024,
        messages=[
            {"role": "user", "content": args.p}
        ],
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "Read",
                    "description": "Read and return the contents of a file",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "file_path": {
                                "type": "string",
                                "description": "The path to the file to read"
                            }
                        },
                        "required": ["file_path"]
                    }
                }
            }
        ]
    )

    if not chat.choices:
        raise RuntimeError("No choices in response")

    message = chat.choices[0].message

    # Check whether the model requested a tool
    if message.tool_calls:
        tc = message.tool_calls[0]

        function_name = tc.function.name
        arguments = json.loads(tc.function.arguments)

        if function_name == "Read":
            file_path = arguments["file_path"]

            with open(file_path, "r") as f:
                content = f.read()

            print(content, end="")

    else:
        # Normal text response
        if message.content:
            print(message.content, end="")


if __name__ == "__main__":
    main()
```