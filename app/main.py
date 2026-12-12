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

    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

    messages = [
        {"role": "user", "content": args.p}
    ]

    tools = [{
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
    }]

    while True:
        chat = client.chat.completions.create(
            model="anthropic/claude-haiku-4.5",
            max_tokens=1024,
            messages=messages,
            tools=tools
        )

        if not chat.choices:
            raise RuntimeError("No choices in response")

        message = chat.choices[0].message

        # Add the assistant's response to conversation history
        messages.append(message.model_dump(exclude_none=True))

        # If there are no tool calls, the agent has finished
        if not message.tool_calls:
            if message.content:
                print(message.content, end="")
            break

        # Execute every requested tool
        for tc in message.tool_calls:
            function_name = tc.function.name
            arguments = json.loads(tc.function.arguments)

            if function_name == "Read":
                file_path = arguments["file_path"]

                with open(file_path, "r") as f:
                    result = f.read()

            else:
                raise RuntimeError(f"Unknown tool: {function_name}")

            # Send tool result back to the model
            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": result
            })


if __name__ == "__main__":
    main()