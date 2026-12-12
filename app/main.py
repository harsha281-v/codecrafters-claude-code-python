import argparse
import os
import json
import subprocess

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

    tools = [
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
        },
        {
            "type": "function",
            "function": {
                "name": "Write",
                "description": "Write content to a file",
                "parameters": {
                    "type": "object",
                    "required": ["file_path", "content"],
                    "properties": {
                        "file_path": {
                            "type": "string",
                            "description": "The path of the file to write to"
                        },
                        "content": {
                            "type": "string",
                            "description": "The content to write to the file"
                        }
                    }
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "Bash",
                "description": "Execute a shell command",
                "parameters": {
                    "type": "object",
                    "required": ["command"],
                    "properties": {
                        "command": {
                            "type": "string",
                            "description": "The command to execute"
                        }
                    }
                }
            }
        }
    ]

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

        # Save assistant response
        messages.append(message.model_dump(exclude_none=True))

        # Stop when there are no more tool calls
        if not message.tool_calls:
            if message.content:
                print(message.content, end="")
            break

        # Execute requested tools
        for tc in message.tool_calls:
            function_name = tc.function.name
            arguments = json.loads(tc.function.arguments)

            if function_name == "Read":
                file_path = arguments["file_path"]

                with open(file_path, "r") as f:
                    result = f.read()

            elif function_name == "Write":
                file_path = arguments["file_path"]
                content = arguments["content"]

                directory = os.path.dirname(file_path)
                if directory:
                    os.makedirs(directory, exist_ok=True)

                with open(file_path, "w") as f:
                    f.write(content)

                result = f"Successfully wrote to {file_path}"

            elif function_name == "Bash":
                command = arguments["command"]

                try:
                    process = subprocess.run(
                        command,
                        shell=True,
                        capture_output=True,
                        text=True,
                        cwd=os.getcwd()
                    )

                    result = process.stdout + process.stderr

                    if process.returncode != 0 and not result:
                        result = f"Command failed with exit code {process.returncode}"

                except Exception as e:
                    result = f"Error executing command: {str(e)}"

            else:
                raise RuntimeError(f"Unknown tool: {function_name}")

            # Send tool result back to the LLM
            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": result
            })


if __name__ == "__main__":
    main()