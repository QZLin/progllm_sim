"""Optional official-SDK demo: uv run --with openai python examples/openai_client.py.

Start the simulator with examples/simulator.toml first. Tool results are supplied
explicitly by this client; the simulator never executes tools.
"""

import json

from openai import OpenAI

with OpenAI(
    base_url="http://127.0.0.1:9901/v1", api_key="simulator-dummy", max_retries=0
) as client:
    model = client.models.list().data[0]
    print("Model:", client.models.retrieve(model.id).id)
    print(client.responses.create(model=model.id, input="hello simulator").output_text)
    file = client.files.create(
        file=("guide.txt", b"# Uploaded guide\r\nOriginal file bytes.\r\n"), purpose="user_data"
    )
    try:
        content = client.files.content(file.id).content
        print("Uploaded file:", file.id, file.bytes, "bytes")
        tools = [
            {
                "type": "function",
                "name": "read_file",
                "description": "Read a text file",
                "parameters": {
                    "type": "object",
                    "properties": {"file_path": {"type": "string"}},
                    "required": ["file_path"],
                    "additionalProperties": False,
                },
                "strict": True,
            }
        ]
        response = client.responses.create(model=model.id, input="read guide.txt", tools=tools)
        call = next(item for item in response.output if item.type == "function_call")
        print("Simulated tool call:", call.name, json.loads(call.arguments))
        result = client.responses.create(
            model=model.id,
            previous_response_id=response.id,
            input=[
                {
                    "type": "function_call_output",
                    "call_id": call.call_id,
                    "output": content.decode("utf-8"),
                }
            ],
            tools=tools,
        )
        print(result.output_text)
        with client.responses.stream(model=model.id, input="hello simulator") as stream:
            for event in stream:
                if event.type == "response.output_text.delta":
                    print(event.delta, end="", flush=True)
            print()
    finally:
        client.files.delete(file.id)
