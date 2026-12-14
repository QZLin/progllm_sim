import copy

import httpx
import pytest

from progllm_sim.api import create_api, create_control
from progllm_sim.config import Config
from progllm_sim.journal import Journal
from progllm_sim.runtime import Runtime


@pytest.fixture
def make_runtime(tmp_path):
    journals = []

    def make(data=None):
        journal = Journal(str(tmp_path / f"history-{len(journals)}.sqlite3"))
        journals.append(journal)
        return Runtime(Config.from_dict(copy.deepcopy(data or {})), journal)

    yield make
    for journal in journals:
        journal.close()


def api_client(runtime):
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_api(runtime)), base_url="http://api.test"
    )


def control_client(runtime, token=None):
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_control(runtime, token)),
        base_url="http://control.test",
    )


def payload(text="hello", tools=None, **kwargs):
    return {
        "model": "fake",
        "messages": [{"role": "user", "content": text}],
        **({"tools": tools} if tools is not None else {}),
        **kwargs,
    }


def tool(name, properties=None, required=None, description="", **schema):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {} if properties is None else properties,
                "required": required or [],
                "additionalProperties": False,
                **schema,
            },
        },
    }


LIST = tool("list_directory", {"path": {"type": "string"}}, ["path"])
READ = tool("read_file", {"file_path": {"type": "string"}}, ["file_path"])
SHELL = tool("exec_command", {"cmd": {"type": "string"}}, ["cmd"])


def assistant(response):
    assert response.status_code == 200, response.text
    return response.json()["choices"][0]["message"]


async def command(client, *arguments):
    response = await client.post("/commands", json={"arguments": list(arguments)})
    assert response.status_code == 200, response.text
    return response.json()["result"]
