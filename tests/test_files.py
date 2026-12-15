import json
import time

import httpx
import pytest

from conftest import api_client, control_client
from progllm_sim.api import create_api
from progllm_sim.config import Config
from progllm_sim.journal import Journal
from progllm_sim.runtime import Runtime


async def upload(
    client, filename="data.txt", data=b"hello\r\nworld\n", purpose="user_data", **fields
):
    response = await client.post(
        "/v1/files",
        files={"file": (filename, data, "application/octet-stream")},
        data={"purpose": purpose, **fields},
    )
    assert response.status_code == 200, response.text
    return response.json()


@pytest.mark.smoke
async def test_file_lifecycle_preserves_binary_and_raw_multipart(make_runtime):
    runtime = make_runtime()
    raw_file = b"\x00\xff\x80\r\noriginal\r\n"
    async with api_client(runtime) as client:
        request = client.build_request(
            "POST",
            "/v1/files",
            files={"file": ("原始 file.bin", raw_file)},
            data={"purpose": "user_data"},
            headers={"authorization": "Bearer secret"},
        )
        raw_request = await request.aread()
        response = await client.send(request)
        assert response.status_code == 200, response.text
        file = response.json()
        iid = int(response.headers["x-simulator-request-id"])
        assert file["object"] == "file" and file["bytes"] == len(raw_file)
        assert file["filename"] == "原始 file.bin" and file["status"] == "processed"
        assert (await client.get("/v1/files/" + file["id"])).json() == file
        content = await client.get(f"/v1/files/{file['id']}/content")
        assert content.content == raw_file
        assert content.headers["content-type"] == "application/octet-stream"
        assert "%E5" in content.headers["content-disposition"]
        assert runtime.journal.interaction(iid)["request_body"] == raw_request
        assert "secret" not in runtime.journal.interaction(iid)["request_headers"]
        assert (
            runtime.journal.interaction(int(content.headers["x-simulator-request-id"]))[
                "response_body"
            ]
            == raw_file
        )
        assert (await client.get("/v1/files")).json()["data"] == [file]
        assert (await client.delete(f"/v1/files/{file['id']}")).json() == {
            "id": file["id"],
            "object": "file",
            "deleted": True,
        }
        assert (await client.get(f"/v1/files/{file['id']}")).status_code == 404
        assert (await client.get(f"/v1/files/{file['id']}/content")).status_code == 404
        assert (await client.delete(f"/v1/files/{file['id']}")).status_code == 404
        assert (await client.get("/v1/files")).json()["data"] == []


async def test_file_list_pagination_filter_and_order(make_runtime):
    runtime = make_runtime()
    async with api_client(runtime) as client:
        files = [
            await upload(client, f"{i}.txt", purpose="batch" if i % 2 else "user_data")
            for i in range(12)
        ]
        first = (await client.get("/v1/files", params={"limit": 2})).json()
        assert [f["id"] for f in first["data"]] == [files[-1]["id"], files[-2]["id"]]
        assert first["has_more"]
        second = (
            await client.get("/v1/files", params={"limit": 2, "after": first["last_id"]})
        ).json()
        assert [f["id"] for f in second["data"]] == [files[-3]["id"], files[-4]["id"]]
        filtered = (
            await client.get("/v1/files", params={"purpose": "user_data", "order": "asc"})
        ).json()
        assert filtered["data"] == files[::2]
        assert not filtered["has_more"]


@pytest.mark.parametrize(
    "params",
    [{"limit": 0}, {"limit": 10001}, {"limit": "bad"}, {"order": "bad"}, {"after": "file-missing"}],
)
async def test_bad_file_list_arguments(make_runtime, params):
    async with api_client(make_runtime()) as client:
        response = await client.get("/v1/files", params=params)
    assert response.status_code == 400 and "error" in response.json()


@pytest.mark.parametrize(
    "data",
    [
        {},
        {"purpose": "bad"},
        {"purpose": "user_data", "expires_after": "bad"},
        {"purpose": "user_data", "expires_after": '{"anchor":"created_at","seconds":1}'},
        {
            "purpose": "user_data",
            "expires_after[anchor]": "wrong",
            "expires_after[seconds]": "3600",
        },
    ],
)
async def test_invalid_upload_arguments(make_runtime, data):
    async with api_client(make_runtime()) as client:
        response = await client.post("/v1/files", files={"file": ("x.txt", b"data")}, data=data)
    assert response.status_code == 400 and "error" in response.json()


async def test_missing_file_wrong_media_and_duplicate_upload(make_runtime):
    async with api_client(make_runtime()) as client:
        assert (
            await client.post("/v1/files", json={"file": "x", "purpose": "user_data"})
        ).status_code == 400
        assert (
            await client.post(
                "/v1/files", files={"other": ("x.txt", b"a")}, data={"purpose": "user_data"}
            )
        ).status_code == 400
        assert (
            await client.post(
                "/v1/files",
                files=[("file", ("a.txt", b"a")), ("file", ("b.txt", b"b"))],
                data={"purpose": "user_data"},
            )
        ).status_code == 400


async def test_expiry_and_empty_file(make_runtime):
    runtime = make_runtime()
    async with api_client(runtime) as client:
        file = await upload(
            client, data=b"", expires_after=json.dumps({"anchor": "created_at", "seconds": 3600})
        )
        assert file["bytes"] == 0 and file["expires_at"] >= int(time.time()) + 3599
        batch = await upload(client, purpose="batch")
        assert batch["expires_at"] >= int(time.time()) + 2591999
        nested = await upload(
            client, **{"expires_after[anchor]": "created_at", "expires_after[seconds]": "3600"}
        )
        assert nested["expires_at"] >= int(time.time()) + 3599
        runtime.journal.execute("UPDATE api_files SET expires=1 WHERE id=?", (file["id"],))
        assert (await client.get(f"/v1/files/{file['id']}")).status_code == 404
        assert file["id"] not in [f["id"] for f in (await client.get("/v1/files")).json()["data"]]


async def test_files_survive_restart_and_control_plane_is_separate(tmp_path):
    path = str(tmp_path / "history.sqlite3")
    journal = Journal(path)
    async with api_client(Runtime(Config(), journal)) as client:
        file = await upload(client)
    journal.close()
    journal = Journal(path)
    try:
        runtime = Runtime(Config(), journal)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=create_api(runtime)), base_url="http://api.test"
        ) as client:
            assert (
                await client.get(f"/v1/files/{file['id']}/content")
            ).content == b"hello\r\nworld\n"
        async with control_client(runtime) as control:
            assert (await control.get("/v1/files")).status_code == 404
    finally:
        journal.close()
