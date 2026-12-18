import pytest
from starlette.testclient import TestClient

from music_cognition.runtime.config import GatewayConfig, WorkerConfig
from music_cognition.runtime.gateway_app import create_app

API = "a" * 32
WTOK = "w" * 32


@pytest.fixture
def gw_cfg(tmp_path):
    return GatewayConfig(data_dir=str(tmp_path / "music"), api_token=API, worker_token=WTOK,
                         lease_seconds=30, max_attempts=2, max_upload_mb=1, spool_max_mb=2,
                         max_result_kb=16)


@pytest.fixture
def app(gw_cfg):
    return create_app(gw_cfg, run_maintenance=False)


@pytest.fixture
def client(app):
    with TestClient(app) as c:
        c.headers["Authorization"] = f"Bearer {API}"
        yield c


@pytest.fixture
def worker_http(app):
    with TestClient(app) as c:
        c.headers["Authorization"] = f"Bearer {WTOK}"
        yield c


@pytest.fixture
def worker_cfg(tmp_path):
    return WorkerConfig(gateway_url="http://testserver", worker_token=WTOK, worker_id="w-test",
                        work_dir=str(tmp_path / "work"), heartbeat_interval_s=0.2,
                        poll_interval_s=0.01, max_poll_interval_s=0.05, min_free_memory_mb=0,
                        once=True, job_timeout_s=30)
