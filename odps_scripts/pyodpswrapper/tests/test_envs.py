# Copyright 1999-2026 Alibaba Group Holding Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import site
import sys

import pytest

from .. import envs


@pytest.mark.parametrize(
    "is_ext,task_exec_path,has_connection",
    [(False, True, False), (True, True, True), (False, False, False)],
)
def test_configure_user_site(
    monkeypatch, tmp_path, is_ext, task_exec_path, has_connection
):
    monkeypatch.setenv(envs.IS_EXT, "true" if is_ext else "false")
    monkeypatch.setenv("TASK_EXEC_PATH", str(tmp_path) if task_exec_path else "")
    if has_connection:
        monkeypatch.setenv(envs.CONNECTION, "{}")
    else:
        monkeypatch.delenv(envs.CONNECTION, raising=False)
    for name in ("PYTHONUSERBASE", "PYTHONNOUSERSITE", "PIP_NO_CACHE_DIR"):
        monkeypatch.delenv(name, raising=False)
    for name in ("USER_BASE", "USER_SITE", "ENABLE_USER_SITE"):
        monkeypatch.setattr(site, name, getattr(site, name))
    monkeypatch.setattr(sys, "path", sys.path[:])

    # IS_EXT and SKYNET_CONNECTION must not affect the outcome.
    assert envs.configure_no_user_site() is True
    assert "PYTHONNOUSERSITE" in os.environ
    assert site.ENABLE_USER_SITE is False

    expected = os.path.join(str(tmp_path), "pip-user-root") if task_exec_path else None
    assert envs.configure_user_base() == expected
    assert "PYTHONNOUSERSITE" not in os.environ
    if expected:
        assert os.environ["PYTHONUSERBASE"] == expected
        assert os.environ["PIP_NO_CACHE_DIR"] == "1"
        assert site.ENABLE_USER_SITE is True
        user_site = site.getusersitepackages()
        assert user_site in sys.path
        assert os.path.isdir(user_site)
    else:
        assert "PYTHONUSERBASE" not in os.environ
        assert "PIP_NO_CACHE_DIR" not in os.environ


def test_configure_user_site_allows_late_installs(monkeypatch, tmp_path):
    monkeypatch.setenv("TASK_EXEC_PATH", str(tmp_path))
    for name in (
        envs.IS_EXT,
        envs.CONNECTION,
        "PYTHONUSERBASE",
        "PYTHONNOUSERSITE",
        "PIP_NO_CACHE_DIR",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(site, "USER_BASE", None)
    monkeypatch.setattr(site, "USER_SITE", None)
    monkeypatch.setattr(site, "ENABLE_USER_SITE", False)
    monkeypatch.setattr(sys, "path", sys.path[:])

    envs.configure_user_base()
    user_site = site.getusersitepackages()
    module = "pyodps_pip_user_root_probe"
    with open(os.path.join(user_site, module + ".py"), "w") as f:
        f.write("VALUE = 42\n")
    try:
        assert __import__(module).VALUE == 42
    finally:
        sys.modules.pop(module, None)
        sys.path_importer_cache.pop(user_site, None)


def test_configure_no_user_site_removes_user_site_path(monkeypatch, tmp_path):
    user_site, keep = str(tmp_path / "user-site"), str(tmp_path / "keep")
    for name in (envs.IS_EXT, envs.CONNECTION, "PYTHONNOUSERSITE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(site, "ENABLE_USER_SITE", site.ENABLE_USER_SITE)
    monkeypatch.setattr(site, "getusersitepackages", lambda: user_site)
    monkeypatch.setattr(sys, "path", [user_site, keep])

    assert envs.configure_no_user_site() is True
    assert os.environ["PYTHONNOUSERSITE"] == "1"
    assert user_site not in sys.path
    assert keep in sys.path
