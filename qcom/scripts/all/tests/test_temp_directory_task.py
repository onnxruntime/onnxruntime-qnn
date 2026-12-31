# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: MIT

"""Regression tests for temporary task-directory cleanup."""

import shutil
import sys
import tempfile
import threading
import types
from unittest.mock import Mock

import pytest

from qcom.ep_build import task


@pytest.fixture
def cleanup_task(monkeypatch, tmp_path):
    directory = tmp_path / "task"
    directory.mkdir()
    cleanup = Mock()
    child = Mock()
    child.run.return_value = "completed"
    factory = Mock(return_value=child)
    sleep = Mock()

    class TemporaryDirectory:
        name = str(directory)

        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self.name

        def __exit__(self, *args):
            self.cleanup()

        def cleanup(self):
            cleanup()

    monkeypatch.setattr(task, "tempfile", types.SimpleNamespace(TemporaryDirectory=TemporaryDirectory))
    monkeypatch.setattr(task, "time", types.SimpleNamespace(sleep=sleep), raising=False)
    monkeypatch.setattr(task, "is_host_windows", lambda: True, raising=False)
    return task.RunInTempDirectoryTask(None, factory), factory, child, cleanup, sleep


def test_successful_cleanup_runs_once(cleanup_task):
    runner, factory, child, cleanup, sleep = cleanup_task

    assert runner.run_task() == "completed"

    factory.assert_called_once()
    child.run.assert_called_once()
    cleanup.assert_called_once()
    sleep.assert_not_called()


@pytest.mark.parametrize("locked_attempts", [1, 4])
def test_transient_windows_lock_retries_cleanup_only(cleanup_task, locked_attempts):
    runner, factory, child, cleanup, sleep = cleanup_task
    cleanup.side_effect = [PermissionError("locked")] * locked_attempts + [None]

    assert runner.run_task() == "completed"

    assert cleanup.call_count == locked_attempts + 1
    assert sleep.call_count == locked_attempts
    factory.assert_called_once()
    child.run.assert_called_once()


def test_persistent_lock_still_fails(cleanup_task):
    runner, factory, child, cleanup, sleep = cleanup_task
    cleanup.side_effect = PermissionError("still locked")

    with pytest.raises(PermissionError, match="still locked"):
        runner.run_task()

    assert cleanup.call_count == 5
    assert sleep.call_count == 4
    factory.assert_called_once()
    child.run.assert_called_once()


@pytest.mark.parametrize("host_windows", [True, False])
def test_permission_error_wrapped_as_not_a_directory(cleanup_task, monkeypatch, host_windows):
    runner, factory, child, cleanup, sleep = cleanup_task
    monkeypatch.setattr(task, "is_host_windows", lambda: host_windows)
    wrapped_error = NotADirectoryError("locked file treated as directory")
    wrapped_error.__context__ = PermissionError("locked")
    cleanup.side_effect = [wrapped_error, None]

    if host_windows:
        assert runner.run_task() == "completed"
        assert cleanup.call_count == 2
        sleep.assert_called_once_with(0.5)
    else:
        with pytest.raises(NotADirectoryError) as raised:
            runner.run_task()
        assert raised.value is wrapped_error
        cleanup.assert_called_once()
        sleep.assert_not_called()

    factory.assert_called_once()
    child.run.assert_called_once()


def test_non_windows_permission_error_is_immediate(cleanup_task, monkeypatch):
    runner, _, _, cleanup, sleep = cleanup_task
    monkeypatch.setattr(task, "is_host_windows", lambda: False)
    cleanup.side_effect = PermissionError("denied")

    with pytest.raises(PermissionError, match="denied"):
        runner.run_task()

    cleanup.assert_called_once()
    sleep.assert_not_called()


@pytest.mark.parametrize("error_type", [OSError, NotADirectoryError])
def test_other_cleanup_errors_are_immediate(cleanup_task, error_type):
    runner, _, _, cleanup, sleep = cleanup_task
    cleanup.side_effect = error_type("disk error")

    with pytest.raises(OSError, match="disk error"):
        runner.run_task()

    cleanup.assert_called_once()
    sleep.assert_not_called()


@pytest.mark.parametrize("failure_source", ["factory", "task"])
def test_task_failure_survives_transient_cleanup_lock(cleanup_task, failure_source):
    runner, factory, child, cleanup, _ = cleanup_task
    original_error = RuntimeError("test failed")
    if failure_source == "factory":
        factory.side_effect = original_error
    else:
        child.run.side_effect = original_error
    cleanup.side_effect = [PermissionError("locked"), None]

    with pytest.raises(RuntimeError) as raised:
        runner.run_task()

    assert raised.value is original_error
    factory.assert_called_once()
    assert cleanup.call_count == 2


@pytest.mark.skipif(sys.platform != "win32", reason="Requires Windows file-lock semantics")
def test_real_windows_file_lock_is_released_before_retry(tmp_path):
    directories = []
    handles = []
    timers = []

    def factory(directory):
        directories.append(directory)
        handle = (directory / "pytest.exe").open("wb")
        handles.append(handle)
        timer = threading.Timer(0.35, handle.close)
        timers.append(timer)
        timer.start()
        return task.NoOpTask()

    # Constrain the real temporary directory to this test's workspace.
    original_factory = tempfile.TemporaryDirectory
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            task,
            "tempfile",
            types.SimpleNamespace(TemporaryDirectory=lambda **kwargs: original_factory(dir=tmp_path, **kwargs)),
        )
        try:
            task.RunInTempDirectoryTask(None, factory).run()
            assert len(directories) == 1
            assert not directories[0].exists()
        finally:
            for timer in timers:
                timer.join()
            for handle in handles:
                handle.close()
            for directory in directories:
                if directory.exists():
                    shutil.rmtree(directory)
