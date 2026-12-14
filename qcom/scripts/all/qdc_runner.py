#!/usr/bin/env python3
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: MIT

import argparse
import concurrent.futures
import functools
import json
import logging
import os
import random
import shutil
import signal
import tempfile
import time
import uuid
import zipfile
from abc import ABC, abstractmethod
from collections.abc import Callable
from enum import Enum
from pathlib import Path, PurePosixPath
from types import FrameType
from typing import NamedTuple

import backoff
import httpx
import requests
from custom_op.custom_op_targets import supported_custom_op_arches
from extract_testdata import MAPPING as _TESTDATA_MAPPING
from extract_testdata import extract_to_staging
from ort_build_identity import RUNTIME_VERSION_FILE
from package_manager import PackageManager
from prettytable import PrettyTable
from qdc_windows_payload import prepare_windows_payload, validate_windows_results
from qualcomm_device_cloud_sdk import Client
from qualcomm_device_cloud_sdk.api.artifacts import (
    post_artifacts_start_upload,
    post_artifacts_uuid_continue_upload,
    post_artifacts_uuid_end_upload,
)
from qualcomm_device_cloud_sdk.api.jobs import (
    get_jobs_download_logs,
    get_jobs_job_id,
    get_jobs_job_id_logs,
    post_jobs,
    post_jobs_job_id_abort,
)
from qualcomm_device_cloud_sdk.models.artifact_type import ArtifactType
from qualcomm_device_cloud_sdk.models.artifact_type_0 import ArtifactType0
from qualcomm_device_cloud_sdk.models.create_job_type_0 import CreateJobType0
from qualcomm_device_cloud_sdk.models.error_message_type_0 import ErrorMessageType0
from qualcomm_device_cloud_sdk.models.job_logs_type_0 import JobLogsType0
from qualcomm_device_cloud_sdk.models.job_mode import JobMode
from qualcomm_device_cloud_sdk.models.job_result import JobResult
from qualcomm_device_cloud_sdk.models.job_state import JobState
from qualcomm_device_cloud_sdk.models.job_submission_parameter import JobSubmissionParameter
from qualcomm_device_cloud_sdk.models.job_type import JobType
from qualcomm_device_cloud_sdk.models.job_type_0 import JobType0
from qualcomm_device_cloud_sdk.models.log_upload_status import LogUploadStatus
from qualcomm_device_cloud_sdk.models.post_artifacts_uuid_continue_upload_body import (
    PostArtifactsUuidContinueUploadBody,
)
from qualcomm_device_cloud_sdk.models.test_framework import TestFramework
from qualcomm_device_cloud_sdk.types import File, Response, Unset

REPO_ROOT = Path(__file__).parent.parent.parent.parent.absolute()

ORT_ANDROID_ARCHIVE = REPO_ROOT / "build" / "onnxruntime-tests-android-aarch64.zip"
ORT_QLI_ARCHIVE = REPO_ROOT / "build" / "onnxruntime-tests-linux-aarch64_oe_gcc11_2.zip"
ORT_TEST_WIN_ARM64 = REPO_ROOT / "build" / "onnxruntime-tests-windows-arm64.zip"


#
# Test Definitions
#


class Platform(Enum):
    ANDROID = 1
    QUALCOMM_LINUX = 2
    WINDOWS = 3


class TestDevice(NamedTuple):
    device_id: str
    device_name: str


class TestConfig(NamedTuple):
    test_name: str
    platform: Platform
    devices: list[TestDevice]

    def get_device_ids(self) -> list[str]:
        ids = []
        for d in self.devices:
            ids.append(d.device_id)
        return ids


# fmt: off
QDC_TESTS = [
    TestConfig("QLI Device", Platform.QUALCOMM_LINUX, [
        TestDevice("3695434", "Kodiak QCS6490"),
    ]),
    TestConfig("Mobile Device", Platform.ANDROID, [
        TestDevice("3625030", "Lanai SM8650"),
        TestDevice("3700521", "Pakala SM8750"),
        TestDevice("3922779", "Kaanapali SM8850"),
    ]),
    TestConfig("Windows on Snapdragon", Platform.WINDOWS, [
        # We have a Hamoa CI machine so we don't enable it in QDC.
        # TestDevice("3625029", "Hamoa SC8380XP"),
        TestDevice("3922782", "Glymur SC8480XP"),
    ]),
]
# fmt: on

#
# Requests & Retries
#


# Will sleep {backoff factor} * (2 ** ({number of previous retries})) seconds
BACKOFF_FACTOR = 0.75
# Try 6 times total, for a max total delay of about 20s
MAX_TRIES = 6


def retry_with_backoff():
    """
    Decorator for retrying calls to web services.
    """

    def wrapper(func):
        @backoff.on_exception(
            wait_gen=backoff.expo,
            exception=(
                requests.exceptions.ConnectionError,
                requests.exceptions.Timeout,
            ),
            max_tries=MAX_TRIES,
        )
        @backoff.on_predicate(
            wait_gen=backoff.expo,
            max_tries=MAX_TRIES,
            predicate=lambda response: response.status_code
            in [
                429,  # Too many requests
                500,  # Internal Server Error
                502,  # Bad Gateway
                503,  # Service Unavailable
                504,  # Gateway Timeout
            ],
        )
        @functools.wraps(func)
        def inner(*args, **kwargs):
            return func(*args, **kwargs)

        return inner

    return wrapper


class RetryingSessionWithTimeout(requests.Session):
    @retry_with_backoff()
    def request(self, *args, **kwargs):
        # Our webserver is configured to timeout requests after 25 seconds,
        # so we specify a slightly higher max timeout for all requests.
        # By default, requests waits forever.
        # https://requests.readthedocs.io/en/latest/user/quickstart/#timeouts
        default_kwargs = {"timeout": 28}

        return super().request(*args, **{**default_kwargs, **kwargs})


def create_session():
    return RetryingSessionWithTimeout()


#
# Runs
#


class RunStatus(Enum):
    UNKNOWN = 0
    PENDING = 1
    RUNNING = 2
    SUCCESS = 3
    FAILED = 4
    ABORTED = 5


class Run(ABC):
    def __init__(self, test_name: str, url: str):
        self.test_name = test_name
        self.status = RunStatus.UNKNOWN
        self.url = url

    def is_done(self):
        return self.status in [RunStatus.SUCCESS, RunStatus.FAILED, RunStatus.ABORTED]

    def needs_cleanup(self) -> bool:
        return not self.is_done()

    @abstractmethod
    def abort(self) -> None:
        pass

    @abstractmethod
    def poll(self) -> None:
        pass

    @abstractmethod
    def get_farm_name(self) -> str:
        pass


class TestRuns:
    def __init__(self) -> None:
        self._runs: list[Run] = []

    def abort(self) -> None:
        for run in self._runs:
            if run.needs_cleanup():
                try:
                    run.abort()
                except Exception:
                    logging.exception("Failed to abort %s", run.test_name)

    def add_run(self, run: Run) -> None:
        self._runs.append(run)

    def has_pending_tasks(self) -> bool:
        return any(not run.is_done() for run in self._runs)

    def success(self) -> bool:
        return bool(self._runs) and all(run.status == RunStatus.SUCCESS for run in self._runs)

    def poll_runs(self) -> None:
        for run in self._runs:
            if not run.is_done():
                run.poll()
                timestr = time.strftime("%H:%M:%S")
                logging.info(f"[{timestr}] {run.test_name} - {run.status.name}")

    def get_status_table(self) -> PrettyTable:
        table = PrettyTable()
        table.align = "l"
        table.field_names = [
            "Farm",
            "Test",
            "Status",
        ]
        for run in self._runs:
            table.add_row(
                [
                    run.get_farm_name(),
                    run.test_name,
                    run.status.name,
                ]
            )
        return table

    def get_failure_urls(self) -> PrettyTable:
        table = PrettyTable()
        table.align = "l"
        table.field_names = [
            "Test",
            "URL",
        ]

        for run in self._runs:
            if run.status != RunStatus.SUCCESS:
                table.add_row([run.test_name, run.url])
        return table


#
# QDC runner & friends
#


class QdcClient:
    _QDC_PROD_API_URL = "https://api.qualcomm.com/devicecloud/v2"

    def __init__(self, api_url: str | None, on_behalf_of: str | None):
        api_token = os.environ["QDC_API_TOKEN"]

        if not api_url or len(api_url) == 0:
            self.api_url = self._QDC_PROD_API_URL
        else:
            self.api_url = api_url

        qdc_headers = {
            "X-QCOM-AppName": "ONNX QNN EP unit tests",
            "X-QCOM-ClientType": "Python",
            "X-QCOM-TracingId": str(uuid.uuid4()),
            "X-QCOM-TokenType": "apikey",
            "Authorization": api_token,
        }

        if on_behalf_of is not None:
            qdc_headers["X-QCOM-OnBehalfOf"] = on_behalf_of

        self._client = Client(base_url=self.api_url, headers=qdc_headers)
        # Cancellation must not inherit the SDK's unlimited default timeout or
        # the normal six-attempt retry policy while the workflow is shutting down.
        self._cancellation_client = Client(base_url=self.api_url, headers=qdc_headers, timeout=httpx.Timeout(5.0))

    def get_job_status(self, job_id: int, *, cancellation: bool = False) -> JobType0:
        response = (
            get_jobs_job_id.sync_detailed(job_id=job_id, client=self._cancellation_client)
            if cancellation
            else self.get_jobs_id(job_id)
        )

        if response.status_code != 200:
            raise RuntimeError(
                f"Error starting job on QDC. Response code={response.status_code}: {response.content.decode('utf-8')}"
            )

        if type(response.parsed) is not JobType0:
            raise RuntimeError("QDC jobs_id response missing required fields.")

        return response.parsed

    def get_job_url(self, job_id: int) -> str:
        if self.api_url == self._QDC_PROD_API_URL:
            return f"https://qdc.qualcomm.com/#/reports/job/automated/{job_id}"
        else:
            return "User overridden API endpoint provided; unknown job URL"

    def download_logs(self, job_id: int, log_dir: Path) -> None:
        # Only collect logs whose names contain these:
        partial_names = [
            ".results.txt",
            ".results.xml",
            "_stdout.txt",
            "test_dbg.stdout",
            ".log",
        ]

        all_job_log_names = self._get_full_job_log_names(job_id)
        desired_job_log_names = [PurePosixPath(n) for n in all_job_log_names if any(p in n for p in partial_names)]
        logging.info(f"Job produced {len(all_job_log_names)} logs, {len(desired_job_log_names)} are interesting.")

        log_dir.mkdir(parents=True, exist_ok=True)
        for qdc_log_path in desired_job_log_names:
            local_log_path = log_dir / PurePosixPath(qdc_log_path).name
            self._download_log(qdc_log_path, local_log_path)

    @retry_with_backoff()
    def post_artifacts_startupload(self, *args, **kwargs) -> Response["ArtifactType0 | None"]:
        result = post_artifacts_start_upload.sync_detailed(
            client=self._client,
            *args,  # noqa: B026
            **kwargs,
        )
        if isinstance(result, ErrorMessageType0):
            raise RuntimeError(result.message)
        return result  # type: ignore[return-value]

    def abort_job(self, *args, **kwargs) -> Response["JobType0 | None"]:
        result = post_jobs_job_id_abort.sync_detailed(
            client=self._cancellation_client,
            *args,  # noqa: B026
            **kwargs,
        )
        if isinstance(result.parsed, ErrorMessageType0):
            raise RuntimeError(result.parsed.message)
        return result  # type: ignore[return-value]

    @retry_with_backoff()
    def post_artifacts_uuid_endupload(self, *args, **kwargs) -> Response["ArtifactType0 | None"]:
        result = post_artifacts_uuid_end_upload.sync_detailed(
            client=self._client,
            *args,  # noqa: B026
            **kwargs,
        )
        if isinstance(result, ErrorMessageType0):
            raise RuntimeError(result.message)
        return result  # type: ignore[return-value]

    @retry_with_backoff()
    def post_artifacts_uuid_continueupload(self, *args, **kwargs) -> Response["ArtifactType0 | None"]:
        result = post_artifacts_uuid_continue_upload.sync_detailed(
            client=self._client,
            *args,  # noqa: B026
            **kwargs,
        )
        if isinstance(result, ErrorMessageType0):
            raise RuntimeError(result.message)
        return result  # type: ignore[return-value]

    @retry_with_backoff()
    def post_jobs(self, *args, **kwargs) -> Response["JobType0 | None"]:
        result = post_jobs.sync_detailed(
            client=self._client,
            *args,  # noqa: B026
            **kwargs,
        )
        if isinstance(result, ErrorMessageType0):
            raise RuntimeError(result.message)
        return result  # type: ignore[return-value]

    @retry_with_backoff()
    def get_jobs_id(self, *args, **kwargs) -> Response["JobType0 | None"]:
        result = get_jobs_job_id.sync_detailed(
            client=self._client,
            *args,  # noqa: B026
            **kwargs,
        )
        if isinstance(result, ErrorMessageType0):
            raise RuntimeError(result.message)
        return result  # type: ignore[return-value]

    def _download_log(self, qdc_log_path: PurePosixPath, local_log_path: Path) -> None:
        logging.info(f"Downloading QDC log {qdc_log_path} to {local_log_path}.")
        download_response = self._download_zipped_log(qdc_log_path)
        if download_response.status_code != 200:
            raise RuntimeError(
                f"Cannot download log file. Response code={download_response.status_code}: {download_response.content.decode('utf-8')}"
            )

        # QDC artifacts are returned in zip files.
        with tempfile.NamedTemporaryFile(suffix="log.zip") as zip_file:
            zip_path = Path(zip_file.name)
            logging.debug(f"Saving zipped log contents to {zip_path}.")
            zip_file.write(download_response.content)

            logging.debug(f"Extracting log archive to {local_log_path}.")
            with zipfile.ZipFile(zip_file, "r") as archive:
                archive.extractall(local_log_path.parent)

    @retry_with_backoff()
    def _download_zipped_log(self, qdc_log_path: PurePosixPath) -> Response[File]:
        result = get_jobs_download_logs.sync_detailed(client=self._client, path=str(qdc_log_path))
        if isinstance(result, ErrorMessageType0):
            raise RuntimeError(result.message)
        if result is None:
            raise RuntimeError("get_jobs_downloadlogs returned None")
        return result  # type: ignore[return-value]

    @retry_with_backoff()
    def _get_job_log_list(self, job_id: int) -> Response[list["JobLogsType0 | None"]]:
        result = get_jobs_job_id_logs.sync_detailed(job_id=job_id, client=self._client)
        if isinstance(result, ErrorMessageType0):
            raise RuntimeError(result.message)
        return result  # type: ignore[return-value]

    def _get_full_job_log_names(self, job_id: int) -> list[str]:
        @backoff.on_predicate(
            backoff.constant,
            lambda status: status in (LogUploadStatus.INPROGRESS, LogUploadStatus.NOLOGS),
            max_time=60 * 10,
            interval=5,
        )
        def _get_final_log_status(job_id: int) -> LogUploadStatus:
            log_status = self.get_job_status(job_id).log_upload_status
            assert not isinstance(log_status, Unset)
            return log_status

        log_status = _get_final_log_status(job_id)
        if log_status != LogUploadStatus.COMPLETED:
            return []

        response = self._get_job_log_list(job_id)
        if response.status_code != 200:
            raise RuntimeError(
                f"Error getting job logs. Response code={response.status_code}: {response.content.decode('utf-8')}",
            )

        log_list = response.parsed
        if log_list is None:
            raise RuntimeError("Error getting job logs. Job logs response does not contain the required fields.")
        return [lf.filename for lf in log_list if lf is not None and isinstance(lf.filename, str)]


class QdcRunner:
    class QdcJobConfig(NamedTuple):
        upload_uuids: list[str]
        test_framework: TestFramework
        entry_script: str | None

    def __init__(
        self,
        test_name: str,
        on_behalf_of: str | None,
        log_dir: Path | None,
        test_runs: TestRuns,
        api_url: str,
        enable_platforms: list[Platform],
        override_android_id: str,
        override_qli_id: str,
        override_windows_id: str,
        android_archive: Path,
        qli_archive: Path,
        windows_archive: Path,
        job_timeout_minutes: int = 30,
        queue_timeout_minutes: int = 45,
    ):
        logging.info("Initializing QDC test runner for project.")
        self._client = QdcClient(api_url, on_behalf_of)
        self._test_name = test_name
        self._log_dir = log_dir
        self._job_timeout_minutes = job_timeout_minutes
        self.queue_timeout_seconds = queue_timeout_minutes * 60

        enable_android = len(enable_platforms) == 0 or Platform.ANDROID in enable_platforms
        enable_qli = len(enable_platforms) == 0 or Platform.QUALCOMM_LINUX in enable_platforms
        enable_windows = len(enable_platforms) == 0 or Platform.WINDOWS in enable_platforms
        have_override = override_android_id or override_qli_id or override_windows_id

        self._job_config = {}

        if (not have_override or override_android_id) and enable_android:
            apk_test_pkg_uuid = self._upload_artifact(android_archive, ArtifactType.TESTSCRIPT)
            self._job_config[Platform.ANDROID] = QdcRunner.QdcJobConfig([apk_test_pkg_uuid], TestFramework.APPIUM, None)

        if (not have_override or override_qli_id) and enable_qli:
            qli_test_uuid = self._upload_artifact(qli_archive, ArtifactType.TESTSCRIPT)
            self._job_config[Platform.QUALCOMM_LINUX] = QdcRunner.QdcJobConfig(
                [qli_test_uuid], TestFramework.APPIUM, None
            )

        if (not have_override or override_windows_id) and enable_windows:
            windows_test_uuid = self._upload_artifact(windows_archive, ArtifactType.TESTSCRIPT)
            self._job_config[Platform.WINDOWS] = QdcRunner.QdcJobConfig(
                [windows_test_uuid],
                TestFramework.POWERSHELL,
                "C:\\Temp\\TestContent\\bootstrap.ps1",
            )

        if override_android_id and enable_android:
            self._schedule_tests(
                test_runs,
                [
                    TestConfig(
                        "Override Android",
                        Platform.ANDROID,
                        [TestDevice(override_android_id, override_android_id)],
                    )
                ],
            )
        if override_qli_id and enable_qli:
            self._schedule_tests(
                test_runs,
                [
                    TestConfig(
                        "Override Qualcomm Linux",
                        Platform.QUALCOMM_LINUX,
                        [TestDevice(override_qli_id, override_qli_id)],
                    )
                ],
            )
        if override_windows_id and enable_windows:
            self._schedule_tests(
                test_runs,
                [
                    TestConfig(
                        "Override Windows",
                        Platform.WINDOWS,
                        [TestDevice(override_windows_id, override_windows_id)],
                    )
                ],
            )
        if not have_override:
            tests = QDC_TESTS
            if enable_platforms is not None and len(enable_platforms) > 0:
                tests = [t for t in tests if t.platform in enable_platforms]
            self._schedule_tests(test_runs, tests)

    def _finish_run(self, job_id: int, platform: Platform, status: RunStatus) -> RunStatus:
        if self._log_dir is not None:
            log_dir = Path(str(self._log_dir).replace("%p", platform.name.lower()))
            if status != RunStatus.ABORTED:
                if platform == Platform.WINDOWS:
                    # Recursive report publishing already supports per-job directories.
                    # Never validate reports left by a different job or a partial retry.
                    log_dir /= str(job_id)
                    if log_dir.exists():
                        shutil.rmtree(log_dir)
                logging.info(f"Downloading log files to {log_dir}.")
                if platform == Platform.WINDOWS:
                    try:
                        self._client.download_logs(job_id, log_dir)
                        validate_windows_results(log_dir)
                    except Exception as error:
                        logging.error("%s", error)
                        return RunStatus.FAILED
                else:
                    self._client.download_logs(job_id, log_dir)
            return status

        if platform == Platform.WINDOWS and status == RunStatus.SUCCESS:
            logging.error("Windows QDC requires downloaded JUnit reports to verify device execution.")
            return RunStatus.FAILED
        return status

    def _schedule_tests(self, test_runs: TestRuns, tests: list[TestConfig]) -> None:
        logging.info("Scheduling QDC tests.")
        for test in tests:
            device = random.choice(test.devices)

            run = self._schedule_test(
                f"{self._test_name}: {test.test_name} - {device.device_name}",
                device.device_id,
                test.platform,
            )
            test_runs.add_run(run)

    def _upload_artifact(self, artifact_filename: Path, artifact_type: ArtifactType) -> str:
        def check_http_response(response: Response["ArtifactType0 | None"]) -> None:
            if response.status_code == 200:
                return

            raise RuntimeError(
                f"Error uploading artifact to QDC. Response code={response.status_code}: {response.content.decode('utf-8')}"
            )

        logging.info(f"Starting QDC artifact upload: {artifact_filename}.")

        # start upload
        response = self._client.post_artifacts_startupload(
            artifact_type=artifact_type,
            filename=f"{uuid.uuid4()}-{artifact_filename.name}",
        )
        check_http_response(response)

        if type(response.parsed) is not ArtifactType0:
            raise RuntimeError("QDC startupload response missing required fields.")
        artifact_upload_uuid = str(response.parsed.uuid)

        logging.info(f"Starting QDC upload for artifact={artifact_upload_uuid}.")

        # "continue" upload
        self._upload_artifact_continue_helper(artifact_filename, artifact_upload_uuid)

        # end upload
        response = self._client.post_artifacts_uuid_endupload(uuid=artifact_upload_uuid)
        check_http_response(response)

        logging.info(f"Finished QDC upload for artifact={artifact_upload_uuid}.")

        return artifact_upload_uuid

    def _upload_artifact_continue_helper(
        self,
        artifact_filename: Path,
        artifact_uuid: str,
    ) -> None:
        # This code is based on modified sample code provided by QDC.
        # QDC is going to beef up the client to simplify this from our perspective, so this
        # will be a short-lived function.

        def _do_upload(
            artifact_upload_uuid: str,
            buffer,
            offset: int,
            part: int,
            size: int,
        ):
            return self._client.post_artifacts_uuid_continueupload(
                uuid=artifact_upload_uuid,
                body=PostArtifactsUuidContinueUploadBody(
                    file=File(
                        payload=buffer,
                        file_name="artifact.zip",
                        mime_type="application/x-zip",
                    )
                ),
                offset=offset,
                part=part,
                size=size,
            )

        # This should be 10*1024*1024, but there's some problem on the mock API server that rejects the max size.
        CHUNK_SIZE_IN_BYTES = 10000000  # noqa: N806
        NUM_PARALLEL_CHUNK_TASKS = 4  # noqa: N806

        last_successfully_uploaded_chunks: list[int] = []

        # Chunk file & upload
        index = 0
        has_more_chunks_to_upload = True
        part = 1
        bad_request = False

        with open(artifact_filename, "rb") as file:
            while has_more_chunks_to_upload and not bad_request:
                chunk_upload_tasks: list[concurrent.futures.Future] = []
                with concurrent.futures.ThreadPoolExecutor(max_workers=NUM_PARALLEL_CHUNK_TASKS) as executor:
                    while len(chunk_upload_tasks) < NUM_PARALLEL_CHUNK_TASKS:
                        buffer = file.read(CHUNK_SIZE_IN_BYTES)

                        # Create local variables in the loop to avoid race condition where part and index get updated
                        # before being passed on to newly created Task.
                        _part = part
                        _index = index
                        size = len(buffer)

                        if not buffer:
                            has_more_chunks_to_upload = False
                            break

                        # Skip the part if its already uploaded in prev attempts
                        if len(last_successfully_uploaded_chunks) > 0 and _part in last_successfully_uploaded_chunks:
                            logging.info(f"QDC continueupload: data for chunk #{_part} is already uploaded.")
                        else:
                            logging.info(
                                f"QDC continueupload: creating a task to upload chunk #{_part}, offset={_index}, size={size}."
                            )
                            chunk_upload_tasks.append(
                                executor.submit(
                                    _do_upload,
                                    artifact_uuid,
                                    buffer,
                                    _index,
                                    _part,
                                    size,
                                )
                            )

                            if size < CHUNK_SIZE_IN_BYTES:
                                has_more_chunks_to_upload = False
                                break

                        part += 1
                        index += size

                    if len(chunk_upload_tasks) > 0:
                        # Wait for tasks to finish
                        for chunk_task in chunk_upload_tasks:
                            r = chunk_task.result()
                            if not r:
                                raise RuntimeError("Error uploading to QDC.")
                            elif r.status_code != 200:
                                raise RuntimeError(f"Error uploading to QDC: status code={r.status_code}.")

    def _schedule_test(self, test_name: str, device_id: str, platform: Platform) -> Run:
        qdc_job_payload = CreateJobType0(
            target_id=device_id,
            job_name=test_name[:32],
            external_job_id=test_name[:32],
            job_type=JobType.AUTOMATED,
            job_mode=JobMode.APPLICATION,
            timeout_in_minutes=self._job_timeout_minutes,
            test_framework=self._job_config[platform].test_framework,
            job_artifacts=self._job_config[platform].upload_uuids,
            job_parameters=[JobSubmissionParameter.WIFIENABLED],
        )

        entry_script = self._job_config[platform].entry_script
        if entry_script:
            qdc_job_payload.entry_script = entry_script

        response = self._client.post_jobs(body=qdc_job_payload)

        if response.status_code != 200:
            response_content = response.content.decode("utf-8")
            raise RuntimeError(
                f"Error starting job '{test_name}' on QDC. Response code={response.status_code}: {response_content}"
            )

        if type(response.parsed) is not JobType0 or not response.parsed.job_id:
            raise RuntimeError("QDC jobs response missing required fields.")

        job_id = response.parsed.job_id
        job_url = self._client.get_job_url(job_id)
        logging.info(f"Started QDC job id={job_id}: {test_name}.")
        logging.info(f"  Job URL: {job_url}")

        return QdcRun(self, platform, test_name, job_id, job_url)

    def abort_run(self, job_id: int) -> None:
        deadline = time.monotonic() + 60
        terminal_states = (JobState.CANCELED, JobState.COMPLETED)
        if self._client.get_job_status(job_id, cancellation=True).state in terminal_states:
            return
        response = self._client.abort_job(job_id)
        if not 200 <= response.status_code < 300:
            raise RuntimeError(f"QDC cancellation failed: job={job_id}, HTTP={response.status_code}")
        if isinstance(response.parsed, ErrorMessageType0):
            raise RuntimeError(response.parsed.message)
        while time.monotonic() < deadline:
            if self._client.get_job_status(job_id, cancellation=True).state in terminal_states:
                return
            remaining = deadline - time.monotonic()
            if remaining > 0:
                time.sleep(min(2.0, remaining))
        raise TimeoutError(f"Termination not confirmed for QDC job {job_id}")

    def get_run_status(self, job_id: int, platform: Platform) -> RunStatus:
        # Approximate mapping of state and result
        #
        # JobState                                      JobResult
        # -------------------------------------------------------------------------
        # Submitted, Dispatched, Running, Setup     Pending
        # Completed                                 Successful, Unsuccessful, Error
        # Aborted                                   Aborted

        job_status = self._client.get_job_status(job_id)

        result = job_status.result
        state = job_status.state

        if state == JobState.UNDEFINED:
            return RunStatus.UNKNOWN
        elif state in [JobState.DISPATCHED, JobState.SUBMITTED]:
            return RunStatus.PENDING
        elif state in [JobState.RUNNING, JobState.SETUP]:
            return RunStatus.RUNNING
        elif state == JobState.COMPLETED and result == JobResult.SUCCESSFUL:
            logging.info("Job succeeded.")
            return self._finish_run(job_id, platform, RunStatus.SUCCESS)
        elif state == JobState.CANCELED:
            return RunStatus.ABORTED

        logging.warning(f"Job failed with status {state}.")
        return self._finish_run(job_id, platform, RunStatus.FAILED)


class QdcRun(Run):
    def __init__(
        self,
        runner: QdcRunner,
        platform: Platform,
        test_name: str,
        job_id: int,
        url: str,
    ):
        super().__init__(test_name, url)
        self.platform = platform
        self.runner = runner
        self.job_id = job_id
        self._submitted_at = time.monotonic()
        self.remote_terminal_confirmed = False

    def needs_cleanup(self) -> bool:
        return not self.remote_terminal_confirmed

    def abort(self) -> None:
        logging.warning(f"Aborting {self.test_name}")
        self.runner.abort_run(self.job_id)
        self.remote_terminal_confirmed = True
        if not self.is_done():
            self.status = RunStatus.ABORTED

    def poll(self) -> None:
        self.status = self.runner.get_run_status(self.job_id, self.platform)
        if self.is_done():
            self.remote_terminal_confirmed = True
        if self.status in (RunStatus.PENDING, RunStatus.UNKNOWN):
            if time.monotonic() - self._submitted_at > self.runner.queue_timeout_seconds:
                logging.error("QDC queue timeout for %s", self.test_name)
                self.status = RunStatus.FAILED
                try:
                    self.abort()
                except Exception:
                    logging.exception("Queue-timeout cancellation failed for %s; cleanup will retry", self.test_name)

    def get_farm_name(self) -> str:
        return "QDC"


# Caution: this class can also be found in qcom/ep_build/util.py. Consider copying any edits.
class TemporarySignalHandler:
    def __init__(self, handler: Callable[[int, FrameType | None], None], signum: int = signal.SIGINT) -> None:
        self.__signum = signum
        self.__handler = handler

    def __enter__(self) -> None:
        self.__prev_handler = signal.getsignal(self.__signum)
        signal.signal(self.__signum, self.__handler)

    def __exit__(self, exc_type, exc_value, exc_tb) -> None:
        try:
            signal.signal(self.__signum, self.__prev_handler)
        except Exception as e:
            logging.warning(f"Failed to restore signal handler: {e}")


#
# Main interface
#


class RunnerCli:
    def __init__(self) -> None:
        parser = argparse.ArgumentParser(description="Device Farm test runner.")
        parser.add_argument("--config", choices=("Release", "Debug", "RelWithDebInfo"), default="Release")
        parser.add_argument("--windows-test-mode", choices=("smoke", "full"), default="full")
        parser.add_argument("--windows-internal-symbols", action="store_true")
        parser.add_argument(
            "--windows-archive", type=Path, help="Override the Windows build artifact for a local QDC run."
        )
        parser.add_argument("--job-timeout-minutes", type=int, default=30)
        parser.add_argument("--queue-timeout-minutes", type=int, default=45)
        parser.add_argument(
            "--enable-platforms",
            action="store",
            help="Only run tests on these platforms.",
            nargs="+",
            type=lambda p: Platform[p.upper()],
            default=[],
        )
        parser.add_argument(
            "--name",
            action="store",
            help="Test name.",
            required=False,
            default="localtest",
        )
        parser.add_argument(
            "--log-dir",
            action="store",
            type=Path,
            help="If specified, download QDC logs to this directory. %p is expanded to platform name.",
            required=False,
        )
        parser.add_argument(
            "--on-behalf-of",
            action="store",
            help="Set X-QCOM-OnBehalfOf header to QDC job submission request.",
            required=False,
        )
        parser.add_argument(
            "--qdc-api-url",
            action="store",
            help="QDC API URL.",
            required=False,
        )
        parser.add_argument(
            "--qdc-android-id",
            action="store",
            help="Run a QDC test using the specified Android device device ID.",
            required=False,
        )
        parser.add_argument(
            "--qdc-qli-id",
            action="store",
            help="Run a QDC test using the specified QLI device device ID.",
            required=False,
        )
        parser.add_argument(
            "--qdc-qli-custom-op-htp-arch",
            type=int,
            choices=supported_custom_op_arches(),
            help="Require CustomOp AOT on the supported Linux device selected by --qdc-qli-id.",
        )
        parser.add_argument(
            "--qdc-windows-id",
            action="store",
            help="Run a QDC test using the specified Windows device device ID.",
            required=False,
        )
        parser.add_argument(
            "--append-android-package",
            metavar="PACKAGE:SUBDIR",
            type=str,
            action="store",
            help="Append the contents of this package to the Android test archive in the given subdirectory.",
            required=False,
        )
        parser.add_argument(
            "--append-qli-package",
            metavar="PACKAGE:SUBDIR",
            type=str,
            action="store",
            help="Append the contents of this package to the QLI test archive in the given subdirectory.",
            required=False,
        )
        parser.add_argument(
            "--append-windows-package",
            metavar="PACKAGE:SUBDIR",
            type=str,
            action="store",
            help="Append the contents of this package to the Windows test archive in the given subdirectory.",
            required=False,
        )
        parser.add_argument(
            "--testdata-archive",
            type=Path,
            help="Path to onnxruntime-testdata.{zip,tar.bz2}; if set, its 4 handles are merged into each per-platform archive.",
            required=False,
            default=None,
        )
        args = parser.parse_args()
        if args.job_timeout_minutes <= 0 or args.queue_timeout_minutes <= 0:
            parser.error("QDC timeouts must be positive.")
        self.config = args.config
        self.windows_test_mode = args.windows_test_mode
        self.windows_internal_symbols = args.windows_internal_symbols
        self.windows_archive = args.windows_archive
        self.job_timeout_minutes = args.job_timeout_minutes
        self.queue_timeout_minutes = args.queue_timeout_minutes

        provided_name = args.name[:100].replace("/", "_")

        # use a generous substring to avoid max test and upload name of 256 characters.
        unique_name = time.strftime("%Y%m%d%H%M%S")
        self.test_name = f"ORT-{provided_name}-{unique_name}"
        self.log_dir: Path | None = args.log_dir
        self.on_behalf_of: str | None = args.on_behalf_of

        self.enable_platforms: list[Platform] = args.enable_platforms
        self.qdc_api_url: str = args.qdc_api_url
        self.qdc_android_id: str = args.qdc_android_id
        self.qdc_qli_id: str = args.qdc_qli_id
        self.qli_custom_op_htp_arch: int | None = args.qdc_qli_custom_op_htp_arch
        if self.qli_custom_op_htp_arch is not None and not self.qdc_qli_id:
            raise ValueError("Linux CustomOp requires an explicit supported device via --qdc-qli-id")
        self.qdc_windows_id: str = args.qdc_windows_id

        self.append_android_package: str = args.append_android_package
        self.append_qli_package: str = args.append_qli_package
        self.append_windows_package: str = args.append_windows_package
        self.testdata_archive: Path | None = args.testdata_archive

        logging.info(f"Initialized runner. Test name prefix={self.test_name}")

    def _resolve_testdata_archive(self) -> "Path | None":
        """Resolve the testdata archive path, probing both .zip and .tar.bz2 formats.

        Returns the path if found in either format, or None with a warning if missing.
        Handles the case where a Linux runner downloads .tar.bz2 but the QdcTestsTask
        hardcodes the .zip path.
        """
        if self.testdata_archive is None:
            return None
        if self.testdata_archive.exists():
            return self.testdata_archive
        # Probe the alternate format (.zip <-> .tar.bz2).
        name = self.testdata_archive.name
        if name.endswith(".tar.bz2"):
            alt = self.testdata_archive.parent / (name[: -len(".tar.bz2")] + ".zip")
        elif name.endswith(".zip"):
            alt = self.testdata_archive.parent / (name[: -len(".zip")] + ".tar.bz2")
        else:
            alt = None
        if alt is not None and alt.exists():
            logging.info("Testdata archive %s not found; using %s instead", self.testdata_archive, alt)
            return alt
        logging.warning(
            "Testdata archive not found at %s (or alternate format) — testdata will NOT be merged into the QDC payload",
            self.testdata_archive,
        )
        return None

    def run(self) -> bool:
        test_runs = TestRuns()

        android_archive = ORT_ANDROID_ARCHIVE
        qli_archive = ORT_QLI_ARCHIVE
        windows_archive = ORT_TEST_WIN_ARM64
        if self.windows_internal_symbols or self.config != "Release":
            platform = "windows-arm64-internal-symbols" if self.windows_internal_symbols else "windows-arm64"
            config_prefix = "" if self.config == "Release" else f"{self.config}-"
            windows_archive = REPO_ROOT / "build" / f"onnxruntime-tests-{config_prefix}{platform}.zip"
        if self.windows_archive is not None:
            windows_archive = self.windows_archive

        # If you change this temp dir's prefix, please also update the QDC CI job, which attempts to clean
        # up after us if we're killed and don't do it outselves.
        testdata_archive = self._resolve_testdata_archive()
        with tempfile.TemporaryDirectory(prefix="QdcRunner-") as tmpdir:
            if android_archive.exists() and (not self.enable_platforms or Platform.ANDROID in self.enable_platforms):
                android_archive = self.__append_package(
                    android_archive,
                    Path(tmpdir),
                    self.append_android_package,
                    Platform.ANDROID,
                    testdata_archive=testdata_archive,
                    target_platform_for_testdata="android-aarch64",
                )
            if qli_archive.exists() and (not self.enable_platforms or Platform.QUALCOMM_LINUX in self.enable_platforms):
                qli_archive = self.__append_package(
                    qli_archive,
                    Path(tmpdir),
                    self.append_qli_package,
                    Platform.QUALCOMM_LINUX,
                    testdata_archive=testdata_archive,
                    target_platform_for_testdata="linux-aarch64_oe_gcc11_2",
                    custom_op_htp_arch=self.qli_custom_op_htp_arch,
                )
            if windows_archive.exists() and (not self.enable_platforms or Platform.WINDOWS in self.enable_platforms):
                if testdata_archive is None:
                    raise FileNotFoundError("Windows QDC testing requires --testdata-archive.")
                if self.append_windows_package is not None:
                    windows_archive = self.__append_package(
                        windows_archive,
                        Path(tmpdir),
                        self.append_windows_package,
                        None,
                    )
                windows_archive = prepare_windows_payload(
                    windows_archive,
                    Path(tmpdir) / "windows",
                    testdata_archive,
                    config=self.config,
                    test_mode=self.windows_test_mode,
                    internal_symbols=self.windows_internal_symbols,
                )

            def cancel(sig: int, frame: FrameType | None) -> None:
                raise SystemExit(128 + sig)

            with (
                TemporarySignalHandler(cancel),
                TemporarySignalHandler(cancel, signal.SIGTERM),
            ):
                try:
                    QdcRunner(
                        self.test_name,
                        self.on_behalf_of,
                        self.log_dir,
                        test_runs,
                        self.qdc_api_url,
                        self.enable_platforms,
                        self.qdc_android_id,
                        self.qdc_qli_id,
                        self.qdc_windows_id,
                        android_archive,
                        qli_archive,
                        windows_archive,
                        self.job_timeout_minutes,
                        self.queue_timeout_minutes,
                    )
                    logging.info(f"Initialized runner. Test name prefix={self.test_name}")

                    while test_runs.has_pending_tasks():
                        test_runs.poll_runs()
                        time.sleep(10)
                finally:
                    test_runs.abort()

        print()
        print(test_runs.get_status_table())

        if not test_runs.success():
            print()
            print("Some jobs failed.")
            print(test_runs.get_failure_urls())
            return False

        return True

    @classmethod
    def __add_appium(cls, archive_path: Path, platform: Platform, custom_op_htp_arch: int | None = None) -> None:
        logging.info(f"Adding appium to {archive_path}.")
        cls.__add_directory(archive_path, REPO_ROOT / "qcom" / "scripts" / "linux" / "appium" / "tests", Path("tests"))
        cls.__add_file(
            archive_path, REPO_ROOT / "qcom" / "scripts" / "linux" / "appium" / "pytest.ini", Path("pytest.ini")
        )
        cls.__add_file(
            archive_path,
            REPO_ROOT / "qcom" / "scripts" / "linux" / "appium" / "requirements.txt",
            Path("requirements.txt"),
        )

        if platform == Platform.ANDROID:
            config_jsonc = "android-aarch64.jsonc"
        elif platform == Platform.QUALCOMM_LINUX:
            config_jsonc = "linux-aarch64_oe_gcc11_2.jsonc"
        else:
            raise ValueError(f"Unknown platform {platform}.")
        config_file = REPO_ROOT / "qcom" / "scripts" / "linux" / "appium" / "configs" / config_jsonc
        if custom_op_htp_arch is None:
            cls.__add_file(archive_path, config_file, Path("test_config.jsonc"))
        else:
            if platform != Platform.QUALCOMM_LINUX or custom_op_htp_arch not in supported_custom_op_arches():
                raise ValueError("CustomOp cohort must select a supported Linux HTP architecture")
            context_root = os.environ.get("ORT_QNN_UDO_CONTEXT_DIR")
            if not context_root:
                raise ValueError("Linux CustomOp AOT requires test-generated contexts in ORT_QNN_UDO_CONTEXT_DIR")
            contexts = Path(context_root)
            context = contexts / str(custom_op_htp_arch)
            if not all((context / name).is_file() for name in ("target.txt", "myadd_ctx.onnx")) or not any(
                context.glob("*.bin")
            ):
                raise ValueError(f"Missing test-generated CustomOp context for V{custom_op_htp_arch}")
            prefix = Path("build/linux-aarch64_oe_gcc11_2/Release")
            with zipfile.ZipFile(archive_path) as archive:
                identity = json.loads(archive.read(str(prefix / "custom_op/sdk-identity.json")))
            if json.loads((contexts / "sdk-identity.json").read_text()) != identity:
                raise ValueError("CustomOp test contexts and device archive must use the same QAIRT SDK")
            cls.__add_directory(archive_path, context, prefix / "custom_op_contexts" / str(custom_op_htp_arch))
            cls.__add_file(
                archive_path, contexts / "sdk-identity.json", prefix / "custom_op_contexts/sdk-identity.json"
            )
            config = config_file.read_text().replace("{", f'{{\n    "custom_op_htp_arch": {custom_op_htp_arch},', 1)
            with zipfile.ZipFile(archive_path, mode="a") as archive:
                archive.writestr("test_config.jsonc", config)

    @classmethod
    def __add_directory(cls, archive_path: Path, addendum_root: Path, prefix: Path) -> None:
        """Add a file or directory directory to an archive."""
        if not addendum_root.exists():
            raise ValueError(f"{addendum_root} does not exist.")
        for filename in addendum_root.glob("**/*"):
            file_to_archive = filename
            if filename.is_symlink():
                file_to_archive = filename.resolve()
                if filename.is_dir():
                    cls.__add_directory(archive_path, filename, prefix / filename.name)
            else:
                cls.__add_file(archive_path, file_to_archive, prefix / file_to_archive.relative_to(addendum_root))

    @classmethod
    def __add_file(cls, archive_path: Path, file_to_archive: Path, arcname: Path) -> None:
        with zipfile.ZipFile(archive_path, mode="a") as archive:
            archive.write(file_to_archive, arcname)

    @classmethod
    def __merge_testdata(
        cls,
        archive_path: Path,
        testdata_archive: Path,
        target_platform: str,
    ) -> None:
        """Re-pack the 4 handles from the testdata archive into the per-platform QDC payload."""
        with tempfile.TemporaryDirectory(prefix="QdcMergeTestdata-") as tmp:
            staging = Path(tmp)
            with zipfile.ZipFile(archive_path) as archive:
                version_name = f"build/{target_platform}/Release/{RUNTIME_VERSION_FILE}"
                runtime_version = (
                    archive.read(version_name).decode("utf-8").strip() if version_name in archive.namelist() else None
                )
            extract_to_staging(testdata_archive, staging, runtime_version)

            with zipfile.ZipFile(archive_path, mode="a") as out_zip:
                for handle, rel_template in _TESTDATA_MAPPING.items():
                    src = staging / handle
                    if not src.exists():
                        continue
                    # QDC payloads always use a flat Release/ layout regardless of build config.
                    target_prefix = rel_template.format(plat=target_platform, config="Release")
                    for p in src.glob("**/*"):
                        if p.is_file():
                            arcname = f"{target_prefix}/{p.relative_to(src).as_posix()}"
                            out_zip.write(p, arcname)

    @classmethod
    def __append_package(
        cls,
        orig_archive_path: Path,
        new_archive_dir: Path,
        package_and_subdir: str | None,
        append_appium: Platform | None,
        testdata_archive: Path | None = None,
        target_platform_for_testdata: str | None = None,
        custom_op_htp_arch: int | None = None,
    ) -> Path:
        """Add the contents of a package and/or directory into the QDC payload archive."""
        new_archive_path = new_archive_dir / orig_archive_path.name
        shutil.copyfile(orig_archive_path, new_archive_path)

        if testdata_archive is not None:
            if target_platform_for_testdata is None:
                raise ValueError("testdata_archive requires target_platform_for_testdata")
            cls.__merge_testdata(new_archive_path, testdata_archive, target_platform_for_testdata)

        if package_and_subdir is not None:
            package, subdir = package_and_subdir.split(":")
            logging.info(f"Adding contents of package {package} into payload archive's {subdir} directory.")
            pm = PackageManager(package)
            pm.install()
            cls.__add_directory(new_archive_path, pm.get_content_dir(), Path(subdir))

        if append_appium is not None:
            cls.__add_appium(new_archive_path, append_appium, custom_op_htp_arch)

        return new_archive_path


log_format = "[%(asctime)s] [qdc_runner.py] [%(levelname)s] %(message)s"
logging.basicConfig(level=logging.INFO, format=log_format, force=True)

if __name__ == "__main__":
    runner = RunnerCli()
    if not runner.run():
        logging.error("Not all tests were successful.")
        exit(1)
