# tests/test_upload_large_folder.py
from hashlib import sha256
from unittest.mock import MagicMock, Mock

import pytest

from huggingface_hub._local_folder import LocalUploadFileMetadata, LocalUploadFilePaths, get_local_upload_paths
from huggingface_hub._upload_large_folder import (
    COMMIT_SIZE_SCALE,
    MAX_FILES_PER_FOLDER,
    MAX_FILES_PER_REPO,
    LargeUploadStatus,
    _build_hacky_operation,
    _validate_upload_limits,
    _worker_job,
    upload_large_folder_internal,
)
from huggingface_hub.errors import HfHubHTTPError


@pytest.fixture
def status():
    return LargeUploadStatus(items=[])


def test_target_chunk_default(status):
    assert status.target_chunk() == COMMIT_SIZE_SCALE[1]


@pytest.mark.parametrize(
    "start_idx, success, delta_items, duration, expected_idx",
    [
        (2, False, 0, 10, 1),  # drop by one on failure
        (0, False, 0, 10, 0),  # never go below zero
        (1, True, 0, 50, 1),  # duration >= 40 --> no bump
        (1, True, -1, 30, 1),  # nb_items < threshold --> no bump
        (1, True, 0, 30, 2),  # fast enough and enough items
        (len(COMMIT_SIZE_SCALE) - 1, True, 0, 10, len(COMMIT_SIZE_SCALE) - 1),  # never exceed last index
    ],
)
def test_update_chunk_transitions(status, start_idx, success, delta_items, duration, expected_idx):
    status._chunk_idx = start_idx
    threshold = COMMIT_SIZE_SCALE[start_idx]
    nb_items = threshold + delta_items
    status.update_chunk(success=success, nb_items=nb_items, duration=duration)

    assert status._chunk_idx == expected_idx
    assert status.target_chunk() == COMMIT_SIZE_SCALE[expected_idx]


def test_build_hacky_operation_preserves_lfs_preupload_state(tmp_path):
    file_path = tmp_path / "file.bin"
    content = b"content"
    file_path.write_bytes(content)

    paths = LocalUploadFilePaths(
        path_in_repo="file.bin",
        file_path=file_path,
        lock_path=tmp_path / "file.bin.lock",
        metadata_path=tmp_path / "file.bin.metadata",
    )
    metadata = LocalUploadFileMetadata(
        size=len(content),
        sha256=sha256(content).hexdigest(),
        upload_mode="lfs",
        is_uploaded=True,
    )

    operation = _build_hacky_operation((paths, metadata))

    assert operation._is_uploaded
    assert operation.path_or_fileobj == b""


class TestCommitErrors:
    """Test how a failing commit is retried. See https://github.com/huggingface/huggingface_hub/issues/3325."""

    FORBIDDEN_ERROR = HfHubHTTPError("403 Forbidden: storage limit reached", response=Mock(status_code=403))
    SERVER_ERROR = HfHubHTTPError("500 Internal Server Error", response=Mock(status_code=500))

    @pytest.fixture
    def item(self, tmp_path):
        """A single file, hashed and ready to be committed."""
        content = b"content"
        file_path = tmp_path / "file.bin"
        file_path.write_bytes(content)
        paths = LocalUploadFilePaths(
            path_in_repo="file.bin",
            file_path=file_path,
            lock_path=tmp_path / "file.bin.lock",
            metadata_path=tmp_path / "file.bin.metadata",
        )
        metadata = LocalUploadFileMetadata(
            size=len(content), sha256=sha256(content).hexdigest(), upload_mode="regular"
        )
        return paths, metadata

    def _run_worker(self, status, create_commit):
        api = MagicMock()
        api.create_commit.side_effect = create_commit
        _worker_job(status=status, api=api, repo_id="user/repo", repo_type="model", revision="main")

    def test_forbidden_commit_is_not_retried(self, item):
        status = LargeUploadStatus(items=[item])
        # Would succeed on the 4th attempt, to keep the worker loop bounded if the commit is retried
        create_commit = Mock(side_effect=[self.FORBIDDEN_ERROR] * 3 + [None])

        self._run_worker(status, create_commit)

        assert create_commit.call_count == 1
        assert status.queue_commit.qsize() == 0  # not queued again
        assert status.fatal_error is self.FORBIDDEN_ERROR

    def test_server_error_commit_is_retried(self, item):
        status = LargeUploadStatus(items=[item])
        create_commit = Mock(side_effect=[self.SERVER_ERROR, None])

        self._run_worker(status, create_commit)

        assert create_commit.call_count == 2
        assert item[1].is_committed
        assert status.fatal_error is None

    def test_upload_raises_on_forbidden_commit(self, tmp_path):
        content = b"content"
        (tmp_path / "file.bin").write_bytes(content)
        # Save metadata so that the file goes straight to the commit queue
        paths = get_local_upload_paths(tmp_path, "file.bin")
        LocalUploadFileMetadata(
            size=len(content), sha256=sha256(content).hexdigest(), upload_mode="regular", should_ignore=False
        ).save(paths)

        api = MagicMock()
        api.create_commit.side_effect = [self.FORBIDDEN_ERROR] * 3 + [None]

        with pytest.raises(HfHubHTTPError):
            upload_large_folder_internal(
                api, repo_id="user/repo", folder_path=tmp_path, repo_type="model", num_workers=1, print_report=False
            )
        assert api.create_commit.call_count == 1


class TestValidateUploadLimits:
    """Test the _validate_upload_limits function directly."""

    class MockPath:
        """Mock object to simulate LocalUploadFilePaths."""

        def __init__(self, path_in_repo, size_bytes=1000):
            self.path_in_repo = path_in_repo
            self.file_path = MagicMock()
            self.file_path.stat.return_value.st_size = size_bytes

    def test_no_warnings_under_limits(self, mocker):
        """Test that no warnings are issued when under all limits."""
        mock_logger = mocker.patch("huggingface_hub._upload_large_folder.logger")
        paths = [
            self.MockPath("file1.txt"),
            self.MockPath("data/file2.txt"),
            self.MockPath("data/sub/file3.txt"),
        ]
        _validate_upload_limits(paths)

        # Should only have info messages, no warnings
        mock_logger.warning.assert_not_called()

    def test_warns_too_many_total_files(self, mocker):
        """Test warning when total files exceed MAX_FILES_PER_REPO."""
        mock_logger = mocker.patch("huggingface_hub._upload_large_folder.logger")
        # Create a list with more files than the limit
        paths = [self.MockPath(f"file{i}.txt") for i in range(MAX_FILES_PER_REPO + 10)]
        _validate_upload_limits(paths)

        # Check that the appropriate warning was logged
        warning_calls = [str(call) for call in mock_logger.warning.call_args_list]
        assert any(f"{MAX_FILES_PER_REPO + 10:,} files" in call for call in warning_calls)
        assert any("exceeds the recommended limit" in call for call in warning_calls)

    def test_warns_too_many_subdirectories(self, mocker):
        """Test warning when a folder has too many subdirectories."""
        mock_logger = mocker.patch("huggingface_hub._upload_large_folder.logger")
        # Create files in many subdirectories under "data"
        paths = []
        for i in range(MAX_FILES_PER_FOLDER + 10):
            paths.append(self.MockPath(f"data/subdir{i:05d}/file.txt"))

        _validate_upload_limits(paths)

        # Check that warning mentions subdirectories in "data" folder
        warning_calls = [str(call) for call in mock_logger.warning.call_args_list]
        assert any("data" in call and "subdirectories" in call for call in warning_calls)
        assert any(f"{MAX_FILES_PER_FOLDER + 10:,} subdirectories" in call for call in warning_calls)

    def test_counts_files_and_subdirs_separately(self, mocker):
        """Test that files and subdirectories are counted separately and correctly."""
        mock_logger = mocker.patch("huggingface_hub._upload_large_folder.logger")
        # Create a structure with both files and subdirs in "data"
        paths = []
        # Add 5000 files directly in data/
        for i in range(5000):
            paths.append(self.MockPath(f"data/file{i}.txt"))
        # Add 5100 subdirectories with files (exceeds limit when combined)
        for i in range(5100):
            paths.append(self.MockPath(f"data/subdir{i}/file.txt"))

        _validate_upload_limits(paths)

        # Should warn about "data" having 10,100 entries (5000 files + 5100 subdirs)
        warning_calls = [str(call) for call in mock_logger.warning.call_args_list]
        assert any("data" in call and "10,100 entries" in call for call in warning_calls)
        assert any("5,000 files" in call and "5,100 subdirectories" in call for call in warning_calls)

    def test_file_size_decimal_gb(self, mocker):
        """Test that file sizes are calculated using decimal GB (10^9 bytes)."""
        mock_logger = mocker.patch("huggingface_hub._upload_large_folder.logger")
        # Create a file that's 21 GB in decimal (21 * 10^9 bytes)
        size_bytes = 21 * 1_000_000_000
        paths = [self.MockPath("large_file.bin", size_bytes=size_bytes)]

        _validate_upload_limits(paths)

        # Should warn about file being larger than 20GB recommended
        warning_calls = [str(call) for call in mock_logger.warning.call_args_list]
        assert any("21.0GB" in call or "21GB" in call for call in warning_calls)
        assert any("20GB (recommended limit)" in call for call in warning_calls)

    def test_very_large_file_warning(self, mocker):
        """Test warning for files exceeding recommended maximum (200GB)."""
        mock_logger = mocker.patch("huggingface_hub._upload_large_folder.logger")
        # Create a file that's 201 GB
        size_bytes = 201 * 1_000_000_000
        paths = [self.MockPath("huge_file.bin", size_bytes=size_bytes)]

        _validate_upload_limits(paths)

        # Should warn about file exceeding 200GB recommended maximum
        warning_calls = [str(call) for call in mock_logger.warning.call_args_list]
        assert any("201.0GB" in call or "201GB" in call for call in warning_calls)
        assert any("200GB recommended maximum" in call for call in warning_calls)

    def test_nested_directory_structure(self, mocker):
        """Test correct handling of deeply nested directory structures."""
        mock_logger = mocker.patch("huggingface_hub._upload_large_folder.logger")
        paths = [
            self.MockPath("a/b/c/d/e/file1.txt"),
            self.MockPath("a/b/c/d/e/file2.txt"),
            self.MockPath("a/b/c/d/f/file3.txt"),
            self.MockPath("a/b/c/g/file4.txt"),
        ]

        _validate_upload_limits(paths)

        # Should not warn - each folder has at most 2 entries
        mock_logger.warning.assert_not_called()
