"""Shared test setup: every run a test makes is indexed in a temporary folder, never in results/runs, and
fits' best-so-far files go there too, never to results/progress."""

import pytest

import config


@pytest.fixture(autouse=True)
def runs_in_a_temporary_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setattr(config, "CALIBRATION_PROGRESS_PATH", str(tmp_path / "progress"))   # best-so-far files


@pytest.fixture(autouse=True)
def polish_starts_in_this_process(monkeypatch):
    """Stubbed measurements live in this process only, so the polish starts run here in tests."""
    monkeypatch.setattr(config, "CALIBRATION_START_WORKERS", 0)
