"""실행 기록(run_manifest.json): 입력, 패널·모델, 이번 실행이 만든 파일, 실패한 단계.

out_dir에 이전 실행의 산출물이 남아 있어도 이번 실행의 결과와 구분할 수 있게 한다.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import subprocess
import traceback
from contextlib import contextmanager
from datetime import datetime
from typing import Any, Dict, Iterator, List, Optional
from uuid import uuid4

import pandas as pd

from imradar.utils import library_versions

MANIFEST_NAME = "run_manifest.json"

# run_mvp가 만드는 파일(out_dir 기준). 이번 실행에서 만들지 않았는데 남아 있으면 stale_outputs에 적는다.
KNOWN_OUTPUTS = (
    "segment_panel.parquet",
    "segment_panel.meta.json",
    "forecast_metrics.csv",
    "forecasts/segment_forecasts_next.csv",
    "watchlist_alerts.csv",
    "watchlist_drivers.csv",
    "actions_top.csv",
    "actions_enhanced.csv",
    "actions_with_similarity.csv",
    "segment_similarity_report.csv",
    "fx_segment_scores.csv",
    "dashboard/00_executive_summary.html",
    "dashboard/01_overview.html",
    "dashboard/02_growth_forecast.html",
    "dashboard/03_risk_watchlist.html",
    "dashboard/05_fx_radar.html",
    "monthly_onepager_*.pdf",
)


class StepFailed(RuntimeError):
    """--strict에서 실패를 허용하던 단계가 실패했다."""


def file_sha256(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def git_info(repo_root: Optional[str]) -> Optional[Dict[str, Any]]:
    """커밋 해시와 미커밋 변경 여부. git이 없으면 None."""
    if not repo_root:
        return None
    try:
        head = subprocess.run(
            ["git", "-C", repo_root, "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", repo_root, "status", "--porcelain", "--untracked-files=no"],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout.strip()
    except Exception:
        return None
    return {"commit": head, "dirty": bool(dirty)}


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


class RunManifest:
    """단계별 산출물과 경고를 모아 out_dir/run_manifest.json에 쓴다.

    soft(step): 실패해도 다음 단계로 넘어가는 단계(대시보드·PDF 등)를 감싼다.
    strict=True면 그런 단계의 실패도 StepFailed로 실행을 멈춘다.
    """

    def __init__(
        self,
        out_dir: str,
        args: Optional[Dict[str, Any]] = None,
        strict: bool = False,
        repo_root: Optional[str] = None,
    ):
        self.out_dir = out_dir
        self.strict = strict
        self.run_id = f"{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:6]}"
        self.data: Dict[str, Any] = {
            "run_id": self.run_id,
            "started_at": _now(),
            "finished_at": None,
            "status": "running",
            "error": None,
            "args": dict(args or {}),
            "input": {},
            "panel": {},
            "models": {},
            "outputs": [],
            "warnings": [],
            "notes": [],
            "stale_outputs": [],
            "versions": library_versions(),
            "git": git_info(repo_root),
        }

    # 기록
    @property
    def outputs(self) -> List[str]:
        return self.data["outputs"]

    @property
    def warnings(self) -> List[Dict[str, str]]:
        return self.data["warnings"]

    def rel(self, path: str) -> str:
        """out_dir 안의 경로는 상대 경로(구분자 '/')로, 밖이면 절대 경로로."""
        ap = os.path.abspath(path)
        root = os.path.abspath(self.out_dir)
        try:
            inside = os.path.commonpath([ap, root]) == root
        except ValueError:  # 다른 드라이브
            inside = False
        return os.path.relpath(ap, root).replace(os.sep, "/") if inside else ap

    def set_input(self, mode: str, path: str, **extra: Any) -> None:
        info: Dict[str, Any] = {"mode": mode, "path": os.path.abspath(path)}
        if os.path.isfile(path):
            info["bytes"] = os.path.getsize(path)
            info["sha256"] = file_sha256(path)
        info.update(extra)
        self.data["input"] = info

    def update(self, section: str, **values: Any) -> None:
        self.data[section].update(values)

    def add_output(self, path: str) -> str:
        rel = self.rel(path)
        if rel not in self.data["outputs"]:
            self.data["outputs"].append(rel)
        return path

    def write_csv(self, df: pd.DataFrame, rel_path: str) -> str:
        path = os.path.join(self.out_dir, rel_path)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        df.to_csv(path, index=False, encoding="utf-8-sig")
        return self.add_output(path)

    def note(self, message: str) -> None:
        self.data["notes"].append(message)
        print(f"[note] {message}")

    def warn(self, step: str, error: BaseException) -> None:
        self.data["warnings"].append({"step": step, "error": f"{type(error).__name__}: {error}"})
        print(f"[warn] {step} skipped due to error: {error}")
        traceback.print_exc()

    @contextmanager
    def soft(self, step: str) -> Iterator[None]:
        try:
            yield
        except Exception as e:
            self.warn(step, e)
            if self.strict:
                raise StepFailed(f"{step}: {type(e).__name__}: {e}") from e

    # 마무리
    def stale_outputs(self) -> List[str]:
        """out_dir에 있지만 이번 실행이 만들지 않은 run_mvp 산출물(이번 실행의 입력 파일과 그 메타는 제외)."""
        generated = set(self.data["outputs"])
        input_path = self.data["input"].get("path")
        if input_path:
            generated.add(self.rel(input_path))
            generated.add(self.rel(os.path.splitext(input_path)[0] + ".meta.json"))
        stale = []
        root = os.path.abspath(self.out_dir)
        for pattern in KNOWN_OUTPUTS:
            folder, name = os.path.split(pattern)
            d = os.path.join(root, folder)
            if not os.path.isdir(d):
                continue
            for fname in sorted(os.listdir(d)):
                rel = f"{folder}/{fname}" if folder else fname
                if fnmatch.fnmatch(fname, name) and rel not in generated and os.path.isfile(os.path.join(d, fname)):
                    stale.append(rel)
        return stale

    def finish(self, status: Optional[str] = None, error: Optional[BaseException] = None) -> str:
        if status is None:
            status = "ok_with_warnings" if self.data["warnings"] else "ok"
        self.data["status"] = status
        if error is not None:
            self.data["error"] = f"{type(error).__name__}: {error}"
        self.data["finished_at"] = _now()
        self.data["stale_outputs"] = self.stale_outputs()
        if self.data["stale_outputs"]:
            print(f"[warn] 이번 실행에서 만들지 않은 이전 산출물이 남아 있습니다: {self.data['stale_outputs']}")
        os.makedirs(self.out_dir, exist_ok=True)
        path = os.path.join(self.out_dir, MANIFEST_NAME)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.data, f, ensure_ascii=False, indent=2, default=str)
        print(f"Saved run manifest: {path} (run_id={self.run_id}, status={status})")
        return path
