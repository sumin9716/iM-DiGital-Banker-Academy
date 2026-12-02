"""실행 기록: 이번 실행이 만든 파일과 실패한 단계."""

from __future__ import annotations

import os
import traceback
from contextlib import contextmanager
from typing import Any, Dict, Iterator, List, Optional

import pandas as pd


class RunManifest:
    """단계별 산출물과 경고를 모은다.

    soft(step): 실패해도 다음 단계로 넘어가는 단계를 감싼다(대시보드·PDF 등).
    """

    def __init__(self, out_dir: str, args: Optional[Dict[str, Any]] = None):
        self.out_dir = out_dir
        self.args = dict(args or {})
        self.outputs: List[str] = []
        self.warnings: List[Dict[str, str]] = []

    def add_output(self, path: str) -> str:
        if path and path not in self.outputs:
            self.outputs.append(path)
        return path

    def write_csv(self, df: pd.DataFrame, rel_path: str) -> str:
        path = os.path.join(self.out_dir, rel_path)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        df.to_csv(path, index=False, encoding="utf-8-sig")
        return self.add_output(path)

    def warn(self, step: str, error: BaseException) -> None:
        self.warnings.append({"step": step, "error": f"{type(error).__name__}: {error}"})
        print(f"[warn] {step} skipped due to error: {error}")
        traceback.print_exc()

    @contextmanager
    def soft(self, step: str) -> Iterator[None]:
        try:
            yield
        except Exception as e:
            self.warn(step, e)
