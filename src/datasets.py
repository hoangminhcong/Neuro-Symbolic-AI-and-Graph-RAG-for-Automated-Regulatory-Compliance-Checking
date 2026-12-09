"""Các cohort Road Traffic Fines và công tắc cho bộ BPIC2017 đã lưu trữ."""

import os
import sys
import unittest

TRAFFIC_DATASETS = ("traffic", "traffic_appeals")
TRAFFIC_DUTY_BEARERS = ("local_authority", "prefect", "offender", "court", "other")
PREFECTURE_APPEAL_ENTRY = "Insert Date Appeal to Prefecture"

ENV_FLAG = "NSAI_ENABLE_BPIC2017"
DISABLED_REASON = (
    f"Bộ BPIC2017 + Directive 2008/48/EC đang tạm vô hiệu (bộ chính: Road Traffic Fines). "
    f"Mở lại: đặt biến môi trường {ENV_FLAG}=1, VD PowerShell: $env:{ENV_FLAG} = \"1\""
)


def bpic2017_enabled() -> bool:
    return os.environ.get(ENV_FLAG, "").strip() == "1"


def require_bpic2017(script: str) -> None:
    """Gọi đầu khối __main__ của script riêng BPIC2017: dừng (mã 2) nếu bộ này đang tắt."""
    if not bpic2017_enabled():
        sys.stderr.write(f"{os.path.basename(script)}: {DISABLED_REASON}\n")
        raise SystemExit(2)


skip_unless_bpic2017 = unittest.skipUnless(bpic2017_enabled(), DISABLED_REASON)


def skip_module_unless_bpic2017() -> None:
    """Dùng trong setUpModule() của file test chỉ dành cho BPIC2017."""
    if not bpic2017_enabled():
        raise unittest.SkipTest(DISABLED_REASON)
