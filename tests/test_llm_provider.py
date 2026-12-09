"""
Chạy CAP trên nhà cung cấp khác (Cerebras) — chỉ phần hạ tầng gọi API, không đổi prompt hay cách kiểm:
- key chọn theo máy chủ: gọi Cerebras KHÔNG BAO GIỜ gửi GROQ_API_KEY (và ngược lại không đổi hành vi cũ);
- giãn cách tối thiểu giữa hai lần gọi (hạn mức request/phút);
- thời gian chờ sau 429: Retry-After → 'try again in Xs' → tăng dần;
- run_cap_generation: --provider điền base-url/model, cache mặc định riêng từng cấu hình.
Không gọi mạng, không đọc .env thật.
"""

import argparse
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import src.evaluation.real_llm_client as rlc  # noqa: E402
from scripts.run_cap_generation import PROVIDERS, resolve_endpoint  # noqa: E402

CEREBRAS = "https://api.cerebras.ai/v1"
GROQ = "https://api.groq.com/openai/v1"
ALL_KEY_VARS = ("GROQ_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY", "API_KEY", "CEREBRAS_API_KEY")


def _resolve(env_text: str, base_url: str, key_var=None):
    tmp = Path(tempfile.mkdtemp())
    (tmp / ".env").write_text(env_text, encoding="utf-8")
    clean = {k: v for k, v in os.environ.items() if not k.endswith(ALL_KEY_VARS) and "API_KEY" not in k}
    with mock.patch.object(rlc, "PROJECT_ROOT", tmp), mock.patch.object(Path, "home", return_value=tmp), \
            mock.patch.dict(os.environ, clean, clear=True), mock.patch.object(rlc, "load_dotenv", lambda **_: False):
        return rlc._resolve_api_key(base_url=base_url, key_var=key_var)


class TestSecondKeyPerWindow(unittest.TestCase):
    TWO = "CEREBRAS_API_KEY=csk-one\nCEREBRAS_API_KEY_2=csk-two\nGROQ_API_KEY=gsk_groq\n"

    def test_window_picks_its_own_key(self) -> None:
        self.assertEqual(_resolve(self.TWO, CEREBRAS), "csk-one")
        self.assertEqual(_resolve(self.TWO, CEREBRAS, "CEREBRAS_API_KEY_2"), "csk-two")

    def test_selected_key_missing_does_not_fall_back(self) -> None:
        """Cửa sổ 2 thiếu key 2 → báo lỗi, KHÔNG lặng lẽ dùng key 1 (hai cửa sổ sẽ tranh một hạn mức)."""
        self.assertIsNone(_resolve("CEREBRAS_API_KEY=csk-one\n", CEREBRAS, "CEREBRAS_API_KEY_2"))

    def test_cannot_point_cerebras_at_other_provider_key(self) -> None:
        for bad in ("GROQ_API_KEY", "NEO4J_PASSWORD", "cerebras_api_key_2", "CEREBRAS_API_KEY-2"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                rlc.key_vars_for(CEREBRAS, bad)


class TestKeyPerProvider(unittest.TestCase):
    BOTH = "GROQ_API_KEY=gsk_groq\nCEREBRAS_API_KEY=csk-cere\n"

    def test_cerebras_uses_only_its_own_key(self) -> None:
        self.assertEqual(_resolve(self.BOTH, CEREBRAS), "csk-cere")

    def test_cerebras_never_receives_groq_key(self) -> None:
        self.assertIsNone(_resolve("GROQ_API_KEY=gsk_groq\n", CEREBRAS))
        self.assertIsNone(_resolve("gsk_plainline\n", CEREBRAS))

    def test_groq_behaviour_unchanged(self) -> None:
        self.assertEqual(_resolve(self.BOTH, GROQ), "gsk_groq")
        self.assertEqual(_resolve("GROQ_API_KEY=gsk_groq\n", None), "gsk_groq")

    def test_missing_key_message_names_provider_variable(self) -> None:
        with mock.patch.object(rlc, "_resolve_api_key", return_value=None), \
                self.assertRaisesRegex(ValueError, "CEREBRAS_API_KEY"):
            rlc.RealLLMClient(base_url=CEREBRAS, cache_file=Path(tempfile.mkdtemp()) / "c.json")


class FakeClock:
    def __init__(self) -> None:
        self.now, self.sleeps = 100.0, []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, s: float) -> None:
        self.sleeps.append(s)
        self.now += s


def _client(min_interval: float, replies) -> "rlc.RealLLMClient":
    with mock.patch.object(rlc, "_resolve_api_key", return_value="k"):
        c = rlc.RealLLMClient(base_url=CEREBRAS, model_name="gpt-oss-120b",
                              cache_file=Path(tempfile.mkdtemp()) / "c.json", min_interval=min_interval)
    calls = []

    def create(**kw):
        calls.append(kw)
        r = replies.pop(0) if len(replies) > 1 else replies[0]
        if isinstance(r, Exception):
            raise r
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=r))])

    c.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    c.calls = calls
    return c


class TestThrottle(unittest.TestCase):
    def test_consecutive_calls_spaced_by_min_interval(self) -> None:
        clock = FakeClock()
        with mock.patch.object(rlc, "time", clock):
            c = _client(13.0, ['{"a": 1}'])
            c.chat_json([{"role": "user", "content": "1"}])
            c.chat_json([{"role": "user", "content": "2"}])
        self.assertEqual(len(c.calls), 2)
        # sau lần 1 client tự nghỉ 1,2 s (như cũ) → lần 2 chờ thêm 11,8 s; cộng 1,2 s sau lần 2
        self.assertAlmostEqual(sum(clock.sleeps), 1.2 + 11.8 + 1.2, places=6)

    def test_cache_hit_does_not_wait(self) -> None:
        clock = FakeClock()
        with mock.patch.object(rlc, "time", clock):
            c = _client(13.0, ['{"a": 1}'])
            msgs = [{"role": "user", "content": "same"}]
            c.chat_json(msgs)
            before = list(clock.sleeps)
            c.chat_json(msgs)
        self.assertEqual(clock.sleeps, before)

    def test_zero_interval_keeps_old_behaviour(self) -> None:
        clock = FakeClock()
        with mock.patch.object(rlc, "time", clock):
            c = _client(0.0, ['{"a": 1}'])
            c.chat_json([{"role": "user", "content": "1"}])
            c.chat_json([{"role": "user", "content": "2"}])
        self.assertEqual(clock.sleeps, [1.2, 1.2])

    def test_negative_interval_rejected(self) -> None:
        with self.assertRaises(ValueError):
            _client(-1.0, ["{}"])


class TestRateLimitWait(unittest.TestCase):
    def _err(self, msg: str, headers=None) -> Exception:
        e = Exception(msg)
        e.response = SimpleNamespace(headers=headers or {})
        return e

    def test_retry_after_header_wins_and_is_capped(self) -> None:
        self.assertEqual(rlc.rate_limit_wait(self._err("429", {"retry-after": "7"}), 0), 8.0)
        self.assertEqual(rlc.rate_limit_wait(self._err("429", {"retry-after": "9999"}), 0),
                         rlc.RETRY_AFTER_CAP_S + 1.0)

    def test_groq_message_still_parsed(self) -> None:
        self.assertAlmostEqual(rlc.rate_limit_wait(self._err("Rate limit. Please try again in 2.5s."), 0), 4.0)

    def test_cerebras_style_message_backs_off_progressively(self) -> None:
        err = self._err("429 Too Many Requests: uncached token limit exceeded")
        self.assertEqual([rlc.rate_limit_wait(err, i) for i in range(6)], [10.0, 20.0, 30.0, 40.0, 50.0, 60.0])

    def test_rate_limited_call_recovers(self) -> None:
        clock = FakeClock()
        with mock.patch.object(rlc, "time", clock):
            c = _client(0.0, [Exception("429 Too Many Requests"), '{"ok": 1}'])
            self.assertEqual(c.chat_json([{"role": "user", "content": "x"}]), '{"ok": 1}')
        self.assertIn(10.0, clock.sleeps)


class TestGroqKeyFallback(unittest.TestCase):
    def _client(self, status_by_key, key_var=None, extra_keys=None, rotate_keys=False):
        keys = dict(zip(rlc.GROQ_KEY_VARS, ("test-cap18", "test-cap10", "test-cap22")))
        if extra_keys:
            keys.update(extra_keys)
        calls = []
        client = SimpleNamespace()

        def create(**kwargs):
            calls.append((client.api_key, kwargs["model"]))
            status = status_by_key.get(client.api_key)
            if status:
                if isinstance(status, tuple):
                    code, msg = status
                    error = RuntimeError(msg)
                    error.status_code = code
                else:
                    error = RuntimeError(f"HTTP {status}")
                    error.status_code = status
                raise error
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='{"ok": true}'))])

        def openai_client(api_key, base_url):
            client.api_key = api_key
            client.chat = SimpleNamespace(completions=SimpleNamespace(create=create))
            return client

        def resolve_key(explicit_key=None, base_url=None, key_var=None):
            return keys.get(key_var)

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        extra_vars = tuple(extra_keys.keys()) if extra_keys else ()
        with mock.patch.object(rlc, "_extra_groq_key_vars", return_value=extra_vars), \
                mock.patch.object(rlc, "_resolve_api_key", side_effect=resolve_key), \
                mock.patch("openai.OpenAI", side_effect=openai_client):
            llm = rlc.RealLLMClient(base_url=GROQ, key_var=key_var, cache_file=Path(tmp.name) / "cache.json",
                                    rotate_keys=rotate_keys)
        return llm, calls

    def test_switches_on_401_and_keeps_the_working_key(self):
        llm, calls = self._client({"test-cap18": 401, "test-cap10": 401})
        with mock.patch.object(rlc, "time", FakeClock()):
            llm.chat_json("first clause")
            llm.chat_json("second clause")
        self.assertEqual(calls, [(key, "openai/gpt-oss-120b") for key in
                                 ("test-cap18", "test-cap10", "test-cap22", "test-cap22")])

    def test_switches_on_429_daily_quota_and_keeps_working_key(self):
        tpd = (429, "Rate limit reached for model on tokens per day (TPD): Limit 200000")
        rpd = (429, "Rate limit reached for model on requests per day (RPD): Limit 1000")
        llm, calls = self._client({"test-cap18": tpd, "test-cap10": rpd})
        clock = FakeClock()
        with mock.patch.object(rlc, "time", clock):
            llm.chat_json("first clause")
            llm.chat_json("second clause")
        self.assertEqual(calls, [(key, "openai/gpt-oss-120b") for key in
                                 ("test-cap18", "test-cap10", "test-cap22", "test-cap22")])
        self.assertNotIn(10.0, clock.sleeps)

    def test_429_tpm_still_waits_and_retries_same_key(self):
        tpm = (429, "Rate limit reached for model on tokens per minute (TPM): Limit 8000. Please try again in 5s")
        llm, calls = self._client({"test-cap18": tpm})
        clock = FakeClock()
        with mock.patch.object(rlc, "time", clock), self.assertRaises(rlc.LLMCallError):
            llm.chat_json("tpm limited clause")
        self.assertEqual([key for key, _ in calls], ["test-cap18"] * 6)
        self.assertIn(6.5, clock.sleeps)

    def test_429_daily_quota_exhausted_all_keys_stops_immediately(self):
        tpd = (429, "Rate limit reached on tokens per day (TPD)")
        llm, calls = self._client(dict.fromkeys(("test-cap18", "test-cap10", "test-cap22"), tpd))
        with mock.patch.object(rlc, "time", FakeClock()):
            for clause in ("first clause", "second clause"):
                with self.assertRaises(rlc.GroqDailyQuotaError):
                    llm.chat_json(clause)
        self.assertEqual([key for key, _ in calls], ["test-cap18", "test-cap10", "test-cap22"])

    def test_supports_extra_numbered_groq_keys(self):
        tpd = (429, "Rate limit reached on tokens per day (TPD)")
        llm, calls = self._client(
            {"test-cap18": tpd, "test-cap10": tpd, "test-cap22": tpd},
            extra_keys={"GROQ_API_KEY_4": "test-cap44"},
        )
        with mock.patch.object(rlc, "time", FakeClock()):
            llm.chat_json("clause needing 4th key")
        self.assertEqual([key for key, _ in calls], ["test-cap18", "test-cap10", "test-cap22", "test-cap44"])

    def test_round_robin_rotates_every_call_and_skips_tpm_without_sleep(self):
        tpm = (429, "Rate limit reached on tokens per minute (TPM)")
        llm, calls = self._client({"test-cap10": tpm}, rotate_keys=True)
        clock = FakeClock()
        with mock.patch.object(rlc, "time", clock):
            llm.chat_json("c1")
            llm.chat_json("c2")
            llm.chat_json("c3")
        # c1 -> cap18 (ok, advances to cap10); c2 -> cap10 (TPM -> jumps to cap22, ok, advances to cap18); c3 -> cap18
        self.assertEqual([key for key, _ in calls], ["test-cap18", "test-cap10", "test-cap22", "test-cap18"])
        self.assertNotIn(10.0, clock.sleeps)

    def test_round_robin_evicts_tpd_key_permanently(self):
        tpd = (429, "Rate limit reached on tokens per day (TPD)")
        llm, calls = self._client({"test-cap10": tpd}, rotate_keys=True)
        with mock.patch.object(rlc, "time", FakeClock()):
            for i in range(4):
                llm.chat_json(f"c{i}")
        # cap10 is evicted on c1, so subsequent calls alternate only between cap18 and cap22
        self.assertEqual([key for key, _ in calls], ["test-cap18", "test-cap10", "test-cap22", "test-cap18", "test-cap22"])

    def test_429_waits_and_retries_the_same_key(self):
        llm, calls = self._client({"test-cap18": 429})
        clock = FakeClock()
        with mock.patch.object(rlc, "time", clock), self.assertRaises(rlc.LLMCallError):
            llm.chat_json("rate limited clause")
        self.assertEqual([key for key, _ in calls], ["test-cap18"] * 6)
        self.assertIn(10.0, clock.sleeps)

    def test_explicit_key_stays_pinned(self):
        llm, calls = self._client({"test-cap10": 401}, key_var="GROQ_API_KEY_2")
        with mock.patch.object(rlc, "time", FakeClock()), self.assertRaises(rlc.LLMCallError):
            llm.chat_json("pinned key")
        self.assertEqual({key for key, _ in calls}, {"test-cap10"})

    def test_exhausted_keys_are_not_retried_on_later_clauses(self):
        llm, calls = self._client(dict.fromkeys(("test-cap18", "test-cap10", "test-cap22"), 401))
        with mock.patch.object(rlc, "time", FakeClock()):
            for clause in ("first clause", "second clause"):
                with self.assertRaises(rlc.GroqAuthenticationError):
                    llm.chat_json(clause)
        self.assertEqual([key for key, _ in calls], ["test-cap18", "test-cap10", "test-cap22"])


class TestGenerationEndpoint(unittest.TestCase):
    def _args(self, **kw) -> argparse.Namespace:
        base = {"provider": "groq", "model": None, "base_url": None, "cache_file": None,
                "out_dir": "results/cap_x", "config": "Y"}
        return resolve_endpoint(argparse.Namespace(**{**base, **kw}))

    def test_provider_presets(self) -> None:
        a = self._args(provider="cerebras")
        self.assertEqual((a.base_url, a.model), PROVIDERS["cerebras"])
        self.assertEqual(a.model, "gpt-oss-120b")
        self.assertEqual(self._args().model, "openai/gpt-oss-120b")

    def test_groq_env_settings_never_hijack_cerebras(self) -> None:
        env = {"LLM_MODEL_NAME": "openai/gpt-oss-120b", "LLM_BASE_URL": GROQ}
        with mock.patch.dict(os.environ, env):
            self.assertEqual((self._args(provider="cerebras").base_url, self._args(provider="cerebras").model),
                             PROVIDERS["cerebras"])
            self.assertEqual(self._args().base_url, GROQ)

    def test_explicit_values_not_overridden(self) -> None:
        a = self._args(provider="cerebras", model="qwen-3.8-27b", cache_file="c.json")
        self.assertEqual((a.model, a.cache_file), ("qwen-3.8-27b", "c.json"))

    def test_default_cache_is_per_config(self) -> None:
        self.assertNotEqual(self._args(config="Y").cache_file, self._args(config="X").cache_file)
        self.assertEqual(Path(self._args(config="X").cache_file), Path("results/cap_x") / "llm_cache_X.json")


class TestCacheSafety(unittest.TestCase):
    """Rà soát lõi 2026-11-18 H3: hai tiến trình chung một file cache không xoá mục của nhau; file hỏng được giữ lại."""

    def _client(self, path):
        with mock.patch.object(rlc, "_resolve_api_key", return_value="k"):
            return rlc.RealLLMClient(base_url=CEREBRAS, model_name="gpt-oss-120b", cache_file=path)

    def test_two_writers_merge(self) -> None:
        path = Path(tempfile.mkdtemp()) / "c.json"
        a, b = self._client(path), self._client(path)
        a.cache["k1"] = "v1"
        a._save_cache()
        b.cache["k2"] = "v2"
        b._save_cache()
        import json
        self.assertEqual(json.loads(path.read_text(encoding="utf-8")), {"k1": "v1", "k2": "v2"})

    def test_corrupt_cache_preserved_not_overwritten(self) -> None:
        path = Path(tempfile.mkdtemp()) / "c.json"
        path.write_text('{"k1": "v1", ', encoding="utf-8")
        c = self._client(path)
        self.assertEqual(c.cache, {})
        self.assertEqual(len(list(path.parent.glob("c.corrupt-*.json"))), 1)

    def test_locked_cache_file_retried_then_saved(self) -> None:
        """2026-11-20: OneDrive giữ khoá file → 'Access is denied' ở os.replace; thử lại thay vì làm hỏng khoản."""
        path = Path(tempfile.mkdtemp()) / "c.json"
        c = self._client(path)
        c.cache["k1"] = "v1"
        real_replace, calls = rlc.os.replace, []

        def flaky(src, dst):
            calls.append(1)
            if len(calls) < 3:
                raise PermissionError("[WinError 5] Access is denied")
            return real_replace(src, dst)

        with mock.patch.object(rlc.os, "replace", side_effect=flaky), mock.patch.object(rlc.time, "sleep"):
            c._save_cache()
        import json
        self.assertEqual(json.loads(path.read_text(encoding="utf-8")), {"k1": "v1"})
        self.assertEqual(len(calls), 3)

    def test_permanently_locked_cache_warns_without_raising(self) -> None:
        path = Path(tempfile.mkdtemp()) / "c.json"
        c = self._client(path)
        c.cache["k1"] = "v1"
        with mock.patch.object(rlc.os, "replace", side_effect=PermissionError("locked")), \
                mock.patch.object(rlc.time, "sleep"), mock.patch.object(rlc.sys, "stderr") as err:
            c._save_cache()  # không ném lỗi → khoản đang chạy không bị đánh ERROR
        self.assertIn("không ghi được", "".join(a[0][0] for a in err.write.call_args_list))
        self.assertEqual(c.cache, {"k1": "v1"})  # vẫn giữ trong bộ nhớ cho lần lưu sau


class TestResumeGuard(unittest.TestCase):
    """Rà soát 2026-11-18 MEDIUM-2: chạy tiếp vào file của bộ dữ liệu / model / nhà cung cấp khác → dừng."""

    def _args(self, **kw):
        base = {"dataset": "cap", "model": "gpt-oss-120b", "provider": "cerebras", "force": False}
        return argparse.Namespace(**{**base, **kw})

    def test_same_run_resumes(self) -> None:
        from scripts.run_cap_generation import check_resume
        check_resume({"model": "gpt-oss-120b", "provider": "cerebras", "predictions": {}}, self._args())
        check_resume({}, self._args())  # file mới

    def test_mismatch_refused_unless_force(self) -> None:
        from scripts.run_cap_generation import check_resume
        doc = {"model": "gpt-oss-120b", "provider": "cerebras", "predictions": {"R1:Art1": {}}}
        for bad in (self._args(dataset="de"), self._args(provider="groq"), self._args(model="qwen-3.8-27b")):
            with self.subTest(args=bad), self.assertRaises(SystemExit):
                check_resume(doc, bad)
        check_resume(doc, self._args(dataset="de", force=True))


if __name__ == "__main__":
    unittest.main()
