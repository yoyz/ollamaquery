#!/usr/bin/env python3
"""Private state-file modes (0700 directories, 0600 files).

Covers the helper pair and every transcript writer that previously relied on
the process umask: session directory/index/record, readline history, the
agentic JSONL log, and the spill writers. Offline: no backend, no network.
"""

import io
import os
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import ollamaquery2 as m


def _mode(path: str) -> int:
    """Return the permission bits of `path`."""
    return os.stat(path).st_mode & 0o777


class TestPrivateHelpers(unittest.TestCase):
    """The mode helpers used by every state-file writer."""

    def test_ensure_private_dir_creates_0700(self):
        with tempfile.TemporaryDirectory() as td:
            d = os.path.join(td, "state")
            m._ensure_private_dir(d)
            self.assertEqual(_mode(d), 0o700)

    def test_ensure_private_dir_tightens_existing(self):
        with tempfile.TemporaryDirectory() as td:
            d = os.path.join(td, "state")
            os.makedirs(d)
            os.chmod(d, 0o755)
            m._ensure_private_dir(d)
            self.assertEqual(_mode(d), 0o700)

    def test_open_private_creates_0600(self):
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "f.json")
            with m._open_private(p, "w", encoding="utf-8") as f:
                f.write("{}")
            self.assertEqual(_mode(p), 0o600)

    def test_open_private_append_preserves_content_and_mode(self):
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "f.log")
            with m._open_private(p, "a", encoding="utf-8") as f:
                f.write("a\n")
            with m._open_private(p, "a", encoding="utf-8") as f:
                f.write("b\n")
            self.assertEqual(_mode(p), 0o600)
            with open(p, encoding="utf-8") as f:
                self.assertEqual(f.read(), "a\nb\n")

    def test_open_private_tightens_pre_existing_file(self):
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "f.json")
            with open(p, "w", encoding="utf-8") as f:
                f.write("old")
            os.chmod(p, 0o644)
            with m._open_private(p, "w", encoding="utf-8") as f:
                f.write("new")
            self.assertEqual(_mode(p), 0o600)


class TestSessionFiles(unittest.TestCase):
    """Session transcripts and the index must never be world-readable."""

    def _ctx(self) -> types.SimpleNamespace:
        return types.SimpleNamespace(model="test-model", backend="ollama",
                                     base_url="http://127.0.0.1:11434",
                                     current_context_tokens=0)

    def test_save_session_and_index_are_private(self):
        with tempfile.TemporaryDirectory() as td:
            session_dir = os.path.join(td, "state", "sessions")
            with patch.object(m, "SESSION_DIR", session_dir), \
                 patch.object(m, "SESSION_INDEX", os.path.join(session_dir, "index.json")):
                sm = m.SessionManager()
                sid = sm.save_session([{"role": "user", "content": "hello"}], self._ctx())
                self.assertEqual(_mode(os.path.join(session_dir, f"{sid}.json")), 0o600)
                self.assertEqual(_mode(os.path.join(session_dir, "index.json")), 0o600)
                self.assertEqual(_mode(session_dir), 0o700)
                self.assertEqual(_mode(os.path.dirname(session_dir)), 0o700)

    def test_manager_tightens_existing_transcripts(self):
        with tempfile.TemporaryDirectory() as td:
            session_dir = os.path.join(td, "sessions")
            os.makedirs(session_dir)
            index = os.path.join(session_dir, "index.json")
            record = os.path.join(session_dir, "20260101_000000.json")
            for path in (index, record):
                with open(path, "w", encoding="utf-8") as f:
                    f.write("[]")
                os.chmod(path, 0o644)
            with patch.object(m, "SESSION_DIR", session_dir), \
                 patch.object(m, "SESSION_INDEX", index):
                m.SessionManager()
            self.assertEqual(_mode(index), 0o600)
            self.assertEqual(_mode(record), 0o600)
            self.assertEqual(_mode(session_dir), 0o700)


class TestUserSettings(unittest.TestCase):
    """General-profile preferences (settings.json): private, merge, defensive."""

    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.td.name, "ollamaquery.d", "settings.json")
        self.patcher = patch.object(m, "USER_SETTINGS_FILE", self.path)
        self.patcher.start()

    def tearDown(self):
        self.patcher.stop()
        self.td.cleanup()

    def test_round_trip_private_and_merge(self):
        self.assertEqual(m.load_user_settings(), {})
        self.assertTrue(m.set_user_setting(
            m.USER_SETTINGS_KEY_AGENTIC_SHOW_THINKING, True))
        self.assertEqual(_mode(self.path), 0o600)
        self.assertEqual(_mode(os.path.dirname(self.path)), 0o700)
        self.assertIs(
            m.load_user_settings()[m.USER_SETTINGS_KEY_AGENTIC_SHOW_THINKING],
            True)
        # Writing one key preserves the others.
        self.assertTrue(m.set_user_setting("other_pref", 5))
        self.assertEqual(m.load_user_settings(),
                         {"other_pref": 5,
                          m.USER_SETTINGS_KEY_AGENTIC_SHOW_THINKING: True})

    def test_malformed_file_is_ignored(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as fh:
            fh.write("{not json")
        self.assertEqual(m.load_user_settings(), {})
        with open(self.path, "w", encoding="utf-8") as fh:
            fh.write("[1, 2]")
        self.assertEqual(m.load_user_settings(), {})

    def test_persisted_preferences_applies_bool_only(self):
        ctx = types.SimpleNamespace(agentic_show_thinking=False)
        m.save_user_settings({m.USER_SETTINGS_KEY_AGENTIC_SHOW_THINKING: True})
        m._load_persisted_preferences(ctx)
        self.assertTrue(ctx.agentic_show_thinking)
        m.save_user_settings({m.USER_SETTINGS_KEY_AGENTIC_SHOW_THINKING: "yes"})
        ctx.agentic_show_thinking = False
        m._load_persisted_preferences(ctx)
        self.assertFalse(ctx.agentic_show_thinking)

    def test_agentic_thinking_toggle_persists_across_models(self):
        m.CommandContext._instance = None
        m.CommandContext._initialized = False
        ctx = m.CommandContext()
        ctx.model = "qwen4-35b-a3b-ud-q4_k_m"
        ctx.backend = "strata"
        loop = m.ChatLoop(ctx)
        with patch("sys.stderr", io.StringIO()):
            loop.run_handle_agentic("/agentic thinking")
        self.assertTrue(ctx.agentic_show_thinking)
        self.assertIs(
            m.load_user_settings()[m.USER_SETTINGS_KEY_AGENTIC_SHOW_THINKING],
            True)
        # A fresh context for another model/backend picks up the saved choice.
        other = types.SimpleNamespace(agentic_show_thinking=False)
        m._load_persisted_preferences(other)
        self.assertTrue(other.agentic_show_thinking)
        with patch("sys.stderr", io.StringIO()):
            loop.run_handle_agentic("/agentic thinking")
        self.assertFalse(ctx.agentic_show_thinking)
        self.assertIs(
            m.load_user_settings()[m.USER_SETTINGS_KEY_AGENTIC_SHOW_THINKING],
            False)

    def test_agentic_thinking_explicit_on_off_and_full_does_not_persist(self):
        m.CommandContext._instance = None
        m.CommandContext._initialized = False
        ctx = m.CommandContext()
        loop = m.ChatLoop(ctx)
        with patch("sys.stderr", io.StringIO()):
            loop.run_handle_agentic("/agentic thinking off")
            self.assertFalse(ctx.agentic_show_thinking)
            self.assertIs(
                m.load_user_settings()[
                    m.USER_SETTINGS_KEY_AGENTIC_SHOW_THINKING], False)
            loop.run_handle_agentic("/agentic thinking on")
            self.assertTrue(ctx.agentic_show_thinking)
            self.assertIs(
                m.load_user_settings()[
                    m.USER_SETTINGS_KEY_AGENTIC_SHOW_THINKING], True)
            loop.run_handle_agentic("/agentic thinking")
            self.assertFalse(ctx.agentic_show_thinking)
            # `/agentic full` turns the display on for this session only.
            loop.run_handle_agentic("/agentic full")
            self.assertTrue(ctx.agentic_show_thinking)
            self.assertIs(
                m.load_user_settings()[
                    m.USER_SETTINGS_KEY_AGENTIC_SHOW_THINKING], False)

    def test_save_is_atomic_and_replaces_a_symlink_without_touching_target(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        victim = os.path.join(self.td.name, "victim.txt")
        with open(victim, "w", encoding="utf-8") as fh:
            fh.write("untouched")
        os.symlink(victim, self.path)
        self.assertTrue(m.save_user_settings({"k": 1}))
        self.assertFalse(os.path.islink(self.path))
        self.assertEqual(_mode(self.path), 0o600)
        with open(victim, encoding="utf-8") as fh:
            self.assertEqual(fh.read(), "untouched")

    def test_save_failure_warns_without_breaking_the_toggle(self):
        m.CommandContext._instance = None
        m.CommandContext._initialized = False
        ctx = m.CommandContext()
        loop = m.ChatLoop(ctx)
        sink = io.StringIO()
        with patch.object(m, "save_user_settings", return_value=False), \
             patch("sys.stderr", sink):
            loop.run_handle_agentic("/agentic thinking")
        self.assertTrue(ctx.agentic_show_thinking)
        self.assertIn("could not save", sink.getvalue())


class TestOtherStateFiles(unittest.TestCase):
    """Agentic logs, readline history and spill files use the same modes."""

    def test_agentic_log_is_private(self):
        with tempfile.TemporaryDirectory() as td:
            with patch.dict(os.environ, {"HOME": td}):
                log = m.AgenticLogger()
                try:
                    log.write(type="test")
                finally:
                    log.close()
                self.assertEqual(_mode(log.path), 0o600)
                self.assertEqual(_mode(os.path.dirname(log.path)), 0o700)

    @unittest.skipUnless(m.READLINE_AVAILABLE, "readline not available")
    def test_readline_history_is_private(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "session")
            with patch.object(m.readline, "get_current_history_length", return_value=0), \
                 patch.object(m.readline, "get_history_length", return_value=0):
                m._save_history_file(path)
            self.assertTrue(os.path.exists(path))
            self.assertEqual(_mode(path), 0o600)

    def test_fetch_spill_is_private(self):
        with tempfile.TemporaryDirectory() as td:
            ctx = types.SimpleNamespace(path_acl=None)
            text = "x" * (m.FETCH_SPILL_THRESHOLD + 10)
            with patch.object(m, "CLUSTER_SPILL_DIR", td):
                out = m._spill_fetch_result(ctx, text, "https://example.com/page")
            spill = [name for name in os.listdir(td) if name.startswith("fetch_result_")]
            self.assertEqual(len(spill), 1)
            path = os.path.join(td, spill[0])
            self.assertEqual(_mode(path), 0o600)
            self.assertIn(path, out)


if __name__ == '__main__':
    unittest.main(verbosity=2)
