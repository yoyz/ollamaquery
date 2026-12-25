#!/usr/bin/env python3
"""Integration tests verifying all modifications to ollamaquery2.py.

Discovery order: environment variable -> localhost -> local network IPs.
"""

import io
import gzip
import os
import re
import sys
import time
import json
import types
import signal
import subprocess
import contextlib
import socket
import termios
import inspect
import threading
import tempfile
import unittest
from unittest.mock import patch, MagicMock
from urllib.request import Request
from urllib.error import URLError, HTTPError

# Module under test
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import ollamaquery2 as m

# -- Backend Discovery ------------------------------------------------------


def _normalize_url(url):
    """Add http:// when an env var carries a bare host:port (OLLAMA_HOST style)."""
    if not url:
        return url
    return url if url.startswith(('http://', 'https://')) else f"http://{url}"


def _discover_backends():
    """Auto-discover LLM backends by probing common URLs.

    Checks in order:
    1. User-set environment variables (OLLAMA_HOST, LLAMACPP_HOST, STRATA_HOST)
    2. Default localhost URLs on standard ports
    3. Local network IPs on standard ports (via gethostbyname_ex)

    Returns:
        dict: Backend name -> (discovered_url, available_bool)
    """
    probes = [
        ('ollama',   'OLLAMA_HOST',   'http://127.0.0.1:11434', 11434,
         lambda u: m.check_backend_with_get(u, 'ollama')),
        ('llamacpp', 'LLAMACPP_HOST', 'http://127.0.0.1:8080',   8080,
         lambda u: m.check_backend_with_head(u, 'llama.cpp')),
        ('strata',   'STRATA_HOST',   'http://127.0.0.1:8080',   8080,
         lambda u: m.check_strata(u)),
    ]

    discovered = {}
    for name, env_var, default_url, port, check_fn in probes:
        url = _normalize_url(os.environ.get(env_var, default_url))
        ok = False

        try:
            ok = check_fn(url)
        except Exception:
            pass

        if not ok:
            try:
                ips = socket.gethostbyname_ex(socket.gethostname())[-1]
                for ip in ips:
                    trial = f"http://{ip}:{port}"
                    try:
                        if check_fn(trial):
                            url, ok = trial, True
                            break
                    except Exception:
                        pass
            except Exception:
                pass

        discovered[name] = (url, ok)

    return discovered


_discovered_backends = _discover_backends()
for _name, (_url, _ok) in _discovered_backends.items():
    if _ok:
        sys.stderr.write(f"[INFO] Discovered {_name} at {_url}\n")
if not any(v[1] for v in _discovered_backends.values()):
    sys.stderr.write("[INFO] No LLM backend discovered. Backend-dependent tests will be skipped.\n")

OLLAMA_HOST   = _discovered_backends['ollama'][0]
LLAMACPP_HOST = _discovered_backends['llamacpp'][0]
STRATA_HOST   = _discovered_backends['strata'][0]
HAS_OLLAMA    = _discovered_backends['ollama'][1]
HAS_LLAMACPP  = _discovered_backends['llamacpp'][1]
HAS_STRATA    = _discovered_backends['strata'][1]

if HAS_LLAMACPP:
    BACKEND_URL = LLAMACPP_HOST
    BACKEND_TYPE = 'llamacpp'
elif HAS_STRATA:
    BACKEND_URL = STRATA_HOST
    BACKEND_TYPE = 'strata'
elif HAS_OLLAMA:
    BACKEND_URL = OLLAMA_HOST
    BACKEND_TYPE = 'ollama'
else:
    BACKEND_URL = 'http://127.0.0.1:8080'
    BACKEND_TYPE = 'llamacpp'

SMALL_MODEL = os.environ.get('TEST_MODEL', 'granite4:350m')

ollama_only = unittest.skipUnless(HAS_OLLAMA, 'Ollama backend not available')
llamacpp_only = unittest.skipUnless(HAS_LLAMACPP, 'Llama.cpp backend not available')
any_backend = unittest.skipUnless(HAS_OLLAMA or HAS_LLAMACPP,
                                  'No backend available')


def _pick_small_model(base_url, prefer_under_gb=9):
    """Pick a small chat-capable model from the server, preferring models under `prefer_under_gb` GB."""
    models = m.fetch_models_ollama(base_url)
    if not models:
        return SMALL_MODEL

    for mod in models:
        raw_size = mod.get("size") or mod.get("size_bytes") or mod.get("model_size") or 0
        try:
            mod['size_bytes'] = int(raw_size)
        except (TypeError, ValueError):
            mod['size_bytes'] = 0

    min_bytes = 10 * 1024 * 1024
    skip_keywords = ['cloud', 'embedding', 'vl:']
    candidates = [mod for mod in models if mod['size_bytes'] >= min_bytes and not any(k in mod.get('name', '').lower() for k in skip_keywords)]

    small_chat = [mod for mod in candidates if 0 < mod['size_bytes'] < prefer_under_gb * (1024**3)]
    if small_chat:
        small_chat.sort(key=lambda x: x['size_bytes'])
        return small_chat[0]['name']

    if candidates:
        candidates.sort(key=lambda x: x['size_bytes'])
        return candidates[0]['name']

    return sorted(models, key=lambda x: x.get('name', ''))[0]['name']


def _ensure_model_loaded(base_url, model_name):
    """Ensure the given model is loaded into memory on the Ollama server."""
    loaded = m.fetch_loaded_models_ollama(base_url)
    loaded_names = [md.get('name', '') for md in loaded]
    if model_name in loaded_names:
        return True

    mq = m.ModelQuery(base_url, 'ollama')
    mq.query_sync(
        [{'role': 'user', 'content': 'ok'}],
        model_name,
        stream_enabled=False
    )
    return True


# If Ollama is the active backend, auto-pick a small model and ensure it's loaded
if BACKEND_TYPE == 'ollama' and HAS_OLLAMA:
    SMALL_MODEL = _pick_small_model(BACKEND_URL)
    _ensure_model_loaded(BACKEND_URL, SMALL_MODEL)


# ============================================================================
# 1.  _request_with_retry
# ============================================================================

class TestRetryUtility(unittest.TestCase):
    """Unit tests for _request_with_retry()."""

    def test_success_first_attempt(self):
        """Normal successful request returns on first try."""
        with patch.object(m, 'urlopen') as mock:
            mock.return_value = io.BytesIO(b'{"ok": true}')
            resp = m._request_with_retry(Request('http://localhost/x'))
            self.assertEqual(json.loads(resp.read()), {"ok": True})
            self.assertEqual(mock.call_count, 1)

    def test_retry_on_urlerror(self):
        """URLError is retried up to max_retries times."""
        with patch.object(m, 'urlopen') as mock:
            mock.side_effect = [URLError('conn refused'),
                                URLError('conn refused'),
                                io.BytesIO(b'{"ok": true}')]
            resp = m._request_with_retry(Request('http://localhost/x'),
                                        max_retries=3, delay=0.01)
            self.assertEqual(json.loads(resp.read()), {"ok": True})
            self.assertEqual(mock.call_count, 3)

    def test_retry_on_http_503(self):
        """HTTP 503 is retried (server error)."""
        with patch.object(m, 'urlopen') as mock:
            mock.side_effect = [
                HTTPError('http://localhost/x', 503, 'Service Unavailable',
                          {}, io.BytesIO(b'')),
                io.BytesIO(b'{"ok": true}')
            ]
            resp = m._request_with_retry(Request('http://localhost/x'),
                                        max_retries=2, delay=0.01)
            self.assertEqual(json.loads(resp.read()), {"ok": True})
            self.assertEqual(mock.call_count, 2)

    def test_no_retry_on_http_404(self):
        """HTTP 404 is NOT retried (client error)."""
        with patch.object(m, 'urlopen') as mock:
            mock.side_effect = HTTPError('http://localhost/x', 404, 'Not Found',
                                         {}, io.BytesIO(b''))
            with self.assertRaises(HTTPError):
                m._request_with_retry(Request('http://localhost/x'),
                                    max_retries=3, delay=0.01)
            self.assertEqual(mock.call_count, 1)

    def test_http_error_body_is_kept_for_diagnostics(self):
        """The provider's explanation survives the close().

        Gemini answers a payload carrying a non-OpenAI field with
        `400 {"error": {"message": "Invalid JSON payload received. Unknown name
        "top_k": Cannot find field."}}`. `str(HTTPError)` alone only says "HTTP
        Error 400: Bad Request", which is exactly what made the `/agentic`
        failure opaque; the body is read before `_close_http_error()`.
        """
        body = ('{"error": {"code": 400, "message": '
                '"Invalid JSON payload received. Unknown name \\"top_k\\": '
                'Cannot find field.", "status": "INVALID_ARGUMENT"}}')
        err = HTTPError('http://localhost/x', 400, 'Bad Request', {},
                        io.BytesIO(body.encode('utf-8')))
        with patch.object(m, 'urlopen', side_effect=err):
            with self.assertRaises(HTTPError):
                m._request_with_retry(Request('http://localhost/x'),
                                      max_retries=3, delay=0.01)
        self.assertIn('top_k', err.api_body)
        message = m.http_error_message(err)
        self.assertIn('HTTP Error 400', message)
        self.assertIn('Unknown name "top_k"', message)
        self.assertNotIn('\n', message)

    def test_http_error_plain_body_is_flattened(self):
        """A non-JSON body is shown as one bounded line."""
        err = HTTPError('http://localhost/x', 502, 'Bad Gateway', {},
                        io.BytesIO(b'  upstream   timeout\n'))
        m._attach_http_error_body(err)
        self.assertEqual(m.http_error_message(err),
                         'HTTP Error 502: Bad Gateway \u2014 upstream timeout')
        err.close()

    def test_http_error_message_leaves_non_http_errors_alone(self):
        self.assertEqual(m.http_error_message(RuntimeError('boom')), 'boom')

    def test_retry_on_http_429_honours_retry_after(self):
        """429 is transient for chat paths, and Retry-After drives the wait."""
        err = HTTPError('http://localhost/x', 429, 'Too Many Requests',
                        {'Retry-After': '7'}, io.BytesIO(b'{}'))
        with patch.object(m, 'urlopen') as mock, patch.object(m.time, 'sleep') as sleep:
            mock.side_effect = [err, io.BytesIO(b'{"ok": true}')]
            resp = m._request_with_retry(
                Request('http://localhost/x'), max_retries=2, delay=0.01,
                max_retry_after=m.RETRY_AFTER_MAX_SECONDS)
            self.assertEqual(json.loads(resp.read()), {"ok": True})
            self.assertEqual(mock.call_count, 2)
        sleep.assert_called_once_with(7.0)

    def test_429_is_definitive_without_opt_in(self):
        """Probes/token counters keep failing fast instead of sleeping."""
        err = HTTPError('http://localhost/x', 429, 'Too Many Requests',
                        {'Retry-After': '60'}, io.BytesIO(b'{}'))
        with patch.object(m, 'urlopen') as mock, patch.object(m.time, 'sleep') as sleep:
            mock.side_effect = err
            with self.assertRaises(HTTPError):
                m._request_with_retry(Request('http://localhost/x'),
                                      max_retries=3, delay=0.01)
            self.assertEqual(mock.call_count, 1)
        sleep.assert_not_called()

    def test_429_retry_hint_is_read_from_the_body(self):
        """Gemini says 'Please retry in 44.9s' in the JSON body, no header."""
        body = (b'{"error": {"code": 429, "message": "Quota exceeded. '
                b'Please retry in 44.9s.", "status": "RESOURCE_EXHAUSTED"}}')
        err = HTTPError('http://localhost/x', 429, 'Too Many Requests', {},
                        io.BytesIO(body))
        with patch.object(m, 'urlopen') as mock, patch.object(m.time, 'sleep') as sleep:
            mock.side_effect = [err, io.BytesIO(b'{}')]
            m._request_with_retry(Request('http://localhost/x'),
                                  max_retries=2, delay=0.01,
                                  max_retry_after=m.RETRY_AFTER_MAX_SECONDS)
        sleep.assert_called_once_with(44.9)

    def test_retry_hint_beyond_the_cap_fails_fast(self):
        """A quota window longer than the cap cannot be waited out."""
        err = HTTPError('http://localhost/x', 429, 'Too Many Requests',
                        {'Retry-After': '3600'}, io.BytesIO(b'{}'))
        with patch.object(m, 'urlopen') as mock, patch.object(m.time, 'sleep') as sleep:
            mock.side_effect = err
            with self.assertRaises(HTTPError):
                m._request_with_retry(Request('http://localhost/x'),
                                      max_retries=3, delay=0.01,
                                      max_retry_after=m.RETRY_AFTER_MAX_SECONDS)
            self.assertEqual(mock.call_count, 1)
        sleep.assert_not_called()

    def test_daily_quota_hint_fails_fast(self):
        """'retry in 22h33m9.5s' is parsed, and not mistaken for 9.5s."""
        body = (b'{"error": {"code": 429, "message": "Quota exceeded. '
                b'Please retry in 22h33m9.580143942s."}}')
        err = HTTPError('http://localhost/x', 429, 'Too Many Requests', {},
                        io.BytesIO(body))
        m._attach_http_error_body(err)
        self.assertGreater(m._retry_after_seconds(err), 22 * 3600)
        err.close()
        err = HTTPError('http://localhost/x', 429, 'Too Many Requests', {},
                        io.BytesIO(body))
        with patch.object(m, 'urlopen') as mock, patch.object(m.time, 'sleep') as sleep:
            mock.side_effect = err
            with self.assertRaises(HTTPError):
                m._request_with_retry(Request('http://localhost/x'),
                                      max_retries=3, delay=0.01,
                                      max_retry_after=m.RETRY_AFTER_MAX_SECONDS)
            self.assertEqual(mock.call_count, 1)
        sleep.assert_not_called()

    def test_429_exhausted_still_raises_with_the_body(self):
        """After the last attempt the 429 surfaces (and keeps its body)."""
        body = b'{"error": {"message": "limit: 5"}}'
        err = HTTPError('http://localhost/x', 429, 'Too Many Requests', {},
                        io.BytesIO(body))
        with patch.object(m, 'urlopen', side_effect=err), \
                patch.object(m.time, 'sleep'):
            with self.assertRaises(HTTPError):
                m._request_with_retry(Request('http://localhost/x'),
                                      max_retries=2, delay=0.01,
                                      max_retry_after=m.RETRY_AFTER_MAX_SECONDS)
        self.assertIn('limit: 5', m.http_error_message(err))

    def test_retry_on_connectionerror(self):
        """ConnectionError is retried."""
        with patch.object(m, 'urlopen') as mock:
            mock.side_effect = [ConnectionError('reset'),
                                io.BytesIO(b'{"ok": true}')]
            resp = m._request_with_retry(Request('http://localhost/x'),
                                        max_retries=2, delay=0.01)
            self.assertEqual(json.loads(resp.read()), {"ok": True})
            self.assertEqual(mock.call_count, 2)

    def test_no_retry_on_connection_refused(self):
        """ECONNREFUSED is definitive: one attempt, no delay.

        The offline suite used to spend ~80 % of its wall time sleeping between
        doomed retries of a dead `127.0.0.1:11434` (178 refused handshakes ≈
        118 s of `time.sleep`): a refusal comes back in milliseconds, so a retry
        can only delay the error.
        """
        with patch.object(m, 'urlopen') as mock:
            mock.side_effect = URLError(
                ConnectionRefusedError(111, 'Connection refused'))
            started = time.monotonic()
            with self.assertRaises(URLError):
                m._request_with_retry(Request('http://localhost/x'),
                                      max_retries=3, delay=0.5)
            self.assertEqual(mock.call_count, 1)
            self.assertLess(time.monotonic() - started, 0.4)

    def test_no_retry_on_unresolvable_host(self):
        """EAI_NONAME is definitive too: the name will not resolve next second."""
        with patch.object(m, 'urlopen') as mock:
            mock.side_effect = URLError(socket.gaierror(-2, 'Name or service not known'))
            started = time.monotonic()
            with self.assertRaises(URLError):
                m._request_with_retry(Request('http://x/api/tokenize'),
                                      max_retries=3, delay=0.5)
            self.assertEqual(mock.call_count, 1)
            self.assertLess(time.monotonic() - started, 0.4)

    def test_retry_still_happens_on_transient_dns(self):
        """EAI_AGAIN is a temporary resolver failure, so it keeps its retry."""
        with patch.object(m, 'urlopen') as mock:
            mock.side_effect = [URLError(socket.gaierror(-3, 'Try again')),
                                io.BytesIO(b'{}')]
            resp = m._request_with_retry(Request('http://x/api/tags'),
                                         max_retries=2, delay=0.01)
            self.assertEqual(resp.read(), b'{}')
            self.assertEqual(mock.call_count, 2)

    def test_retry_still_happens_on_a_timeout(self):
        """A timeout is transient, so it keeps its retry."""
        with patch.object(m, 'urlopen') as mock:
            mock.side_effect = [URLError(TimeoutError('timed out')),
                                io.BytesIO(b'{"ok": true}')]
            resp = m._request_with_retry(Request('http://localhost/x'),
                                         max_retries=2, delay=0.01)
            self.assertEqual(json.loads(resp.read()), {"ok": True})
            self.assertEqual(mock.call_count, 2)

    def test_definitive_helper_looks_through_the_wrapper(self):
        """The failure is recognised through URLError and through causes."""
        direct = ConnectionRefusedError(111, 'Connection refused')
        self.assertTrue(m._is_definitive_network_failure(direct))
        self.assertTrue(m._is_definitive_network_failure(URLError(direct)))
        wrapped = RuntimeError('outer')
        wrapped.__cause__ = direct
        self.assertTrue(m._is_definitive_network_failure(wrapped))
        self.assertFalse(m._is_definitive_network_failure(URLError('conn refused')))
        self.assertFalse(m._is_definitive_network_failure(URLError(TimeoutError('t'))))

    def test_exhausted_retries_raises(self):
        """After exhausting retries, the exception is raised."""
        with patch.object(m, 'urlopen') as mock:
            mock.side_effect = URLError('always down')
            with self.assertRaises(URLError):
                m._request_with_retry(Request('http://localhost/x'),
                                    max_retries=3, delay=0.01)
            self.assertEqual(mock.call_count, 3)

    def test_retry_shows_warning_on_stderr(self):
        """[RETRY] warning is written to stderr on each retry."""
        with patch.object(m, 'urlopen') as mock:
            mock.side_effect = [URLError('fail'), io.BytesIO(b'{}')]
            stderr = io.StringIO()
            old_stderr, sys.stderr = sys.stderr, stderr
            try:
                m._request_with_retry(Request('http://localhost/x'),
                                    max_retries=2, delay=0.01)
            finally:
                sys.stderr = old_stderr
            self.assertIn('[RETRY]', stderr.getvalue())
            self.assertIn('next attempt 2/2', stderr.getvalue())

    def test_exhausted_retries_shows_giving_up_banner(self):
        """A final banner is printed before the exception is raised."""
        with patch.object(m, 'urlopen') as mock:
            mock.side_effect = URLError('always down')
            stderr = io.StringIO()
            old_stderr, sys.stderr = sys.stderr, stderr
            try:
                with self.assertRaises(URLError):
                    m._request_with_retry(Request('http://localhost/x'),
                                        max_retries=2, delay=0.01)
            finally:
                sys.stderr = old_stderr
            self.assertIn('[RETRY]', stderr.getvalue())
            self.assertIn('giving up', stderr.getvalue())

    def test_timeout_passed_through(self):
        """timeout= kwarg is forwarded to urlopen."""
        with patch.object(m, 'urlopen') as mock:
            mock.return_value = io.BytesIO(b'{}')
            m._request_with_retry(Request('http://localhost/x'), timeout=5)
            _, kwargs = mock.call_args
            self.assertEqual(kwargs.get('timeout'), 5)

    @any_backend
    def test_live_backend_success(self):
        """Live backend returns models (integration)."""
        if BACKEND_TYPE == 'llamacpp':
            models = m.fetch_models_llamacpp(BACKEND_URL)
        else:
            models = m.fetch_models_ollama(BACKEND_URL)
        self.assertIsInstance(models, list)
        self.assertGreater(len(models), 0)


# ============================================================================
# 2.  CommandContext.reset() preserves preferences
# ============================================================================

class TestResetPreservesPreferences(unittest.TestCase):
    """reset() must only wipe conversation state, not preferences."""

    def setUp(self):
        m.CommandContext._instance = None
        m.CommandContext._initialized = False
        self.ctx = m.CommandContext()
        # Set some user preferences
        self.ctx.force_no_thinking = True
        self.ctx.debug_mode = True
        self.ctx.debug_manager.set_level('all', 'trace')
        self.ctx.system_prompt = 'Custom prompt'
        self.ctx.context_size = 8192
        self.ctx.models = ['model1', 'model2']
        self.ctx.stream_enabled = False
        # Add some conversation state that SHOULD be wiped
        self.ctx.current_images = ['img1']
        self.ctx.total_queries = 10
        self.ctx.total_tokens_generated = 500
        self.ctx.total_prompt_tokens = 200
        self.ctx.total_time_spent = 30.0
        self.ctx.total_chars_generated = 1000
        self.ctx.query_history = ['q1', 'q2']
        self.ctx.context_window_size = 4096
        self.ctx.current_context_tokens = 512

    def test_preserved_after_reset(self):
        """Preferences survive reset()."""
        self.ctx.reset()
        self.assertTrue(self.ctx.force_no_thinking)
        self.assertTrue(self.ctx.debug_mode)
        # set_level('all', 'trace') stores the numeric level (3)
        self.assertEqual(self.ctx.debug_manager.get_level('all'), 3)
        self.assertEqual(self.ctx.system_prompt, 'Custom prompt')
        self.assertEqual(self.ctx.context_size, 8192)
        self.assertEqual(self.ctx.models, ['model1', 'model2'])
        self.assertFalse(self.ctx.stream_enabled)

    def test_conversation_wiped_after_reset(self):
        """Conversation state is zeroed by reset()."""
        self.ctx.reset()
        self.assertEqual(self.ctx.current_images, [])
        self.assertEqual(self.ctx.total_queries, 0)
        self.assertEqual(self.ctx.total_tokens_generated, 0)
        self.assertEqual(self.ctx.total_prompt_tokens, 0)
        self.assertEqual(self.ctx.total_time_spent, 0.0)
        self.assertEqual(self.ctx.total_chars_generated, 0)
        self.assertEqual(self.ctx.query_history, [])
        self.assertEqual(self.ctx.context_window_size, 0)
        self.assertEqual(self.ctx.current_context_tokens, 0)

    def test_shell_timeout_default(self):
        """shell_timeout defaults to 5."""
        self.assertEqual(self.ctx.shell_timeout, 5)


# ============================================================================
# 2b. Singleton testing fragility
# ============================================================================

class TestSingletonFragility(unittest.TestCase):
    """CommandContext is a singleton — tests must reset _instance between runs.

    This test class verifies the singleton behavior and documents the manual
    reset pattern required by all test files. See AGENTS.md "Singleton testing
    fragility" for the pending fix (dep-injection or context manager).
    """

    def setUp(self):
        m.CommandContext._instance = None
        m.CommandContext._initialized = False
        self.ctx = m.CommandContext()

    def tearDown(self):
        m.CommandContext._instance = None
        m.CommandContext._initialized = False

    def test_singleton_returns_same_instance(self):
        """Two CommandContext() calls return the exact same object."""
        ctx2 = m.CommandContext()
        self.assertIs(self.ctx, ctx2)

    def test_state_leaks_without_reset(self):
        """Without _instance reset, state leaks across 'new' contexts."""
        self.ctx.system_prompt = "Leaked value"
        ctx2 = m.CommandContext()
        self.assertEqual(ctx2.system_prompt, "Leaked value")

    def test_manual_reset_enables_new_instance(self):
        """Setting _instance = None allows a fresh singleton."""
        self.ctx.system_prompt = "Should be isolated"
        m.CommandContext._instance = None
        m.CommandContext._initialized = False
        ctx2 = m.CommandContext()
        self.assertIsNot(self.ctx, ctx2)
        self.assertEqual(ctx2.system_prompt, m.DEFAULT_SYSTEM_PROMPT)

    def test_teardown_resets_for_next_test(self):
        """tearDown resets so next test starts clean."""
        self.ctx.system_prompt = "From test_teardown_resets"
        # tearDown will reset; the next test will confirm isolation

    def test_next_test_starts_clean_after_teardown(self):
        """Verifies tearDown reset isolates tests."""
        self.assertEqual(self.ctx.system_prompt, m.DEFAULT_SYSTEM_PROMPT)


# ============================================================================
# 2c. Path traversal protection
# ============================================================================

class TestPathTraversal(unittest.TestCase):
    """All tool handlers must reject paths that escape the CWD.

    Each test passes a path that resolves outside the current working directory
    (e.g. ../etc/passwd or /tmp/foo) and verifies the handler returns
    a "Path traversal denied" error without touching the filesystem.
    """

    def setUp(self):
        m.CommandContext._instance = None
        m.CommandContext._initialized = False
        self.ctx = m.CommandContext()
        self.ctx.auto_confirm = True
        self.reg = m.ToolRegistry(ctx=self.ctx)

    def tearDown(self):
        m.CommandContext._instance = None
        m.CommandContext._initialized = False

    # -- via ToolRegistry execute() --

    def test_read_file_rejects_traversal(self):
        result = self.reg.execute("read_file", {"file": "../etc/passwd"})
        self.assertFalse(result["success"])
        error = result.get("error", "")
        # `../etc/passwd` is outside the project; when the checkout lives under
        # $HOME it lands inside $HOME but was not requested explicitly, which is
        # a distinct (and more precise) denial reason.
        self.assertTrue("outside the project and $HOME" in error
                        or "not requested explicitly" in error, error)
        self.assertIn("path_policy", error)

    def test_read_file_rejects_absolute_outside(self):
        result = self.reg.execute("read_file", {"file": "/var/lib/aq-probe.txt"})
        self.assertFalse(result["success"])
        self.assertIn("outside the project and $HOME", result.get("error", ""))
        self.assertIn("path_policy", result.get("error", ""))

    def test_read_file_absolute_system_proc(self):
        # /proc is `ask` by default; non-TTY runs deny it (bypass-immune).
        result = self.reg.execute("read_file", {"file": "/proc/version"})
        self.assertFalse(result["success"])
        self.assertIn("denied by path ACL rule", result.get("error", ""))
        # After a session allow, the read goes through.
        self.ctx.path_acl.add("read", "allow", "/proc", source="session")
        result = self.reg.execute("read_file", {"file": "/proc/version"})
        self.assertTrue(result["success"])
        self.assertIn("Linux", result.get("output", ""))

    def test_read_file_missing_slash_system_path(self):
        result = self.reg.execute("read_file", {"file": "proc/self/cgroup"})
        self.assertFalse(result["success"])
        self.assertIn("denied by path ACL rule", result.get("error", ""))
        self.ctx.path_acl.add("read", "allow", "/proc", source="session")
        result = self.reg.execute("read_file", {"file": "proc/self/cgroup"})
        self.assertTrue(result["success"])
        self.assertIn("slice", result.get("output", ""))

    def test_read_file_blocks_sensitive_proc(self):
        result = self.reg.execute("read_file", {"file": "/proc/1/mem"})
        self.assertFalse(result["success"])
        self.assertIn("System file blocked", result.get("error", ""))

    def test_read_file_blocks_environ(self):
        result = self.reg.execute("read_file", {"file": "/proc/self/environ"})
        self.assertFalse(result["success"])
        self.assertIn("System file blocked", result.get("error", ""))

    def test_read_file_system_path_not_enabled_for_write(self):
        result = self.reg.execute("write_file", {"file": "/proc/self/cgroup", "content": "x"})
        self.assertFalse(result["success"])
        self.assertIn("denied by path ACL rule", result.get("error", ""))

    def test_write_file_rejects_traversal(self):
        result = self.reg.execute("write_file", {"file": "../outside.txt", "content": "x"})
        self.assertFalse(result["success"])
        self.assertIn("write outside the project and $HOME", result.get("error", ""))

    def test_list_directory_rejects_traversal(self):
        result = self.reg.execute("list_directory", {"path": "../"})
        self.assertFalse(result["success"])
        error = result.get("error", "")
        self.assertTrue("outside the project and $HOME" in error
                        or "not requested explicitly" in error, error)

    def test_edit_file_rejects_traversal(self):
        result = self.reg.execute("edit_file", {"file": "../etc/passwd", "old_string": "root", "new_string": "toor"})
        self.assertFalse(result["success"])
        self.assertIn("write outside the project and $HOME", result.get("error", ""))

    def test_apply_patch_rejects_traversal(self):
        """apply_patch must reject patches targeting files outside CWD."""
        patch = "*** Update File: ../outside.txt\n@@ -1 +1 @@\n-old\n+new\n"
        result = self.reg.execute("apply_patch", {"patch_text": patch})
        self.assertFalse(result["success"])
        self.assertIn("Path traversal denied", result.get("error", ""))

    # -- direct call to _apply_unified_diff --

    def test_apply_unified_diff_rejects_traversal_direct(self):
        """Direct call to _apply_unified_diff with traversal path."""
        patch = "*** Update File: ../etc/hosts\n@@ -1 +1 @@\n-old\n+new\n"
        result = m._apply_unified_diff(patch)
        self.assertFalse(result["success"])
        self.assertIn("Path traversal denied", result.get("error", ""))

    def test_apply_unified_diff_rejects_move_traversal(self):
        """Move operation to outside CWD must be rejected."""
        patch = "*** Move to: ../outside_dir/\n--- a/file.txt\n+++ b/file.txt\n@@ -1 +1 @@\n-old\n+new\n"
        result = m._apply_unified_diff(patch)
        self.assertFalse(result["success"])
        self.assertIn("Path traversal denied", result.get("error", ""))


class TestUnifiedDiffHunkParsing(unittest.TestCase):
    """_parse_unified_hunks must use old-file (group 1) coordinates, not new-file (group 3)."""

    def test_parse_unified_hunks_uses_old_file_coordinates(self):
        """Hunk @@ -50,5 +60,5 @@ should set start=50, not start=60."""
        body = (
            "--- a/test.txt\n"
            "+++ b/test.txt\n"
            "@@ -50,5 +60,5 @@\n"
            " context\n"
            "-old_line\n"
            "+new_line\n"
            " context\n"
        )
        hunks, path, is_delete = m._parse_unified_hunks(body)
        self.assertEqual(len(hunks), 1)
        self.assertEqual(
            hunks[0]["start"], 50,
            f"Expected start=50 (old-file coordinate), got start={hunks[0]['start']}"
        )

    def test_parse_unified_hunks_start_not_end(self):
        """Multi-hunk diff where old/new coordinates differ."""
        body = (
            "--- a/test.txt\n"
            "+++ b/test.txt\n"
            "@@ -10,3 +10,5 @@\n"
            " line1\n"
            " line2\n"
            "+inserted_a\n"
            "+inserted_b\n"
            " line3\n"
            "@@ -15,2 +20,2 @@\n"
            " unchanged\n"
            "-gone\n"
            "+added\n"
        )
        hunks, path, is_delete = m._parse_unified_hunks(body)
        self.assertEqual(len(hunks), 2)
        self.assertEqual(
            hunks[1]["start"], 15,
            f"Second hunk: expected start=15 (old-file), got start={hunks[1]['start']}"
        )

    def test_parse_unified_hunks_blank_lines(self):
        """Empty lines in hunks must not cause premature truncation (regression: break on empty line)."""
        body = (
            "--- a/test.txt\n"
            "+++ b/test.txt\n"
            "@@ -1,5 +1,5 @@\n"
            " line1\n"
            "-\n"
            "+\n"
            " line3\n"
            " line4\n"
            " line5\n"
        )
        hunks, path, is_delete = m._parse_unified_hunks(body)
        self.assertEqual(len(hunks), 1)
        self.assertEqual(len(hunks[0]["old_lines"]), 5,
                         "old_lines truncated by blank line break")
        self.assertEqual(len(hunks[0]["new_lines"]), 5,
                         "new_lines truncated by blank line break")

    def test_parse_unified_hunks_trailing_empty_line(self):
        """Hunk ending with an empty line must not truncate."""
        body = (
            "--- a/test.txt\n"
            "+++ b/test.txt\n"
            "@@ -1,2 +1,2 @@\n"
            "-old\n"
            "+new\n"
            "\n"
        )
        hunks, path, is_delete = m._parse_unified_hunks(body)
        self.assertEqual(len(hunks), 1)
        self.assertEqual(len(hunks[0]["old_lines"]), 2)
        self.assertEqual(len(hunks[0]["new_lines"]), 2)

    def test_apply_unified_diff_no_trailing_newline(self):
        """_apply_unified_diff must not reject patches on files lacking terminal newline (regression)."""
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            old_cwd = os.getcwd()
            os.chdir(tmpdir)
            try:
                with open("test.txt", "w") as f:
                    f.write("hello\nworld")
                patch = (
                    "--- a/test.txt\n"
                    "+++ b/test.txt\n"
                    "@@ -1,2 +1,2 @@\n"
                    " hello\n"
                    "-world\n"
                    "+earth\n"
                )
                result = m._apply_unified_diff(patch)
                self.assertTrue(result["success"], msg=result.get("error", ""))
                with open("test.txt") as f:
                    content = f.read()
                self.assertIn("earth", content)
            finally:
                os.chdir(old_cwd)

    def test_apply_unified_diff_blank_lines_in_patch(self):
        """_apply_unified_diff must handle patches containing blank context lines."""
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            old_cwd = os.getcwd()
            os.chdir(tmpdir)
            try:
                with open("test.txt", "w") as f:
                    f.write("a\n\nc")
                patch = (
                    "--- a/test.txt\n"
                    "+++ b/test.txt\n"
                    "@@ -1,3 +1,3 @@\n"
                    " a\n"
                    " \n"
                    "-c\n"
                    "+C\n"
                )
                result = m._apply_unified_diff(patch)
                self.assertTrue(result["success"], msg=result.get("error", ""))
                with open("test.txt") as f:
                    content = f.read()
                self.assertIn("C", content)
            finally:
                os.chdir(old_cwd)


class TestBareAtAtHunk(unittest.TestCase):
    """Bare `@@` hunks (opencode "match anywhere", no line numbers) must apply.

    Regression: the agent's apply_patch calls used `@@` with no line numbers,
    which `_parse_unified_hunks` silently dropped → empty hunks → the file was
    rewritten unchanged but reported "Patched" success, so the model looped.
    """

    def _apply(self, content, patch):
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            old_cwd = os.getcwd()
            os.chdir(tmpdir)
            try:
                with open("test.txt", "w") as f:
                    f.write(content)
                result = m._apply_unified_diff(patch)
                with open("test.txt") as f:
                    after = f.read()
                return result, after
            finally:
                os.chdir(old_cwd)

    def test_bare_hunk_replaces_anywhere(self):
        content = ("#define PORT \"8000\"\n"
                   "void serve(void);\n")
        patch = ("*** Update File: test.txt\n"
                 "@@\n"
                 "-#define PORT \"8000\"\n"
                 "+#define PORT \"15000\"\n")
        result, after = self._apply(content, patch)
        self.assertTrue(result["success"], msg=result.get("error", ""))
        self.assertIn('#define PORT "15000"', after)
        self.assertNotIn('#define PORT "8000"', after)

    def test_bare_hunk_mid_file(self):
        content = "line one\n#define PORT \"8000\"\nline three\n"
        patch = ("*** Update File: test.txt\n"
                 "@@\n"
                 "-#define PORT \"8000\"\n"
                 "+#define PORT \"9000\"\n")
        result, after = self._apply(content, patch)
        self.assertTrue(result["success"], msg=result.get("error", ""))
        self.assertIn('#define PORT "9000"', after)
        self.assertEqual(after.splitlines()[0], "line one")

    def test_bare_hunk_context_anchor(self):
        content = "int main(void) {\n    return 0;\n}\n"
        patch = ("*** Update File: test.txt\n"
                 "@@\n"
                 " int main(void) {\n"
                 "-    return 0;\n"
                 "+    return 42;\n"
                 "}\n")
        result, after = self._apply(content, patch)
        self.assertTrue(result["success"], msg=result.get("error", ""))
        self.assertIn("return 42;", after)

    def test_bare_hunk_pure_addition_appends(self):
        content = "first\n"
        patch = ("*** Update File: test.txt\n"
                 "@@\n"
                 "+appended line\n")
        result, after = self._apply(content, patch)
        self.assertTrue(result["success"], msg=result.get("error", ""))
        self.assertEqual(after.splitlines()[-1], "appended line")
        self.assertEqual(after.splitlines()[0], "first")

    def test_bare_hunk_no_match_reports_failure(self):
        content = "some content\n"
        patch = ("*** Update File: test.txt\n"
                 "@@\n"
                 "-this line is not present\n"
                 "+replaced\n")
        result, after = self._apply(content, patch)
        self.assertFalse(result["success"])
        self.assertIn("No hunks matched", result.get("error", ""))
        self.assertNotIn("replaced", after)

    def test_numbered_hunk_still_works(self):
        content = "old\nkeep\n"
        patch = ("*** Update File: test.txt\n"
                 "@@ -1,1 +1,1 @@\n"
                 "-old\n"
                 "+new\n")
        result, after = self._apply(content, patch)
        self.assertTrue(result["success"], msg=result.get("error", ""))
        self.assertTrue(after.startswith("new\n"))

    def test_bare_hunk_parsed_by_sections(self):
        patch = ("*** Update File: test.txt\n"
                 "@@\n"
                 "-old\n"
                 "+new\n")
        sections = m._parse_patch_sections(patch)
        self.assertEqual(len(sections), 1)
        self.assertEqual(len(sections[0]["hunks"]), 1,
                         "Bare @@ hunk was dropped by _parse_unified_hunks")
        self.assertEqual(sections[0]["hunks"][0]["start"], -1)


class TestParsePatchSections(unittest.TestCase):
    """_parse_patch_sections must correctly parse OpenCode-style markers with --- headers."""

    def test_parse_patch_sections_opencode_with_hunks(self):
        """OpenCode *** Update File: marker followed by ---/+++ must extract hunks (regression: breakpoint bug)."""
        patch = (
            "*** Update File: test.txt\n"
            "--- a/test.txt\n"
            "+++ b/test.txt\n"
            "@@ -1,2 +1,2 @@\n"
            "-hello\n"
            "+hi\n"
            " world\n"
        )
        sections = m._parse_patch_sections(patch)
        self.assertEqual(len(sections), 1, "Section was lost by premature loop exit")
        self.assertEqual(sections[0]["path"], "test.txt")
        self.assertEqual(len(sections[0]["hunks"]), 1, "Hunk not parsed — body was empty")

    def test_parse_patch_sections_opencode_multi_hunk(self):
        """Multiple hunks under a single OpenCode marker must all be captured."""
        patch = (
            "*** Update File: test.txt\n"
            "--- a/test.txt\n"
            "+++ b/test.txt\n"
            "@@ -1,3 +1,3 @@\n"
            "-a\n"
            "+A\n"
            " b\n"
            " c\n"
            "@@ -10,2 +10,2 @@\n"
            " d\n"
            "-e\n"
            "+E\n"
        )
        sections = m._parse_patch_sections(patch)
        self.assertEqual(len(sections), 1)
        self.assertEqual(len(sections[0]["hunks"]), 2,
                         "Second hunk was truncated by premature loop exit")


# ============================================================================
# 3.  No bare `except:` remains
# ============================================================================
# 3.  No bare `except:` remains
# ============================================================================

class TestNoBareExcept(unittest.TestCase):
    """No bare 'except:' blocks should exist."""

    def test_no_bare_except_in_file(self):
        with open(m.__file__) as f:
            for i, line in enumerate(f, 1):
                stripped = line.strip()
                # Match lines that are exactly "except:" (possibly with comment)
                # but NOT "except Exception:" or "except (A, B):"
                if re.match(r'^except\s*:(#.*)?$', stripped):
                    self.fail(f"Bare 'except:' found at line {i}: {line}")


# ============================================================================
# 4.  `c()` function removed
# ============================================================================

class TestCRemoved(unittest.TestCase):
    """The dead c() function was removed."""

    def test_c_function_not_defined(self):
        self.assertFalse(hasattr(m, 'c'))

    def test_no_c_calls_in_file(self):
        """No calls to c(...) should appear in the source."""
        with open(m.__file__) as f:
            for i, line in enumerate(f, 1):
                if re.search(r'\bc\(', line) and 'colorize' not in line:
                    self.fail(f"Call to c() found at line {i}: {line}")


# ============================================================================
# 5.  HTMLStripper is module-level
# ============================================================================

class TestHTMLStripper(unittest.TestCase):
    """HTMLStripper must be a module-level class replacing old DataGatherer/FallbackHTMLStripper."""

    def test_htmlstripper_exists_at_module_level(self):
        self.assertTrue(hasattr(m, 'HTMLStripper'))
        self.assertTrue(isinstance(m.HTMLStripper, type))
        self.assertTrue(issubclass(m.HTMLStripper, m.HTMLParser))

    def test_htmlstripper_parses_html(self):
        stripper = m.HTMLStripper()
        stripper.feed('<html><body><p>Hello World</p></body></html>')
        self.assertIn('Hello World', stripper.get_text())

    def test_htmlstripper_skips_script(self):
        stripper = m.HTMLStripper()
        stripper.feed('<script>var x=1;</script><p>Visible</p>')
        self.assertNotIn('var x=1', stripper.get_text())
        self.assertIn('Visible', stripper.get_text())

    def test_htmlstripper_strips_tags(self):
        stripper = m.HTMLStripper()
        stripper.feed('<html><body><p>Hello <b>World</b></p></body></html>')
        result = stripper.get_text()
        self.assertIn('Hello', result)
        self.assertIn('World', result)
        self.assertNotIn('<b>', result)
        self.assertNotIn('<p>', result)


# ============================================================================
# 7.  ModelQuery.calculate_stats() is side-effect-free
# ============================================================================

class TestCalculateStatsSideEffectFree(unittest.TestCase):
    """calculate_stats() must not mutate CommandContext."""

    def setUp(self):
        m.CommandContext._instance = None
        m.CommandContext._initialized = False
        self.ctx = m.CommandContext()
        self.mq = m.ModelQuery(BACKEND_URL, 'ollama', context=self.ctx)

    def test_does_not_call_update_stats(self):
        """calculate_stats must NOT call ctx.update_stats itself."""
        original_update = self.ctx.update_stats
        called = []
        def tracking_update(tokens, prompt_tokens, time_spent, chars):
            called.append(True)
            return original_update(tokens, prompt_tokens, time_spent, chars)
        self.ctx.update_stats = tracking_update

        stats = self.mq.calculate_stats(1.0, "hello world", {}, [])
        self.assertEqual(called, [],
                         "calculate_stats must not call ctx.update_stats")

    def test_returns_dict_with_expected_keys(self):
        stats = self.mq.calculate_stats(1.0, "hello world", {}, [])
        for key in ('eval_count', 'prompt_eval_count', 'total_context_tokens',
                     'total_time', 'tps', 'content_length'):
            self.assertIn(key, stats)

    def test_no_method_get_cumulative_stats(self):
        """get_cumulative_stats must not exist on ModelQuery."""
        self.assertFalse(hasattr(self.mq, 'get_cumulative_stats'))

    def test_no_method_reset_stats(self):
        """reset_stats must not exist on ModelQuery."""
        self.assertFalse(hasattr(self.mq, 'reset_stats'))


# ============================================================================
# 7b. calculate_stats() splits prefill / thinking / answer rates
# ============================================================================

class TestTokenStatsBreakdown(unittest.TestCase):
    """calculate_stats() reports prefill + thinking + answer-only throughput."""

    def setUp(self):
        m.CommandContext._instance = None
        m.CommandContext._initialized = False
        self.ctx = m.CommandContext()
        self.mq = m.ModelQuery('http://127.0.0.1:8080', 'llamacpp', context=self.ctx)

    def test_llamacpp_timings_split_thinking_and_answer(self):
        """llama.cpp predicted/prompt timings drive the split; parts sum to total."""
        usage = {
            'prompt_tokens': 1000, 'completion_tokens': 500,
            'prompt_ms': 2000.0, 'prompt_per_second': 500.0,
            'predicted_ms': 10000.0, 'predicted_per_second': 50.0,
        }
        stats = self.mq.calculate_stats(14.0, 'a' * 400, usage, None, thought='t' * 600)
        self.assertAlmostEqual(stats['prefill_tps'], 500.0)
        self.assertAlmostEqual(stats['tps'], 50.0)
        self.assertEqual(stats['think_tokens'] + stats['answer_tokens'], 500)
        self.assertGreater(stats['think_tokens'], 0)
        self.assertGreater(stats['answer_tokens'], 0)
        self.assertGreater(stats['answer_tps'], 0.0)

    def test_prefill_excluded_from_decode_rate(self):
        """Decode rate uses server generation rate, not eval_count/total_time."""
        usage = {'prompt_tokens': 1000, 'completion_tokens': 500,
                 'predicted_per_second': 50.0}
        stats = self.mq.calculate_stats(13.6, 'a' * 400, usage, None)
        # Naive eval_count / total_time would be 36.8 t/s (prefill diluted).
        self.assertAlmostEqual(stats['tps'], 50.0)

    def test_ollama_nanosecond_durations(self):
        """Ollama prompt_eval_duration/eval_duration (ns) are converted to rates."""
        usage = {'prompt_eval_count': 800, 'eval_count': 200,
                 'prompt_eval_duration': 2_000_000_000, 'eval_duration': 5_000_000_000}
        stats = self.mq.calculate_stats(7.5, 'hello world ' * 20, usage, None)
        self.assertAlmostEqual(stats['prefill_tps'], 400.0)
        self.assertAlmostEqual(stats['tps'], 40.0)
        self.assertEqual(stats['think_tokens'], 0)
        self.assertEqual(stats['answer_tokens'], 200)
        self.assertAlmostEqual(stats['answer_tps'], 40.0)

    def test_client_phase_fallback_without_server_timing(self):
        """Cloud backends with no timings fall back to client phase timestamps."""
        usage = {'prompt_tokens': 300, 'completion_tokens': 100}
        phase = {'start': 0.0, 'first_token': 3.0, 'first_content': 6.0, 'end': 10.0}
        stats = self.mq.calculate_stats(10.0, 'x' * 200, usage, None,
                                        thought='y' * 300, phase_times=phase)
        self.assertAlmostEqual(stats['prefill_tps'], 100.0)
        self.assertGreater(stats['think_tps'], 0.0)
        self.assertGreater(stats['answer_tps'], 0.0)

    def test_no_usage_estimates_generation(self):
        """Without server usage, eval_count/tps still come from text estimation."""
        stats = self.mq.calculate_stats(4.0, 'some answer text here', {}, None)
        self.assertGreater(stats['eval_count'], 0)
        self.assertGreater(stats['tps'], 0.0)

    def test_print_stats_display_shows_breakdown(self):
        """Stats line advertises prefill, thinking and answer rates."""
        usage = {'prompt_tokens': 1000, 'completion_tokens': 500,
                 'prompt_per_second': 500.0, 'predicted_per_second': 50.0}
        stats = self.mq.calculate_stats(5.0, 'a' * 400, usage, None, thought='t' * 600)
        buf = io.StringIO()
        old_stderr = sys.stderr
        sys.stderr = buf
        try:
            self.mq.print_stats_display(stats)
        finally:
            sys.stderr = old_stderr
        out = buf.getvalue()
        self.assertIn('prefill', out)
        self.assertIn('think', out)
        self.assertIn('answer', out)
        self.assertIn('t/s', out)

    def test_print_stats_display_no_double_count_thinking_only(self):
        """Pure tool-call steps (thinking, no answer content) must not show a
        duplicate `gen` line that double-counts the think tokens."""
        usage = {'prompt_tokens': 1000, 'completion_tokens': 500,
                 'predicted_per_second': 50.0}
        stats = self.mq.calculate_stats(5.0, '', usage, None, thought='t' * 600)
        buf = io.StringIO()
        old_stderr = sys.stderr
        sys.stderr = buf
        try:
            self.mq.print_stats_display(stats)
        finally:
            sys.stderr = old_stderr
        out = buf.getvalue()
        self.assertIn('think', out)
        self.assertNotIn('gen ', out)
        self.assertNotIn('answer', out)


# ============================================================================
# 8.  --show and --show-details are both reachable
# ============================================================================

class TestShowModelFlags(unittest.TestCase):
    """Both --show and --show-details should route to separate functions."""

    def test_show_details_not_dead_code(self):
        """The 'elif args.show_details:' branch must be reachable.
        Verify by checking the source: 'if args.show:' followed by 'elif args.show_details:'.
        """
        with open(m.__file__) as f:
            lines = f.readlines()
        found = False
        for i, line in enumerate(lines):
            if 'if args.show:' in line:
                for j in range(i+1, min(i+10, len(lines))):
                    if 'elif args.show_details:' in lines[j]:
                        found = True
                        break
                break
        self.assertTrue(found,
                        "'elif args.show_details:' not reachable after 'if args.show:'")

    def test_show_and_show_details_are_separate_args(self):
        """Verify source has both --show and --show-details argument branches."""
        with open(m.__file__) as f:
            content = f.read()
        self.assertIn("--show-details", content)
        self.assertIn("show_model_details", content)


# ============================================================================
# 9.  urlopen replaced everywhere with _request_with_retry
# ============================================================================

class TestUrlopenReplaced(unittest.TestCase):
    """No direct urlopen() calls should remain (all via _request_with_retry)."""

    def test_no_bare_urlopen(self):
        with open(m.__file__) as f:
            content = f.read()
        # urlopen is still used in _request_with_retry itself and in imports
        # Count lines that use urlopen( which are NOT inside _request_with_retry
        lines = content.split('\n')
        in_retry = False
        bare_urlopen_lines = []
        for i, line in enumerate(lines, 1):
            if 'def _request_with_retry' in line:
                in_retry = True
            elif in_retry and 'def ' in line and 'def _request_with_retry' not in line:
                in_retry = False
            if 'urlopen(' in line and not in_retry:
                # Skip import line
                if 'from urllib.request import urlopen' in line:
                    continue
                # Skip startup probe lines (fast, non-retrying URL checks at launch)
                if '# startup-probe' in line:
                    continue
                # Skip the MaaS transport: it performs exactly ONE attempt and
                # owns its own 403/429/500 retry loop in MaaSGateway (the
                # generic helper retries 5xx only, with a fixed 1 s delay).
                if '# maas-transport' in line:
                    continue
                bare_urlopen_lines.append((i, line.strip()))
        self.assertEqual(bare_urlopen_lines, [],
                         f"Bare urlopen calls remain:\n" +
                         "\n".join(f"  L{n}: {t}" for n, t in bare_urlopen_lines))


# ============================================================================
# 10. Integration: /clear preserves preferences in live chat loop
# ============================================================================

class TestClearPreservesPreferences(unittest.TestCase):
    """/clear must only clear conversation, not preferences."""

    def setUp(self):
        m.CommandContext._instance = None
        m.CommandContext._initialized = False
        self.ctx = m.CommandContext()
        self.ctx.base_url = BACKEND_URL
        self.ctx.backend = BACKEND_TYPE
        self.ctx.model = SMALL_MODEL
        self.ctx.system_prompt = 'Test prompt'
        self.ctx.force_no_thinking = True
        self.ctx.debug_mode = True
        self.ctx.stream_enabled = True

    def test_clear_via_run_handle_clear(self):
        loop = m.ChatLoop(self.ctx)
        # Simulate some conversation context
        self.ctx.total_queries = 5
        self.ctx.current_context_tokens = 100
        self.ctx.current_images = ['img']
        self.ctx.query_history = ['hello', 'world']

        result = loop.run_handle_clear('/clear')
        self.assertFalse(result)  # Should return False (continue loop)

        # Preferences preserved
        self.assertTrue(self.ctx.force_no_thinking)
        self.assertTrue(self.ctx.debug_mode)
        self.assertEqual(self.ctx.system_prompt, 'Test prompt')
        self.assertTrue(self.ctx.stream_enabled)

        # Conversation wiped
        self.assertEqual(self.ctx.total_queries, 0)
        self.assertEqual(self.ctx.current_context_tokens, 0)
        self.assertEqual(self.ctx.current_images, [])
        self.assertEqual(self.ctx.query_history, [])

        # /clear re-fetches the context window from the backend. Offline it stays
        # 0 (see test_release.test_set_context_size_preserves_bar_after_clear), so
        # only assert the refetch when a backend is actually reachable.
        if HAS_OLLAMA or HAS_LLAMACPP:
            self.assertGreater(self.ctx.context_window_size, 0)


# ============================================================================
# 11. Integration: /switchmodel preserves messages
# ============================================================================

class TestSwitchmodelPreservesMessages(unittest.TestCase):
    """/switchmodel must preserve self.messages across model switch."""

    def setUp(self):
        m.CommandContext._instance = None
        m.CommandContext._initialized = False
        self.ctx = m.CommandContext()
        self.ctx.base_url = BACKEND_URL
        self.ctx.backend = BACKEND_TYPE
        self.ctx.model = SMALL_MODEL
        self.ctx.system_prompt = 'Reply in 1 word.'

    def test_switchmodel_keeps_messages(self):
        loop = m.ChatLoop(self.ctx)
        # messages is lazy-initialized in run_process_query; set it manually
        loop.messages = [{'role': 'system', 'content': self.ctx.system_prompt}]
        loop.messages.append({"role": "user", "content": "hello"})
        loop.messages.append({"role": "assistant", "content": "hi"})
        self.assertEqual(len(loop.messages), 3)

        # Switch model — suppress output
        import builtins
        captured = []
        original_print = builtins.print
        def capturing_print(*args, **kwargs):
            captured.extend(str(a) for a in args)
        builtins.print = capturing_print
        try:
            result = loop.run_handle_switchmodel('/switchmodel ' + SMALL_MODEL)
        finally:
            builtins.print = original_print

        # Messages should still be intact
        self.assertEqual(len(loop.messages), 3,
                         "Messages should be preserved across switchmodel")
        self.assertEqual(loop.messages[1]["role"], "user")
        self.assertEqual(loop.messages[2]["content"], "hi")


# ============================================================================
# 12. shell_timeout is configurable across all paths
# ============================================================================

class TestShellTimeout(unittest.TestCase):
    """shell_timeout must be set in batch and interactive paths."""

    def test_default_is_5(self):
        m.CommandContext._instance = None
        m.CommandContext._initialized = False
        ctx = m.CommandContext()
        self.assertEqual(ctx.shell_timeout, 5)


# ============================================================================
# 13. Model parameters, reasoning, and output controls
# ============================================================================

class TestInferenceParamsRegistry(unittest.TestCase):
    """Model-name matching must pick the most specific registry entry."""

    def test_qwen36_matches_own_entry_not_qwen3(self):
        params = m.get_inference_params('Qwen3.6-35B-A3B-UD-Q4_K_M.gguf')
        self.assertEqual(params['temperature'], 0.6)
        self.assertEqual(params['top_p'], 0.95)

    def test_qwen3_keeps_own_values(self):
        params = m.get_inference_params('qwen3:8b')
        self.assertEqual(params['temperature'], 0.5)
        self.assertEqual(params['top_p'], 0.9)

    def test_qwen35_not_swallowed_by_qwen36(self):
        params = m.get_inference_params('qwen3.5:9b')
        self.assertEqual(params['temperature'], 0.5)

    def test_unknown_model_falls_back_to_default(self):
        params = m.get_inference_params('some-random-model:latest')
        self.assertEqual(params, m.DEFAULT_INFERENCE_PARAMS)

    def test_qwen38_matches_own_entry_not_qwen3(self):
        # The served alias is what the backend reports; it must not fall through
        # to the generic "qwen3" key (0.5/0.9), which over-constrains sampling
        # on this reasoning checkpoint.
        for alias in ('qwen3.8-flash-next-unsloth-ud-iq4_xs',
                      'Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf',
                      'qwen3.8:27b'):
            params = m.get_inference_params(alias)
            self.assertEqual(params['temperature'], 1.0, alias)
            self.assertEqual(params['top_p'], 0.95, alias)
            self.assertEqual(params['top_k'], 20, alias)

    def test_registry_order_qwen38_before_qwen3(self):
        keys = list(m.MODEL_INFERENCE_PARAMS_REGISTRY)
        self.assertLess(keys.index('qwen3.8'), keys.index('qwen3'),
                        "qwen3.8 must be matched before generic qwen3")

    def test_glm5_flash_falls_back_to_defaults(self):
        """GLM-5.x (MaaS `glm-53-flash`) has no entry: the inherited glm-4.7
        profile stalled `/agentic` on that gateway, while the defaults work for
        the other MaaS families. Re-add only with a measured live run."""
        for alias in ('publishers/acme/models/glm-53-flash',
                      'glm-53-flash',
                      'glm-5.3-flash'):
            self.assertEqual(m.get_inference_params(alias),
                             m.DEFAULT_INFERENCE_PARAMS, alias)

    def test_glm47_keeps_its_entry(self):
        keys = list(m.MODEL_INFERENCE_PARAMS_REGISTRY)
        self.assertIn('glm-4.7', keys)
        self.assertNotIn('glm-5', keys)

    def test_registry_order_qwen36_before_qwen3(self):
        keys = list(m.MODEL_INFERENCE_PARAMS_REGISTRY)
        self.assertLess(keys.index('qwen3.6'), keys.index('qwen3'),
                        "qwen3.6 must be matched before generic qwen3")


class TestHy4Profile(unittest.TestCase):
    """Hy4-Flash must use native tools and leave sampling to Strata.

    Hy4's template defines its own XML dialect; Strata translates it only when
    the request uses the native `tools` array. Its model card also recommends
    temperature 0.9 / top_p 1.0 / top_k off, and Strata applies that profile
    only when the request carries no sampling fields at all.
    """

    def setUp(self):
        self.ctx = m.CommandContext()
        self._saved = (self.ctx.backend, self.ctx.base_url, self.ctx.model,
                       self.ctx.agentic_mode, self.ctx.context_window_size,
                       self.ctx.max_output_tokens)
        self.ctx.backend = 'strata'
        self.ctx.base_url = 'http://127.0.0.1:1'
        self.ctx.model = 'hy4-flash-sq-96'
        self.ctx.agentic_mode = True
        self.ctx.context_window_size = 196608
        self.ctx.max_output_tokens = m.DEFAULT_MAX_OUTPUT_TOKENS
        self.loop = m.ChatLoop(self.ctx)

    def tearDown(self):
        (self.ctx.backend, self.ctx.base_url, self.ctx.model,
         self.ctx.agentic_mode, self.ctx.context_window_size,
         self.ctx.max_output_tokens) = self._saved

    def test_native_tool_format(self):
        for alias in ('hy4-flash-sq-96', 'Hy4-Flash', 'tencent/Hy4-flash'):
            self.assertEqual(m.get_tool_format(alias), 'openai', alias)

    def test_no_sampling_override(self):
        for alias in ('hy4-flash-sq-96', 'Hy4-Flash'):
            self.assertEqual(m.get_inference_params(alias), {}, alias)

    def test_prompt_uses_tools_array_not_inline_defs(self):
        content, tools, send_tools_api = self.loop._agentic_prompt_and_tools()
        self.assertTrue(send_tools_api)
        self.assertIsNotNone(tools)
        self.assertEqual(len(tools), len(m.AGENTIC_TOOL_DEFS))
        self.assertNotIn('"name": "read_file"', content)
        self.assertIn(m.AGENTIC_FORMAT_NATIVE, content)

    def test_strata_payload_carries_no_sampling(self):
        params = m.get_inference_params(self.ctx.model)
        payload = m.RequestBuilder(self.ctx).build_request_payload(
            [{'role': 'user', 'content': 'hi'}], self.ctx.model,
            self.ctx.backend, stream_enabled=True, **params)
        for key in ('temperature', 'top_p', 'top_k', 'min_p',
                    'presence_penalty', 'repeat_penalty'):
            self.assertNotIn(key, payload)


class TestNemoChonkProfile(unittest.TestCase):
    """NemoChonk must leave sampling to Strata (model card min_p=0.005).

    Unregistered, the agentic path falls back to DEFAULT_INFERENCE_PARAMS and
    sends min_p=0.0. The NemoChonk engine then skips its min_p candidate
    pre-filter and sorts the whole vocabulary on every speculative row instead
    of the few survivors, cutting decode from ~35 t/s to ~15 t/s. Chat sends
    no sampling at all and stays fast because Strata applies the model card
    (temperature 1.0, top_p 1.0, min_p 0.005, top_k off) only when the request
    names no sampling field.
    """

    def setUp(self):
        self.ctx = m.CommandContext()
        self._saved = (self.ctx.backend, self.ctx.base_url, self.ctx.model,
                       self.ctx.agentic_mode, self.ctx.context_window_size,
                       self.ctx.max_output_tokens)
        self.ctx.backend = 'strata'
        self.ctx.base_url = 'http://127.0.0.1:1'
        self.ctx.model = 'nemochonk-nano-95b-a7b-ud-q4_k_xl'
        self.ctx.agentic_mode = True
        self.ctx.context_window_size = 1048576
        self.ctx.max_output_tokens = m.DEFAULT_MAX_OUTPUT_TOKENS
        self.loop = m.ChatLoop(self.ctx)

    def tearDown(self):
        (self.ctx.backend, self.ctx.base_url, self.ctx.model,
         self.ctx.agentic_mode, self.ctx.context_window_size,
         self.ctx.max_output_tokens) = self._saved

    def test_no_sampling_override(self):
        for alias in ('nemochonk-nano-95b-a7b',
                      'nemochonk-nano-95b-a7b-ud-q4_k_xl',
                      'NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf'):
            self.assertEqual(m.get_inference_params(alias), {}, alias)

    def test_strata_payload_carries_no_sampling(self):
        params = m.get_inference_params(self.ctx.model)
        payload = m.RequestBuilder(self.ctx).build_request_payload(
            [{'role': 'user', 'content': 'hi'}], self.ctx.model,
            self.ctx.backend, stream_enabled=True, **params)
        for key in ('temperature', 'top_p', 'top_k', 'min_p',
                    'presence_penalty', 'repeat_penalty'):
            self.assertNotIn(key, payload)

    def test_nemotron_family_keeps_its_profile(self):
        self.assertEqual(m.get_inference_params('nemotron-cascade-2:30b')['temperature'], 0.6)
        self.assertEqual(m.get_inference_params('nvidia-nemotron-3-nano-4b')['temperature'], 0.6)


class TestQwen4Profile(unittest.TestCase):
    """Qwen4 must use native tools and its own reasoning profile.

    Qwen4's chat template renders tools in its XML dialect
    (`<tool_call><function=…>`); Strata translates that to native tool_calls
    only when the request carries the native `tools` array. Served the inline
    JSON protocol, the model eventually reverts to its trained XML, and
    `/agentic thinking` streams the raw call as content before the text
    fallback executes it. The template also declares reasoning_effort
    xhigh/high/low/off (no medium) and preserve_thinking (default true).
    """

    def setUp(self):
        self.ctx = m.CommandContext()
        self._saved = (self.ctx.backend, self.ctx.base_url, self.ctx.model,
                       self.ctx.agentic_mode, self.ctx.context_window_size,
                       self.ctx.max_output_tokens)
        self.ctx.backend = 'strata'
        self.ctx.base_url = 'http://127.0.0.1:1'
        self.ctx.model = 'qwen4-35b-a3b-ud-q4_k_m'
        self.ctx.agentic_mode = True
        self.ctx.context_window_size = 1048576
        self.ctx.max_output_tokens = m.DEFAULT_MAX_OUTPUT_TOKENS
        self.loop = m.ChatLoop(self.ctx)

    def tearDown(self):
        (self.ctx.backend, self.ctx.base_url, self.ctx.model,
         self.ctx.agentic_mode, self.ctx.context_window_size,
         self.ctx.max_output_tokens) = self._saved

    def test_native_tool_format(self):
        for alias in ('qwen4-35b-a3b-ud-q4_k_m', 'Qwen4-35B', 'qwen4'):
            self.assertEqual(m.get_tool_format(alias), 'openai', alias)

    def test_sampling_profile(self):
        params = m.get_inference_params('qwen4-35b-a3b-ud-q4_k_m')
        self.assertEqual(params['temperature'], 1.0)
        self.assertEqual(params['top_p'], 0.95)
        self.assertEqual(params['top_k'], 20)

    def test_prompt_uses_tools_array_not_inline_defs(self):
        content, tools, send_tools_api = self.loop._agentic_prompt_and_tools()
        self.assertTrue(send_tools_api)
        self.assertIsNotNone(tools)
        self.assertEqual(len(tools), len(m.AGENTIC_TOOL_DEFS))
        self.assertNotIn('"name": "read_file"', content)
        self.assertIn(m.AGENTIC_FORMAT_NATIVE, content)

    def test_strata_payload_carries_the_profile(self):
        params = m.get_inference_params(self.ctx.model)
        payload = m.RequestBuilder(self.ctx).build_request_payload(
            [{'role': 'user', 'content': 'hi'}], self.ctx.model,
            self.ctx.backend, stream_enabled=True, **params)
        self.assertEqual(payload['temperature'], 1.0)
        self.assertEqual(payload['top_p'], 0.95)
        self.assertEqual(payload['top_k'], 20)

    def test_reasoning_capability_excludes_medium(self):
        options, _note = m.get_reasoning_capability(self.ctx.model)
        self.assertEqual(options, ['off', 'on', 'low', 'high'])
        self.assertNotIn('medium', options)

    def test_reasoning_medium_is_not_sent(self):
        """`medium` would raise inside Qwen4's template, so the command refuses."""
        self.ctx.reasoning_effort = None
        sink = io.StringIO()
        with contextlib.redirect_stderr(sink):
            self.loop.run_handle_reasoning('/reasoning medium')
        self.assertIsNone(self.ctx.reasoning_effort)
        self.assertIn('does not support effort', sink.getvalue())
        with contextlib.redirect_stderr(io.StringIO()):
            self.loop.run_handle_reasoning('/reasoning high')
        self.assertEqual(self.ctx.reasoning_effort, 'high')

    def test_preserve_thinking_is_supported_and_on_by_default(self):
        self.assertTrue(m.supports_preserve_thinking(self.ctx.model))
        self.assertTrue(m.preserve_thinking_default(self.ctx.model))


class TestCloudSamplingParams(unittest.TestCase):
    """Cloud OpenAI-compatible endpoints get only OpenAI sampling fields.

    Gemini's compatibility layer rejects the whole request when `top_k` is
    present (400 "Invalid JSON payload received. Unknown name 'top_k'"). Chat
    never passed the inference profile; the agentic step does, so the same
    model answered in chat and failed on `/agentic preset plan`.
    """

    def setUp(self):
        m.CommandContext._instance = None
        m.CommandContext._initialized = False
        self.ctx = m.CommandContext()
        self.ctx.backend = 'gemini'
        self.ctx.model = 'gemini-4-hydrogen'

    def test_gemini_agentic_payload_has_no_top_k(self):
        params = m.get_inference_params(self.ctx.model)
        self.assertIn('top_k', params, "the registry profile itself keeps top_k")
        tools = [{"type": "function", "function": {
            "name": "read_file", "description": "Read a file",
            "parameters": {"type": "object",
                           "properties": {"file_path": {"type": "string"}},
                           "required": ["file_path"]}}}]
        payload = m.RequestBuilder(self.ctx).build_request_payload(
            [{"role": "user", "content": "salut"}],
            self.ctx.model, self.ctx.backend, stream_enabled=True,
            tools=tools, **params)
        self.assertNotIn('top_k', payload)
        self.assertEqual(payload['temperature'], 0.4)
        self.assertEqual(payload['top_p'], 0.95)
        self.assertIn('tools', payload)

    def test_all_cloud_backends_drop_non_openai_params(self):
        for backend in ('gemini', 'opencodezen', 'opencodego',
                        'mistral', 'deepseek'):
            payload = {}
            m.RequestBuilder._apply_backend_inference_params(
                payload, backend,
                {'temperature': 0.2, 'top_p': 0.9, 'top_k': 20,
                 'min_p': 0.01, 'presence_penalty': 0.5})
            self.assertNotIn('top_k', payload, backend)
            self.assertNotIn('min_p', payload, backend)
            self.assertNotIn('presence_penalty', payload, backend)
            self.assertEqual(payload['temperature'], 0.2, backend)
            self.assertEqual(payload['top_p'], 0.9, backend)

    def test_local_and_vllm_backends_keep_top_k(self):
        for backend in ('llamacpp', 'strata', 'maas'):
            payload = {}
            m.RequestBuilder._apply_backend_inference_params(
                payload, backend,
                {'temperature': 0.2, 'top_p': 0.9, 'top_k': 20})
            self.assertEqual(payload, {'temperature': 0.2, 'top_p': 0.9,
                                       'top_k': 20}, backend)


class TestNoThinkingPayload(unittest.TestCase):
    """Verify /thinkingoff injects the correct per-model reasoning-disabling flag."""

    def _payload(self, backend, model):
        mq = m.ModelQuery('http://x', backend)
        return mq.build_request_payload(
            [{'role': 'user', 'content': 'hi'}], model, no_thinking=True)

    def test_qwen_uses_enable_thinking_kwargs(self):
        p = self._payload('llamacpp', 'qwen3.8:27b')
        self.assertEqual(p['chat_template_kwargs']['enable_thinking'], False)
        self.assertEqual(p['chat_template_kwargs']['thinking'], False)

    def test_gpt_oss_uses_reasoning_effort_low(self):
        p = self._payload('llamacpp', 'gpt-oss-20b-mxfp4.gguf')
        self.assertEqual(p['chat_template_kwargs']['reasoning_effort'], 'low')
        self.assertNotIn('enable_thinking', p['chat_template_kwargs'])

    def test_gpt_oss_underscore_model_matched(self):
        p = self._payload('llamacpp', '/cache/gpt_oss-20b.gguf')
        self.assertEqual(p['chat_template_kwargs']['reasoning_effort'], 'low')

    def test_ollama_uses_think_option(self):
        p = self._payload('ollama', 'gpt-oss-20b')
        self.assertEqual(p['options']['think'], False)

    def test_no_thinking_flag_absent_by_default(self):
        mq = m.ModelQuery('http://x', 'llamacpp')
        p = mq.build_request_payload([{'role': 'user', 'content': 'hi'}], 'qwen3.8:27b')
        self.assertNotIn('chat_template_kwargs', p)

    def test_reasoning_effort_llamacpp(self):
        p = self._payload('llamacpp', 'qwen3.8:27b')
        mq = m.ModelQuery('http://x', 'llamacpp')
        p = mq.build_request_payload(
            [{'role': 'user', 'content': 'hi'}], 'qwen3.8:27b', reasoning_effort='high')
        self.assertEqual(p['chat_template_kwargs']['reasoning_effort'], 'high')

    def test_reasoning_effort_ollama(self):
        mq = m.ModelQuery('http://x', 'ollama')
        p = mq.build_request_payload(
            [{'role': 'user', 'content': 'hi'}], 'qwen3.8:27b', reasoning_effort='medium')
        self.assertEqual(p['options']['reasoning_effort'], 'medium')

    def test_reasoning_effort_precedes_no_thinking(self):
        mq = m.ModelQuery('http://x', 'llamacpp')
        p = mq.build_request_payload(
            [{'role': 'user', 'content': 'hi'}], 'gpt-oss-20b.gguf',
            no_thinking=True, reasoning_effort='high')
        self.assertEqual(p['chat_template_kwargs']['reasoning_effort'], 'high')


class TestReasoningSupport(unittest.TestCase):
    """Capability discovery for /reasoning (reasoning_support)."""

    def test_llamacpp_full_options(self):
        s = m.ModelQuery.reasoning_support('qwen3.8:27b', 'llamacpp')
        self.assertTrue(s['supported'])
        self.assertEqual(s['options'], ['off', 'on', 'low', 'medium', 'high'])
        self.assertIn('chat_template_kwargs', s['transport'])

    def test_strata_full_options(self):
        s = m.ModelQuery.reasoning_support('qwen3.8-flash-next', 'strata')
        self.assertTrue(s['supported'])
        self.assertEqual(s['options'], ['off', 'on', 'low', 'medium', 'high'])

    def test_ollama_uses_think_option(self):
        s = m.ModelQuery.reasoning_support('qwen3:8b', 'ollama')
        self.assertIn('options.think', s['transport'])

    def test_base_qwen3_is_toggle_only(self):
        s = m.ModelQuery.reasoning_support('qwen3:8b', 'llamacpp')
        self.assertEqual(s['options'], ['off', 'on'])
        self.assertIn('no effort', s['note'])

    def test_qwen35_and_36_are_toggle_only(self):
        for model in ('qwen3.5:9b', 'Qwen3.5-35B-A3B.gguf',
                      'Qwen3.6-35B-A3B.gguf', 'qwen3.6-27b', 'qwen3.7:8b'):
            s = m.ModelQuery.reasoning_support(model, 'llamacpp')
            self.assertEqual(s['options'], ['off', 'on'], msg=model)
            self.assertIn('no effort', s['note'])

    def test_qwen38_family_has_effort(self):
        for model in ('qwen3.8:27b', 'Qwen3.8-27B-Q4_K_M.gguf'):
            s = m.ModelQuery.reasoning_support(model, 'llamacpp')
            self.assertEqual(s['options'], ['off', 'on', 'low', 'medium', 'high'],
                             msg=model)
            self.assertIn('xhigh', s['note'])

    def test_qwen38_flash_next_uses_specific_entry(self):
        s = m.ModelQuery.reasoning_support(
            'qwen3.8-flash-next-unsloth-ud-iq4_xs', 'strata')
        self.assertEqual(s['options'], ['off', 'on', 'low', 'medium', 'high'])
        self.assertIn('on by default', s['note'])
        self.assertIn('xhigh', s['note'])

    def test_qwen4_has_low_high_but_no_medium(self):
        for model in ('qwen4-35b-a3b-ud-q4_k_m', 'Qwen4-35B'):
            s = m.ModelQuery.reasoning_support(model, 'strata')
            self.assertEqual(s['options'], ['off', 'on', 'low', 'high'],
                             msg=model)
            self.assertIn('on by default', s['note'])
            self.assertNotIn('medium', s['options'])

    def test_qwen3_coder_is_non_thinking(self):
        s = m.ModelQuery.reasoning_support('qwen3-coder:30b', 'ollama')
        self.assertFalse(s['supported'])
        self.assertEqual(s['options'], [])
        self.assertIn('non-thinking', s['note'])

    def test_qwq_always_thinking(self):
        s = m.ModelQuery.reasoning_support('qwq:32b', 'llamacpp')
        self.assertTrue(s['supported'])
        self.assertEqual(s['options'], ['on'])
        self.assertIn('always-thinking', s['note'])

    def test_unknown_model_defaults_full(self):
        s = m.ModelQuery.reasoning_support('granite4:350m', 'llamacpp')
        self.assertEqual(s['options'], ['off', 'on', 'low', 'medium', 'high'])
        self.assertEqual(s['note'], '')

    def test_gpt_oss_has_no_off_switch(self):
        for backend in ('ollama', 'llamacpp', 'strata', 'lmstudio'):
            s = m.ModelQuery.reasoning_support('gpt-oss-20b.gguf', backend)
            self.assertTrue(s['supported'])
            self.assertNotIn('off', s['options'])
            self.assertIn('no off-switch', s['note'])

    def test_gpt_oss_underscore_matched(self):
        s = m.ModelQuery.reasoning_support('/cache/gpt_oss-20b.gguf', 'llamacpp')
        self.assertNotIn('off', s['options'])

    def test_cloud_backend_unsupported(self):
        for backend in ('gemini', 'opencodezen', 'opencodego', 'mistral', 'deepseek'):
            s = m.ModelQuery.reasoning_support('any-model', backend)
            self.assertFalse(s['supported'])
            self.assertEqual(s['options'], [])
            self.assertIn(backend, s['note'])


class TestPreserveThinking(unittest.TestCase):
    """preserve_thinking support (Qwen3.6/3.8/4) + payload wiring."""

    def _payload(self, backend, model, value):
        mq = m.ModelQuery('http://x', backend)
        return mq.build_request_payload(
            [{'role': 'user', 'content': 'hi'}], model, preserve_thinking=value)

    def test_supports_qwen36_and_38(self):
        self.assertTrue(m.supports_preserve_thinking('qwen3.6-27b'))
        self.assertTrue(m.supports_preserve_thinking('Qwen3.8-27B'))
        self.assertTrue(m.supports_preserve_thinking('qwen4-35b-a3b'))
        self.assertFalse(m.supports_preserve_thinking('qwen3.5-35b-a3b'))
        self.assertFalse(m.supports_preserve_thinking('qwen3:8b'))

    def test_model_defaults(self):
        self.assertIs(m.preserve_thinking_default('Qwen3.8-27B'), True)
        self.assertIs(m.preserve_thinking_default('qwen4-35b-a3b'), True)
        self.assertIs(m.preserve_thinking_default('qwen3.6-27b'), False)
        self.assertIsNone(m.preserve_thinking_default('qwen3.5-9b'))

    def test_llamacpp_sends_flag(self):
        p = self._payload('llamacpp', 'qwen3.6-27b', True)
        self.assertIs(p['chat_template_kwargs']['preserve_thinking'], True)

    def test_strata_sends_flag_false(self):
        p = self._payload('strata', 'qwen3.8-27b', False)
        self.assertIs(p['chat_template_kwargs']['preserve_thinking'], False)

    def test_ollama_has_no_field(self):
        p = self._payload('ollama', 'qwen3.6-27b', True)
        self.assertNotIn('chat_template_kwargs', p)

    def test_unsupported_model_has_no_field(self):
        p = self._payload('llamacpp', 'qwen3.5-9b', True)
        self.assertNotIn('chat_template_kwargs', p)

    def test_none_omits_flag(self):
        mq = m.ModelQuery('http://x', 'llamacpp')
        p = mq.build_request_payload(
            [{'role': 'user', 'content': 'hi'}], 'qwen3.6-27b')
        self.assertNotIn('chat_template_kwargs', p)

    def test_stamp_tokens_counts_reasoning(self):
        ctx = m.CommandContext()
        plain = {'role': 'assistant', 'content': 'answer'}
        ctx.stamp_tokens(plain)
        with_reasoning = {'role': 'assistant', 'content': 'answer',
                          'reasoning_content': 'x' * 400}
        ctx.stamp_tokens(with_reasoning)
        self.assertGreater(with_reasoning['_tokens'], plain['_tokens'])


def _feedback(content):
    """Minimal StepFeedback carrying streamed content (no terminal, no thread)."""
    fb = m.StepFeedback(m.CommandContext(), show_thinking=False)
    fb.content = content
    return fb


class TestWriteFileUnits(unittest.TestCase):
    """write_file counts characters, and its messages must say so.

    The cap is a character budget (tokens scale with characters); the success
    message used to claim "bytes", which is wrong for any non-ASCII content.
    """

    def _write(self, content, target):
        fake = types.SimpleNamespace(_ctx=None)
        with patch.object(m, "_resolve_tool_path", return_value=(target, True, "")), \
             patch.object(m, "_path_acl_decision", return_value=("allow", "")):
            return m._tool_handle_write_file(fake, {"file_path": target, "content": content})

    def test_success_message_reports_chars(self):
        with tempfile.TemporaryDirectory() as td:
            target = os.path.join(td, "a.txt")
            result = self._write("héllo", target)
            self.assertTrue(result["success"], result.get("error"))
            self.assertEqual(result["output"], f"Written 5 chars to {target}")

    def test_cap_is_expressed_in_chars(self):
        with tempfile.TemporaryDirectory() as td:
            target = os.path.join(td, "big.txt")
            result = self._write("x" * (m.MAX_WRITE_FILE_SIZE + 1), target)
            self.assertFalse(result["success"])
            self.assertIn("max 1M chars", result["error"])


class TestTimeoutToolSalvage(unittest.TestCase):
    """Salvage of a complete tool call from a timed-out agentic step."""

    def _loop(self):
        loop = object.__new__(m.ChatLoop)
        loop.ctx = m.CommandContext()
        return loop

    def test_complete_stream_tool_calls_filters(self):
        """A tool call is complete when its args are a dict or parse as JSON."""
        calls = [
            {"function": {"name": "write_file", "arguments": {"path": "x"}}},
            {"function": {"name": "run_command", "arguments": '{"command": "ls"}'}},
            {"function": {"name": "write_file",
                          "arguments": '{"path": "x", "content": "# hel'}},
            {"function": {"name": "read_file", "arguments": ""}},
        ]
        complete = m.ChatLoop._complete_stream_tool_calls(calls)
        self.assertEqual([c["function"]["name"] for c in complete],
                         ["write_file", "run_command"])

    def test_salvage_executes_complete_native_call(self):
        """A fully-streamed native tool call is executed, not discarded."""
        loop = self._loop()
        exec_calls, appended = [], []

        def fake_exec(tool_calls, last_tool_call, last_tool_count, iteration,
                      logger, messages, response_text, api_tool_calls):
            exec_calls.append([tc["tool"] for tc in tool_calls])
            return (["[write_file] ok"], ["ok"], False, None, 0, None)

        def fake_append(messages, response_text, api_tool_calls, tool_calls,
                        observations, raw_observations, send_tools_api):
            appended.append(([tc["tool"] for tc in tool_calls], bool(api_tool_calls)))

        loop._execute_tool_calls = fake_exec
        loop._append_tool_messages = fake_append
        step_calls = [{"id": "t1", "type": "function",
                       "function": {"name": "write_file",
                                    "arguments": '{"path": "a.md", "content": "# hi"}'}}]
        executed, tool_final = loop._salvage_timed_out_tool_call(
            step_calls, _feedback(""), [], True, 2, None)
        self.assertTrue(executed)
        self.assertIsNone(tool_final)
        self.assertEqual(exec_calls, [["write_file"]])
        self.assertEqual(appended, [(["write_file"], True)])
        self.assertTrue(loop.ctx.agentic_has_executed_tool)
        self.assertEqual(loop.ctx.agentic_last_tool_name, "write_file")
        self.assertEqual(loop.ctx.agentic_consecutive_timeouts, 0)

    def test_salvage_skips_partial_native_call(self):
        """A mid-write argument fragment (unterminated JSON) is not executed."""
        loop = self._loop()
        loop._execute_tool_calls = MagicMock()
        step_calls = [{"function": {"name": "write_file",
                                    "arguments": '{"path": "a.md", "content": "# hel'}}]
        executed, tool_final = loop._salvage_timed_out_tool_call(
            step_calls, _feedback(""), [], True, 2, None)
        self.assertFalse(executed)
        self.assertIsNone(tool_final)
        loop._execute_tool_calls.assert_not_called()

    def test_salvage_parses_inline_json_from_content(self):
        """Inline-mode steps salvage the call JSON from the streamed content."""
        loop = self._loop()
        exec_calls = []

        def fake_exec(tool_calls, last_tool_call, last_tool_count, iteration,
                      logger, messages, response_text, api_tool_calls):
            exec_calls.append([tc["tool"] for tc in tool_calls])
            return (["[write_file] ok"], ["ok"], False, None, 0, None)

        loop._execute_tool_calls = fake_exec
        loop._append_tool_messages = MagicMock()
        content = ('Let me write the file now.\n'
                   '{"tool": "write_file", "arguments": {"path": "a.md", "content": "# hi"}}')
        executed, _ = loop._salvage_timed_out_tool_call(
            [], _feedback(content), [], False, 2, None)
        self.assertTrue(executed)
        self.assertEqual(exec_calls, [["write_file"]])

    def test_salvage_nothing_complete_returns_false(self):
        """Plain narration with no tool call falls back to the timeout policy."""
        loop = self._loop()
        loop._execute_tool_calls = MagicMock()
        executed, tool_final = loop._salvage_timed_out_tool_call(
            [], _feedback("plain narration, no tool call"), [], True, 2, None)
        self.assertFalse(executed)
        self.assertIsNone(tool_final)
        loop._execute_tool_calls.assert_not_called()

    def test_salvage_tool_call_out_sync_during_stream(self):
        """query_sync_stream keeps tool_calls_out in sync as deltas arrive,
        including OpenAI-style index-keyed fragments (a timed-out step can
        salvage the accumulated call)."""
        mq = m.ModelQuery('http://x', 'llamacpp')
        lines = [
            json.dumps({"choices": [{"delta": {"tool_calls": [
                {"index": 0, "id": "call_1", "function": {"name": "write_file",
                                                          "arguments": '{"path": '}}]}}]}),
            json.dumps({"choices": [{"delta": {"tool_calls": [
                {"index": 0, "function": {"arguments": '"a.md"}'}}]}}]}),
        ]

        def fake_iter(response, backend):
            yield from lines

        mq._iter_stream_lines = fake_iter

        class FakeResponse:
            def __enter__(self2):
                return None

            def __exit__(self2, *a):
                pass

        tool_calls_out = []
        with patch.object(mq, '_build_stream_request',
                          return_value=("http://localhost/fake", {}, {})), \
             patch.object(m, '_request_with_retry', return_value=FakeResponse()):
            mq.query_sync_stream([{"role": "user", "content": "hi"}], "m",
                                 tool_calls_out=tool_calls_out)
        self.assertEqual(len(tool_calls_out), 1)
        self.assertEqual(tool_calls_out[0]["function"]["name"], "write_file")
        self.assertTrue(m.ChatLoop._complete_stream_tool_calls(tool_calls_out))


class TestUnfinishedWriteSpill(unittest.TestCase):
    """Spill of an interrupted write_file content from a timed-out step."""

    def _loop(self):
        loop = object.__new__(m.ChatLoop)
        loop.ctx = m.CommandContext()
        return loop

    def test_extract_string_field_complete(self):
        raw = '{"file_path": "a.md", "content": "# hi\\nworld"}'
        val, closed = m._extract_json_string_field(raw, "content")
        self.assertEqual(val, "# hi\nworld")
        self.assertTrue(closed)

    def test_extract_string_field_truncated(self):
        raw = '{"file_path": "a.md", "content": "# hel'
        val, closed = m._extract_json_string_field(raw, "content")
        self.assertEqual(val, "# hel")
        self.assertFalse(closed)

    def test_extract_string_field_escaped_quote(self):
        raw = '{"content": "say \\"hi\\" now"}'
        val, closed = m._extract_json_string_field(raw, "content")
        self.assertEqual(val, 'say "hi" now')
        self.assertTrue(closed)

    def test_extract_string_field_literal_newline(self):
        # Invalid JSON (literal newline in the string) but content recoverable.
        raw = '{"content": "line1\nline2"}'
        val, closed = m._extract_json_string_field(raw, "content")
        self.assertEqual(val, "line1\nline2")
        self.assertTrue(closed)

    def test_extract_string_field_partial_unicode_escape(self):
        raw = '{"content": "a\\u00'
        val, closed = m._extract_json_string_field(raw, "content")
        self.assertEqual(val, "a")
        self.assertFalse(closed)

    def test_extract_string_field_absent(self):
        self.assertEqual(m._extract_json_string_field('{"x": 1}', "content"),
                         ("", False))

    def test_find_partial_write_native(self):
        loop = self._loop()
        step_calls = [{"function": {
            "name": "write_file",
            "arguments": '{"file_path": "a.md", "content": "# hello'}}]
        content, file_path, closed = loop._find_partial_write(step_calls, _feedback(""))
        self.assertEqual(content, "# hello")
        self.assertEqual(file_path, "a.md")
        self.assertFalse(closed)

    def test_find_partial_write_inline(self):
        loop = self._loop()
        text = '{"tool": "write_file", "arguments": {"file_path": "a.md", "content": "# hi"}}'
        content, file_path, closed = loop._find_partial_write([], _feedback(text))
        self.assertEqual(content, "# hi")
        self.assertTrue(closed)

    def test_spill_partial_write_writes_file(self):
        loop = self._loop()
        with tempfile.TemporaryDirectory() as d:
            with patch.object(m, 'CLUSTER_SPILL_DIR', d):
                step_calls = [{"function": {
                    "name": "write_file",
                    "arguments": '{"content": "' + "x" * 300}}]
                note = loop._spill_partial_write(step_calls, _feedback(""), 3)
                self.assertIsNotNone(note)
                self.assertIn("TRUNCATED", note)
                path = os.path.join(d, m.UNFINISHED_WRITE_SPILL_NAME)
                self.assertTrue(os.path.exists(path))
                with open(path) as f:
                    self.assertEqual(f.read(), "x" * 300)

    def test_spill_partial_write_complete_offers_cp(self):
        loop = self._loop()
        with tempfile.TemporaryDirectory() as d:
            with patch.object(m, 'CLUSTER_SPILL_DIR', d):
                step_calls = [{"function": {
                    "name": "write_file",
                    "arguments": '{"file_path": "a.py", "content": "' + "y" * 300 + '"}'}}]
                note = loop._spill_partial_write(step_calls, _feedback(""), 2)
                self.assertIn("cp", note)
                self.assertIn("a.py", note)
                self.assertNotIn("TRUNCATED", note)

    def test_spill_partial_write_skips_small(self):
        loop = self._loop()
        step_calls = [{"function": {"name": "write_file",
                                    "arguments": '{"content": "tiny'}}]
        self.assertIsNone(loop._spill_partial_write(step_calls, _feedback(""), 1))

    def test_spill_partial_write_skips_non_write_tool(self):
        loop = self._loop()
        step_calls = [{"function": {"name": "run_command",
                                    "arguments": '{"command": "' + "x" * 300}}]
        self.assertIsNone(loop._spill_partial_write(step_calls, _feedback(""), 1))

    def test_cleanup_removes_unfinished_write(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, m.UNFINISHED_WRITE_SPILL_NAME)
            with open(path, "w") as f:
                f.write("x")
            with patch.object(m, 'CLUSTER_SPILL_DIR', d):
                m._cleanup_spill_files()
            self.assertFalse(os.path.exists(path))


class TestMaxOutputTokens(unittest.TestCase):
    """Per-response output cap (/maxtokens): parsing, clamping, payload wiring."""

    def setUp(self):
        self.ctx = m.CommandContext()
        self._saved = (self.ctx.context_window_size, self.ctx.max_output_tokens)

    def tearDown(self):
        self.ctx.context_window_size, self.ctx.max_output_tokens = self._saved

    # --- parse_token_size ---
    def test_parse_k_suffix_is_1024(self):
        self.assertEqual(m.parse_token_size('64K'), 65536)
        self.assertEqual(m.parse_token_size('64k'), 65536)
        self.assertEqual(m.parse_token_size('1K'), 1024)

    def test_parse_plain_integer(self):
        self.assertEqual(m.parse_token_size('65536'), 65536)
        self.assertEqual(m.parse_token_size('0'), 0)

    def test_parse_invalid(self):
        self.assertIsNone(m.parse_token_size('abc'))
        self.assertIsNone(m.parse_token_size(''))
        self.assertIsNone(m.parse_token_size('K'))

    # --- resolve_output_budget ---
    def test_unknown_window_returns_configured(self):
        eff, reserve = m.resolve_output_budget(65536, 0, 1234)
        self.assertEqual(eff, 65536)
        self.assertEqual(reserve, 0)

    def test_large_window_keeps_configured(self):
        eff, reserve = m.resolve_output_budget(65536, 131072, 1000)
        self.assertEqual(reserve, 4096)
        self.assertEqual(eff, 65536)

    def test_small_window_clamps_against_reserve(self):
        # reserve = min(4096, 5% of 8192 = 409) = 409
        eff, reserve = m.resolve_output_budget(65536, 8192, 5000)
        self.assertEqual(reserve, 409)
        self.assertEqual(eff, 8192 - 5000 - 409)

    def test_no_room_returns_zero_sentinel(self):
        eff, reserve = m.resolve_output_budget(65536, 8192, 8000)
        self.assertEqual(eff, 0)
        self.assertEqual(reserve, 409)

    # --- build_request_payload wiring ---
    def _msgs(self):
        return [{'role': 'system', 'content': 'sys'}, {'role': 'user', 'content': 'hi'}]

    def test_openai_backend_emits_max_tokens_and_cap_line(self):
        self.ctx.context_window_size = 131072
        self.ctx.max_output_tokens = 65536
        mq = m.ModelQuery('http://x', 'llamacpp')
        p = mq.build_request_payload(self._msgs(), 'qwen3', apply_output_cap=True)
        self.assertEqual(p['max_tokens'], 65536)
        self.assertIn('at most 65536 tokens', p['messages'][0]['content'])

    def test_ollama_backend_emits_num_predict(self):
        self.ctx.context_window_size = 131072
        self.ctx.max_output_tokens = 65536
        mq = m.ModelQuery('http://x', 'ollama')
        p = mq.build_request_payload(self._msgs(), 'llama3', apply_output_cap=True)
        self.assertEqual(p['options']['num_predict'], 65536)

    def test_stored_messages_not_mutated_by_cap_line(self):
        self.ctx.context_window_size = 131072
        self.ctx.max_output_tokens = 65536
        mq = m.ModelQuery('http://x', 'llamacpp')
        msgs = self._msgs()
        mq.build_request_payload(msgs, 'qwen3', apply_output_cap=True)
        self.assertEqual(msgs[0]['content'], 'sys')

    def test_no_cap_without_flag(self):
        self.ctx.context_window_size = 131072
        self.ctx.max_output_tokens = 65536
        mq = m.ModelQuery('http://x', 'llamacpp')
        p = mq.build_request_payload(self._msgs(), 'qwen3')
        self.assertNotIn('max_tokens', p)
        self.assertNotIn('at most', p['messages'][0]['content'])

    def test_context_size_no_longer_sets_max_tokens(self):
        self.ctx.context_window_size = 131072
        mq = m.ModelQuery('http://x', 'llamacpp')
        p = mq.build_request_payload(self._msgs(), 'qwen3', context_size=9999)
        self.assertNotIn('max_tokens', p)

    def test_context_size_sets_num_ctx_ollama(self):
        mq = m.ModelQuery('http://x', 'ollama')
        p = mq.build_request_payload(self._msgs(), 'llama3', context_size=9999)
        self.assertEqual(p['options']['num_ctx'], 9999)

    def test_floor_when_no_room(self):
        self.ctx.context_window_size = 8192
        self.ctx.max_output_tokens = 65536
        mq = m.ModelQuery('http://x', 'llamacpp')
        msgs = [{'role': 'system', 'content': 'sys'},
                {'role': 'user', 'content': ' '.join(['word'] * 8000)}]
        p = mq.build_request_payload(msgs, 'qwen3', apply_output_cap=True)
        self.assertEqual(p['max_tokens'], m.MAX_OUTPUT_MIN_FLOOR)

    # --- ChatLoop handler ---
    def test_set_maxtokens_parses_k(self):
        self.ctx.context_window_size = 131072
        loop = m.ChatLoop(self.ctx)
        loop.set_max_output_tokens('/maxtokens 32K')
        self.assertEqual(self.ctx.max_output_tokens, 32768)

    def test_set_maxtokens_invalid_keeps_value(self):
        self.ctx.context_window_size = 131072
        self.ctx.max_output_tokens = 1234
        loop = m.ChatLoop(self.ctx)
        loop.set_max_output_tokens('/maxtokens notanumber')
        self.assertEqual(self.ctx.max_output_tokens, 1234)

    def test_dispatch_returns_false_for_maxtokens(self):
        self.ctx.context_window_size = 131072
        loop = m.ChatLoop(self.ctx)
        self.assertIs(loop.run_handle_maxtokens('/maxtokens 16K'), False)
        self.assertEqual(self.ctx.max_output_tokens, 16384)

    def test_dispatch_returns_none_for_other_command(self):
        loop = m.ChatLoop(self.ctx)
        self.assertIsNone(loop.run_handle_maxtokens('/help'))

    # --- near-full nudge ---
    def test_near_full_nudge_none_when_low(self):
        self.ctx.context_window_size = 100000
        loop = m.ChatLoop(self.ctx)
        self.assertIsNone(loop._near_full_nudge_message([{'role': 'user', 'content': 'hi'}]))

    def test_near_full_nudge_fires_and_is_tagged(self):
        self.ctx.context_window_size = 100
        loop = m.ChatLoop(self.ctx)
        msg = loop._near_full_nudge_message([{'role': 'user', 'content': ' '.join(['word'] * 200)}])
        self.assertIsNotNone(msg)
        self.assertTrue(msg['_system_nudge'])
        self.assertTrue(msg['_near_full_nudge'])
        self.assertIn('context budget', msg['content'])

    def test_refresh_replaces_not_accumulates(self):
        self.ctx.context_window_size = 100
        loop = m.ChatLoop(self.ctx)
        msgs = [{'role': 'user', 'content': ' '.join(['word'] * 200)}]
        msgs = loop._refresh_near_full_nudge(msgs)
        msgs = loop._refresh_near_full_nudge(msgs)
        self.assertEqual(len([x for x in msgs if x.get('_near_full_nudge')]), 1)


class TestAgenticCompactThreshold(unittest.TestCase):
    """The agentic auto-compact threshold is a dedicated, tunable knob."""

    def setUp(self):
        m.CommandContext._instance = None
        m.CommandContext._initialized = False

    def _loop(self):
        loop = object.__new__(m.ChatLoop)
        loop.ctx = m.CommandContext()
        return loop, loop.ctx

    def test_default_is_085(self):
        self.assertEqual(m.CommandContext().agentic_compact_threshold, 0.85)

    def test_set_threshold_accepts_fraction_and_percent(self):
        loop, ctx = self._loop()
        loop._agentic_set_threshold(['/agentic', 'compactthreshold', '0.6'])
        self.assertAlmostEqual(ctx.agentic_compact_threshold, 0.6)
        loop._agentic_set_threshold(['/agentic', 'compactthreshold', '70'])
        self.assertAlmostEqual(ctx.agentic_compact_threshold, 0.70)

    def test_set_threshold_rejects_out_of_range_and_garbage(self):
        loop, ctx = self._loop()
        before = ctx.agentic_compact_threshold
        for bad in ('150', '0', 'abc'):
            loop._agentic_set_threshold(['/agentic', 'compactthreshold', bad])
            self.assertEqual(ctx.agentic_compact_threshold, before, bad)


class TestMultilineRecallEditing(unittest.TestCase):
    """A recalled multiline block is returned as-is (native readline editing)."""

    def test_recalled_block_returned_unchanged(self):
        # readline restores a multi-line history entry as one buffer; the
        # user edits it natively (Left/Right, Ctrl+J for a new line) and
        # Enter sends it. gather_user_input must not re-ask line by line.
        with patch('builtins.input', side_effect=["line1\nline2"]):
            out = m.gather_user_input("p")
        self.assertEqual(out, "line1\nline2")

    def test_fresh_triple_quote_block_unaffected(self):
        seq = ['"""', "hello", "world", '"""']
        with patch('builtins.input', side_effect=seq):
            out = m.gather_user_input("p")
        self.assertEqual(out, "hello\nworld")

    def test_ctrl_c_inside_multiline_cancels(self):
        seq = ['"""', KeyboardInterrupt]
        with patch('builtins.input', side_effect=seq):
            out = m.gather_user_input("p")
        self.assertIsNone(out)

    def test_history_entry_encoding_roundtrip(self):
        cases = ["plain", "a\nb", "a\nb\nc\nd", "\x1ex", "\x1en", "n\n\x1e", "\x1e\x1e", "trail\n"]
        for text in cases:
            encoded = m._encode_history_entry(text)
            self.assertNotIn('\n', encoded, text)
            self.assertEqual(m._decode_history_entry(encoded), text, text)

    @unittest.skipUnless(m.READLINE_AVAILABLE, "readline not available")
    def test_history_file_preserves_multiline_entry(self):
        import readline
        block = "udp6 line1\nudp6 line2\nudp6 line3"
        readline.clear_history()
        readline.add_history("first")
        readline.add_history(block)
        readline.set_history_length(1000)
        path = tempfile.mktemp()
        try:
            m._save_history_file(path)
            with open(path, encoding='utf-8') as f:
                self.assertEqual(f.read().count('\n'), 2, "one physical line per entry")
            readline.clear_history()
            m._load_history_file(path)
            count = readline.get_current_history_length()
            items = [readline.get_history_item(i) for i in range(1, count + 1)]
            self.assertEqual(items, ["first", block])
        finally:
            if os.path.exists(path):
                os.unlink(path)
            readline.clear_history()


# ============================================================================
# 14. Live integration: full query with retry
# ============================================================================

class TestLiveQuery(unittest.TestCase):
    """End-to-end query against live backend."""

    def setUp(self):
        m.CommandContext._instance = None
        m.CommandContext._initialized = False
        self.ctx = m.CommandContext()
        self.ctx.base_url = BACKEND_URL
        self.ctx.backend = BACKEND_TYPE
        self.ctx.model = SMALL_MODEL
        self.ctx.system_prompt = 'Reply in 1 word.'

    @any_backend
    def test_basic_query_streams(self):
        loop = m.ChatLoop(self.ctx)
        loop.run_process_query('Say hello')
        # run_process_query stores assistant response in self.messages
        self.assertGreaterEqual(len(loop.messages), 2,
                                "Should have system + user + assistant messages")
        self.assertEqual(loop.messages[-1]['role'], 'assistant')
        self.assertGreater(len(loop.messages[-1]['content']), 0)

    @any_backend
    def test_stats_accumulate(self):
        loop = m.ChatLoop(self.ctx)
        loop.run_process_query('Say hello')
        loop.run_process_query('Say goodbye')
        cum = self.ctx.get_cumulative_stats()
        self.assertEqual(cum['total_queries'], 2)
        self.assertGreater(cum['total_tokens'], 0,
                           "Total tokens should be tracked across queries")
        self.assertGreater(cum['total_completion_tokens'], 0,
                           "Completion tokens should be tracked")
        self.assertGreater(cum['total_prompt_tokens'], 0,
                           "Prompt tokens should be tracked")

    @any_backend
    def test_context_tokens_updated(self):
        """Verify context token tracking is updated after a query."""
        loop = m.ChatLoop(self.ctx)
        self.assertEqual(self.ctx.current_context_tokens, 0,
                         "Context tokens should start at 0")
        loop.run_process_query('Say hello')
        self.assertGreater(self.ctx.current_context_tokens, 0,
                           "Context tokens should be > 0 after a query")

    @any_backend
    def test_chat_history_preserved(self):
        """Verify full conversation history is maintained."""
        loop = m.ChatLoop(self.ctx)
        loop.run_process_query('First message')
        loop.run_process_query('Second message')
        # Messages: system + user1 + assistant1 + user2 + assistant2
        self.assertEqual(len(loop.messages), 5)
        self.assertEqual(loop.messages[1]['content'], 'First message')
        self.assertEqual(loop.messages[2]['role'], 'assistant')
        self.assertEqual(loop.messages[3]['content'], 'Second message')
        self.assertEqual(loop.messages[4]['role'], 'assistant')
        self.assertGreater(len(loop.messages[2]['content']), 0)
        self.assertGreater(len(loop.messages[4]['content']), 0)


# ============================================================================
# 15. process_inline_commands with shell_timeout
# ============================================================================

class TestProcessInlineCommands(unittest.TestCase):
    """Inline shell commands use configured shell_timeout."""

    def test_execute_os_command_with_timeout(self):
        """execute_os_command should accept timeout and return output string."""
        result = m.execute_os_command('echo hello', timeout=5)
        self.assertIn('hello', result)

    def test_execute_os_command_timeout_returns_the_marker(self):
        """A timed-out `!` command still returns the user-facing marker."""
        script = "import time; time.sleep(2)"
        # H6 makes `python3` ask in the host gate; this test is about the
        # timeout path, not the approval policy.
        allowed = {"approved": True, "effect": "allow", "message": None,
                   "verdict": None}
        with patch.object(m, "check_shell_approval", return_value=allowed):
            result = m.execute_os_command(
                f"python3 -c {json.dumps(script)}", timeout=1)
        self.assertIn("Time limit exceeded", result)

    def test_communicate_or_kill_reaps_grandchildren(self):
        """The helper kills the whole group, not just the direct bash child."""
        def _alive(pid):
            try:
                with open(f"/proc/{pid}/stat", encoding="utf-8") as fh:
                    fields = fh.read().rsplit(")", 1)[1].split()
                return fields[0] != "Z"
            except (OSError, IndexError):
                return False

        child_pid = None
        with tempfile.TemporaryDirectory() as td:
            script = ("import subprocess, time; "
                      "p = subprocess.Popen(['sleep', '30']); "
                      "open('child.pid', 'w').write(str(p.pid)); "
                      "time.sleep(30)")
            proc = subprocess.Popen(
                ["/bin/bash", "-c", f"python3 -c {json.dumps(script)}"],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, start_new_session=True, cwd=td)
            try:
                _out, _err, _rc, timed_out, _truncated = m._communicate_or_kill(
                    proc, timeout=1)
                self.assertTrue(timed_out)
                with open(os.path.join(td, "child.pid"), encoding="utf-8") as fh:
                    child_pid = int(fh.read().strip())
                deadline = time.time() + 3
                while time.time() < deadline and _alive(child_pid):
                    time.sleep(0.05)
                self.assertFalse(_alive(child_pid),
                                 f"grandchild {child_pid} survived the timeout")
            finally:
                if child_pid is not None:
                    try:
                        os.kill(child_pid, signal.SIGKILL)
                    except (ProcessLookupError, PermissionError):
                        pass


class TestBoundedCommandOutput(unittest.TestCase):
    """Subprocess output is capped per stream and the group is stopped (0.5.2).

    `proc.communicate()` used to buffer a whole stream before any cap: a
    `yes`, a noisy build or a hostile command could exhaust RAM before its
    timeout, on the host and in bwrap/container alike.
    """

    def _proc(self, code: str):
        return subprocess.Popen(
            [sys.executable, "-c", code],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, start_new_session=True)

    def test_stdout_is_capped_and_marked(self):
        proc = self._proc("import sys; sys.stdout.write('o' * 5_000_000)")
        out, err, _rc, timed_out, truncated = m._communicate_or_kill(
            proc, timeout=10, limit=1000)
        self.assertFalse(timed_out)
        self.assertTrue(truncated)
        self.assertTrue(out.startswith("o" * 1000))
        self.assertIn("output truncated", out)
        self.assertEqual(err, "")
        self.assertLessEqual(
            len(out), 1000 + len(m._command_truncation_marker(1000)))

    def test_stderr_is_capped_and_marked(self):
        proc = self._proc("import sys; sys.stderr.write('e' * 5_000_000)")
        out, err, _rc, timed_out, truncated = m._communicate_or_kill(
            proc, timeout=10, limit=1000)
        self.assertFalse(timed_out)
        self.assertTrue(truncated)
        self.assertTrue(err.startswith("e" * 1000))
        self.assertIn("output truncated", err)
        self.assertEqual(out, "")

    def test_small_output_is_untouched(self):
        proc = self._proc("print('hello')")
        out, err, rc, timed_out, truncated = m._communicate_or_kill(
            proc, timeout=10, limit=1000)
        self.assertFalse(timed_out)
        self.assertFalse(truncated)
        self.assertEqual(out, "hello\n")
        self.assertEqual(err, "")
        self.assertEqual(rc, 0)

    def test_timeout_stays_empty_and_not_truncated(self):
        proc = self._proc("import time; time.sleep(30)")
        out, err, rc, timed_out, truncated = m._communicate_or_kill(
            proc, timeout=1, limit=1000)
        self.assertTrue(timed_out)
        self.assertFalse(truncated)
        self.assertEqual((out, err, rc), ("", "", -1))

    @staticmethod
    def _alive(pid):
        try:
            with open(f"/proc/{pid}/stat", encoding="utf-8") as fh:
                fields = fh.read().rsplit(")", 1)[1].split()
            return fields[0] != "Z"
        except (OSError, IndexError):
            return False

    def test_background_writer_is_stopped_after_the_shell_exits(self):
        """`sleep 30 &` must not outlive the command by holding the pipes."""
        proc = self._proc(
            "import subprocess\n"
            "p = subprocess.Popen(['sleep', '30'])\n"
            "print(p.pid, flush=True)")
        out, _err, _rc, timed_out, _truncated = m._communicate_or_kill(
            proc, timeout=10, limit=1000)
        self.assertFalse(timed_out)
        pid = int(out.strip())
        deadline = time.time() + 3
        while time.time() < deadline and self._alive(pid):
            time.sleep(0.05)
        self.assertFalse(self._alive(pid), f"background {pid} survived")

    def test_executor_run_caps_a_yes_flood(self):
        """The full host path stops at the ceiling instead of buffering it."""
        allowed = {"approved": True, "effect": "allow", "message": None,
                   "verdict": None}
        with patch.object(m, "check_shell_approval", return_value=allowed):
            result = m.Executor(mode="host").run("yes a", timeout=10)
        self.assertTrue(result["truncated"])
        self.assertNotEqual(result["returncode"], 0)
        self.assertIn("output truncated", result["stdout"])
        self.assertLessEqual(
            len(result["stdout"]),
            m.MAX_COMMAND_OUTPUT_CHARS + len(
                m._command_truncation_marker(m.MAX_COMMAND_OUTPUT_CHARS)))

    def test_inline_command_is_capped_too(self):
        """`!` uses the same bounded collector (stderr merged into stdout)."""
        allowed = {"approved": True, "effect": "allow", "message": None,
                   "verdict": None}
        sink = io.StringIO()
        with patch.object(m, "check_shell_approval", return_value=allowed), \
                contextlib.redirect_stdout(sink):
            result = m.execute_os_command("yes a", timeout=10)
        self.assertIn("output truncated", result)
        self.assertLess(len(result), m.MAX_COMMAND_OUTPUT_CHARS + 5000)

    def test_run_command_puts_the_note_in_the_head(self):
        """The model must see the reason even though observations keep the head."""
        class FakeExecutor:
            def run(self, command, timeout):
                return {"stdout": "x" * 100, "stderr": "", "returncode": -9,
                        "truncated": True}

        fake = types.SimpleNamespace(executor=FakeExecutor())
        result = m._tool_handle_run_command(
            fake, {"command": "yes a", "timeout": 10})
        self.assertFalse(result["success"])
        self.assertTrue(result["output"].startswith("[Output truncated"))


class TestApiKeyFile(unittest.TestCase):
    """--api-key-file and the env-over-argv precedence (TODO.md §0)."""

    def _args(self, api_key=None, api_key_file=None):
        return types.SimpleNamespace(api_key=api_key, api_key_file=api_key_file)

    def _key_file(self, td, text="file-key\nsecond-line\n", mode=0o600):
        path = os.path.join(td, "key")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.chmod(path, mode)
        return path

    def test_file_key_is_read_and_stripped(self):
        with tempfile.TemporaryDirectory() as td:
            path = self._key_file(td)
            with patch.dict(os.environ, {"GEMINI_API_KEY": ""}, clear=False):
                key = m._resolve_api_key_argument("gemini", self._args(api_key_file=path))
        self.assertEqual(key, "file-key")

    def test_file_wins_over_env_and_argv(self):
        with tempfile.TemporaryDirectory() as td:
            path = self._key_file(td)
            err = io.StringIO()
            with patch.dict(os.environ, {"GEMINI_API_KEY": "env-key"}, clear=False), \
                 contextlib.redirect_stderr(err):
                key = m._resolve_api_key_argument(
                    "gemini", self._args(api_key="argv-key", api_key_file=path))
        self.assertEqual(key, "file-key")
        self.assertIn("using --api-key-file instead", err.getvalue())

    def test_env_wins_over_argv_with_a_warning(self):
        err = io.StringIO()
        with patch.dict(os.environ, {"GEMINI_API_KEY": "env-key"}, clear=False), \
             contextlib.redirect_stderr(err):
            key = m._resolve_api_key_argument("gemini", self._args(api_key="argv-key"))
        self.assertEqual(key, "env-key")
        self.assertIn("visible in /proc", err.getvalue())
        self.assertIn("GEMINI_API_KEY", err.getvalue())

    def test_argv_is_used_only_as_a_warned_fallback(self):
        err = io.StringIO()
        with patch.dict(os.environ, {"GEMINI_API_KEY": ""}, clear=False), \
             contextlib.redirect_stderr(err):
            key = m._resolve_api_key_argument("gemini", self._args(api_key="argv-key"))
        self.assertEqual(key, "argv-key")
        self.assertIn("prefer --api-key-file", err.getvalue())

    def test_missing_file_falls_back_to_env(self):
        err = io.StringIO()
        with patch.dict(os.environ, {"GEMINI_API_KEY": "env-key"}, clear=False), \
             contextlib.redirect_stderr(err):
            key = m._resolve_api_key_argument(
                "gemini", self._args(api_key_file="/nonexistent/key"))
        self.assertEqual(key, "env-key")
        self.assertIn("Cannot read --api-key-file", err.getvalue())

    def test_world_readable_file_warns_but_is_read(self):
        with tempfile.TemporaryDirectory() as td:
            path = self._key_file(td, mode=0o644)
            err = io.StringIO()
            with patch.dict(os.environ, {"GEMINI_API_KEY": ""}, clear=False), \
                 contextlib.redirect_stderr(err):
                key = m._resolve_api_key_argument("gemini", self._args(api_key_file=path))
        self.assertEqual(key, "file-key")
        self.assertIn("chmod 600", err.getvalue())

    def test_maas_api_key_file_env_is_used(self):
        with tempfile.TemporaryDirectory() as td:
            path = self._key_file(td)
            env = {"MAAS_API_KEY": "", "MAAS_API_KEY_FILE": path}
            with patch.dict(os.environ, env, clear=False):
                key = m._resolve_api_key_argument("maas", self._args())
        self.assertEqual(key, "file-key")

    def test_parser_exposes_api_key_file(self):
        args = m._build_parser().parse_args(["--api-key-file", "/tmp/key"])
        self.assertEqual(args.api_key_file, "/tmp/key")


# ============================================================================
# 16. stop/continue (Ctrl+Z + bg/fg) terminal repair
# ============================================================================

class TestStopResumeTerminalRepair(unittest.TestCase):
    """The SIGCONT watchdog re-applies readline's raw input flags on resume.

    Ctrl+Z while blocked in `input()` leaves the pending readline reading a
    cooked terminal (the shell restores its settings on stop and nothing
    re-preps on `fg`). Enter then arrives as '\\n' (ICRNL) — the same byte as
    Ctrl+J, bound to "insert literal newline" — so Enter stops submitting.
    """

    def test_raw_readline_termios_clears_cooked_flags(self):
        """ICRNL/ICANON/ECHO cleared; ISIG and unrelated flags survive; cc copied."""
        iflag = termios.ICRNL | termios.IXON | termios.IGNPAR
        lflag = termios.ICANON | termios.ECHO | termios.ISIG | termios.ECHOE
        cc = [0] * 33
        out = m._raw_readline_termios([iflag, 0, 0, lflag, 0, 0, cc])
        self.assertEqual(out[0] & (termios.ICRNL | termios.IXON), 0)
        self.assertEqual(out[3] & (termios.ICANON | termios.ECHO), 0)
        self.assertTrue(out[3] & termios.ISIG)      # signals stay on (^C/^Z)
        self.assertTrue(out[3] & termios.ECHOE)     # unrelated flag untouched
        self.assertTrue(out[0] & termios.IGNPAR)    # unrelated flag untouched
        self.assertEqual(out[6][termios.VMIN], 1)   # read char-by-char
        self.assertEqual(out[6][termios.VTIME], 0)
        self.assertIsNot(out[6], cc)                # cc copied, not mutated

    def test_repair_skips_when_backgrounded(self):
        """The tty is left to its owner while the job is backgrounded (bg)."""
        with patch('os.tcgetpgrp', return_value=99999):
            with patch('termios.tcgetattr') as mock_get, \
                 patch('termios.tcsetattr') as mock_set:
                self.assertFalse(m._repair_readline_terminal(0))
        mock_get.assert_not_called()
        mock_set.assert_not_called()

    def test_repair_skips_when_tty_still_raw(self):
        """Nothing to patch when the terminal is already in raw input mode."""
        with patch('os.tcgetpgrp', return_value=os.getpgrp()):
            with patch('termios.tcgetattr',
                       return_value=[0, 0, 0, termios.ISIG, 0, 0, [0] * 33]), \
                 patch('termios.tcsetattr') as mock_set, \
                 patch('os.kill') as mock_kill:
                self.assertFalse(m._repair_readline_terminal(0))
        mock_set.assert_not_called()
        mock_kill.assert_not_called()

    def test_repair_patches_cooked_terminal(self):
        """A cooked tty gets readline's raw flags re-applied + a SIGWINCH redraw."""
        cooked = [termios.ICRNL, 0, 0, termios.ICANON | termios.ECHO | termios.ISIG,
                  0, 0, [0] * 33]
        with patch('os.tcgetpgrp', return_value=os.getpgrp()):
            with patch('termios.tcgetattr', return_value=cooked), \
                 patch('termios.tcsetattr') as mock_set, \
                 patch('os.kill') as mock_kill:
                self.assertTrue(m._repair_readline_terminal(0))
        mock_set.assert_called_once()
        applied = mock_set.call_args[0][2]
        self.assertEqual(applied[0] & termios.ICRNL, 0)
        self.assertEqual(applied[3] & (termios.ICANON | termios.ECHO), 0)
        self.assertTrue(applied[3] & termios.ISIG)
        mock_kill.assert_called_once_with(os.getpid(), signal.SIGWINCH)


# ============================================================================
# 17. input helper extraction (read / watchdog lifecycle / multiline commit)
# ============================================================================

class TestInputHelpers(unittest.TestCase):
    """The extracted gather_user_input helpers behave as the inline code did."""

    def test_read_input_line_sets_and_clears_in_read(self):
        """in_read is set while blocked and cleared after the read."""
        ev = threading.Event()
        with patch('builtins.input', return_value='hello'):
            out = m._read_input_line('p', ev)
        self.assertEqual(out, 'hello')
        self.assertFalse(ev.is_set())
        seen = []

        def probe(prompt):
            seen.append(ev.is_set())
            return 'x'

        with patch('builtins.input', side_effect=probe):
            m._read_input_line('p', ev)
        self.assertEqual(seen, [True])

    def test_read_input_line_clears_on_interrupt(self):
        """The finally clause clears in_read even when input() raises."""
        ev = threading.Event()
        with patch('builtins.input', side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                m._read_input_line('p', ev)
        self.assertFalse(ev.is_set())

    def test_read_input_line_without_event(self):
        """in_read=None is supported (plain input())."""
        with patch('builtins.input', return_value='ok'):
            self.assertEqual(m._read_input_line('p'), 'ok')

    def test_finish_multiline_entry_joins_and_updates_history(self):
        """Lines are joined; the opening line is replaced by the whole block."""
        with patch.object(m, '_remove_last_history_item') as mock_rm, \
             patch.object(m, '_add_history') as mock_add:
            out = m._finish_multiline_entry(['a', 'b'])
        self.assertEqual(out, 'a\nb')
        mock_rm.assert_called_once_with()
        mock_add.assert_called_once_with('a\nb')

    def test_start_watchdog_skips_without_tty(self):
        """No watchdog without a tty (tests / pipes): (None, None, None)."""
        fake = MagicMock()
        fake.isatty.return_value = False
        with patch('sys.stdin', fake):
            watchdog, stop_event, old_mask = m._start_sigcont_watchdog(threading.Event())
        self.assertIsNone(watchdog)
        self.assertIsNone(stop_event)
        self.assertIsNone(old_mask)

    @unittest.skipUnless(hasattr(m.signal, 'sigwait'), "no sigwait")
    def test_start_stop_watchdog_lifecycle(self):
        """The watchdog thread starts, runs, and is stopped cleanly."""
        fake = MagicMock()
        fake.isatty.return_value = True
        fake.fileno.return_value = 0
        in_read = threading.Event()
        with patch('sys.stdin', fake):
            watchdog, stop_event, old_mask = m._start_sigcont_watchdog(in_read)
        try:
            self.assertIsNotNone(watchdog)
            self.assertTrue(watchdog.daemon)
            self.assertTrue(watchdog.is_alive())
        finally:
            m._stop_sigcont_watchdog(watchdog, stop_event, old_mask)
        # _stop_sigcont_watchdog joins for 1 s internally. Under a loaded machine
        # (a full suite that also runs live-backend E2E tests in-process, ~9 min,
        # dozens of threads) the daemon can still be on its way out at that
        # point, which is scheduling, not a leak — give it a bounded second
        # chance before calling it one. A watchdog genuinely stuck in sigwait
        # still fails here, just 5 s later.
        watchdog.join(timeout=5)
        self.assertFalse(watchdog.is_alive())

    def test_stop_watchdog_is_thread_directed(self):
        """A process-directed SIGCONT can land elsewhere, so stop must not hang.

        Regression (2026-10-27, seen only when the suite runs with a live
        backend): `os.kill(getpid(), SIGCONT)` is delivered to *any* thread that
        does not block SIGCONT — and tool/agentic threads inherit an unblocked
        mask. The watchdog then stayed blocked in `sigwait` forever, surfacing as
        `test_start_stop_watchdog_lifecycle` failing on `is_alive()` after the
        internal 1 s join. Deterministic repro: 3/3 stuck with one such thread
        alive, 5/5 clean once the signal is thread-directed.
        """
        fake = MagicMock()
        fake.isatty.return_value = True
        fake.fileno.return_value = 0
        in_read = threading.Event()
        release = threading.Event()

        def _unblock_sigcont():
            signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGCONT})
            release.wait(5)

        witness = threading.Thread(target=_unblock_sigcont, daemon=True)
        witness.start()
        try:
            time.sleep(0.2)
            with patch('sys.stdin', fake):
                watchdog, stop_event, old_mask = m._start_sigcont_watchdog(in_read)
            time.sleep(0.4)  # let the watchdog reach sigwait
            m._stop_sigcont_watchdog(watchdog, stop_event, old_mask)
            watchdog.join(timeout=5)
            self.assertFalse(watchdog.is_alive(),
                             "watchdog stuck in sigwait: SIGCONT must be thread-directed")
        finally:
            release.set()
            witness.join(1)

    def test_stop_watchdog_noop_when_not_started(self):
        """(None, None, None) from a skipped start must be a safe no-op."""
        m._stop_sigcont_watchdog(None, None, None)

    def test_gather_user_input_stays_under_80_lines(self):
        """The repo's own function-size rule applies to the entry point too."""
        src = inspect.getsource(m.gather_user_input)
        self.assertLessEqual(len(src.splitlines()), 80)


# ============================================================================
# Wire token accounting (/tokencount mirrors the real request)
# ============================================================================


class TestStrataToolCallCounting(unittest.TestCase):
    """Strata's count_tokens ignores OpenAI `tool_calls`, so the wire is reshaped.

    Measured live against a Strata server: an assistant turn carrying 22 KB of
    `write_file` arguments counted as 0 tokens, while the same call in Anthropic
    `tool_use` shape counted 7546. An agentic session was therefore reported
    smaller than it is by the whole weight of its tool arguments — and the miss
    grows with the number of calls, since arguments stay in the history.
    """

    ARGS = '{"path": "src/app.py", "content": "x = 1\\n"}'

    def setUp(self):
        self.ctx = m.CommandContext()
        self.ctx.backend = 'strata'
        self.ctx.base_url = 'http://127.0.0.1:1'

    def _assistant_turn(self, arguments=None):
        return {'role': 'assistant', 'content': 'Writing now.',
                'tool_calls': [{'id': 'c1', 'type': 'function',
                                'function': {'name': 'write_file',
                                             'arguments': self.ARGS if arguments is None
                                             else arguments}}]}

    def test_tool_calls_become_tool_use_blocks(self):
        wire = m.CommandContext._wire_messages([
            {'role': 'user', 'content': 'write it'},
            self._assistant_turn(),
            {'role': 'tool', 'tool_call_id': 'c1', 'content': 'ok'},
        ])
        converted = m.CommandContext._anthropic_messages(wire)
        blocks = converted[1]['content']
        self.assertEqual(blocks[0], {'type': 'text', 'text': 'Writing now.'})
        self.assertEqual(blocks[1]['type'], 'tool_use')
        self.assertEqual(blocks[1]['id'], 'c1')
        self.assertEqual(blocks[1]['name'], 'write_file')
        # The arguments are what the counter used to miss: parsed, not a string.
        self.assertEqual(blocks[1]['input'], {'path': 'src/app.py', 'content': 'x = 1\n'})

    def test_non_tool_messages_are_passed_through(self):
        wire = m.CommandContext._wire_messages([
            {'role': 'user', 'content': 'hi'},
            {'role': 'tool', 'tool_call_id': 'c1', 'content': 'ok'},
        ])
        converted = m.CommandContext._anthropic_messages(wire)
        self.assertIs(converted[0], wire[0])
        self.assertIs(converted[1], wire[1])

    def test_unparsable_arguments_are_kept_not_dropped(self):
        """A truncated call must still be charged: dropping it re-opens the hole."""
        turn = self._assistant_turn('{"path": "src/a.py", "content": "def f(')
        turn['content'] = ''
        blocks = m.CommandContext._anthropic_messages([turn])[0]['content']
        self.assertEqual(blocks[0]['type'], 'tool_use')
        self.assertIn('def f(', blocks[0]['input']['arguments'])

    def test_textless_tool_turn_has_no_empty_text_block(self):
        turn = self._assistant_turn()
        turn['content'] = ''
        blocks = m.CommandContext._anthropic_messages([turn])[0]['content']
        self.assertEqual([b['type'] for b in blocks], ['tool_use'])

    def test_wire_messages_keeps_the_openai_shape(self):
        """llama.cpp's /apply-template needs `tool_calls`; the conversion is per-backend."""
        wire = m.CommandContext._wire_messages([self._assistant_turn()])
        self.assertEqual(wire[0]['tool_calls'][0]['id'], 'c1')

    def test_count_wire_tokens_sends_tool_use_to_the_counter(self):
        seen = {}

        def fake_post(url, body):
            seen['body'] = body
            return 1000

        with patch.object(m, 'post_count_tokens', side_effect=fake_post):
            total = self.ctx.count_wire_tokens(
                'sys',
                [{'role': 'user', 'content': 'write it'}, self._assistant_turn()],
                tools=None)['total']

        self.assertEqual(total, 1000)
        sent = seen['body']['messages']
        self.assertEqual(sent[0], {'role': 'system', 'content': 'sys'})
        self.assertEqual(sent[2]['content'][1]['type'], 'tool_use')
        self.assertEqual(sent[2]['content'][1]['input']['path'], 'src/app.py')

    def test_llamacpp_still_gets_the_openai_shape(self):
        """The reshape must not leak into the backend that renders `tool_calls`."""
        self.ctx.backend = 'llamacpp'
        seen = {}

        def fake_retry(request, max_retries=1, timeout=10):
            seen['body'] = json.loads(request.data.decode('utf-8'))
            raise RuntimeError('stop before any render')

        with patch.object(m, '_request_with_retry', side_effect=fake_retry):
            self.ctx.count_wire_tokens(
                'sys', [{'role': 'user', 'content': 'x'}, self._assistant_turn()])

        assistant = seen['body']['messages'][2]
        self.assertEqual(assistant['tool_calls'][0]['function']['name'], 'write_file')


class TestWireTokenCount(unittest.TestCase):
    """`/tokencount` must report the request the server actually receives.

    The system prompt and the native `tools` array are built per query and never
    stored in `self.messages`, so a stored-history count under-reports the prompt
    (measured live on Strata: 113 stored vs 2770 sent in agentic plan mode).
    """

    def setUp(self):
        self.ctx = m.CommandContext()
        self._saved = (self.ctx.backend, self.ctx.base_url, self.ctx.model,
                       self.ctx.agentic_mode, self.ctx.plan_mode, self.ctx.plan_run,
                       self.ctx.context_window_size, self.ctx.max_output_tokens)
        # llamacpp has no whole-request counter here, so the deterministic
        # component-sum fallback is exercised unless a test says otherwise.
        self.ctx.backend = 'llamacpp'
        self.ctx.base_url = 'http://127.0.0.1:1'
        self.ctx.context_window_size = 32768
        self.ctx.max_output_tokens = m.DEFAULT_MAX_OUTPUT_TOKENS
        self.ctx.agentic_mode = False
        self.ctx.plan_mode = False
        self.ctx.plan_run = False
        self.ctx._tools_token_cache.clear()
        self.loop = m.ChatLoop(self.ctx)
        self.loop.messages = [
            {'role': 'system', 'content': 'sys', '_tokens': 10},
            {'role': 'user', 'content': 'hi', '_tokens': 2},
        ]
        # No network: these tests are about accounting, not about the backend.
        # Individual tests override these with their own patch where needed.
        self._patches = [
            patch.object(m.CommandContext, 'tokenize',
                         side_effect=lambda text: max(1, len(text) // 4)),
            patch.object(m.CommandContext, 'count_wire_tokens',
                         return_value={'total': None, 'tools': None, 'source': 'none'}),
        ]
        for patcher in self._patches:
            patcher.start()

    def tearDown(self):
        for patcher in self._patches:
            patcher.stop()
        (self.ctx.backend, self.ctx.base_url, self.ctx.model,
         self.ctx.agentic_mode, self.ctx.plan_mode, self.ctx.plan_run,
         self.ctx.context_window_size, self.ctx.max_output_tokens) = self._saved
        self.ctx._tools_token_cache.clear()

    # --- count_tools_tokens ---

    def test_no_tools_costs_nothing(self):
        self.assertEqual(self.ctx.count_tools_tokens(None), 0)
        self.assertEqual(self.ctx.count_tools_tokens([]), 0)

    def test_tools_counted_with_tokenizer_not_heuristic(self):
        tools = [{'type': 'function', 'function': {'name': 'read_file'}}]
        with patch.object(m.CommandContext, 'tokenize', return_value=42) as tok:
            self.assertEqual(self.ctx.count_tools_tokens(tools), 42)
        self.assertEqual(tok.call_count, 1)
        # The serialized array is what gets tokenized, not a chars/N guess.
        self.assertIn('read_file', tok.call_args[0][0])

    def test_tools_count_is_cached_per_array(self):
        tools = [{'type': 'function', 'function': {'name': 'read_file'}}]
        with patch.object(m.CommandContext, 'tokenize', return_value=42) as tok:
            self.ctx.count_tools_tokens(tools)
            self.ctx.count_tools_tokens(tools)
            self.assertEqual(tok.call_count, 1)
            self.ctx.count_tools_tokens([{'type': 'function', 'function': {'name': 'glob'}}])
            self.assertEqual(tok.call_count, 2)

    # --- wire message sanitizing ---

    def test_wire_messages_drops_harness_keys(self):
        wire = m.CommandContext._wire_messages([
            {'role': 'user', 'content': 'hi', '_tokens': 2, '_system_nudge': True,
             '_near_full_nudge': True, 'images': ['BASE64']},
            {'role': 'assistant', 'content': '', 'tool_calls': [{'id': 'c1'}]},
            {'role': 'tool', 'content': 'ok', 'tool_call_id': 'c1'},
            {'role': 'bogus', 'content': 'x'},
        ])
        self.assertEqual([w['role'] for w in wire], ['user', 'assistant', 'tool'])
        self.assertNotIn('_tokens', wire[0])
        self.assertNotIn('_system_nudge', wire[0])
        self.assertNotIn('_near_full_nudge', wire[0])
        self.assertNotIn('images', wire[0])
        self.assertEqual(wire[1]['tool_calls'][0]['id'], 'c1')
        self.assertEqual(wire[2]['tool_call_id'], 'c1')

    # --- prompt/tools construction ---

    def test_native_model_gets_tools_array_not_inline_defs(self):
        self.ctx.model = 'qwen3.5:9b'
        content, tools, send_tools_api = self.loop._agentic_prompt_and_tools()
        self.assertTrue(send_tools_api)
        self.assertIsNotNone(tools)
        self.assertEqual(len(tools), len(m.AGENTIC_TOOL_DEFS))
        # Inline definitions must not be duplicated into the prompt.
        self.assertNotIn('"name": "read_file"', content)

    def test_inline_model_gets_defs_in_prompt_not_tools_array(self):
        self.ctx.model = 'nemotron-cascade-2-30b'
        content, tools, send_tools_api = self.loop._agentic_prompt_and_tools()
        self.assertFalse(send_tools_api)
        self.assertIsNone(tools)
        self.assertIn('read_file', content)

    def test_wire_system_and_tools_chat_mode_has_no_tools(self):
        system, tools, mode = self.loop._wire_system_and_tools()
        self.assertEqual(mode, 'chat')
        self.assertIsNone(tools)
        self.assertEqual(system, self.ctx.system_prompt)

    def test_wire_system_and_tools_labels_agentic_tiers(self):
        self.ctx.model = 'qwen3.5:9b'
        self.ctx.agentic_mode = True
        self.assertEqual(self.loop._wire_system_and_tools()[2], 'agentic')
        self.ctx.plan_mode = True
        self.assertEqual(self.loop._wire_system_and_tools()[2], 'agentic, plan')
        self.ctx.plan_run = True
        self.assertEqual(self.loop._wire_system_and_tools()[2], 'agentic, plan run')

    # --- wire snapshot ---

    def test_snapshot_includes_cap_line_in_system_prompt(self):
        snap = self.loop._wire_snapshot()
        self.assertIn(m.max_output_cap_line(self.ctx.max_output_tokens), snap['system'])
        self.assertGreater(snap['system_tokens'], 0)

    def test_snapshot_falls_back_to_component_sum(self):
        self.ctx.model = 'qwen3.5:9b'
        self.ctx.agentic_mode = True
        with patch.object(m.CommandContext, 'count_wire_tokens',
                          return_value={'total': None, 'tools': None, 'source': 'none'}), \
             patch.object(m.CommandContext, 'tokenize', return_value=100), \
             patch.object(m.CommandContext, 'count_tools_tokens', return_value=2000):
            snap = self.loop._wire_snapshot()
        self.assertEqual(snap['source'], 'none')
        self.assertEqual(snap['system_tokens'], 100)
        self.assertEqual(snap['conversation_tokens'], 2)  # cached _tokens of the one user msg
        self.assertEqual(snap['tools_tokens'], 2000)
        self.assertEqual(snap['total'],
                         100 + snap['conversation_tokens'] + 2000 + snap['overhead'])
        self.assertEqual(snap['overhead'], 2 * snap['conversation_messages'])

    def test_snapshot_uses_exact_server_total_and_derives_framing(self):
        self.ctx.model = 'qwen3.5:9b'
        self.ctx.agentic_mode = True
        with patch.object(m.CommandContext, 'count_wire_tokens',
                          return_value={'total': 5000, 'tools': 2500, 'source': 'strata'}), \
             patch.object(m.CommandContext, 'tokenize', return_value=300):
            snap = self.loop._wire_snapshot()
        self.assertEqual(snap['total'], 5000)
        self.assertEqual(snap['tools_tokens'], 2500)
        self.assertEqual(snap['overhead'],
                         5000 - (snap['system_tokens'] + snap['conversation_tokens'] + 2500))

    def test_snapshot_ignores_counter_that_drops_tools(self):
        """A counter that ignores the tools array must not yield negative framing."""
        self.ctx.model = 'qwen3.5:9b'
        self.ctx.agentic_mode = True
        with patch.object(m.CommandContext, 'count_wire_tokens',
                          return_value={'total': 50, 'tools': None, 'source': 'llamacpp'}), \
             patch.object(m.CommandContext, 'tokenize', return_value=100), \
             patch.object(m.CommandContext, 'count_tools_tokens', return_value=2000):
            snap = self.loop._wire_snapshot()
        self.assertEqual(snap['source'], 'none')
        self.assertGreaterEqual(snap['overhead'], 0)
        self.assertGreaterEqual(snap['total'], 100 + 2000)

    def test_snapshot_keeps_exact_total_below_component_sum(self):
        """Independent component counts can exceed the exact total; keep the total.

        Live regression: system 654 + conversation 259 + tools 2044 = 2957
        components vs 2862 counted by the server, because the template shares
        framing. An earlier guard (`total < components` ⇒ discard) silently threw
        the exact number away after every agentic turn.
        """
        self.ctx.model = 'qwen3.5:9b'
        self.ctx.agentic_mode = True
        self.loop.messages = [
            {'role': 'system', 'content': 'sys', '_tokens': 99},
            {'role': 'user', 'content': 'hi', '_tokens': 3},
            {'role': 'assistant', 'content': 'hello', '_tokens': 11},
            {'role': 'user', 'content': 'hi', '_tokens': 3},
            {'role': 'assistant', 'content': 'hello again', '_tokens': 242},
        ]
        with patch.object(m.CommandContext, 'count_wire_tokens',
                          return_value={'total': 2862, 'tools': 2044, 'source': 'strata'}), \
             patch.object(m.CommandContext, 'tokenize', return_value=654):
            snap = self.loop._wire_snapshot()
        self.assertEqual(snap['source'], 'strata')
        self.assertEqual(snap['total'], 2862)
        self.assertEqual(snap['tools_tokens'], 2044)
        self.assertGreater(snap['system_tokens'] + snap['conversation_tokens'] + 2044, 2862)

    def test_snapshot_works_without_history(self):
        self.loop.messages = []
        snap = self.loop._wire_snapshot()
        self.assertEqual(snap['conversation_messages'], 0)
        self.assertEqual(snap['conversation_tokens'], 0)
        self.assertGreater(snap['total'], 0)

    # --- output cap reserves room for tools ---

    def test_apply_output_cap_reserves_room_for_tools(self):
        self.ctx.context_window_size = 8192
        msgs = [{'role': 'system', 'content': 'sys'}, {'role': 'user', 'content': 'hi'}]
        with patch.object(m.CommandContext, 'count_tools_tokens', return_value=0):
            _, without = self.loop.query_handler._apply_output_cap(msgs, {'tools': [{'a': 1}]})
        with patch.object(m.CommandContext, 'count_tools_tokens', return_value=1000):
            _, with_tools = self.loop.query_handler._apply_output_cap(msgs, {'tools': [{'a': 1}]})
        self.assertEqual(without['max_output_tokens'] - with_tools['max_output_tokens'], 1000)

    # --- strate tool dialect conversion ---

    def test_anthropic_tools_conversion(self):
        openai_tools = [{'type': 'function', 'function': {
            'name': 'read_file', 'description': 'Read', 'parameters': {'type': 'object'}}}]
        converted = m.CommandContext._anthropic_tools(openai_tools)
        self.assertEqual(converted[0]['name'], 'read_file')
        self.assertEqual(converted[0]['input_schema'], {'type': 'object'})
        self.assertNotIn('type', converted[0])
        self.assertNotIn('function', converted[0])

    def test_anthropic_tools_tolerates_unwrapped_entries(self):
        converted = m.CommandContext._anthropic_tools([{'name': 'glob'}])
        self.assertEqual(converted[0]['name'], 'glob')
        self.assertEqual(converted[0]['input_schema'], {'type': 'object', 'properties': {}})


class TestContextBarConsistency(unittest.TestCase):
    """The status bar, the stats line and `/tokencount` must tell one story.

    Pre-fix the bar was `calculate_context_tokens(self.messages)` — the stored
    sum — so it reported 113 while the request was 2770 in `/agentic plan` (the
    system-prompt swap and the 2K tools array were invisible), and the value was
    written from three different lists. `CommandContext.outbound_tokens()` is now
    the single definition.
    """

    def setUp(self):
        self.ctx = m.CommandContext()
        self.ctx.backend = 'llamacpp'
        self.ctx.base_url = 'http://127.0.0.1:1'
        self.ctx.model = 'qwen3.5:9b'
        self.ctx.context_window_size = 32768
        self.ctx.max_output_tokens = m.DEFAULT_MAX_OUTPUT_TOKENS
        self.ctx.agentic_mode = False
        self.ctx.plan_mode = False
        self.ctx.plan_run = False
        self.ctx._tools_token_cache.clear()
        self.loop = m.ChatLoop(self.ctx)
        self.loop.messages = [
            {'role': 'system', 'content': 'sys', '_tokens': 10},
            {'role': 'user', 'content': 'hi', '_tokens': 2},
        ]
        self._patches = [
            patch.object(m.CommandContext, 'tokenize',
                         side_effect=lambda text: max(1, len(text) // 4)),
            patch.object(m.CommandContext, 'count_wire_tokens',
                         return_value={'total': None, 'tools': None, 'source': 'none'}),
        ]
        for patcher in self._patches:
            patcher.start()

    def tearDown(self):
        for patcher in self._patches:
            patcher.stop()

    def test_outbound_tokens_counts_every_wire_component(self):
        """System (cap line applied) + conversation + tools + 2 role tokens/msg."""
        with patch.object(m.CommandContext, 'count_tools_tokens', return_value=1500):
            total = self.ctx.outbound_tokens(
                'abcd' * 10,  # 40 chars -> 10 tokens under the stubbed tokenizer
                [
                    {'role': 'system', 'content': 'stale local prompt', '_tokens': 999},
                    {'role': 'user', 'content': 'x', '_tokens': 3},
                    {'role': 'assistant', 'content': 'y', '_tokens': 5},
                ],
                tools=[{'type': 'function'}])
        # 10 (system) + 8 (conversation) + 1500 (tools) + 2*2 (framing)
        self.assertEqual(total, 10 + 8 + 1500 + 4)

    def test_outbound_tokens_prefers_the_whole_request_counter(self):
        with patch.object(m.CommandContext, 'count_wire_tokens',
                          return_value={'total': 999, 'tools': None, 'source': 'strata'}) as counter:
            total = self.ctx.outbound_tokens('s', [{'role': 'user', 'content': 'hi'}],
                                             None, exact=True)
        self.assertEqual(total, 999)
        # The bar only needs the total: one round-trip, no tools decomposition.
        self.assertFalse(counter.call_args.kwargs.get('decompose', True))

    def test_bar_falls_back_to_the_stored_sum_on_a_count_failure(self):
        """A failed count (network/parse) degrades to the stored sum, no crash."""
        with patch.object(m.CommandContext, 'outbound_tokens',
                          side_effect=OSError('backend unreachable')):
            total = self.loop._refresh_context_bar()
        self.assertEqual(total, self.ctx.calculate_context_tokens(self.loop.messages))

    def test_bar_surfaces_a_collaborator_defect(self):
        """A broken collaborator (AttributeError) is a bug, not a short bar."""
        with patch.object(m.CommandContext, 'outbound_tokens',
                          side_effect=AttributeError('renamed counter')):
            with self.assertRaises(AttributeError):
                self.loop._refresh_context_bar()

    def test_bar_ignores_the_system_message_in_a_local_react_list(self):
        """A ReAct list carries the agentic prompt at [0]; it must not be added twice."""
        self.ctx.agentic_mode = True
        captured = {}

        def fake_wire_system_and_tools():
            captured['system'] = 'AGENTIC PROMPT ' * 8
            return captured['system'], None, 'agentic'

        with patch.object(m.WireView, 'system_and_tools',
                          side_effect=fake_wire_system_and_tools):
            local = [
                {'role': 'system', 'content': captured.get('system', ''), '_tokens': 1},
                {'role': 'user', 'content': 'hi', '_tokens': 2},
                {'role': 'tool', 'content': 'result', '_tokens': 40},
            ]
            bar = self.loop._refresh_context_bar(local)
        expected_system = self.ctx.tokenize('AGENTIC PROMPT ' * 8
                                            + '\n\n' + m.max_output_cap_line(
                                                m.DEFAULT_MAX_OUTPUT_TOKENS))
        self.assertEqual(bar, expected_system + 2 + 40 + 2 * 2)

    def test_bar_matches_wire_snapshot(self):
        """Both views share one definition, so they cannot drift apart."""
        self.ctx.agentic_mode = True
        with patch.object(m.WireView, 'system_and_tools',
                          return_value=('prompt ' * 20, [{'type': 'function'}], 'agentic')), \
             patch.object(m.CommandContext, 'count_tools_tokens', return_value=700):
            snapshot_total = self.loop._wire_snapshot()['total']
            bar = self.loop._refresh_context_bar()
        self.assertEqual(bar, snapshot_total)
        self.assertGreater(bar, 700)  # the tools array is in there

    def test_bar_is_zero_without_messages(self):
        self.loop.messages = []
        self.assertEqual(self.loop._refresh_context_bar(), 0)

    def test_bar_falls_back_to_stored_sum_when_the_system_build_fails(self):
        # OSError is the realistic failure (the exact-count path is a network
        # round-trip). A programmer error must surface instead — see
        # test_bar_surfaces_a_collaborator_defect.
        with patch.object(m.WireView, 'system_and_tools', side_effect=OSError('boom')):
            bar = self.loop._refresh_context_bar()
        self.assertEqual(bar, 12)  # 10 + 2, no crash

    def test_compact_messages_reserves_request_overhead(self):
        """A payload that fits on paper must still compact once tools are counted."""
        msgs = [{'role': 'system', 'content': 's', '_tokens': 5}]
        msgs += [{'role': 'user', 'content': f'm{i}', '_tokens': 40} for i in range(10)]
        unchanged = m.compact_messages(msgs, self.ctx, target_tokens=500, keep_recent=2)
        self.assertEqual(len(unchanged), len(msgs))  # 405 stored <= 500 target
        compacted = m.compact_messages(msgs, self.ctx, target_tokens=500, keep_recent=2,
                                       overhead_tokens=300)  # 705 > 500
        self.assertLess(len(compacted), len(msgs))

    def test_stats_reports_the_bar_value_and_the_overhead(self):
        buf = io.StringIO()
        old_stderr = sys.stderr
        sys.stderr = buf
        try:
            with patch.object(m.ChatLoop, '_refresh_context_bar', return_value=4321), \
                 patch.object(m.ChatLoop, '_prompt_overhead_tokens', return_value=321), \
                 patch.object(m.ChatLoop, '_wire_system_and_tools',
                              return_value=('sys', None, 'chat')):
                self.loop.run_handle_stats('/stats')
        finally:
            sys.stderr = old_stderr
        out = buf.getvalue()
        self.assertIn('In use (chat): 4,321/32,768 (13.2%)', out)
        self.assertIn('Request overhead: 321 tokens', out)
        self.assertIn('Stored history: 12 tokens', out)

    def test_tokencount_syncs_the_bar(self):
        """/tokencount prints the next request, so the bar must adopt that number."""
        buf = io.StringIO()
        old_stderr = sys.stderr
        sys.stderr = buf
        try:
            self.loop.run_handle_tokencount('/tokencount')
        finally:
            sys.stderr = old_stderr
        self.assertEqual(self.ctx.current_context_tokens,
                         self.loop._wire_snapshot()['total'])


class TestPromptShow(unittest.TestCase):
    """`/promptshow` displays the outbound prompt + tools, read-only.

    The point of the command is that the preview cannot drift from the payload:
    it renders `_wire_snapshot()`, the same source `/tokencount` uses. These
    tests pin the text, the per-mode tool surface and the fact that nothing is
    mutated.
    """

    def setUp(self):
        self.ctx = m.CommandContext()
        self.ctx.backend = 'llamacpp'
        self.ctx.base_url = 'http://127.0.0.1:1'
        self.ctx.model = 'qwen3.5:9b'
        self.ctx.context_window_size = 32768
        self.ctx.max_output_tokens = m.DEFAULT_MAX_OUTPUT_TOKENS
        self.ctx.agentic_mode = False
        self.ctx.plan_mode = False
        self.ctx.plan_run = False
        self.loop = m.ChatLoop(self.ctx)
        self.loop.messages = [{'role': 'system', 'content': 'sys', '_tokens': 10}]
        self._patches = [
            patch.object(m.CommandContext, 'tokenize',
                         side_effect=lambda text: max(1, len(text) // 4)),
            patch.object(m.CommandContext, 'count_wire_tokens',
                         return_value={'total': None, 'tools': None, 'source': 'none'}),
        ]
        for patcher in self._patches:
            patcher.start()

    def tearDown(self):
        for patcher in self._patches:
            patcher.stop()

    def _run(self, line='/promptshow'):
        """Run a /promptshow line, returning (stdout, stderr)."""
        out, err = io.StringIO(), io.StringIO()
        with patch('sys.stdout', new=out), patch('sys.stderr', new=err):
            handled = self.loop.run_handle_promptshow(line)
        return handled, out.getvalue(), err.getvalue()

    def test_registered_and_dispatched(self):
        self.assertIn('promptshow', m.COMMANDS)
        self.assertIn('/promptshow', m.COMMANDS['promptshow']['aliases'])
        self.assertFalse(self.loop.run_handle_promptshow('/promptshow'))
        # Not a /promptshow line -> not consumed (a plain query reaches the model).
        self.assertIsNone(self.loop.run_handle_promptshow('/promptshowx'))
        self.assertIsNone(self.loop.run_handle_promptshow('promptshow'))

    def test_system_subcommand_prints_the_wire_prompt_verbatim(self):
        handled, out, _ = self._run('/promptshow system')
        self.assertFalse(handled)
        self.assertEqual(out.strip(), self.loop._wire_snapshot()['system'].strip())
        # The /maxtokens cap line is part of what the server receives.
        self.assertIn('at most', out)

    def test_chat_mode_has_no_tool_section(self):
        _, out, _ = self._run('/promptshow')
        self.assertIn('mode: chat', out)
        self.assertIn('none — chat mode', out)
        self.assertIn('no tool definitions in this mode', out)
        self.assertNotIn('── tools (', out)

    def test_plan_mode_lists_only_the_plan_surface(self):
        self.ctx.agentic_mode = True
        self.ctx.plan_mode = True
        _, out, _ = self._run('/promptshow')
        self.assertIn('mode: agentic, plan', out)
        self.assertIn('── tools (', out)
        self.assertIn('git_inspect', out)
        self.assertIn('git_inspect', self.loop._wire_snapshot()['system'])
        tools_section = out.split('── tools (', 1)[1]
        self.assertNotIn('run_command', tools_section)

    def test_read_only_regression(self):
        """Displaying the prompt must not touch the prompt or the mode."""
        before = (self.ctx.system_prompt, self.ctx.agentic_mode, self.ctx.plan_mode,
                  list(self.loop.messages))
        self._run('/promptshow')
        self._run('/promptshow system')
        self._run('/promptshow tools')
        self._run('/promptshow json')
        after = (self.ctx.system_prompt, self.ctx.agentic_mode, self.ctx.plan_mode,
                 list(self.loop.messages))
        self.assertEqual(before, after)

    def test_tools_subcommand_shows_argument_schemas(self):
        _, out, _ = self._run('/promptshow tools git_inspect')
        self.assertIn('### git_inspect', out)
        self.assertIn('action (string)', out)
        self.assertIn('lines (string)', out)
        self.assertIn('follow (boolean)', out)
        self.assertIn('showing 1 of', out)
        self.assertNotIn('### read_file', out)

    def test_tool_defs_preview_tolerates_bad_data_but_not_a_defect(self):
        """A malformed definition degrades to {}; a broken registry must surface.

        The preview exists so the request cannot be misrepresented, so a
        programmer error turning into "this request sends no tools" is a lie —
        the blind `except Exception` this replaced would have printed exactly
        that.
        """
        with patch.object(m.ToolRegistry, '_plan_allowed_tools',
                          side_effect=KeyError('shape')):
            self.assertEqual(self.loop._wire_view()._promptshow_tool_defs(), {})

        with patch.object(m.ToolRegistry, '_plan_allowed_tools',
                          side_effect=AttributeError('renamed method')):
            with self.assertRaises(AttributeError):
                self.loop._wire_view()._promptshow_tool_defs()

    def test_unknown_tool_and_subcommand_report_errors(self):
        _, _, err = self._run('/promptshow tools nope')
        self.assertIn("unknown tool 'nope'", err)
        self.assertIn('available:', err)
        _, _, err = self._run('/promptshow bogus')
        self.assertIn("unknown /promptshow subcommand 'bogus'", err)
        self.assertIn('/promptshow', err)  # usage block follows

    def test_alias_works(self):
        handled, out, _ = self._run('/showprompt system')
        self.assertFalse(handled)
        self.assertIn('accurate chatbot', out)

    def test_json_payload_is_the_wire_request(self):
        self.ctx.agentic_mode = True
        _, out, _ = self._run('/promptshow json')
        payload = json.loads(out)
        wire = self.loop._wire_snapshot()
        self.assertEqual(payload['system'], wire['system'])
        self.assertEqual(payload['tools'], wire['tools'])
        self.assertEqual(payload['mode'], wire['mode'])
        self.assertTrue(payload['tools'])
        self.assertIn('native tools array', payload['tools_delivery'])

    def test_save_writes_the_same_json(self):
        self.ctx.agentic_mode = True
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'request.json')
            _, out, err = self._run(f'/promptshow save {path}')
            with open(path, encoding='utf-8') as handle:
                payload = json.load(handle)
        self.assertEqual(out, '')  # content goes to the file, not the terminal
        self.assertIn('wrote', err)
        self.assertEqual(payload['system'], self.loop._wire_snapshot()['system'])
        _, _, err = self._run('/promptshow save')
        self.assertIn('Usage', err)

    def test_snapshot_failure_falls_back_to_the_direct_build(self):
        """No whole-request counter must not make the command unusable."""
        with patch.object(m.WireView, 'snapshot', side_effect=RuntimeError('no backend')):
            wire = self.loop._wire_view().promptshow_wire()
        self.assertEqual(wire['mode'], 'chat')
        self.assertIn('at most', wire['system'])
        self.assertIsNone(wire['tools'])

    def test_completion_offers_subcommands(self):
        completer = m.ChatCompleter('http://127.0.0.1:1', 'llamacpp', ctx=self.ctx)

        def candidates(buffer, text):
            with patch.object(m.readline, 'get_line_buffer', return_value=buffer):
                out = []
                for state in range(32):
                    found = completer.complete(text, state)
                    if found is None:
                        break
                    out.append(found)
                return out

        self.assertEqual(candidates('/promptshow ', ''), m.PROMPTSHOW_SUBCOMMANDS)
        self.assertEqual(candidates('/promptshow to', 'to'), ['tools'])
        self.assertEqual(candidates('/promptshow tools ', ''), [])
        self.assertEqual(candidates('/showprompt ', ''), m.PROMPTSHOW_SUBCOMMANDS)


class _ExplodingFile:
    """Stand-in for a log stream whose every operation fails."""

    def __init__(self, exc):
        """Store the exception to raise on each operation."""
        self.exc = exc
        self.writes = 0

    def write(self, _data):
        """Raise the configured exception instead of writing."""
        self.writes += 1
        raise self.exc

    def flush(self):
        """Raise the configured exception instead of flushing."""
        raise self.exc

    def close(self):
        """Raise the configured exception instead of closing."""
        raise self.exc


class TestAgenticLoggerResilience(unittest.TestCase):
    """A logging failure must never abort the agentic loop (TODO 4.3).

    `AgenticLogger.write` sits on the ReAct step path (step header, turn,
    every tool result, finalize), so an OSError escaping it killed a working
    query mid-tool-use. Logging is now best-effort: one warning, then a
    disabled logger, and every later call is a no-op.
    """

    def _disabled_warning_count(self, stderr_text):
        """Count the single-shot warning in captured stderr."""
        return stderr_text.count("[Agentic] logging disabled")

    def test_write_failure_is_swallowed_and_warns_once(self):
        """A failing write returns normally, disables logging, warns once."""
        log = object.__new__(m.AgenticLogger)
        log.disabled = False
        log.path = "somewhere.jsonl"
        log.file = _ExplodingFile(OSError(28, "No space left on device"))
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            for _ in range(3):
                log.write(type="turn", iteration=1)
        self.assertTrue(log.disabled)
        self.assertIsNone(log.file)
        self.assertEqual(self._disabled_warning_count(err.getvalue()), 1)
        self.assertIn("No space left on device", err.getvalue())

    def test_open_failure_disables_instead_of_raising(self):
        """An unpullable log directory constructs a disabled logger."""
        with tempfile.TemporaryDirectory() as td, \
             patch.dict(os.environ, {"HOME": td}), \
             patch.object(m, "_open_private", side_effect=OSError(30, "Read-only file system")):
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                log = m.AgenticLogger()
                log.write(type="start", user_input="hi")
                log.close()
        self.assertTrue(log.disabled)
        self.assertIsNone(log.file)
        self.assertEqual(log.path, "")
        self.assertEqual(self._disabled_warning_count(err.getvalue()), 1)

    def test_disabled_logger_write_and_close_are_noops(self):
        """write()/close() on a disabled logger never touch the filesystem."""
        log = object.__new__(m.AgenticLogger)
        log.disabled = True
        log.path = ""
        log.file = None
        with contextlib.redirect_stderr(io.StringIO()):
            log.write(type="turn")
            log.close()
            log.close()
        self.assertTrue(log.disabled)
        self.assertIsNone(log.file)

    def test_close_failure_is_swallowed(self):
        """A failing close() on the exit path does not raise."""
        log = object.__new__(m.AgenticLogger)
        log.disabled = False
        log.path = "somewhere.jsonl"
        log.file = _ExplodingFile(OSError(5, "Input/output error"))
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            log.close()
        self.assertTrue(log.disabled)
        self.assertIsNone(log.file)
        self.assertEqual(self._disabled_warning_count(err.getvalue()), 1)

    def test_unserializable_payload_disables_logging(self):
        """A circular payload (ValueError) is treated like an I/O failure."""
        log = object.__new__(m.AgenticLogger)
        log.disabled = False
        log.path = "somewhere.jsonl"
        log.file = io.StringIO()
        cyclic = {}
        cyclic["self"] = cyclic
        with contextlib.redirect_stderr(io.StringIO()):
            log.write(type="result", result=cyclic)
        self.assertTrue(log.disabled)
        self.assertIsNone(log.file)

    def test_working_logger_still_writes_jsonl(self):
        """The healthy path is unchanged: one timestamped JSON line per write."""
        with tempfile.TemporaryDirectory() as td, patch.dict(os.environ, {"HOME": td}):
            log = m.AgenticLogger()
            try:
                self.assertFalse(log.disabled)
                log.write(type="turn", iteration=2)
            finally:
                log.close()
            self.assertFalse(log.disabled)
            with open(log.path, encoding="utf-8") as f:
                entries = [json.loads(line) for line in f if line.strip()]
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["type"], "turn")
        self.assertEqual(entries[0]["iteration"], 2)
        self.assertIn("timestamp", entries[0])

    def test_retention_default_is_seven_days(self):
        """The documented default is 7 days, not the old hardcoded 1."""
        with patch.dict(os.environ, {m.AGENTIC_LOG_RETENTION_ENV: ""}, clear=False):
            self.assertEqual(m._resolve_agentic_log_retention(None), 7)

    def test_retention_env_overrides_and_invalid_falls_back(self):
        """A numeric env wins; garbage warns once and keeps the default."""
        with patch.dict(os.environ, {m.AGENTIC_LOG_RETENTION_ENV: "3"}, clear=False):
            self.assertEqual(m._resolve_agentic_log_retention(None), 3)
        err = io.StringIO()
        with patch.dict(os.environ, {m.AGENTIC_LOG_RETENTION_ENV: "nope"}, clear=False), \
             contextlib.redirect_stderr(err):
            self.assertEqual(m._resolve_agentic_log_retention(None), 7)
        self.assertIn("ignoring invalid", err.getvalue())

    def test_cleanup_uses_the_configured_window(self):
        """A 2-day-old file survives 7 days; an 8-day-old one is pruned."""
        now = time.time()
        with tempfile.TemporaryDirectory() as td:
            fresh = os.path.join(td, "fresh.jsonl")
            old = os.path.join(td, "old.jsonl")
            for path, age_days in ((fresh, 2), (old, 8)):
                with open(path, "w", encoding="utf-8") as fh:
                    fh.write("{}\n")
                stamp = now - age_days * 86400
                os.utime(path, (stamp, stamp))
            log = object.__new__(m.AgenticLogger)
            log.retention_days = 7
            log._cleanup_old_logs(td)
            self.assertTrue(os.path.exists(fresh))
            self.assertFalse(os.path.exists(old))

    def test_constructor_applies_the_retention_window(self):
        """AgenticLogger(retention_days=1) prunes an 8-day-old file on open."""
        with tempfile.TemporaryDirectory() as td:
            log_dir = os.path.join(td, ".ollamaquery.d", "agentic")
            os.makedirs(log_dir)
            old = os.path.join(log_dir, "old.jsonl")
            with open(old, "w", encoding="utf-8") as fh:
                fh.write("{}\n")
            stamp = time.time() - 8 * 86400
            os.utime(old, (stamp, stamp))
            with patch.dict(os.environ, {"HOME": td,
                                         m.AGENTIC_LOG_RETENTION_ENV: ""}, clear=False):
                log = m.AgenticLogger(retention_days=1)
                log.close()
            self.assertFalse(os.path.exists(old))


class TestLogRetentionCommand(unittest.TestCase):
    """`/agentic logretention` sets, shows and resets the session override."""

    def _loop(self, current=None):
        loop = object.__new__(m.ChatLoop)
        loop.ctx = types.SimpleNamespace(agentic_log_retention_days=current)
        return loop

    def test_sets_days(self):
        loop = self._loop()
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            loop._agentic_set_log_retention(["/agentic", "logretention", "3"])
        self.assertEqual(loop.ctx.agentic_log_retention_days, 3)
        self.assertIn("3 day", err.getvalue())

    def test_reset_clears_the_override(self):
        loop = self._loop(3)
        with contextlib.redirect_stderr(io.StringIO()):
            loop._agentic_set_log_retention(["/agentic", "logretention", "reset"])
        self.assertIsNone(loop.ctx.agentic_log_retention_days)

    def test_invalid_value_keeps_the_current_setting(self):
        loop = self._loop(3)
        with contextlib.redirect_stderr(io.StringIO()):
            loop._agentic_set_log_retention(["/agentic", "logretention", "0"])
        self.assertEqual(loop.ctx.agentic_log_retention_days, 3)

    def test_bare_command_shows_the_effective_window(self):
        loop = self._loop()
        err = io.StringIO()
        with patch.dict(os.environ, {m.AGENTIC_LOG_RETENTION_ENV: "5"}, clear=False), \
             contextlib.redirect_stderr(err):
            loop._agentic_set_log_retention(["/agentic", "logretention"])
        self.assertIn("5 day", err.getvalue())

    def test_dispatch_routes_logretention(self):
        """`/agentic logretention <days>` reaches the setter."""
        loop = self._loop()
        with contextlib.redirect_stderr(io.StringIO()):
            result = loop.run_handle_agentic("/agentic logretention 9")
        self.assertFalse(result)
        self.assertEqual(loop.ctx.agentic_log_retention_days, 9)


# ============================================================================
# 1.1 — bounded network reads
# ============================================================================

class _Body:
    """Binary file-like body whose read(n) honours n and records the sizes."""

    def __init__(self, data: bytes):
        self.data = data
        self.sizes = []

    def read(self, size: int = -1) -> bytes:
        self.sizes.append(size)
        if size < 0:
            chunk, self.data = self.data, b""
            return chunk
        chunk, self.data = self.data[:size], self.data[size:]
        return chunk


class TestBoundedNetworkReads(unittest.TestCase):
    """The four read sites stop at a ceiling: spill protects context, not RAM."""

    def test_bounded_read_returns_prefix_and_flag(self):
        body = _Body(b"A" * 150)
        data, truncated = m._bounded_read(body, 100)
        self.assertEqual(len(data), 100)
        self.assertTrue(truncated)
        self.assertEqual(body.sizes, [101])

    def test_bounded_read_exact_limit_is_complete(self):
        data, truncated = m._bounded_read(_Body(b"B" * 100), 100)
        self.assertEqual(data, b"B" * 100)
        self.assertFalse(truncated)

    def test_bounded_read_empty_source(self):
        self.assertEqual(m._bounded_read(_Body(b""), 10), (b"", False))

    def test_fetch_and_convert_url_marks_a_truncated_page(self):
        resp = MagicMock()
        resp.__enter__.return_value = resp
        resp.info.return_value.get_content_charset.return_value = "utf-8"
        resp.read.side_effect = [b"<html><body><p>" + (b"A" * 200) + b"</p></body></html>"]
        with patch.object(m, "MAX_URL_FETCH_BYTES", 60), \
             patch("ollamaquery2._request_with_retry", return_value=resp):
            text, tool = m.fetch_and_convert_url("https://big.example")
        self.assertEqual(tool, "htmlstrip")
        self.assertIn("[truncated at 60 bytes", text)
        self.assertEqual(resp.read.call_args[0][0], 61)

    def test_fetch_and_convert_url_small_page_has_no_marker(self):
        resp = MagicMock()
        resp.__enter__.return_value = resp
        resp.info.return_value.get_content_charset.return_value = "utf-8"
        resp.read.side_effect = [b"<html><body>small page</body></html>"]
        with patch("ollamaquery2._request_with_retry", return_value=resp):
            text, tool = m.fetch_and_convert_url("https://small.example")
        self.assertIn("small page", text)
        self.assertNotIn("[truncated", text)

    @staticmethod
    def _fake_curl(body=b"", returncode=0):
        """A stand-in for the Popen curl process (wait() returns the code)."""
        fake = MagicMock()
        fake.stdout = io.BytesIO(body)

        def _wait(timeout=None):
            return returncode
        fake.wait.side_effect = _wait
        return fake

    def test_curl_fetch_text_uses_max_filesize(self):
        """--max-filesize stays as an early abort, but the read is what bounds."""
        fake = self._fake_curl(b"<html>ok</html>")
        with patch.dict(os.environ, {m.FETCH_ALLOW_HOSTS_ENV: "x.example"}), \
             patch.object(m.shutil, "which", return_value="/usr/bin/curl"), \
             patch.object(m.subprocess, "Popen", return_value=fake) as popen:
            text, truncated = m._curl_fetch_text("https://x.example", limit=1234)
        self.assertEqual((text, truncated), ("<html>ok</html>", False))
        argv = popen.call_args[0][0]
        self.assertIn("--max-filesize", argv)
        self.assertEqual(argv[argv.index("--max-filesize") + 1], "1234")

    def test_curl_fetch_text_bounds_the_body_and_kills_curl(self):
        """A body over the cap is a prefix and curl is killed, not buffered.

        Regression for the review's P1: `--max-filesize` counts wire bytes, so
        a `--compressed` body that inflates past the limit passed the check and
        was decompressed into capture_output — unbounded memory, limit ignored.
        """
        fake = self._fake_curl(b"x" * 5000)
        with patch.dict(os.environ, {m.FETCH_ALLOW_HOSTS_ENV: "x.example"}), \
             patch.object(m.shutil, "which", return_value="/usr/bin/curl"), \
             patch.object(m.subprocess, "Popen", return_value=fake):
            text, truncated = m._curl_fetch_text("https://x.example", limit=100)
        self.assertEqual(len(text), 100)
        self.assertTrue(truncated)
        fake.kill.assert_called_once()

    def test_curl_fetch_text_bounds_a_gzip_bomb_end_to_end(self):
        """A small gzip body inflating past the limit stays bounded (live curl).

        The compressed size is far under the limit, so curl's wire-byte check
        never fires — only the bounded read can stop it.
        """
        if not m.shutil.which("curl"):
            self.skipTest("curl not installed")
        body = gzip.compress(b"<html><body>" + b"y" * (2 * 1024 * 1024) + b"</body></html>", 9)
        limit = 100_000
        self.assertLess(len(body), limit)          # wire size under the limit
        self.assertGreater(2 * 1024 * 1024, limit)  # inflated size way over it

        import socket
        import threading

        srv = socket.socket()
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            srv.bind(("127.0.0.1", 0))
        except OSError as exc:      # sandboxed CI: binding a port is forbidden
            srv.close()
            self.skipTest(f"cannot bind a local port here: {exc}")
        srv.listen(4)

        def serve():
            while True:
                try:
                    conn, _ = srv.accept()
                except OSError:
                    return
                try:
                    conn.recv(65536)
                    conn.sendall(b"HTTP/1.0 200 OK\r\nContent-Type: text/html\r\n"
                                 b"Content-Encoding: gzip\r\n"
                                 b"Content-Length: %d\r\n\r\n" % len(body) + body)
                except OSError:
                    pass
                finally:
                    conn.close()

        threading.Thread(target=serve, daemon=True).start()
        try:
            # The SSRF guard is on by default; this test is about the transport
            # bound, so allow the loopback test server explicitly.
            with patch.dict(os.environ,
                            {m.FETCH_ALLOW_HOSTS_ENV: "127.0.0.1"}):
                text, truncated = m._curl_fetch_text(
                    "http://127.0.0.1:%d/x" % srv.getsockname()[1], limit=limit, timeout=10)
        finally:
            srv.close()
        self.assertLessEqual(len(text), limit)
        self.assertTrue(truncated)

    def test_curl_fetch_text_empty_body_is_a_failure(self):
        """A declared Content-Length over the cap aborts before any body."""
        fake = self._fake_curl(b"", returncode=63)
        with patch.dict(os.environ, {m.FETCH_ALLOW_HOSTS_ENV: "x.example"}), \
             patch.object(m.shutil, "which", return_value="/usr/bin/curl"), \
             patch.object(m.subprocess, "Popen", return_value=fake):
            self.assertEqual(m._curl_fetch_text("https://x.example"), ("", False))

    def test_curl_fetch_text_nonzero_exit_without_prefix_is_a_failure(self):
        fake = self._fake_curl(b"", returncode=22)   # --fail: HTTP error
        with patch.dict(os.environ, {m.FETCH_ALLOW_HOSTS_ENV: "x.example"}), \
             patch.object(m.shutil, "which", return_value="/usr/bin/curl"), \
             patch.object(m.subprocess, "Popen", return_value=fake):
            self.assertEqual(m._curl_fetch_text("https://x.example"), ("", False))

    def test_git_capture_bounds_stderr(self):
        class _Proc:
            def __init__(self):
                self.stdout = io.StringIO("ok\n")
                self.returncode = 0

            def kill(self):
                pass

            def wait(self, timeout=None):
                return 0

        def _popen(argv, **kwargs):
            kwargs["stderr"].write(b"E" * 500)
            return _Proc()

        with patch.object(m, "GIT_INSPECT_MAX_STDERR_CHARS", 100), \
             patch.object(m.subprocess, "Popen", side_effect=_popen):
            capture = m._git_capture(["git", "status"], {}, 1000)
        self.assertTrue(capture["stderr_truncated"])
        self.assertIn("stderr truncated at 100 bytes", capture["stderr"])
        self.assertEqual(capture["stderr"].count("E"), 100)

    def test_check_backend_with_get_stops_at_the_probe_ceiling(self):
        resp = MagicMock()
        resp.__enter__.return_value = resp
        resp.read.return_value = b"x" * 5 + b"ollama" + b"y" * 10
        with patch.object(m, "MAX_PROBE_READ_BYTES", 5), \
             patch.object(m, "urlopen", return_value=resp):
            self.assertFalse(m.check_backend_with_get("http://probe", "ollama"))
        self.assertEqual(resp.read.call_args[0][0], 6)

    def test_check_backend_with_get_finds_the_marker_under_the_ceiling(self):
        resp = MagicMock()
        resp.__enter__.return_value = resp
        resp.read.return_value = b'{"name": "ollama"}'
        with patch.object(m, "urlopen", return_value=resp):
            self.assertTrue(m.check_backend_with_get("http://probe", "ollama"))


# ============================================================================
# Run
# ============================================================================

if __name__ == '__main__':
    unittest.main(verbosity=2)
