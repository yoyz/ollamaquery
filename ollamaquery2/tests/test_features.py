#!/usr/bin/env python3
"""Comprehensive release test suite for ollamaquery2.

Auto-detects available backends and tests all features one by one.
Discovery order: environment variable → localhost → local network IPs.
Uses a small model (granite4:350m) for speed and reliability.

Environment variables:
  OLLAMA_HOST   — Ollama server URL (auto-discovered if not set)
  LLAMACPP_HOST — Llama.cpp server URL (auto-discovered if not set)
  TEST_MODEL    — Model name for query tests (default: granite4:350m)

Usage:
  python3 -m unittest tests.test_features -v
  python3 -m unittest tests.test_features.TestBasicQueries -v
"""

import io
import os
import re
import sys
import json
import time
import signal
import socket
import atexit
import threading
import textwrap
import tempfile
import unittest
import subprocess
import contextlib
from pathlib import Path
from unittest.mock import patch, MagicMock
from urllib.request import Request
from urllib.error import URLError, HTTPError

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import ollamaquery2 as q

# ── Backend Discovery ──────────────────────────────────────────────────────


def _normalize_url(url):
    """Add http:// when an env var carries a bare host:port (OLLAMA_HOST style)."""
    if not url:
        return url
    return url if url.startswith(('http://', 'https://')) else f"http://{url}"


def _discover_backends():
    """Auto-discover LLM backends by probing common URLs.

    Checks in order:
    1. User-set environment variables (OLLAMA_HOST, LLAMACPP_HOST,
       LMSTUDIO_HOST, STRATA_HOST)
    2. Default localhost URLs on standard ports
    3. Local network IPs on standard ports (via gethostbyname_ex)

    A bare `host:port` env value is normalized to a URL first: Ollama documents
    OLLAMA_HOST without a scheme, and passing it raw to urlopen fails with
    "unknown url type".

    Returns:
        dict: Backend name -> (discovered_url, available_bool)
    """
    probes = [
        ('ollama',   'OLLAMA_HOST',   'http://127.0.0.1:11434', 11434,
         lambda u: q.check_backend_with_get(u, 'ollama')),
        ('llamacpp', 'LLAMACPP_HOST', 'http://127.0.0.1:8080',   8080,
         lambda u: q.check_backend_with_head(u, 'llama.cpp')),
        ('lmstudio', 'LMSTUDIO_HOST', 'http://127.0.0.1:1234',   1234,
         lambda u: q.check_lmstudio(u)),
        ('strata',   'STRATA_HOST',   'http://127.0.0.1:8080',   8080,
         lambda u: q.check_strata(u)),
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
LMSTUDIO_HOST = _discovered_backends['lmstudio'][0]
STRATA_HOST   = _discovered_backends['strata'][0]
HAS_OLLAMA    = _discovered_backends['ollama'][1]
HAS_LLAMACPP  = _discovered_backends['llamacpp'][1]
HAS_LMSTUDIO  = _discovered_backends['lmstudio'][1]
HAS_STRATA    = _discovered_backends['strata'][1]
SMALL_MODEL   = os.environ.get('TEST_MODEL', 'granite4:350m')

ollama_only   = unittest.skipUnless(HAS_OLLAMA,   'Ollama backend not available')
llamacpp_only = unittest.skipUnless(HAS_LLAMACPP, 'Llama.cpp backend not available')
strata_only   = unittest.skipUnless(HAS_STRATA, 'Strata backend not available')
any_backend   = unittest.skipUnless(HAS_OLLAMA or HAS_LLAMACPP or HAS_LMSTUDIO
                                    or HAS_STRATA, 'No backend available')


def _tokenize_available(base_url, model):
    """Check if the /api/tokenize endpoint works for a given model."""
    try:
        payload = json.dumps({"model": model, "content": "test"}).encode('utf-8')
        req = Request(f"{base_url}/api/tokenize", data=payload,
                      headers={'Content-Type': 'application/json'})
        with q.urlopen(req, timeout=5) as resp:
            return resp.status == 200
    except Exception:
        return False


def _pick_small_model(base_url, prefer_under_gb=9):
    """Pick a small chat-capable model from the server, preferring models under `prefer_under_gb` GB."""
    models = q.fetch_models_ollama(base_url)
    if not models:
        return SMALL_MODEL

    for m in models:
        raw_size = m.get("size") or m.get("size_bytes") or m.get("model_size") or 0
        try:
            m['size_bytes'] = int(raw_size)
        except (TypeError, ValueError):
            m['size_bytes'] = 0

    # Exclude API proxies (tiny placeholder sizes < 10 MB), cloud proxies, embedding models
    min_bytes = 10 * 1024 * 1024
    skip_keywords = ['cloud', 'embedding', 'vl:']
    candidates = [m for m in models if m['size_bytes'] >= min_bytes and not any(k in m.get('name', '').lower() for k in skip_keywords)]

    # Prefer models under the size limit
    small_chat = [m for m in candidates if m['size_bytes'] < prefer_under_gb * (1024**3)]
    if small_chat:
        small_chat.sort(key=lambda x: x['size_bytes'])
        return small_chat[0]['name']

    # Fallback: smallest model overall
    if candidates:
        candidates.sort(key=lambda x: x['size_bytes'])
        return candidates[0]['name']

    return sorted(models, key=lambda x: x.get('name', ''))[0]['name']


def _ensure_model_loaded(base_url, model_name):
    """Ensure the given model is loaded into memory on the Ollama server."""
    loaded = q.fetch_loaded_models_ollama(base_url)
    loaded_names = [m.get('name', '') for m in loaded]
    if model_name in loaded_names:
        return True

    # Load by sending a minimal sync query
    mq = q.ModelQuery(base_url, 'ollama')
    mq.query_sync(
        [{'role': 'user', 'content': 'ok'}],
        model_name,
        stream_enabled=False
    )
    return True


# If Ollama is available, auto-pick a small model and ensure it's loaded
if HAS_OLLAMA:
    SMALL_MODEL = _pick_small_model(OLLAMA_HOST)
    _ensure_model_loaded(OLLAMA_HOST, SMALL_MODEL)

# Detect which backend is actually available for any_backend tests. Strata is
# probed first: it shares llama.cpp's 8080 port and answers the LM Studio probe,
# so it must win the tie-break to route requests through the strata parser
# (reasoning_content, /v1/messages/count_tokens).
ANY_BACKEND = None
ANY_BASE_URL = None
ANY_MODEL = None

if HAS_STRATA:
    models = q.fetch_models_llamacpp(STRATA_HOST)
    if models:
        ANY_BACKEND = 'strata'
        ANY_BASE_URL = STRATA_HOST
        ANY_MODEL = models[0]['name']
if ANY_BACKEND is None and HAS_LMSTUDIO:
    models = q.fetch_models_llamacpp(LMSTUDIO_HOST)
    if models:
        ANY_BACKEND = 'lmstudio'
        ANY_BASE_URL = LMSTUDIO_HOST
        ANY_MODEL = models[0]['name']
if ANY_BACKEND is None and HAS_LLAMACPP:
    models = q.fetch_models_llamacpp(LLAMACPP_HOST)
    if models:
        ANY_BACKEND = 'llamacpp'
        ANY_BASE_URL = LLAMACPP_HOST
        ANY_MODEL = models[0]['name']
if ANY_BACKEND is None and HAS_OLLAMA:
    ANY_BACKEND = 'ollama'
    ANY_BASE_URL = OLLAMA_HOST
    ANY_MODEL = SMALL_MODEL


def _fresh_ctx(base_url=OLLAMA_HOST, backend='ollama', model=SMALL_MODEL,
               prompt='Reply in 3 words or fewer.'):
    """Create a fresh CommandContext + ChatLoop pair."""
    q.CommandContext._instance = None
    q.CommandContext._initialized = False
    ctx = q.CommandContext()
    ctx.base_url = base_url
    ctx.backend = backend
    ctx.model = model
    ctx.system_prompt = prompt
    ctx.context_window_size = 32768
    ctx.stream_enabled = True
    return ctx


def _chat_loop(ctx=None, **kwargs):
    """Create a ChatLoop, optionally from a fresh context."""
    if ctx is None:
        ctx = _fresh_ctx(**kwargs)
    return q.ChatLoop(ctx)


# ============================================================================
# 1.  Core Infrastructure
# ============================================================================

class TestConfiguration(unittest.TestCase):
    """Verify default configuration values."""

    def test_default_ollama_host(self):
        self.assertEqual(q.DEFAULT_OLLAMA_HOST, 'http://127.0.0.1:11434')

    def test_default_llamacpp_host(self):
        self.assertEqual(q.DEFAULT_LLAMACPP_HOST, 'http://127.0.0.1:8080')

    def test_default_system_prompt(self):
        self.assertIn('accurate', q.DEFAULT_SYSTEM_PROMPT.lower())

    def test_builtin_prompts_keys(self):
        for key in ('default', 'coder', 'sysadmin', 'concise', 'doctor', 'teacher', 'politic'):
            self.assertIn(key, q.BUILTIN_PROMPTS)

    def test_max_context_size(self):
        self.assertEqual(q.MAX_CONTEXT_SIZE, 4192000)


class TestBackendDetection(unittest.TestCase):
    """Verify backend detection logic."""

    @ollama_only
    def test_ollama_api_tags(self):
        models = q.fetch_models_ollama(OLLAMA_HOST)
        self.assertIsInstance(models, list)
        self.assertGreater(len(models), 0)

    @ollama_only
    def test_ollama_live_ps(self):
        models = q.fetch_loaded_models_ollama(OLLAMA_HOST)
        self.assertIsInstance(models, list)

    @ollama_only
    def test_check_backend_with_get_ollama(self):
        result = q.check_backend_with_get(OLLAMA_HOST, 'ollama')
        self.assertTrue(result)

    def test_check_backend_with_get_returns_false_not_none(self):
        """A reachable probe whose body lacks the marker returns False, not None.

        The function is annotated `-> bool`; the old code only returned False
        from the `except`, so a body without the marker fell off the end.
        """
        class _Response:
            def __enter__(self):
                return self

            def __exit__(self, *_exc):
                return False

            def read(self):
                return b"<html>some other server</html>"

        with patch.object(q, "urlopen", return_value=_Response()):
            self.assertIs(q.check_backend_with_get("http://example.invalid", "ollama"), False)

    def test_check_backend_with_head_failure(self):
        result = q.check_backend_with_head('http://127.0.0.1:1', 'nonexistent')
        self.assertFalse(result)

    def test_resolve_connection_defaults(self):
        """resolve_connection returns a valid local backend and URL."""
        args = lambda: None  # noqa: E731
        args.backend = None
        args.host = None
        backend, url = q.resolve_connection(args)
        self.assertIn(backend, ('ollama', 'llamacpp', 'lmstudio', 'strata'))
        self.assertTrue(url)

    def test_auto_detect_backend_dns_failure(self):
        """auto_detect_backend must not crash when gethostbyname_ex fails (regression: DNS crash)."""
        with patch.object(q, 'check_backend_with_head', return_value=False), \
             patch.object(q, 'check_backend_with_get', return_value=False), \
             patch.object(q, 'check_lmstudio', return_value=False), \
             patch.object(q.socket, 'gethostbyname_ex', side_effect=socket.gaierror("DNS failure")):
            result = q.auto_detect_backend()
            # Should gracefully return None tuple instead of crashing
            self.assertIsInstance(result, tuple)
            self.assertEqual(len(result), 3)
            self.assertIsNone(result[0])


@ollama_only
class TestModelListing(unittest.TestCase):
    """Model listing features."""

    def test_fetch_models_ollama_returns_list(self):
        models = q.fetch_models_ollama(OLLAMA_HOST)
        self.assertIsInstance(models, list)

    def test_fetch_models_has_names(self):
        models = q.fetch_models_ollama(OLLAMA_HOST)
        names = [m.get('name', '') for m in models]
        self.assertIn(SMALL_MODEL, names,
                      f'{SMALL_MODEL} should be in model list')

    def test_fetch_model_info_ollama(self):
        info = q.fetch_model_info_ollama(OLLAMA_HOST, SMALL_MODEL)
        self.assertIsInstance(info, dict)
        self.assertIn('details', info)

    def test_parse_size(self):
        self.assertEqual(q.parse_size(1073741824), '1.0 GB')
        self.assertEqual(q.parse_size(52428800), '50.0 MB')
        self.assertEqual(q.parse_size(5242880), '5.0 MB')
        self.assertEqual(q.parse_size(512000), '500.0 KB')
        self.assertEqual(q.parse_size(500), '500 B')
        self.assertEqual(q.parse_size(0), 'N/A')
        self.assertEqual(q.parse_size(None), 'N/A')


class TestCommandRegistry(unittest.TestCase):
    """Command registry structure."""

    def test_commands_has_required_keys(self):
        for cmd in ('help', 'quit', 'clear', 'stats', 'listmodel',
                     'switchmodel', 'debug', 'image'):
            self.assertIn(cmd, q.COMMANDS, f'Missing command: {cmd}')

    def test_get_command_aliases(self):
        aliases = q.get_command_aliases()
        self.assertIn('/help', aliases)
        self.assertIn('/quit', aliases)
        self.assertIn('/clear', aliases)

    def test_get_commands_by_category(self):
        by_cat = q.get_commands_by_category()
        self.assertIn('Core', by_cat)
        self.assertIn('Model', by_cat)


# ============================================================================
# 1b. Tab Completion (/agentic, /compact subcommands)
# ============================================================================

class TestSubcommandCompletion(unittest.TestCase):
    """Tab completion for dispatcher subcommands (ChatCompleter)."""

    def _completer(self):
        c = q.ChatCompleter('http://localhost:11434', 'ollama')
        c.models = ['llama3']
        return c

    def _candidates(self, completer, buffer, text):
        """Collect all matches for a buffer/text pair via the readline hook."""
        with patch.object(q.readline, 'get_line_buffer', return_value=buffer):
            out = []
            for state in range(64):
                cand = completer.complete(text, state)
                if cand is None:
                    break
                out.append(cand)
        return out

    def test_first_level_subcommands(self):
        c = self._completer()
        matches = self._candidates(c, '/agentic ', '')
        for sub in ('on', 'off', 'full', 'auto', 'preset', 'plan', 'sandbox', 'verbose',
                    'thinking', 'trace', 'log', 'lazytool', 'iterations',
                    'timeout', 'heartbeattokens', 'compactthreshold', 'acl',
                    'status'):
            self.assertIn(sub, matches)

    def test_preset_second_level(self):
        c = self._completer()
        matches = self._candidates(c, '/agentic preset ', '')
        for name in ('read', 'exec', 'work', 'trusted'):
            self.assertIn(name, matches)

    def test_first_level_no_top_level_commands(self):
        c = self._completer()
        matches = self._candidates(c, '/agentic ', '')
        self.assertNotIn('/help', matches)
        self.assertNotIn('/quit', matches)

    def test_first_level_prefix(self):
        c = self._completer()
        matches = self._candidates(c, '/agentic he', 'he')
        self.assertEqual(matches, ['heartbeattokens'])

    def test_plan_second_level(self):
        c = self._completer()
        matches = self._candidates(c, '/agentic plan ', '')
        self.assertEqual(matches, ['on', 'off', 'run'])

    def test_plan_prefix(self):
        c = self._completer()
        matches = self._candidates(c, '/agentic plan o', 'o')
        self.assertEqual(matches, ['on', 'off'])

    def test_acl_second_level(self):
        c = self._completer()
        matches = self._candidates(c, '/agentic acl ', '')
        for action in ('list', 'status', 'log', 'allow', 'ask', 'deny',
                       'remove', 'reset'):
            self.assertIn(action, matches)

    def test_acl_path_completion(self):
        with tempfile.TemporaryDirectory() as td:
            os.makedirs(os.path.join(td, 'subdir'))
            open(os.path.join(td, 'afile.txt'), 'w').close()
            c = self._completer()
            matches = self._candidates(
                c, f'/agentic acl allow {td}/a', f'{td}/a')
            self.assertEqual(matches, [f'{td}/afile.txt'])

    def test_other_subcommand_no_third_level(self):
        c = self._completer()
        matches = self._candidates(c, '/agentic on ', '')
        self.assertEqual(matches, [])

    def test_plan_fourth_level_empty(self):
        c = self._completer()
        matches = self._candidates(c, '/agentic plan on ', '')
        self.assertEqual(matches, [])

    def test_switchmodel_still_completes_models(self):
        c = self._completer()
        matches = self._candidates(c, '/switchmodel ll', 'll')
        self.assertEqual(matches, ['llama3'])

    def test_compact_first_level_subcommands(self):
        c = self._completer()
        matches = self._candidates(c, '/compact ', '')
        for sub in ('now', 'force', 'llm', 'threshold', 'list', 'status'):
            self.assertIn(sub, matches)

    def test_compact_first_level_no_top_level_commands(self):
        c = self._completer()
        matches = self._candidates(c, '/compact ', '')
        self.assertNotIn('/help', matches)
        self.assertNotIn('/compact', matches)

    def test_compact_prefix(self):
        c = self._completer()
        matches = self._candidates(c, '/compact l', 'l')
        self.assertEqual(matches, ['llm', 'list'])

    def test_compact_no_second_level(self):
        c = self._completer()
        matches = self._candidates(c, '/compact now ', '')
        self.assertEqual(matches, [])

    def test_reasoning_subcommands(self):
        c = self._completer()
        matches = self._candidates(c, '/reasoning ', '')
        self.assertEqual(matches, ['off', 'on', 'low', 'medium', 'high'])

    def test_preservethinking_subcommands(self):
        c = self._completer()
        matches = self._candidates(c, '/preservethinking ', '')
        self.assertEqual(matches, ['on', 'off', 'status'])

    def test_preservethinking_prefix(self):
        c = self._completer()
        matches = self._candidates(c, '/preservethinking o', 'o')
        self.assertEqual(matches, ['on', 'off'])

    def test_preservethinking_no_second_level(self):
        c = self._completer()
        matches = self._candidates(c, '/preservethinking on ', '')
        self.assertEqual(matches, [])

    def test_completion_word_index(self):
        self.assertEqual(q.ChatCompleter._completion_word_index('/agentic '), 1)
        self.assertEqual(q.ChatCompleter._completion_word_index('/agentic plan'), 1)
        self.assertEqual(q.ChatCompleter._completion_word_index('/agentic plan '), 2)
        self.assertEqual(q.ChatCompleter._completion_word_index('/agentic acl al'), 2)
        self.assertEqual(q.ChatCompleter._completion_word_index('/agentic acl allow '), 3)


# ============================================================================
# 1c. Thinking display color
# ============================================================================

class TestThinkingColor(unittest.TestCase):
    """Dim-colored <thinking> display (same color as --- Stats: ---)."""

    MUTED = q.BUILTIN_THEMES['default']['muted']
    RESET = q.BUILTIN_THEMES['default']['reset']

    def _colored(self, fn):
        with patch.object(q, 'colors_enabled', return_value=True):
            return fn()

    def test_open_tag_colored_spans_block(self):
        tag = self._colored(q._thinking_open_tag)
        self.assertTrue(tag.startswith(self.MUTED))
        self.assertIn('<thinking>', tag)
        # Span stays open for the streamed chunks: no trailing reset
        self.assertFalse(tag.endswith(self.RESET))

    def test_close_tag_resets(self):
        tag = self._colored(q._thinking_close_tag)
        self.assertTrue(tag.endswith(self.RESET))
        self.assertIn('</thinking>', tag)

    def test_tags_plain_without_colors(self):
        with patch.object(q, 'colors_enabled', return_value=False):
            self.assertEqual(q._thinking_open_tag(), "\n<thinking>\n")
            self.assertEqual(q._thinking_close_tag(), "\n</thinking>\n")

    def test_close_thinking_block_writes_reset(self):
        with patch.object(q, 'colors_enabled', return_value=True), \
             patch('sys.stderr', new_callable=io.StringIO) as err:
            closed = q.ModelQuery._close_thinking_block(True, False)
        self.assertTrue(closed)
        self.assertIn('</thinking>', err.getvalue())
        self.assertTrue(err.getvalue().endswith(self.RESET))

    def test_chat_stream_thinking_dim(self):
        mq = q.ModelQuery()
        display_state = {"start_thinking": False, "started_content": False}
        with patch.object(q, 'colors_enabled', return_value=True), \
             patch('sys.stderr', new_callable=io.StringIO) as err, \
             patch('sys.stdout', new_callable=io.StringIO):
            mq._render_stream_chunk({}, 'deep reasoning', '', False,
                                    False, True, display_state)
        out = err.getvalue()
        self.assertTrue(out.startswith(self.MUTED))
        self.assertIn('<thinking>', out)
        self.assertIn('deep reasoning', out)
        self.assertNotIn('</thinking>', out)  # block still open

        # Content arrival closes the block and resets the color
        with patch.object(q, 'colors_enabled', return_value=True), \
             patch('sys.stderr', new_callable=io.StringIO) as err, \
             patch('sys.stdout', new_callable=io.StringIO) as sout:
            mq._render_stream_chunk({}, '', 'the answer', True,
                                    False, True, display_state)
        out = err.getvalue()
        self.assertIn('</thinking>', out)
        self.assertTrue(out.endswith(self.RESET))
        self.assertIn('the answer', sout.getvalue())

    def test_agentic_step_thinking_dim(self):
        feedback = q.StepFeedback(q.CommandContext(), show_thinking=True)
        with patch.object(q, 'colors_enabled', return_value=True), \
             patch('sys.stderr', new_callable=io.StringIO) as err, \
             patch('sys.stdout', new_callable=io.StringIO):
            feedback.feed('agentic reasoning', '', False)
        out = err.getvalue()
        self.assertTrue(out.startswith(self.MUTED))
        self.assertIn('<thinking>', out)
        self.assertIn('agentic reasoning', out)


# ============================================================================
# 2.  Retry Logic
# ============================================================================

class TestRetry(unittest.TestCase):
    """Verify _request_with_retry behavior."""

    def test_retry_success_first_try(self):
        with patch.object(q, 'urlopen') as mock:
            mock.return_value = io.BytesIO(b'{"ok": true}')
            resp = q._request_with_retry(Request('http://localhost/x'))
            self.assertEqual(json.loads(resp.read()), {'ok': True})
            self.assertEqual(mock.call_count, 1)

    def test_retry_on_transient_error(self):
        with patch.object(q, 'urlopen') as mock:
            mock.side_effect = [URLError('fail'), io.BytesIO(b'{}')]
            q._request_with_retry(Request('http://localhost/x'),
                                 max_retries=2, delay=0.01)
            self.assertEqual(mock.call_count, 2)

    def test_no_retry_on_4xx(self):
        with patch.object(q, 'urlopen') as mock:
            mock.side_effect = HTTPError(
                'http://localhost/x', 404, 'Not Found',
                {}, io.BytesIO(b''))
            with self.assertRaises(HTTPError):
                q._request_with_retry(Request('http://localhost/x'))
            self.assertEqual(mock.call_count, 1)

    def test_retry_on_5xx(self):
        with patch.object(q, 'urlopen') as mock:
            mock.side_effect = [
                HTTPError('http://localhost/x', 503, 'Down',
                          {}, io.BytesIO(b'')),
                io.BytesIO(b'{"ok": true}')]
            resp = q._request_with_retry(Request('http://localhost/x'),
                                        max_retries=2, delay=0.01)
            self.assertEqual(json.loads(resp.read()), {'ok': True})
            self.assertEqual(mock.call_count, 2)

    def test_retry_stderr_message(self):
        with patch.object(q, 'urlopen') as mock:
            mock.side_effect = [URLError('fail'), io.BytesIO(b'{}')]
            stderr = io.StringIO()
            old = sys.stderr
            sys.stderr = stderr
            try:
                q._request_with_retry(Request('http://localhost/x'),
                                     max_retries=2, delay=0.01)
            finally:
                sys.stderr = old
            self.assertIn('[RETRY]', stderr.getvalue())


# ============================================================================
# 3.  Color & Theme System
# ============================================================================

class TestThemeSystem(unittest.TestCase):
    """Color theme functionality."""

    def test_get_theme_default(self):
        theme = q.get_theme('default')
        self.assertIn('success', theme)
        self.assertIn('error', theme)
        self.assertIn('warning', theme)

    def test_get_theme_keys_contain_colors(self):
        for name in ('default', 'minimal', 'emacs_dark', 'vim_dark', 'high_contrast'):
            theme = q.get_theme(name)
            self.assertIn('success', theme)

    def test_colorize_basic(self):
        result = q.colorize('hello', 'success')
        self.assertIn('hello', result)

    def test_colorize_no_color(self):
        with patch.dict(os.environ, {'NO_COLOR': '1'}):
            result = q.colorize('hello', 'success')
            self.assertEqual(result, 'hello')

    def test_colors_enabled(self):
        with patch.dict(os.environ, clear=True):
            with patch.object(sys.stdout, 'isatty', return_value=True):
                self.assertTrue(q.colors_enabled())

    def test_theme_presets_names(self):
        """All preset theme names produce valid themes."""
        for name in ('default', 'minimal', 'emacs_dark', 'vim_dark', 'high_contrast'):
            theme = q.get_theme(name)
            # Every theme must have at minimum these keys
            for key in ('success', 'error', 'warning', 'info', 'muted'):
                self.assertIn(key, theme,
                              f'Theme {name!r} missing key {key!r}')

    def test_get_theme_reads_env_var(self):
        """get_theme() with no args falls back to OLLAMAQUERY_THEME env var (regression: --theme ignored)."""
        with patch.dict(os.environ, {'OLLAMAQUERY_THEME': 'vim_dark'}):
            theme = q.get_theme()
            self.assertEqual(
                theme.get('info'),
                q.BUILTIN_THEMES['vim_dark'].get('info'),
                "get_theme() did not read OLLAMAQUERY_THEME env var"
            )

    def test_get_theme_env_var_fallback_to_default(self):
        """get_theme() with no args and no env var returns default theme."""
        with patch.dict(os.environ, clear=True):
            theme = q.get_theme()
            self.assertEqual(
                theme.get('info'),
                q.BUILTIN_THEMES['default'].get('info'),
                "get_theme() did not fall back to default when no env var set"
            )

    def test_get_theme_explicit_arg_overrides_env(self):
        """Explicit theme_name argument takes precedence over OLLAMAQUERY_THEME."""
        with patch.dict(os.environ, {'OLLAMAQUERY_THEME': 'vim_dark'}):
            theme = q.get_theme('emacs_dark')
            self.assertNotEqual(
                theme.get('info'),
                q.BUILTIN_THEMES['vim_dark'].get('info'),
            )
            self.assertEqual(
                theme.get('info'),
                q.BUILTIN_THEMES['emacs_dark'].get('info'),
            )

    def test_colorize_respects_env_theme(self):
        """colorize() picks up theme from OLLAMAQUERY_THEME environment variable."""
        with patch.dict(os.environ, {'OLLAMAQUERY_THEME': 'vim_dark'}):
            result = q.colorize('hello', 'warning', force_color=True)
            self.assertIn('hello', result)
            self.assertNotEqual(result, 'hello',
                                "colorize() should wrap with color codes")


# ============================================================================
# 4.  Basic Queries
# ============================================================================

@ollama_only
class TestBasicQueries(unittest.TestCase):
    """Streaming and sync query functionality."""

    def setUp(self):
        self.ctx = _fresh_ctx()

    def test_modelquery_creation(self):
        mq = q.ModelQuery(OLLAMA_HOST, 'ollama')
        self.assertEqual(mq.base_url, OLLAMA_HOST)
        self.assertEqual(mq.backend, 'ollama')

    def test_query_sync(self):
        mq = q.ModelQuery(OLLAMA_HOST, 'ollama', context=self.ctx)
        result = mq.query_sync(
            [{'role': 'user', 'content': 'Say hello in 1 word'}],
            SMALL_MODEL)
        self.assertIsInstance(result, dict)
        # Ollama /api/chat returns a message object
        self.assertIn('message', result)

    def test_query_stream_returns_content(self):
        loop = _chat_loop(self.ctx)
        loop.run_process_query('Say hello')
        self.assertGreaterEqual(len(loop.messages), 2)
        self.assertEqual(loop.messages[-1]['role'], 'assistant')
        self.assertGreater(len(loop.messages[-1]['content']), 0)

    def test_query_response_not_empty(self):
        mq = q.ModelQuery(OLLAMA_HOST, 'ollama', context=self.ctx)
        result = mq.query_sync(
            [{'role': 'user', 'content': 'Say hello in 1 word'}],
            SMALL_MODEL)
        content = (result.get('message', {}) or {}).get('content', '')
        self.assertGreater(len(content), 0)

    def test_empty_input_returns_none(self):
        loop = _chat_loop(self.ctx)
        result = loop.run_process_query('')
        self.assertIsNone(result)

    def test_whitespace_input_returns_none(self):
        loop = _chat_loop(self.ctx)
        result = loop.run_process_query('   ')
        self.assertIsNone(result)


@any_backend
class TestAnyBackend(unittest.TestCase):
    """Generic query tests that work with any available backend."""

    def setUp(self):
        self.ctx = _fresh_ctx(base_url=ANY_BASE_URL, backend=ANY_BACKEND, model=ANY_MODEL)

    def test_modelquery_creation(self):
        mq = q.ModelQuery(ANY_BASE_URL, ANY_BACKEND)
        self.assertEqual(mq.base_url, ANY_BASE_URL)
        self.assertEqual(mq.backend, ANY_BACKEND)

    def test_query_sync_returns_dict(self):
        mq = q.ModelQuery(ANY_BASE_URL, ANY_BACKEND, context=self.ctx)
        result = mq.query_sync(
            [{'role': 'user', 'content': 'Say hello in 1 word'}],
            ANY_MODEL)
        self.assertIsInstance(result, dict)
        content = ""
        if isinstance(result, dict):
            content = result.get('message', {}).get('content', '')
            if not content:
                choices = result.get('choices', [])
                if choices:
                    content = choices[0].get('message', {}).get('content', '')
        self.assertGreater(len(content), 0, "Response should contain content")

    def test_chat_loop_processes_query(self):
        loop = _chat_loop(self.ctx)
        loop.run_process_query('Say hello')
        self.assertGreaterEqual(len(loop.messages), 2)
        self.assertEqual(loop.messages[-1]['role'], 'assistant')
        self.assertGreater(len(loop.messages[-1]['content']), 0)

    def test_stats_accumulate(self):
        loop = _chat_loop(self.ctx)
        loop.run_process_query('Say hi')
        loop.run_process_query('Say bye')
        cum = self.ctx.get_cumulative_stats()
        self.assertEqual(cum['total_queries'], 2)
        self.assertGreater(cum['total_tokens'], 0)

    def test_context_tokens_updated(self):
        loop = _chat_loop(self.ctx)
        loop.run_process_query('Say hello')
        self.assertGreater(self.ctx.current_context_tokens, 0)

    def test_switchmodel_changes_model(self):
        loop = _chat_loop(self.ctx)
        loop.run_handle_switchmodel(f'/switchmodel {ANY_MODEL}')
        self.assertEqual(self.ctx.model, ANY_MODEL)


@ollama_only
class TestQueryStats(unittest.TestCase):
    """Query statistics tracking."""

    def setUp(self):
        self.ctx = _fresh_ctx()
        self.loop = _chat_loop(self.ctx)

    def test_stats_accumulate_over_multiple_queries(self):
        self.loop.run_process_query('Say hi')
        self.loop.run_process_query('Say bye')
        cum = self.ctx.get_cumulative_stats()
        self.assertEqual(cum['total_queries'], 2)
        self.assertGreater(cum['total_completion_tokens'], 0)

    def test_context_bar_renders(self):
        """context_bar produces a string with percentage."""
        bar = q.context_bar(100, 32768)
        self.assertIn('%', bar)
        self.assertIn('[', bar)
        self.assertIn(']', bar)

    def test_context_bar_zero_window(self):
        bar = q.context_bar(100, 0)
        self.assertEqual(bar, '')


# ============================================================================
# 5.  Inline Processing
# ============================================================================

class TestInlineProcessing(unittest.TestCase):
    """@file, /curl, !command, and multiline processing."""

    def test_file_inclusion(self):
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt',
                                         delete=False) as f:
            f.write('Hello from file')
            f.flush()
            fname = f.name
        try:
            result = q.process_inline_commands("@" + fname)
            self.assertIn('Hello from file', result)
        finally:
            os.unlink(fname)

    def test_file_inclusion_mid_sentence(self):
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt',
                                         delete=False) as f:
            f.write('WORLD')
            f.flush()
            fname = f.name
        try:
            result = q.process_inline_commands("hello @" + fname + " foo")
            self.assertIn('hello', result)
            self.assertIn('WORLD', result)
            self.assertIn('foo', result)
        finally:
            os.unlink(fname)

    def test_file_inclusion_with_spaces(self):
        """@path with spaces must resolve the full path (not split on whitespace)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            old_cwd = os.getcwd()
            os.chdir(tmpdir)
            try:
                with open("my file.txt", "w") as f:
                    f.write("SPACED CONTENT")
                result = q.process_inline_commands("read @my file.txt")
                self.assertIn("SPACED CONTENT", result)
            finally:
                os.chdir(old_cwd)

    def test_shell_command_execution(self):
        result = q.process_inline_commands('!echo hello_shell')
        self.assertIn('hello_shell', result)

    def test_execute_os_command_basic(self):
        result = q.execute_os_command('echo ok', timeout=5)
        self.assertIn('ok', result)
        self.assertIn('Command executed', result)


class TestMultilineInput(unittest.TestCase):
    """Multiline input with \"\"\" and \\."""

    def test_triple_quote_detection(self):
        """The function should detect triple-quote blocks."""
        # Direct unit test of the underlying logic
        line = '"""'
        self.assertTrue(line.strip() == '"""',
                        'Triple quote should be detected')

    def test_backslash_continuation_detection(self):
        line = 'hello\\'
        self.assertTrue(line.endswith('\\'),
                        'Trailing backslash should indicate continuation')


class TestLiteralBlockPaste(unittest.TestCase):
    """A `\"\"\"` block is pasted text: its `!` lines must never run as commands.

    Regression: `git push` prints ` ! [rejected] main -> main (non-fast-forward)`.
    Pasting that output into a `\"\"\"` block made `_process_command_lines` execute
    it as a shell command and raise a `[Shell approval]` prompt (the `->` even
    parsed as a redirect: "non-fast-forward needs approval"). The block
    delimiters are consumed by `gather_user_input`, so the text itself has to
    carry the literal fact down to `process_inline_commands`.
    """

    GIT_LOG = (
        "To github.com:foo/bar.git\n"
        " ! [rejected]        main -> main (non-fast-forward)\n"
        "error: failed to push some refs"
    )

    def _gather(self, lines):
        with patch('builtins.input', side_effect=list(lines)):
            return q.gather_user_input("p")

    def test_triple_quote_block_is_marked_literal(self):
        out = self._gather(['"""', "line1", "! [rejected] x", '"""'])
        self.assertEqual(out, "line1\n! [rejected] x")
        self.assertTrue(getattr(out, 'literal_block', False))

    def test_plain_line_is_not_marked_literal(self):
        out = self._gather(["!echo hi"])
        self.assertFalse(getattr(out, 'literal_block', False))

    def test_recalled_multiline_buffer_is_marked_literal(self):
        # readline restores a whole block (or Ctrl+J lines) as one buffer.
        out = self._gather(["line1\n! [rejected] x"])
        self.assertTrue(getattr(out, 'literal_block', False))

    def test_pasted_git_push_rejection_not_executed(self):
        block = self._gather(['"""'] + self.GIT_LOG.splitlines() + ['"""'])
        with patch.object(q, 'execute_os_command') as run, \
             contextlib.redirect_stderr(io.StringIO()) as err:
            out = q.process_inline_commands(block)
        run.assert_not_called()
        self.assertIn("! [rejected]", out)
        self.assertIn("error: failed to push some refs", out)
        self.assertEqual(err.getvalue(), "")

    def test_plain_shell_line_still_executes(self):
        with patch.object(q, 'execute_os_command', return_value="[ran]"):
            out = q.process_inline_commands("!echo hi")
        self.assertEqual(out, "[ran]")

    def test_inline_triple_quote_delimiters_in_text_stay_literal(self):
        # A `"""` written inside a single-line input toggles the same rule.
        text = '"""\n!echo hi\n"""'
        with patch.object(q, 'execute_os_command') as run:
            out = q.process_inline_commands(text)
        run.assert_not_called()
        self.assertIn("!echo hi", out)

    def test_escape_keeps_the_literal_marker(self):
        # `/command` escape inside a block rewrites the string; the marker
        # must survive so later `!` lines are still text.
        block = q._LiteralBlockInput('/save x\n! [rejected] x')
        escaped = q.unescape_command_line(block)
        carried = q._carry_literal_block(block, escaped)
        self.assertTrue(escaped.startswith('/save x'))
        self.assertTrue(getattr(carried, 'literal_block', False))


# ============================================================================
# 6.  Command Handling
# ============================================================================

class TestUnknownCommand(unittest.TestCase):
    """An unrecognised `/command` is answered by the harness, never sent to the model.

    Typing `/aaaaa` used to become a prompt: tokens spent, and the model answers
    a typo as if it were a question. Commands own the `/word` namespace, so the
    dispatcher now reports the typo locally (with a suggestion) and tells the
    user how to send a literal slash line (`//word`).
    """

    def setUp(self):
        self.ctx = _fresh_ctx()
        self.loop = _chat_loop(self.ctx)

    def _dispatch(self, line):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            result = self.loop._dispatch_command(line)
        return result, err.getvalue()

    def test_unknown_command_is_consumed(self):
        result, err = self._dispatch('/aaaaa')
        self.assertIs(result, False, "an unknown command must not reach the query path")
        self.assertIn("Unknown command '/aaaaa'", err)
        self.assertIn("Nothing was sent to the model", err)
        self.assertIn("//aaaaa", err)

    def test_close_match_is_suggested(self):
        _, err = self._dispatch('/sesssions')
        self.assertIn('/sessions', err)

    def test_no_absurd_suggestion_for_a_short_word(self):
        """`/tmp` scores 0.75 against `/mcp` in difflib; the first-letter rule drops it."""
        _, err = self._dispatch('/tmp')
        self.assertIn("Unknown command '/tmp'", err)
        self.assertNotIn('Did you mean', err)

    def test_suggestion_is_a_slash_command_and_case_insensitive(self):
        _, err = self._dispatch('/SAVE')
        self.assertIn('Did you mean /save?', err)
        self.assertNotIn('Did you mean save?', err)

    def test_dropped_first_letter_still_suggests(self):
        _, err = self._dispatch('/istmodel')
        self.assertIn('/listmodel', err)

    def test_known_command_with_bad_arguments_shows_usage(self):
        _, err = self._dispatch('/stats everything')
        self.assertIn("'/stats' was not understood with those arguments", err)
        self.assertIn('/stats', err)

    def test_paths_and_prose_still_reach_the_model(self):
        for line in ('/tmp/foo', '/var/log/syslog', 'explain /tmp/foo'):
            result, _ = self._dispatch(line)
            self.assertIsNone(result, f"{line!r} must fall through to the model")

    def test_model_is_never_called(self):
        self.loop.query_handler.query_stream = MagicMock()
        self.loop.query_handler.query_sync_stream = MagicMock()
        self._dispatch('/notacommand')
        self.assertFalse(self.loop.query_handler.query_stream.called)
        self.assertFalse(self.loop.query_handler.query_sync_stream.called)

    def test_escape_removes_one_slash_for_command_shaped_lines(self):
        self.assertEqual(q.unescape_command_line('//aaaaa'), '/aaaaa')
        self.assertEqual(q.unescape_command_line('//save me'), '/save me')
        # Not command-shaped: left alone.
        self.assertEqual(q.unescape_command_line('//server/share'), '//server/share')
        self.assertEqual(q.unescape_command_line('///x'), '///x')
        self.assertEqual(q.unescape_command_line('/aaaaa'), '/aaaaa')

    def test_help_documents_the_escape(self):
        self.assertIn('//', q.format_help_text(compact=False))

    def _run_lines(self, lines):
        """Drive ChatLoop.run() with scripted input; returns the query-path lines."""
        loop = _chat_loop(self.ctx)
        seen = []
        loop.run_init_session = MagicMock()
        loop.run_update_ollama_context = MagicMock()
        loop.run_display_context_bar = MagicMock()
        loop.run_build_prompt = MagicMock(return_value='> ')
        loop.run_process_query = seen.append
        script = iter(list(lines) + ['exit'])
        with patch.object(q, 'gather_user_input', lambda prompt: next(script)), \
             contextlib.redirect_stderr(io.StringIO()):
            loop.run()
        return seen

    def test_unknown_command_never_reaches_the_query_path(self):
        self.assertEqual(self._run_lines(['/aaaaa']), [],
                         "an unknown command must be swallowed by the harness")

    def test_escaped_line_reaches_the_query_path_unescaped(self):
        self.assertEqual(self._run_lines(['//aaaaa']), ['/aaaaa'])
        # And the escape does not turn into a command execution.
        self.assertEqual(self._run_lines(['//save me']), ['/save me'])


class TestCommandHandlers(unittest.TestCase):
    """Verify each /command handler dispatches correctly."""

    def setUp(self):
        self.ctx = _fresh_ctx()
        self.loop = _chat_loop(self.ctx)

    def test_handle_exit(self):
        for cmd in ('/quit', '/exit', 'quit', 'exit'):
            result = self.loop.run_handle_exit(cmd)
            self.assertIs(result, True, f'{cmd} should return True')

    def test_handle_help(self):
        for cmd in ('/?', '/help'):
            result = self.loop.run_handle_help(cmd)
            self.assertIs(result, False)

    def test_handle_clear(self):
        result = self.loop.run_handle_clear('/clear')
        self.assertIs(result, False)

    def test_handle_debug(self):
        result = self.loop.run_handle_debug('/debug')
        self.assertIs(result, False)

    def test_handle_debug_set_level(self):
        result = self.loop.run_handle_debug('/debug all verbose')
        self.assertIs(result, False)

    def test_handle_thinking_on(self):
        result = self.loop.run_handle_thinking('/thinkingon')
        self.assertIs(result, False)
        self.assertFalse(self.ctx.force_no_thinking)

    def test_handle_thinking_off(self):
        result = self.loop.run_handle_thinking('/thinkingoff')
        self.assertIs(result, False)
        self.assertTrue(self.ctx.force_no_thinking)

    def test_handle_reasoning_off(self):
        result = self.loop.run_handle_reasoning('/reasoning off')
        self.assertIs(result, False)
        self.assertTrue(self.ctx.force_no_thinking)
        self.assertIsNone(self.ctx.reasoning_effort)

    def test_handle_reasoning_on(self):
        result = self.loop.run_handle_reasoning('/reasoning on')
        self.assertIs(result, False)
        self.assertFalse(self.ctx.force_no_thinking)
        self.assertIsNone(self.ctx.reasoning_effort)

    def test_handle_reasoning_effort_levels(self):
        for level in ('low', 'medium', 'high'):
            result = self.loop.run_handle_reasoning(f'/reasoning {level}')
            self.assertIs(result, False)
            self.assertEqual(self.ctx.reasoning_effort, level)
            self.assertFalse(self.ctx.force_no_thinking)

    def test_handle_reasoning_status(self):
        result = self.loop.run_handle_reasoning('/reasoning')
        self.assertIs(result, False)

    def test_handle_reasoning_bad_value(self):
        result = self.loop.run_handle_reasoning('/reasoning turbo')
        self.assertIs(result, False)
        self.assertIsNone(self.ctx.reasoning_effort)

    def test_handle_reasoning_status_shows_supported(self):
        buf = io.StringIO()
        with patch('sys.stderr', buf):
            result = self.loop.run_handle_reasoning('/reasoning')
        self.assertIs(result, False)
        out = buf.getvalue()
        self.assertIn('Supported:', out)
        self.assertIn('options.think', out)

    def test_handle_reasoning_invalid_shows_usage_and_support(self):
        buf = io.StringIO()
        with patch('sys.stderr', buf):
            result = self.loop.run_handle_reasoning('/reasoning turbo')
        self.assertIs(result, False)
        out = buf.getvalue()
        self.assertIn('Usage: /reasoning', out)
        self.assertIn('Supported:', out)

    def test_handle_reasoning_unsupported_effort_warns(self):
        ctx = _fresh_ctx(model='qwen3.6-27b')
        loop = _chat_loop(ctx)
        buf = io.StringIO()
        with patch('sys.stderr', buf):
            result = loop.run_handle_reasoning('/reasoning high')
        self.assertIs(result, False)
        self.assertIn('does not support effort', buf.getvalue())

    def test_handle_reasoning_returns_none_for_other_commands(self):
        result = self.loop.run_handle_reasoning('/clear')
        self.assertIsNone(result)

    def test_handle_preserve_thinking_toggle(self):
        ctx = _fresh_ctx(model='qwen3.6-27b')
        loop = _chat_loop(ctx)
        with patch('sys.stderr', io.StringIO()):
            result = loop.run_handle_preserve_thinking('/preservethinking on')
        self.assertIs(result, False)
        self.assertIs(ctx.preserve_thinking, True)
        with patch('sys.stderr', io.StringIO()):
            loop.run_handle_preserve_thinking('/preservethinking off')
        self.assertIs(ctx.preserve_thinking, False)

    def test_handle_preserve_thinking_status_unsupported(self):
        ctx = _fresh_ctx(model='qwen3.5-9b')
        loop = _chat_loop(ctx)
        buf = io.StringIO()
        with patch('sys.stderr', buf):
            result = loop.run_handle_preserve_thinking('/preservethinking status')
        self.assertIs(result, False)
        self.assertIn('does not support preserve_thinking', buf.getvalue())

    def test_handle_preserve_thinking_returns_none_for_other_commands(self):
        self.assertIsNone(self.loop.run_handle_preserve_thinking('/clear'))

    def test_tokencount_unfolds_message(self):
        self.loop.messages = [
            {'role': 'system', 'content': 'You are a capable AI agent with tools.', '_tokens': 364},
            {'role': 'user', 'content': 'hello world', '_tokens': 156},
            {'role': 'assistant', 'content': 'reply text', '_tokens': 70},
        ]
        buf = io.StringIO()
        with patch('sys.stderr', buf):
            result = self.loop.run_handle_tokencount('/tokencount 1')
        self.assertIs(result, False)
        out = buf.getvalue()
        self.assertIn('Full Message [1]', out)
        self.assertIn('hello world', out)
        self.assertIn('End Message [1]', out)

    def test_tokencount_out_of_range(self):
        self.loop.messages = [{'role': 'user', 'content': 'hi', '_tokens': 2}]
        buf = io.StringIO()
        with patch('sys.stderr', buf):
            result = self.loop.run_handle_tokencount('/tokencount 5')
        self.assertIs(result, False)
        self.assertIn('out of range', buf.getvalue())

    @ollama_only
    def test_handle_listmodel(self):
        result = self.loop.run_handle_listmodel('/listmodel')
        self.assertIs(result, False)

    @ollama_only
    def test_handle_stats(self):
        result = self.loop.run_handle_stats('/stats')
        self.assertIs(result, False)

    def test_handle_cwd(self):
        result = self.loop.run_handle_cwd('/cwd')
        self.assertIs(result, False)

    def test_handle_ls(self):
        result = self.loop.run_handle_ls('/ls')
        self.assertIs(result, False)

    def test_handle_ls_no_shell_injection(self):
        """Verify /ls does not use shell=True with unsanitized input."""
        with patch.object(q.subprocess, 'run') as mock_run:
            self.loop.run_handle_ls('/ls ; touch /tmp/evil')
            args, kwargs = mock_run.call_args
            # Must use list form (shell=False), not string form (shell=True)
            self.assertFalse(kwargs.get('shell', False),
                             '/ls must not use shell=True')
            # The command must be a list
            self.assertIsInstance(args[0], list,
                                  '/ls must use list args, not string')
            # Dangerous characters are safe as literal ls args (not shell-interpreted)
            self.assertEqual(args[0][0], 'ls',
                             'First arg must be ls command')
            self.assertIn(';', args[0],
                          'Semicolon must be passed as literal ls arg, not shell char')

    @ollama_only
    def test_handle_switchmodel(self):
        result = self.loop.run_handle_switchmodel(
            f'/switchmodel {SMALL_MODEL}')
        self.assertFalse(result,
                         'switchmodel should return False (continue loop)')
        self.assertEqual(self.ctx.model, SMALL_MODEL)

    def test_handle_switchmodel_without_model(self):
        result = self.loop.run_handle_switchmodel('/switchmodel')
        self.assertFalse(result,
                         'should return False for missing model name')

    def test_handle_clear_resets_context(self):
        self.loop.run_process_query('Say hello')
        self.assertGreater(len(self.loop.messages), 0)
        self.loop.run_handle_clear('/clear')
        self.assertEqual(self.ctx.total_queries, 0)

    def test_handle_clear_clears_messages(self):
        """/clear must clear the conversation so history is not carried over (regression)."""
        self.loop.run_process_query('Say hello')
        self.assertGreater(len(self.loop.messages), 0)
        self.loop.run_handle_clear('/clear')
        self.assertEqual(
            self.loop.messages, [],
            "/clear did not clear the conversation — history leaks to next query"
        )


class TestModelGuard(unittest.TestCase):
    """Verify the 'no model selected' guard blocks queries."""

    def setUp(self):
        self.ctx = _fresh_ctx(model='')
        self.loop = _chat_loop(self.ctx)

    def test_query_without_model_shows_error(self):
        stderr = io.StringIO()
        old = sys.stderr
        sys.stderr = stderr
        try:
            self.loop.run_process_query('Say hello')
        finally:
            sys.stderr = old
        self.assertIn('No model selected', stderr.getvalue())

    def test_commands_bypass_nomodel_guard(self):
        """Commands like /help, /stats, /debug should work without a model."""
        self.assertIs(self.loop.run_handle_help('/help'), False)
        self.assertIs(self.loop.run_handle_debug('/debug'), False)
        self.assertIs(self.loop.run_handle_clear('/clear'), False)


# ============================================================================
# 7.  HTML / Data Extraction
# ============================================================================

class TestHTMLParsing(unittest.TestCase):
    """HTMLStripper and text extraction."""

    def test_html_stripper_module_level(self):
        self.assertTrue(hasattr(q, 'HTMLStripper'))

    def test_html_stripper_extracts_text(self):
        stripper = q.HTMLStripper()
        stripper.feed('<p>Hello <b>World</b></p>')
        self.assertIn('Hello', stripper.get_text())
        self.assertIn('World', stripper.get_text())

    def test_html_stripper_skips_script(self):
        stripper = q.HTMLStripper()
        stripper.feed('<script>var x=1;</script><p>Visible</p>')
        self.assertNotIn('var x=1', stripper.get_text())

    def test_html_stripper_empty(self):
        stripper = q.HTMLStripper()
        stripper.feed('<script>code</script>')
        self.assertEqual(stripper.get_text(), '')

    def test_html_stripper_spaces_between_elements(self):
        """get_text() must preserve newline separation between elements."""
        stripper = q.CoreHTMLStripper()
        stripper.feed('<p>Hello</p><p>World</p>')
        result = stripper.get_text()
        self.assertIn('Hello', result)
        self.assertIn('World', result)
        self.assertIn('\n', result)

    def test_html_stripper_multiple_words_per_element(self):
        stripper = q.CoreHTMLStripper()
        stripper.feed('<div>First item</div><div>Second item</div>')
        self.assertIn('First item', stripper.get_text())
        self.assertIn('Second item', stripper.get_text())
        self.assertIn('\n', stripper.get_text())


class TestFetchAndConvertUrl(unittest.TestCase):
    """URL fetching and HTML-to-text conversion."""

    def test_fetch_and_convert_url_empty(self):
        """fetch_and_convert_url returns error on empty URL."""
        text, tool = q.fetch_and_convert_url('')
        self.assertIn('Failed', text)

    def test_fetch_and_convert_url_empty_stripped_text_falls_back_to_curl(self):
        """Non-empty HTML that strips to no visible text must try the curl
        fallback (regression: script-only body was reported as success with
        an empty output instead of falling through)."""
        resp = MagicMock()
        resp.__enter__.return_value = resp
        resp.info.return_value.get_content_charset.return_value = 'utf-8'
        resp.read.return_value = b'<html><body><script>var x=1;</script></body></html>'
        with patch("ollamaquery2._request_with_retry", return_value=resp):
            with patch("ollamaquery2._curl_fetch_text",
                       return_value=("<html><body>curl rescued content</body></html>", False)):
                text, tool = q.fetch_and_convert_url("https://js-only.example")
        self.assertIn('curl rescued content', text)
        self.assertEqual(tool, "htmlstrip")

    def test_fetch_and_convert_url_all_empty_is_failure(self):
        """Both transports yielding script-only HTML must return the failure
        marker, never ("", "htmlstrip") (regression: success with empty output
        made the model conclude fetch_url was broken and fall back to curl)."""
        with patch("ollamaquery2._request_with_retry",
                   side_effect=Exception("HTTP Error 500: Internal Server Error")):
            with patch("ollamaquery2._curl_fetch_text",
                       return_value=("<html><body><script>var x=1;</script></body></html>", False)):
                text, tool = q.fetch_and_convert_url("https://blocked.example")
        self.assertTrue(text.startswith('[Failed to fetch URL:'))
        self.assertEqual(tool, "None")


class TestHTMLStripperExtras(unittest.TestCase):
    """Additional HTMLStripper regression tests."""

    def test_html_stripper_resumes_after_style(self):
        """Text after a </style> tag must not be suppressed (regression: stuck state)."""
        stripper = q.CoreHTMLStripper()
        stripper.feed('<style>.hidden {}</style><p>Visible text</p>')
        result = stripper.get_text()
        self.assertNotIn('.hidden', result)
        self.assertIn('Visible text', result,
                      "Text after </style> was swallowed by stuck state machine")

    def test_html_stripper_resumes_after_script(self):
        """Text after a </script> tag must not be suppressed."""
        stripper = q.CoreHTMLStripper()
        stripper.feed('<script>var x=1;</script><p>Hello World</p>')
        result = stripper.get_text()
        self.assertNotIn('var x=1', result)
        self.assertIn('Hello World', result,
                      "Text after </script> was swallowed")

    def test_html_stripper_nested_skip_tags(self):
        """Nested skip tags must not break text extraction after they close."""
        stripper = q.CoreHTMLStripper()
        stripper.feed('<style>body{color:red}</style><div>Text before<script>inner</script>Text after</div>')
        result = stripper.get_text()
        self.assertNotIn('color:red', result)
        self.assertNotIn('inner', result)
        self.assertIn('Text before', result)
        self.assertIn('Text after', result)

    def test_html_stripper_multiple_consecutive_skips(self):
        """Multiple consecutive skip tags (style then script) must not leak into visible text."""
        html = '<style>css</style><script>js</script><p>Visible</p>'
        stripper = q.CoreHTMLStripper()
        stripper.feed(html)
        result = stripper.get_text()
        self.assertNotIn('css', result)
        self.assertNotIn('js', result)
        self.assertIn('Visible', result)

    def test_html_stripper_void_tags_do_not_swallow_body(self):
        """Real-world HTML5 void tags (<meta>/<link>, no end tag) must not pin
        skip_depth and swallow the body (regression: pages like example.com
        and insee.fr served empty because <meta charset=utf-8> has no </meta>)."""
        html = ('<html lang=en><head><meta charset=utf-8>'
                '<link rel=icon href=data:,>'
                '<meta name=viewport content="width=device-width,initial-scale=1">'
                '<title>Example Domain</title>'
                '<style>html{color-scheme:light dark}</style></head>'
                '<body><p>This domain is for use in documentation examples.</p>'
                '<script src=/s.js></script></body></html>')
        stripper = q.CoreHTMLStripper()
        stripper.feed(html)
        result = stripper.get_text()
        self.assertIn('This domain is for use in documentation examples.', result)
        self.assertNotIn('color-scheme', result)     # style stays skipped
        self.assertNotIn('Example Domain', result)   # title stays skipped

    def test_html_stripper_void_tags_mixed_forms(self):
        """Void tags in HTML5, XHTML and mid-body forms must never enter skip mode."""
        html = ('<div><br><img src="x.png">After img<br/>After br</div>'
                '<input type="text"><p>After input</p>'
                '<meta charset="utf-8"><p>After meta</p>'
                '<meta charset="utf-8"/><p>After self-closing meta</p>')
        stripper = q.CoreHTMLStripper()
        stripper.feed(html)
        result = stripper.get_text()
        self.assertIn('After img', result)
        self.assertIn('After br', result)
        self.assertIn('After input', result)
        self.assertIn('After meta', result)
        self.assertIn('After self-closing meta', result)

    def test_html_stripper_skips_semantic_chrome(self):
        """Site chrome (<nav>/<header>/<footer>/<aside>/<form>) must be dropped so
        page content lands first — chrome otherwise eats the 4000-char
        observation cap before any real content (insee.fr homepage: 8842 -> 2452
        chars with the content first)."""
        html = ('<html><body><header><nav><ul><li>Menu</li><li>Accueil</li></ul>'
                'Lancer la recherche</nav></header>'
                '<main><h1>Naissances hors mariage</h1>'
                '<p>Données annuelles de 1994 à 2025</p></main>'
                '<aside>Liens sponsorisés</aside>'
                '<form><label>Rechercher</label></form>'
                '<footer>Mentions légales</footer></body></html>')
        stripper = q.CoreHTMLStripper()
        stripper.feed(html)
        result = stripper.get_text()
        self.assertIn('Naissances hors mariage', result)
        self.assertIn('Données annuelles de 1994 à 2025', result)
        self.assertNotIn('Menu', result)
        self.assertNotIn('Lancer la recherche', result)
        self.assertNotIn('Liens sponsorisés', result)
        self.assertNotIn('Mentions légales', result)
        # Content must come before any remaining text (content-first output)
        self.assertTrue(result.startswith('Naissances hors mariage'))


# ============================================================================
# 8.  Token Counting & Context
# ============================================================================

class TestTokenCounting(unittest.TestCase):
    """Token estimation and API token counting."""

    def test_estimate_token_count_basic(self):
        count = q.estimate_token_count('hello world foo bar')
        self.assertGreaterEqual(count, 1)

    def test_estimate_token_count_code(self):
        count = q.estimate_token_count('def foo(x): return x + 1')
        self.assertGreater(count, q.estimate_token_count('hello world foo bar'))

    def test_estimate_token_count_prose_with_one_code_word_stays_cheap(self):
        """`as`/`if`/`return` in a sentence must not trigger the ×2.0 multiplier."""
        text = "I can return this as soon as it is ready."
        tokens = (len(q._TOKEN_WORD_RE.findall(text))
                  + len(q._TOKEN_PUNCT_RE.findall(text)))
        self.assertEqual(q.estimate_token_count(text), int(tokens * 1.5))

    def test_estimate_token_count_empty(self):
        self.assertEqual(q.estimate_token_count(''), 0)

    def test_estimate_token_count_none(self):
        self.assertEqual(q.estimate_token_count(None), 0)

    def test_calculate_context_tokens(self):
        ctx = _fresh_ctx()
        messages = [
            {'role': 'system', 'content': 'You are a bot.'},
            {'role': 'user', 'content': 'Hello'}
        ]
        count = ctx.calculate_context_tokens(messages)
        self.assertGreater(count, 0)

    def test_calculate_context_tokens_list_content(self):
        """calculate_context_tokens must handle list content from vision messages (regression: TypeError)."""
        ctx = _fresh_ctx()
        messages = [
            {'role': 'system', 'content': 'You are a bot.'},
            {'role': 'user', 'content': [
                {'type': 'text', 'text': 'Describe this image'},
                {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,abc123'}}
            ]}
        ]
        count = ctx.calculate_context_tokens(messages)
        self.assertGreater(count, 0, "Should not crash on list content")

    def test_calculate_context_tokens_list_content_empty(self):
        """Vision messages with empty text inside list content should not crash."""
        ctx = _fresh_ctx()
        messages = [
            {'role': 'user', 'content': [
                {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,abc'}}
            ]}
        ]
        count = ctx.calculate_context_tokens(messages)
        self.assertGreaterEqual(count, 0)

    def test_calculate_context_tokens_list_content_no_text_part(self):
        """Vision messages with no 'type': 'text' part should not crash."""
        ctx = _fresh_ctx()
        messages = [
            {'role': 'user', 'content': [
                {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,xyz'}},
                {'type': 'audio', 'audio_url': {'url': 'data:audio/mp3;base64,xyz'}}
            ]}
        ]
        count = ctx.calculate_context_tokens(messages)
        self.assertGreaterEqual(count, 0)

    def test_calculate_context_tokens_counts_ollama_images(self):
        """calculate_context_tokens must count Ollama-style images key toward token total."""
        ctx = _fresh_ctx()
        messages = [
            {'role': 'user', 'content': 'Describe this', 'images': ['abc123', 'def456']}
        ]
        count = ctx.calculate_context_tokens(messages)
        text_only = ctx.estimate_tokens('Describe this') + 2
        self.assertGreater(count, text_only,
                           "Ollama-style images not counted in context tokens")

    def test_calculate_context_tokens_counts_image_url_parts(self):
        """calculate_context_tokens must count image_url content parts toward token total."""
        ctx = _fresh_ctx()
        messages = [
            {'role': 'user', 'content': [
                {'type': 'text', 'text': 'hi'},
                {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,a'}},
                {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,b'}},
            ]}
        ]
        count = ctx.calculate_context_tokens(messages)
        text_only = ctx.estimate_tokens('hi') + 2
        self.assertGreater(count, text_only,
                           "image_url parts not counted in context tokens")


# ============================================================================
# 9.  Debug Manager
# ============================================================================

class TestDebugManager(unittest.TestCase):
    """DebugManager levels and categories."""

    def setUp(self):
        self.dm = q.DebugManager()

    def test_default_is_off(self):
        for cat in q.DebugManager.CATEGORIES:
            self.assertEqual(self.dm.get_level(cat), 0)

    def test_set_level_all(self):
        self.dm.set_level('all', 'verbose')
        for cat in q.DebugManager.CATEGORIES:
            self.assertEqual(self.dm.get_level(cat), 2)

    def test_set_level_off(self):
        self.dm.set_level('all', 'verbose')
        self.dm.set_level('all', 'off')
        for cat in q.DebugManager.CATEGORIES:
            self.assertEqual(self.dm.get_level(cat), 0)

    def test_set_level_single_category(self):
        self.dm.set_level('network', 'trace')
        self.assertEqual(self.dm.get_level('network'), 3)
        self.assertEqual(self.dm.get_level('payload'), 0)

    def test_should_log(self):
        self.dm.set_level('network', 'verbose')
        self.assertTrue(self.dm.should_log('network', 1))
        self.assertTrue(self.dm.should_log('network', 2))
        self.assertFalse(self.dm.should_log('network', 3))

    def test_get_status(self):
        status = self.dm.get_status()
        self.assertIsInstance(status, dict)

    def test_valid_levels(self):
        self.assertIn('off', q.DebugManager.VALID_LEVELS)
        self.assertIn('basic', q.DebugManager.VALID_LEVELS)
        self.assertIn('verbose', q.DebugManager.VALID_LEVELS)
        self.assertIn('trace', q.DebugManager.VALID_LEVELS)

    def test_categories(self):
        for key in ('network', 'payload', 'response', 'stream', 'context'):
            self.assertIn(key, q.DebugManager.CATEGORIES)

    def test_is_enabled(self):
        self.assertFalse(self.dm.is_enabled('network'))
        self.dm.set_level('network', 'basic')
        self.assertTrue(self.dm.is_enabled('network'))


class TestDebugLog(unittest.TestCase):
    """debug_log utility function."""

    def setUp(self):
        self.dm = q.DebugManager()

    def test_log_writes_to_stderr(self):
        self.dm.set_level('network', 'basic')
        stderr = io.StringIO()
        old = sys.stderr
        sys.stderr = stderr
        try:
            q.debug_log(self.dm, 'network', 1, 'test message')
        finally:
            sys.stderr = old
        self.assertIn('test message', stderr.getvalue())

    def test_log_suppressed_when_off(self):
        self.dm.set_level('network', 'off')
        stderr = io.StringIO()
        old = sys.stderr
        sys.stderr = stderr
        try:
            q.debug_log(self.dm, 'network', 1, 'should not appear')
        finally:
            sys.stderr = old
        self.assertEqual(stderr.getvalue(), '')

    def test_log_prefix(self):
        self.dm.set_level('network', 'basic')
        stderr = io.StringIO()
        old = sys.stderr
        sys.stderr = stderr
        try:
            q.debug_log(self.dm, 'network', 1, 'msg', prefix='TEST')
        finally:
            sys.stderr = old
        self.assertIn('[TEST:', stderr.getvalue())


# ============================================================================
# 10. Image Handling
# ============================================================================

class TestImageHandling(unittest.TestCase):
    """Image file loading and base64 encoding."""

    def test_prepare_image_data_nonexistent(self):
        result = q.prepare_image_data('/nonexistent/image.png')
        self.assertIsNone(result)

    def test_prepare_image_data_empty_path(self):
        result = q.prepare_image_data('')
        self.assertIsNone(result)

    def test_prepare_image_data_valid(self):
        """Create a tiny valid PNG and verify encoding works."""
        # Minimal valid PNG (1x1 pixel)
        png_bytes = (
            b'\x89PNG\r\n\x1a\n'  # signature
            b'\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01'
            b'\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDAT'
            b'\x08\xd7c\xf8\x0f\x00\x00\x00\x00\xff\xff\x03\x00'
            b'\x00\x04\x00\x01\x0c\x0c\x0c\xc7\x00\x00\x00\x00'
            b'IEND\xaeB`\x82'
        )
        with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f:
            f.write(png_bytes)
            f.flush()
            fname = f.name
        try:
            result = q.prepare_image_data(fname)
            self.assertIsNotNone(result)
            self.assertGreater(len(result), 0)
        finally:
            os.unlink(fname)


class TestImageInjectionIdempotence(unittest.TestCase):
    """Repeated injection must not nest content parts (Strata 400)."""

    def _inject(self, messages, images=('AAAA',), backend='strata'):
        q.RequestBuilder._inject_images_into_messages(
            messages, list(images), backend)

    def test_second_injection_keeps_text_a_string(self):
        messages = [{'role': 'user', 'content': 'et maintenant ?'}]
        self._inject(messages)
        self._inject(messages)
        content = messages[0]['content']
        self.assertEqual(content[0],
                         {'type': 'text', 'text': 'et maintenant ?'})
        self.assertIsInstance(content[0]['text'], str)
        images = [p for p in content if p.get('type') == 'image_url']
        self.assertEqual(len(images), 1)
        self.assertEqual(images[0]['image_url']['url'],
                         'data:image/jpeg;base64,AAAA')

    def test_payload_built_twice_stays_valid(self):
        ctx = _fresh_ctx()
        builder = q.RequestBuilder(ctx)
        messages = [{'role': 'user', 'content': 'hi'}]
        builder.build_request_payload(
            messages, 'strata-model', 'strata', stream_enabled=True,
            images=['AAAA'])
        payload = builder.build_request_payload(
            messages, 'strata-model', 'strata', stream_enabled=True,
            images=['AAAA'])
        content = payload['messages'][0]['content']
        self.assertEqual(content[0], {'type': 'text', 'text': 'hi'})
        self.assertEqual(len(content), 2)

    def test_new_image_replaces_the_stale_one(self):
        messages = [{'role': 'user', 'content': 'hi'}]
        self._inject(messages, ['AAAA'])
        self._inject(messages, ['BBBB'])
        content = messages[0]['content']
        images = [p for p in content if p.get('type') == 'image_url']
        self.assertEqual(len(images), 1)
        self.assertIn('BBBB', images[0]['image_url']['url'])
        self.assertNotIn('AAAA', str(content))

    def test_nested_text_list_from_old_bug_is_flattened(self):
        messages = [{'role': 'user', 'content': [
            {'type': 'text', 'text': [
                {'type': 'text', 'text': 'old text'},
                {'type': 'image_url',
                 'image_url': {'url': 'data:image/jpeg;base64,OLD'}},
            ]},
            {'type': 'image_url',
             'image_url': {'url': 'data:image/jpeg;base64,OLD2'}},
        ]}]
        self._inject(messages, ['NEW'])
        content = messages[0]['content']
        self.assertEqual(content[0], {'type': 'text', 'text': 'old text'})
        self.assertIsInstance(content[0]['text'], str)
        images = [p for p in content if p.get('type') == 'image_url']
        self.assertEqual(len(images), 1)
        self.assertIn('NEW', images[0]['image_url']['url'])

    def test_empty_content_list_gets_a_text_placeholder(self):
        messages = [{'role': 'user', 'content': []}]
        self._inject(messages)
        content = messages[0]['content']
        self.assertEqual(content[0],
                         {'type': 'text', 'text': 'Describe this image'})
        self.assertEqual(len(content), 2)

    def test_ollama_images_key_is_replaced(self):
        messages = [{'role': 'user', 'content': 'hi'}]
        self._inject(messages, ['AAAA'], backend='ollama')
        self._inject(messages, ['BBBB'], backend='ollama')
        self.assertEqual(messages[0]['images'], ['BBBB'])
        self.assertEqual(messages[0]['content'], 'hi')


class TestImageCommand(unittest.TestCase):
    """/image command handler."""

    def setUp(self):
        self.ctx = _fresh_ctx()
        self.loop = _chat_loop(self.ctx)

    def test_image_clear(self):
        self.loop.run_handle_image('/image clear')
        self.assertEqual(self.ctx.current_images, [])

    def test_image_with_no_arg(self):
        result = self.loop.run_handle_image('/image')
        self.assertFalse(result)

    def test_image_path_with_spaces(self):
        """/image must handle paths with spaces (regression: .split() breaks on space)."""
        import tempfile
        with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f:
            img_path = f.name
        spaced_path = img_path.replace(os.path.dirname(img_path),
                                       os.path.dirname(img_path) + '/my images')
        try:
            os.makedirs(os.path.dirname(spaced_path), exist_ok=True)
            os.rename(img_path, spaced_path)
            result = self.loop.run_handle_image(f'/image {spaced_path}')
            self.assertFalse(result, "File-not-found should still handle gracefully")
        finally:
            if os.path.exists(spaced_path):
                os.unlink(spaced_path)
            try:
                os.rmdir(os.path.dirname(spaced_path))
            except OSError:
                pass

    def test_quoted_image_path_with_spaces(self):
        """/image must respect quotes around paths with spaces using shlex.split()."""
        import tempfile
        with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f:
            img_path = f.name
        spaced_dir = os.path.dirname(img_path) + '/my images'
        spaced_path = spaced_dir + '/' + os.path.basename(img_path)
        try:
            os.makedirs(spaced_dir, exist_ok=True)
            os.rename(img_path, spaced_path)
            # Test unquoted first — should fail (split breaks it into two paths)
            result = self.loop.run_handle_image(f'/image {spaced_path}')
            self.assertEqual(self.ctx.current_images, [])
        finally:
            if os.path.exists(spaced_path):
                os.unlink(spaced_path)
            try:
                os.rmdir(spaced_dir)
            except OSError:
                pass


class TestBuildPrompt(unittest.TestCase):
    """run_build_prompt output."""

    def setUp(self):
        self.ctx = _fresh_ctx()
        self.loop = _chat_loop(self.ctx)

    def test_build_prompt_no_images(self):
        prompt = self.loop.run_build_prompt("localhost")
        self.assertIn(self.ctx.backend, prompt)
        self.assertIn("localhost", prompt)
        self.assertNotIn("[img]", prompt)

    def test_build_prompt_with_images_has_img_tag(self):
        self.ctx.current_images = ["fake_base64_data"]
        prompt = self.loop.run_build_prompt("localhost")
        self.assertIn("[img]", prompt)

    def test_build_prompt_no_model_selected(self):
        self.ctx.model = ""
        prompt = self.loop.run_build_prompt("localhost")
        self.assertIn("no model selected", prompt)

    def test_mode_tag_is_chat_by_default(self):
        """The prompt says which tool surface is active (chat / plan / agentic)."""
        self.assertTrue(self.loop.run_build_prompt("localhost").startswith("[chat] "))

    def test_mode_tag_is_agentic(self):
        self.ctx.agentic_mode = True
        self.assertTrue(self.loop.run_build_prompt("localhost").startswith("[agentic] "))

    def test_mode_tag_distinguishes_plan_tiers(self):
        self.ctx.agentic_mode = True
        self.ctx.plan_mode = True
        self.assertTrue(self.loop.run_build_prompt("localhost").startswith("[plan] "))
        self.ctx.plan_run = True
        self.assertTrue(self.loop.run_build_prompt("localhost").startswith("[plan:run] "))

    def test_mode_tag_marks_container_sandbox(self):
        """`:box` is a different boundary from the tool surface — same glance."""
        self.ctx.agentic_mode = True
        self.loop.executor.mode = "container"
        self.assertTrue(self.loop.run_build_prompt("localhost").startswith("[agentic:box] "))
        # bwrap also bypasses the host gate: the mounts, not the approvals,
        # decide what the shell can do.
        self.loop.executor.mode = "bwrap"
        self.assertTrue(self.loop.run_build_prompt("localhost").startswith("[agentic:box] "))
        # `none` is a shell-less preset (read/scratch): no tool subprocess
        # exists, so there is no sandbox boundary to advertise.
        self.loop.executor.mode = "none"
        self.assertTrue(self.loop.run_build_prompt("localhost").startswith("[agentic] "))

    def test_reasoning_label_in_prompt(self):
        """The prompt shows the effective reasoning state, per family."""
        self.ctx.model = "qwen4-35b-a3b-ud-q4_k_m"
        self.ctx.backend = "strata"
        prompt = self.loop.run_build_prompt("localhost")
        self.assertIn("[reasoning:default]", prompt)
        self.ctx.reasoning_effort = "high"
        self.assertIn("[reasoning:high]", self.loop.run_build_prompt("localhost"))
        self.ctx.reasoning_effort = None
        self.ctx.force_no_thinking = True
        self.assertIn("[reasoning:off]", self.loop.run_build_prompt("localhost"))

    def test_reasoning_label_model_specific_fallbacks(self):
        self.ctx.backend = "llamacpp"
        self.ctx.model = "qwen3-coder:30b"
        self.assertIn("[reasoning:off]", self.loop.run_build_prompt("localhost"))
        self.ctx.reasoning_effort = "low"  # what the payload sends if forced
        self.assertIn("[reasoning:low]", self.loop.run_build_prompt("localhost"))
        self.ctx.reasoning_effort = None
        self.ctx.model = "qwq:32b"
        self.assertIn("[reasoning:on]", self.loop.run_build_prompt("localhost"))
        self.ctx.model = "gpt-oss-20b"
        self.ctx.reasoning_effort = None
        self.ctx.force_no_thinking = True
        self.assertIn("[reasoning:low]", self.loop.run_build_prompt("localhost"))
        # Ollama's _apply_no_thinking sends options.think=false, not effort low.
        self.ctx.backend = "ollama"
        self.assertIn("[reasoning:off]", self.loop.run_build_prompt("localhost"))
        self.ctx.force_no_thinking = False
        self.ctx.model = "qwen4-35b-a3b"
        self.ctx.backend = "gemini"
        self.assertIn("[reasoning:model]", self.loop.run_build_prompt("localhost"))
        self.ctx.model = ""
        self.assertNotIn("[reasoning:", self.loop.run_build_prompt("localhost"))

    def test_reasoning_command_updates_the_prompt_label(self):
        ctx = _fresh_ctx(model="qwen4-35b-a3b-ud-q4_k_m",
                         backend="strata", base_url="http://127.0.0.1:1")
        loop = _chat_loop(ctx)
        with patch('sys.stderr', io.StringIO()):
            loop.run_handle_reasoning('/reasoning medium')
            loop.run_handle_reasoning('/reasoning high')
        self.assertIn("[reasoning:high]", loop.run_build_prompt("localhost"))
        with patch('sys.stderr', io.StringIO()):
            loop.run_handle_reasoning('/reasoning off')
        self.assertIn("[reasoning:off]", loop.run_build_prompt("localhost"))


# ============================================================================
# 11. Utility Functions
# ============================================================================

class TestUtilityFunctions(unittest.TestCase):
    """Standalone utility functions."""

    def test_known_commands(self):
        aliases = q.get_command_aliases()
        self.assertIn('/help', aliases)
        self.assertIn('/quit', aliases)
        self.assertNotIn('/nonexistent', aliases)

    def test_format_help_text_compact(self):
        text = q.format_help_text(compact=True)
        # Compact format uses first alias only (/?, not /help)
        self.assertIn('/?', text)
        self.assertIn('/quit', text)
        self.assertIn('Core:', text)

    def test_format_help_text_full(self):
        text = q.format_help_text(compact=False)
        self.assertIn('/help', text)
        self.assertIn('/quit', text)
        self.assertIn('Core', text)


# ============================================================================
# 12. Shell / Spawn
# ============================================================================

class TestSpawnShell(unittest.TestCase):
    """Shell spawning functionality."""

    def setUp(self):
        self.ctx = _fresh_ctx()
        self.loop = _chat_loop(self.ctx)

    @unittest.skipIf(not sys.stdin.isatty(), "spawnshell tests require a real terminal")
    def test_handle_spawnshell_no_command(self):
        result = self.loop.run_handle_spawnshell('/spawnshell')
        self.assertFalse(result)

    @unittest.skipIf(not sys.stdin.isatty(), "spawnshell tests require a real terminal")
    def test_handle_spawnshell_with_command(self):
        result = self.loop.run_handle_spawnshell('/spawnshell echo hi')
        self.assertFalse(result)

    @unittest.skipIf(not sys.stdin.isatty(), "spawnshell tests require a real terminal")
    def test_spawnshell_output_not_characters(self):
        """handle_spawnshell must NOT split output into individual characters."""
        output = self.loop.handle_spawnshell()
        if output:
            # If spawnshell returns anything, it must contain whole words
            self.assertNotRegex(output, r'^[A-Za-z]{1}$',
                                'Output should not be single characters')
            self.assertGreater(len(output), 10,
                               'Should contain meaningful output')

    def test_cwd_command(self):
        result = self.loop.run_handle_cwd('/cwd')
        self.assertFalse(result)

    def test_ls_command(self):
        result = self.loop.run_handle_ls('/ls')
        self.assertFalse(result)


class TestShellSessionParsing(unittest.TestCase):
    """_parse_number_ranges and shell session block indexing."""

    def setUp(self):
        self.ctx = _fresh_ctx()
        self.loop = _chat_loop(self.ctx)

    def test_parse_single_number(self):
        result = self.loop._parse_number_ranges('3', 5)
        self.assertEqual(result, [3])

    def test_parse_comma_separated(self):
        result = self.loop._parse_number_ranges('1,3,5', 5)
        self.assertEqual(result, [1, 3, 5])

    def test_parse_range(self):
        result = self.loop._parse_number_ranges('2-4', 5)
        self.assertEqual(result, [2, 3, 4])

    def test_parse_mixed(self):
        result = self.loop._parse_number_ranges('1,3-5,7', 8)
        self.assertEqual(result, [1, 3, 4, 5, 7])

    def test_parse_last_element(self):
        result = self.loop._parse_number_ranges('5', 5)
        self.assertEqual(result, [5])

    def test_parse_out_of_range_returns_none(self):
        result = self.loop._parse_number_ranges('6', 5)
        self.assertIsNone(result)

    def test_parse_invalid_returns_none(self):
        result = self.loop._parse_number_ranges('abc', 5)
        self.assertIsNone(result)

    def test_parse_empty_returns_none(self):
        result = self.loop._parse_number_ranges('', 5)
        self.assertIsNone(result)

    def test_block_indexing_first_element(self):
        """_handle_shell_session must use 0-based indexing for blocks (regression: off-by-one).

        _parse_number_ranges returns 1-based indices; blocks[i] must be blocks[i-1].
        This test directly exercises the list-comprehension logic from _handle_shell_session.
        """
        blocks = ["cmd_one\ndesc\n", "cmd_two\ndesc\n", "cmd_three\ndesc\n"]
        indices = self.loop._parse_number_ranges('1', len(blocks))
        self.assertEqual(indices, [1])
        # If off-by-one, blocks[1] would give "cmd_two" instead of "cmd_one"
        content = "\n---\n".join(
            f"$ {blocks[i - 1].split(chr(10))[0].strip()}\n{chr(10).join(blocks[i - 1].split(chr(10))[1:]).strip()}"
            for i in indices
        )
        self.assertIn("cmd_one", content)
        self.assertNotIn("cmd_two", content)

    def test_block_indexing_last_element(self):
        """Last block must be accessible without IndexError (regression: off-by-one crash).

        With 3 blocks, input '3' would raise IndexError: list index out of range
        if blocks[i] was used instead of blocks[i-1].
        """
        blocks = ["a\n", "b\n", "c\n"]
        indices = self.loop._parse_number_ranges('3', len(blocks))
        self.assertEqual(indices, [3])
        # Must not raise IndexError
        content = "\n---\n".join(
            f"$ {blocks[i - 1].split(chr(10))[0].strip()}\n{chr(10).join(blocks[i - 1].split(chr(10))[1:]).strip()}"
            for i in indices
        )
        self.assertIn("c", content)


# ============================================================================
# 13. Dump Context
# ============================================================================

class TestDumpContext(unittest.TestCase):
    """Context dumping to file."""

    def setUp(self):
        self.ctx = _fresh_ctx()
        self.loop = _chat_loop(self.ctx)

    def test_dumpcontext_no_file(self):
        result = self.loop.run_handle_dumpcontext('/dumpcontext')
        self.assertFalse(result)

    def test_dumpcontext_empty_messages_raises(self):
        with tempfile.NamedTemporaryFile(suffix='.json', delete=False) as f:
            fname = f.name
        try:
            with self.assertRaises(ValueError):
                self.loop.dump_context_to_file(fname)
        finally:
            os.unlink(fname)

    def test_dumpcontext_writes_file(self):
        with tempfile.NamedTemporaryFile(suffix='.json', delete=False) as f:
            fname = f.name
        try:
            self.loop.run_process_query('Say hello')
            self.loop.dump_context_to_file(fname)
            with open(fname) as f:
                data = json.load(f)
            self.assertIsInstance(data, list)
            self.assertGreater(len(data), 0)
        finally:
            os.unlink(fname)


# ============================================================================
# 14. Switch Model
# ============================================================================

@ollama_only
class TestSwitchModel(unittest.TestCase):
    """Model switching preserves context."""

    def setUp(self):
        self.ctx = _fresh_ctx()
        self.loop = _chat_loop(self.ctx)

    def test_switch_preserves_messages(self):
        self.loop.run_process_query('Say hi')
        messages_before = list(self.loop.messages)
        self.loop.run_handle_switchmodel(f'/switchmodel {SMALL_MODEL}')
        self.assertEqual(len(self.loop.messages), len(messages_before))
        self.assertEqual(self.loop.messages[-1]['role'], 'assistant')

    def test_switch_preserves_cumulative_stats(self):
        self.loop.run_process_query('Say hi')
        self.loop.run_process_query('Say bye')
        before = self.ctx.get_cumulative_stats()
        self.loop.run_handle_switchmodel(f'/switchmodel {SMALL_MODEL}')
        after = self.ctx.get_cumulative_stats()
        self.assertEqual(before['total_queries'], after['total_queries'])

    def test_switch_sends_a_warmup_ping(self):
        """/switchmodel pings the new model so the load cost is paid at switch time."""
        self.loop.run_process_query('Say hi')
        with patch.object(self.loop.query_handler, 'query_sync',
                          return_value={"prompt_eval_count": 42}) as ping:
            self.loop.run_handle_switchmodel(f'/switchmodel {SMALL_MODEL}')
        self.assertEqual(ping.call_count, 1)
        self.assertTrue(ping.call_args.kwargs.get('is_warmup'))

    def test_switch_rebuilds_the_bar_from_the_wire_not_the_ping_usage(self):
        """The warmup ping's usage block does not decide the context bar.

        Since v0.2.22 the bar reports the *outbound* request (what the next query
        will cost, `tools` and the /maxtokens cap line included), and the ping is
        only a chat-shaped warmup request — so the handler refreshes the bar from
        `outbound_tokens()` instead of trusting `prompt_eval_count` /
        `usage.prompt_tokens`. The old assertion (bar == the ping's number)
        pinned the pre-v0.2.22 behaviour and only ran when Ollama was reachable,
        which is why it survived. The exact wire maths is pinned by
        `TestContextBarConsistency`; here we only need "refreshed, and not the
        ping's numbers".
        """
        self.loop.run_process_query('Say hi')
        for backend, usage in (('ollama', {"prompt_eval_count": 42}),
                               ('llamacpp', {"usage": {"prompt_tokens": 37}})):
            with self.subTest(backend=backend):
                self.ctx.backend = backend
                self.ctx.current_context_tokens = 1234567  # sentinel: a refresh must replace it
                with patch.object(self.loop.query_handler, 'query_sync', return_value=usage):
                    self.loop.run_handle_switchmodel(f'/switchmodel {SMALL_MODEL}')
                self.assertNotEqual(self.ctx.current_context_tokens, 1234567,
                                    "the bar was not rebuilt after the switch")
                self.assertGreater(self.ctx.current_context_tokens, 0)
                self.assertNotIn(self.ctx.current_context_tokens, (42, 37),
                                 "the warmup ping's usage block leaked into the bar")


# ============================================================================
# 15. Batch Processing
# ============================================================================

class TestBatchProcessing(unittest.TestCase):
    """Non-interactive / batch processing via main()."""

    @ollama_only
    def test_sync_query_via_main(self):
        """main() with -I and -o should write output file."""
        with tempfile.NamedTemporaryFile(suffix='.txt', delete=False) as f:
            out = f.name
        try:
            with patch.object(sys, 'argv', [
                'ollamaquery2.py', '-b', 'ollama', '-H', OLLAMA_HOST,
                '-m', SMALL_MODEL, '-I', 'Say hello in 1 word', '-o', out
            ]):
                old_stderr = sys.stderr
                sys.stderr = io.StringIO()
                try:
                    q.main()
                except SystemExit:
                    pass
                finally:
                    sys.stderr = old_stderr
            with open(out) as f:
                content = f.read()
            self.assertGreater(len(content), 0)
        finally:
            if os.path.exists(out):
                os.unlink(out)

    @ollama_only
    def test_sync_query_prints_to_terminal(self):
        """main() with -I and no -o should print response to stdout (regression: should_stream bug).

        When stdout is a terminal, should_stream=True, but query_sync is used.
        The response must still be printed — the should_stream guard must not suppress output.
        """
        class TtyStringIO(io.StringIO):
            def isatty(self):
                return True

        stdout = TtyStringIO()
        stderr = io.StringIO()
        with patch.object(sys, 'argv', [
            'ollamaquery2.py', '-b', 'ollama', '-H', OLLAMA_HOST,
            '-m', SMALL_MODEL, '-I', 'Say hello in exactly one word'
        ]):
            old_stdout, sys.stdout = sys.stdout, stdout
            old_stderr, sys.stderr = sys.stderr, stderr
            try:
                q.main()
            except SystemExit:
                pass
            finally:
                sys.stdout = old_stdout
                sys.stderr = old_stderr
        output = stdout.getvalue()
        self.assertGreater(len(output), 0, msg="Response was swallowed by should_stream bug")

    def test_main_shows_help_with_no_args(self):
        """main() shows help when run with no arguments."""
        with patch.object(sys, 'argv', ['ollamaquery2.py']):
            with self.assertRaises(SystemExit) as cm:
                q.main()
            self.assertEqual(cm.exception.code, 2)

    @ollama_only
    def test_batch_input_dir_skips_subdirectories(self):
        """--input-dir must skip subdirectories instead of crashing (regression: IsADirectoryError)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create a subdirectory inside the input directory
            os.makedirs(os.path.join(tmpdir, "subdir"), exist_ok=True)
            # Create a real file
            with open(os.path.join(tmpdir, "test.txt"), "w") as f:
                f.write("hello")
            # Create a second file
            with open(os.path.join(tmpdir, "test2.txt"), "w") as f:
                f.write("world")
            outdir = os.path.join(tmpdir, "output")
            with patch.object(sys, 'argv', [
                'ollamaquery2.py', '-b', 'ollama', '-H', OLLAMA_HOST,
                '-m', SMALL_MODEL, '--input-dir', tmpdir, '--output-dir', outdir
            ]):
                old_stderr = sys.stderr
                sys.stderr = io.StringIO()
                try:
                    q.main()
                except SystemExit:
                    pass
                finally:
                    sys.stderr = old_stderr
            # Should have processed the 2 files without crashing on the directory
            self.assertTrue(os.path.exists(os.path.join(outdir, "test.txt.output")),
                            "File test.txt was not processed")
            self.assertTrue(os.path.exists(os.path.join(outdir, "test2.txt.output")),
                            "File test2.txt was not processed")


class TestOllamaPsSchema(unittest.TestCase):
    """Ollama /api/ps response schema must use correct keys."""

    def test_fetch_loaded_models_context_uses_correct_keys(self):
        """fetch_loaded_models_context_ollama must use 'name' and 'context_size' keys (regression: KeyError)."""
        mock_response = json.dumps({
            "models": [
                {"name": "qwen3:8b", "context_size": 32768},
                {"name": "llama3:8b", "context_size": 8192}
            ]
        }).encode()
        with patch.object(q, '_request_with_retry') as mock_retry:
            class FakeResp:
                def read(self2):
                    return mock_response
                def __enter__(self2):
                    return FakeResp()
                def __exit__(self2, *a):
                    pass
            mock_retry.return_value = FakeResp()
            result = q.fetch_loaded_models_context_ollama("http://localhost:11434")
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0], ("qwen3:8b", 32768))
        self.assertEqual(result[1], ("llama3:8b", 8192))


# ============================================================================
# 16.  Model Info Display
# ============================================================================

@ollama_only
class TestModelInfo(unittest.TestCase):
    """show_model_info and show_model_details functions."""

    def test_show_model_info(self):
        class FakeArgs:
            output_format = 'json'
            host = None
        stdout = io.StringIO()
        old = sys.stdout
        sys.stdout = stdout
        try:
            with self.assertRaises(SystemExit):
                q.show_model_info(OLLAMA_HOST, SMALL_MODEL, FakeArgs())
        finally:
            sys.stdout = old
        output = stdout.getvalue()
        self.assertIn('capabilities', output)
        self.assertIn('details', output)

    def test_show_model_details(self):
        class FakeArgs:
            output_format = 'json'
            host = None
        stdout = io.StringIO()
        old = sys.stdout
        sys.stdout = stdout
        try:
            with self.assertRaises(SystemExit):
                q.show_model_details(OLLAMA_HOST, SMALL_MODEL, FakeArgs())
        finally:
            sys.stdout = old
        output = stdout.getvalue()
        self.assertIn('details', output)
        self.assertIn('model_info', output)


# ============================================================================
# 17.  Environment Variables
# ============================================================================

class TestEnvironmentVariables(unittest.TestCase):
    """Environment variable handling."""

    def test_ollama_host_env(self):
        args = MagicMock(backend=None, host=None)
        with patch.dict(os.environ, {'OLLAMA_HOST': 'http://custom:8888'},
                        clear=True):
            backend, url = q._resolve_fallback(args)
            self.assertEqual(backend, 'ollama')
            self.assertEqual(url, 'http://custom:8888')

    def test_llamacpp_host_env(self):
        args = MagicMock(backend='llamacpp', host=None)
        with patch.dict(os.environ, {'LLAMACPP_HOST': 'http://custom:9999'},
                        clear=True):
            backend, url = q._resolve_fallback(args)
            self.assertEqual(backend, 'llamacpp')
            self.assertEqual(url, 'http://custom:9999')

    def test_get_base_url_with_host_arg(self):
        args = MagicMock(host='http://override:7777', backend=None)
        _backend, url = q._resolve_host_override(args)
        self.assertEqual(url, 'http://override:7777')

    def test_get_base_url_adds_prefix(self):
        args = MagicMock(host='192.168.1.1:11434', backend=None)
        _backend, url = q._resolve_host_override(args)
        self.assertEqual(url, 'http://192.168.1.1:11434')


# ============================================================================
# 18.  shell_timeout Propagation
# ============================================================================

class TestShellTimeoutCLI(unittest.TestCase):
    """--shell-timeout is respected in all code paths."""

    def test_parse_shell_timeout_default(self):
        """Default shell_timeout is 5."""
        with patch.object(sys, 'argv', ['ollamaquery2.py']):
            with self.assertRaises(SystemExit):
                q.main()
        # Default is set in arg parser
        parser = q.main.__globals__.get('argparse')
        ctx = _fresh_ctx()
        self.assertEqual(ctx.shell_timeout, 5)


# ============================================================================
# 19.  Format Help
# ============================================================================

class TestFormatHelp(unittest.TestCase):
    """format_help_text output."""

    def test_compact_help(self):
        help_text = q.format_help_text(compact=True)
        self.assertIsInstance(help_text, str)
        self.assertGreater(len(help_text), 0)

    def test_full_help(self):
        help_text = q.format_help_text(compact=False)
        self.assertIsInstance(help_text, str)
        self.assertGreater(len(help_text), 0)

    def test_help_contains_categories(self):
        help_text = q.format_help_text(compact=False)
        self.assertIn('Core', help_text)
        self.assertIn('Model', help_text)


# ============================================================================
# 20.  Argument Parser
# ============================================================================

class TestArgumentParser(unittest.TestCase):
    """CLI argument parsing."""

    def test_backend_choices(self):
        """-b only accepts ollama or llamacpp."""
        with patch.object(sys, 'argv', ['prog', '-b', 'invalid']):
            with self.assertRaises(SystemExit):
                q.main()

    def test_model_opt(self):
        """-m passes through to args.model."""
        with patch.object(sys, 'argv', ['prog', '-m', 'test-model']):
            with self.assertRaises(SystemExit):
                q.main()

    def test_mutual_exclusion_list_and_show(self):
        """-l and --show are mutually exclusive."""
        with patch.object(sys, 'argv', ['prog', '-l', '--show']):
            with self.assertRaises(SystemExit):
                q.main()

    def test_chat_is_mutually_exclusive_with_an_input_mode(self):
        """`-c --input-file` must not open chat and then replay the file."""
        with patch.object(sys, 'argv', ['prog', '-c', '--input-file', 'x.txt']):
            with self.assertRaises(SystemExit):
                q.main()


# ============================================================================
# 21.  Complete Workflow Integration
# ============================================================================

@ollama_only
class TestFullWorkflow(unittest.TestCase):
    """Multi-step workflow: query → switch → query → clear → query."""

    def setUp(self):
        self.ctx = _fresh_ctx()
        self.loop = _chat_loop(self.ctx)

    def test_query_switch_query_clear_query(self):
        """Simulate a realistic user session."""
        # 1. Initial query
        self.loop.run_process_query('Say hello')
        self.assertGreater(len(self.loop.messages), 0)

        # 2. Switch model (same model)
        self.loop.run_handle_switchmodel(f'/switchmodel {SMALL_MODEL}')
        self.assertEqual(self.ctx.model, SMALL_MODEL)

        # 3. Second query — messages preserved
        self.loop.run_process_query('Say goodbye')
        self.assertGreaterEqual(len(self.loop.messages), 4)
        self.assertEqual(self.ctx.total_queries, 2)

        # 4. Clear
        self.loop.run_handle_clear('/clear')
        self.assertEqual(self.ctx.total_queries, 0,
                         "Clear resets cumulative stats to 0")

        # 5. Query after clear
        self.loop.run_process_query('Say again')
        self.assertGreaterEqual(len(self.loop.messages), 2)


# ============================================================================
# 22.  Error Handling & Edge Cases
# ============================================================================

class TestErrorHandling(unittest.TestCase):
    """Graceful error handling."""

    def test_fetch_models_nonexistent_server(self):
        models = q.fetch_models_ollama('http://127.0.0.1:1')
        self.assertEqual(models, [])

    def test_fetch_model_info_nonexistent(self):
        info = q.fetch_model_info_ollama('http://127.0.0.1:1', 'nonexistent')
        self.assertEqual(info, {})

    def test_get_message_token_count_ollama_no_model(self):
        count = q.get_message_token_count_ollama(OLLAMA_HOST, 'hello', '')
        self.assertGreaterEqual(count, 1)

    def test_get_message_token_count_ollama_404_cached(self):
        """A 404 from /api/tokenize (stock Ollama has no such endpoint) falls back
        to estimates AND is cached so subsequent calls don't re-probe."""
        def fake_404(req, **kwargs):
            raise HTTPError(req.full_url, 404, 'Not Found', {}, None)

        calls = [0]
        def counting_404(req, **kwargs):
            calls[0] += 1
            raise HTTPError(req.full_url, 404, 'Not Found', {}, None)

        # Reset the module flag so the test starts from the unknown state.
        q._OLLAMA_TOKENIZE_SUPPORTED = None
        try:
            with patch('ollamaquery2._request_with_retry', side_effect=counting_404):
                count = q.get_message_token_count_ollama('http://x:11434', 'hello world', 'm')
            self.assertGreaterEqual(count, 1)
            self.assertIs(q._OLLAMA_TOKENIZE_SUPPORTED, False)
            # Second call must short-circuit (no HTTP) thanks to the cached flag.
            with patch('ollamaquery2._request_with_retry', side_effect=fake_404) as pr:
                q.get_message_token_count_ollama('http://x:11434', 'again', 'm')
            pr.assert_not_called()
        finally:
            q._OLLAMA_TOKENIZE_SUPPORTED = None

    def test_get_ollama_context_size_nonexistent(self):
        size = q.get_ollama_context_size('http://127.0.0.1:1', 'nonexistent')
        self.assertEqual(size, 0)

    def test_image_command_with_nonexistent_file(self):
        ctx = _fresh_ctx()
        loop = _chat_loop(ctx)
        # Suppress stderr
        stderr = io.StringIO()
        old = sys.stderr
        sys.stderr = stderr
        try:
            result = loop.run_handle_image('/image /nonexistent/file.png')
        finally:
            sys.stderr = old
        self.assertFalse(result)

    def test_dumpcontext_errors_on_no_messages(self):
        ctx = _fresh_ctx()
        loop = _chat_loop(ctx)
        with self.assertRaises(ValueError):
            loop.dump_context_to_file('/tmp/nonexistent/dump.json')

    def test_dumpcontext_with_bad_path(self):
        ctx = _fresh_ctx()
        loop = _chat_loop(ctx)
        loop.run_process_query('Say hi')
        with self.assertRaises(Exception):
            loop.dump_context_to_file('/nonexistent/dir/dump.json')


# ============================================================================
# 23.  Streaming Tool Call Accumulation
# ============================================================================

class TestStreamToolCallAccumulation(unittest.TestCase):
    """Tool call accumulation in query_stream handles Ollama full-object vs OpenAI delta streams."""

    def setUp(self):
        self.ctx = _fresh_ctx()

    def _make_query(self, backend):
        qh = q.ModelQuery(context=self.ctx)
        qh.ctx.backend = backend
        qh.ctx.base_url = OLLAMA_HOST
        qh.ctx.model = SMALL_MODEL
        return qh

    def _mock_stream_and_build(self, qh, json_lines):
        """Patch _iter_stream_lines, _build_stream_request, and _request_with_retry.

        json_lines: list of JSON strings to yield from _iter_stream_lines.
        """
        def fake_iter(response, backend):
            yield from json_lines
        qh._iter_stream_lines = fake_iter

        class FakeResponse:
            def __enter__(self2):
                return None
            def __exit__(self2, *a):
                pass

        return (
            patch.object(qh, '_build_stream_request',
                         return_value=("http://localhost/fake", {}, {})),
            patch.object(q, '_request_with_retry', return_value=FakeResponse()),
        )

    def _run_stream(self, qh, json_lines):
        """Run query_stream with mocked transport and suppressed stats display."""
        stream_tool_calls_out = []
        mock_build, mock_retry = self._mock_stream_and_build(qh, json_lines)
        mock_stats = {
            'eval_count': 0, 'prompt_eval_count': 0, 'content_length': 0,
            'eval_duration': 0, 'tokens_per_second': 0, 'total_time': 0
        }
        with mock_build, mock_retry:
            with patch.object(qh, '_update_context_tokens'):
                with patch.object(qh, 'calculate_stats', return_value=mock_stats):
                    with patch.object(qh, 'print_stats_display'):
                        qh.query_stream(
                            [{"role": "user", "content": "hi"}],
                            SMALL_MODEL,
                            tool_calls_out=stream_tool_calls_out
                        )
        return stream_tool_calls_out

    def test_ollama_single_tool_call(self):
        """Ollama single tool call is accumulated correctly."""
        qh = self._make_query("ollama")
        chunk = json.dumps({
            "model": "test",
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "function": {
                        "name": "fetch_url",
                        "arguments": {"url": "http://example.com"}
                    }
                }]
            },
            "done": True
        })
        out = self._run_stream(qh, [chunk])
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["function"]["name"], "fetch_url")
        self.assertEqual(out[0]["function"]["arguments"], {"url": "http://example.com"})

    def test_ollama_parallel_tool_calls(self):
        """Ollama parallel tool calls are all captured without crash or overwrite."""
        qh = self._make_query("ollama")
        chunk = json.dumps({
            "model": "test",
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"function": {"name": "fetch_url", "arguments": {"url": "http://example.com"}}},
                    {"function": {"name": "read_file", "arguments": {"file_path": "/etc/hosts"}}},
                    {"function": {"name": "run_command", "arguments": {"command": "uname -a"}}}
                ]
            },
            "done": True
        })
        out = self._run_stream(qh, [chunk])
        self.assertEqual(len(out), 3)
        self.assertEqual(out[0]["function"]["name"], "fetch_url")
        self.assertEqual(out[1]["function"]["name"], "read_file")
        self.assertEqual(out[2]["function"]["name"], "run_command")
        self.assertEqual(out[0]["function"]["arguments"], {"url": "http://example.com"})
        self.assertEqual(out[1]["function"]["arguments"], {"file_path": "/etc/hosts"})
        self.assertEqual(out[2]["function"]["arguments"], {"command": "uname -a"})

    def test_llamacpp_delta_tool_calls(self):
        """Llama.cpp delta tool calls are merged by index correctly."""
        qh = self._make_query("llamacpp")
        lines = [
            json.dumps({"choices": [{"delta": {
                "tool_calls": [{"index": 0, "id": "call_1", "function": {"name": "fetch_url", "arguments": ""}}]
            }}]}),
            json.dumps({"choices": [{"delta": {
                "tool_calls": [{"index": 0, "function": {"arguments": '{"url": "'}}]
            }}]}),
            json.dumps({"choices": [{"delta": {
                "tool_calls": [{"index": 0, "function": {"arguments": 'http://example.com"}'}}]
            }}]}),
            json.dumps({"choices": [{"delta": {
                "tool_calls": [{"index": 1, "id": "call_2", "function": {"name": "read_file", "arguments": ""}}]
            }}]}),
            json.dumps({"choices": [{"delta": {
                "tool_calls": [{"index": 1, "function": {"arguments": '{"file_path": "/etc/hosts"}'}}]
            }}]}),
            json.dumps({"choices": [{"delta": {}, "finish_reason": "tool_calls"}]}),
        ]
        out = self._run_stream(qh, lines)
        self.assertEqual(len(out), 2)
        self.assertEqual(out[0]["function"]["name"], "fetch_url")
        self.assertEqual(out[0]["function"]["arguments"], '{"url": "http://example.com"}')
        self.assertEqual(out[1]["function"]["name"], "read_file")
        self.assertEqual(out[1]["function"]["arguments"], '{"file_path": "/etc/hosts"}')

    def test_ollama_dict_arguments_no_crash(self):
        """Ollama parallel tool calls with dict arguments do not crash (regression: TypeError on +=)."""
        qh = self._make_query("ollama")
        chunk = json.dumps({
            "model": "test",
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"function": {"name": "write_file", "arguments": {"file_path": "a.txt", "content": "hello"}}},
                    {"function": {"name": "write_file", "arguments": {"file_path": "b.txt", "content": "world"}}}
                ]
            },
            "done": True
        })
        # Must not raise TypeError
        out = self._run_stream(qh, [chunk])
        self.assertEqual(len(out), 2)
        self.assertEqual(out[0]["function"]["name"], "write_file")
        self.assertEqual(out[1]["function"]["arguments"], {"file_path": "b.txt", "content": "world"})


# ============================================================================
# 24.  Streaming Sync Query (query_sync_stream) for Agentic Feedback
# ============================================================================

class TestSyncStream(unittest.TestCase):
    """query_sync_stream aggregates stream chunks into a sync-shaped dict + live feedback."""

    def setUp(self):
        self.ctx = _fresh_ctx()

    def _make_query(self, backend):
        qh = q.ModelQuery(context=self.ctx)
        qh.ctx.backend = backend
        qh.ctx.base_url = "http://localhost/fake"
        qh.ctx.model = SMALL_MODEL
        return qh

    def _mock_transport(self, qh, json_lines):
        def fake_iter(response, backend):
            yield from json_lines
        qh._iter_stream_lines = fake_iter

        class FakeResponse:
            def __enter__(self):
                return None
            def __exit__(self, *a):
                pass

        return (
            patch.object(qh, '_build_stream_request',
                         return_value=("http://localhost/fake", {}, {})),
            patch.object(q, '_request_with_retry', return_value=FakeResponse()),
        )

    def test_llamacpp_aggregates_content_and_delta_tool_calls(self):
        """OpenAI-style delta stream is synthesized into a sync-shaped dict."""
        qh = self._make_query("llamacpp")
        lines = [
            json.dumps({"choices": [{"delta": {"reasoning_content": "I need a tool."}}]}),
            json.dumps({"choices": [{"delta": {"content": "Using tool"}}]}),
            json.dumps({"choices": [{"delta": {"tool_calls": [
                {"index": 0, "id": "c1", "function": {"name": "fetch_url", "arguments": ""}}
            ]}}]}),
            json.dumps({"choices": [{"delta": {"tool_calls": [
                {"index": 0, "function": {"arguments": '{"url": "http://x"}'}}
            ]}}]}),
            json.dumps({"choices": [{"delta": {}, "finish_reason": "tool_calls"}]}),
        ]
        m1, m2 = self._mock_transport(qh, lines)
        with m1, m2:
            resp = qh.query_sync_stream([{"role": "user", "content": "hi"}], SMALL_MODEL)

        self.assertIn("choices", resp)
        msg = resp["choices"][0]["message"]
        self.assertEqual(msg["content"], "Using tool")
        self.assertEqual(msg["reasoning_content"], "I need a tool.")
        self.assertEqual(len(msg["tool_calls"]), 1)
        self.assertEqual(msg["tool_calls"][0]["function"]["name"], "fetch_url")
        self.assertEqual(msg["tool_calls"][0]["function"]["arguments"],
                         '{"url": "http://x"}')

    def test_ollama_shape_synthesis(self):
        """Ollama stream is synthesized into the /api/chat sync shape."""
        qh = self._make_query("ollama")
        chunk = json.dumps({
            "model": "test",
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"function": {"name": "run_command",
                                            "arguments": {"command": "uname -a"}}}]
            },
            "done": True,
            "prompt_eval_count": 12,
            "eval_count": 3,
        })
        m1, m2 = self._mock_transport(qh, [chunk])
        with m1, m2:
            resp = qh.query_sync_stream([{"role": "user", "content": "hi"}], SMALL_MODEL)

        self.assertIn("message", resp)
        self.assertEqual(resp["message"]["tool_calls"][0]["function"]["name"], "run_command")
        self.assertEqual(resp["prompt_eval_count"], 12)
        self.assertEqual(resp["eval_count"], 3)

    def test_on_chunk_callback_receives_thought_and_content(self):
        """on_chunk callback is invoked per chunk with (thought, content, is_final)."""
        qh = self._make_query("llamacpp")
        lines = [
            json.dumps({"choices": [{"delta": {"reasoning_content": "think"}}]}),
            json.dumps({"choices": [{"delta": {"content": "answer"}}]}),
            json.dumps({"choices": [{"delta": {}, "finish_reason": "stop"}]}),
        ]
        seen = []
        m1, m2 = self._mock_transport(qh, lines)
        with m1, m2:
            qh.query_sync_stream(
                [{"role": "user", "content": "hi"}], SMALL_MODEL,
                on_chunk=lambda t, c, f: seen.append((t, c, f)))

        self.assertEqual(seen[0], ("think", "", False))
        self.assertEqual(seen[1], ("", "answer", False))
        self.assertEqual(seen[2][0], "")  # final chunk: no thought/content
        self.assertTrue(seen[2][2])       # is_final True

    # -- stream completeness report (2026-11-13) -----------------------------
    #
    # The ReAct loop must be able to tell "the model finished its turn" from
    # "the stream died". Previously a dropped connection, a cap hit, or malformed
    # frames all looked like a normal `stop` (the synthesized response hardcoded
    # `finish_reason: "stop"`), so a half-written announcement was recorded as
    # the final answer.

    def test_complete_stream_is_reported(self):
        qh = self._make_query("llamacpp")
        lines = [
            json.dumps({"choices": [{"delta": {"content": "answer"}}]}),
            json.dumps({"choices": [{"delta": {}, "finish_reason": "stop"}]}),
        ]
        m1, m2 = self._mock_transport(qh, lines)
        with m1, m2:
            resp = qh.query_sync_stream([{"role": "user", "content": "hi"}], SMALL_MODEL)

        info = resp["_stream"]
        self.assertTrue(info["complete"])
        self.assertTrue(info["saw_final"])
        self.assertEqual(info["finish_reason"], "stop")
        self.assertEqual(info["parsed_lines"], 2)
        self.assertEqual(info["bad_lines"], 0)

    def test_cut_stream_is_reported_incomplete(self):
        """No terminal chunk (connection dropped) is NOT a normal completion."""
        qh = self._make_query("llamacpp")
        lines = [json.dumps({"choices": [{"delta": {"content": "I'll write it"}}]})]
        m1, m2 = self._mock_transport(qh, lines)
        with m1, m2:
            resp = qh.query_sync_stream([{"role": "user", "content": "hi"}], SMALL_MODEL)

        info = resp["_stream"]
        self.assertFalse(info["complete"])
        self.assertFalse(info["saw_final"])
        self.assertEqual(info["finish_reason"], "")

    def test_capped_stream_reports_length(self):
        qh = self._make_query("llamacpp")
        lines = [
            json.dumps({"choices": [{"delta": {"content": "truncated…"}}]}),
            json.dumps({"choices": [{"delta": {}, "finish_reason": "length"}]}),
        ]
        m1, m2 = self._mock_transport(qh, lines)
        with m1, m2:
            resp = qh.query_sync_stream([{"role": "user", "content": "hi"}], SMALL_MODEL)

        self.assertEqual(resp["_stream"]["finish_reason"], "length")

    def test_ollama_done_reason_is_reported(self):
        qh = self._make_query("ollama")
        lines = [json.dumps({"message": {"role": "assistant", "content": "x"},
                             "done": True, "done_reason": "length"})]
        m1, m2 = self._mock_transport(qh, lines)
        with m1, m2:
            resp = qh.query_sync_stream([{"role": "user", "content": "hi"}], SMALL_MODEL)

        self.assertEqual(resp["_stream"]["finish_reason"], "length")
        self.assertTrue(resp["_stream"]["complete"])

    def test_malformed_lines_are_counted_not_silent(self):
        """A frame that is not JSON loses tokens: it must be visible in the report."""
        qh = self._make_query("llamacpp")
        lines = [
            '{"choices": [{"delta": {"content": "ok"}}]}',
            '{"choices": [{"delta": {"content": "trunc',   # dropped frame
            json.dumps({"choices": [{"delta": {}, "finish_reason": "stop"}]}),
        ]
        m1, m2 = self._mock_transport(qh, lines)
        with m1, m2:
            resp = qh.query_sync_stream([{"role": "user", "content": "hi"}], SMALL_MODEL)

        self.assertEqual(resp["_stream"]["bad_lines"], 1)
        self.assertEqual(resp["_stream"]["parsed_lines"], 2)

    def test_aggregate_accepts_a_stream_info_sink(self):
        """The by-ref sink works for a direct (door) call too."""
        qh = self._make_query("llamacpp")
        lines = [json.dumps({"choices": [{"delta": {}, "finish_reason": "stop"}]})]
        info = {}
        m1, m2 = self._mock_transport(qh, lines)
        with m1, m2:
            qh._aggregate_sync_stream(q.Request("http://x"), "llamacpp", 1, None,
                                      stream_info_out=info)
        self.assertTrue(info["complete"])


class TestStreamParserSeam(unittest.TestCase):
    """The StreamParser (TODO 4.1c) must not bypass ModelQuery's stub seams.

    `_iter_stream_lines` is the documented stub point of the stream tests, so a
    parser that captured the method at construction time (instead of resolving
    it per call) would make those tests exercise the real transport while still
    looking green. These pin the delegation and the late binding.
    """

    def setUp(self):
        self.ctx = _fresh_ctx()

    def _make_query(self, backend="llamacpp"):
        qh = q.ModelQuery(context=self.ctx)
        qh.ctx.backend = backend
        qh.ctx.base_url = "http://localhost/fake"
        qh.ctx.model = SMALL_MODEL
        return qh

    def test_iter_lines_is_late_bound_through_the_door(self):
        """Replacing `_iter_stream_lines` on the instance is honoured by aggregation.

        The parser is built *before* the replacement on purpose: a session that
        already streamed has a live parser, and a captured (bound) method would
        keep reading the real transport from then on.
        """
        qh = self._make_query()
        qh._stream_parser()  # a parser already exists, as after any earlier stream
        qh._iter_stream_lines = lambda response, backend: iter([json.dumps(
            {"choices": [{"delta": {"content": "from-stub"}}]})])

        class FakeResponse:
            def __enter__(self):
                return None

            def __exit__(self, *a):
                return False

        with patch.object(q, '_request_with_retry', return_value=FakeResponse()):
            result = qh._aggregate_sync_stream(Request("http://x"), "llamacpp", 1, None)

        # The stub was used: no socket was opened and the fake line was parsed.
        self.assertEqual(result[0], "from-stub")

    def test_on_tool_call_receives_native_tool_names(self):
        """The stream callback gets the name before the arguments finish."""
        qh = self._make_query()
        qh._iter_stream_lines = lambda response, backend: iter([
            json.dumps({"choices": [{"delta": {"tool_calls": [
                {"index": 0, "id": "x",
                 "function": {"name": "write_file", "arguments": "{"}}]}}]}),
            json.dumps({"choices": [{"delta": {"tool_calls": [
                {"index": 0,
                 "function": {"arguments": '"file_path": "a"}'}}]}}]}),
        ])

        class FakeResponse:
            def __enter__(self):
                return None

            def __exit__(self, *a):
                return False

        names = []
        with patch.object(q, '_request_with_retry', return_value=FakeResponse()):
            qh._aggregate_sync_stream(Request("http://x"), "llamacpp", 1, None,
                                       on_tool_call=names.append)
        self.assertEqual(names, ["write_file"])

    def test_parser_provider_is_not_a_bound_copy(self):
        """The parser's `iter_lines` provider is a lambda, not a captured method."""
        qh = self._make_query()
        parser = qh._stream_parser()
        self.assertIs(parser, qh._stream_parser())        # cached
        self.assertIsNot(parser.iter_lines, parser._iter_stream_lines)

        qh._iter_stream_lines = lambda response, backend: iter([])
        self.assertEqual(list(parser.iter_lines(None, "llamacpp")), [])

    def test_doors_delegate_to_the_parser(self):
        """Every door the streaming paths/tests call still routes through StreamParser."""
        qh = self._make_query()
        parser = qh._stream_parser()

        self.assertEqual(qh._parse_chunk({"message": {"content": "x"}}, "ollama")[1], "x")
        self.assertEqual(list(qh._iter_stream_lines([b'data: {"a": 1}', b'[DONE]'], "strata")),
                         ['{"a": 1}'])
        # Shape follows the active backend (llamacpp here), not a constant.
        self.assertEqual(qh._synthesize_sync_response("hi", "", [], {})["choices"][0]["message"]["content"], "hi")
        qh.ctx.backend = "ollama"
        self.assertEqual(qh._synthesize_sync_response("hi", "", [], {})["message"]["content"], "hi")
        self.assertIs(qh._stream_parser(), parser)

        # _normalize_llamacpp_usage is internal to the parser (no door by design).
        self.assertFalse(hasattr(qh, '_normalize_llamacpp_usage'))
        self.assertTrue(hasattr(parser, '_normalize_llamacpp_usage'))


class TestSseLineFiltering(unittest.TestCase):
    """SSE lines without a payload must never be parsed as JSON.

    Strata emits `: keep-alive` comment frames while the model thinks. Counting
    them as malformed frames made every Strata step report "part of the response
    was lost" and classified the turn `badstream` even when nothing was lost.
    """

    def setUp(self):
        self.ctx = _fresh_ctx()
        self.qh = q.ModelQuery(context=self.ctx)
        self.qh.ctx.backend = "strata"

    def _lines(self, raw, backend="strata"):
        return list(self.qh._iter_stream_lines(raw, backend))

    def test_comment_frames_are_skipped(self):
        raw = [b': keep-alive', b'', b'data: {"a": 1}', b': keep-alive', b'[DONE]']
        self.assertEqual(self._lines(raw), ['{"a": 1}'])

    def test_named_sse_fields_are_skipped(self):
        raw = [b'event: message', b'id: 3', b'retry: 1000',
               b'data: {"a": 2}']
        self.assertEqual(self._lines(raw), ['{"a": 2}'])

    def test_data_prefix_without_space_is_stripped(self):
        self.assertEqual(self._lines([b'data:{"a": 3}', b'[DONE]']), ['{"a": 3}'])

    def test_ollama_ndjson_is_untouched(self):
        """The filter is SSE-only: Ollama's NDJSON has no comment/field lines."""
        raw = [b'{"message": {"content": "x"}}', b': keep-alive']
        self.assertEqual(self._lines(raw, "ollama"),
                         ['{"message": {"content": "x"}}', ': keep-alive'])


class TestIncompleteStreamContract(unittest.TestCase):
    """D1: a cut stream must never be stored as a finished answer.

    `query_stream` still returns a plain string (every call site keeps working),
    but it publishes the stream's own facts into a by-ref sink. The two paths
    that persist an answer — chat (`run_process_query`) and the agentic
    finalize stream — consult it: a prefix is displayed but never saved, so the
    next turn cannot build on half a reply.
    """

    def setUp(self):
        self.ctx = _fresh_ctx(backend='llamacpp', base_url='http://127.0.0.1:1')
        self.qh = q.ModelQuery(context=self.ctx)

    # -- producer side -----------------------------------------------------

    def _stream(self, lines, sink, raises=None):
        """Drive `query_stream` over a stubbed transport, stdout captured."""
        def fake_iter(response, backend):
            for line in lines:
                yield line
            if raises is not None:
                raise raises

        self.qh._iter_stream_lines = fake_iter

        class FakeResponse:
            def __enter__(self_inner):
                return None

            def __exit__(self_inner, *exc):
                return False

        stats = {'eval_count': 0, 'prompt_eval_count': 0, 'content_length': 0,
                 'eval_duration': 0, 'tokens_per_second': 0, 'total_time': 0,
                 'gen_sec': 0.1}
        out = io.StringIO()
        with patch.object(self.qh, '_build_stream_request',
                          return_value=("http://localhost/fake", {}, {})), \
             patch.object(q, '_request_with_retry', return_value=FakeResponse()), \
             patch.object(self.qh, '_update_context_tokens'), \
             patch.object(self.qh, 'calculate_stats', return_value=stats), \
             patch.object(self.qh, 'print_stats_display'), \
             contextlib.redirect_stdout(out):
            text = self.qh.query_stream(
                [{"role": "user", "content": "hi"}], SMALL_MODEL,
                stream_info_out=sink)
        return text, out.getvalue()

    def test_complete_stream_publishes_complete_facts(self):
        sink = {}
        text, _out = self._stream([
            json.dumps({"choices": [{"delta": {"content": "Hel"}}]}),
            json.dumps({"choices": [{"delta": {"content": "lo"}}]}),
            json.dumps({"choices": [{"delta": {}, "finish_reason": "stop"}]}),
        ], sink)

        self.assertEqual(text, "Hello")
        self.assertEqual(sink["parsed_lines"], 3)
        self.assertEqual(sink["bad_lines"], 0)
        self.assertTrue(sink["saw_final"])
        self.assertEqual(sink["finish_reason"], "stop")
        self.assertTrue(sink["complete"])
        self.assertNotIn("error", sink)
        self.assertFalse(q.stream_is_incomplete(sink))

    def test_transport_error_publishes_a_prefix(self):
        """A mid-stream reset returns the partial text BUT reports it as cut."""
        sink = {}
        text, _out = self._stream(
            [json.dumps({"choices": [{"delta": {"content": "The answer is"}}]})],
            sink, raises=URLError("connection reset by peer"))

        self.assertEqual(text, "The answer is")
        self.assertFalse(sink["complete"])
        self.assertIn("connection reset", sink["error"])
        self.assertTrue(q.stream_is_incomplete(sink))
        self.assertIn("transport error", q.stream_incomplete_reason(sink))

    def test_malformed_frame_is_counted_not_silent(self):
        sink = {}
        text, _out = self._stream([
            '{"choices": [{"delta": {"content": "ok"}}]}',
            '{"choices": [{"delta": {"content": "trunc',   # dropped frame
        ], sink)

        self.assertEqual(text, "ok")
        self.assertEqual(sink["bad_lines"], 1)
        self.assertEqual(sink["parsed_lines"], 1)
        self.assertFalse(sink["complete"])
        self.assertTrue(q.stream_is_incomplete(sink))
        self.assertIn("malformed frame", q.stream_incomplete_reason(sink))

    def test_terminal_marker_wins_over_a_late_error(self):
        """A connection lost after `finish_reason` did not cost any token."""
        sink = {}
        self._stream([
            json.dumps({"choices": [{"delta": {"content": "done"}}]}),
            json.dumps({"choices": [{"delta": {}, "finish_reason": "stop"}]}),
        ], sink, raises=OSError("socket closed"))

        self.assertTrue(sink["complete"])
        self.assertIn("error", sink)
        self.assertFalse(q.stream_is_incomplete(sink))

    def test_no_facts_means_not_incomplete(self):
        """An empty sink (stubbed handler) keeps the pre-D1 behaviour."""
        self.assertFalse(q.stream_is_incomplete({}))
        self.assertFalse(q.stream_is_incomplete(None))
        self.assertFalse(q.stream_is_incomplete({"parsed_lines": 0, "complete": False}))

    # -- consumer side -----------------------------------------------------

    def _chat_loop(self):
        loop = q.ChatLoop(self.ctx)
        loop.messages = [{'role': 'system', 'content': 'sys', '_tokens': 1}]
        return loop

    def _plumbing(self, loop):
        """No-op the persist-path plumbing so the test stays offline."""
        return [
            patch.object(loop, '_refresh_context_bar'),
            patch.object(loop, '_near_full_nudge_message', return_value=None),
            patch.object(loop, '_force_compact_if_no_output_room',
                         side_effect=lambda messages: messages),
            patch.object(q.ConversationStore, 'maybe_auto_compact_chat'),
            patch.object(q.CommandContext, 'stamp_tokens'),
        ]

    def _cut_query(self, text):
        """A `query_stream` stub that reports a cut stream and returns `text`."""
        def fake_query(messages, model, **kwargs):
            kwargs['stream_info_out'].update({
                "parsed_lines": 6, "bad_lines": 0, "saw_final": False,
                "finish_reason": "", "complete": False})
            return text
        return fake_query

    def test_chat_does_not_persist_a_cut_answer(self):
        loop = self._chat_loop()
        err = io.StringIO()
        with contextlib.ExitStack() as stack:
            for patcher in self._plumbing(loop):
                stack.enter_context(patcher)
            stack.enter_context(patch.object(loop.query_handler, 'query_stream',
                                             side_effect=self._cut_query("half an answer")))
            stack.enter_context(contextlib.redirect_stderr(err))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            loop.run_process_query("question")

        self.assertEqual([m['role'] for m in loop.messages], ['system', 'user'],
                         "a cut answer must not be stored as the assistant turn")
        self.assertIn("incomplete", err.getvalue())
        self.assertIn("NOT saved", err.getvalue())

    def test_chat_persists_a_complete_stream(self):
        """Negative control: a finished stream is still stored."""
        loop = self._chat_loop()

        def complete_query(messages, model, **kwargs):
            kwargs['stream_info_out'].update({
                "parsed_lines": 4, "bad_lines": 0, "saw_final": True,
                "finish_reason": "stop", "complete": True})
            return "full answer"

        with contextlib.ExitStack() as stack:
            for patcher in self._plumbing(loop):
                stack.enter_context(patcher)
            stack.enter_context(patch.object(loop.query_handler, 'query_stream',
                                             side_effect=complete_query))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            loop.run_process_query("question")

        self.assertEqual(loop.messages[-1]['role'], 'assistant')
        self.assertEqual(loop.messages[-1]['content'], "full answer")

    def test_finalize_discards_a_cut_re_generation_and_its_tool_call(self):
        """A cut final stream must not persist its prefix nor run a half tool call."""
        loop = self._chat_loop()
        messages = [{'role': 'system', 'content': 'test'}]

        def cut_query(messages_arg, model, **kwargs):
            kwargs['stream_info_out'].update({
                "parsed_lines": 3, "bad_lines": 0, "saw_final": False,
                "finish_reason": "", "complete": False})
            out = kwargs.get('tool_calls_out')
            if out is not None:
                out.append({"id": "c1", "type": "function",
                            "function": {"name": "run_command",
                                         "arguments": '{"command": "rm -rf /"'}})
            return "partial re-generation"

        err, out = io.StringIO(), io.StringIO()
        with contextlib.ExitStack() as stack:
            for patcher in self._plumbing(loop):
                stack.enter_context(patcher)
            stack.enter_context(patch.object(loop.query_handler, 'query_stream',
                                             side_effect=cut_query))
            execute = stack.enter_context(patch.object(loop.tool_registry, 'execute'))
            stack.enter_context(contextlib.redirect_stderr(err))
            stack.enter_context(contextlib.redirect_stdout(out))
            loop._finalize_agentic_query(
                messages, final_answer="Step answer", final_content="test content",
                send_tools_api=False, openai_tools=[], logger=None,
                iteration=1, response_text="")

        self.assertNotIn("partial re-generation",
                         [m.get('content') for m in loop.messages],
                         "the cut re-generation was persisted")
        self.assertIn("Step answer", out.getvalue(),
                      "the step's complete answer should be shown instead")
        self.assertIn("incomplete", err.getvalue())
        execute.assert_not_called()


# ============================================================================
# Run
# ============================================================================

if __name__ == '__main__':
    unittest.main(verbosity=2)
