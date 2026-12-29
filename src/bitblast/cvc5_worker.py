"""Parallel cvc5 incremental worker implementing Conflict-Directed Bit-Level Relaxation."""

from dataclasses import dataclass
import ctypes
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import threading
import time

import numpy as np

from .encoding import build_bit_assumptions, parse_cvc5_model, sanitize_smt2

_LIT_RE = re.compile(r"__a_\d+_\d+")
_PR_SET_PDEATHSIG = 1
_LIBC_PRCTL = None
if sys.platform.startswith("linux"):
    try:
        _LIBC_PRCTL = ctypes.CDLL("libc.so.6").prctl
    except OSError:
        _LIBC_PRCTL = None


def _set_pdeathsig():
    if _LIBC_PRCTL is not None:
        _LIBC_PRCTL(_PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0)


@dataclass
class BitBlastResult:
    status: str  # "sat", "unsat", "unknown"
    assignment: np.ndarray | None = None
    elapsed: float = 0.0
    iterations: int = 0
    reason: str = ""


def resolve_cvc5_binary(explicit_path: str | None = None) -> str | None:
    """Resolve cvc5 binary: explicit path -> third-party/cvc5/build/bin/cvc5 -> PATH."""
    if explicit_path:
        return explicit_path if os.path.isfile(explicit_path) and os.access(explicit_path, os.X_OK) else None
    repo_root = Path(__file__).resolve().parents[2]
    local_bin = repo_root / "third-party" / "cvc5" / "build" / "bin" / "cvc5"
    if local_bin.is_file() and os.access(local_bin, os.X_OK):
        return str(local_bin)
    return shutil.which("cvc5")


class Cvc5RelaxWorker:
    """Runs incremental cvc5 Conflict-Directed Bit-Level Relaxation in a background thread."""

    def __init__(
        self,
        smt_text: str,
        orig_vars,
        symbol_table,
        defined_indices=(),
        anchors=None,
        verify_fn=None,
        stop_flag=None,
        cvc5_bin: str | None = None,
        granularity: str = "bands",
        max_iters: int = 6,
        per_call_ms: int = 2500,
        unrestr_inc_ms: int = 3000,
        timeout: float = 0.0,
        show_result: bool = False,
    ):
        self.smt_text = smt_text
        self.orig_vars = orig_vars
        self.symbol_table = symbol_table
        self.defined_indices = tuple(defined_indices)
        self.anchors = dict(anchors) if anchors else {}
        self.verify_fn = verify_fn
        self.stop_flag = stop_flag
        self.cvc5_bin = cvc5_bin or resolve_cvc5_binary()
        self.granularity = granularity
        self.max_iters = max_iters
        self.per_call_ms = per_call_ms
        self.unrestr_inc_ms = unrestr_inc_ms
        self.timeout = timeout  # 0.0 => unlimited (external harness enforces global timeout)
        self.show_result = show_result

        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None
        self._cancelled = threading.Event()
        self.done = threading.Event()
        self.result: BitBlastResult | None = None

    def start(self, x_hat=None) -> bool:
        """Start Worker 2 once (idempotent). Returns True if newly launched."""
        if not self.cvc5_bin:
            return False
        with self._lock:
            if self._thread is not None or self._cancelled.is_set():
                return False
            seed = None if x_hat is None else np.array(x_hat, dtype=np.float64, copy=True)
            self._thread = threading.Thread(target=self._run, args=(seed,), daemon=True)
            self._thread.start()
            return True

    def stop(self) -> None:
        """Cancel Worker 2 and reap any active cvc5 child process."""
        self._cancelled.set()
        self._kill_proc()
        t = self._thread
        if t is not None and t is not threading.current_thread():
            t.join(timeout=2.0)

    def wait(self, timeout: float | None = None) -> BitBlastResult:
        """Wait for Worker 2 to finish (timeout <= 0 or None means unlimited)."""
        t = self._thread
        if t is not None:
            wait_sec = None if (timeout is None or timeout <= 0) else timeout
            t.join(timeout=wait_sec)
            if t.is_alive():
                self.stop()
        return self.result or BitBlastResult("unknown", reason="no_result")

    def _spawn(self, cmd: list[str]) -> subprocess.Popen | None:
        with self._lock:
            if self._cancelled.is_set():
                return None
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
                preexec_fn=_set_pdeathsig if _LIBC_PRCTL is not None else None,
            )
            self._proc = proc
            return proc

    def _kill_proc(self) -> None:
        with self._lock:
            proc = self._proc
            self._proc = None
        if proc is None:
            return
        try:
            if proc.poll() is None:
                proc.kill()
        except OSError:
            pass
        try:
            proc.wait(timeout=1.0)
        except Exception:
            pass
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass

    @staticmethod
    def _send(proc: subprocess.Popen, cmd: str) -> bool:
        try:
            proc.stdin.write(cmd + "\n")
            proc.stdin.flush()
            return True
        except OSError:
            return False

    @staticmethod
    def _read_line(proc: subprocess.Popen) -> str:
        while True:
            ln = proc.stdout.readline()
            if not ln:
                return ""
            s = ln.strip()
            if s:
                return s

    @staticmethod
    def _read_sexpr(proc: subprocess.Popen) -> str:
        buf = []
        depth = 0
        started = False
        in_str = False
        in_quote = False
        while True:
            ch = proc.stdout.read(1)
            if not ch:
                break
            if not started and ch.isspace():
                continue
            buf.append(ch)
            if in_str:
                if ch == '"':
                    in_str = False
            elif in_quote:
                if ch == "|":
                    in_quote = False
            elif ch == '"':
                in_str = True
            elif ch == "|":
                in_quote = True
            elif ch == "(":
                depth += 1
                started = True
            elif ch == ")":
                depth -= 1
                if started and depth == 0:
                    break
            elif not started and ch == "\n":
                break
        return "".join(buf).strip()

    def _remaining_ms(self, deadline: float | None) -> int | None:
        if deadline is None:
            return None
        return max(1, int((deadline - time.monotonic()) * 1000))

    def _extract_and_verify(self, proc: subprocess.Popen) -> np.ndarray | None:
        if not self._send(proc, "(get-model)"):
            return None
        model_sexpr = self._read_sexpr(proc)
        if not model_sexpr or model_sexpr.startswith("(error"):
            return None
        try:
            assignment = parse_cvc5_model(model_sexpr, self.orig_vars, self.symbol_table)
        except Exception:
            return None
        if self.verify_fn is not None and self.verify_fn(assignment) != 0.0:
            return None
        return assignment

    def _publish(self, res: BitBlastResult) -> None:
        self.result = res
        self.done.set()
        if res.status in ("sat", "unsat") and self.stop_flag is not None:
            self.stop_flag[0] = 1
        if self.show_result:
            print(f"[stagesat][cvc5] {res.status} ({res.reason}) in {res.elapsed:.3f}s ({res.iterations} iters)")

    def _run_guided_incremental(self, x_hat, t0: float, deadline: float | None) -> BitBlastResult | None:
        setup_lines, lit_meta, var_lits = build_bit_assumptions(
            x_hat,
            self.orig_vars,
            self.symbol_table,
            defined_indices=self.defined_indices,
            anchors=self.anchors,
            granularity=self.granularity,
        )
        if not lit_meta:
            return None

        proc = self._spawn([
            self.cvc5_bin,
            "--incremental",
            "--produce-models",
            "--produce-unsat-assumptions",
            "--lang=smt2",
        ])
        if proc is None:
            return None

        iterations = 0
        try:
            base_smt = sanitize_smt2(self.smt_text, logic="QF_BVFP")
            if not self._send(proc, base_smt + "\n" + "\n".join(setup_lines)):
                return None

            active = set(lit_meta.keys())
            var_conflicts: dict[int, int] = {}

            for _ in range(self.max_iters):
                if self._cancelled.is_set():
                    return BitBlastResult("unknown", elapsed=time.monotonic() - t0, iterations=iterations, reason="cancelled")
                rem = self._remaining_ms(deadline)
                if rem is not None and rem <= 1:
                    return BitBlastResult("unknown", elapsed=time.monotonic() - t0, iterations=iterations, reason="timeout")
                step_ms = self.per_call_ms if rem is None else min(self.per_call_ms, rem)
                if not self._send(proc, f"(set-option :tlimit-per {step_ms})\n(check-sat-assuming ({' '.join(sorted(active))}))"):
                    return None
                iterations += 1
                ans = self._read_line(proc)

                if ans == "sat":
                    model = self._extract_and_verify(proc)
                    if model is not None:
                        return BitBlastResult("sat", model, time.monotonic() - t0, iterations, "guided_sat")
                    break
                if ans == "unsat":
                    if not active:
                        return BitBlastResult("unsat", None, time.monotonic() - t0, iterations, "unrestricted_inc_unsat")
                    if not self._send(proc, "(get-unsat-assumptions)"):
                        return None
                    core_str = self._read_sexpr(proc)
                    if re.sub(r"\s+", "", core_str) == "()":
                        return BitBlastResult("unsat", None, time.monotonic() - t0, iterations, "empty_core_unsat")
                    if not core_str or core_str.startswith("(error") or not core_str.startswith("("):
                        break
                    core = _LIT_RE.findall(core_str)
                    if not core:
                        break
                    # Conflict-directed relaxation: drop lowest-confidence conflicting band(s)
                    # per variable (prefix-monotone), escalating on repeated variable conflicts.
                    by_var: dict[int, list[int]] = {}
                    for lit in core:
                        if lit in lit_meta:
                            vidx, rank = lit_meta[lit]
                            by_var.setdefault(vidx, []).append(rank)
                    if not by_var:
                        active.clear()
                        break
                    for vidx, ranks in by_var.items():
                        cnt = var_conflicts.get(vidx, 0) + 1
                        var_conflicts[vidx] = cnt
                        drop_from = max(ranks) if cnt == 1 else max(0, min(ranks) - (cnt - 1))
                        for lit in var_lits[vidx]:
                            if lit_meta[lit][1] >= drop_from:
                                active.discard(lit)
                    if not active:
                        break
                else:
                    # Per-call timeout ("unknown") or solver error -> escalate to unrestricted
                    break

            if self._cancelled.is_set():
                return BitBlastResult("unknown", elapsed=time.monotonic() - t0, iterations=iterations, reason="cancelled")
            # Harvest learned clauses briefly with empty assumptions before clean QF_FP fallback.
            rem = self._remaining_ms(deadline)
            if rem is None or rem > 10:
                harv_ms = self.unrestr_inc_ms if rem is None else min(self.unrestr_inc_ms, rem)
                if self._send(proc, f"(set-option :tlimit-per {harv_ms})\n(check-sat-assuming ())"):
                    iterations += 1
                    ans = self._read_line(proc)
                    if ans == "sat":
                        model = self._extract_and_verify(proc)
                        if model is not None:
                            return BitBlastResult("sat", model, time.monotonic() - t0, iterations, "unrestricted_inc_sat")
                    elif ans == "unsat":
                        return BitBlastResult("unsat", None, time.monotonic() - t0, iterations, "unrestricted_inc_unsat")
                    elif self._cancelled.is_set():
                        return BitBlastResult("unknown", elapsed=time.monotonic() - t0, iterations=iterations, reason="cancelled")
        finally:
            self._kill_proc()
        if self._cancelled.is_set():
            return BitBlastResult("unknown", elapsed=time.monotonic() - t0, iterations=iterations, reason="cancelled")
        return None

    def _run_pure_unrestricted(self, t0: float, deadline: float | None, prev_iters: int) -> BitBlastResult:
        if self._cancelled.is_set():
            return BitBlastResult("unknown", elapsed=time.monotonic() - t0, iterations=prev_iters, reason="cancelled")
        rem = self._remaining_ms(deadline)
        if rem is not None and rem <= 1:
            return BitBlastResult("unknown", elapsed=time.monotonic() - t0, iterations=prev_iters, reason="timeout")

        cmd = [self.cvc5_bin, "--produce-models", "--lang=smt2"]
        if rem is not None:
            cmd.append(f"--tlimit={rem}")
        proc = self._spawn(cmd)
        if proc is None:
            return BitBlastResult("unknown", elapsed=time.monotonic() - t0, iterations=prev_iters, reason="cancelled")

        try:
            base_smt = sanitize_smt2(self.smt_text, logic=None)
            if not self._send(proc, base_smt + "\n(check-sat)"):
                return BitBlastResult("unknown", elapsed=time.monotonic() - t0, iterations=prev_iters, reason="pipe_closed")
            ans = self._read_line(proc)
            iters = prev_iters + 1
            if ans == "sat":
                model = self._extract_and_verify(proc)
                if model is not None:
                    return BitBlastResult("sat", model, time.monotonic() - t0, iters, "unrestricted_pure_sat")
                return BitBlastResult("unknown", elapsed=time.monotonic() - t0, iterations=iters, reason="model_verify_failed")
            if ans == "unsat":
                return BitBlastResult("unsat", None, time.monotonic() - t0, iters, "unrestricted_pure_unsat")
            return BitBlastResult("unknown", elapsed=time.monotonic() - t0, iterations=iters, reason=ans or "cancelled")
        finally:
            self._kill_proc()

    def _run(self, seed) -> None:
        t0 = time.monotonic()
        deadline = None if self.timeout <= 0 else (t0 + self.timeout)
        res = None
        prev_iters = 0
        try:
            if seed is not None:
                res = self._run_guided_incremental(seed, t0, deadline)
                if res is not None:
                    self._publish(res)
                    return
                prev_iters = self.max_iters + 1
            res = self._run_pure_unrestricted(t0, deadline, prev_iters)
            self._publish(res)
        except Exception as exc:
            self._publish(BitBlastResult("unknown", elapsed=time.monotonic() - t0, reason=f"error:{exc}"))
