"""Cross-platform async pseudo-terminal runner (POSIX PTY + Windows ConPTY).

Used by interactive CLI sign-in flows (such as ``claude setup-token``) so they
work identically on Linux, macOS and Windows with only the Python standard
library.
"""

from __future__ import annotations

import asyncio
import ctypes
import errno
import os
import shutil
import struct
import subprocess
import threading
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from pathlib import Path

EXTENDED_STARTUPINFO_PRESENT = 0x00080000
CREATE_UNICODE_ENVIRONMENT = 0x00000400
CREATE_SUSPENDED = 0x00000004
STARTF_USESTDHANDLES = 0x00000100
PROC_THREAD_ATTRIBUTE_PSEUDOCONSOLE = 0x00020016
JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS = 9
JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
INFINITE = 0xFFFFFFFF

_BATCH_EXTENSIONS = frozenset({".cmd", ".bat"})


def _get_env_ci(environ: Mapping[str, str], name: str) -> str | None:
    target = name.upper()
    for key, value in environ.items():
        if key.upper() == target:
            return value
    return None


def login_env(
    home: Path,
    *,
    extra: Mapping[str, str] | None = None,
    base: Mapping[str, str] | None = None,
    is_windows: bool | None = None,
) -> dict[str, str]:
    """Build an isolated environment dictionary for a temporary login home."""
    windows = (os.name == "nt") if is_windows is None else is_windows
    source = os.environ if base is None else base
    overrides: dict[str, str] = {
        "HOME": str(home),
        "BROWSER": "true",
        "NO_COLOR": "1",
    }
    if windows:
        overrides["USERPROFILE"] = str(home)
    if extra:
        overrides.update(extra)

    if not windows:
        return {**source, **overrides}

    override_upper = {key.upper() for key in overrides}
    env = {
        key: value for key, value in source.items() if key.upper() not in override_upper
    }
    env.update(overrides)
    return env


def resolve_windows_command(
    args: Sequence[str],
    *,
    environ: Mapping[str, str] | None = None,
    which: Callable[[str], str | None] = shutil.which,
    is_file: Callable[[str], bool] = os.path.isfile,
) -> tuple[str, str]:
    """Resolve an executable and build ``(lpApplicationName, lpCommandLine)`` for Windows."""
    if not args or not args[0]:
        raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), "")

    binary = args[0]
    has_sep = ("/" in binary) or ("\\" in binary) or os.path.isabs(binary)
    if has_sep and is_file(binary):
        resolved: str | None = binary
    else:
        resolved = which(binary)
    if not resolved:
        raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), binary)

    suffix = os.path.splitext(resolved)[1].lower()
    if suffix in _BATCH_EXTENSIONS:
        env_map = os.environ if environ is None else environ
        comspec = _get_env_ci(env_map, "COMSPEC") or which("cmd.exe") or "cmd.exe"
        inner = subprocess.list2cmdline([resolved, *args[1:]])
        return comspec, f'"{comspec}" /d /s /c "{inner}"'

    return resolved, subprocess.list2cmdline([resolved, *args[1:]])


def resolve_subprocess_args(
    args: Sequence[str],
    *,
    environ: Mapping[str, str] | None = None,
    which: Callable[[str], str | None] = shutil.which,
    is_windows: bool | None = None,
) -> list[str]:
    """Resolve ``.cmd``/``.bat`` shims for non-PTY ``create_subprocess_exec`` on Windows."""
    windows = (os.name == "nt") if is_windows is None else is_windows
    if not windows or not args:
        return list(args)

    resolved = which(args[0])
    if not resolved:
        return list(args)
    if os.path.splitext(resolved)[1].lower() in _BATCH_EXTENSIONS:
        env_map = os.environ if environ is None else environ
        comspec = _get_env_ci(env_map, "COMSPEC") or which("cmd.exe") or "cmd.exe"
        return [comspec, "/d", "/c", resolved, *args[1:]]
    return [resolved, *args[1:]]


def build_windows_environment_block(env: Mapping[str, str]) -> str:
    """Build a sorted, case-deduplicated UTF-16 environment block for CreateProcessW."""
    deduped: dict[str, tuple[str, str]] = {}
    for key, value in env.items():
        if not key or "=" in key or "\0" in key or "\0" in value:
            continue
        deduped[key.upper()] = (key, value)
    if not deduped:
        return "\0\0"
    entries = [
        f"{key}={value}"
        for _, (key, value) in sorted(deduped.items(), key=lambda item: item[0])
    ]
    return "\0".join(entries) + "\0\0"


class PtyProcess:
    """Async interactive pseudo-terminal process."""

    async def write(self, data: bytes) -> None:
        raise NotImplementedError

    async def close(self) -> None:
        raise NotImplementedError

    @classmethod
    async def spawn(
        cls,
        args: Sequence[str],
        *,
        env: Mapping[str, str],
        cwd: Path,
        on_output: Callable[[bytes], None],
        cols: int = 2000,
        rows: int = 50,
    ) -> PtyProcess:
        if os.name == "nt":
            return await _WindowsConPtyProcess.spawn(
                args,
                env=env,
                cwd=cwd,
                on_output=on_output,
                cols=cols,
                rows=rows,
            )
        return await _PosixPtyProcess.spawn(
            args,
            env=env,
            cwd=cwd,
            on_output=on_output,
            cols=cols,
            rows=rows,
        )


class _PosixPtyProcess(PtyProcess):
    def __init__(
        self,
        master_fd: int,
        process: asyncio.subprocess.Process,
        on_output: Callable[[bytes], None],
        loop: asyncio.AbstractEventLoop,
    ):
        self._master_fd: int | None = master_fd
        self._process = process
        self._on_output = on_output
        self._loop = loop
        self._closed = False
        self._eof_sent = False

    @classmethod
    async def spawn(
        cls,
        args: Sequence[str],
        *,
        env: Mapping[str, str],
        cwd: Path,
        on_output: Callable[[bytes], None],
        cols: int = 2000,
        rows: int = 50,
    ) -> _PosixPtyProcess:
        import fcntl
        import pty
        import termios

        master_fd, slave_fd = pty.openpty()
        try:
            fcntl.ioctl(
                slave_fd,
                termios.TIOCSWINSZ,
                struct.pack("HHHH", rows, cols, 0, 0),
            )
            process = await asyncio.create_subprocess_exec(
                *args,
                stdin=slave_fd,
                stdout=slave_fd,
                stderr=slave_fd,
                env=dict(env),
                cwd=cwd,
                start_new_session=True,
            )
        except BaseException:
            with suppress(OSError):
                os.close(master_fd)
            raise
        finally:
            with suppress(OSError):
                os.close(slave_fd)

        os.set_blocking(master_fd, False)
        loop = asyncio.get_running_loop()
        instance = cls(master_fd, process, on_output, loop)
        loop.add_reader(master_fd, instance._on_readable)
        return instance

    def _emit(self, data: bytes) -> None:
        if self._closed:
            return
        if not data:
            if self._eof_sent:
                return
            self._eof_sent = True
        self._on_output(data)

    def _on_readable(self) -> None:
        fd = self._master_fd
        if fd is None:
            return
        try:
            data = os.read(fd, 65536)
        except BlockingIOError:
            return
        except OSError:
            data = b""
        if not data:
            with suppress(ValueError, OSError):
                self._loop.remove_reader(fd)
        self._emit(data)

    async def write(self, data: bytes) -> None:
        fd = self._master_fd
        if fd is None or self._closed:
            raise OSError("Terminal session is closed.")
        view = memoryview(data)
        while view:
            try:
                written = os.write(fd, view)
            except BlockingIOError:
                await asyncio.sleep(0.01)
                continue
            if written <= 0:
                raise OSError("Failed to write to terminal session.")
            view = view[written:]

    async def close(self) -> None:
        self._closed = True
        fd = self._master_fd
        if fd is not None:
            self._master_fd = None
            with suppress(ValueError, OSError):
                self._loop.remove_reader(fd)
            with suppress(OSError):
                os.close(fd)
        if self._process.returncode is None:
            with suppress(ProcessLookupError):
                self._process.kill()
            await self._process.wait()


_win32_cache = None
_win32_lock = threading.Lock()


def _load_win32():
    global _win32_cache
    if _win32_cache is not None:
        return _win32_cache
    with _win32_lock:
        if _win32_cache is not None:
            return _win32_cache

        from ctypes import wintypes

        class COORD(ctypes.Structure):
            _fields_ = [("X", ctypes.c_short), ("Y", ctypes.c_short)]

        class STARTUPINFOW(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("lpReserved", wintypes.LPWSTR),
                ("lpDesktop", wintypes.LPWSTR),
                ("lpTitle", wintypes.LPWSTR),
                ("dwX", wintypes.DWORD),
                ("dwY", wintypes.DWORD),
                ("dwXSize", wintypes.DWORD),
                ("dwYSize", wintypes.DWORD),
                ("dwXCountChars", wintypes.DWORD),
                ("dwYCountChars", wintypes.DWORD),
                ("dwFillAttribute", wintypes.DWORD),
                ("dwFlags", wintypes.DWORD),
                ("wShowWindow", wintypes.WORD),
                ("cbReserved2", wintypes.WORD),
                ("lpReserved2", ctypes.c_void_p),
                ("hStdInput", wintypes.HANDLE),
                ("hStdOutput", wintypes.HANDLE),
                ("hStdError", wintypes.HANDLE),
            ]

        class STARTUPINFOEXW(ctypes.Structure):
            _fields_ = [
                ("StartupInfo", STARTUPINFOW),
                ("lpAttributeList", ctypes.c_void_p),
            ]

        class PROCESS_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("hProcess", wintypes.HANDLE),
                ("hThread", wintypes.HANDLE),
                ("dwProcessId", wintypes.DWORD),
                ("dwThreadId", wintypes.DWORD),
            ]

        class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_int64),
                ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD),
            ]

        class IO_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("ReadOperationCount", ctypes.c_uint64),
                ("WriteOperationCount", ctypes.c_uint64),
                ("OtherOperationCount", ctypes.c_uint64),
                ("ReadTransferCount", ctypes.c_uint64),
                ("WriteTransferCount", ctypes.c_uint64),
                ("OtherTransferCount", ctypes.c_uint64),
            ]

        class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
                ("IoInfo", IO_COUNTERS),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        if not hasattr(kernel32, "CreatePseudoConsole"):
            raise OSError(
                "Windows pseudo-console (ConPTY) requires Windows 10 1809 or newer."
            )

        kernel32.CreatePipe.argtypes = [
            ctypes.POINTER(wintypes.HANDLE),
            ctypes.POINTER(wintypes.HANDLE),
            ctypes.c_void_p,
            wintypes.DWORD,
        ]
        kernel32.CreatePipe.restype = wintypes.BOOL

        kernel32.CreatePseudoConsole.argtypes = [
            COORD,
            wintypes.HANDLE,
            wintypes.HANDLE,
            wintypes.DWORD,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        kernel32.CreatePseudoConsole.restype = ctypes.c_long

        kernel32.ClosePseudoConsole.argtypes = [ctypes.c_void_p]
        kernel32.ClosePseudoConsole.restype = None

        kernel32.InitializeProcThreadAttributeList.argtypes = [
            ctypes.c_void_p,
            wintypes.DWORD,
            wintypes.DWORD,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        kernel32.InitializeProcThreadAttributeList.restype = wintypes.BOOL

        kernel32.UpdateProcThreadAttribute.argtypes = [
            ctypes.c_void_p,
            wintypes.DWORD,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        kernel32.UpdateProcThreadAttribute.restype = wintypes.BOOL

        kernel32.DeleteProcThreadAttributeList.argtypes = [ctypes.c_void_p]
        kernel32.DeleteProcThreadAttributeList.restype = None

        kernel32.CreateProcessW.argtypes = [
            wintypes.LPCWSTR,
            wintypes.LPWSTR,
            ctypes.c_void_p,
            ctypes.c_void_p,
            wintypes.BOOL,
            wintypes.DWORD,
            ctypes.c_void_p,
            wintypes.LPCWSTR,
            ctypes.c_void_p,
            ctypes.POINTER(PROCESS_INFORMATION),
        ]
        kernel32.CreateProcessW.restype = wintypes.BOOL

        kernel32.ResumeThread.argtypes = [wintypes.HANDLE]
        kernel32.ResumeThread.restype = wintypes.DWORD

        kernel32.ReadFile.argtypes = [
            wintypes.HANDLE,
            ctypes.c_void_p,
            wintypes.DWORD,
            ctypes.POINTER(wintypes.DWORD),
            ctypes.c_void_p,
        ]
        kernel32.ReadFile.restype = wintypes.BOOL

        kernel32.WriteFile.argtypes = [
            wintypes.HANDLE,
            ctypes.c_void_p,
            wintypes.DWORD,
            ctypes.POINTER(wintypes.DWORD),
            ctypes.c_void_p,
        ]
        kernel32.WriteFile.restype = wintypes.BOOL

        kernel32.CancelIoEx.argtypes = [wintypes.HANDLE, ctypes.c_void_p]
        kernel32.CancelIoEx.restype = wintypes.BOOL

        kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel32.WaitForSingleObject.restype = wintypes.DWORD

        kernel32.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
        kernel32.TerminateProcess.restype = wintypes.BOOL

        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL

        kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        kernel32.CreateJobObjectW.restype = wintypes.HANDLE

        kernel32.SetInformationJobObject.argtypes = [
            wintypes.HANDLE,
            ctypes.c_int,
            ctypes.c_void_p,
            wintypes.DWORD,
        ]
        kernel32.SetInformationJobObject.restype = wintypes.BOOL

        kernel32.AssignProcessToJobObject.argtypes = [
            wintypes.HANDLE,
            wintypes.HANDLE,
        ]
        kernel32.AssignProcessToJobObject.restype = wintypes.BOOL

        kernel32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
        kernel32.TerminateJobObject.restype = wintypes.BOOL

        _win32_cache = (
            kernel32,
            wintypes,
            COORD,
            STARTUPINFOEXW,
            PROCESS_INFORMATION,
            JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
        )
        return _win32_cache


class _WindowsConPtyProcess(PtyProcess):
    def __init__(
        self,
        *,
        kernel32,
        wintypes,
        h_pc: ctypes.c_void_p,
        in_write,
        out_read,
        h_process,
        h_job,
        on_output: Callable[[bytes], None],
        loop: asyncio.AbstractEventLoop,
    ):
        self._kernel32 = kernel32
        self._wintypes = wintypes
        self._h_pc: ctypes.c_void_p | None = h_pc
        self._in_write = in_write
        self._out_read = out_read
        self._h_process = h_process
        self._h_job = h_job
        self._on_output = on_output
        self._loop = loop
        self._pc_lock = threading.Lock()
        self._write_lock = threading.Lock()
        self._handle_lock = threading.Lock()
        self._closed = False
        self._eof_sent = False

        self._reader_thread = threading.Thread(
            target=self._read_loop, name="kadan-conpty-reader", daemon=True
        )
        self._waiter_thread = threading.Thread(
            target=self._wait_loop, name="kadan-conpty-waiter", daemon=True
        )
        self._reader_thread.start()
        self._waiter_thread.start()

    @classmethod
    async def spawn(
        cls,
        args: Sequence[str],
        *,
        env: Mapping[str, str],
        cwd: Path,
        on_output: Callable[[bytes], None],
        cols: int = 2000,
        rows: int = 50,
    ) -> _WindowsConPtyProcess:
        loop = asyncio.get_running_loop()
        handles = await asyncio.to_thread(cls._start_sync, args, env, cwd, cols, rows)
        kernel32, wintypes, h_pc, in_write, out_read, h_process, h_job = handles
        return cls(
            kernel32=kernel32,
            wintypes=wintypes,
            h_pc=h_pc,
            in_write=in_write,
            out_read=out_read,
            h_process=h_process,
            h_job=h_job,
            on_output=on_output,
            loop=loop,
        )

    @staticmethod
    def _start_sync(
        args: Sequence[str],
        env: Mapping[str, str],
        cwd: Path,
        cols: int,
        rows: int,
    ):
        application, cmdline = resolve_windows_command(args, environ=env)
        (
            kernel32,
            wintypes,
            COORD,
            STARTUPINFOEXW,
            PROCESS_INFORMATION,
            JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
        ) = _load_win32()

        in_read = wintypes.HANDLE()
        in_write = wintypes.HANDLE()
        out_read = wintypes.HANDLE()
        out_write = wintypes.HANDLE()
        h_pc = ctypes.c_void_p()
        h_process = None
        h_thread = None
        h_job = None
        attr_buf = None
        attr_initialized = False

        def close_handle(handle) -> None:
            if handle:
                value = getattr(handle, "value", handle)
                if value:
                    kernel32.CloseHandle(value)

        try:
            if not kernel32.CreatePipe(
                ctypes.byref(in_read), ctypes.byref(in_write), None, 0
            ):
                raise ctypes.WinError(ctypes.get_last_error())
            if not kernel32.CreatePipe(
                ctypes.byref(out_read), ctypes.byref(out_write), None, 0
            ):
                raise ctypes.WinError(ctypes.get_last_error())

            hr = kernel32.CreatePseudoConsole(
                COORD(cols, rows),
                in_read,
                out_write,
                0,
                ctypes.byref(h_pc),
            )
            if hr < 0:
                raise OSError(
                    f"Failed to start Windows pseudo-console (HRESULT 0x{hr & 0xFFFFFFFF:08X})."
                )

            attr_size = ctypes.c_size_t(0)
            kernel32.InitializeProcThreadAttributeList(
                None, 1, 0, ctypes.byref(attr_size)
            )
            if attr_size.value == 0:
                raise ctypes.WinError(ctypes.get_last_error())
            attr_buf = ctypes.create_string_buffer(attr_size.value)
            if not kernel32.InitializeProcThreadAttributeList(
                attr_buf, 1, 0, ctypes.byref(attr_size)
            ):
                raise ctypes.WinError(ctypes.get_last_error())
            attr_initialized = True

            if not kernel32.UpdateProcThreadAttribute(
                attr_buf,
                0,
                PROC_THREAD_ATTRIBUTE_PSEUDOCONSOLE,
                h_pc,
                ctypes.sizeof(ctypes.c_void_p),
                None,
                None,
            ):
                raise ctypes.WinError(ctypes.get_last_error())

            startup_info = STARTUPINFOEXW()
            startup_info.StartupInfo.cb = ctypes.sizeof(STARTUPINFOEXW)
            # Clear inherited redirected std handles so the child binds to the ConPTY
            # even when the parent service runs under redirected pipes (e.g. Tauri/pytest).
            startup_info.StartupInfo.dwFlags = STARTF_USESTDHANDLES
            startup_info.lpAttributeList = ctypes.cast(attr_buf, ctypes.c_void_p)

            cmd_buf = ctypes.create_unicode_buffer(cmdline)
            env_block = build_windows_environment_block(env)
            env_buf = ctypes.create_unicode_buffer(env_block, len(env_block))
            proc_info = PROCESS_INFORMATION()

            ok = kernel32.CreateProcessW(
                application,
                cmd_buf,
                None,
                None,
                False,
                EXTENDED_STARTUPINFO_PRESENT
                | CREATE_UNICODE_ENVIRONMENT
                | CREATE_SUSPENDED,
                ctypes.cast(env_buf, ctypes.c_void_p),
                str(cwd),
                ctypes.byref(startup_info),
                ctypes.byref(proc_info),
            )
            if not ok:
                raise ctypes.WinError(ctypes.get_last_error())

            h_process = proc_info.hProcess
            h_thread = proc_info.hThread

            # ConPTY duplicated its pipe endpoints; close parent copies so EOF propagates.
            close_handle(in_read)
            in_read = None
            close_handle(out_write)
            out_write = None

            job = kernel32.CreateJobObjectW(None, None)
            if job:
                limits = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
                limits.BasicLimitInformation.LimitFlags = (
                    JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
                )
                if kernel32.SetInformationJobObject(
                    job,
                    JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS,
                    ctypes.byref(limits),
                    ctypes.sizeof(limits),
                ) and kernel32.AssignProcessToJobObject(job, h_process):
                    h_job = job
                else:
                    close_handle(job)

            if kernel32.ResumeThread(h_thread) == 0xFFFFFFFF:
                raise ctypes.WinError(ctypes.get_last_error())
            close_handle(h_thread)
            h_thread = None

            return (
                kernel32,
                wintypes,
                h_pc.value,
                in_write.value,
                out_read.value,
                h_process,
                h_job,
            )
        except BaseException:
            if h_job:
                kernel32.TerminateJobObject(h_job, 1)
                close_handle(h_job)
            if h_process:
                kernel32.TerminateProcess(h_process, 1)
                close_handle(h_process)
            close_handle(h_thread)
            close_handle(in_read)
            close_handle(in_write)
            close_handle(out_read)
            close_handle(out_write)
            if h_pc.value:
                kernel32.ClosePseudoConsole(h_pc)
            raise
        finally:
            if attr_initialized and attr_buf is not None:
                kernel32.DeleteProcThreadAttributeList(attr_buf)

    def _schedule_output(self, data: bytes) -> None:
        if self._closed:
            return
        if not data:
            if self._eof_sent:
                return
            self._eof_sent = True

        def deliver() -> None:
            if not self._closed:
                self._on_output(data)

        with suppress(RuntimeError):
            self._loop.call_soon_threadsafe(deliver)

    def _close_pseudo_console(self) -> None:
        with self._pc_lock:
            h_pc = self._h_pc
            if h_pc is None:
                return
            self._h_pc = None
            self._kernel32.ClosePseudoConsole(h_pc)

    def _wait_loop(self) -> None:
        h_process = self._h_process
        if h_process:
            self._kernel32.WaitForSingleObject(h_process, INFINITE)
        self._close_pseudo_console()

    def _read_loop(self) -> None:
        out_read = self._out_read
        if not out_read:
            self._schedule_output(b"")
            return
        buf = ctypes.create_string_buffer(65536)
        bytes_read = self._wintypes.DWORD(0)
        try:
            while True:
                ok = self._kernel32.ReadFile(
                    out_read,
                    buf,
                    len(buf),
                    ctypes.byref(bytes_read),
                    None,
                )
                if not ok or bytes_read.value == 0:
                    break
                self._schedule_output(buf.raw[: bytes_read.value])
        finally:
            self._schedule_output(b"")

    def _write_sync(self, data: bytes) -> None:
        with self._write_lock:
            in_write = self._in_write
            if not in_write or self._closed:
                raise OSError("Terminal session is closed.")
            written = self._wintypes.DWORD(0)
            offset = 0
            total = len(data)
            while offset < total:
                chunk = data[offset:]
                ok = self._kernel32.WriteFile(
                    in_write,
                    chunk,
                    len(chunk),
                    ctypes.byref(written),
                    None,
                )
                if not ok:
                    raise ctypes.WinError(ctypes.get_last_error())
                if written.value == 0:
                    raise OSError("Failed to write to Windows pseudo-console.")
                offset += written.value

    async def write(self, data: bytes) -> None:
        await asyncio.to_thread(self._write_sync, data)

    def _close_sync(self) -> None:
        with self._handle_lock:
            h_job = self._h_job
            h_process = self._h_process
            out_read = self._out_read

        if h_job:
            self._kernel32.TerminateJobObject(h_job, 1)
        if h_process:
            self._kernel32.TerminateProcess(h_process, 1)
            self._kernel32.WaitForSingleObject(h_process, 2000)

        # Close ConPTY while the reader thread is still draining out_read to avoid deadlocks.
        self._close_pseudo_console()

        self._waiter_thread.join(timeout=2.0)
        self._reader_thread.join(timeout=2.0)
        if self._reader_thread.is_alive() and out_read:
            self._kernel32.CancelIoEx(out_read, None)
            self._reader_thread.join(timeout=2.0)

        with self._write_lock:
            in_write = self._in_write
            self._in_write = None
            if in_write:
                self._kernel32.CloseHandle(in_write)

        with self._handle_lock:
            if not self._reader_thread.is_alive() and self._out_read:
                self._kernel32.CloseHandle(self._out_read)
                self._out_read = None
            if not self._waiter_thread.is_alive() and self._h_process:
                self._kernel32.CloseHandle(self._h_process)
                self._h_process = None
            if self._h_job:
                self._kernel32.CloseHandle(self._h_job)
                self._h_job = None

    async def close(self) -> None:
        self._closed = True
        await asyncio.to_thread(self._close_sync)
