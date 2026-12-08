"""Non-blocking text-to-speech engine and word-completion tracker."""

from __future__ import annotations

import platform
import queue
import shutil
import subprocess
import threading


def extract_latest_word(text: str) -> tuple[int, str] | None:
    """Return (start_index, word) for the last non-space token in text."""
    stripped = text.rstrip()
    if not stripped:
        return None
    last_space = stripped.rfind(" ")
    start = last_space + 1
    return start, stripped[start:]


def format_for_speech(text: str) -> str:
    """Normalize casing so multi-letter words are spoken naturally rather than spelled out."""
    tokens = text.strip().split()
    formatted = [token.lower() if len(token) > 1 and token.isalpha() else token for token in tokens]
    return " ".join(formatted)


class WordSpeechTracker:
    """Triggers TTS once the user stops editing for `idle_seconds`."""

    def __init__(self, idle_seconds: float = 1.0, enabled: bool = True) -> None:
        self.idle_seconds = idle_seconds
        self.enabled = enabled
        self._last_edit_time: float | None = None
        self._spoken_token: tuple[int, str] | None = None

    def notify_text_changed(self, text: str, now: float) -> None:
        latest = extract_latest_word(text)
        if latest is None:
            self._last_edit_time = None
            self._spoken_token = None
            return

        self._last_edit_time = now
        if self._spoken_token is not None and latest[0] < self._spoken_token[0]:
            self._spoken_token = None

    def mark_spoken(self, text: str) -> None:
        self._spoken_token = extract_latest_word(text)

    def poll_ready_word(self, text: str, now: float, pause_blocked: bool = False) -> str | None:
        if not self.enabled or self._last_edit_time is None or pause_blocked:
            return None
        if (now - self._last_edit_time) < self.idle_seconds:
            return None

        latest = extract_latest_word(text)
        if latest is None or latest == self._spoken_token:
            return None

        self._spoken_token = latest
        return latest[1]


class SpeechEngine:
    """Asynchronous background speech synthesizer that never blocks the webcam loop."""

    def __init__(self) -> None:
        self._system = platform.system().lower()
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._closed = False
        self._win_proc: subprocess.Popen[str] | None = None
        self._win_lock = threading.Lock()
        self._backend = self._detect_backend()
        self._worker: threading.Thread | None = None
        if self._backend is not None:
            self._worker = threading.Thread(target=self._run_worker, name="asl-tts-worker", daemon=True)
            self._worker.start()

    @property
    def is_available(self) -> bool:
        return self._backend is not None

    @property
    def backend_name(self) -> str:
        return self._backend or "unavailable"

    def _detect_backend(self) -> str | None:
        if self._system == "windows" and shutil.which("powershell"):
            return "windows_sapi"
        if self._system == "darwin" and shutil.which("say"):
            return "macos_say"
        for tool in ("spd-say", "espeak-ng", "espeak"):
            if shutil.which(tool):
                return tool
        try:
            import pyttsx3  # noqa: F401
            return "pyttsx3"
        except ImportError:
            return None

    def _ensure_windows_worker(self) -> subprocess.Popen[str] | None:
        with self._win_lock:
            if self._closed:
                return None
            if self._win_proc is not None and self._win_proc.poll() is None:
                return self._win_proc

            script = (
                "Add-Type -AssemblyName System.Speech; "
                "[Console]::InputEncoding = [System.Text.Encoding]::UTF8; "
                "$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                "try { "
                "while (($line = [Console]::In.ReadLine()) -ne $null) { "
                "if ($line.Length -gt 0) { $synth.Speak($line) } "
                "} "
                "} finally { $synth.Dispose() }"
            )
            creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            self._win_proc = subprocess.Popen(
                ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                creationflags=creation_flags,
            )
            return self._win_proc

    def _speak_blocking(self, text: str) -> None:
        spoken_text = format_for_speech(text)
        if not spoken_text:
            return

        if self._backend == "windows_sapi":
            for attempt in range(2):
                proc = self._ensure_windows_worker()
                if proc is None or proc.stdin is None:
                    return
                try:
                    proc.stdin.write(spoken_text.replace("\r", " ").replace("\n", " ") + "\n")
                    proc.stdin.flush()
                    return
                except OSError:
                    with self._win_lock:
                        self._win_proc = None
                    if attempt == 1:
                        return
        elif self._backend == "macos_say":
            subprocess.run(["say", spoken_text], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        elif self._backend in ("spd-say", "espeak-ng", "espeak"):
            subprocess.run([self._backend, spoken_text], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        elif self._backend == "pyttsx3":
            import pyttsx3

            engine = pyttsx3.init()
            engine.say(spoken_text)
            engine.runAndWait()

    def _run_worker(self) -> None:
        if self._backend == "windows_sapi":
            try:
                self._ensure_windows_worker()
            except Exception:
                pass
        while True:
            item = self._queue.get()
            try:
                if item is None:
                    break
                self._speak_blocking(item)
            except Exception:
                # Never crash the background audio worker on transient OS audio errors.
                pass
            finally:
                self._queue.task_done()

    def speak(self, text: str) -> bool:
        """Queue text to be spoken asynchronously. Returns False if TTS is unavailable/empty."""
        if self._closed or not self.is_available:
            return False
        cleaned = text.strip()
        if not cleaned:
            return False
        self._queue.put(cleaned)
        return True

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._worker is not None:
            self._queue.put(None)
            self._worker.join(timeout=1.5)
        with self._win_lock:
            if self._win_proc is not None:
                try:
                    if self._win_proc.stdin is not None:
                        self._win_proc.stdin.close()
                except OSError:
                    pass
                try:
                    self._win_proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    self._win_proc.terminate()
                self._win_proc = None

    def __enter__(self) -> SpeechEngine:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()
