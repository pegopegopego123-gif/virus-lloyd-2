#!/usr/bin/env python3
"""ElevenLabs → BlackHole talk pad for Telegram calls (fast buffer-then-play)."""

from __future__ import annotations

import json
import os
import subprocess
import threading
import time
import wave
from pathlib import Path
from typing import Any, Callable

import numpy as np
import requests
import sounddevice as sd
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk

CONFIG_PATH = Path.home() / ".elevenlabs_talkpad.json"
CLIPS_DIR = Path.home() / "Downloads"
PCM_RATE = 24000
FAST_MODEL = "eleven_flash_v2_5"  # ~0.3s, no audio tags
TAG_MODEL = "eleven_v4_turbo"  # tags like [whispers], still ~0.5s
DEFAULT_DEVICE = "BlackHole 2ch"
DEFAULT_MONITOR = "UGREEN Studio Pro"
MODELS = [
    "eleven_flash_v2_5",
    "eleven_turbo_v2_5",
    "eleven_v4_turbo",
    "eleven_v4",
    "eleven_v3",
    "eleven_multilingual_v2",
]
TAG_CHIPS = [
    "[whispers]",
    "[softly]",
    "[quietly]",
    "[laughs]",
    "[sighs]",
    "[curious]",
    "[flirty]",
    "[excited]",
]
DEFAULT_LINES = [
    "[softly] Hey, can you hear me?",
    "[whispers] Come closer…",
    "Yeah, I'm here.",
    "[laughs] Okay wait—",
    "[sighs] One second, sorry.",
    "Okay, talk soon.",
]


def default_config() -> dict[str, Any]:
    return {
        "api_key": "",
        "voice_id": "",
        "voice_name": "",
        "model_id": "auto",  # flash unless text has [tags]
        "output_device": DEFAULT_DEVICE,
        "monitor_enabled": True,
        "monitor_device": DEFAULT_MONITOR,
        "stability": 0.35,
        "similarity_boost": 0.75,
        "canned_lines": DEFAULT_LINES,
    }


def load_config() -> dict[str, Any]:
    cfg = default_config()
    if CONFIG_PATH.exists():
        try:
            data = json.loads(CONFIG_PATH.read_text())
            if isinstance(data, dict):
                cfg.update(data)
        except Exception:
            pass
    env_key = os.environ.get("ELEVENLABS_API_KEY") or os.environ.get("XI_API_KEY")
    if env_key and not cfg.get("api_key"):
        cfg["api_key"] = env_key
    return cfg


def save_config(cfg: dict[str, Any]) -> None:
    CONFIG_PATH.write_text(json.dumps(cfg, indent=2))


def list_output_devices() -> list[str]:
    names: list[str] = []
    for d in sd.query_devices():
        if int(d.get("max_output_channels", 0)) > 0:
            name = str(d["name"])
            if name not in names:
                names.append(name)
    return names


def resolve_device(name: str) -> int:
    for i, d in enumerate(sd.query_devices()):
        if d["name"] == name and int(d.get("max_output_channels", 0)) > 0:
            return i
    lower = (name or "").lower()
    for i, d in enumerate(sd.query_devices()):
        if lower and lower in str(d["name"]).lower() and int(d.get("max_output_channels", 0)) > 0:
            return i
    raise RuntimeError(f"Output device not found: {name}")


def fetch_voices(api_key: str) -> list[dict[str, str]]:
    r = requests.get(
        "https://api.elevenlabs.io/v1/voices",
        headers={"xi-api-key": api_key},
        timeout=30,
    )
    if r.status_code != 200:
        raise RuntimeError(f"Voices error {r.status_code}: {r.text[:300]}")
    voices = [
        {"voice_id": v["voice_id"], "name": v.get("name") or v["voice_id"]}
        for v in r.json().get("voices", [])
    ]
    voices.sort(key=lambda x: x["name"].lower())
    return voices


def pick_model(configured: str, text: str) -> str:
    if configured and configured != "auto":
        return configured
    if "[" in text and "]" in text:
        return TAG_MODEL
    return FAST_MODEL


def synthesize(api_key: str, voice_id: str, text: str, model: str, stability: float, similarity: float) -> tuple[np.ndarray, int]:
    """Fetch full PCM (fast). Falls back to MP3+ffmpeg if needed."""
    url = f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}"
    headers = {"xi-api-key": api_key, "Content-Type": "application/json", "Accept": "application/octet-stream"}
    payload = {
        "text": text,
        "model_id": model,
        "voice_settings": {"stability": stability, "similarity_boost": similarity},
    }
    r = requests.post(url, headers=headers, params={"output_format": "pcm_24000"}, json=payload, timeout=60)
    if r.status_code == 200 and r.content:
        audio = np.frombuffer(r.content, dtype="<i2").astype(np.float32) / 32768.0
        return audio, PCM_RATE

    # MP3 fallback
    headers["Accept"] = "audio/mpeg"
    r = requests.post(url, headers=headers, params={"output_format": "mp3_44100_128"}, json=payload, timeout=60)
    if r.status_code != 200:
        raise RuntimeError(f"TTS {r.status_code}: {r.text[:400]}")
    return decode_mp3_to_float32(r.content, target_sr=48000)


def decode_mp3_to_float32(path_or_bytes: Path | bytes, target_sr: int = 48000) -> tuple[np.ndarray, int]:
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        "pipe:0" if isinstance(path_or_bytes, bytes) else str(path_or_bytes),
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "-ac",
        "1",
        "-ar",
        str(target_sr),
        "pipe:1",
    ]
    proc = subprocess.run(
        cmd,
        input=path_or_bytes if isinstance(path_or_bytes, bytes) else None,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace")
        raise RuntimeError(f"ffmpeg decode failed: {err or proc.returncode}")
    return np.frombuffer(proc.stdout, dtype=np.float32).copy(), target_sr


def soft_edges(audio: np.ndarray, sr: int) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float32).reshape(-1).copy()
    n = min(len(audio), max(1, int(sr * 0.008)))
    if n > 1:
        fade = np.linspace(0.0, 1.0, n, dtype=np.float32)
        audio[:n] *= fade
        audio[-n:] *= fade[::-1]
    return audio


class Player:
    def __init__(self) -> None:
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.busy = False

    def stop(self) -> None:
        self._stop.set()
        try:
            sd.stop()
        except Exception:
            pass

    def play(
        self,
        audio: np.ndarray,
        sr: int,
        device: str,
        monitor_device: str | None = None,
        on_done: Callable | None = None,
    ) -> None:
        self.stop()
        self._stop = threading.Event()
        audio = soft_edges(audio, sr)

        def run() -> None:
            self.busy = True
            err: str | None = None
            try:
                devices = [resolve_device(device)]
                if monitor_device:
                    try:
                        m = resolve_device(monitor_device)
                        if m not in devices:
                            devices.append(m)
                    except RuntimeError as e:
                        err = f"Monitor skipped: {e}"

                if len(devices) == 1:
                    duration = len(audio) / float(sr)
                    sd.play(audio, sr, device=devices[0], blocking=False)
                    end = time.time() + duration + 0.05
                    while time.time() < end and not self._stop.is_set():
                        time.sleep(0.03)
                    if self._stop.is_set():
                        sd.stop()
                    else:
                        sd.wait()
                else:
                    self._play_multi(audio, sr, devices)
            except Exception as e:
                err = str(e)
            finally:
                self.busy = False
            if on_done:
                on_done(error=err)

        self._thread = threading.Thread(target=run, daemon=True)
        self._thread.start()

    def _play_multi(self, audio: np.ndarray, sr: int, devices: list[int]) -> None:
        positions = [0 for _ in devices]
        finished = [False for _ in devices]

        def make_cb(idx: int):
            def callback(outdata, frames, time_info, status):  # noqa: ARG001
                if self._stop.is_set():
                    outdata.fill(0)
                    finished[idx] = True
                    raise sd.CallbackStop()
                pos = positions[idx]
                chunk = audio[pos : pos + frames]
                n = len(chunk)
                if n == 0:
                    outdata.fill(0)
                    finished[idx] = True
                    raise sd.CallbackStop()
                outdata[:n, 0] = chunk
                if n < frames:
                    outdata[n:] = 0
                    finished[idx] = True
                    positions[idx] = pos + n
                    raise sd.CallbackStop()
                positions[idx] = pos + n

            return callback

        streams = [
            sd.OutputStream(
                samplerate=sr,
                channels=1,
                dtype="float32",
                device=dev,
                callback=make_cb(i),
                blocksize=2048,
            )
            for i, dev in enumerate(devices)
        ]
        try:
            for s in streams:
                s.start()
            # Timeout: audio length + 2s slack (Bluetooth can lag)
            deadline = time.time() + (len(audio) / float(sr)) + 2.0
            while not all(finished) and not self._stop.is_set() and time.time() < deadline:
                time.sleep(0.03)
        finally:
            for s in streams:
                try:
                    s.abort()
                except Exception:
                    pass
                try:
                    s.close()
                except Exception:
                    pass


class TalkPad(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("ElevenLabs Talk Pad")
        self.geometry("760x700")
        self.minsize(680, 600)
        self.configure(bg="#111318")

        self.cfg = load_config()
        self.player = Player()
        self.voices: list[dict[str, str]] = []
        self._gen_lock = threading.Lock()
        self._style()

        self.status_var = tk.StringVar(value="Ready")
        self.device_var = tk.StringVar(value=self.cfg.get("output_device") or DEFAULT_DEVICE)
        self.monitor_var = tk.BooleanVar(value=bool(self.cfg.get("monitor_enabled", True)))
        self.monitor_device_var = tk.StringVar(value=self.cfg.get("monitor_device") or DEFAULT_MONITOR)
        self.voice_var = tk.StringVar(value="")
        model = self.cfg.get("model_id") or "auto"
        if model not in MODELS and model != "auto":
            model = "auto"
        self.model_var = tk.StringVar(value=model)
        self.text = tk.Text(
            self,
            height=5,
            wrap="word",
            font=("SF Pro Text", 14),
            bg="#1a1d24",
            fg="#f2f4f8",
            insertbackground="#fff",
            relief="flat",
            padx=10,
            pady=10,
        )

        self._build()
        self.after(100, self._startup)
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _style(self) -> None:
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure("TFrame", background="#111318")
        style.configure("TLabel", background="#111318", foreground="#d7dbe3", font=("SF Pro Text", 12))
        style.configure("Header.TLabel", background="#111318", foreground="#ffffff", font=("SF Pro Text", 18, "bold"))
        style.configure("Status.TLabel", background="#111318", foreground="#8b93a7", font=("SF Pro Text", 11))
        style.configure("TButton", font=("SF Pro Text", 12), padding=8)
        style.configure("Speak.TButton", font=("SF Pro Text", 13, "bold"), padding=10)
        style.configure("Tag.TButton", font=("SF Pro Text", 11), padding=4)
        style.configure("TCombobox", padding=4)
        style.configure("TCheckbutton", background="#111318", foreground="#d7dbe3", font=("SF Pro Text", 12))
        style.configure("TLabelframe", background="#111318", foreground="#d7dbe3")
        style.configure("TLabelframe.Label", background="#111318", foreground="#d7dbe3")

    def _build(self) -> None:
        root = ttk.Frame(self, padding=16)
        root.pack(fill="both", expand=True)

        ttk.Label(root, text="Talk Pad", style="Header.TLabel").pack(anchor="w")
        ttk.Label(
            root,
            text="Fast path: generate → play into BlackHole (+ headphones if Monitor is on).",
            style="Status.TLabel",
        ).pack(anchor="w", pady=(2, 10))

        devices = list_output_devices()
        row = ttk.Frame(root)
        row.pack(fill="x", pady=(0, 6))

        ttk.Label(row, text="Telegram mic").grid(row=0, column=0, sticky="w")
        ttk.Combobox(row, textvariable=self.device_var, values=devices, width=26, state="readonly").grid(
            row=1, column=0, sticky="we", padx=(0, 8)
        )

        mon = ttk.Frame(row)
        mon.grid(row=1, column=1, sticky="we")
        ttk.Checkbutton(mon, text="Monitor (hear myself)", variable=self.monitor_var, command=self.persist).pack(
            anchor="w"
        )
        ttk.Combobox(mon, textvariable=self.monitor_device_var, values=devices, width=26, state="readonly").pack(
            anchor="w", pady=(2, 0)
        )
        if self.monitor_device_var.get() not in devices:
            for prefer in (DEFAULT_MONITOR, "Mac mini Speakers", "Mi monitor"):
                if prefer in devices:
                    self.monitor_device_var.set(prefer)
                    break

        ttk.Label(row, text="Voice").grid(row=0, column=2, sticky="w")
        self.voice_combo = ttk.Combobox(row, textvariable=self.voice_var, values=[], width=26, state="readonly")
        self.voice_combo.grid(row=1, column=2, sticky="we", padx=(8, 0))
        row.columnconfigure(0, weight=1)
        row.columnconfigure(1, weight=1)
        row.columnconfigure(2, weight=1)

        row2 = ttk.Frame(root)
        row2.pack(fill="x", pady=(4, 8))
        ttk.Label(row2, text="Model").pack(side="left")
        model_values = ["auto"] + MODELS
        ttk.Combobox(row2, textvariable=self.model_var, values=model_values, width=22, state="readonly").pack(
            side="left", padx=8
        )
        ttk.Label(row2, text="auto = flash, or v4_turbo when you use [tags]", style="Status.TLabel").pack(side="left")
        ttk.Button(row2, text="Refresh voices", command=self.refresh_voices).pack(side="right", padx=4)
        ttk.Button(row2, text="API key…", command=self.set_api_key).pack(side="right", padx=4)

        ttk.Label(root, text="What to say").pack(anchor="w", pady=(4, 2))
        tags = ttk.Frame(root)
        tags.pack(fill="x", pady=(0, 4))
        for tag in TAG_CHIPS:
            ttk.Button(tags, text=tag, style="Tag.TButton", command=lambda t=tag: self._insert_tag(t)).pack(
                side="left", padx=2
            )

        self.text.pack(fill="x")
        self.text.insert("1.0", "[softly] Hey, can you hear me?")
        self.text.bind("<Command-Return>", lambda e: self.speak_text())
        self.text.bind("<Control-Return>", lambda e: self.speak_text())

        action = ttk.Frame(root)
        action.pack(fill="x", pady=10)
        ttk.Button(action, text="Speak  ⌘↵", style="Speak.TButton", command=self.speak_text).pack(side="left")
        ttk.Button(action, text="Stop", command=self.stop_speaking).pack(side="left", padx=8)
        ttk.Button(action, text="Test beep", command=self.test_beep).pack(side="left", padx=8)
        ttk.Button(action, text="Play MP3…", command=self.play_local_file).pack(side="left", padx=8)
        ttk.Button(action, text="Recent clips", command=self.show_recent_clips).pack(side="left")

        box = ttk.LabelFrame(root, text="Quick lines (click to speak)", padding=10)
        box.pack(fill="both", expand=True, pady=(4, 8))
        self.lines_frame = ttk.Frame(box)
        self.lines_frame.pack(fill="both", expand=True)
        self._render_lines()
        edit_row = ttk.Frame(box)
        edit_row.pack(fill="x", pady=(8, 0))
        ttk.Button(edit_row, text="Edit quick lines…", command=self.edit_lines).pack(side="left")
        ttk.Button(edit_row, text="Add text box → quick line", command=self.add_textbox_as_line).pack(
            side="left", padx=8
        )
        ttk.Button(edit_row, text="Save settings", command=self.persist).pack(side="left", padx=8)

        ttk.Label(root, textvariable=self.status_var, style="Status.TLabel").pack(anchor="w")

    def _insert_tag(self, tag: str) -> None:
        self.text.insert("insert", tag + " ")
        self.text.focus_set()

    def _render_lines(self) -> None:
        for w in self.lines_frame.winfo_children():
            w.destroy()
        lines = self.cfg.get("canned_lines") or DEFAULT_LINES
        for i, line in enumerate(lines):
            ttk.Button(
                self.lines_frame,
                text=line if len(line) < 56 else line[:53] + "…",
                command=lambda t=line: self.speak_string(t),
            ).grid(row=i // 2, column=i % 2, sticky="we", padx=4, pady=4)
        self.lines_frame.columnconfigure(0, weight=1)
        self.lines_frame.columnconfigure(1, weight=1)

    def _set_status(self, msg: str) -> None:
        self.status_var.set(msg)

    def _monitor_device(self) -> str | None:
        if not self.monitor_var.get():
            return None
        return self.monitor_device_var.get() or None

    def _startup(self) -> None:
        if self.cfg.get("voice_id") and self.cfg.get("voice_name"):
            self.voice_var.set(f"{self.cfg['voice_name']}  ·  {self.cfg['voice_id'][:8]}…")
        if not self.cfg.get("api_key"):
            self.set_api_key()
        else:
            self.refresh_voices()

    def set_api_key(self) -> None:
        current = self.cfg.get("api_key") or ""
        masked = (current[:4] + "…" + current[-4:]) if len(current) > 10 else ""
        prompt = "Paste your ElevenLabs API key"
        if masked:
            prompt += f"\n(current: {masked} — leave blank to keep)"
        key = simpledialog.askstring("API key", prompt, parent=self, show="*")
        if key is None:
            return
        key = key.strip()
        if key:
            self.cfg["api_key"] = key
            save_config(self.cfg)
            self._set_status("API key saved")
            self.refresh_voices()

    def persist(self) -> None:
        self.cfg["output_device"] = self.device_var.get()
        self.cfg["monitor_enabled"] = bool(self.monitor_var.get())
        self.cfg["monitor_device"] = self.monitor_device_var.get()
        self.cfg["model_id"] = self.model_var.get() or "auto"
        sel = self.voice_var.get()
        for v in self.voices:
            label = f"{v['name']}  ·  {v['voice_id'][:8]}…"
            if sel == label or sel == v["name"]:
                self.cfg["voice_id"] = v["voice_id"]
                self.cfg["voice_name"] = v["name"]
                break
        save_config(self.cfg)

    def refresh_voices(self) -> None:
        key = self.cfg.get("api_key") or ""
        if not key:
            return

        def work() -> None:
            try:
                voices = fetch_voices(key)
            except Exception as e:
                self.after(0, lambda: self._set_status(f"Voice list failed: {e}"))
                return

            def apply() -> None:
                self.voices = voices
                labels = [f"{v['name']}  ·  {v['voice_id'][:8]}…" for v in voices]
                self.voice_combo["values"] = labels
                chosen = None
                saved_id = self.cfg.get("voice_id")
                if saved_id:
                    for v, lab in zip(voices, labels):
                        if v["voice_id"] == saved_id:
                            chosen = lab
                            break
                if not chosen:
                    for v, lab in zip(voices, labels):
                        if "mia" in v["name"].lower():
                            chosen = lab
                            self.cfg["voice_id"] = v["voice_id"]
                            self.cfg["voice_name"] = v["name"]
                            break
                if not chosen and labels:
                    chosen = labels[0]
                    self.cfg["voice_id"] = voices[0]["voice_id"]
                    self.cfg["voice_name"] = voices[0]["name"]
                if chosen:
                    self.voice_var.set(chosen)
                self._set_status(f"Ready · {len(voices)} voices · model {self.model_var.get()}")

            self.after(0, apply)

        threading.Thread(target=work, daemon=True).start()

    def _current_voice_id(self) -> str:
        sel = self.voice_var.get()
        for v in self.voices:
            label = f"{v['name']}  ·  {v['voice_id'][:8]}…"
            if sel == label or sel == v["name"]:
                return v["voice_id"]
        return self.cfg.get("voice_id") or ""

    def test_beep(self) -> None:
        """Confirms BlackHole + monitor routing without calling ElevenLabs."""
        sr = 48000
        t = np.linspace(0, 0.35, int(sr * 0.35), endpoint=False)
        audio = (0.2 * np.sin(2 * np.pi * 880 * t)).astype(np.float32)
        device = self.device_var.get() or DEFAULT_DEVICE
        monitor = self._monitor_device()
        self._set_status(f"Beep → {device}" + (f" + {monitor}" if monitor else ""))
        self.player.play(audio, sr, device, monitor_device=monitor, on_done=lambda error=None: self.after(
            0, lambda: self._set_status(f"Beep error: {error}" if error else "Beep done — if you heard it, Monitor works")
        ))

    def speak_text(self) -> None:
        text = self.text.get("1.0", "end").strip()
        if not text:
            self._set_status("Type something first")
            return
        self.speak_string(text)

    def speak_string(self, text: str) -> None:
        key = self.cfg.get("api_key") or ""
        voice_id = self._current_voice_id()
        if not key:
            self.set_api_key()
            return
        if not voice_id:
            messagebox.showwarning("Voice", "Pick a voice first.")
            return

        self.persist()
        model = pick_model(self.model_var.get(), text)
        device = self.device_var.get() or DEFAULT_DEVICE
        monitor = self._monitor_device()
        self._set_status(f"Generating with {model}…")

        def work() -> None:
            if not self._gen_lock.acquire(blocking=False):
                self.after(0, lambda: self._set_status("Already generating — hit Stop or wait"))
                return
            t0 = time.time()
            try:
                audio, sr = synthesize(
                    key,
                    voice_id,
                    text,
                    model,
                    float(self.cfg.get("stability", 0.35)),
                    float(self.cfg.get("similarity_boost", 0.75)),
                )
                gen_s = time.time() - t0
            except Exception as e:
                self.after(0, lambda: self._set_status(f"TTS failed: {e}"))
                return
            finally:
                self._gen_lock.release()

            def on_done(error=None) -> None:
                if error:
                    self.after(0, lambda: self._set_status(f"Play error: {error}"))
                else:
                    self.after(0, lambda: self._set_status(f"Done · gen {gen_s:.2f}s · {model}"))

            self.after(0, lambda: self._set_status(f"Playing… (gen {gen_s:.2f}s) → {device}"))
            self.player.play(audio, sr, device, monitor_device=monitor, on_done=on_done)

        threading.Thread(target=work, daemon=True).start()

    def stop_speaking(self) -> None:
        self.player.stop()
        self._set_status("Stopped")

    def play_local_file(self) -> None:
        path = filedialog.askopenfilename(
            title="Play audio",
            initialdir=str(CLIPS_DIR),
            filetypes=[("Audio", "*.mp3 *.wav *.m4a *.aac *.ogg"), ("All", "*.*")],
        )
        if path:
            self._play_path(Path(path))

    def show_recent_clips(self) -> None:
        clips = sorted(CLIPS_DIR.glob("ElevenLabs_*.mp3"), key=lambda p: p.stat().st_mtime, reverse=True)[:12]
        if not clips:
            messagebox.showinfo("Clips", f"No ElevenLabs_*.mp3 in {CLIPS_DIR}")
            return
        win = tk.Toplevel(self)
        win.title("Recent clips")
        win.geometry("560x360")
        win.configure(bg="#111318")
        frm = ttk.Frame(win, padding=12)
        frm.pack(fill="both", expand=True)
        for p in clips:
            ttk.Button(frm, text=p.name, command=lambda path=p: (self._play_path(path), win.destroy())).pack(
                fill="x", pady=3
            )

    def _play_path(self, path: Path) -> None:
        device = self.device_var.get() or DEFAULT_DEVICE
        monitor = self._monitor_device()
        self._set_status(f"Loading {path.name}…")

        def work() -> None:
            try:
                if path.suffix.lower() == ".wav":
                    with wave.open(str(path), "rb") as w:
                        sr = w.getframerate()
                        ch = w.getnchannels()
                        raw = w.readframes(w.getnframes())
                        sw = w.getsampwidth()
                    if sw != 2:
                        raise RuntimeError("Only 16-bit WAV")
                    audio = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
                    if ch > 1:
                        audio = audio.reshape(-1, ch).mean(axis=1)
                else:
                    audio, sr = decode_mp3_to_float32(path, target_sr=48000)
            except Exception as e:
                self.after(0, lambda: self._set_status(f"Load failed: {e}"))
                return
            self.after(0, lambda: self._set_status(f"Playing {path.name}…"))
            self.player.play(
                audio,
                sr,
                device,
                monitor_device=monitor,
                on_done=lambda error=None: self.after(
                    0, lambda: self._set_status(f"Play error: {error}" if error else "Done")
                ),
            )

        threading.Thread(target=work, daemon=True).start()

    def add_textbox_as_line(self) -> None:
        text = self.text.get("1.0", "end").strip()
        if not text:
            self._set_status("Type something in the text box first")
            return
        lines = list(self.cfg.get("canned_lines") or DEFAULT_LINES)
        if text in lines:
            self._set_status("Already in quick lines")
            return
        lines.append(text)
        self.cfg["canned_lines"] = lines
        save_config(self.cfg)
        self._render_lines()
        self._set_status(f"Added quick line ({len(lines)} total)")

    def edit_lines(self) -> None:
        win = tk.Toplevel(self)
        win.title("Edit quick lines")
        win.geometry("640x480")
        win.configure(bg="#111318")
        win.transient(self)
        win.grab_set()

        tip = ttk.Label(
            win,
            text="One line per button. Edit freely, then Save.\n"
            "Examples:  [whispers] hey…    or    [softly] I missed you.",
            style="Status.TLabel",
            justify="left",
        )
        tip.pack(anchor="w", padx=12, pady=(12, 4))

        txt = tk.Text(
            win,
            wrap="word",
            font=("SF Pro Text", 14),
            bg="#1a1d24",
            fg="#f2f4f8",
            insertbackground="#fff",
            relief="flat",
            padx=10,
            pady=10,
        )
        txt.pack(fill="both", expand=True, padx=12, pady=8)
        txt.insert("1.0", "\n".join(self.cfg.get("canned_lines") or DEFAULT_LINES))
        txt.focus_set()

        btn_row = ttk.Frame(win)
        btn_row.pack(fill="x", padx=12, pady=(0, 12))

        def save() -> None:
            lines = [ln.strip() for ln in txt.get("1.0", "end").splitlines() if ln.strip()]
            self.cfg["canned_lines"] = lines or list(DEFAULT_LINES)
            save_config(self.cfg)
            self._render_lines()
            self._set_status(f"Saved {len(self.cfg['canned_lines'])} quick lines")
            win.destroy()

        def reset_defaults() -> None:
            txt.delete("1.0", "end")
            txt.insert("1.0", "\n".join(DEFAULT_LINES))

        ttk.Button(btn_row, text="Save lines", style="Speak.TButton", command=save).pack(side="left")
        ttk.Button(btn_row, text="Reset to defaults", command=reset_defaults).pack(side="left", padx=8)
        ttk.Button(btn_row, text="Cancel", command=win.destroy).pack(side="right")
        win.bind("<Command-s>", lambda e: save())
        win.bind("<Escape>", lambda e: win.destroy())

    def _on_close(self) -> None:
        self.persist()
        self.player.stop()
        self.destroy()


def main() -> None:
    TalkPad().mainloop()


if __name__ == "__main__":
    main()
