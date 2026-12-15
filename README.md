# ElevenLabs Talk Pad

Type text (or click a quick line) → ElevenLabs generates speech → audio plays into **BlackHole 2ch** → Telegram hears it as your microphone.

## How the API key works

1. Sign in at [elevenlabs.io](https://elevenlabs.io) → profile menu → **API Keys** → create a key.
2. Launch Talk Pad. On first run it asks you to paste the key.
3. The key is stored only on this Mac in `~/.elevenlabs_talkpad.json`.
4. When you hit **Speak**, the app sends your text + key to ElevenLabs. ElevenLabs returns audio. The app plays that audio into BlackHole. Telegram (with mic set to BlackHole) sends it on the call.

You can also set `ELEVENLABS_API_KEY` or `XI_API_KEY` in the environment instead.

## One-time Telegram setup

1. **System Settings → Sound → Input**: BlackHole 2ch available.
2. **Telegram Desktop → Settings → Advanced → Call settings** (or Voice and Video): set **Microphone** to **BlackHole 2ch**.
3. Keep headphones / UGREEN as your **speaker** so you hear the other person.
4. Mute any real hardware mic in Telegram if both are active.

## Run

Double-click `TalkPad.command`, or:

```bash
cd ~/Projects/elevenlabs-talkpad
./TalkPad.command
```

## Hear yourself (Monitor)

Check **Monitor (hear myself)** and pick your headphones (e.g. UGREEN Studio Pro).
Audio goes to BlackHole (Telegram) and your headphones at the same time.

## Audio tags (`[whispers]`, `[softly]`, …)

Use model **eleven_v4_turbo** or **eleven_v4** (not turbo_v2_5). Type tags inline:

```
[whispers] I missed you…
[softly] Hey baby.
[laughs] Okay wait—
```

Click the tag chips under the text box to insert them. Lower stability (~0.35) makes tags stronger.

## Features

- Live TTS into BlackHole (`pcm_24000`, falls back to MP3 if needed)
- Monitor playback to headphones
- Audio-tag chips + v4 Turbo model
- Quick-line buttons
- Play local `ElevenLabs_*.mp3` clips from Downloads
- Voice list from your ElevenLabs account (auto-picks names containing “mia” when possible)
- Stop button

## Config

`~/.elevenlabs_talkpad.json` — api_key, voice_id, output_device, canned_lines, model_id.
