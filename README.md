# VoiceControl

Push-to-talk voice conversations with the Claude Code agents running in [herdr](https://herdr.dev).
Hold a key and talk. Your words go to the Claude agent focused in herdr, and Claude's reply is read back to you as a short spoken summary.

Everything runs locally: faster-whisper on the GPU for listening and Kokoro for speaking. Summaries use the `claude` CLI (Haiku) with your existing login.

## Setup

```powershell
winget install astral-sh.uv
uv sync            # installs Python 3.12 and the dependencies
.\run.ps1          # first run downloads the Whisper model (~1.6 GB) and Kokoro (~330 MB)
```

### Start automatically with herdr

```powershell
herdr plugin link C:\path\to\VoiceControl\herdr-plugin
```

The plugin's startup hook runs `herdr-plugin\start-voice.ps1` each time herdr starts or restores its session. It starts the bridge in the pane labeled `voice` and creates a `voice` workspace if that pane doesn't exist. If the bridge is already running, it does nothing. To turn this off, run `herdr plugin disable voicecontrol`.

Run it in its own herdr pane so you can see what was heard and said. When that pane is focused, the bridge keeps talking to the last agent you used.

## Using it

Hold **Right Alt** (configurable in `config.toml`), speak, release. A rising beep means recording started and a falling beep means it stopped. Press the key while it's talking to cut it off.

Or go hands-free: say **"Hey Kramer, …"** with your request in one breath, or say "Hey Kramer", wait for the rising beep, then speak. A falling beep means the request was accepted. The mic is always on, but speech is split up by Silero VAD and transcribed locally, and anything that doesn't start with the wake phrase is thrown away. Listening pauses while the bridge is talking so it doesn't hear itself, so use the hotkey to interrupt a reply. Change the phrase or turn this off in the `[wake]` section of `config.toml`.

| Say | Does |
|---|---|
| *anything else* | Sent to Claude as a prompt |
| "switch to studio streamer" / "talk to RME timing" | Pin a different agent (fuzzy-matched against folder and tab title) |
| "follow focus" | Go back to the agent focused in herdr |
| "stop" / "cancel" | Interrupt Claude (Esc) |
| "quiet" | Stop talking |
| "repeat" / "what did Claude say" | Repeat the last thing spoken |
| "read it all" | Read the full last reply (code omitted) |
| "change voice" / "use the George voice" | Give this agent a different voice |
| "status" / "which agent" | Say which agent is targeted and its state |
| "list agents" | Read the agent list |

When Claude stops for an approval or a question, the bridge reads out the choices. Answer with "yes", "always", "no", "option two", or the option's name.

## Voices

Each Claude conversation gets its own English Kokoro voice, so you can tell who's talking. Assignments are kept in `voices.json`, and no two open agents share a voice. The bridge's own messages use `tts.voice`. Pin a voice to a project in the `[voices]` table of `config.toml`, or set `tts.per_agent = false` to use one voice for everything.

## Configuration

`config.toml` controls the hotkey, the Whisper model and vocabulary hints, the Kokoro voice and speed, whether replies are summarized, and the turn timeout.
To read replies verbatim (with code stripped) instead of summarizing, set `speech.summarize = false`.

## Testing pieces

```powershell
uv run python -m voicecontrol.tts "hello there"     # speak
uv run python -m voicecontrol.stt sample.wav        # transcribe a 16 kHz mono wav
```
