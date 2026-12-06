# BlockBlast AI Autopilot

An AI autopilot that plays **Block Blast** autonomously on your Android phone via ADB and scrcpy. It captures the screen in real-time, detects the game grid and pieces using OpenCV, plans the best move sequence with various AI agents, and executes them via touch simulation.

## Features

- **Real-time screen capture** via scrcpy (30 fps)
- **OpenCV grid & piece detection** — robust to animations, color themes, and combos
- **6 AI agents**, including **Grand Maître** (bitboard search + expectimax, tuned by simulation for long combo streaks)
- **Combo & MSLC tracking** — mirrors Block Blast's internal combo system
- **Grid validation** — detects vision drift between turns and re-captures automatically
- **Auto-revive handling** — detects and clicks through the revive screen automatically
- **Unexpected-screen guard** — a different background (ad, menu, game over) pauses the bot without tapping anything (disable skins once in the game settings)
- **Pygame live visualization** — mirrors the game state with move preview in real-time, plus a stats panel (score, record, points/min, combo, clear rate, thinking time…) and charts (score, combo, points per turn)
- **Score read from the screen** — score and best score are read from the phone (digit templates, OpenCV)
- **Real-game data** — every session writes `logs/session_*.log` and `logs/turns_*.jsonl` (one JSON line per turn: grid, pieces, moves, lines, score) for analysis and training
- **Discord / Telegram notifications** — optional, with screenshots attached (see `.env` below)
- **CLI arguments** — skip the interactive menu, disable Pygame, adjust timing presets
- **Session stats** — printed at shutdown and sent as a notification summary

## Requirements

- Android phone with **Developer Options** and **USB Debugging** enabled
- [scrcpy](https://github.com/Genymobile/scrcpy) installed and in PATH
- Python 3.10+
- USB cable or ADB over Wi-Fi

## Installation

```bash
git clone https://github.com/Mathr81/BlockBlast-AI-Autopilot.git
cd BlockBlast-AI-Autopilot

python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS/Linux

pip install -r requirements.txt
```

Run the offline tests (no phone needed):

```bash
pip install pytest
python -m pytest tests
```

## Setup & Calibration

Before the first run, calibrate the screen coordinates for your device:

```bash
# 1. Find the exact grid and piece-slot coordinates on your screen
python calibration/get_coords.py

# 2. Test that the grid is correctly extracted with OpenCV
python calibration/calibrate_opencv.py

# 3. Test that drag gestures land in the right place
python calibration/calibrate_drag.py
```

Then update **`autopilot/config.py`** with the values you found. This is the **only file you need to edit** to support a new device or screen resolution.

Key parameters in `config.py`:

| Parameter | Description |
|-----------|-------------|
| `GRID_X/Y/W/H` | Bounding box of the 8×8 grid on screen |
| `SLOT_X_POSITIONS` | X coordinates of the 3 piece slots |
| `DRAG_GAIN_X/Y` | Scaling factors for drag gestures |
| `GRID_BRIGHTNESS_THRESHOLD` | OpenCV threshold to distinguish filled vs. empty cells |
| `BEAM_WIDTH_*` | Beam search width per game phase (zen / tactical / crisis) |
| `GRID_VALIDATION_MAX_MISMATCH` | Max cell drift before a re-capture is triggered (0 = off) |

## Running the Autopilot

Connect your phone, open Block Blast, then run:

```bash
python run_autopilot.py
```

### CLI arguments

```
python run_autopilot.py [--agent 1-7] [--no-pygame] [--speed fast|normal|slow] [--resume] [--auto-restart]
```

| Argument | Description |
|----------|-------------|
| `--agent 1-7` | Skip the interactive menu and load an agent directly |
| `--no-pygame` | Run without the Pygame visualization window (headless); resume a pause with ENTER |
| `--speed fast` | Reduced animation delays (~2× faster turns) |
| `--speed slow` | Extended delays, safer on older/slower devices |
| `--resume` | Continue the saved game: combo, MSLC, stats and charts (see below) |
| `--auto-restart` | Endless mode (e.g. overnight): after each game over, taps the replay button and plays a new game, with new logs; Revive is declined. Needs `--agent` |

**Pause a game to use your phone:** close the Pygame window (or Ctrl+C), unplug the phone, use it,
plug it back in, reopen the Block Blast game, then run `python run_autopilot.py --agent 6 --resume`.
The state is saved after every placed piece in `logs/resume.json`; without that file, `--resume`
rebuilds combo / MSLC from the latest log. Unplugging while it runs also stops it cleanly.

**Interactive agent menu (default when `--agent` is omitted):**

```
============================================================
  BLOCK BLAST AUTOPILOT v8
============================================================
1. Agent Heuristique
2. Agent Monte Carlo
3. Agent Hybride AlphaZero
4. Agent Elite DFS
5. Agent Tacticien v8
6. Agent Grand Maitre
7. Agent Grand Maitre v2 (pieces reelles)  [RECOMMANDE]
============================================================
```

**Controls (Pygame window):**

| Key | Action |
|-----|--------|
| `SPACE` / `P` | Pause / Resume |
| `R` | Force a full grid re-scan |
| `D` | Switch the window between dark and light theme (dark by default: `PYGAME_DARK_MODE` in `autopilot/config.py`) |
| Close window | Stop the autopilot |

## Notifications (Discord / Telegram)

Copy `.env.example` to `.env` at the project root and fill in your credentials.  
All fields are optional — leave them empty to disable that channel silently.

```env
# Discord : webhook URL from channel Settings → Integrations → Webhooks
DISCORD_WEBHOOK_URL=

# Telegram : bot token from @BotFather, chat_id from @getidsbot
TELEGRAM_BOT_TOKEN=
TELEGRAM_CHAT_ID=

# Send a stats summary every N turns (0 = disable)
NOTIFY_STATS_EVERY_N_TURNS=20

# Notify a lost combo only if it was at least N (0 = never)
NOTIFY_COMBO_BREAK_MIN=50
```

Notification events:

| Event | Content |
|-------|---------|
| Session start | Agent name, resumed turn/combo |
| Periodic stats (every N turns) | Score read on screen, % of record, points gained since last report, points/min, combo current/max, combos lost, lines, clear rate, grid fill, thinking time |
| **New record** | Once, when the score passes the best score shown at the start |
| Combo lost | When a combo of at least `NOTIFY_COMBO_BREAK_MIN` breaks |
| All Clear | Screenshot captured right after the last piece lands |
| **Revive detected** | Screenshot of the revive screen — action required |
| Ad / interstitial | Screenshot — manual action required |
| Stopped | Reason (manual stop, phone unplugged…) + stats; the game is saved for `--resume` |
| Game over | Final score (record or not), turns, duration, full stats + screenshot |

> **Note:** `.env` is gitignored and never committed. Notifications use only Python stdlib (`urllib`, `uuid`) — no external packages required.

## Agents

| Agent | File | Strategy |
|-------|------|----------|
| **Heuristique** | `agents/heuristic_agent.py` | Fast beam search + flood-fill topology analysis |
| **Monte Carlo** | `agents/monte_carlo_agent.py` | Expectimax with sampled future piece distributions |
| **Hybride AlphaZero** | `agents/hybrid_alphazero_agent.py` | DFS + trained MaskablePPO value critic |
| **Elite DFS** | `agents/elite_search_agent.py` | DFS scored by connectivity and killer-shape avoidance |
| **Tacticien v8** | `agents/master_tactician_agent.py` | Full heuristic suite: density, hole penalty, topology, combo/MSLC-aware |
| **Grand Maître** ⭐ | `agents/grandmaster_agent.py` | Bitboard search over every piece order and placement + expectimax over the next pieces, weights tuned by simulation |

> **Recommended:** Grand Maître. How it works:
> 1. The grid is a 64-bit integer: testing, placing and clearing a piece are a few bit operations, so it can afford to enumerate every order and every placement of the 3 pieces (identical states are merged, a wide beam keeps the best between two pieces).
> 2. The best end-of-turn grids get a fine evaluation: probability that a random piece no longer fits, room left for the big pieces (3x3, 1x5, 2x3…), cells only tiny pieces can fill, empty/filled transitions, lines ready to clear.
> 3. Combo-aware: the game pays each clear in proportion to the combo counter, so a streak of N clears is worth ~N². Breaking a streak costs in proportion to its size. It plans with the combo window observed on the phone (4 placements without a clear break the streak, `AGENT_COMBO_WINDOW` in `config.py`). If you ever see a streak break after only 3, set it to 3: planning with 4 in a game that breaks at 3 loses ~80 % of points, while planning with 3 in a game that breaks at 4 costs ~25 %.
> 4. As soon as the grid holds 12+ blocks, the best candidates are compared by **expectimax**: random next trios are drawn and played out; a trio that cannot be placed counts as death.
>
> Thinking time ≈ 0.7 s per turn on average (capped at 3 s for the expectimax).

## Offline benchmark & tuning

`tools/benchmark.py` plays full games without a phone. Pieces are drawn uniformly at random
from the real shape set recognized by the vision (17 families, 46 orientations) **with no
help at all** (no guarantee they fit) — harsher than the real game, so an agent that survives
here survives on the phone. Same seed = same pieces for every agent; every move is checked
against the rules independently of the agent.

```bash
python tools/benchmark.py --agent grandmaster tacticien --games 96 --max-turns 300
python tools/benchmark.py --agent grandmaster --weights '{"la_samples": 20}'   # try a setting
python tools/tune.py --objective score --max-turns 300 --gens 12 --pop 16 --games 48
```

Use `--procs N` to run fewer games in parallel if the machine is short on RAM.

Score model (`clear_points` in `tools/benchmark.py`): 10 points per cleared cell × combo
counter. Checked against in-game observations (3 lines at combo 4: game +952, model 960;
2 lines at combo 8: game +1078, model 1280). The exact formula is not published.

Measured results (harsh random pieces, same games for each line):

| Agent | Games | Avg survival (turns) | Avg points / 300 turns | Median points | Avg max combo | Time / turn |
|-------|-------|----------------------|------------------------|---------------|---------------|-------------|
| Tacticien v8 | 24 | 29 | – | – | 34 | 1.8 s |
| Grand Maître, first version, no expectimax | 24 | 72 | – | – | 80 | 0.04 s |
| Grand Maître, tuned weights, no expectimax | 96 | 87 | 0.90 M | 0.27 M | 112 | 0.03 s |
| Grand Maître, expectimax from 22 blocks | 96 | 125 | 1.52 M | 0.73 M | 146 | 0.26 s |
| **Grand Maître, expectimax from 12 blocks (default)** | 96 | **157** | **2.55 M** | **1.40 M** | **207** | 0.68 s |
| Grand Maître, expectimax from 12 blocks, 20 trios | 96 | 160 | 2.67 M | 1.81 M | 210 | 2.0 s |

Same 96 games, agent planning with a combo window of 3 instead of 4 (game breaks at 4): 142 turns,
1.92 M average / 1.09 M median points — hence the default of 4.

## Project Structure

```
BlockBlast-AI-Autopilot/
├── run_autopilot.py                    # Main entry point — autopilot loop
├── .env                                # Notification credentials (gitignored, create from .env.example)
├── autopilot/
│   ├── config.py                       # ← Edit this to calibrate your device
│   ├── vision.py                       # OpenCV screen capture & grid/piece extraction
│   ├── planner.py                      # DFS + beam search planning engine
│   ├── control.py                      # scrcpy touch control (drag, tap, revive)
│   ├── scrcpy_client.py                # Minimal scrcpy client (video + touch), Android 14+ compatible
│   ├── scrcpy-server                   # Official scrcpy server v4.1 (Apache 2.0), pushed to the phone
│   ├── score_reader.py                 # Reads score / best score from the screen
│   ├── digits.npz                      # Digit templates for score_reader
│   └── notifier.py                     # Optional Discord/Telegram notifications
├── agents/
│   ├── grandmaster_agent.py            # Recommended agent (Grand Maître)
│   ├── master_tactician_agent.py
│   ├── heuristic_agent.py
│   ├── monte_carlo_agent.py
│   ├── hybrid_alphazero_agent.py
│   ├── elite_search_agent.py
│   └── models/
│       └── final_masked_ppo_model.zip  # Pre-trained PPO model for HybridAlphaZero
├── blockblast_game/                    # Game engine (Pygame visualization + state logic)
│   ├── game_env.py
│   ├── game_renderer.py
│   ├── game_state.py
│   └── Assets/
├── calibration/
│   ├── get_coords.py                   # Interactive coordinate finder
│   ├── calibrate_opencv.py             # Test grid extraction
│   └── calibrate_drag.py               # Test drag gestures
├── tools/
│   ├── benchmark.py                    # Offline games: compare agents (no phone needed)
│   ├── tune.py                         # Tune Grand Maître weights by simulation
│   └── build_digit_templates.py        # Rebuild digits.npz from annotated screenshots
├── docs/AGENT_RESEARCH.md              # Research notes, measurements and training plan
├── logs/                               # Per-session logs + JSONL of real turns (gitignored)
└── tests/                              # Offline tests (python -m pytest tests)
```

## Troubleshooting

**No Android device detected**
- Make sure USB Debugging is enabled and the device is authorized (`adb devices`)
- Try `adb kill-server && adb start-server`

**Grid not detected / wrong coordinates**
- Run `calibration/get_coords.py` to re-measure grid and slot coordinates
- Adjust `GRID_BRIGHTNESS_THRESHOLD` in `config.py` if cells are misclassified

**Drags land in the wrong place**
- Run `calibration/calibrate_drag.py` and adjust `DRAG_GAIN_X/Y` in `config.py`

**Revive screen not dismissed**
- Adjust `REVIVE_PX1_X/Y` and `REVIVE_CLICK_X/Y` in `config.py`

**Score shows "(estime)" instead of "(lu)"**
- The score could not be read (other screen, new font). Take screenshots with `adb exec-out screencap -p > cap.png` and run `python tools/build_digit_templates.py cap.png:<score>:<best> ...`

**Antivirus flags `notifier.py`**
- This is a false positive: the file sends HTTP notifications using only stdlib, with no screen capture of its own. Add the project folder to your AV exclusions.

## License

MIT
