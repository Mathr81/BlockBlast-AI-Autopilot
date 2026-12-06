"""
run_autopilot.py — Orchestre la boucle principale de l'autopilote Block Blast.

Usage :
    python run_autopilot.py [--agent 1-7] [--no-pygame] [--speed fast|normal|slow]


Structure du projet :
    run_autopilot.py        ← CE FICHIER (boucle principale, rarement modifié)
    autopilot/
        config.py           ← TOUS les paramètres à ajuster (écran, timing, beam, combo)
        vision.py           ← Extraction OpenCV (grille + pièces)
        planner.py          ← Planificateur DFS + beam search
        control.py          ← Contrôle scrcpy (drag, tap, revive, skin)
    agents/
        master_tactician_agent.py  ← Agent principal (heuristiques, évaluation)
"""
import argparse
from collections import Counter, deque
import glob
import json
import os
import re
import sys
import time
import cv2
import numpy as np
import pygame
import logging

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from autopilot.config import (
    ENABLE_LOGGING, LOG_DIR,
    GRID_RESCAN_FREQUENCY,
    ANIMATION_DELAY_ALL_CLEAR, ANIMATION_DELAY_CLEARED, ANIMATION_DELAY_NORMAL,
    MAX_DETECTION_RETRIES, DETECTION_RETRY_DELAY,
    PREVIEW_DELAY, DELAY_AFTER_SWIPE, SHORT_INTER_MOVE_DELAY,
    GRID_X, GRID_Y, GRID_W, GRID_H,
    ANDROID_COMBO_WINDOW,
    GRID_VALIDATION_MAX_MISMATCH, GRID_FULL_CHECK_EVERY, PYGAME_DARK_MODE,
)
from autopilot.vision import (
    capture_and_extract, shapes_are_valid,
    get_trimmed_shape_form, extract_grid, extract_cells, fits_anywhere, game_over_possible,
)
from autopilot.planner import (
    clear_points, combo_offset, plan_entire_turn_sequence, simulate_local_placement,
)
from autopilot.score_reader import read_scores
from autopilot.control import (
    check_revive, handle_revive, background_changed, find_play_button, send_tap,
    execute_move,
)
from blockblast_game.game_env import BlockGameEnv
from autopilot.notifier import (
    notify_session_start, notify_game_over, notify_session_stopped,
    notify_all_clear, notify_periodic_stats, notify_new_record, notify_combo_broken,
    notify_ad_detected, notify_revive_detected,
)

RUN_ID = time.strftime("%Y%m%d_%H%M%S")
LOG_FILE_PATH = os.path.join(SCRIPT_DIR, LOG_DIR, f"session_{RUN_ID}.log")
TURNS_FILE_PATH = os.path.join(SCRIPT_DIR, LOG_DIR, f"turns_{RUN_ID}.jsonl")
RESUME_PATH = os.path.join(SCRIPT_DIR, LOG_DIR, "resume.json")
OLD_LOG_PATH = os.path.join(SCRIPT_DIR, "blockblast_autopilot.log")  # journal d'avant logs/


def load_resume_state():
    """(état, source) de la partie à reprendre, ou (None, raison).

    resume.json (écrit après chaque pose) en priorité ; sinon combo / MSLC / compteurs
    reconstruits depuis le journal texte le plus récent (sessions d'avant --resume).
    """
    if os.path.isfile(RESUME_PATH):
        with open(RESUME_PATH, encoding="utf-8") as f:
            return json.load(f), "resume.json"
    logs = [p for p in glob.glob(os.path.join(SCRIPT_DIR, LOG_DIR, "session_*.log")) + [OLD_LOG_PATH]
            if os.path.isfile(p)]
    if not logs:
        return None, "aucune sauvegarde ni journal"
    path = max(logs, key=os.path.getmtime)
    st = {"turn": 0, "max_combo": 0, "total_clearings": 0, "combos_broken": 0}
    over = False
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = re.search(r"Fin tour (\d+) \| Combo=(\d+) \| MSLC=(\d+)", line)
            if m:
                st["turn"], st["current_combo"], st["mslc"] = map(int, m.groups()); over = False
            m = re.search(r"\[OK\] (\d+) ligne\(s\) -> Combo=(\d+)", line)
            if m:
                st["total_clearings"] += int(m[1]); st["max_combo"] = max(st["max_combo"], int(m[2]))
            if "[X] Combo" in line:
                st["combos_broken"] += 1
            if "[-] Defaite" in line:
                over = True
    name = os.path.basename(path)
    if over:
        return None, f"la partie de {name} est terminee"
    if not st["turn"]:
        return None, f"aucun tour termine dans {name}"
    return st, name


def _encode_jpg(frame) -> bytes | None:
    """Encode un frame OpenCV en JPEG bytes pour les notifications."""
    if frame is None:
        return None
    try:
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
        return bytes(buf) if ok else None
    except Exception:
        return None


_SPEED_PRESETS = {
    "fast": dict(
        ANIMATION_DELAY_NORMAL=0.5, ANIMATION_DELAY_CLEARED=1.0,
        ANIMATION_DELAY_ALL_CLEAR=2.0, DELAY_AFTER_SWIPE=0.05,
        SHORT_INTER_MOVE_DELAY=0.02,
    ),
    "slow": dict(
        ANIMATION_DELAY_NORMAL=2.0, ANIMATION_DELAY_CLEARED=3.5,
        ANIMATION_DELAY_ALL_CLEAR=5.0, DELAY_AFTER_SWIPE=0.30,
        SHORT_INTER_MOVE_DELAY=0.10,
    ),
}


# ── CLI ──────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(description="Block Blast Autopilot")
    p.add_argument("--agent", type=int, choices=range(1, 8), metavar="1-7",
                   help="Agent (1=Heuristique, 2=Monte Carlo, 3=AlphaZero, "
                        "4=Elite DFS, 5=Tacticien, 6=Grand Maitre, "
                        "7=Grand Maitre v2 [recommande])")
    p.add_argument("--no-pygame", dest="no_pygame", action="store_true",
                   help="Desactiver la fenetre Pygame")
    p.add_argument("--speed", choices=["fast", "normal", "slow"], default=None,
                   help="Preset timing : fast=animations reduites, slow=securise")
    p.add_argument("--resume", action="store_true",
                   help="Reprendre la partie sauvegardee (combo, MSLC, stats, graphiques)")
    p.add_argument("--auto-restart", action="store_true",
                   help="Relance une nouvelle partie apres chaque fin de partie, sans fin "
                        "(Revive ignore). Demande --agent.")
    p.add_argument("--dump-frames", type=int, default=0, metavar="N",
                   help="Dev : enregistre N images de la grille prises pendant les attentes "
                        "(logs/frames_*), pour regler la vision")
    args = p.parse_args()
    if args.auto_restart and args.agent is None:
        p.error("--auto-restart demande --agent (pas de menu entre deux parties)")
    return args


def _apply_speed(speed: str) -> None:
    global ANIMATION_DELAY_NORMAL, ANIMATION_DELAY_CLEARED, ANIMATION_DELAY_ALL_CLEAR
    global DELAY_AFTER_SWIPE, SHORT_INTER_MOVE_DELAY
    if speed in _SPEED_PRESETS:
        d = _SPEED_PRESETS[speed]
        ANIMATION_DELAY_NORMAL    = d["ANIMATION_DELAY_NORMAL"]
        ANIMATION_DELAY_CLEARED   = d["ANIMATION_DELAY_CLEARED"]
        ANIMATION_DELAY_ALL_CLEAR = d["ANIMATION_DELAY_ALL_CLEAR"]
        DELAY_AFTER_SWIPE         = d["DELAY_AFTER_SWIPE"]
        SHORT_INTER_MOVE_DELAY    = d["SHORT_INTER_MOVE_DELAY"]
        logging.info(f"[*] Preset vitesse '{speed}' applique.")


# ── Logger ───────────────────────────────────────────────────────────
def setup_logger(append=False):
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    logger.handlers = []
    fmt = logging.Formatter('%(asctime)s [%(levelname)s] %(message)s',
                             datefmt='%Y-%m-%d %H:%M:%S')
    if ENABLE_LOGGING:
        os.makedirs(os.path.dirname(LOG_FILE_PATH), exist_ok=True)
        fh = logging.FileHandler(LOG_FILE_PATH, mode='a' if append else 'w', encoding='utf-8')
        fh.setFormatter(fmt); logger.addHandler(fh)
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(logging.Formatter('%(message)s')); logger.addHandler(ch)


# ── Pygame ───────────────────────────────────────────────────────────
class DummyShape:
    def __init__(self, form): self.form = form; self.color = (252, 48, 28)

def sync_virtual_env_state(env, grid, shapes, preview_data=None):
    pg = [[(62, 181, 208) if c else 0 for c in row] for row in grid]
    p_idx = -1
    if preview_data:
        sf, pr, pc, p_idx = preview_data
        for i, row_f in enumerate(sf):
            for j, cell in enumerate(row_f):
                if cell and 0 <= pr+i < 8 and 0 <= pc+j < 8:
                    pg[pr+i][pc+j] = (255, 191, 0)
    env.game_state.grid = pg
    env.game_state.current_shapes = []
    for si, s5 in enumerate(shapes):
        if preview_data and si == p_idx:
            env.game_state.current_shapes.append(0); continue
        if np.any(s5):
            ar = np.any(s5, axis=1); ac = np.any(s5, axis=0)
            env.game_state.current_shapes.append(
                DummyShape(s5[:np.where(ar)[0][-1]+1,
                             :np.where(ac)[0][-1]+1].tolist()))
        else:
            env.game_state.current_shapes.append(0)

def update_title(agent_name, paused, combo, mslc, turn=0, max_combo=0):
    try:
        st = "PAUSE" if paused else "RUN"
        pygame.display.set_caption(
            f"BlockBlast v8 [{agent_name}] {st} | Tour {turn} | Combo={combo} "
            f"(max {max_combo}) MSLC={mslc}")
    except Exception: pass

def update_hud(env, score, combo, msg=None, best=None):
    """Recopie score / record / combo dans l'état affiché par la fenêtre Pygame."""
    gs = env.game_state
    gs.score = score
    if best is not None:
        gs.highest_score = best  # record lu à l'écran = référence
    if score > gs.highest_score:
        gs.highest_score = score; gs.save_score(score)
    if msg:
        gs.combos[0].insert(-1, msg); gs.combos[0] = gs.combos[0][-8:]
    gs.combos[1] = combo; gs.combos[0][-1] = f"COMBO {combo}"


# ── Sélection agent ──────────────────────────────────────────────────
def select_agent(agent_id: int | None = None):
    os.system('cls' if os.name == 'nt' else 'clear')
    print("=" * 60)
    print("  BLOCK BLAST AUTOPILOT v8")
    print("=" * 60)
    print("1. Agent Heuristique")
    print("2. Agent Monte Carlo")
    print("3. Agent Hybride AlphaZero")
    print("4. Agent Elite DFS")
    print("5. Agent Tacticien v8")
    print("6. Agent Grand Maitre")
    print("7. Agent Grand Maitre v2 (pieces reelles)  [RECOMMANDE]")
    print("=" * 60)
    ppo = os.path.join(SCRIPT_DIR, "agents", "models", "final_masked_ppo_model.zip")

    def _load(c):
        if c == 1:
            from agents.heuristic_agent import HeuristicSearchAgent
            return HeuristicSearchAgent(), "Heuristique"
        if c == 2:
            from agents.monte_carlo_agent import MonteCarloExpectimaxAgent
            return MonteCarloExpectimaxAgent(sample_size=12), "Monte Carlo"
        if c == 3:
            from agents.hybrid_alphazero_agent import HybridAlphaZeroAgent
            return HybridAlphaZeroAgent(model_path=ppo, sample_size=12), "Hybride AlphaZero"
        if c == 4:
            from agents.elite_search_agent import EliteSearchAgent
            return EliteSearchAgent(), "Elite DFS"
        if c == 5:
            from agents.master_tactician_agent import MasterTacticianAgent
            return MasterTacticianAgent(sample_size=16), "Tacticien Personnalise"
        if c == 6:
            from agents.grandmaster_agent import GrandmasterAgent
            return GrandmasterAgent(), "Grand Maitre"
        if c == 7:
            from agents.grandmaster_agent import WEIGHTS_V2, GrandmasterAgent
            return GrandmasterAgent(weights=WEIGHTS_V2), "Grand Maitre"
        return None

    if agent_id is not None:
        result = _load(agent_id)
        if result:
            print(f"Agent selectionne via CLI : {result[1]}")
            return result

    while True:
        c = input("\nVotre choix (1-7) : ").strip()
        try:
            result = _load(int(c))
            if result:
                return result
        except (ValueError, TypeError):
            pass
        print("Choix invalide.")


# ── Utilitaires ──────────────────────────────────────────────────────
def log_state(turn, grid, shapes, combo, mslc):
    gs = "".join("  " + " ".join("■" if c else "·" for c in row) + "\n" for row in grid)
    ss = ""
    for i, s in enumerate(shapes):
        if np.any(s):
            f = get_trimmed_shape_form(s)
            ss += f"  Slot {i+1}:\n" + "".join(
                f"    {' '.join('■' if c else '·' for c in r)}\n" for r in f)
        else:
            ss += f"  Slot {i+1}: [Vide]\n"
    logging.info(f"\n--- TOUR {turn} | Combo={combo} | MSLC={mslc} ---\n"
                 f"Grille:\n{gs}Pieces:\n{ss}" + "-"*40)

def log_defeat(grid, shapes, active_shapes):
    gs = "".join("  " + " ".join("■" if c else "·" for c in r) + "\n" for r in grid)
    lines = ["\n" + "="*50 + " GAME OVER " + "="*50, gs]
    all_blocked = True
    for si, form in active_shapes:
        fits = fits_anywhere(grid, form)
        if fits: all_blocked = False
        lines.append(f"  Slot {si+1}: {'BLOQUEE' if not fits else 'Inserable seule'}")
    lines.append("[Conclusion] " + (
        "Blocage absolu." if all_blocked and active_shapes else "Blocage sequentiel."))
    logging.info("\n".join(lines))

def log_revive_pause():
    logging.info("\n" + "="*80)
    logging.info("[PAUSE] PUB REVIVE. Fermez-la puis ESPACE/P (ou ENTREE avec --no-pygame).")
    logging.info("="*80 + "\n")

def toggle_theme(env):
    """Touche D : bascule la fenêtre entre thème sombre et clair."""
    env.renderer.toggle_theme(); env.render()


DUMP = {"left": 0, "n": 0}  # --dump-frames


def dump_frame(sc, expect, seen, tag, **info):
    """Dev (--dump-frames N) : enregistre la grille vue pendant une attente + ce qui était attendu."""
    if DUMP["left"] <= 0:
        return
    DUMP["left"] -= 1; DUMP["n"] += 1
    d = os.path.join(SCRIPT_DIR, LOG_DIR, f"frames_{RUN_ID}")
    os.makedirs(d, exist_ok=True)
    name = f"{DUMP['n']:03d}_{tag}.jpg"
    cv2.imwrite(os.path.join(d, name), sc[GRID_Y:GRID_Y + GRID_H, GRID_X:GRID_X + GRID_W],
                [cv2.IMWRITE_JPEG_QUALITY, 92])
    rows = lambda g: ["".join(str(int(v > 0)) for v in r) for r in np.asarray(g)]
    with open(os.path.join(d, "index.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(dict(file=name, tag=tag, expect=rows(expect), seen=rows(seen), **info)) + "\n")


def screen_settled(expect_grid, need_hand, allow_extra=False):
    """Renvoie ready(sc) : une clé de l'écran s'il montre la grille attendue (et une main complète
    et valide si need_hand), sinon None. Animations finies = même clé sur plusieurs images.
    allow_extra : des blocs vus là où on attend du vide (effacement en cours) sont tolérés ;
    une case attendue pleine vue vide ne l'est jamais. Un texte par-dessus (« Combo N ») ne
    compte ni comme bloc en trop, ni comme case manquante (vision.extract_cells)."""
    expect = np.asarray(expect_grid, dtype=np.int8) > 0

    def ready(sc):
        _, shapes, _ = capture_and_extract(sc)
        seen, block = extract_cells(sc[GRID_Y:GRID_Y + GRID_H, GRID_X:GRID_X + GRID_W])
        missing, extra = int(np.sum(expect & ~seen)), int(np.sum(block & ~expect))
        ready.looks += 1
        if (missing or extra) and ready.looks in (2, 4):
            dump_frame(sc, expect, seen, "tour", look=ready.looks, missing=missing, extra=extra)
        if missing:
            ready.why[f"{missing} manquante(s)"] += 1
            return None
        if extra and not allow_extra:
            ready.why[f"{extra} en trop"] += 1
            return None
        if need_hand and not all(np.any(x) for x in shapes):
            ready.why["main incomplete"] += 1
            return None
        if need_hand and not shapes_are_valid(shapes):
            ready.why["piece invalide"] += 1
            return None
        key = b"".join(np.asarray(x, dtype=np.int8).tobytes() for x in shapes)
        ready.why["ok" if not extra else f"ok ({extra} en trop)"] += 1
        if ready.key is not None and key != ready.key:
            ready.why["main qui bouge"] += 1
        ready.key, ready.extra = key, extra
        return key
    ready.why = Counter()  # pour le log de dev : pourquoi l'écran n'était pas prêt
    ready.key, ready.extra, ready.looks = None, 0, 0
    return ready


# Après un effacement, la pièce suivante n'est posée que lorsque ses cases cibles paraissent
# vides à l'écran (animation d'effacement finie là où elle va), au plus tard ce délai après
# l'effacement. Avant : 0,6 s à l'aveugle (une pose refusée au tour 313 du 6/12, partie perdue).
CLEAR_SETTLE_MAX = 1.5


def targets_free(form, row, col, expect=None):
    """ready(sc) pour smart_sleep : une clé quand aucune des cases où la pièce va être posée
    ne montre de bloc (un bloc en cours d'effacement compte, un texte par-dessus non), sinon None."""
    cells = [(row + i, col + j) for i, r in enumerate(form) for j, v in enumerate(r) if v]

    def ready(sc):
        grid, block = extract_cells(sc[GRID_Y:GRID_Y + GRID_H, GRID_X:GRID_X + GRID_W])
        lit = sum(int(block[r][c]) for r, c in cells)  # un texte par-dessus ne fait pas attendre
        ready.why["ok" if not lit else f"{lit} visee(s) encore pleine(s)"] += 1
        ready.looks += 1
        if lit and ready.looks in (2, 5) and expect is not None:
            dump_frame(sc, expect, grid, "pose", look=ready.looks, lit=lit, targets=cells)
        return None if lit else b"ok"
    ready.why = Counter()
    ready.looks = 0
    return ready


AUTO = {"on": False}  # --auto-restart : pas de Revive (pub), relance après chaque fin de partie


def play_again(client, timeout=60.0):
    """Fin de partie (--auto-restart) : touche « rejouer » dès qu'il s'affiche, puis attend le fond
    de la partie. False si cet écran ne vient pas (Revive bloqué, pub, menu inconnu)."""
    t0, t_tap = time.perf_counter(), None
    while time.perf_counter() - t0 < timeout:
        raw = client.last_frame
        if raw is not None:
            sc = cv2.resize(raw, (1084, 2412))
            if t_tap is not None and not background_changed(sc):
                return True
            btn = find_play_button(sc)
            if btn and (t_tap is None or time.perf_counter() - t_tap > 3.0):  # tap pas pris : encore
                logging.info(f"[AUTO] Bouton rejouer en {btn} : nouvelle partie.")
                send_tap(client, *btn); t_tap = time.perf_counter()
        time.sleep(0.3)
    return False


def smart_sleep(client, delay, agent_name, use_pygame=True, grid=None, env=None,
                ready=None, min_delay=0.3, stable=2):
    """Attend en surveillant Revive et les touches Pygame. Avec ready : s'arrête avant `delay`
    dès que ready(image) renvoie la même clé non nulle sur `stable` images de suite ("READY")."""
    start = time.perf_counter()
    last_key, same = None, 0
    while time.perf_counter() - start < delay:
        if use_pygame:
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT: raise KeyboardInterrupt
                if ev.type == pygame.KEYDOWN:
                    if ev.key in (pygame.K_p, pygame.K_SPACE) or ev.unicode.lower() == 'p':
                        return "PAUSED"
                    if env is not None and (ev.key == pygame.K_d or ev.unicode.lower() == 'd'):
                        toggle_theme(env)
        raw = client.last_frame
        if raw is not None:
            sc = cv2.resize(raw, (1084, 2412))
            if not AUTO["on"] and check_revive(sc) and game_over_possible(grid):
                logging.info("[REVIVE] Detecte pendant l'attente !")
                handle_revive(client); log_revive_pause(); return "REVIVED"
            if ready is not None and time.perf_counter() - start >= min_delay:
                key = ready(sc)
                same = same + 1 if key is not None and key == last_key else (1 if key is not None else 0)
                last_key = key
                if same >= stable:
                    return "READY"
        time.sleep(0.08 if ready is not None else 0.15)
    return "NORMAL"


# ── MAIN ─────────────────────────────────────────────────────────────
def main(new_game=False):
    """Une partie. new_game : partie suivante de --auto-restart (nouveaux journaux, pas de reprise).
    Renvoie "restart" si une nouvelle partie a été lancée sur le téléphone."""
    global RUN_ID, LOG_FILE_PATH, TURNS_FILE_PATH
    args = parse_args()
    AUTO["on"] = args.auto_restart
    if new_game:
        RUN_ID = time.strftime("%Y%m%d_%H%M%S")
        LOG_FILE_PATH = os.path.join(SCRIPT_DIR, LOG_DIR, f"session_{RUN_ID}.log")
        TURNS_FILE_PATH = os.path.join(SCRIPT_DIR, LOG_DIR, f"turns_{RUN_ID}.jsonl")
    resume, resume_src = load_resume_state() if args.resume and not new_game else (None, None)
    if resume and resume.get("run_id"):  # même partie -> on continue les mêmes journaux
        RUN_ID = resume["run_id"]
        LOG_FILE_PATH = os.path.join(SCRIPT_DIR, LOG_DIR, f"session_{RUN_ID}.log")
        TURNS_FILE_PATH = os.path.join(SCRIPT_DIR, LOG_DIR, f"turns_{RUN_ID}.jsonl")
    setup_logger(append=bool(resume))
    if args.resume and not resume and not new_game:
        logging.warning(f"[!] Rien a reprendre ({resume_src}) : nouvelle partie.")
    elif not args.resume and os.path.isfile(RESUME_PATH):
        logging.info("[i] Une partie sauvegardee existe : --resume pour la reprendre "
                     "(sinon elle sera remplacee).")

    if args.speed:
        _apply_speed(args.speed)
    DUMP["left"] = max(0, args.dump_frames)

    agent, agent_name = select_agent(args.agent)
    use_pygame = not args.no_pygame

    logging.info("[*] Connexion ADB / Scrcpy...")
    from adbutils import adb
    from autopilot.scrcpy_client import Client as ScrcpyClient
    devices = adb.device_list()
    if not devices:
        import subprocess
        raw = subprocess.run(["adb", "devices"], capture_output=True, text=True).stdout
        if "unauthorized" in raw:
            logging.error("[!] Appareil detecte mais non autorise.")
            logging.error("    → Deverrouillez le telephone et acceptez 'Autoriser le debogage USB'.")
            logging.error("    → Cochez 'Toujours autoriser' puis relancez.")
        else:
            logging.error("[!] Pas d'appareil Android detecte.")
            logging.error("    → Verifiez le cable USB et que le debogage USB est active.")
        return

    client = ScrcpyClient(devices[0], max_fps=30)
    try:
        client.start(threaded=True)
    except ConnectionError as e:
        logging.error(f"[!] Serveur scrcpy : {e}"); client.stop(); return
    retries = 30
    while client.last_frame is None and retries > 0:
        time.sleep(0.1); retries -= 1
    if client.last_frame is None:
        logging.error("[!] Pas de flux video."); client.stop(); return

    logging.info(f"[+] {client.device_name} {client.resolution} | Agent: {agent_name}")
    logging.info("  R = Re-scan | ESPACE/P = Pause | D = Theme clair/sombre\n")
    notify_session_start(agent_name, f"tour {resume['turn']}, combo {resume.get('current_combo', 0)}"
                                     if resume else None)

    if use_pygame:
        env = BlockGameEnv(render_mode="human")
    else:
        env = BlockGameEnv(render_mode=None)
    env.reset(); time.sleep(1.0)
    if use_pygame:
        env.renderer.enable_stats_panel()
        env.renderer.set_theme("dark" if PYGAME_DARK_MODE else "light")

    session_start = time.perf_counter()
    turn = 0; persisted_grid = None; manual_rescan = False; is_paused = False
    last_had_clears = False; last_had_all_clear = False
    last_clear_t = None       # instant du dernier efface (attente avant la pose suivante)
    current_combo = 0  # cumul de LIGNES effacees consecutivement (+=cleared par piece)
    mslc = 0           # blocs poses sans effacer, transmis entre tours
    max_combo = 0; total_clearings = 0
    score_est = 0       # barème du simulateur (clear_points), gardé pour le recaler sur le vrai
    real_score = real_best = None   # lus à l'écran (autopilot/score_reader.py)
    hist = {"score": [], "combo": [], "gain": []}
    recent_recs = deque(maxlen=11); last_off = None  # contrôle du combo par le score lu
    low_reads = 0  # lectures de suite très en dessous du score : 2 = nouvelle partie
    fast_hits = 0  # tours de suite où le score fait croire à un combo effondré
    moves = clear_moves = combos_broken = think_n = 0; think_total = think_max = 0.0
    best_before = None; record_notified = False  # record au début de la partie (notif « record »)
    if resume:
        g = resume.get
        turn, current_combo, mslc = g("turn", 0), g("current_combo", 0), g("mslc", 0)
        max_combo, total_clearings, combos_broken = g("max_combo", 0), g("total_clearings", 0), g("combos_broken", 0)
        score_est, real_score, real_best = g("score_est", 0), g("real_score"), g("real_best")
        best_before, record_notified = g("best_before"), g("record_notified", False)
        moves, clear_moves = g("moves", 0), g("clear_moves", 0)
        think_total, think_n, think_max = g("think_total", 0.0), g("think_n", 0), g("think_max", 0.0)
        hist = g("hist") or hist
        session_start -= g("elapsed", 0)  # la durée de la partie continue
        logging.info(f"[REPRISE] {resume_src} : tour {turn}, combo {current_combo}, MSLC {mslc}")

    def shown_score():
        return real_score if real_score is not None else score_est

    def session_stats():
        """Chiffres clés de la partie (panneau Pygame + notifications)."""
        el = time.perf_counter() - session_start
        score = shown_score()
        gained = score - (hist["score"][0] if hist["score"] else 0)
        return dict(turn=turn, elapsed=el, score=score, score_read=real_score is not None,
                    best=real_best, gained=gained, ppm=int(gained / max(el / 60, 1e-9)),
                    combo=current_combo, max_combo=max_combo, broken=combos_broken,
                    lines=total_clearings, clear_rate=100 * clear_moves / max(1, moves),
                    think_avg=think_total / max(1, think_n), think_max=think_max,
                    filled=int(np.sum(persisted_grid)) if persisted_grid is not None else 0)

    def save_state(mslc_now):
        """De quoi reprendre la partie avec --resume ; réécrit après chaque pose."""
        st = dict(run_id=RUN_ID, saved_at=time.strftime("%Y-%m-%d %H:%M:%S"), turn=turn,
                  current_combo=current_combo, mslc=mslc_now, max_combo=max_combo,
                  total_clearings=total_clearings, combos_broken=combos_broken,
                  score_est=score_est, real_score=real_score, real_best=real_best,
                  best_before=best_before, record_notified=record_notified,
                  moves=moves, clear_moves=clear_moves, think_total=think_total,
                  think_n=think_n, think_max=think_max, hist=hist,
                  elapsed=time.perf_counter() - session_start)
        try:
            os.makedirs(os.path.dirname(RESUME_PATH), exist_ok=True)
            with open(RESUME_PATH + ".tmp", "w", encoding="utf-8") as f:
                json.dump(st, f)
            os.replace(RESUME_PATH + ".tmp", RESUME_PATH)  # jamais de fichier à moitié écrit
        except OSError as e:  # disque plein... : la partie continue, seule la sauvegarde manque
            logging.warning(f"[!] Sauvegarde impossible ({e.strerror}) : la partie continue.")

    def refresh_panel():
        """Panneau de droite de la fenêtre Pygame : chiffres clés + graphiques."""
        st = session_stats()
        last = hist["gain"][-20:]
        env.renderer.stats = [
            ("Score" + (" (lu)" if st["score_read"] else " (estime)"), st["score"]),
            ("Record", st["best"] if st["best"] is not None else env.game_state.highest_score),
            ("Tour", turn),
            ("Duree", time.strftime("%H:%M:%S", time.gmtime(st["elapsed"]))),
            ("Points / min", st["ppm"]),
            ("Points / tour (20 der.)", int(sum(last) / max(1, len(last)))),
            ("Combo / max", f"{current_combo} / {max_combo}"),
            ("Combos casses", combos_broken),
            ("Lignes effacees", total_clearings),
            ("Coups qui effacent", f"{st['clear_rate']:.0f} %"),
            ("Reflexion moy / max", f"{st['think_avg']:.2f} / {think_max:.2f} s"),
            ("Cases pleines", st["filled"]),
        ]
        env.renderer.series = {
            "Score": (hist["score"], (52, 120, 200)),
            "Combo": (hist["combo"], (230, 140, 30)),
            "Points par tour": (hist["gain"], (60, 170, 90)),
        }
    def restart_or_stop():
        """Après une fin de partie : "restart" si --auto-restart a relancé une partie, sinon None."""
        if not AUTO["on"]:
            return None
        if play_again(client):
            return "restart"
        logging.error("[AUTO] Ecran de fin sans bouton rejouer reconnu : arret.")
        raw = client.last_frame
        notify_ad_detected(turn, _encode_jpg(cv2.resize(raw, (1084, 2412))) if raw is not None else None)
        return None

    outcome = None  # "restart" : main() rejoue une partie (--auto-restart)
    consecutive_detection_failures = 0
    hand_left = False  # le dernier plan n'a pas pu poser toute la main : fin de partie probable
    game_over_notified = False
    stop_reason = "arret manuel"
    screenshot = None

    try:
        while True:
            if not client.alive:
                stop_reason = "flux video perdu"
                logging.error("[!] Flux video perdu (telephone debranche ?).")
                break
            if use_pygame:
                for ev in pygame.event.get():
                    if ev.type == pygame.QUIT: raise KeyboardInterrupt
                    if ev.type == pygame.KEYDOWN:
                        if ev.key == pygame.K_r or ev.unicode.lower() == 'r':
                            manual_rescan = True; logging.info("[!] Re-scan force.")
                        if ev.key == pygame.K_d or ev.unicode.lower() == 'd':
                            toggle_theme(env)
                        if ev.key in (pygame.K_p, pygame.K_SPACE) or ev.unicode.lower() == 'p':
                            is_paused = not is_paused
                            logging.info("[PAUSE]" if is_paused else "[REPRISE]")

            if use_pygame:
                update_title(agent_name, is_paused, current_combo, mslc, turn, max_combo)
            if is_paused and not use_pygame:
                # Sans fenêtre Pygame, pas de touche ESPACE/P : on reprend via le terminal
                input("[PAUSE] Appuyez sur ENTREE pour reprendre...")
                is_paused = False; logging.info("[REPRISE]")
            if is_paused: time.sleep(0.1); continue

            should_scan = (persisted_grid is None or manual_rescan or
                           (GRID_RESCAN_FREQUENCY > 0 and turn > 0
                            and turn % GRID_RESCAN_FREQUENCY == 0))

            keep_predicted = False
            if should_scan and turn > 0:
                delay = (ANIMATION_DELAY_ALL_CLEAR if last_had_all_clear
                         else ANIMATION_DELAY_CLEARED if last_had_clears
                         else ANIMATION_DELAY_NORMAL)
                # Fin anticipée si la grille prévue et une nouvelle main complète sont stables
                # (pas si des pièces restent en main : la main ne sera pas renouvelée)
                strict = (manual_rescan or last_had_all_clear
                          or (GRID_FULL_CHECK_EVERY > 0 and turn % GRID_FULL_CHECK_EVERY == 0))
                ready = (screen_settled(persisted_grid, need_hand=True, allow_extra=not strict)
                         if persisted_grid is not None and not hand_left else None)
                t_wait = time.perf_counter()
                res = smart_sleep(client, delay, agent_name, use_pygame, persisted_grid, env, ready=ready)
                logging.info(f"[ATTENTE] {time.perf_counter() - t_wait:.2f}s / {delay:.1f}s max"
                             + (" (verif. complete)" if strict else "")
                             + (f" | images: {dict(ready.why)}" if ready is not None else " | sans lecture"))
                # Parti avant la fin des animations : la grille prévue (dont toutes les cases pleines
                # ont été vues) fait foi. Ne pas relire la grille sur une autre image : un texte de
                # combo y a ajouté 6 cases fantômes, sous le seuil de dérive (tour 5 du 6/12, 16:57)
                keep_predicted = res == "READY"
                if res == "PAUSED": is_paused = True; continue
                elif res == "REVIVED":
                    is_paused = True; env.reset(); persisted_grid = None
                    current_combo = 0; mslc = 0
                    _raw = client.last_frame
                    notify_revive_detected(turn, _encode_jpg(cv2.resize(_raw, (1084, 2412))) if _raw is not None else None)
                    continue

            shapes = shape_centers = None; ok = False; game_ended = False

            for _ in range(MAX_DETECTION_RETRIES):
                raw = client.last_frame
                if raw is None: time.sleep(DETECTION_RETRY_DELAY); continue
                screenshot = cv2.resize(raw, (1084, 2412))

                if check_revive(screenshot) and game_over_possible(persisted_grid):
                    if AUTO["on"]:  # pas de Revive (pub) en marche sans fin : fin de partie
                        logging.info("[REVIVE] Ignore (--auto-restart).")
                        game_ended = True; break
                    logging.info("[REVIVE] Detecte !")
                    notify_revive_detected(turn, _encode_jpg(screenshot))
                    handle_revive(client); is_paused = True; log_revive_pause()
                    env.reset(); persisted_grid = None
                    current_combo = 0; mslc = 0; break

                if background_changed(screenshot):
                    # Une pièce ne rentrait plus et aucun Revive (qui remet persisted_grid à None) :
                    # ce fond est l'écran « Best Score / Game Over »
                    # En marche sans fin, l'écran de fin se reconnaît aussi à son bouton « rejouer »
                    if (hand_left and persisted_grid is not None) or (AUTO["on"] and find_play_button(screenshot)):
                        game_ended = True; break
                    # Sinon : pub, menu ou fin de partie inattendue -> pause, aucun clic
                    # (des clics de menu y ont lancé une nouvelle partie le 6/12)
                    logging.warning("[!] Ecran inattendu (fond different) : pause, aucun clic. "
                                    "Reprenez avec ESPACE/P.")
                    notify_ad_detected(turn, _encode_jpg(screenshot))
                    is_paused = True; break

                _, shapes, shape_centers = capture_and_extract(screenshot)
                if not shapes_are_valid(shapes):
                    time.sleep(DETECTION_RETRY_DELAY); continue
                ok = True; break

            if game_ended:
                logging.error("[-] Defaite : ecran de fin de partie.")
                notify_game_over(session_stats(), _encode_jpg(screenshot))
                game_over_notified = True
                if os.path.isfile(RESUME_PATH):
                    os.remove(RESUME_PATH)  # plus rien à reprendre
                outcome = restart_or_stop()
                break
            if is_paused: continue
            if not ok:
                consecutive_detection_failures += 1
                if consecutive_detection_failures >= 2:
                    logging.warning("[!] Pub/interstitiel probable — action manuelle requise.")
                    notify_ad_detected(turn, _encode_jpg(screenshot))
                    consecutive_detection_failures = 0
                logging.info("[*] Attente distribution valide..."); time.sleep(0.5); continue
            consecutive_detection_failures = 0

            if should_scan and keep_predicted:
                grid = persisted_grid; manual_rescan = False
                logging.info(f"[*] Grille prevue gardee ({ready.extra} case(s) en trop a l'ecran).")
            elif should_scan:
                grid_crop = screenshot[GRID_Y:GRID_Y+GRID_H, GRID_X:GRID_X+GRID_W]
                grid = extract_grid(grid_crop)
                # ── Validation de cohérence grille ────────────────────────────
                if GRID_VALIDATION_MAX_MISMATCH > 0 and persisted_grid is not None:
                    mm = int(np.sum(np.abs(persisted_grid.astype(int) - grid.astype(int))))
                    if mm > GRID_VALIDATION_MAX_MISMATCH:
                        logging.warning(f"[VISION] Drift {mm}/64 cellules — re-capture...")
                        time.sleep(0.25)
                        raw2 = client.last_frame
                        if raw2 is not None:
                            sc2   = cv2.resize(raw2, (1084, 2412))
                            grid2 = extract_grid(sc2[GRID_Y:GRID_Y+GRID_H, GRID_X:GRID_X+GRID_W])
                            mm2   = int(np.sum(np.abs(persisted_grid.astype(int) - grid2.astype(int))))
                            if mm2 < mm:
                                grid = grid2
                                logging.info(f"[VISION] Re-capture ok: drift {mm}→{mm2}.")
                            else:
                                logging.warning(f"[VISION] Drift persistant ({mm2}) — grille camera acceptee.")
                # ─────────────────────────────────────────────────────────────
                persisted_grid = grid; manual_rescan = False
                logging.info("[*] Grille synchronisee.")
            else:
                grid = persisted_grid

            turn += 1
            log_state(turn, grid, shapes, current_combo, mslc)
            hist["gain"].append(max(0, shown_score() - hist["score"][-1]) if hist["score"] else 0)
            hist["score"].append(shown_score()); hist["combo"].append(current_combo)
            if use_pygame:
                update_hud(env, shown_score(), current_combo, best=real_best)  # aussi après un revive
                refresh_panel()
                sync_virtual_env_state(env, grid, shapes); env.render()

            t0 = time.perf_counter()
            planned = plan_entire_turn_sequence(
                grid, shapes, agent, agent_name,
                current_combo=current_combo, mslc_entrant=mslc)
            elapsed = time.perf_counter() - t0
            think_total += elapsed; think_n += 1; think_max = max(think_max, elapsed)
            logging.info(f"[+] Plan: {len(planned)} coup(s) en {elapsed:.3f}s "
                         f"| Combo={current_combo} MSLC={mslc}")
            # Score lu juste avant la 1re pose (image fraîche du flux, gratuite) : l'animation
            # du compteur du tour précédent a eu le temps de la réflexion pour finir
            raw = client.last_frame
            score_shot = cv2.resize(raw, (1084, 2412)) if raw is not None else screenshot
            s_read, b_read = read_scores(score_shot)
            # le score ne baisse jamais en cours de partie : une baisse = mauvaise lecture,
            # sauf effondrement (nouvelle partie, score ~0)
            if s_read is not None and real_score is not None and s_read < real_score // 10:
                low_reads += 1
                if low_reads < 2:  # une lecture isolée : chiffres perdus (7 255 180 lu 7 284, 6/12)
                    logging.warning(f"[!] Score lu {s_read} << {real_score} : lecture douteuse, ignoree.")
                    s_read = None
                else:
                    logging.warning(f"[!] Score {s_read} << {real_score} deux fois de suite : "
                                    f"nouvelle partie ? Combo remis a 0.")
                    current_combo = mslc = 0; best_before = None; record_notified = False
                    recent_recs.clear(); last_off = None
            elif s_read is not None:
                low_reads = 0
            if s_read is not None and (real_score is None or s_read >= real_score
                                       or s_read < real_score // 10):
                real_score = s_read
            if b_read is not None and (real_best is None or b_read >= real_best):  # un record ne baisse jamais
                real_best = b_read
                if best_before is None:  # record déjà battu avant le début du suivi : pas de notif
                    best_before = b_read
                    record_notified = record_notified or (real_score is not None and real_score >= b_read)
            if not record_notified and best_before and real_score is not None and real_score > best_before:
                record_notified = True
                logging.info(f"[RECORD] {real_score} > ancien record {best_before}")
                notify_new_record(session_stats(), best_before, _encode_jpg(score_shot))

            if not planned:
                logging.warning("[!] Aucun coup — recuperation...")
                rev_pau = False
                for _ in range(3):
                    res = smart_sleep(client, 1.2, agent_name, use_pygame, grid, env)
                    if res in ("REVIVED", "PAUSED"):
                        is_paused = True
                        if res == "REVIVED":
                            env.reset(); persisted_grid = None
                            current_combo = 0; mslc = 0
                            _raw = client.last_frame
                            notify_revive_detected(turn, _encode_jpg(cv2.resize(_raw, (1084, 2412))) if _raw is not None else None)
                        rev_pau = True; break
                    raw = client.last_frame
                    if raw is None: continue
                    sc2 = cv2.resize(raw, (1084, 2412))
                    _, shapes2, centers2 = capture_and_extract(sc2)
                    grid2 = extract_grid(sc2[GRID_Y:GRID_Y+GRID_H, GRID_X:GRID_X+GRID_W])
                    if not shapes_are_valid(shapes2): continue
                    planned = plan_entire_turn_sequence(
                        grid2, shapes2, agent, agent_name, current_combo, mslc)
                    if planned:
                        grid = grid2; shapes = shapes2; shape_centers = centers2
                        persisted_grid = grid2
                        logging.info("[+] Plan de secours trouve !"); break
                if rev_pau: continue
                if not planned:
                    raw = client.last_frame
                    if not AUTO["on"] and raw is not None and check_revive(cv2.resize(raw, (1084, 2412))):
                        notify_revive_detected(turn, _encode_jpg(cv2.resize(raw, (1084, 2412))))
                        handle_revive(client); is_paused = True; log_revive_pause()
                        env.reset(); persisted_grid = None
                        current_combo = 0; mslc = 0; continue
                    active = [(i, get_trimmed_shape_form(s))
                              for i, s in enumerate(shapes) if np.any(s)]
                    log_defeat(grid, shapes, active)
                    logging.error("[-] Defaite.")
                    notify_game_over(session_stats(), _encode_jpg(screenshot))
                    game_over_notified = True
                    if os.path.isfile(RESUME_PATH):
                        os.remove(RESUME_PATH)  # plus rien à reprendre
                    outcome = restart_or_stop()
                    break

            # Un tour réel = une ligne JSON (grille, pièces vues, plan, lignes effacées)
            turn_rec = {"turn": turn, "grid": ["".join(str(int(v)) for v in row) for row in grid],
                        "pieces": [get_trimmed_shape_form(s) for s in shapes],
                        "combo": current_combo, "mslc": mslc, "think_s": round(elapsed, 3),
                        "score": real_score, "best": real_best, "score_est": score_est,
                        "plan": [[int(i), int(r), int(c)] for i, r, c, _ in planned], "cleared": []}
            sim_grid = [row[:] for row in grid]
            turn_had_clears = False; turn_had_all_clear = False
            mslc_sim = mslc

            for step, (shape_idx, row, col, form) in enumerate(planned):
                if use_pygame:
                    sync_virtual_env_state(env, sim_grid, shapes,
                                           preview_data=(form, row, col, shape_idx))
                    env.render()
                if PREVIEW_DELAY > 0: time.sleep(PREVIEW_DELAY)
                if last_clear_t is not None and time.perf_counter() - last_clear_t < CLEAR_SETTLE_MAX:
                    t_wait, rd = time.perf_counter(), targets_free(form, row, col, sim_grid)
                    smart_sleep(client, last_clear_t + CLEAR_SETTLE_MAX - t_wait, agent_name, False,
                                sim_grid, None, ready=rd, min_delay=0.0, stable=2)
                    logging.info(f"  [ATTENTE pose] {time.perf_counter() - t_wait:.2f}s"
                                 f" ({time.perf_counter() - last_clear_t:.2f}s apres l'efface)"
                                 f" | images: {dict(rd.why)}")

                logging.info(f"  -> {step+1}/{len(planned)}: "
                             f"Slot{shape_idx+1}->({row},{col}) MSLC_sim={mslc_sim}")
                execute_move(client, shape_idx, row, col, form, shape_centers)

                sim_grid, cleared = simulate_local_placement(sim_grid, form, row, col)
                turn_rec["cleared"].append(cleared)

                mslc_sim += 1; moves += 1
                score_est += int(np.sum(np.array(form) > 0))
                hud_msg = None
                if cleared > 0:
                    last_clear_t = time.perf_counter()
                    mslc_sim = 0; turn_had_clears = True; clear_moves += 1
                    current_combo += cleared
                    total_clearings += cleared
                    if current_combo > max_combo:
                        max_combo = current_combo
                    pts = clear_points(cleared, current_combo)
                    score_est += pts
                    hud_msg = f"+{cleared} LIGNE{'S' if cleared > 1 else ''}"
                    logging.info(f"  [OK] {cleared} ligne(s) -> Combo={current_combo}")
                else:
                    if mslc_sim >= ANDROID_COMBO_WINDOW and current_combo > 0:
                        logging.info(f"  [X] Combo {current_combo} brise (MSLC={mslc_sim})")
                        hud_msg = f"COMBO {current_combo} PERDU"
                        notify_combo_broken(turn, current_combo)
                        current_combo = 0; combos_broken += 1
                if use_pygame:
                    update_hud(env, shown_score(), current_combo, hud_msg)
                save_state(mslc_sim)  # arrêt possible n'importe quand (Ctrl+C) sans perdre le combo

                is_all_clear = all(cell == 0 for r in sim_grid for cell in r)
                if is_all_clear:
                    turn_had_all_clear = True
                    logging.info("  [All Clear!]")
                    _raw_ac = client.last_frame
                    _ac_jpg = (_encode_jpg(cv2.resize(_raw_ac, (1084, 2412)))
                               if _raw_ac is not None else _encode_jpg(screenshot))
                    notify_all_clear(turn, current_combo, _ac_jpg)

                shapes[shape_idx] = np.zeros((5, 5), dtype=np.int8)
                if use_pygame:
                    sync_virtual_env_state(env, sim_grid, shapes); env.render()

                if step < len(planned) - 1:  # après un efface simple : voir [ATTENTE pose] plus haut
                    if is_all_clear:  time.sleep(ANIMATION_DELAY_ALL_CLEAR)
                    elif cleared == 0: time.sleep(SHORT_INTER_MOVE_DELAY)

            mslc = mslc_sim
            if current_combo > 0 and len(planned) == 3 and not any(turn_rec["cleared"]):
                # le vrai jeu a parfois cassé le combo ici (tour 588 du 4/12), parfois non
                logging.info(f"  [?] Main entiere sans effacer avec combo {current_combo} : "
                             "le jeu a peut-etre casse le combo.")
            if mslc >= ANDROID_COMBO_WINDOW and current_combo > 0:
                logging.info(f"  [X] Combo {current_combo} brise en fin de tour (MSLC={mslc})")
                if use_pygame:
                    update_hud(env, shown_score(), 0, f"COMBO {current_combo} PERDU")
                notify_combo_broken(turn, current_combo)
                current_combo = 0; combos_broken += 1

            # Le jeu casse parfois le combo sans qu'on le prévoie (ou l'inverse) : tous les
            # 5 tours, on compare au combo déduit du score des 10 derniers tours.
            turn_rec["all_clear"] = turn_had_all_clear
            recent_recs.append(turn_rec)
            recs = list(recent_recs); off = None
            # Effondrement net sur 3 tours (combo cassé par le jeu, x100 sur les points) : tout de suite
            fast = (combo_offset(recs[-4:], ANDROID_COMBO_WINDOW, min_lines=3)
                    if current_combo >= 40 and len(recs) >= 4 else None)
            collapse = fast is not None and fast < -0.75 * current_combo
            fast_hits = fast_hits + 1 if collapse else 0
            if collapse and fast_hits >= 2:
                # 2 tours de suite : un compteur de score encore en retard ne suffit pas
                # (191 -> 46 à tort le 6/12, score lu 0,8 s après le dernier efface)
                off = fast
            elif not collapse and len(recs) == recent_recs.maxlen and turn % 5 == 0:
                o = combo_offset(recs, ANDROID_COMBO_WINDOW)
                tol = max(10, current_combo / 8)  # bruit : le score à l'écran défile encore
                if (o is not None and last_off is not None
                        and abs(o) >= tol and abs(o - last_off) <= tol / 2):
                    off = o
                last_off = o
            if off is not None:
                fixed = max(0, current_combo + round(off))
                logging.info(f"  [COMBO] D'apres le score, le jeu est a ~{fixed} "
                             f"et non {current_combo} : recale.")
                current_combo = fixed; recent_recs.clear(); last_off = None; fast_hits = 0

            last_had_clears = turn_had_clears; last_had_all_clear = turn_had_all_clear
            persisted_grid = np.array(sim_grid, dtype=np.int8)
            hand_left = len(planned) < sum(p is not None for p in turn_rec["pieces"])
            logging.info(f"[=] Fin tour {turn} | Combo={current_combo} | MSLC={mslc} "
                         f"| Score lu={real_score} est={score_est}")
            if use_pygame:
                refresh_panel()
            if ENABLE_LOGGING:
                try:
                    with open(TURNS_FILE_PATH, "a", encoding="utf-8") as f:
                        f.write(json.dumps(turn_rec) + "\n")
                except OSError as e:
                    logging.warning(f"[!] Journal JSONL non ecrit ({e.strerror}).")
            save_state(mslc)

            notify_periodic_stats(session_stats(), _encode_jpg(screenshot))

            time.sleep(DELAY_AFTER_SWIPE if DELAY_AFTER_SWIPE > 0 else 0.1)

    except KeyboardInterrupt:
        logging.info("\n[-] Arrete.")
    except OSError as e:  # téléphone débranché en plein geste : la dernière pose réussie est sauvegardée
        stop_reason = f"connexion perdue : {e.strerror or e}"
        logging.error(f"[!] Connexion au telephone perdue : {e}")
    except Exception:
        stop_reason = "erreur, voir le journal"
        logging.exception("[!] Erreur inattendue")
        raise
    finally:
        elapsed_total = time.perf_counter() - session_start
        h, rem = divmod(int(elapsed_total), 3600)
        m, s   = divmod(rem, 60)
        logging.info("\n" + "=" * 60)
        logging.info("  STATS DE SESSION")
        logging.info(f"  Duree     : {h:02d}h{m:02d}m{s:02d}s")
        logging.info(f"  Tours     : {turn}")
        logging.info(f"  Combo max : {max_combo}")
        logging.info(f"  Clearings : {total_clearings}")
        logging.info(f"  Score lu  : {real_score} | record lu : {real_best}")
        logging.info(f"  Score est.: {score_est:,} (bareme du simulateur, pour le recaler)")
        logging.info("=" * 60)
        if not game_over_notified and turn > 0:
            logging.info("  Partie sauvegardee : relancez avec --resume pour la reprendre.")
            notify_session_stopped(session_stats(), stop_reason, _encode_jpg(screenshot))
        if 'client' in locals() and client: client.stop()
        env.close()
    return outcome


if __name__ == "__main__":
    new_game = False
    while main(new_game) == "restart":  # --auto-restart : une partie après l'autre
        new_game = True
