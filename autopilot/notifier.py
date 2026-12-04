"""
notifier.py — Notifications optionnelles Discord / Telegram.

Configuration : éditer le fichier .env à la racine du projet.
Laisser les champs vides pour désactiver silencieusement.

Aucune dépendance externe — utilise urllib + uuid (bibliothèque standard).
Les envois sont non-bloquants (thread daemon).
Les screenshots sont passés en JPEG bytes pré-encodés par l'appelant.
"""
import json
import logging
import os
import threading
import urllib.request
import uuid


def _load_dotenv() -> None:
    """Charge les variables depuis .env (si présent) sans écraser l'environnement."""
    env_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env"
    )
    if not os.path.isfile(env_path):
        return
    with open(env_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, _, val = line.partition("=")
                os.environ.setdefault(key.strip(), val.strip().strip("'\""))


_load_dotenv()

# =====================================================================
# CONFIG — éditer .env plutôt que ce fichier
# =====================================================================
DISCORD_WEBHOOK_URL        = os.getenv("DISCORD_WEBHOOK_URL", "")
TELEGRAM_BOT_TOKEN         = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID           = os.getenv("TELEGRAM_CHAT_ID", "")
NOTIFY_STATS_EVERY_N_TURNS = int(os.getenv("NOTIFY_STATS_EVERY_N_TURNS", "50"))
NOTIFY_COMBO_BREAK_MIN     = int(os.getenv("NOTIFY_COMBO_BREAK_MIN", "50"))

# =====================================================================
# INTERNALS
# =====================================================================
_discord_ok      = bool(DISCORD_WEBHOOK_URL)
_telegram_ok     = bool(TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID)
_last_stats_turn = 0
_last_stats_score = None


def _build_multipart_telegram(fields: dict, photo_bytes: bytes) -> tuple[bytes, str]:
    boundary = uuid.uuid4().hex
    parts = []
    for key, value in fields.items():
        parts.append(
            f'--{boundary}\r\n'
            f'Content-Disposition: form-data; name="{key}"\r\n\r\n'
            f'{value}\r\n'.encode()
        )
    parts.append(
        f'--{boundary}\r\n'
        f'Content-Disposition: form-data; name="photo"; filename="game.jpg"\r\n'
        f'Content-Type: image/jpeg\r\n\r\n'.encode()
        + photo_bytes
        + f'\r\n--{boundary}--\r\n'.encode()
    )
    return b''.join(parts), f'multipart/form-data; boundary={boundary}'


def _build_multipart_discord(message: str, photo_bytes: bytes) -> tuple[bytes, str]:
    boundary = uuid.uuid4().hex
    payload  = json.dumps({"content": message})
    parts = [
        f'--{boundary}\r\n'
        f'Content-Disposition: form-data; name="payload_json"\r\n\r\n'
        f'{payload}\r\n'.encode(),
        f'--{boundary}\r\n'
        f'Content-Disposition: form-data; name="files[0]"; filename="game.jpg"\r\n'
        f'Content-Type: image/jpeg\r\n\r\n'.encode()
        + photo_bytes
        + f'\r\n--{boundary}--\r\n'.encode(),
    ]
    return b''.join(parts), f'multipart/form-data; boundary={boundary}'


def _post(url: str, payload: dict) -> None:
    try:
        data = json.dumps(payload).encode()
        req  = urllib.request.Request(
            url, data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        urllib.request.urlopen(req, timeout=5)
    except Exception as exc:
        logging.debug(f"[Notifier] Erreur envoi JSON: {exc}")


def _post_bytes(url: str, body: bytes, content_type: str) -> None:
    try:
        req = urllib.request.Request(
            url, data=body,
            headers={"Content-Type": content_type},
            method="POST",
        )
        urllib.request.urlopen(req, timeout=15)
    except Exception as exc:
        logging.debug(f"[Notifier] Erreur envoi photo: {exc}")


def _send(message: str, frame_jpg: bytes | None = None) -> None:
    """Envoie message (+ JPEG optionnel) sur tous les canaux. Non-bloquant."""
    if not (_discord_ok or _telegram_ok):
        return

    discord_msg = message.replace("*", "**")  # gras : *x* (Telegram) = **x** (Discord)

    def _do() -> None:
        if _discord_ok:
            if frame_jpg:
                body, ct = _build_multipart_discord(discord_msg, frame_jpg)
                _post_bytes(DISCORD_WEBHOOK_URL, body, ct)
            else:
                _post(DISCORD_WEBHOOK_URL, {"content": discord_msg})
        if _telegram_ok:
            if frame_jpg:
                body, ct = _build_multipart_telegram(
                    {"chat_id": TELEGRAM_CHAT_ID, "caption": message, "parse_mode": "Markdown"},
                    frame_jpg,
                )
                _post_bytes(
                    f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendPhoto",
                    body, ct,
                )
            else:
                _post(
                    f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage",
                    {"chat_id": TELEGRAM_CHAT_ID, "text": message, "parse_mode": "Markdown"},
                )

    threading.Thread(target=_do, daemon=True).start()


# =====================================================================
# API PUBLIQUE
#
# `st` = dictionnaire de stats construit par run_autopilot (session_stats) :
#   turn, elapsed, score, score_read, best, gained, ppm, combo, max_combo, broken,
#   lines, clear_rate, think_avg, think_max, filled
# =====================================================================

def _n(v) -> str:
    """1234567 -> '1 234 567' ; None -> '?'."""
    return "?" if v is None else f"{int(v):,}".replace(",", " ")


def _dur(elapsed_s: float) -> str:
    h, rem = divmod(int(elapsed_s), 3600)
    m, s = divmod(rem, 60)
    return f"{h}h{m:02d}" if h else f"{m}min{s:02d}"


def _stats_block(st: dict) -> str:
    score = f"Score : *{_n(st['score'])}*" + ("" if st["score_read"] else " (estime)")
    if st["best"]:
        score += f"\nRecord : {_n(st['best'])} ({100 * st['score'] / st['best']:.0f} %)"
    return (
        f"{score}\n"
        f"Rythme : {_n(st['ppm'])} pts/min\n"
        f"Combo : *{st['combo']}* (max {st['max_combo']}) | casses : {st['broken']}\n"
        f"Lignes : {_n(st['lines'])} | coups qui effacent : {st['clear_rate']:.0f} %\n"
        f"Grille : {st['filled']}/64 | reflexion {st['think_avg']:.2f} s (max {st['think_max']:.1f})"
    )


def notify_session_start(agent_name: str, resume_info: str | None = None,
                         frame_jpg: bytes | None = None) -> None:
    extra = f"\nReprise : {resume_info}" if resume_info else ""
    _send(f"\U0001F680 *Autopilote demarre* - agent *{agent_name}*{extra}", frame_jpg)


def notify_periodic_stats(st: dict, frame_jpg: bytes | None = None) -> None:
    """Point d'avancement toutes les NOTIFY_STATS_EVERY_N_TURNS tours."""
    global _last_stats_turn, _last_stats_score
    turn = st["turn"]
    if NOTIFY_STATS_EVERY_N_TURNS <= 0 or turn == 0:
        return
    if turn % NOTIFY_STATS_EVERY_N_TURNS == 0 and turn != _last_stats_turn:
        since = ""
        if _last_stats_score is not None and st["score"] >= _last_stats_score:
            since = f" (+{_n(st['score'] - _last_stats_score)} en {turn - _last_stats_turn} tours)"
        _last_stats_turn, _last_stats_score = turn, st["score"]
        _send(f"\U0001F4CA *Tour {turn}* - {_dur(st['elapsed'])}{since}\n{_stats_block(st)}", frame_jpg)


def notify_new_record(st: dict, previous_best: int, frame_jpg: bytes | None = None) -> None:
    _send(f"\U0001F3C6 *Nouveau record !* {_n(st['score'])} (ancien : {_n(previous_best)}) "
          f"au tour {st['turn']}", frame_jpg)


def notify_combo_broken(turn: int, combo_lost: int, frame_jpg: bytes | None = None) -> None:
    """Seulement pour les gros combos (NOTIFY_COMBO_BREAK_MIN)."""
    if NOTIFY_COMBO_BREAK_MIN > 0 and combo_lost >= NOTIFY_COMBO_BREAK_MIN:
        _send(f"\U0001F4A5 *Combo {combo_lost} perdu* au tour {turn}", frame_jpg)


def notify_all_clear(turn: int, current_combo: int, frame_jpg: bytes | None = None) -> None:
    _send(f"✨ *All Clear !* (tour {turn}, combo {current_combo})", frame_jpg)


def notify_game_over(st: dict, frame_jpg: bytes | None = None) -> None:
    beaten = st["best"] and st["score"] >= st["best"]
    head = "\U0001F3C6 *Partie terminee - RECORD !*" if beaten else "\U0001F3C1 *Partie terminee*"
    _send(f"{head}\n{st['turn']} tours en {_dur(st['elapsed'])}\n{_stats_block(st)}", frame_jpg)


def notify_session_stopped(st: dict, reason: str, frame_jpg: bytes | None = None) -> None:
    _send(f"⏸️ *Autopilote arrete* ({reason}) au tour {st['turn']}\n"
          f"Partie sauvegardee : relancer avec --resume\n{_stats_block(st)}", frame_jpg)


def notify_revive_detected(turn: int, frame_jpg: bytes | None = None) -> None:
    _send(f"⚠️ *Ecran Revive* (tour {turn})\n"
          f"Fermez la pub puis reprenez avec ESPACE/P.", frame_jpg)


def notify_ad_detected(turn: int, frame_jpg: bytes | None = None) -> None:
    _send(f"⚠️ *Pub / ecran inattendu* (tour {turn})\n"
          f"Action manuelle requise.", frame_jpg)
