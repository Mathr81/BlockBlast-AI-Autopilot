import json
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import run_autopilot as ra

LOG = """2026-12-04 17:35:38 [INFO]   [OK] 1 ligne(s) -> Combo=107
2026-12-04 17:35:39 [INFO] [=] Fin tour 69 | Combo=107 | MSLC=1
2026-12-04 17:35:44 [INFO]   [X] Combo 107 brise (MSLC=4)
2026-12-04 17:35:44 [INFO] [=] Fin tour 70 | Combo=0 | MSLC=4
2026-12-04 17:35:50 [INFO]   [OK] 2 ligne(s) -> Combo=2
2026-12-04 17:35:51 [INFO] [=] Fin tour 71 | Combo=2 | MSLC=0 | Score lu=123 est=456
"""


def _setup(tmp_path, monkeypatch, log_text):
    monkeypatch.setattr(ra, "SCRIPT_DIR", str(tmp_path))
    monkeypatch.setattr(ra, "RESUME_PATH", str(tmp_path / "logs" / "resume.json"))
    old = tmp_path / "old.log"
    old.write_text(log_text, encoding="utf-8")
    monkeypatch.setattr(ra, "OLD_LOG_PATH", str(old))


def test_resume_from_text_log(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch, LOG)
    st, src = ra.load_resume_state()
    assert src == "old.log"
    assert (st["turn"], st["current_combo"], st["mslc"]) == (71, 2, 0)
    assert (st["max_combo"], st["total_clearings"], st["combos_broken"]) == (107, 3, 1)


def test_finished_game_is_not_resumed(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch, LOG + "2026-12-04 17:36:00 [ERROR] [-] Defaite.\n")
    st, why = ra.load_resume_state()
    assert st is None and "terminee" in why


def test_resume_json_wins(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch, LOG)
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "resume.json").write_text(json.dumps({"turn": 500, "current_combo": 42}))
    st, src = ra.load_resume_state()
    assert src == "resume.json" and st["current_combo"] == 42
