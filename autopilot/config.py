"""
config.py — Configuration centrale de l'autopilote Block Blast
À placer à la racine du projet (même dossier que run_autopilot.py).

C'est le SEUL fichier à modifier pour recalibrer le bot.
"""

# =====================================================================
# ÉCRAN CALIBRÉ (1084x2412)
# =====================================================================
GRID_X = 63;  GRID_Y = 584;  GRID_W = 956;  GRID_H = 956
SLOT_W = 264; SLOT_H = 264;  SLOT_Y = 1690
SLOT_X_POSITIONS = [95, 410, 725]
MINI_BLOCK_SIZE  = 50

GRID_BRIGHTNESS_THRESHOLD = 70
# Une case claire n'est un bloc que si son centre est uni (écart-type des gris sous ce seuil) :
# le texte « Combo N » et les étincelles sont clairs mais pas unis. Mesuré le 6/12 sur 40 images :
# texte >= 31, blocs nets < 15 (logs/frames_*, option --dump-frames).
GRID_BLOCK_MAX_STD = 20
COLOR_DIFF_THRESHOLD      = 40

# ─── DRAG ─────────────────────────────────────────────────────────────
DRAG_GAIN_X          = 1.4
DRAG_GAIN_Y          = 1.4
BASE_VERTICAL_OFFSET = 270
# Durées d'un glissé (s) : appui avant de bouger, déplacement, maintien sur la cible avant de lâcher.
# Avant le 6/12 : 0.08 / 0.28 / 0.18 (revenir à ces valeurs si des poses ratent : « manquante(s) »)
DRAG_PRESS_S = 0.05
DRAG_MOVE_S  = 0.18
DRAG_HOLD_S  = 0.10

# ─── TIMING ───────────────────────────────────────────────────────────
PREVIEW_DELAY          = 0      # Délai avant d'exécuter un coup (0 = instantané)
DELAY_AFTER_SWIPE      = 0.15   # Pause en fin de tour
SHORT_INTER_MOVE_DELAY = 0.05   # Pause entre deux pièces sans efface

# ─── FENÊTRE PYGAME ───────────────────────────────────────────────────
PYGAME_DARK_MODE = True   # thème sombre au démarrage ; touche D pour basculer

# =====================================================================
# ROBUSTESSE & RESCAN
# =====================================================================
GRID_RESCAN_FREQUENCY = 1       # Re-scan OpenCV à chaque N tours (1 = tous les tours)

ANIMATION_DELAY_ALL_CLEAR = 3.0 # Attente après un All Clear
ANIMATION_DELAY_CLEARED   = 2.0 # Attente après un efface normal
ANIMATION_DELAY_NORMAL    = 1.0 # Attente entre deux tours sans efface

MAX_DETECTION_RETRIES = 3
DETECTION_RETRY_DELAY = 0.4

# =====================================================================
# LOGGING
# =====================================================================
ENABLE_LOGGING = True
LOG_DIR        = "logs"  # par session : session_*.log + turns_*.jsonl (tours réels, données d'entraînement)

# =====================================================================
# FOND D'ÉCRAN : un autre fond = écran hors partie (fin de partie, pub, menu). Les skins sont
# désactivés une fois pour toutes dans le jeu (réglage global, 6/12) : le bot ne clique jamais.
# =====================================================================
BG_CHECK_X = 25;  BG_CHECK_Y = 1565
EXPECTED_BG_BGR    = [148, 83, 57]
BG_COLOR_THRESHOLD = 30

# =====================================================================
# REVIVE (détection automatique du bouton vert)
# =====================================================================
REVIVE_PX1_X = 245; REVIVE_PX1_Y = 1312
REVIVE_PX2_X = 823; REVIVE_PX2_Y = 1409
REVIVE_GREEN_BGR       = [25, 202, 66]
REVIVE_COLOR_THRESHOLD = 60
REVIVE_CLICK_X = 540; REVIVE_CLICK_Y = 1370

# Écran de fin (fond violet « Best Score! ») : bouton orange « rejouer » (--auto-restart).
# Cherché de haut en bas entre ces deux hauteurs ; vu en y = 1592..1748 le 6/12.
PLAY_BTN_X = 541
PLAY_BTN_PROBES_X = (330, 760)          # deux points du bouton, de part et d'autre du triangle
PLAY_BTN_Y_MIN = 1200; PLAY_BTN_Y_MAX = 2300
PLAY_BTN_BGR = [23, 155, 219]
PLAY_BTN_THRESHOLD = 45

# =====================================================================
# PLANIFICATEUR — BEAM WIDTHS
#
# Grille vide (zen < 10 blocs) :
#   Les positions sont quasi-équivalentes → beam réduit suffit
#   → ~400ms par tour
# Grille tactique (10-28 blocs) :
#   Plus de variance stratégique → beam moyen
# Grille crisis (> 28 blocs) :
#   Positions rares → beam plus large mais naturellement limité
#
# Augmenter ces valeurs = plus intelligent mais plus lent (O(beam²))
# =====================================================================
BEAM_WIDTH_ZEN      = 12
BEAM_WIDTH_TACTICAL = 18
BEAM_WIDTH_CRISIS   = 22

# =====================================================================
# COMBO ANDROID
#
# current_combo = cumul de LIGNES effacées consécutivement (+=cleared par pièce)
#   → c'est le multiplicateur affiché dans Block Blast
#   → ex: effacer 2 lignes d'un coup → combo += 2
#
# mslc = moves_since_last_clear (blocs posés sans effacer depuis dernier efface)
#   → transmis entre les tours, incrémenté par PIÈCE
#   → fenêtre Android = 4 blocs avant bris du combo
# =====================================================================
ANDROID_COMBO_WINDOW = 4

# Fenêtre que l'agent Grand Maître ANTICIPE. Mesuré en simulation (96 parties) :
# - jeu à 4 : planifier avec 3 (marge de sécurité) coûte ~25 % de points ;
# - jeu à 3 : planifier avec 4 fait perdre ~80 % des points.
# 4 = ce qui a été constaté sur le téléphone. Passer à 3 si une streak casse après
# seulement 3 poses sans effacer.
AGENT_COMBO_WINDOW = 4

# =====================================================================
# VALIDATION DE GRILLE
#
# Après chaque re-scan OpenCV, compare la grille extraite avec
# l'état simulé du tour précédent.
# Si l'écart dépasse ce seuil, une re-capture est effectuée
# automatiquement (0 = désactiver la validation).
# =====================================================================
GRID_VALIDATION_MAX_MISMATCH = 8  # cellules sur 64
# Entre deux tours, le bot repart dès que la nouvelle main est stable, même si des cases
# vides paraissent encore pleines (effacement, texte du score) : il garde alors la grille
# prévue. Tous les N tours, il attend quand même que l'écran colle exactement.
GRID_FULL_CHECK_EVERY = 10
