# Agent Grand Maître : recherches, mesures et plan d'entraînement

Document de passation pour la prochaine session (entraînement sur Google Colab).
État au 4 décembre 2026, commit de `main` qui ajoute ce fichier.

## TL;DR

- Agent recommandé : **Grand Maître** (`agents/grandmaster_agent.py`, menu 6). Recherche
  exhaustive sur bitboard 64 bits + évaluation heuristique à poids réglés par simulation
  + expectimax sur les pièces suivantes dès 12 cases pleines.
- En simulation (pièces uniformes, sans aide) : **157 tours de survie moyenne**, 2,55 M points
  moyens / 1,40 M médians sur 300 tours, contre 29 tours pour l'ancien meilleur agent (Tacticien).
- Sur le vrai téléphone (4 décembre 2026, première vraie session) : partie neuve lancée à 17:30,
  **246 tours en 20 min sans erreur**, un seul combo cassé (107, impossible à éviter, vérifié à la
  main), combo 280 au tour 246, **score réel 3 487 384 à 17:50:22**, puis 4 232 374 quelques minutes
  plus tard (record de l'utilisateur : 7 804 255).
- Le score et le record sont maintenant **lus à l'écran** (`autopilot/score_reader.py`) et enregistrés
  à chaque tour dans `logs/turns_*.jsonl`, à côté du score du modèle : de quoi caler le barème.
- Grosse inconnue restante : **la vraie distribution des pièces** (mesurable avec les mêmes journaux).

## 1. Ce que l'on sait du jeu

### Règles certaines (code + observations)
- Grille 8x8, 3 pièces par tour, à poser toutes dans l'ordre voulu ; pas de rotation.
- Une ligne ou colonne pleine s'efface (plusieurs à la fois possible).
- 17 familles de pièces / 46 orientations reconnues par la vision (`VALID_SHAPES_TUPLES` dans
  `autopilot/vision.py`), regroupées en familles dans `FAMILIES` (grandmaster_agent.py).

### Combo (streak)
- Modèle utilisé partout : `combo += lignes effacées` à chaque pose qui efface ; le combo casse
  quand **4 poses de suite n'effacent rien** (`ANDROID_COMBO_WINDOW = 4`, `AGENT_COMBO_WINDOW = 4`).
- L'utilisateur a confirmé que 4 correspond à ce qu'il voit en jeu.
- Les sites web disent souvent « une pose sans effacer casse la streak » : **faux pour la version
  Android jouée ici** (sources contradictoires, voir § 6).
- Mesuré en simulation (96 parties, mêmes graines) :
  - jeu à 4, agent planifie avec 4 : 157 tours, 2,55 M points ;
  - jeu à 4, agent planifie avec 3 (marge de sécurité) : 142 tours, 1,92 M moyenne / 1,09 M médiane (−25 %) ;
  - jeu à 3, agent planifie avec 4 (sans expectimax) : combo max moyen 28, −80 % de points.
  - Donc : si une streak casse un jour après seulement 3 poses, passer `AGENT_COMBO_WINDOW` à 3.

### Score : barème mesuré le 5/12 (au score lu, 2 parties réelles)
- **`clear_points(L, combo) = 80 x L x combo x max(1, L - 1)`** (combo après incrément) + 1 point
  par case posée. Tours dont les deux lectures du score sont complètes : 1 et 2 lignes d'un coup
  collent à 0,97-0,99 ; **3 lignes d'un coup paient ~x1,8 (x2 moins les cases partagées quand ligne
  et colonne se croisent), 4 lignes ~x2,9** (tours 243-244, 248, 289 et 252 du 5/12). Peu de cas à
  3-4 lignes (5) : à reconfirmer avec plus de journaux. Bonus All Clear : inconnu (~+10 k à combo 15).
- **Conséquence pour l'agent (pas encore exploitée)** : à combo 200, une pose qui efface 3 lignes
  rapporte 96 k contre 48 k pour 3 poses d'une ligne. L'agent ne connaît pas cette prime (il ne
  lit pas `clear_points`). Les résultats de simulation du § 4 datent de l'ancien barème linéaire :
  à refaire, puis régler un poids « gros effacement » (voir § 7).
- Historique, ancien modèle linéaire (`80 x lignes x combo`) :
- Observations de l'utilisateur (citées telles quelles) : « sans combo une ligne c'est 40, avec un
  gros cube qui clear 3 lignes ça affiche combo 4 +952 et encore avec un cube qui clear 2 autres
  lignes ça met combo 8 +1078 ». Modèle : 960 (vs 952) et 1280 (vs 1078). Le « combo 8 » après
  « combo 4 » + 2 lignes ne colle pas avec `combo += lignes` (attendu 6) : soit d'autres effacements
  ont eu lieu entre les deux, soit le compteur affiché n'est pas celui modélisé. **À clarifier.**
- Session réelle du 4 décembre, à 17:50:22 (tour 246, 325 effacements) : **modèle cumulé 3 609 680
  vs score réel 3 487 384 (−3,4 %)**. Le modèle est donc bon en cumul.
- Mais une capture au même moment montre un gain affiché **« +16180 » pour 1 ligne à notre combo
  279/280**, là où le modèle donne 22 320 / 22 400. Le vrai barème est probablement **moins que linéaire
  en combo à haut niveau** (et donc plus généreux que le modèle à bas combo, puisque le cumul colle),
  ou notre compteur de combo n'est pas celui du jeu. À ajuster avec les champs `score` / `score_est`
  des journaux JSONL (régression des gains par tour sur lignes, combo, cases posées).
- Scores lus à la suite sur l'écran (même partie) : 3 487 384, 3 519 832, 3 536 184 (17:50:22 → 31),
  puis 4 063 023 → 4 063 032 (+9 = une pièce de 9 cases posée sans effacer : **1 point par case posée
  confirmé**), 4 175 592, 4 194 442, 4 213 371, 4 232 374.

### Distribution des pièces : inconnue
- Le simulateur tire **uniformément les 17 familles** puis une orientation, **sans garantie que
  les pièces rentrent**. C'est volontairement plus dur que le vrai jeu (hypothèse prudente).
- Le web n'a rien d'officiel ; des clones parlent de pondération selon le remplissage, et une
  analyse non vérifiée affirme que le jeu peut donner des triplets impossibles. Rien de fiable.
- Mesurable maintenant : chaque tour réel est enregistré dans `logs/turns_*.jsonl` (champ `pieces`).

## 2. Architecture de l'agent Grand Maître

Fichier : `agents/grandmaster_agent.py`. Point d'entrée : `GrandmasterAgent.plan_turn(grid, shapes,
current_combo, mslc_entrant)` → `[(slot, r, c, form), ...]`, appelé via un crochet au début de
`plan_entire_turn_sequence` (`autopilot/planner.py`).

1. **Bitboard** : grille = entier 64 bits (bit `r*8+c`). Ancrages possibles d'une pièce =
   `ET` de décalages de la grille libre ; pose = `OU` ; effacement = masques `ROWS`/`COLS`.
2. **Recherche du tour** (`search_turn`) : tous les ordres (3! = 6) et toutes les positions ; les
   états identiques `(grille, pièces restantes, mslc, combo)` sont fusionnés ; beam de 300 classé
   par `quick_eval` entre deux pièces ; les 60 meilleures feuilles reçoivent `full_eval`.
   Si le beam bloque une solution complète, on relance sans beam.
3. **Récompenses de chemin** (pendant le tour) : par ligne `line` + `combo_line x min(combo, 60)` ;
   casse du combo `combo_break + combo_break_lvl x combo` ; risque de fin de tour
   `mslc x (mslc_end + mslc_end_lvl x combo)` si un combo est actif.
4. **Évaluation de grille** (`full_eval`) : cases pleines, cases isolées, transitions vide/plein,
   cases « mortes » (aucune pièce de 3+ cases ne peut les couvrir), probabilité qu'une pièce
   aléatoire ne rentre pas (`miss`), fragilité (peu de positions pour une famille, surtout les
   grosses pièces), nombre de zones vides, lignes à 7/8 et 6/8.
5. **Expectimax** (`_lookahead`) : si la grille a ≥ 12 cases pleines, les 8 meilleures fins de tour
   distinctes sont départagées en tirant 10 triplets aléatoires (nombres aléatoires communs à tous
   les candidats) et en jouant le meilleur tour pour chacun (beam 40) ; triplet injouable = −400.
   Budget 3 s par tour.
6. Poids actuels : dictionnaire `WEIGHTS` en tête de fichier, réglés par `tools/tune.py`.

Temps de réflexion réel sur le téléphone : 0,48 s en moyenne, 2,2 s au maximum (session du 4/12).

## 3. Outils hors ligne

| Outil | Rôle |
|---|---|
| `tools/benchmark.py` | Parties complètes simulées ; chaque coup est revérifié indépendamment de l'agent. `--agent grandmaster grandmaster-fast tacticien elite`, `--games`, `--max-turns`, `--seed`, `--weights '{"cle": val}'`, `--true-window`, `--procs`. |
| `tools/tune.py` | Méthode d'entropie croisée (CEM) sur les poids. `--objective score\|survival` (moyenne géométrique), `--gens --pop --elite --games --max-turns --procs`. Les graines changent à chaque génération. |
| `tests/` | 14 tests hors ligne (`python -m pytest tests -p no:asyncio`) : bitboard vs simulation liste, ancrages vs force brute, plans légaux, protocole scrcpy, HUD, lecture du score sur vraies captures. |

`grandmaster-fast` = sans expectimax (~30 ms/tour) : c'est lui qu'on utilise pour régler vite.

Pièges rencontrés :
- Windows + `multiprocessing` (spawn) : le script doit être un vrai fichier, pas du stdin.
- 16 processus x expectimax = RAM saturée (15,9 Go) : le système a tué les expériences. Utiliser `--procs 6`.
- **Ne jamais lancer de calcul lourd pendant une vraie partie** : l'expectimax a un budget en
  secondes, donc un CPU chargé rend l'agent plus faible.

## 4. Résultats mesurés (simulation, pièces uniformes sans aide)

| Agent | Parties | Survie moy. (tours) | Points moy. / 300 tours | Médiane | Combo max moy. | Temps / tour |
|---|---|---|---|---|---|---|
| Tacticien v8 | 24 | 29 | – | – | 34 | 1,8 s |
| Grand Maître v1, sans expectimax | 24 | 72 | – | – | 80 | 0,04 s |
| Poids réglés, sans expectimax | 96 | 87 | 0,90 M | 0,27 M | 112 | 0,03 s |
| Expectimax dès 22 cases | 96 | 125 | 1,52 M | 0,73 M | 146 | 0,26 s |
| **Expectimax dès 12 cases (défaut)** | 96 | **157** | **2,55 M** | **1,40 M** | **207** | 0,68 s |
| Expectimax dès 12 cases, 20 triplets | 96 | 160 | 2,67 M | 1,81 M | 210 | 2,0 s |

Leçons :
- Régler pour la **survie** puis pour le **score** : le réglage « score » a presque annulé le
  bonus multi-lignes ; ce qui paie, c'est d'effacer à chaque tour pour ne jamais casser la streak.
- L'expectimax est le plus gros gain (médiane x5) ; l'activer plus tôt (12 cases au lieu de 22) aide encore.
- 20 triplets au lieu de 10 : +29 % de médiane mais 3 fois plus lent (option `{"la_samples": 20}`).
- Expériences jamais terminées (tuées faute de RAM) : expectimax toujours actif (`la_min_filled: 0`),
  12 candidats (`la_top: 12`), pénalité de mort 1000. À relancer sur Colab.
- Même cet agent finit par mourir avec des pièces totalement aléatoires (77/96 parties avant 300 tours).

## 5. Données réelles collectées (nouveau)

Depuis ce commit, chaque session de `run_autopilot.py` écrit dans `logs/` (ignoré par git) :
- `session_AAAAMMJJ_HHMMSS.log` : le journal lisible (avant : `blockblast_autopilot.log`, écrasé à chaque lancement) ;
- `turns_AAAAMMJJ_HHMMSS.jsonl` : une ligne JSON par tour réel :

```json
{"turn": 12, "grid": ["11000000", "..."], "pieces": [[[1,1],[1,1]], [[1,1,1]], [[1],[1]]],
 "combo": 34, "mslc": 1, "think_s": 0.41, "plan": [[0, 6, 0], [2, 0, 7], [1, 3, 3]],
 "cleared": [1, 0, 2]}
```

Champs ajoutés ensuite : `score` et `best` (lus à l'écran en début de tour, `null` si illisible),
`score_est` (score cumulé du modèle `clear_points` au même moment).

`grid` = grille vue par la caméra en début de tour, `pieces` = formes vues dans les 3 emplacements,
`plan` = `[emplacement, ligne, colonne]` dans l'ordre joué, `cleared` = lignes effacées par chaque pose
(simulées). Reprise de partie : `logs/resume.json` (réécrit après chaque pose, `--resume`). La session du 4/12 (456+ tours) est dans `blockblast_autopilot.log` (ancien format texte,
la grille et les pièces y sont aussi, dessinées en `■`/`·`).

## 6. Sources web consultées (aucune n'est officielle)

- Combo/streak : https://blockblast.free/wiki/scoring-and-combos/ ,
  https://playgama.com/blog/game-faqs/how-do-streaks-function-in-block-blast-game/ ,
  https://playgama.com/blog/game-faqs/how-do-combos-work-and-how-to-get-them-in-block-blast/ —
  disent « 1 pose sans effacer = streak perdue », contredit par le téléphone (fenêtre 4).
- Barème : https://blockblastplay.com/scoring-and-combos/ , https://blockblastsolve.com/block-blast-scoring-formula/ ,
  https://onlineblockblastsolver.com/block-blast-score-rules/ — 1 point par case posée fait consensus ;
  10 vs 80 points par ligne et combo multiplicatif vs additif ne font pas consensus.
- Génération des pièces : https://blockblastsolverss.com/is-block-blast-rigged/ ,
  https://ayoships.com/breakdowns/block-blast , https://github.com/dffge552/block-blast — rien de vérifié.
- IA de jeux proches : https://github.com/Stypox/1010-ai (1010!, force brute) ; pour 2048, la référence
  est l'expectimax + bitboard + réseaux n-tuple appris par TD : https://github.com/moporgic/TDL2048 ;
  poids heuristiques réglés par CMA-ES : https://github.com/zj-0/2048Solver ; table de transposition
  Zobrist : https://github.com/ziap/2048-ai .

## 7. Plan d'entraînement sur Google Colab (prochaine session)

Ordre conseillé : d'abord rendre le simulateur fidèle, ensuite entraîner. Un agent réglé sur un
mauvais simulateur optimise la mauvaise chose.

### Étape 0 : rendre le simulateur fidèle (sur le PC, avant Colab)
1. **Distribution des pièces** : parser `logs/turns_*.jsonl` (+ l'ancien `blockblast_autopilot.log`),
   compter les familles/orientations, tester si la distribution dépend du remplissage de la grille
   (ex. khi² par tranche de cases pleines) et si le jeu garantit que le triplet est jouable. Remplacer
   `sample_piece` par la distribution mesurée (garder l'uniforme comme scénario « dur »).
2. **Barème** : la lecture du score est faite (`autopilot/score_reader.py`, gabarits de chiffres
   construits depuis 8 vraies captures, testée sur captures réelles + compression JPEG forte). Reste à
   ajuster `clear_points` : gain réel d'un tour = `score(t+1) − score(t)`, à expliquer par les cases
   posées et les lignes effacées (`cleared`) au combo du moment. Attention : le score affiché peut être
   en cours d'animation au moment de la lecture (gain d'un tour reporté sur le suivant).
   Si la police du jeu change : nouvelles captures (`adb exec-out screencap -p`) puis
   `tools/build_digit_templates.py`.

### Étape 1 : réglage massif des poids (CPU Colab)
- `tools/tune.py --objective score` avec plus de parties par candidat (le bruit est énorme : la
  médiane bouge de ±20 % entre deux lots de 96 parties). Envisager CMA-ES (paquet `cma`) à la place
  de la CEM maison.
- Lancer aussi les expériences inachevées (§ 4) avec l'expectimax.
- Colab gratuit = 2 vCPU : le Python pur est le goulot. Options : `numba` sur `search_turn`/`full_eval`
  (ce sont des entiers 64 bits : facile à compiler), ou plusieurs runtimes en parallèle.

### Étape 2 : fonction de valeur apprise (GPU Colab)
- Générer des millions d'états avec `grandmaster-fast` (et de l'exploration) : après-état = grille
  64 bits + combo + mslc ; cible = points futurs sur un horizon (ex. 50 tours) ou survie (Monte-Carlo
  returns), ou apprentissage TD(0) sur les après-états comme TDL2048.
- Modèles candidats : réseau n-tuple (rapide en CPU à l'inférence, l'état de l'art pour 2048) ou
  petit CNN 8x8 (GPU pour l'entraînement, exporter en NumPy pour l'inférence).
- Intégration : remplacer ou compléter `full_eval` dans `search_turn` ; **distiller l'expectimax**
  (apprendre à prédire sa valeur) pour avoir sa qualité au coût de la recherche rapide.
- Boucle d'amélioration : nouvelle valeur → nouvelles parties → nouvel entraînement.
- Torch n'est **pas** installé localement (disque C: presque plein, ~800 Mo libres) : entraîner sur
  Colab, ramener des poids légers (NumPy `.npz`) pour ne pas dépendre de torch sur le PC.

### Protocole d'évaluation (ne pas changer)
- `python tools/benchmark.py --agent grandmaster --games 96 --max-turns 300 --seed 777000`
  (mêmes graines = mêmes pièces pour tous) ; comparer **médiane et moyenne des points**, survie,
  combo max, temps/tour. Base à battre : 157 tours, 2,55 M moyenne, 1,40 M médiane, 0,68 s/tour.
- Garder un temps/tour réel < ~1 s (au-delà, le jeu devient lent, et le budget de l'expectimax est en secondes).

## 8. Environnement (pour ne pas refaire les mêmes erreurs)

- Téléphone : Nothing A142, **Android 16 (SDK 36)**, écran 1084x2412, débogage USB autorisé.
- `py-scrcpy-client` est mort (son serveur 1.20 plante sur Android 14+) : remplacé par
  `autopilot/scrcpy_client.py` + `autopilot/scrcpy-server` (serveur officiel **v4.1**, la version
  doit correspondre exactement à `SERVER_VERSION`). Protocole : `tunnel_forward=true`, octet factice,
  nom de l'appareil (64 octets) sur le socket vidéo, flux H.264 brut (`send_frame_meta=false`,
  `send_stream_meta=false`), toucher = message de 32 octets (type 2, pointeur −2 = doigt).
- venv : `.venv` géré par `uv` (pas de pip dedans) : `uv pip install --python .venv/Scripts/python.exe ...`.
  Lancer avec `.venv\Scripts\python run_autopilot.py --agent 6`. Le Python système n'a pas gymnasium.
- Sorties console en cp1252 quand elles sont redirigées : mettre `PYTHONIOENCODING=utf-8`.
- Fenêtre Pygame : score/record **lus à l'écran** (repli sur l'estimation `clear_points` si illisible),
  + panneau de statistiques et 3 graphiques (score, combo, points par tour).
- Captures d'écran sans déranger une partie en cours : `adb exec-out screencap -p` (lecture seule).
  Ne pas lancer un 2e serveur scrcpy ni envoyer de toucher pendant une partie.

## 8 bis. Combo : ce que l'écran a montré (4/12, 18:13-18:22)

Rafales de captures `screencap` (lecture seule) recoupées avec les journaux :
- **Le combo du jeu compte les lignes**, comme notre modèle : 203 → 206 sur un effacement de 3 lignes,
  27 → 29 sur 2 lignes. Le popup « Combo N » apparaît ~0,3 à 1,2 s après la pose qui efface.
- **Gain d'un effacement ≈ 80 × lignes × combo du jeu** : +2424 (1 ligne, combo 31 ; 78 × 31),
  +2580 (combo 33), +6566 (2 lignes, combo 41 ; 2 × 80 × 41). `clear_points` est donc juste ;
  l'écart de 0,81 mesuré avant venait de notre compteur de combo trop haut.
- **Vision + simulation parfaites** : sur 634 tours, la grille simulée après nos coups est identique
  à la grille lue au tour suivant (0 écart). Aucun effacement n'est raté ou inventé.
- **Notre compteur dérive** : +32 au-dessus du jeu à 18:13, +36 à 18:21. Le jeu casse donc parfois
  le combo là où « 4 poses sans effacer » ne le prévoit pas.
  - « 3 poses » est exclu (tour 508 : 3 poses sans effacer à cheval sur 2 mains, combo conservé).
  - Ajustement du score cumulé lu à l'écran (tours 479-634) : la règle 4 poses seule laisse une
    erreur RMS de 62 k points ; en ajoutant les mains entières sans effacer des tours 570 et 588, 25 k.
    Mais les mains 473 et 554 (même forme : main sans effacer, effacement dès la 1re pièce suivante)
    n'ont **pas** cassé. Règle exacte inconnue (combo élevé protégé ? autre chose ?).
- **Parade appliquée** : poids `hand_break = 1.0` dans l'agent (une main entière sans effacer avec un
  combo actif est traitée comme un combo perdu). Simulation, 96 parties, 300 tours, agent rapide :

  | Jeu simulé | Agent sans prudence | Agent prudent |
  |---|---|---|
  | règle 4 poses | 0,90 M moy. / 0,27 M méd. | 0,96 M / 0,30 M |
  | 4 poses + main entière (`--hand-break`) | 0,45 M / 0,26 M | 0,65 M / 0,31 M |

  Gagnant dans les deux mondes. Chaque main sans effacer est signalée `[?]` dans le journal.
- **Lecture du popup « Combo N »** : prototype testé, pas encore branché. Le mot « Combo » (blanc-bleu,
  B > R) se repère bien ; les chiffres jaunes se collent aux blocs dorés quand le popup passe dessus.
  6 bons sur 11 en validation croisée avec seulement 11 exemples : il faut beaucoup plus d'exemples.
  Idée : les étiqueter automatiquement avec le combo déduit du score (gain ÷ 80 ÷ lignes), puis ne
  recaler notre compteur que sur deux lectures concordantes.
- **Contrôle par le score (branché le 5/12)** : plutôt que le popup, `planner.combo_offset` inverse
  `clear_points` sur les 10 derniers tours (score lu - cases posées) ÷ 80 ÷ lignes = combo moyen du
  jeu. Un tour isolé est inutilisable (le compteur à l'écran défile encore lors de la capture : gains
  alternés 9 166 / 536), 10 tours suffisent. Rejoué sur la partie à 8 M : écart stable de -35 dès
  le tour 495 ; partie du 5/12 : ±6 au plus. Tous les 5 tours, si deux écarts successifs dépassent
  max(10, combo/8) et concordent, le bot recale `current_combo` (ligne `[COMBO]` du journal).
  Fenêtres avec All Clear ignorées (bonus inconnu : ~+10 k à combo 15).
  Voie rapide : si 3 tours rapportent moins d'un quart des points attendus (combo >= 40), recalage
  immédiat. Cas réel du 5/12 : main entière sans effacer au tour 123 (combo 138), puis 300 à 900
  points par tour au lieu de 10 à 30 k. L'ancien contrôle a recalé au tour 140, la voie rapide
  l'aurait fait au 126.
- **Main entière sans effacer, bilan au score** : cassé aux tours 123 et 166 (5/12) et 588 (4/12),
  conservé au tour 554 (4/12, +41 k au tour suivant). Le délai entre deux effacements ne les
  distingue pas (6 s dans les deux cas). Règle toujours inconnue ; le contrôle par le score rattrape.
- **Relancer le bot en pleine partie** : ne jamais le couper pendant un geste. Après un arrêt en plein
  glissement, la pièce restée « en l'air » s'affiche comme posée et la sauvegarde est faussée.
  Couper juste après la ligne `Fin tour` (le bot attend alors >= 1,15 s), ou mettre en pause (P).
- **Fin de partie du 5/12 (10 921 050, record)** : au tour 564, une pièce ne rentrait plus (plan de
  2 coups sur 3). Le jeu n'a proposé **aucun Revive** et est passé directement à un écran violet
  « Best Score! » + score + bouton lecture. L'ancien code l'a pris pour un skin (1 série de clics
  dans les réglages, sans effet ici). Désormais : fond inattendu juste après un plan incomplet
  = fin de partie (notification de fin, sauvegarde supprimée, aucun clic).
- **Écran de fin (6/12, 17 513 015, record)** : même écran violet, bouton orange « rejouer » vers
  y = 1592..1748 (`tests/fixtures/end_best_score.jpg`). `--auto-restart` le touche et rejoue sans fin
  (Revive refusé). Les skins sont désormais désactivés une fois pour toutes dans le jeu : le bot ne
  clique plus jamais dans les réglages.
- **Faux Revive** : l'animation du All Clear allumait les 2 pixels verts du bouton Revive. Le test
  exige maintenant qu'au moins une pièce du jeu ne rentre plus (`vision.game_over_possible`).
- Attention au disque : des rafales de PNG plein écran ont rempli C: et arrêté une partie. Garder des
  découpes JPEG.

## 9. Questions ouvertes pour l'utilisateur

1. Règle exacte de perte du combo (§ 8 bis) : l'utilisateur a-t-il déjà vu un combo survivre à une
   main entière sans effacer, ou casser après seulement 3 poses ?
2. Le « combo 8 » après « combo 4 » + 2 lignes : y a-t-il eu d'autres effacements entre les deux ?
3. Le jeu propose-t-il parfois un triplet impossible à placer ? (si jamais : la distribution est aidée)

## 10. Simulateur fidèle (session du 5/12, nuit)

Colab : le MCP n'a pas répondu (délai de connexion dépassé), tout a tourné sur le PC, sans partie
en cours. Les longs calculs ont été arrêtés par Claude Code faute de mémoire (voir « Reprendre »).

### Distribution réelle des pièces (`tools/piece_stats.py` → `agents/piece_dist.json`)
718 tours, 2 151 pièces (les deux JSONL). **Rien à voir avec l'uniforme** :
- barre de 4 : 20,7 % (verticale 338, horizontale 107) ; L de 4 : 17,6 % (une orientation à 142,
  trois sous 10) ; S/Z : 14,4 % ; T : 11,4 % ; grand L 3x3 : 10,7 % ; barre de 5 : 9,8 % ;
  carré 2x2 : 7,3 % ; carré 3x3 : 5,4 % ; rectangle 2x3 : 1,9 %.
- **jamais vues** : croix, U. Pièces de 1 à 3 cases (dont diagonales) : 0,5 % au total, surtout en
  début de partie.
- Dépendance au remplissage : faible (khi² 33 pour 16 ddl sur les familles fréquentes, surtout la
  tranche < 12 cases = début de partie). Non modélisée.
- **Une main ne répète presque jamais une forme** : 25 mains sur 718, contre 118 attendues en tirage
  indépendant. Modélisé par rejet (`RealPieces.hand`).
- **Le jeu aide** : sur 452 tours à ≥ 20 cases, 2 mains injouables (les 2 fins de partie) contre
  14,3 attendues avec la distribution mesurée sans aide, alors que chaque pièce prise seule rentre
  *moins* souvent que tirée au hasard (95,4 % vs 97,5 %). Estimation : ~86 % des mains injouables
  sont remplacées (`benchmark --assist 0.86`). Les triplets ne sont donc **pas** toujours jouables.

### Barème (`tools/score_fit.py`)
Régression sur fenêtres de 5 à 10 tours (partie du 5/12, sans dérive du compteur) : par rapport à
1 ligne, 2 lignes x1,2, **3 lignes x1,8, 4 lignes x3,3** : `line_bonus` (1, 1, 2, 3) tient dans le
bruit, pas de changement. All Clear : 3 cas seulement, coefficients instables (signe changeant) :
pas estimable, pas de gros bonus visible.

### Main entière sans effacer (`tools/score_fit.py`, 2e partie)
Seules comptent les mains suivies d'une pose qui efface (sinon la règle des 4 poses casse de toute
façon : tours 559 et 568 du 4/12 écartés ; 424 du 5/12 = main d'une seule pièce après reprise).
Cassé : 570, 575, 588 (4/12), 123, 166 (5/12). Conservé : 554 (4/12) et 473 (doc). **5 sur 7,
p ≈ 0,7** : `benchmark --hand-break 0.75`. Aucun motif trouvé (combo, mslc, temps).

### Monde simulé « réel » et nouvelles options
`tools/benchmark.py --pieces real --assist 0.86 --hand-break 0.75` (les tirages de l'aide et de la
casse ont leur propre générateur : sans eux, la suite des mains reste la même pour tous les agents).
`--pieces uniform` reste le scénario dur.

Agent : poids `"dist": "real"` (évaluation `full_eval` et expectimax avec la distribution mesurée,
familles < 0,5 % ignorées) et `"multi"` (prime des effacements de 3-4 lignes x combo, 0 par défaut).
`WEIGHTS_V2` = poids actuels + `dist: real`. Benchmark : `--agent grandmaster-v2` /
`grandmaster-v2-fast`. Autopilote : **menu 7 / `--agent 7`** (le 6 reste l'agent recommandé tant que
le protocole complet n'a pas tranché).

### Résultats (96 parties, 300 tours, graine 777000)
| Monde | Agent | Survie moy. | Points moy. | Médiane | Combo max moy. | ms/tour |
|---|---|---|---|---|---|---|
| uniforme, 4 poses | grandmaster (base) | 137 | 2,20 M | 1,11 M | 180 | 1 062 (PC chargé) |
| réel + aide + casse 0,75 | grandmaster-fast, dist uniforme | 186 | 4,02 M | 2,85 M | 255 | 34 |
| réel + aide + casse 0,75 | grandmaster-fast, **dist réelle** | **201** | **4,44 M** | **3,83 M** | **278** | 30 |

Base « uniforme » : plus basse que le § 4 (2,55 M / 1,40 M) alors que le barème multi-lignes
paie plus. Cause non vérifiée : le § 4 précède `hand_break = 1.0` (prudence qui coûte dans un monde
sans casse de main) et ce lot tournait avec un 2e calcul en parallèle (1,06 s/tour : l'expectimax
a un budget en secondes). À re-mesurer seul. Les 3 autres bases (uniforme + casse, réel, réel + casse, agent complet)
n'ont pas abouti (arrêt mémoire).

Réglage CEM dans le monde réel (agent rapide, dist réelle, 64 parties x 300 tours, pop 12) : 3
générations sur 10 avant l'arrêt. Moyenne géométrique de la population 1,29 M → 1,39 M → 1,62 M.
Tendances : `combo_break` monte (20 → 35), `multi` > 0 (0,2-0,4), `hand_break` ~1, `combo_line` et
`line` baissent. Poids gén. 3 (**non validés**, ne pas adopter sans le protocole) :
`{"filled": 2.762, "iso": 0.274, "trans": 4.246, "dead": 3.792, "miss": 139.271, "fragile": 20.458,
"fragile_big": 46.653, "regions": 0.398, "near7": 2.489, "near6": 1.057, "line": 0.639,
"combo_line": 0.098, "combo_break": 34.882, "combo_break_lvl": 0.845, "mslc_end": 0.965,
"mslc_end_lvl": 0.072, "multi": 0.31, "hand_break": 1.095}`

### Reprendre (de préférence sur Colab : le PC a ~2 Go de RAM libre)
```
# bases manquantes, agent complet (procs 4 max sur le PC)
python tools/benchmark.py --agent grandmaster grandmaster-v2 --games 96 --max-turns 300 --seed 777000 --procs 4 --pieces real --assist 0.86 --hand-break 0.75
# réglage (repartir des poids gén. 3 via --fixed n'est pas prévu : les recopier dans WEIGHTS_V2)
python tools/tune.py --gens 10 --pop 12 --elite 4 --games 64 --max-turns 300 --procs 4 --objective score --fixed '{"dist":"real"}' --pieces real --assist 0.86 --hand-break 0.75
```

### Suite du 5/12 (journée) : protocole avec l'agent complet

Protocole (96 parties, 300 tours, graine 777000), agents complets avec expectimax, 11 puis 8 processus
en parallèle sur le PC (temps/tour gonflé par la charge) :

| Monde | Agent | Survie moy. | Morts | Points moy. | Médiane | Combo max moy. | ms/tour |
|---|---|---|---|---|---|---|---|
| réel + aide 0,86 + casse 0,75 | grandmaster (6) | 229 | 45 | 6,18 M | 6,35 M | 343 | 573 |
| réel + aide 0,86 + casse 0,75 | **grandmaster-v2 (7)** | **261** | **24** | **7,66 M** | **9,43 M** | **389** | **472** |
| réel + aide 0,86, 4 poses seules | grandmaster (6) | 225 | 46 | 7,09 M | 10,34 M | 378 | 573 |
| réel + aide 0,86, 4 poses seules | **grandmaster-v2 (7)** | **267** | **21** | **9,12 M** | **10,84 M** | **446** | **428** |

Mondes uniformes (avec et sans casse de main) : pas encore mesurés (arrêts mémoire).

**Réglage CEM (gén. 4 à 9, reprise depuis la gén. 3)** : n'a pas généralisé. Sur les graines du
protocole (agent rapide, monde réel complet) : poids actuels + dist réelle 3,83 M médiane / 4,44 M
moyenne ; poids gén. 3 3,60 M / 4,27 M ; poids gén. 9 3,28 M / 4,06 M. Le réglage poursuit le bruit
(moyenne géométrique sur 64 parties, graines changeantes). `WEIGHTS_V2` garde donc les poids actuels.
Fichiers : `logs/tune_g3.json`, `logs/tune_g9.json` (non versionnés).

**Fonction de valeur apprise (Colab T4, `colab/value_net.ipynb`)** : 249 549 après-états de 1 200
parties (`tools/gen_value_data.py`, agent v2 rapide, monde réel complet, horizon 40 tours). MLP
71-256-256-128-2. Validation : R² des points futurs 0,72 contre 0,71 avec le combo seul ; AUC de la
mort dans l'horizon 0,61 (sur-apprentissage dès l'époque 25). Branchée dans l'agent (poids `value`,
`value_death`) elle **dégrade** le jeu, d'autant plus que son poids est fort (agent rapide, monde réel
complet : 3,83 M → 2,07 M de médiane avec `value_death` 100 ; 0,53 M avec 400). Elle apprend surtout
des corrélations de partie (combo 0 = mauvaise phase : grille vide notée 26 % de risque de mort), pas
ce qui distingue deux fins de tour. Non adoptée (poids 0, réseau non versionné). Pistes si on reprend :
TD sur beaucoup plus d'états, réseau convolutif, cible relative entre candidats d'un même tour
(distillation de l'expectimax), augmentation de données.
`colab/train_from_scratch.ipynb` : même chose, mais génère les parties sur le CPU de Colab (2 cœurs :
lent ; le GPU n'accélère pas la recherche de l'agent, qui est du Python séquentiel).

**Décision (6/12)** : les mondes uniformes ne sont pas mesurés ; les mondes réalistes, ceux que l'agent affronte sur le téléphone, suffisent. L'agent 7 (Grand Maître v2) devient l'agent recommandé du menu.

### Malus de mort croissant avec le combo (6/12)

Partie réelle du 6/12 (agent 7, 434 tours, 11,10 M, record) : mort sur un 3x3 à combo 478. Au tour 433, le coup choisi
laissait ~1,8 % de mort à la main suivante, un autre presque aussi bien noté 0,5 % ; 10 triplets d'expectimax ne voient
pas cet écart, et le malus de mort ne dépend pas du combo. Nouveau poids `death_lvl` (0 par défaut, sans effet).

Monde réaliste (pièces réelles, aide 0,86, casse de main 0,75), 96 parties, **600 tours**, graines 777000 :

| Agent | tours moy | morts | médiane | moyenne | ms/tour |
|---|---|---|---|---|---|
| v2 | 464 | 40 | 25,17 M | 23,70 M | 378 |
| v2 + death_lvl 20, la_samples 30 | 518 | 28 | 23,15 M | 24,41 M | 851 |

Survie nettement meilleure, moyenne +3 %, mais médiane −8 % et réflexion ×2,3 : non adopté. À essayer : death_lvl
seul avec la_samples 10.
