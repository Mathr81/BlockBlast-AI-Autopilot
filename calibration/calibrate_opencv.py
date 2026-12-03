"""
calibrate_opencv.py — Vérifie sur une capture que la grille et les pièces sont bien détectées.
Utilise EXACTEMENT les réglages (autopilot/config.py) et l'extracteur (autopilot/vision.py) du bot.

Usage : placez 'screenshot.png' à la racine du projet puis  python calibration/calibrate_opencv.py
"""
import os
import sys
import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from autopilot.config import GRID_X, GRID_Y, GRID_W, GRID_H, SLOT_W, SLOT_H, SLOT_Y, SLOT_X_POSITIONS
from autopilot.vision import extract_grid, extract_shape_from_slot

SCREEN_W, SCREEN_H = 1084, 2412  # le bot redimensionne chaque frame à cette taille


def main():
    screenshot_path = "screenshot.png"
    
    if not os.path.exists(screenshot_path):
        print(f"[-] Erreur : Enregistrez une capture d'écran nommée '{screenshot_path}' à la racine du projet.")
        print("[*] Astuce : Utilisez Scrcpy, faites une capture, renommez-la, et relancez ce script.")
        return
        
    # Charger l'image originale
    img = cv2.imread(screenshot_path)
    h_img, w_img, _ = img.shape
    print(f"[+] Image chargée : {w_img}x{h_img} pixels (redimensionnée en {SCREEN_W}x{SCREEN_H})")
    img = cv2.resize(img, (SCREEN_W, SCREEN_H))
    
    # Faire une copie pour dessiner les repères de calibration de couleur rouge
    annotated_img = img.copy()
    
    # 1. Dessiner le cadre de la grille de jeu
    cv2.rectangle(annotated_img, (GRID_X, GRID_Y), (GRID_X + GRID_W, GRID_Y + GRID_H), (0, 0, 255), 3)
    
    # 2. Dessiner les cadres des 3 emplacements de formes en bas
    for idx, x_pos in enumerate(SLOT_X_POSITIONS):
        cv2.rectangle(annotated_img, (x_pos, SLOT_Y), (x_pos + SLOT_W, SLOT_Y + SLOT_H), (255, 0, 0), 2)
        cv2.putText(annotated_img, f"Slot {idx+1}", (x_pos, SLOT_Y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
        
    # --- PROCESSUS D'ANALYSE ---
    # Découper la grille et analyser
    grid_crop = img[GRID_Y : GRID_Y + GRID_H, GRID_X : GRID_X + GRID_W]
    detected_grid = extract_grid(grid_crop)
    
    # Découper et analyser les 3 formes
    detected_shapes = []
    for x_pos in SLOT_X_POSITIONS:
        slot_crop = img[SLOT_Y : SLOT_Y + SLOT_H, x_pos : x_pos + SLOT_W]
        shape_matrix, _ = extract_shape_from_slot(slot_crop)
        detected_shapes.append(shape_matrix)
        
    # --- AFFICHAGE DES RÉSULTATS DANS LA CONSOLE ---
    print("\n" + "=" * 30)
    print("   GRILLE DETECTEE (8x8) :")
    print("=" * 30)
    for r in detected_grid:
        print("  " + " ".join(["█" if cell else "·" for cell in r]))
    print("=" * 30)
    
    print("\n" + "=" * 30)
    print("   PIÈCES DETECTEES (5x5) :")
    print("=" * 30)
    for idx, shape in enumerate(detected_shapes):
        print(f" Pièce {idx+1} :")
        for r in shape:
            row_str = "".join(["█" if cell else "·" for cell in r])
            if np.any(r):
                print(f"   {row_str}")
        if not np.any(shape):
            print("   [Vide]")
        print("-" * 30)
        
    # Sauvegarder l'image de calibration avec les rectangles rouges d'alignement
    output_path = "calibration_result.png"
    cv2.imwrite(output_path, annotated_img)
    print(f"\n[+] Image de calibration enregistrée sous : '{output_path}'")
    print("[*] Ouvrez 'calibration_result.png' pour vérifier si les rectangles encadrent parfaitement votre grille et vos formes.")
    print("[*] Ajustez les valeurs dans 'autopilot/config.py' si nécessaire.")


if __name__ == "__main__":
    main()