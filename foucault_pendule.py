#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
==============================================================================
  PENDULE DE FOUCAULT  -  Simulation interactive (Python / NumPy / Matplotlib)
==============================================================================
  Cours de sciences du numérique - Ingénieurs 1re année / Safran

  OBJECTIFS
    - Modéliser le mouvement d'un pendule soumis à la rotation terrestre.
    - Simuler l'expérience à n'importe quelle latitude : CLIC SUR LE GLOBE
      (+ raccourcis Équateur, Paris - Panthéon, Pôle Nord).
    - Observer la précession du plan d'oscillation.
    - Comparer la vitesse de précession selon la latitude.

  MODÈLE PHYSIQUE  (référentiel terrestre, petites oscillations)
    x : vers l'Est, y : vers le Nord, origine à la verticale du point d'attache
        x'' = -w0^2 x + 2 Wz y'
        y'' = -w0^2 y - 2 Wz x'        avec  Wz = W_T sin(phi),  w0 = sqrt(g/L)
    - seul le terme de Coriolis lié à la composante verticale de W_T agit
      sur le mouvement horizontal (la composante horizontale ne couple que
      le mouvement vertical, négligeable pour de petites oscillations) ;
    - la force centrifuge d'entraînement est incluse dans g.
    Prédiction : le plan tourne à la vitesse Wz
        -> période de Foucault  T_F = T_sidéral / |sin(phi)|
        -> sens horaire dans l'hémisphère Nord, anti-horaire au Sud, nul à l'équateur.

  MÉTHODE NUMÉRIQUE
    Runge-Kutta d'ordre 4 à pas fixe (dt = 0,04 s, ~410 pas par oscillation),
    validé EN CONTINU contre la solution analytique exacte (z = x + i y) :
        z(t) = exp(-i Wz t) [ z0 cos(wt) + i (Wz/w) z0 sin(wt) ],  w = sqrt(w0^2 + Wz^2)
    La vitesse de précession est MESURÉE sur la simulation : orientation du
    pendule à chaque point de rebroussement, puis régression linéaire alpha(t).

  FACTEUR D'AMPLIFICATION k
    À Paris, le plan fait un tour en ~31,8 h. Pour l'observer en classe, W_T
    peut être multiplié par k (curseur). La précession reste exactement Wz
    (cf. solution analytique) : les résultats sont reconvertis en valeurs RÉELLES.

  UTILISATION  (depuis PyCharm : ouvrir main.py puis bouton ▶ vert, ou Maj+F10)
    python main.py                -> application interactive
    python main.py --verif        -> tableau de validation (console)
    python main.py --capture a.png [--t 150] [--lat 48.85] [--compare]

  COMMANDES
    Clic sur le globe : choisir le lieu      Glisser : faire tourner le globe
    Clic sur la courbe "précession/latitude" : choisir directement la latitude
    Espace : pause     R : relancer     T : trace complète on/off
    1 / 2 / 3 : Équateur / Paris / Pôle Nord     C : fenêtre de comparaison

  Dépendances : numpy, matplotlib >= 3.5     (Jupyter : %matplotlib widget)
==============================================================================
"""
import argparse
import math
import time


def _parse_args():
    p = argparse.ArgumentParser(description="Simulation du pendule de Foucault")
    p.add_argument("--verif", action="store_true", help="validation numérique (console)")
    p.add_argument("--capture", metavar="PNG", help="enregistre une image sans interface")
    p.add_argument("--t", type=float, default=150.0, help="temps simulé avant capture (s)")
    p.add_argument("--lat", type=float, default=None, help="latitude (°) pour la capture")
    p.add_argument("--lon", type=float, default=None, help="longitude (°) pour la capture")
    p.add_argument("--compare", action="store_true", help="capture de la fenêtre de comparaison")
    return p.parse_known_args()[0]          # parse_known_args : compatible Jupyter


ARGS = _parse_args()

import numpy as np
import matplotlib

def _choose_backend():
    """Force une vraie fenêtre interactive.
    PyCharm affiche sinon les figures comme images fixes dans son panneau
    « Plots » (backend_interagg) : ni animation, ni clic sur le globe."""
    if ARGS.capture or ARGS.verif:
        matplotlib.use("Agg")
        return
    current = dict.__getitem__(matplotlib.rcParams, "backend")   # sans déclencher la résolution auto
    if isinstance(current, str) and current.lower() == "agg":   # déjà imposé (navigateur / tests)
        return
    try:
        import tkinter  # noqa: F401  (fourni avec Python pour Windows)
        matplotlib.use("TkAgg")
        return
    except Exception:
        pass
    for mod in ("PyQt6", "PySide6", "PyQt5", "PySide2"):
        try:
            __import__(mod)
            matplotlib.use("QtAgg")
            return
        except Exception:
            continue


_choose_backend()

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyBboxPatch, Wedge
from matplotlib.path import Path
from matplotlib.text import Text
from matplotlib.widgets import Slider
import matplotlib.patheffects as pe

# =============================================================================
# 1. CONSTANTES PHYSIQUES  (pendule du Panthéon, 1851)
# =============================================================================
G = 9.80665                          # m/s²
T_SIDERAL = 86164.0905               # s  (jour sidéral)
OMEGA_T = 2 * math.pi / T_SIDERAL    # rad/s  vitesse de rotation terrestre
L_PEND = 67.0                        # m   longueur du câble
M_BOB = 28.0                         # kg  masse de la sphère (information)
A0 = 3.0                             # m   amplitude initiale
W0 = math.sqrt(G / L_PEND)           # rad/s pulsation propre
T0 = 2 * math.pi / W0                # s   période propre (~16,4 s)
RATE_MAX = 360.0 / (T_SIDERAL / 3600.0)   # °/h  précession au pôle (~15,04 °/h)

DT = 0.04                            # s   pas d'intégration RK4
SAMPLE_EVERY = 2                     # échantillonnage de la trace (tous les 2 pas)
TRAIL_SECONDS = 5.5 * T0             # durée de la traînée lumineuse
N_PINS = 48                          # quilles disposées autour du pendule
PIN_R = 0.965 * A0
PIN_HIT = 0.10                       # m  distance de renversement

PRESETS = {
    "equateur": (0.0, -78.45, "Équateur"),
    "paris": (48.8462, 2.3464, "Paris"),
    "pole": (90.0, 0.0, "Pôle Nord"),
}

# =============================================================================
# 2. THÈME GRAPHIQUE
# =============================================================================
BG = "#0a0f1d"
CARD = "#111a2e"
CARD2 = "#16213a"
EDGE = "#263453"
TEXT = "#e8eefb"
MUTED = "#8b98b6"
ACCENT = "#4cc9f0"
GOLD = "#ffb703"
CORAL = "#ff6b6b"
GREEN = "#5bd69f"
VIOLET = "#b388ff"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "dejavusans",
    "toolbar": "None",
    "figure.facecolor": BG,
    "savefig.facecolor": BG,
    "axes.unicode_minus": True,
})
for _k in ("keymap.home", "keymap.back", "keymap.forward", "keymap.pan", "keymap.zoom",
           "keymap.grid", "keymap.grid_minor", "keymap.xscale", "keymap.yscale",
           "keymap.save", "keymap.copy"):
    if _k in plt.rcParams:
        plt.rcParams[_k] = []


def style_axes(ax):
    ax.set_facecolor(CARD2)
    for s in ax.spines.values():
        s.set_color(EDGE)
    ax.tick_params(colors=MUTED, labelsize=8.5, length=3)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)
    ax.grid(True, color=EDGE, lw=0.6, alpha=0.7)
    ax.set_axisbelow(True)


def fmt_lat(lat):
    if abs(lat) < 0.005:
        return "0.00°"
    return f"{abs(lat):.2f}° {'N' if lat > 0 else 'S'}"


def fmt_lon(lon):
    if abs(lon) < 0.005:
        return "0.00°"
    return f"{abs(lon):.2f}° {'E' if lon > 0 else 'O'}"


def real_rate_deg_h(lat):
    """Vitesse de précession réelle (°/h), signée (+ = horaire)."""
    return RATE_MAX * math.sin(math.radians(lat))


def sense_text(lat):
    if abs(lat) < 0.05:
        return "aucune rotation"
    return "horaire ↻" if lat > 0 else "anti-horaire ↺"


# =============================================================================
# 3. GÉOGRAPHIE SIMPLIFIÉE (contours approchés lon/lat, en degrés)
# =============================================================================
LAND = {
    "Amérique du Nord": [(-168, 66), (-162, 70), (-156, 71.3), (-140, 70), (-128, 70), (-115, 68), (-100, 68),
        (-95, 71.5), (-90, 69), (-85, 66.5), (-87, 64), (-94, 61), (-94, 58.5), (-90, 57), (-85, 55.3),
        (-82, 52.5), (-79.5, 51.5), (-78.8, 55), (-77, 60), (-78, 62.3), (-73, 62), (-70, 61), (-65, 60),
        (-64, 58.5), (-61.5, 56), (-56, 52), (-60, 47), (-66, 44), (-70, 42), (-74, 40), (-76, 35),
        (-81, 31), (-80, 25.5), (-82, 27), (-84, 30), (-90, 29), (-97, 27.5), (-97.5, 22), (-95, 18.5),
        (-91, 18.5), (-87, 21.5), (-88, 16), (-83.5, 15), (-83.5, 11), (-79.5, 9), (-77.5, 8), (-80, 7.5),
        (-83, 8.5), (-86, 11), (-91.5, 14), (-96, 15.7), (-105, 19.5), (-106, 23), (-112, 29),
        (-114.5, 31), (-110, 23), (-112, 24.5), (-115, 29.5), (-117, 32.5), (-121, 34.5), (-124, 40),
        (-124, 46), (-125, 50), (-133, 55), (-140, 59.5), (-147, 60.5), (-153, 57.5), (-158, 56.5),
        (-165, 54.5), (-158, 58.5), (-165, 60.5), (-165, 63), (-161, 64.5), (-168, 66)],
    "Groenland": [(-73, 78), (-60, 82), (-30, 83.5), (-20, 82), (-18, 77), (-21, 72), (-24, 70), (-32, 68),
        (-40, 65), (-43, 60), (-48, 61), (-52, 65), (-54, 69), (-58, 75), (-66, 76.5), (-73, 78)],
    "Arctique canadien": [(-120, 71.5), (-110, 68.5), (-100, 69.5), (-95, 74), (-90, 76.5), (-80, 76.5),
        (-70, 79), (-62, 82.5), (-90, 81), (-110, 78), (-122, 76), (-125, 72), (-120, 71.5)],
    "Baffin": [(-61.5, 66.5), (-65, 62), (-71, 62.8), (-78, 64.5), (-74, 67.5), (-81, 69.5), (-90, 72),
        (-80, 73.8), (-70, 72), (-61.5, 66.5)],
    "Amérique du Sud": [(-77, 8), (-72, 12), (-64, 10.7), (-60, 8.5), (-52, 5), (-50, 0), (-44, -2.5),
        (-35, -5), (-35, -9), (-39, -13), (-39.5, -18), (-41, -22), (-48, -25.5), (-48.5, -28.5),
        (-53, -34), (-58, -34.5), (-57, -38), (-62, -39), (-65, -41), (-64, -43), (-67.5, -46), (-66, -48),
        (-69, -51.5), (-68.5, -54.5), (-73, -53), (-75, -50), (-74, -44), (-73.5, -37), (-71.5, -30),
        (-70.5, -23), (-70.3, -18.5), (-76, -14), (-79, -8), (-81, -5), (-80, -1), (-80, 1.5),
        (-77.5, 4), (-77.5, 6.5), (-77, 8)],
    "Eurasie": [(-9.5, 37), (-9, 43), (-2, 43.5), (-1.5, 46), (-4.5, 48.5), (1.5, 50.5), (4, 51.5), (8, 53.5),
        (8.5, 57), (10.5, 57.5), (10.5, 54.5), (14, 54), (18.5, 54.8), (21, 55.5), (21.5, 57.5), (24, 57.5),
        (23.5, 59.5), (29, 60), (25, 60.3), (22.5, 60.4), (21.5, 62.5), (25, 65), (21.5, 65.8), (17, 62),
        (18.5, 60), (16.5, 56.5), (12.8, 55.5), (11, 58.5), (8, 58), (5.5, 59), (5, 62), (10, 64),
        (14, 67.5), (19, 70), (25, 71), (31, 70), (41, 67.5), (44, 68.5), (54, 68.5), (60, 69.5),
        (68, 68.5), (70, 73), (80, 72.5), (88, 75.5), (100, 77), (105, 77.5), (113, 73.5), (130, 71.5),
        (140, 72.5), (150, 71.5), (160, 70), (170, 70), (180, 69), (180, 65), (178, 64.5), (173, 61),
        (163, 60), (162, 57), (160, 53), (156.7, 51), (156, 57), (160, 61.5), (154, 59.2), (143, 59.3),
        (137, 54), (141, 52.5), (140, 48), (135, 43.5), (130, 42.5), (129.5, 35.5), (126.5, 34.5),
        (126, 37.5), (125, 39.5), (121.5, 39), (121.5, 41), (118, 39), (119, 37), (122.5, 37), (119, 35),
        (121.8, 31.5), (122, 29.5), (119.5, 25.5), (116, 22.8), (110.5, 21), (108, 21.5), (106, 20),
        (105.8, 18.5), (109, 13.5), (109.3, 11.5), (105, 8.6), (103, 10.5), (100.9, 13.2), (99.2, 10.3),
        (100.3, 7), (103.5, 1.5), (101, 2.8), (98.5, 8), (98.5, 13), (97.5, 16.5), (94.5, 16), (94, 19.5),
        (92, 22), (90, 22), (87, 21.5), (86.5, 20), (80.2, 15.5), (80, 10), (77.5, 8), (76.3, 10),
        (73, 17), (72.8, 21), (70, 21), (68.5, 23.5), (66.5, 25.3), (61.5, 25.2), (57.5, 25.8),
        (56.4, 27), (52, 27.8), (50, 30), (48, 30), (49.5, 27), (51.5, 24.5), (55, 24), (56.3, 26),
        (56.5, 24), (59.8, 22.5), (57, 18.8), (55, 17), (52, 15.5), (45, 12.8), (43.3, 12.6),
        (42.6, 15.5), (39, 21), (37, 25), (35, 28), (34.9, 29.5), (34.2, 27.8), (32.6, 29.9),
        (32.3, 31.2), (34.5, 31.6), (35.1, 33), (36, 35), (36, 36.7), (32, 36.2), (30, 36.2), (27, 37),
        (26.5, 39.5), (26, 40.6), (23, 40.5), (24, 38), (22.5, 36.5), (21, 38.3), (19.5, 40), (19.5, 42),
        (16, 43.5), (13.5, 45.6), (12.4, 45), (12.5, 44), (14, 42.5), (16, 41.4), (18.5, 40.2),
        (17, 40.5), (16, 38), (15.7, 38), (15.8, 40), (14, 40.8), (12, 41.8), (10.2, 43.8), (8.8, 44.4),
        (7.5, 43.8), (4, 43.5), (3, 42.3), (3.2, 41.8), (0.8, 41), (0, 39), (-0.7, 37.6), (-2, 36.7),
        (-5, 36.3), (-6.4, 36.8), (-7.5, 37.2), (-9, 37), (-9.5, 37)],
    "Afrique": [(32.5, 29.9), (32.2, 31.3), (29, 30.9), (25, 31.8), (20, 30.8), (19, 30.3), (15.5, 32),
        (11, 33.5), (10, 37), (3, 36.8), (-2, 35), (-6, 35.8), (-10, 30), (-13, 27.5), (-17, 21),
        (-17, 14.5), (-15, 11), (-13, 8), (-8, 4.5), (-3, 5), (2, 6.3), (5, 6), (8.5, 4.5), (9.6, 3.5),
        (9.5, 1), (9, -1), (12, -5), (13.5, -11), (12, -17), (14.5, -23), (16.5, -28.6), (18.5, -34),
        (20, -34.8), (25, -34), (30, -31), (32.8, -26), (35.5, -24), (35.5, -21), (39, -17), (40.5, -14),
        (40, -10), (39.3, -6), (40.5, -2.5), (43, 0.5), (46, 2.5), (48.5, 5), (51, 10.5), (51.2, 12),
        (48, 11.2), (44, 10.5), (43.3, 11.5), (42.5, 13), (41.5, 14), (39, 16.5), (37.4, 18.5),
        (36.5, 22), (35.5, 24), (33.5, 27), (32.5, 29.9)],
    "Grande-Bretagne": [(-5.7, 50), (1.4, 51.2), (1.7, 52.7), (0, 53.5), (-1.5, 55), (-2, 56), (-1.8, 57.6),
        (-3.5, 58.6), (-5, 58.6), (-6.2, 57.5), (-5.5, 56), (-4.8, 54.8), (-3, 54.5), (-3.2, 53.4),
        (-4.5, 52.8), (-5, 51.7), (-3, 51.4), (-5.7, 50)],
    "Irlande": [(-6, 52), (-6, 54), (-7.5, 55.2), (-10, 54), (-10.2, 51.6), (-8, 51.6), (-6, 52)],
    "Islande": [(-24, 65.5), (-22, 66.4), (-16, 66.5), (-13.5, 65), (-15, 64.2), (-18, 63.4), (-22.7, 63.8),
        (-24, 65.5)],
    "Japon": [(129.8, 33.2), (131.3, 31.3), (132, 33.8), (135.2, 33.5), (137, 34.6), (140, 35), (141, 38),
        (142, 40), (141.5, 41.5), (145.5, 43.3), (141.6, 45.5), (140, 43), (140, 41), (140, 39.5),
        (139, 38), (137, 37), (136, 35.6), (133, 35.5), (131, 34.6), (129.8, 33.2)],
    "Sri Lanka": [(79.8, 6), (80, 9.8), (81.8, 7.5), (81.2, 6.2), (79.8, 6)],
    "Madagascar": [(44, -25), (47, -25), (50.5, -15.5), (49.3, -12), (47, -15), (44.3, -16.5), (43.3, -22),
        (44, -25)],
    "Australie": [(113.5, -22), (114, -26), (115, -34.3), (118, -35), (123, -34), (129, -31.6), (134, -32.5),
        (138, -35.5), (140, -38), (146.5, -39), (150, -37.5), (153, -31), (153.5, -28), (153, -25),
        (149, -21), (146, -18.5), (145.3, -15), (142.5, -10.7), (141.5, -13), (141.5, -17),
        (139.5, -17.5), (136, -15), (136.8, -12), (132, -11.3), (129.5, -15), (126, -14), (122, -17.5),
        (121, -19.5), (117, -20.7), (113.5, -22)],
    "Tasmanie": [(144.6, -40.7), (148.3, -40.9), (148, -43.2), (146, -43.6), (144.6, -40.7)],
    "NZ Nord": [(172.7, -34.4), (175, -37), (178.5, -37.7), (176.8, -39.5), (175, -41.5), (173.8, -39.2),
        (174.5, -36.8), (172.7, -34.4)],
    "NZ Sud": [(172.7, -40.5), (174.3, -41.7), (173, -43.8), (171, -44.5), (169, -46.6), (166.5, -46),
        (168, -44), (171.5, -41.7), (172.7, -40.5)],
    "Sumatra": [(95.3, 5.6), (98, 4), (104, -2), (106, -5.8), (104.5, -5.9), (101, -2.5), (98.5, 1.6), (95.3, 5.6)],
    "Java": [(105.2, -6.8), (110, -6.4), (114.5, -7.7), (114.4, -8.7), (110, -8.1), (106, -7.4), (105.2, -6.8)],
    "Bornéo": [(109, 1.5), (110, -1.5), (111.5, -3), (116, -4), (116.5, -1), (118, 1), (119, 5), (117, 7),
        (116, 6.5), (113.5, 4.5), (111, 2.5), (109, 1.5)],
    "Sulawesi": [(119.4, -5.5), (120.5, -5.6), (120.5, -3), (123, -4.5), (121, -1), (125, 1.5), (121, 1),
        (120, 0.5), (119, -2), (119.4, -5.5)],
    "Nouvelle-Guinée": [(131, -1.3), (134, -0.8), (138, -1.5), (141, -2.6), (145.7, -4.8), (147.5, -6),
        (150.8, -10.3), (147, -10), (144, -7.8), (141, -9.2), (138, -8.2), (137.5, -5), (134.5, -4),
        (132, -2.8), (131, -1.3)],
    "Luçon": [(120, 18.5), (122.3, 18.5), (122, 16), (124, 13), (121.5, 13.8), (120.6, 14.5), (120, 16), (120, 18.5)],
    "Mindanao": [(122, 7), (125.5, 9.8), (126.6, 7), (125.4, 5.6), (124, 6.3), (122, 7)],
    "Cuba": [(-85, 21.8), (-81, 23.1), (-77, 22.3), (-74.2, 20.2), (-77.5, 19.9), (-80, 21.7), (-85, 21.8)],
    "Hispaniola": [(-74.5, 18.4), (-72.8, 19.9), (-69, 19.6), (-68.3, 18.6), (-71.5, 17.6), (-74.5, 18.4)],
    "Terre-Neuve": [(-59.5, 47.6), (-55.5, 51.6), (-52.7, 47.5), (-56, 47), (-59.5, 47.6)],
    "Svalbard": [(11, 78.5), (16, 80), (27, 80), (20, 77), (15, 77), (11, 78.5)],
    "Nouvelle-Zemble": [(52, 71), (57, 70.5), (69, 76.5), (62, 76.8), (52, 71)],
    "Sakhaline": [(142, 46), (143.5, 46.5), (143, 53.5), (142.3, 54.3), (141.7, 51), (142, 46)],
    "Taïwan": [(120.1, 23), (121.5, 25.3), (121.9, 24.5), (120.8, 21.9), (120.1, 23)],
    "Hainan": [(108.6, 19), (110.6, 20.1), (111, 19.6), (109.5, 18.2), (108.6, 19)],
    "Antarctique": [(-180, -90), (-180, -78), (-160, -77.5), (-150, -76), (-130, -74), (-110, -74),
        (-100, -72.5), (-80, -72.5), (-70, -68), (-63, -64.5), (-58, -63.5), (-62, -68), (-60, -73),
        (-45, -78), (-30, -77), (-20, -73), (-10, -71), (0, -70), (20, -70), (40, -69), (55, -66.5),
        (70, -67.5), (80, -67), (90, -66), (100, -65.5), (110, -66), (120, -66.5), (135, -66),
        (150, -68), (165, -70), (170, -72), (165, -78), (180, -78), (180, -90)],
}
WATER = {
    "Mer Noire": [(28, 41.2), (28, 43.5), (30, 45.5), (33, 46), (35, 45), (38, 47), (39.5, 44.5), (41.5, 41.6),
        (36, 41.5), (31, 41.1), (28, 41.2)],
    "Caspienne": [(47, 44), (49, 46.7), (53, 47), (51, 45), (51, 43), (53, 41), (54, 37), (51, 36.6),
        (49, 37.5), (49.5, 40.5), (47, 44)],
}
ICE = ("Groenland", "Antarctique", "Svalbard")

PLACES = [
    ("Paris — Panthéon", 48.8462, 2.3464), ("Pôle Nord", 90, 0), ("Pôle Sud", -90, 0),
    ("Toulouse", 43.60, 1.44), ("Marseille", 43.30, 5.37), ("Lyon", 45.76, 4.84), ("Lille", 50.63, 3.06),
    ("Bordeaux", 44.84, -0.58), ("Strasbourg", 48.57, 7.75), ("Brest", 48.39, -4.49), ("Nantes", 47.22, -1.55),
    ("Londres", 51.51, -0.13), ("Madrid", 40.42, -3.70), ("Rome", 41.90, 12.50), ("Berlin", 52.52, 13.40),
    ("Moscou", 55.75, 37.62), ("Reykjavik", 64.15, -21.94), ("Le Caire", 30.04, 31.24),
    ("Dakar", 14.69, -17.44), ("Nairobi", -1.29, 36.82), ("Le Cap", -33.92, 18.42),
    ("New York", 40.71, -74.01), ("Montréal", 45.50, -73.57), ("Los Angeles", 34.05, -118.24),
    ("Mexico", 19.43, -99.13), ("Quito", -0.18, -78.47), ("Kourou", 5.16, -52.65),
    ("Rio de Janeiro", -22.91, -43.17), ("Buenos Aires", -34.60, -58.38), ("Ushuaïa", -54.80, -68.30),
    ("Mumbai", 19.08, 72.88), ("Singapour", 1.35, 103.82), ("Pékin", 39.90, 116.40),
    ("Tokyo", 35.68, 139.69), ("Sydney", -33.87, 151.21), ("Auckland", -36.85, 174.76),
]


def great_circle_deg(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    c = math.sin(p1) * math.sin(p2) + math.cos(p1) * math.cos(p2) * math.cos(dl)
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


class EarthTexture:
    """Masque terre/mer + texture couleur précalculés sur une grille lat/lon."""

    RES = 0.5

    def __init__(self):
        r = self.RES
        lats = np.arange(-90 + r / 2, 90, r)
        lons = np.arange(-180 + r / 2, 180, r)
        LON, LAT = np.meshgrid(lons, lats)
        pts = np.column_stack([LON.ravel(), LAT.ravel()])
        land = np.zeros(len(pts), bool)
        ice = np.zeros(len(pts), bool)

        def inside(poly):
            P = np.asarray(poly, float)
            lo, hi = P.min(0), P.max(0)
            sel = np.all((pts >= lo) & (pts <= hi), axis=1)
            m = np.zeros(len(pts), bool)
            if sel.any():
                m[sel] = Path(P).contains_points(pts[sel])
            return m

        for name, poly in LAND.items():
            m = inside(poly)
            land |= m
            if name in ICE:
                ice |= m
        for poly in WATER.values():
            land &= ~inside(poly)

        self.land = land.reshape(LAT.shape)
        self.ice = (ice.reshape(LAT.shape) | (self.land & (np.abs(LAT) > 74)))
        self.nlat, self.nlon = LAT.shape

        # --- couleurs des terres : climat approché par la latitude + déserts
        a = np.abs(LAT)
        land_rgb = np.stack([np.interp(a, [0, 15, 35, 55, 70, 90], c) for c in
                             ([0.11, 0.16, 0.27, 0.36, 0.48, 0.60],
                              [0.36, 0.40, 0.46, 0.44, 0.47, 0.60],
                              [0.16, 0.18, 0.22, 0.27, 0.36, 0.55])], -1)
        sig = lambda v: 1.0 / (1.0 + np.exp(-v))
        desert = np.zeros_like(LAT)
        for lo1, lo2, la1, la2 in [(-17, 60, 15, 33), (40, 60, 12, 30), (120, 146, -32, -19),
                                   (88, 115, 37, 47), (12, 26, -29, -17), (-118, -103, 27, 37),
                                   (-72, -68, -28, -18), (55, 72, 25, 40)]:
            w = sig((LON - lo1) / 2.5) * sig((lo2 - LON) / 2.5) * sig((LAT - la1) / 2) * sig((la2 - LAT) / 2)
            desert = np.maximum(desert, w)
        sand = np.array([0.80, 0.67, 0.44])
        land_rgb = land_rgb * (1 - desert[..., None] * 0.85) + sand * desert[..., None] * 0.85
        noise = 1 + 0.07 * np.sin(np.radians(LON) * 7.3 + np.radians(LAT) * 3.1) \
                  * np.cos(np.radians(LAT) * 9.7 - np.radians(LON) * 2.3)
        land_rgb *= noise[..., None]
        land_rgb[self.ice] = (0.93, 0.95, 0.98)

        # --- océans : bleu profond + halo plus clair près des côtes
        coast = self.land.astype(float)
        for _ in range(4):  # flou boîte séparable
            coast = (coast + np.roll(coast, 1, 0) + np.roll(coast, -1, 0)) / 3
            coast = (coast + np.roll(coast, 1, 1) + np.roll(coast, -1, 1)) / 3
        deep = np.array([0.035, 0.13, 0.30])
        polar = np.array([0.06, 0.20, 0.33])
        shallow = np.array([0.10, 0.36, 0.55])
        ocean_rgb = deep + (polar - deep) * (a / 90.0)[..., None] ** 2
        cw = np.clip(coast * 2.2, 0, 1)[..., None]
        ocean_rgb = ocean_rgb * (1 - cw) + shallow * cw

        self.tex = np.where(self.land[..., None], land_rgb, ocean_rgb).astype(np.float32)
        self.ocean = (~self.land).astype(np.float32)

    def index(self, lat, lon):
        i = np.clip(((np.asarray(lat) + 90) / self.RES).astype(np.int32), 0, self.nlat - 1)
        j = np.clip((((np.asarray(lon) + 180) % 360) / self.RES).astype(np.int32), 0, self.nlon - 1)
        return i, j

    def is_land(self, lat, lon):
        i, j = self.index(lat, lon)
        return bool(self.land[i, j])

    def describe(self, lat, lon):
        if lat > 89.5:
            return "Pôle Nord"
        if lat < -89.5:
            return "Pôle Sud"
        best, dmin = None, 1e9
        for name, la, lo in PLACES:
            d = great_circle_deg(lat, lon, la, lo)
            if d < dmin:
                best, dmin = name, d
        if dmin < 0.4:
            return best
        if dmin < 2.5:
            return f"près de {best}"
        return "Terre ferme" if self.is_land(lat, lon) else "Océan"


# =============================================================================
# 4. MOTEUR PHYSIQUE : pendule(s) de Foucault, RK4 vectorisé
# =============================================================================
class TraceBuffer:
    """Trace complète (sous-échantillonnée si elle devient longue)."""

    CAP = 40000

    def __init__(self, n):
        self.buf = np.empty((self.CAP, n, 2))
        self.size = 0
        self.stride = 1
        self._skip = 0

    def append(self, xy):
        self._skip += 1
        if self._skip < self.stride:
            return
        self._skip = 0
        if self.size == self.CAP:
            half = self.buf[:self.size:2].copy()
            self.size = len(half)
            self.buf[:self.size] = half
            self.stride *= 2
        self.buf[self.size] = xy
        self.size += 1

    def view(self):
        return self.buf[:self.size]


class FoucaultSim:
    """n pendules identiques placés à des latitudes différentes, intégrés ensemble."""

    def __init__(self, lats_deg, k=400.0):
        self.lats = np.atleast_1d(np.asarray(lats_deg, float)).copy()
        self.n = len(self.lats)
        self.k = float(k)
        ang = np.linspace(0, 2 * np.pi, N_PINS, endpoint=False)
        self.pin_xy = np.column_stack([PIN_R * np.sin(ang), PIN_R * np.cos(ang)])
        n_trail = int(TRAIL_SECONDS / (DT * SAMPLE_EVERY))
        self._trail_n = n_trail
        self.reset()

    # ---- paramètres ---------------------------------------------------------
    @property
    def omega_z(self):
        """Composante verticale (amplifiée) de la rotation terrestre, rad/s."""
        return self.k * OMEGA_T * np.sin(np.radians(self.lats))

    def set_latitudes(self, lats):
        self.lats = np.atleast_1d(np.asarray(lats, float)).copy()
        self.reset()

    def set_k(self, k):
        self.k = float(k)
        self.reset()

    # ---- état ---------------------------------------------------------------
    def reset(self):
        n = self.n
        self.step_count = 0
        self._carry = 0.0
        self.s = np.zeros((n, 4))           # x, y, vx, vy
        self.s[:, 1] = A0                   # lâché sans vitesse, plan initial Nord-Sud
        self._r2_prev = np.full(n, A0 * A0)
        self._r2_prev2 = np.full(n, A0 * A0)
        self._xy_prev = self.s[:, :2].copy()
        self._raw_last = np.zeros(n)
        self._acc = np.zeros(n)
        self.meas_t = [[0.0] for _ in range(n)]
        self.meas_a = [[0.0] for _ in range(n)]
        self.trace = TraceBuffer(n)
        self.trace.append(self.s[:, :2])
        self._trail = np.empty((2 * self._trail_n, n, 2))
        self._trail[0] = self.s[:, :2]
        self._trail_size = 1
        self.knocked = np.zeros((n, N_PINS), bool)

    @property
    def t(self):
        return self.step_count * DT

    # ---- équations du mouvement ----------------------------------------------
    def _deriv(self, s, oz):
        x, y, vx, vy = s[:, 0], s[:, 1], s[:, 2], s[:, 3]
        ax = -W0 * W0 * x + 2.0 * oz * vy
        ay = -W0 * W0 * y - 2.0 * oz * vx
        return np.column_stack((vx, vy, ax, ay))

    def advance(self, duration):
        """Avance la simulation de `duration` secondes (pas fixe DT, RK4)."""
        self._carry += duration
        nsteps = int(self._carry / DT)
        self._carry -= nsteps * DT
        oz = self.omega_z
        h = DT
        for _ in range(nsteps):
            s = self.s
            k1 = self._deriv(s, oz)
            k2 = self._deriv(s + 0.5 * h * k1, oz)
            k3 = self._deriv(s + 0.5 * h * k2, oz)
            k4 = self._deriv(s + h * k3, oz)
            self.s = s + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
            self.step_count += 1
            self._detect_turning_points()
            if self.step_count % SAMPLE_EVERY == 0:
                xy = self.s[:, :2]
                self.trace.append(xy)
                self._push_trail(xy)
                d2 = ((xy[:, None, :] - self.pin_xy[None]) ** 2).sum(-1)
                self.knocked |= d2 < PIN_HIT * PIN_HIT

    def _push_trail(self, xy):
        if self._trail_size == len(self._trail):
            keep = self._trail_n
            self._trail[:keep] = self._trail[self._trail_size - keep:self._trail_size]
            self._trail_size = keep
        self._trail[self._trail_size] = xy
        self._trail_size += 1

    def trail(self, i):
        a = max(0, self._trail_size - self._trail_n)
        return self._trail[a:self._trail_size, i]

    # ---- MESURE de la précession ----------------------------------------------
    def _detect_turning_points(self):
        """Aux maxima de r = |OM|, on relève l'azimut du pendule (mod 180°)."""
        xy = self.s[:, :2]
        r2 = (xy * xy).sum(1)
        peak = (self._r2_prev > self._r2_prev2) & (self._r2_prev >= r2) & (self._r2_prev > 0.3 * A0 * A0)
        if peak.any():
            tp = (self.step_count - 1) * DT
            for i in np.flatnonzero(peak):
                px, py = self._xy_prev[i]
                raw = math.atan2(px, py)                       # azimut, horaire depuis le Nord
                d = (raw - self._raw_last[i] + math.pi / 2) % math.pi - math.pi / 2
                self._acc[i] += d
                self._raw_last[i] = raw
                self.meas_t[i].append(tp)
                self.meas_a[i].append(self._acc[i])
        self._r2_prev2 = self._r2_prev
        self._r2_prev = r2
        self._xy_prev = xy.copy()

    def measured_angle(self, i):
        return self.meas_a[i][-1]

    def measured_rate(self, i):
        """Régression linéaire alpha = w t (rad/s), ou None si trop peu de points."""
        if len(self.meas_t[i]) < 4:
            return None
        t = np.asarray(self.meas_t[i])
        a = np.asarray(self.meas_a[i])
        return float((t * a).sum() / (t * t).sum())

    def theory_angle(self, i):
        return float(self.omega_z[i] * self.t)

    # ---- validation : solution analytique exacte -----------------------------
    def analytic_xy(self, i):
        oz = float(self.omega_z[i])
        w = math.sqrt(W0 * W0 + oz * oz)
        t = self.t
        z0 = 1j * A0
        z = np.exp(-1j * oz * t) * (z0 * math.cos(w * t) + 1j * (oz / w) * z0 * math.sin(w * t))
        return z.real, z.imag

    def analytic_error(self, i):
        xa, ya = self.analytic_xy(i)
        return math.hypot(self.s[i, 0] - xa, self.s[i, 1] - ya)


# =============================================================================
# 5. COMPOSANTS GRAPHIQUES
# =============================================================================
class UIButton:
    """Bouton arrondi avec survol et état actif (plus soigné que widgets.Button)."""

    STYLES = {
        "normal": dict(face=CARD2, hover="#22304f", edge=EDGE, text=TEXT),
        "primary": dict(face="#12405a", hover="#185373", edge=ACCENT, text=TEXT),
        "active": dict(face="#0f3b4e", hover="#14506a", edge=ACCENT, text=ACCENT),
    }

    def __init__(self, fig, rect, label, callback, kind="normal"):
        self.ax = fig.add_axes(rect)
        self.ax.set_axis_off()
        self.ax.set_navigate(False)
        self.kind = kind
        self.active = False
        self.hover = False
        self.callback = callback
        self.patch = FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0,rounding_size=0.1",
                                    transform=self.ax.transAxes, lw=1.1, clip_on=False)
        self.ax.add_patch(self.patch)
        self.text = self.ax.text(0.5, 0.5, label, transform=self.ax.transAxes, ha="center",
                                 va="center", fontsize=9.5, fontweight="bold")
        self.restyle()

    def set_label(self, s):
        self.text.set_text(s)

    def artists(self):
        return [self.patch, self.text]

    def restyle(self):
        st = self.STYLES["active" if self.active else self.kind]
        self.patch.set_facecolor(st["hover"] if self.hover else st["face"])
        self.patch.set_edgecolor(st["edge"])
        self.text.set_color(st["text"])

    def update_shape(self):
        bb = self.ax.get_window_extent()
        if bb.height > 0:
            a = bb.width / bb.height
            self.patch.set_mutation_aspect(a)
            self.patch.set_boxstyle("round", pad=0, rounding_size=0.32 / a)


class BlitManager:
    """Rendu fluide : le décor statique est mis en cache, seuls les éléments
    mobiles (groupes d'artistes 'animés') sont redessinés à chaque image."""

    def __init__(self, fig, enabled=True):
        self.fig = fig
        self.cv = fig.canvas
        self.enabled = bool(enabled) and bool(getattr(self.cv, "supports_blit", False))
        self.groups = {}
        self.bg = None
        self.need_full = True
        if self.enabled:
            self.cv.mpl_connect("draw_event", self._on_draw)

    def set_group(self, name, artists):
        for a in self.groups.get(name, []):
            a.set_animated(False)
        self.groups[name] = list(artists)
        for a in self.groups[name]:
            a.set_animated(self.enabled)

    def invalidate(self):
        self.need_full = True

    def _on_draw(self, _e):
        self.bg = self.cv.copy_from_bbox(self.fig.bbox)
        self._draw_dynamic()

    def _draw_dynamic(self):
        for arts in self.groups.values():
            for a in arts:
                if a.get_visible():
                    self.fig.draw_artist(a)

    def update(self):
        if not self.enabled:
            self.cv.draw_idle()
            return
        if self.need_full or self.bg is None:
            self.need_full = False
            self.cv.draw()
            return
        self.cv.restore_region(self.bg)
        self._draw_dynamic()
        self.cv.blit(self.fig.bbox)


class Responsive:
    """Adapte tailles de police / formes quand la fenêtre est redimensionnée."""

    def __init__(self, fig, base_size, on_resize=None):
        self.fig = fig
        self.base = base_size
        self.on_resize = on_resize
        self.sizes = {}
        self.scale = 1.0
        fig.canvas.mpl_connect("resize_event", self._resize)

    def snapshot(self):
        for t in self.fig.findobj(Text):
            self.sizes[t] = t.get_fontsize()

    def _resize(self, _event=None):
        w, h = self.fig.get_size_inches()
        s = float(np.clip(min(w / self.base[0], h / self.base[1]), 0.55, 1.8))
        self.scale = s
        for t, b in self.sizes.items():
            t.set_fontsize(b * s)
        for ax in self.fig.axes:
            ax.tick_params(labelsize=8.5 * s)
        if self.on_resize:
            self.on_resize(s)
        self.fig.canvas.draw_idle()


def maximize(fig):
    """Ouvre la fenêtre en plein écran (Tk sous Windows, ou Qt)."""
    try:
        win = fig.canvas.manager.window
    except Exception:
        return
    for attempt in (lambda: win.state("zoomed"),            # Tk / Windows
                    lambda: win.attributes("-zoomed", True),  # Tk / Linux
                    lambda: win.showMaximized()):            # Qt
        try:
            attempt()
            return
        except Exception:
            continue


def figure_card(fig, x, y, w, h):
    """Carte arrondie en coordonnées figure."""
    fw, fh = fig.get_size_inches()
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.008",
                       transform=fig.transFigure, facecolor=CARD, edgecolor=EDGE, lw=1.0,
                       mutation_aspect=fw / fh, zorder=-10)
    fig.patches.append(p)
    return p


class TopView:
    """Vue de dessus du pendule : sol gradué, quilles, traînée, plans, sphère."""

    def __init__(self, ax, compact=False, color=ACCENT, plane_color=GOLD):
        self.ax = ax
        self.compact = compact
        self.scale = 1.0
        R = A0
        RF = 1.16 * R
        lim = 1.33 * R if not compact else 1.30 * R
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal", adjustable="box")
        ax.set_axis_off()
        ax.set_navigate(False)

        # sol : dégradé radial dans un disque
        n = 256
        u = np.linspace(-1, 1, n)
        X, Y = np.meshgrid(u, u)
        Rr = np.clip(np.hypot(X, Y), 0, 1)[..., None] ** 1.4
        c_in, c_out = np.array(to_rgb("#1e2a4a")), np.array(to_rgb("#0d1426"))
        img = c_in + (c_out - c_in) * Rr
        im = ax.imshow(img, extent=(-RF, RF, -RF, RF), origin="lower", zorder=0, interpolation="bilinear")
        im.set_clip_path(Circle((0, 0), RF, transform=ax.transData))
        ax.add_patch(Circle((0, 0), RF, fill=False, ec=EDGE, lw=1.6, zorder=1))
        ax.add_patch(Circle((0, 0), R, fill=False, ec=MUTED, lw=0.7, ls=(0, (1, 3)), alpha=0.5, zorder=1))
        ax.plot([-0.06 * R, 0.06 * R], [0, 0], color=MUTED, lw=0.8, alpha=0.6, zorder=1)
        ax.plot([0, 0], [-0.06 * R, 0.06 * R], color=MUTED, lw=0.8, alpha=0.6, zorder=1)

        # graduations (azimut, horaire depuis le Nord)
        segs = []
        for d in range(0, 360, 5):
            b = math.radians(d)
            r1 = RF - (0.09 * R if d % 30 == 0 else 0.045 * R)
            segs.append([(r1 * math.sin(b), r1 * math.cos(b)), (RF * math.sin(b), RF * math.cos(b))])
        ax.add_collection(LineCollection(segs, colors=MUTED, linewidths=0.8, alpha=0.7, zorder=2))
        card = {0: "N", 90: "E", 180: "S", 270: "O"}
        for d in range(0, 360, 30):
            if compact and d not in card:
                continue
            b = math.radians(d)
            rl = RF + 0.09 * R
            if d in card:
                ax.text(rl * math.sin(b), rl * math.cos(b), card[d], ha="center", va="center",
                        color=TEXT if d else GOLD, fontsize=11 if not compact else 9.5, fontweight="bold")
            else:
                ax.text(rl * math.sin(b), rl * math.cos(b), f"{d}°", ha="center", va="center",
                        color=MUTED, fontsize=7.5)

        # plan initial
        self.init_plane, = ax.plot([0, 0], [-1.05 * R, 1.05 * R], color=MUTED, lw=1.0,
                                   ls=(0, (1, 2.5)), alpha=0.8, zorder=3)
        # trace complète + traînée lumineuse
        self.full, = ax.plot([], [], color=color, lw=0.6, alpha=0.16, zorder=3)
        r, g, b = to_rgb(color)
        cmap = LinearSegmentedColormap.from_list("trail", [(r, g, b, 0.0), (r, g, b, 0.35), (r, g, b, 1.0)])
        self.trail = LineCollection([], cmap=cmap, norm=Normalize(0, 1), capstyle="round", zorder=4)
        ax.add_collection(self.trail)

        # angle de précession
        self.wedge = Wedge((0, 0), 0.42 * R, 89, 90, facecolor=GOLD, alpha=0.16, edgecolor=GOLD,
                           lw=1.0, zorder=3)
        ax.add_patch(self.wedge)
        self.theory_plane, = ax.plot([], [], color=TEXT, lw=1.0, ls=(0, (5, 4)), alpha=0.75, zorder=5,
                                     label="plan théorique")
        self.meas_plane, = ax.plot([], [], color=plane_color, lw=2.2, alpha=0.95, zorder=5,
                                   solid_capstyle="round", label="plan mesuré")
        self.alpha_txt = ax.text(0, 0, "", ha="center", va="center", color=GOLD, fontsize=9,
                                 fontweight="bold", zorder=9,
                                 bbox=dict(boxstyle="round,pad=0.28", fc=BG, ec=GOLD, lw=0.8, alpha=0.85))

        # quilles
        self.pins_up = ax.scatter([], [], s=20, marker="o", facecolor="#f2f5ff", edgecolor=GOLD,
                                  linewidths=0.8, zorder=6)
        self.pins_down = ax.scatter([], [], s=24, marker="x", color=CORAL, linewidths=1.3, zorder=6,
                                    alpha=0.85)
        self._pins_count = -1

        # câble, sphère, point d'attache
        self.cable, = ax.plot([], [], color="#c9d3ea", lw=1.0, alpha=0.35, zorder=7)
        ax.plot([0], [0], marker="o", ms=4, color=TEXT, zorder=8)
        self.glow, = ax.plot([], [], "o", ms=30, color=GOLD, alpha=0.16, zorder=8)
        self.bob, = ax.plot([], [], "o", ms=13, mfc="#d8a25e", mec="#fff1d0", mew=1.3, zorder=9)

        if not compact:
            init_h = Line2D([], [], color=MUTED, lw=1.0, ls=(0, (1, 2.5)), label="plan initial")
            leg = ax.legend(handles=[self.meas_plane, self.theory_plane, init_h], loc="lower center",
                            bbox_to_anchor=(0.5, -0.045), ncol=3, frameon=False, fontsize=8.5,
                            handlelength=2.2, labelcolor=MUTED)
            leg.set_zorder(10)

    def dynamic_artists(self):
        return [self.full, self.wedge, self.trail, self.theory_plane, self.meas_plane, self.pins_up,
                self.pins_down, self.cable, self.glow, self.bob, self.alpha_txt]

    def update(self, sim, i, show_full=True):
        R = A0
        x, y = sim.s[i, 0], sim.s[i, 1]
        s = self.scale
        tr = sim.trail(i)
        if len(tr) > 1:
            segs = np.stack([tr[:-1], tr[1:]], axis=1)
            self.trail.set_segments(segs)
            w = np.linspace(0, 1, len(segs))
            self.trail.set_array(w)
            self.trail.set_linewidth((0.4 + 1.9 * w) * s)
        else:
            self.trail.set_segments([])
        if show_full:
            full = sim.trace.view()[:, i]
            step = max(1, len(full) // 5000)
            self.full.set_data(full[::step, 0], full[::step, 1])
            self.full.set_visible(True)
        else:
            self.full.set_visible(False)

        a_th = sim.theory_angle(i)
        a_me = sim.measured_angle(i)
        for line, a in ((self.theory_plane, a_th), (self.meas_plane, a_me)):
            dx, dy = 1.05 * R * math.sin(a), 1.05 * R * math.cos(a)
            line.set_data([-dx, dx], [-dy, dy])
        self.meas_plane.set_visible(len(sim.meas_t[i]) > 1)

        # secteur : angle du plan modulo 180°
        deg = math.degrees(a_th)
        dp = math.copysign(abs(deg) % 180.0, deg)
        if abs(dp) < 0.2:
            self.wedge.set_visible(False)
        else:
            self.wedge.set_visible(True)
            if dp > 0:
                self.wedge.set_theta1(90 - dp)
                self.wedge.set_theta2(90)
            else:
                self.wedge.set_theta1(90)
                self.wedge.set_theta2(90 - dp)
        mid = math.radians(dp / 2) if abs(dp) > 0.2 else 0.0
        rl = 0.62 * R
        self.alpha_txt.set_position((rl * math.sin(mid) + (0.0 if abs(dp) > 8 else 0.38 * R), rl * math.cos(mid)))
        self.alpha_txt.set_text(f"α = {deg:+.1f}°" if not self.compact else f"{deg:+.0f}°")

        cnt = int(sim.knocked[i].sum())
        if cnt != self._pins_count:
            kn = sim.knocked[i]
            self.pins_up.set_offsets(sim.pin_xy[~kn] if (~kn).any() else np.empty((0, 2)))
            self.pins_down.set_offsets(sim.pin_xy[kn] if kn.any() else np.empty((0, 2)))
            self.pins_up.set_sizes([20 * s * s])
            self.pins_down.set_sizes([24 * s * s])
            self._pins_count = cnt

        self.cable.set_data([0, x], [0, y])
        self.bob.set_data([x], [y])
        self.glow.set_data([x], [y])
        self.bob.set_markersize(13 * s if not self.compact else 10 * s)
        self.glow.set_markersize(30 * s if not self.compact else 22 * s)


class Globe:
    """Globe en projection orthographique, rendu pixel (éclairage + reflets)."""

    N_FULL = 440
    N_FAST = 220

    def __init__(self, ax, earth):
        self.ax = ax
        self.earth = earth
        self.lon0, self.lat0 = 8.0, 32.0
        self.target = None
        self.dirty_full = True
        self.interacting = False
        self.sel = (48.8462, 2.3464)
        self._grids = {}
        self._pulse = 0.0

        ax.set_xlim(-1.13, 1.13)
        ax.set_ylim(-1.13, 1.13)
        ax.set_aspect("equal", adjustable="box")
        ax.set_axis_off()
        ax.set_navigate(False)

        for i, r in enumerate(np.linspace(1.004, 1.075, 9)):          # atmosphère
            ax.add_patch(Circle((0, 0), r, fill=False, ec="#5fb4ff", lw=2.2, alpha=0.20 * (1 - i / 9) ** 1.6,
                                zorder=0))
        self.im = ax.imshow(np.zeros((2, 2, 4)), extent=(-1, 1, -1, 1), origin="lower",
                            interpolation="antialiased", zorder=1)

        self.grat = []
        lon_line = np.linspace(-180, 180, 181)
        lat_line = np.linspace(-90, 90, 91)
        for la in (-60, -30, 30, 60):
            l, = ax.plot([], [], color="#dbe7ff", lw=0.5, alpha=0.22, zorder=2)
            self.grat.append((l, lon_line, np.full_like(lon_line, la)))
        for lo in range(-180, 180, 30):
            l, = ax.plot([], [], color="#dbe7ff", lw=0.5, alpha=0.22, zorder=2)
            self.grat.append((l, np.full_like(lat_line, lo), lat_line))
        eq, = ax.plot([], [], color="#ffffff", lw=0.9, alpha=0.45, zorder=2)
        self.grat.append((eq, lon_line, np.zeros_like(lon_line)))
        self.parallel, = ax.plot([], [], color=GOLD, lw=1.4, ls=(0, (3, 2)), alpha=0.9, zorder=3)

        self.ring, = ax.plot([], [], "o", ms=10, mfc="none", mec=GOLD, mew=1.5, zorder=5)
        self.dot, = ax.plot([], [], "o", ms=7, mfc=GOLD, mec="#1a1200", mew=1.2, zorder=6)
        self.sel_txt = ax.text(0, 0, "", color=TEXT, fontsize=9, fontweight="bold", zorder=7,
                               path_effects=[pe.withStroke(linewidth=3, foreground=BG)])
        self.hover_txt = ax.text(0.5, -0.005, "", transform=ax.transAxes, ha="center", va="top",
                                 color=MUTED, fontsize=8.5)
        self.render(fast=False)

    # ---- projections ----------------------------------------------------------
    def project(self, lon, lat):
        p, l = np.radians(lat), np.radians(lon)
        p0, l0 = math.radians(self.lat0), math.radians(self.lon0)
        cosc = math.sin(p0) * np.sin(p) + math.cos(p0) * np.cos(p) * np.cos(l - l0)
        x = np.cos(p) * np.sin(l - l0)
        y = math.cos(p0) * np.sin(p) - math.sin(p0) * np.cos(p) * np.cos(l - l0)
        return x, y, cosc > 0

    def inverse(self, x, y):
        r2 = x * x + y * y
        if r2 > 1.0:
            return None
        z = math.sqrt(1 - r2)
        p0, l0 = math.radians(self.lat0), math.radians(self.lon0)
        lat = math.asin(max(-1, min(1, z * math.sin(p0) + y * math.cos(p0))))
        lon = l0 + math.atan2(x, z * math.cos(p0) - y * math.sin(p0))
        lon = (math.degrees(lon) + 180) % 360 - 180
        return math.degrees(lat), lon

    # ---- rendu ---------------------------------------------------------------
    def _grid(self, N):
        if N in self._grids:
            return self._grids[N]
        u = (np.arange(N) + 0.5) / N * 2 - 1
        X, Y = np.meshgrid(u, u)
        R = np.hypot(X, Y)
        inside = R < 1.0
        Xi, Yi = X[inside], Y[inside]
        Zi = np.sqrt(np.clip(1 - Xi * Xi - Yi * Yi, 0, 1))
        L = np.array([-0.45, 0.55, 0.70]); L /= np.linalg.norm(L)
        H = L + np.array([0, 0, 1.0]); H /= np.linalg.norm(H)
        ndl = np.clip(Xi * L[0] + Yi * L[1] + Zi * L[2], 0, 1)
        ndh = np.clip(Xi * H[0] + Yi * H[1] + Zi * H[2], 0, 1)
        shade = (0.22 + 0.95 * ndl) * (0.62 + 0.38 * Zi ** 0.6)
        spec = 0.55 * ndh ** 70 + 0.08 * ndh ** 8
        alpha = np.clip((1 - R) * N * 0.5 + 0.5, 0, 1)
        g = dict(inside=inside, X=Xi, Y=Yi, Z=Zi, shade=shade.astype(np.float32),
                 spec=spec.astype(np.float32), alpha=alpha.astype(np.float32), N=N)
        self._grids[N] = g
        return g

    def render(self, fast=False):
        g = self._grid(self.N_FAST if fast else self.N_FULL)
        p0, l0 = math.radians(self.lat0), math.radians(self.lon0)
        s0, c0 = math.sin(p0), math.cos(p0)
        lat = np.degrees(np.arcsin(np.clip(g["Z"] * s0 + g["Y"] * c0, -1, 1)))
        lon = np.degrees(l0 + np.arctan2(g["X"], g["Z"] * c0 - g["Y"] * s0))
        i, j = self.earth.index(lat, lon)
        col = self.earth.tex[i, j] * g["shade"][:, None] + (g["spec"] * self.earth.ocean[i, j])[:, None]
        N = g["N"]
        rgba = np.zeros((N, N, 4), np.float32)
        rgba[g["inside"], :3] = np.clip(col, 0, 1)
        rgba[..., 3] = g["alpha"]
        self.im.set_data(rgba)
        self.dirty_full = fast
        self._update_overlays()

    def _update_overlays(self):
        for line, lo, la in self.grat:
            x, y, vis = self.project(lo, la)
            line.set_data(np.where(vis, x, np.nan), np.where(vis, y, np.nan))
        lat_s, lon_s = self.sel
        lo = np.linspace(-180, 180, 361)
        x, y, vis = self.project(lo, np.full_like(lo, lat_s))
        self.parallel.set_data(np.where(vis, x, np.nan), np.where(vis, y, np.nan))
        x, y, vis = self.project(lon_s, lat_s)
        if vis:
            self.dot.set_data([x], [y])
            self.ring.set_data([x], [y])
            name = self.earth.describe(lat_s, lon_s)
            self.sel_txt.set_text(f"{name}\n{fmt_lat(lat_s)}")
            right = x < 0.35
            self.sel_txt.set_position((x + (0.07 if right else -0.07), y + 0.02))
            self.sel_txt.set_ha("left" if right else "right")
            self.sel_txt.set_va("center")
        for a in (self.dot, self.ring, self.sel_txt):
            a.set_visible(bool(vis))

    def scene_artists(self):
        return [self.im] + [g[0] for g in self.grat] + [self.parallel, self.dot, self.sel_txt]

    def set_selection(self, lat, lon):
        self.sel = (lat, lon)
        self._update_overlays()

    def fly_to(self, lat, lon):
        self.target = (float(np.clip(lat, -62, 62)), lon)

    def rotate_by(self, dlon, dlat):
        self.lon0 = (self.lon0 + dlon + 180) % 360 - 180
        self.lat0 = float(np.clip(self.lat0 + dlat, -89.5, 89.5))

    def tick(self, dt, scale=1.0):
        moved = False
        if self.target is not None:
            tl, tlon = self.target
            dlon = (tlon - self.lon0 + 180) % 360 - 180
            dlat = tl - self.lat0
            f = 1 - math.exp(-dt * 7.0)
            if abs(dlon) < 0.15 and abs(dlat) < 0.15:
                self.lon0, self.lat0 = tlon, tl
                self.target = None
                self.render(fast=False)
            else:
                self.rotate_by(dlon * f, dlat * f)
                moved = True
        if moved or self.interacting:
            self.render(fast=True)
        elif self.dirty_full:
            self.render(fast=False)
        self._pulse = (self._pulse + dt * 0.8) % 1.0
        self.ring.set_markersize((9 + 16 * self._pulse) * scale)
        self.ring.set_alpha(1 - self._pulse)
        self.dot.set_markersize(7 * scale)


# =============================================================================
# 6. APPLICATION PRINCIPALE
# =============================================================================
class FoucaultApp:
    FIG_SIZE = (16, 9)

    def __init__(self, lat=48.8462, lon=2.3464, interactive=True):
        self.earth = EarthTexture()
        self._globe_dyn = False
        self.lat, self.lon = lat, lon
        self.k = 400.0
        self.speed = 20.0
        self.running = True
        self.show_full = True
        self.compare = None
        self._last = time.perf_counter()
        self._drag = None
        self._t_max = 90.0
        self.sim = FoucaultSim([self.lat], self.k)

        self.fig = plt.figure(figsize=self.FIG_SIZE, facecolor=BG)
        try:
            self.fig.canvas.manager.set_window_title("Pendule de Foucault — simulation interactive")
        except Exception:
            pass
        self.bm = BlitManager(self.fig, interactive)
        self._build()
        self.select_location(lat, lon, recenter=True, instant=True)
        self.responsive = Responsive(self.fig, self.FIG_SIZE, self._on_scale)
        self.responsive.snapshot()
        self._connect()
        self.timer = None
        self.bm.set_group("globe", [])
        self.bm.set_group("globe_fx", [self.globe.ring, self.globe.hover_txt])
        self.bm.set_group("top", self.top.dynamic_artists() + [self.status, self.pins_txt])
        self.bm.set_group("plots", [self.l_th, self.l_me, self.pt_me])
        self.bm.set_group("info", list(self.info.values()))
        self.bm.set_group("ui", [a for b in self.buttons for a in b.artists()])

    # ------------------------------------------------------------------ layout
    def _build(self):
        f = self.fig
        f.text(0.016, 0.962, "Pendule de Foucault", color=TEXT, fontsize=20, fontweight="bold", va="center")
        f.text(0.017, 0.930, "Rotation du plan d'oscillation selon la latitude — modèle de Coriolis, "
               "intégration RK4 validée contre la solution exacte", color=MUTED, fontsize=9.5, va="center")
        f.text(0.984, 0.962, r"$\ddot{x}=-\omega_0^2\,x+2\,\Omega_T\sin\varphi\;\dot{y}$     "
               r"$\ddot{y}=-\omega_0^2\,y-2\,\Omega_T\sin\varphi\;\dot{x}$",
               color=TEXT, fontsize=12, ha="right", va="center")
        f.text(0.984, 0.930, f"L = {L_PEND:.0f} m   ·   T₀ = {T0:.2f} s   ·   Ω_T = {OMEGA_T:.4e} rad/s   ·   "
               f"Δt = {DT} s", color=MUTED, fontsize=9, ha="right", va="center")

        self.cards = [figure_card(f, 0.012, 0.025, 0.305, 0.885),
                      figure_card(f, 0.326, 0.025, 0.342, 0.885),
                      figure_card(f, 0.677, 0.025, 0.311, 0.885)]

        def card_title(x, num, title):
            f.text(x, 0.887, num, color=ACCENT, fontsize=10, fontweight="bold", va="center")
            f.text(x + 0.018, 0.887, title, color=TEXT, fontsize=11, fontweight="bold", va="center")

        card_title(0.024, "01", "Choisir le lieu — cliquez sur le globe")
        card_title(0.338, "02", "L'expérience — vue de dessus (Nord en haut)")
        card_title(0.689, "03", "Mesures & comparaison")

        # --- globe + fiche d'information
        self.ax_globe = f.add_axes([0.022, 0.445, 0.285, 0.425])
        self.globe = Globe(self.ax_globe, self.earth)
        f.text(0.1645, 0.428, "glisser : tourner le globe   ·   clic : placer le pendule",
               color=MUTED, fontsize=8.5, ha="center", va="center", style="italic")
        self.ax_info = f.add_axes([0.024, 0.04, 0.281, 0.37])
        self._build_info()

        # --- vue de dessus
        self.ax_top = f.add_axes([0.334, 0.26, 0.326, 0.605])
        self.top = TopView(self.ax_top)
        self.status = self.ax_top.text(0.0, 1.0, "", transform=self.ax_top.transAxes, color=GREEN,
                                       fontsize=9, fontweight="bold", va="top")
        self.pins_txt = self.ax_top.text(1.0, 1.0, "", transform=self.ax_top.transAxes, color=MUTED,
                                         fontsize=9, ha="right", va="top")

        # --- commandes
        bw, gap, x0 = 0.0775, 0.0055, 0.338
        xs = [x0 + i * (bw + gap) for i in range(4)]
        self.b_eq = UIButton(f, [xs[0], 0.185, bw, 0.042], "Équateur", lambda: self.preset("equateur"))
        self.b_pa = UIButton(f, [xs[1], 0.185, bw, 0.042], "Paris", lambda: self.preset("paris"))
        self.b_po = UIButton(f, [xs[2], 0.185, bw, 0.042], "Pôle Nord", lambda: self.preset("pole"))
        self.b_cmp = UIButton(f, [xs[3], 0.185, bw, 0.042], "Comparer ×3", self.open_compare, kind="primary")
        self.b_play = UIButton(f, [xs[0], 0.133, bw, 0.042], "Pause", self.toggle_run)
        self.b_reset = UIButton(f, [xs[1], 0.133, bw, 0.042], "↺  Relancer", self.restart)
        self.b_trace = UIButton(f, [xs[2], 0.133, bw, 0.042], "Trace complète", self.toggle_trace)
        self.b_trace.active = True
        self.b_trace.restyle()
        self.b_ps = UIButton(f, [xs[3], 0.133, bw, 0.042], "Pôle Sud",
                             lambda: self.select_location(-90.0, 0.0, recenter=True))
        self.buttons = [self.b_eq, self.b_pa, self.b_po, self.b_cmp, self.b_play, self.b_reset,
                        self.b_trace, self.b_ps]

        self.ax_k = f.add_axes([0.437, 0.094, 0.165, 0.022])
        self.ax_v = f.add_axes([0.437, 0.058, 0.165, 0.022])
        self.s_k = Slider(self.ax_k, "Amplification de Ω_T", 0.0, 3.0, valinit=math.log10(self.k),
                          color=GOLD, track_color=EDGE, initcolor="none",
                          handle_style=dict(facecolor=TEXT, edgecolor=GOLD, size=11))
        self.s_v = Slider(self.ax_v, "Vitesse de lecture", 1.0, 120.0, valinit=self.speed,
                          color=ACCENT, track_color=EDGE, initcolor="none",
                          handle_style=dict(facecolor=TEXT, edgecolor=ACCENT, size=11))
        for s in (self.s_k, self.s_v):
            s.ax.set_facecolor(CARD)
            s.label.set_color(TEXT)
            s.label.set_fontsize(9)
            s.valtext.set_color(GOLD if s is self.s_k else ACCENT)
            s.valtext.set_fontsize(9.5)
            s.valtext.set_fontweight("bold")
        self.s_k.on_changed(self._on_k)
        self.s_v.on_changed(self._on_speed)
        self._on_k(self.s_k.val, reset=False)
        self._on_speed(self.s_v.val)
        f.text(0.497, 0.037, "Espace : pause  ·  R : relancer  ·  1/2/3 : préréglages  ·  C : comparer  ·  T : trace",
               color=MUTED, fontsize=8, ha="center", va="center", alpha=0.85)

        # --- graphique alpha(t)
        self.ax_a = f.add_axes([0.722, 0.545, 0.252, 0.265])
        style_axes(self.ax_a)
        self.ax_a.set_xlabel("temps simulé (s)", fontsize=9)
        self.ax_a.set_ylabel("angle du plan α (°)", fontsize=9)
        self.l_th, = self.ax_a.plot([], [], color=ACCENT, lw=2, label="théorie  Ω sinφ · t")
        self.l_me, = self.ax_a.plot([], [], "o", ms=3.4, color=GOLD, mec="none", label="mesure (simulation)")
        self.ax_a.legend(loc="upper left", fontsize=8, frameon=False, labelcolor=TEXT)
        sec = self.ax_a.secondary_xaxis("top", functions=(lambda t: t * self.k / 3600.0,
                                                          lambda h: h * 3600.0 / self.k))
        sec.tick_params(colors=MUTED, labelsize=8.5, length=3)
        sec.spines["top"].set_color(EDGE)
        sec.set_xlabel("durée réelle équivalente (h)", fontsize=8.5, color=MUTED)
        self.sec = sec

        # --- graphique précession / latitude
        self.ax_r = f.add_axes([0.722, 0.10, 0.252, 0.335])
        style_axes(self.ax_r)
        la = np.linspace(-90, 90, 361)
        ra = RATE_MAX * np.sin(np.radians(la))
        self.ax_r.fill_between(la, ra, 0, where=ra >= 0, color=ACCENT, alpha=0.10, lw=0)
        self.ax_r.fill_between(la, ra, 0, where=ra <= 0, color=VIOLET, alpha=0.10, lw=0)
        self.ax_r.plot(la, ra, color=ACCENT, lw=2, label=r"théorie  $15{,}04\,\sin\varphi$")
        self.ax_r.axhline(0, color=MUTED, lw=0.8, alpha=0.6)
        for lp, name, dx, dy in ((0, "Équateur", -14, 1.6), (48.8462, "Paris", 14, -2.6), (90, "Pôle N", -9, -3.0)):
            rp = real_rate_deg_h(lp)
            self.ax_r.plot(lp, rp, "o", ms=4.5, color=MUTED, zorder=3)
            self.ax_r.annotate(name, (lp, rp), (lp + dx, rp + dy), color=MUTED, fontsize=8, ha="center")
        self.ax_r.text(88, 1.0, "hémisphère Nord : horaire ↻", color=MUTED, fontsize=7.5, ha="right")
        self.ax_r.text(-88, -2.4, "hémisphère Sud : anti-horaire ↺", color=MUTED, fontsize=7.5, ha="left")
        self.vline = self.ax_r.axvline(0, color=GOLD, lw=1.2, ls=(0, (4, 3)), alpha=0.9)
        self.pt_th, = self.ax_r.plot([], [], "o", ms=8, color=GOLD, mec=BG, mew=1.2, zorder=5,
                                     label="lieu choisi")
        self.pt_me, = self.ax_r.plot([], [], "o", ms=13, mfc="none", mec=CORAL, mew=1.8, zorder=6,
                                     label="mesurée (simulation)")
        self.ax_r.set_xlim(-92, 92)
        self.ax_r.set_ylim(-17, 17)
        self.ax_r.set_xticks(range(-90, 91, 30))
        self.ax_r.set_xlabel("latitude φ (°)   —   cliquez pour choisir", fontsize=9)
        self.ax_r.set_ylabel("précession réelle (°/h)", fontsize=9)
        self.ax_r.set_title("Vitesse de précession selon la latitude", color=TEXT, fontsize=10,
                            loc="left", pad=7, fontweight="bold")
        self.ax_r.legend(loc="upper left", fontsize=7.5, frameon=False, labelcolor=TEXT,
                         bbox_to_anchor=(0.0, 0.93))

    def _build_info(self):
        ax = self.ax_info
        ax.set_axis_off()
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0,rounding_size=0.03",
                                    transform=ax.transAxes, fc=CARD2, ec=EDGE, lw=1, clip_on=False))
        labels = ["Lieu", "Latitude · longitude", r"Précession réelle  $\Omega_T\,\sin\varphi$",
                  "Période de Foucault  T_F", "Sens de rotation (vu de dessus)", "Temps simulé",
                  "α théorie · α mesuré", "Précession mesurée (réelle)", "Écart RK4 / solution exacte",
                  "Amplification · lecture"]
        n = len(labels)
        self.info = {}
        top, bot = 0.94, 0.05
        step = (top - bot) / (n - 1)
        for k, lab in enumerate(labels):
            y = top - k * step
            ax.text(0.04, y, lab, color=MUTED, fontsize=8.6, va="center")
            self.info[k] = ax.text(0.96, y, "", color=TEXT, fontsize=9, va="center", ha="right",
                                   fontweight="bold")
            if k < n - 1:
                ax.plot([0.04, 0.96], [y - step / 2] * 2, color=EDGE, lw=0.6, alpha=0.8)

    # ---------------------------------------------------------------- actions
    def select_location(self, lat, lon, recenter=False, instant=False):
        self.lat, self.lon = float(lat), float(lon)
        self.sim.set_latitudes([self.lat])
        self.globe.set_selection(self.lat, self.lon)
        if recenter:
            if instant:
                self.globe.lat0, self.globe.lon0 = float(np.clip(self.lat, -62, 62)), self.lon
                self.globe.render(fast=False)
            else:
                self.globe.fly_to(self.lat, self.lon)
        self.vline.set_xdata([self.lat, self.lat])
        self.pt_th.set_data([self.lat], [real_rate_deg_h(self.lat)])
        self.pt_me.set_data([], [])
        self._rescale_alpha(90.0)
        for b, key in ((self.b_eq, "equateur"), (self.b_pa, "paris"), (self.b_po, "pole")):
            b.active = abs(PRESETS[key][0] - self.lat) < 1e-6 and (key != "paris" or abs(self.lon - PRESETS[key][1]) < 1e-6)
            b.restyle()
        self.b_ps.active = self.lat <= -90.0 + 1e-9
        self.b_ps.restyle()
        nm = self.earth.describe(self.lat, self.lon)
        self.info[0].set_text(nm if len(nm) < 30 else nm[:29] + "…")
        self.info[1].set_text(f"{fmt_lat(self.lat)} · {fmt_lon(self.lon)}")
        r = real_rate_deg_h(self.lat)
        self.info[2].set_text(f"{abs(r):.2f} °/h")
        s = abs(math.sin(math.radians(self.lat)))
        self.info[3].set_text("∞  (pas de précession)" if s < 1e-4 else f"{T_SIDERAL / 3600 / s:.1f} h")
        self.info[4].set_text(sense_text(self.lat))

    def preset(self, key):
        lat, lon, _ = PRESETS[key]
        self.select_location(lat, lon, recenter=True)

    def restart(self):
        self.sim.reset()
        self._rescale_alpha(90.0)
        self.pt_me.set_data([], [])

    def _rescale_alpha(self, t_max):
        self._t_max = t_max
        self.ax_a.set_xlim(0, t_max)
        oz_deg = math.degrees(float(self.sim.omega_z[0]))
        ymax = oz_deg * t_max
        lo, hi = min(0.0, ymax), max(0.0, ymax)
        pad = max(6.0, 0.08 * (hi - lo))
        self.ax_a.set_ylim(lo - pad, hi + pad)
        if hasattr(self, "bm"):
            self.bm.invalidate()

    def toggle_run(self):
        self.running = not self.running
        self.b_play.set_label("Pause" if self.running else "▶  Lecture")
        self.b_play.kind = "normal" if self.running else "primary"
        self.b_play.restyle()

    def toggle_trace(self):
        self.show_full = not self.show_full
        self.b_trace.active = self.show_full
        self.b_trace.restyle()

    def open_compare(self):
        if self.compare is not None and plt.fignum_exists(self.compare.fig.number):
            self.compare.sim.set_k(self.k)
            return
        self.compare = CompareWindow(self.k, self.speed)
        self.compare.start()
        maximize(self.compare.fig)
        try:
            self.compare.fig.show()
        except Exception:
            pass

    def _on_k(self, v, reset=True):
        raw = 10 ** v
        for nice in (1, 2, 5, 10, 20, 50, 100, 200, 250, 300, 400, 500, 600, 800, 1000):
            if abs(math.log10(raw) - math.log10(nice)) < 0.025:
                raw = nice
        self.k = float(round(raw))
        self.s_k.valtext.set_text(f"×{self.k:.0f}")
        if reset:
            self.sim.set_k(self.k)
            self._rescale_alpha(90.0)

    def _on_speed(self, v):
        self.speed = float(v)
        self.s_v.valtext.set_text(f"×{self.speed:.0f}")

    def _on_scale(self, s):
        self.top.scale = s
        for b in self.buttons:
            b.update_shape()
        fw, fh = self.fig.get_size_inches()
        for c in self.cards:
            c.set_mutation_aspect(fw / fh)
        for sl in (self.s_k, self.s_v):
            try:
                sl._handle.set_markersize(11 * s)
            except Exception:
                pass

    # ------------------------------------------------------------- événements
    def _connect(self):
        c = self.fig.canvas
        c.mpl_connect("button_press_event", self._press)
        c.mpl_connect("button_release_event", self._release)
        c.mpl_connect("motion_notify_event", self._motion)
        c.mpl_connect("key_press_event", self._key)
        c.mpl_connect("draw_event", self._first_draw)
        self._shaped = False

    def _first_draw(self, _e):
        if not self._shaped:
            self._shaped = True
            for b in self.buttons:
                b.update_shape()

    def _press(self, e):
        if e.button != 1:
            return
        for b in self.buttons:
            if e.inaxes is b.ax:
                b.callback()
                return
        if e.inaxes is self.ax_globe and e.xdata is not None:
            self._drag = dict(x=e.x, y=e.y, lon0=self.globe.lon0, lat0=self.globe.lat0,
                              xd=e.xdata, yd=e.ydata, moved=False)
            self.globe.target = None
        elif e.inaxes is self.ax_r and e.xdata is not None:
            self.select_location(float(np.clip(round(e.xdata, 1), -90, 90)), self.lon)

    def _motion(self, e):
        for b in self.buttons:
            h = e.inaxes is b.ax
            if h != b.hover:
                b.hover = h
                b.restyle()
        if self._drag is not None and e.x is not None:
            dx, dy = e.x - self._drag["x"], e.y - self._drag["y"]
            if not self._drag["moved"] and math.hypot(dx, dy) > 4:
                self._drag["moved"] = True
                self.globe.interacting = True
            if self._drag["moved"]:
                w = self.ax_globe.get_window_extent().width
                k = 200.0 / max(w, 1)
                self.globe.lon0 = (self._drag["lon0"] - dx * k + 180) % 360 - 180
                self.globe.lat0 = float(np.clip(self._drag["lat0"] - dy * k, -89.5, 89.5))
                self.globe.hover_txt.set_text("")
            return
        if e.inaxes is self.ax_globe and e.xdata is not None:
            ll = self.globe.inverse(e.xdata, e.ydata)
            if ll:
                la, lo = ll
                self.globe.hover_txt.set_text(f"{fmt_lat(la)}  ·  {fmt_lon(lo)}   →   "
                                              f"{abs(real_rate_deg_h(la)):.2f} °/h")
            else:
                self.globe.hover_txt.set_text("")
        elif self.globe.hover_txt.get_text():
            self.globe.hover_txt.set_text("")

    def _release(self, e):
        if self._drag is None:
            return
        d = self._drag
        self._drag = None
        self.globe.interacting = False
        self.globe.dirty_full = True
        if not d["moved"]:
            ll = self.globe.inverse(d["xd"], d["yd"])
            if ll:
                self.select_location(*ll)

    def _key(self, e):
        k = (e.key or "").lower()
        if k == " ":
            self.toggle_run()
        elif k == "r":
            self.restart()
        elif k == "t":
            self.toggle_trace()
        elif k == "c":
            self.open_compare()
        elif k in ("1", "2", "3"):
            self.preset(("equateur", "paris", "pole")[int(k) - 1])

    # --------------------------------------------------------------- animation
    def start(self):
        self._last = time.perf_counter()
        self.timer = self.fig.canvas.new_timer(interval=15)
        self.timer.add_callback(self._frame)
        self.timer.start()

    def _frame(self, dt=None):
        now = time.perf_counter()
        if dt is None:
            dt = min(now - self._last, 0.1)
        self._last = now
        if self.running:
            self.sim.advance(self.speed * dt)
        self.update_view(dt)
        self.bm.update()

    def update_view(self, dt=0.0):
        sim = self.sim
        s = self.responsive.scale if hasattr(self, "responsive") else 1.0
        self.globe.tick(dt, s)
        moving = self.globe.interacting or self.globe.target is not None
        if moving != self._globe_dyn:
            self._globe_dyn = moving
            self.bm.set_group("globe", self.globe.scene_artists() if moving else [])
            self.bm.invalidate()
        self.top.update(sim, 0, self.show_full)
        t = sim.t
        self.status.set_text(("●  EN COURS" if self.running else "❚❚  PAUSE") + f"   ×{self.speed:.0f}")
        self.status.set_color(GREEN if self.running else GOLD)
        self.pins_txt.set_text(f"quilles renversées : {int(sim.knocked[0].sum())}/{N_PINS}")

        # alpha(t)
        if t > 0.92 * self._t_max:
            tm = self._t_max
            while t > 0.92 * tm:
                tm *= 1.6
            self._rescale_alpha(tm)
        a_th = math.degrees(sim.theory_angle(0))
        self.l_th.set_data([0, t], [0, a_th])
        self.l_me.set_data(np.asarray(sim.meas_t[0]), np.degrees(np.asarray(sim.meas_a[0])))

        # mesure de la vitesse de précession -> valeur réelle
        w = sim.measured_rate(0)
        r_th = real_rate_deg_h(self.lat)
        if w is not None:
            r_me = math.degrees(w / sim.k) * 3600.0
            self.pt_me.set_data([self.lat], [r_me])
            if abs(r_th) > 1e-3:
                self.info[7].set_text(f"{abs(r_me):.3f} °/h  (écart {abs(r_me - r_th) / abs(r_th) * 100:.3f} %)")
            else:
                self.info[7].set_text(f"{r_me:+.4f} °/h  (théorie : 0)")
        else:
            self.info[7].set_text("mesure en cours…")
        self.info[5].set_text(f"{t:7.1f} s   ≡ {t * sim.k / 3600.0:6.2f} h réelles")
        t_last = sim.meas_t[0][-1]
        a_th_last = math.degrees(float(sim.omega_z[0]) * t_last)
        self.info[6].set_text(f"{a_th_last:+.2f}°  ·  {math.degrees(sim.measured_angle(0)):+.2f}°")
        self.info[8].set_text(f"{sim.analytic_error(0):.1e} m")
        self.info[9].set_text(f"Ω×{sim.k:.0f}  ·  lecture ×{self.speed:.0f}")


# =============================================================================
# 7. FENÊTRE DE COMPARAISON : Équateur / Paris / Pôle Nord en parallèle
# =============================================================================
class CompareWindow:
    SET = [(0.0, "Équateur", GREEN), (48.8462, "Paris — Panthéon", ACCENT), (90.0, "Pôle Nord", GOLD)]
    FIG_SIZE = (15, 8.4)

    def __init__(self, k, speed, interactive=True):
        self.k, self.speed = k, speed
        self.running = True
        self.sim = FoucaultSim([la for la, _, _ in self.SET], k)
        f = self.fig = plt.figure(figsize=self.FIG_SIZE, facecolor=BG)
        try:
            f.canvas.manager.set_window_title("Pendule de Foucault — comparaison des latitudes")
        except Exception:
            pass
        f.text(0.02, 0.958, "Comparaison : trois pendules identiques lâchés au même instant",
               color=TEXT, fontsize=17, fontweight="bold", va="center")
        f.text(0.02, 0.922, f"Même pendule (L = {L_PEND:.0f} m), même amplification Ω×{k:.0f} : seule la "
               "latitude change.  Espace : pause  ·  R : relancer", color=MUTED, fontsize=9.5, va="center")
        figure_card(f, 0.012, 0.30, 0.976, 0.595)
        figure_card(f, 0.012, 0.025, 0.976, 0.26)
        self.views, self.caps = [], []
        for j, (la, name, col) in enumerate(self.SET):
            x = 0.025 + j * 0.325
            ax = f.add_axes([x, 0.342, 0.30, 0.485])
            self.views.append(TopView(ax, compact=True, color=col, plane_color="#ffffff"))
            f.text(x + 0.15, 0.868, name, color=col, fontsize=13, fontweight="bold", ha="center", va="center")
            r = real_rate_deg_h(la)
            s = abs(math.sin(math.radians(la)))
            tf = "∞" if s < 1e-4 else f"{T_SIDERAL / 3600 / s:.1f} h"
            f.text(x + 0.15, 0.843, f"φ = {fmt_lat(la)}   ·   {abs(r):.2f} °/h   ·   T_F = {tf}",
                   color=MUTED, fontsize=9, ha="center", va="center")
            self.caps.append(f.text(x + 0.15, 0.322, "", color=TEXT, fontsize=9.5, ha="center", va="center",
                                    fontweight="bold"))

        self.ax_a = f.add_axes([0.06, 0.075, 0.50, 0.175])
        style_axes(self.ax_a)
        self.ax_a.set_xlabel("temps simulé (s)", fontsize=9)
        self.ax_a.set_ylabel("α (°)", fontsize=9)
        self.lines = []
        for la, name, col in self.SET:
            th, = self.ax_a.plot([], [], color=col, lw=1.4, alpha=0.6)
            me, = self.ax_a.plot([], [], "o", ms=3, color=col, mec="none", label=name)
            self.lines.append((th, me))
        self.ax_a.legend(loc="upper left", fontsize=8, frameon=False, labelcolor=TEXT, ncol=3)
        self._t_max = 90.0
        self.ax_a.set_xlim(0, self._t_max)
        self.ax_a.set_ylim(-0.06 * RATE_MAX / 3600 * k * 90 - 5, 1.08 * math.degrees(k * OMEGA_T) * 90 + 5)

        self.ax_b = f.add_axes([0.64, 0.075, 0.33, 0.175])
        style_axes(self.ax_b)
        xs = np.arange(3)
        th = [abs(real_rate_deg_h(la)) for la, _, _ in self.SET]
        self.ax_b.bar(xs - 0.19, th, 0.36, color=[c for _, _, c in self.SET], alpha=0.35, label="théorie")
        self.bars = self.ax_b.bar(xs + 0.19, [0, 0, 0], 0.36, color=[c for _, _, c in self.SET],
                                  edgecolor=TEXT, lw=0.6, label="mesure")
        self.bar_txt = [self.ax_b.text(x + 0.19, 0.5, "", ha="center", va="bottom", color=TEXT, fontsize=8)
                        for x in xs]
        self.ax_b.set_xticks(xs, ["Équateur", "Paris", "Pôle Nord"])
        self.ax_b.set_ylim(0, 18.5)
        self.ax_b.set_ylabel("précession (°/h)", fontsize=9)
        from matplotlib.patches import Patch
        self.ax_b.legend(handles=[Patch(fc=MUTED, alpha=0.35, label="théorie"),
                                  Patch(fc=MUTED, ec=TEXT, lw=0.6, label="mesure (simulation)")],
                         loc="upper left", fontsize=8, frameon=False, labelcolor=TEXT)

        self.responsive = Responsive(f, self.FIG_SIZE, self._on_scale)
        self.responsive.snapshot()
        f.canvas.mpl_connect("key_press_event", self._key)
        f.canvas.mpl_connect("close_event", self._close)
        self.timer = None
        self._last = time.perf_counter()
        self.bm = BlitManager(f, interactive)
        self.bm.set_group("views", [a for v in self.views for a in v.dynamic_artists()] + self.caps)
        self.bm.set_group("plots", [l for pair in self.lines for l in pair] + list(self.bars) + self.bar_txt)

    def _on_scale(self, s):
        for v in self.views:
            v.scale = s

    def _key(self, e):
        if e.key == " ":
            self.running = not self.running
        elif (e.key or "").lower() == "r":
            self.sim.reset()
            self._t_max = 90.0
            self.ax_a.set_xlim(0, self._t_max)
            self.bm.invalidate()

    def _close(self, _e):
        if self.timer is not None:
            self.timer.stop()

    def start(self):
        self._last = time.perf_counter()
        self.timer = self.fig.canvas.new_timer(interval=15)
        self.timer.add_callback(self._frame)
        self.timer.start()

    def _frame(self, dt=None):
        now = time.perf_counter()
        if dt is None:
            dt = min(now - self._last, 0.1)
        self._last = now
        if self.running:
            self.sim.advance(self.speed * dt)
        self.update_view()
        self.bm.update()

    def update_view(self):
        sim = self.sim
        t = sim.t
        if t > 0.92 * self._t_max:
            while t > 0.92 * self._t_max:
                self._t_max *= 1.6
            self.ax_a.set_xlim(0, self._t_max)
            amax = max(math.degrees(float(w)) for w in sim.omega_z) * self._t_max
            self.ax_a.set_ylim(-0.06 * amax - 5, 1.08 * amax + 5)
            self.bm.invalidate()
        for i, (view, cap, (th, me)) in enumerate(zip(self.views, self.caps, self.lines)):
            view.update(sim, i, show_full=True)
            a = math.degrees(sim.theory_angle(i))
            th.set_data([0, t], [0, a])
            me.set_data(sim.meas_t[i], np.degrees(sim.meas_a[i]))
            w = sim.measured_rate(i)
            r = abs(math.degrees(w / sim.k) * 3600) if w is not None else 0.0
            self.bars[i].set_height(r)
            self.bar_txt[i].set_position((i + 0.19, r + 0.3))
            self.bar_txt[i].set_text(f"{r:.2f}" if w is not None else "")
            cap.set_text(f"α = {a:+.1f}°   ·   {int(sim.knocked[i].sum())} quilles renversées")


# =============================================================================
# 8. VALIDATION NUMÉRIQUE (console)
# =============================================================================
def run_verification():
    k = 400
    cases = [(0.0, "Équateur"), (48.8462, "Paris"), (90.0, "Pôle Nord"), (-33.87, "Sydney")]
    sim = FoucaultSim([c[0] for c in cases], k)
    t0 = time.perf_counter()
    sim.advance(1200.0)
    el = time.perf_counter() - t0
    print(f"\nPendule : L = {L_PEND} m, T0 = {T0:.3f} s, A = {A0} m, amplification k = {k}, "
          f"durée simulée = {sim.t:.0f} s ({sim.t * k / 3600:.1f} h réelles équivalentes)")
    print(f"RK4 : dt = {DT} s, {sim.step_count} pas, calcul en {el:.2f} s\n")
    hdr = f"{'Lieu':<11}{'φ (°)':>8}{'théorie (°/h)':>15}{'mesure (°/h)':>15}{'écart':>10}{'|RK4−exact|':>14}"
    print(hdr)
    print("-" * len(hdr))
    for i, (lat, name) in enumerate(cases):
        th = real_rate_deg_h(lat)
        w = sim.measured_rate(i)
        me = math.degrees(w / k) * 3600
        ec = f"{abs(me - th) / abs(th) * 100:.1e} %" if abs(th) > 1e-6 else f"{abs(me):.1e}"
        print(f"{name:<11}{lat:>8.2f}{th:>15.4f}{me:>15.4f}{ec:>12}{sim.analytic_error(i):>14.2e}")
    print("\nSigne + : rotation horaire (hémisphère Nord) ; − : anti-horaire (hémisphère Sud).")


# =============================================================================
# 9. POINT D'ENTRÉE
# =============================================================================
def main():
    if ARGS.verif:
        run_verification()
        return
    if ARGS.capture:
        if ARGS.compare:
            cw = CompareWindow(400, 20, interactive=False)
            cw.sim.advance(ARGS.t)
            cw.update_view()
            cw.responsive._resize()
            cw.fig.savefig(ARGS.capture, dpi=110)
        else:
            lat = ARGS.lat if ARGS.lat is not None else 48.8462
            lon = ARGS.lon if ARGS.lon is not None else 2.3464
            app = FoucaultApp(lat, lon, interactive=False)
            app.sim.advance(ARGS.t)
            app.responsive._resize()
            app.fig.canvas.draw()
            app._first_draw(None)
            app.update_view(0.4)
            app.fig.savefig(ARGS.capture, dpi=110)
        print("Image enregistrée :", ARGS.capture)
        return
    app = FoucaultApp()
    maximize(app.fig)
    app.start()
    plt.show()


if __name__ == "__main__":
    main()
