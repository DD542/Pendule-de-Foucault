# Pendule de Foucault — projet PyCharm

Simulation du pendule de Foucault à n'importe quelle latitude (clic sur le globe),
avec mesure de la précession et comparaison Équateur / Paris / Pôle Nord.

## Lancer dans PyCharm

1. Ouvrir le dossier `Pendule` dans PyCharm (File > Open).
2. En haut à droite, choisir la configuration **Pendule de Foucault**, puis cliquer sur ▶
   (ou clic droit sur `main.py` > Run 'main').
3. Au premier lancement, NumPy et Matplotlib s'installent automatiquement dans `.venv`
   (connexion Internet nécessaire, environ 1 minute). La fenêtre s'ouvre ensuite en plein écran.

La configuration **Validation numérique** affiche dans la console le tableau
théorie / mesure / écart RK4 pour plusieurs latitudes.

## Fichiers

| Fichier | Rôle |
|---|---|
| `main.py` | Point d'entrée : installe les dépendances si besoin, puis lance la simulation |
| `foucault_pendule.py` | Modèle physique, intégration RK4, mesure de la précession, interface |
| `requirements.txt` | Bibliothèques nécessaires (numpy, matplotlib) |

## Commandes dans la fenêtre

- Clic sur le globe : choisir le lieu · glisser : faire tourner le globe
- Clic sur la courbe « précession / latitude » : choisir directement la latitude
- `Espace` pause · `R` relancer · `T` trace complète · `1` `2` `3` Équateur / Paris / Pôle Nord · `C` comparaison

## En cas de problème

- **La figure s'affiche comme une image fixe dans le panneau « Plots »** : lancer via la
  configuration *Pendule de Foucault* (elle impose une vraie fenêtre), ou décocher
  Settings > Tools > Python Plots > *Show plots in tool window*.
- **Installation automatique impossible** : terminal PyCharm (Alt+F12) puis
  `pip install -r requirements.txt`.
- **Message « tkinter est absent »** : réinstaller Python depuis python.org en cochant
  *tcl/tk and IDLE*, ou `pip install PyQt6`.
