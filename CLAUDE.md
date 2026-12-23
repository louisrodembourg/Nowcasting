# CLAUDE.md — Contexte projet

## Objectif

Mesurer la congestion portuaire à partir de positions AIS et tester si elle renseigne sur les
actions du transport maritime. Projet de recherche académique encadré (mars–juin 2026), Hadrien
Gleyze et Louis Rodembourg. Cas principal : **port de Los Angeles / Long Beach, 2017–2024**
(NOAA Marine Cadastre). Houston (ouragan Harvey) et Suez sont des cas secondaires.

## État (décembre 2026)

- La mesure de congestion tient : 4 cargos et pétroliers au mouillage le 2 octobre 2019, 41 le
  2 octobre 2021 (`src/clustering/anchorage_count.py`).
- La prédiction des rendements ne tient pas : après correction, aucun test significatif. Erreurs
  de la première version : `docs/validation/errata.md`.
- À relancer là où sont les données : comptage au mouillage sur 2018–2024, fichiers
  `outputs/pinn_yearly/` (script d'origine non versionné).

## Pipeline

| Phase | Dossier | Méthode |
|-------|---------|---------|
| 1. Collecte | `src/ingestion`, `src/clustering` | DuckDB, filtre cinématique, HDBSCAN quotidien |
| 2. Score de gravité | `src/manifold` | graphe KNN + spectre de Laplace–Beltrami |
| 3. Physique | `src/pinns` | PINN sous contrainte LWR, reconstruction d'épisodes terminés |
| 4. Marchés | `src/correlation` | walk-forward purgé, inférence pour rendements chevauchants |

Détail des modules : `ARCHITECTURE.md`.

## Règles pour la phase 4

- Toute validation passe par `src/correlation/validation.py` : purge égale à l'horizon, features
  décalées d'un jour, `p_shift` et non la p-valeur de scipy, ajustement de Holm.
- Une sortie de PINN n'est jamais présentée comme une prévision : le réseau est ajusté sur toute
  la fenêtre.
- Une nouvelle analyse s'écrit dans `docs/validation/protocol.md` avant d'être lancée, et toutes
  les variantes sont rapportées.
- Aucun chiffre saisi à la main : `docs/validation/*.md` est généré par les scripts (sauf
  `protocol.md` et `errata.md`).
- `waiting_vessels` et `gravity_score` ne sont comparables qu'entre 2017 et 2022.

## Conventions

- Code, commentaires et README en **anglais** ; rapport en **français académique**.
- Polars (lazy) de préférence à Pandas ; Parquet pour le stockage intermédiaire.
- `data/` et `outputs/` ne sont jamais versionnés ; `NOWCASTING_ROOT` permet de les lire ailleurs.
- Contrainte matérielle : MacBook Pro M3 Pro, 18 Go de RAM ; vérifier la compatibilité MPS.
- Tests : `pytest`. Lint : `ruff check --select E9,F401,F811,F821 --exclude notebooks .`
