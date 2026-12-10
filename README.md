# VeriClaim AI

VeriClaim traite les dossiers de sinistres automobiles du HackShield Graduate Hackathon E2. L’application valide les pièces, rapproche la déclaration des documents et des images, recherche les clauses et propose un routage avec preuves vérifiables. Un gestionnaire peut consigner sa propre décision dans un historique.

## Démarrage rapide

Prérequis locaux • Python 3.11 avec [uv](https://docs.astral.sh/uv/). Depuis la racine du dépôt, lancez les commandes suivantes dans deux terminaux.

```powershell
uv sync --locked --extra ui
Copy-Item .env.example .env # Facultatif, active le menu des dossiers synthétiques
uv run python -m uvicorn vericlaim.api:app --host 127.0.0.1 --port 8000 --no-access-log
```

```powershell
uv run python -m streamlit run frontend/app.py --server.address 127.0.0.1
```

- Interface Streamlit à [http://127.0.0.1:8501](http://127.0.0.1:8501).
- Documentation Swagger à [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).
- **Nouveau sinistre → Ouvrir un dossier synthétique** permet d’analyser les cas officiels. Le cas `CLM-SYN-001` illustre la couverture avec franchise. Le cas `CLM-SYN-003` illustre la revue fraude.

### Docker Compose

```powershell
docker compose up --build -d
docker compose ps
```

Compose utilise les mêmes adresses et active la démonstration synthétique par défaut. Le volume `claim-data` contient la base SQLite. `docker compose down` arrête l’application et conserve le volume. `VERICLAIM_API_PORT` et `VERICLAIM_UI_PORT` permettent d’adapter les ports hôtes. Sur Linux ou macOS, utilisez `cp .env.example .env` pour configurer le lancement local hors Compose.

## Parcours opérationnel

1. Saisir une déclaration ou joindre un formulaire JSON compatible avec `ClaimForm`. Joindre les photos, le contrat et son éventuelle police JSON, le constat et le devis.
2. Lancer l’analyse et suivre les étapes réellement exécutées. Le dossier reste consultable pendant l’analyse.
3. Consulter la décision automatique, l’indice de risque, les champs extraits, les clauses citées et les annotations produites par le modèle si disponible.
4. Examiner les preuves dans **Evidence Explorer**. Toute décision révisée est historisée dans **Human Review**.
5. Télécharger le rapport PDF du dossier depuis les résultats.

### Exemple API avec un dossier synthétique

```powershell
$claim = Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/demo/CLM-SYN-001
$url = "http://127.0.0.1:8000/claims/$($claim.id)"
Invoke-RestMethod -Method Post -Uri "$url/analyze"
Invoke-RestMethod -Uri "$url"
# Lorsque le statut vaut complete
Invoke-RestMethod -Uri "$url/decision"
Invoke-RestMethod -Uri "$url/evidence"
Invoke-WebRequest -Uri "$url/report" -OutFile vericlaim-dossier.pdf
```

Pour un dossier saisi via l’API, envoyez le formulaire à `POST /claims` et les pièces une par une à `POST /claims/{id}/documents` en multipart avec les champs `role` et `file`. Les rôles sont `contract`, `estimate`, `accident_report`, `form`, `photo` et `other`. L’API renvoie `202` au lancement. Consultez ensuite le dossier avec `GET /claims/{id}`.

## Architecture

```mermaid
flowchart LR
  I["Saisie et validation"] --> A["Orchestrateur Python"]
  A --> D["Documents et OCR"]
  A --> V["Vision et empreintes"]
  D --> N["Déclaration"]
  D --> R["Recherche de clauses"]
  N --> R
  D --> E[("EvidenceStore")]
  N --> E
  R --> E
  V --> E
  E --> F["Cohérence et risque"]
  F --> B["Arbitre sur preuves"]
  B --> J["Justification et rapport"]
  J --> S["Streamlit et revue"]
  E --> SQL[("SQLite")]
  J --> SQL
```

Le JSON officiel est conservé dans [contracts/evidence-store.schema.json](contracts/evidence-store.schema.json). L’arbitre reçoit exclusivement un EvidenceStore validé. Chaque citation est un `evidence_id`. Les numéros de clauses figurent dans `clause_ids` et chaque clause citée renvoie à sa source. L’interface affiche l’indice sur 100 et le champ officiel `fraud.score` utilise l’échelle 0–1. La confiance de décision est le minimum des confiances des preuves citées. Ces valeurs servent à la traçabilité et au tri et ne constituent pas une calibration statistique.

La politique de décision, les possibilités d’extraction et les limites sont détaillées dans [docs/TECHNICAL.md](docs/TECHNICAL.md).

## Configuration et modèles

Les variables sont répertoriées dans [.env.example](.env.example). Sans configuration, le pipeline utilise PyMuPDF pour les PDF textuels, BM25 pour la recherche lexicale, OpenCV pour la qualité et les empreintes visuelles, et une justification déterministe. Les modèles locaux se placent sous `models/`, hors Git.

| Option | Activation |
| --- | --- |
| YOLO/PyTorch | `uv sync --locked --extra ui --extra vision`, puis `VERICLAIM_VISION_WEIGHTS=models/best.pt` |
| PaddleOCR | Extra `ocr`, puis `VERICLAIM_OCR_ENABLED=true` |
| LlamaIndex, FAISS et Sentence Transformers | Extra `rag`, puis `VERICLAIM_RAG_MODEL=models/embeddings` vers une copie locale du modèle |
| LLM configurable | `VERICLAIM_LLM_PROVIDER=local`, `openai` ou `gemini` et `VERICLAIM_LLM_MODEL`. L’accès cloud exige `VERICLAIM_LLM_ALLOW_EXTERNAL=true`. |
| Jeton API | `VERICLAIM_API_TOKEN` pour exiger un Bearer partagé et permettre à Streamlit de s’authentifier |

Plusieurs extras peuvent être installés par une même commande `uv sync`. Avec Compose, `VERICLAIM_FEATURES` accepte `base`, `vision`, `ocr` et `rag`. Montez les poids ou les embeddings sous `/app/models` pour les options correspondantes.

La recherche hybride a été vérifiée sur les quatre dossiers officiels avec le modèle local `sentence-transformers/paraphrase-MiniLM-L3-v2`. Le benchmark publié utilise le classement lexical par défaut. [Fiche du modèle testé](https://huggingface.co/sentence-transformers/paraphrase-MiniLM-L3-v2).

Le premier démarrage de PaddleOCR peut nécessiter le téléchargement des modèles. L’initialisation peut être lancée à part avec `uv run --extra ocr python -c "from vericlaim.documents import ocr_engine; ocr_engine()"`. Sur un poste où la bibliothèque native PaddlePaddle est indisponible, une installation locale de Tesseract peut servir de secours. Indiquez `VERICLAIM_TESSERACT_PATH` et une langue installée. `VERICLAIM_OCR_BACKEND=tesseract` sélectionne directement ce moteur.

### VehiDE et entraînement

Téléchargez le dataset selon [les consignes VehiDE](data/vehide/README.md). Le convertisseur lit les polygones des annotations Kaggle v1. Il réserve la validation officielle comme test, subdivise l’entraînement officiel en entraînement et validation et retire les empreintes identiques entre sous-ensembles. L’audit des annotations est fourni en [JSON](results/annotation-audit.json).

```powershell
uv sync --locked --extra ui --extra vision
uv run python -m scripts.vehide audit
uv run python -m scripts.vehide prepare --annotations data/vehide --images data/vehide/image
uv run python -m scripts.vehide train --device cpu --epochs 30 --imgsz 640
uv run python -m scripts.vehide evaluate --weights runtime/vision/train/weights/best.pt --device cpu
```

Pour CUDA, fournissez un environnement PyTorch compatible et passez `--device 0`. Pour un test de faisabilité rapide, `prepare --subset 36 --archive chemin/vehide.zip` ne décompresse que les fichiers sélectionnés. Les métriques du test YOLO sont générées dans `results/vision-evaluation.json`. N’activez dans l’application que des poids de confiance adaptés au domaine. Si des photos réelles sont présentes et que les poids sont absents ou que les images sont inutilisables, le dossier est transmis à un gestionnaire.

L’essai livré a entraîné YOLO11n-seg pendant 4 époques sur CPU avec 36 images d’entraînement, 12 de validation et 12 de test. Les mAP50 mesurées sur le test sont de **0,096 % pour les boîtes** et **0,052 % pour les masques**. Le poids expérimental reste local et désactivé par défaut. [Mesures vision détaillées](results/vision-evaluation.json).

## Vérification et résultats

```powershell
uv run pytest -q
uv run python -m scripts.evaluate
```

Le pack de développement public donne **4/4 décisions et 4/4 routages attendus**. Les quatre décisions citent toutes les clauses exigées. **2/4 dossiers** passent en revue humaine, dont **1/4 en revue fraude**. Les quatre scénarios perturbés ont le comportement attendu. Le dossier 003 obtient un indice de 95/100 avec le rapprochement historique du benchmark. Le dossier 002 a un risque indéterminé avec les pièces disponibles.

- [Mesures JSON](results/evaluation.json), [décisions CSV](results/evaluation.csv) et [perturbations CSV](results/perturbations.csv).
- [Décision d’exemple](results/example-decision.json) et [EvidenceStore correspondant](results/example-evidence-store.json).
- [Matrice de confusion](results/confusion-matrix.png) et [distribution des risques](results/risk-scores.png).
- [Rapport de soutenance PDF](output/pdf/vericlaim-rapport-public.pdf).

Régénérez le rapport du dépôt avec `uv run python -m scripts.report --public`. Les captures sont régénérables avec `uv run --with playwright python -m scripts.capture` sur une instance de démonstration isolée.

Le pack public sert à vérifier la conformité au scénario. Sa taille et sa disponibilité pendant le développement empêchent d’en déduire les performances sur des dossiers réels. Aucune vérité terrain de fraude confirmée n’est fournie. Les SVG officiels sont traités à partir de leurs légendes, avec provenance explicite. Le prototype prend automatiquement position sur les garanties et clauses contrôlées décrites dans la documentation technique. Les autres contrats, avenants et cas ambigus sont transmis à un gestionnaire.

## Dépôt et barème

| Chemin | Contenu |
| --- | --- |
| `vericlaim/` | API, agents, règles, EvidenceStore, persistance et rapports |
| `frontend/` | App Streamlit et styles |
| `configs/` | Règles de cohérence, pondérations et seuils |
| `scripts/` | Conversion VehiDE, benchmark, captures et rapport |
| `tests/` | Tests fonctionnels et de robustesse |
| `results/` | Sorties, graphiques et captures synthétiques mesurés |
| `contracts/`, `data/` | Contrat d’interface et cas officiels conservés |

Les consignes communiquées par e-mail prévoient la revue du projet sur la branche d’équipe du fork GitHub.

Références des organisateurs • [Sujet](BRIEF.md), [Architecture](ARCHITECTURE.md), [Grille de notation](EVALUATION.md), [Guide d’évaluation](EVALUATOR_GUIDE.md), [Résultats attendus](RESULTS_EXPECTATIONS.md), [Données et confidentialité](DATASETS.md) et [Checklist](SUBMISSION.md).
