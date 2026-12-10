# Fonctionnement et périmètre

## Audit du kit officiel

Le clone et le dépôt officiel partagent le commit de référence `0209b9e`. Le kit contenait la fiche projet Word, les consignes, le schéma JSON et les exemples. Il ne contenait aucun module applicatif ni suite exécutable. Le schéma officiel, les jeux de référence, les clauses, les étiquettes et la grille de notation sont conservés. La plateforme implémente le domaine automobile décrit dans l’interface officielle. La transcription audio et les autres domaines restent hors du parcours automobile livré.

Le cas autonome `CLM-DEMO-001` contient une police embarquée sans dates d’effet. Il illustre le dépôt, l’extraction et la revue pour preuve insuffisante. Les quatre cas `CLM-SYN-*` ont leurs propres polices. La date du devis partagé est antérieure au sinistre dans le cas 003. Le cas 004 porte sur la panne mécanique sans collision, pour laquelle ce devis commun ne justifie aucun calcul d’indemnité. L’absence d’un constat dans le jeu des organisateurs est traitée par le chemin de démonstration. Pour une demande ordinaire de couverture collision, le constat fait partie des pièces requises.

## Modules et frontières

| Module | Responsabilité |
| --- | --- |
| `ingest.py` | Formats, signature des images et des PDF, parse JSON, tailles, SHA-256 et nom de fichier |
| `documents.py` | Lecture PyMuPDF paginée, OCR PaddleOCR activable, extraction de champs et suggestions textuelles vérifiées par un LLM local optionnel |
| `declaration.py` | Catégorisation bilingue, négation locale, dommages, zones, repères chronologiques et ambiguïtés |
| `vision.py` | Décodage, netteté, EXIF limité, SHA-256, dHash, YOLO et annotations |
| `contracts.py` | Découpage par article, BM25, recherche dense optionnelle, classement et extraits localisés |
| `fraud.py` et `arbiter.py` | Cohérence, agrégation par groupe et décision déterministe |
| `explanation.py` | Motifs traçables, lettre déterministe, ordre des motifs optionnel via LLM |
| `pipeline.py` | Lancement parallèle, échéances, relances limitées, validation et suivi des étapes |
| `storage.py`, `api.py` | Transactions, historique, revue, statistiques et interfaces REST |
| `scripts/evaluate.py` | Comparaison avec les étiquettes officielles et génération de mesures et graphiques |

Les fichiers PNG et JPEG font l’objet d’une lecture et d’un décodage complets. Les SVG sont acceptés exclusivement par l’adaptateur de démonstration et leurs légendes proviennent des éléments texte du fichier. Les sorties de vision sur photo réelle sont conditionnées par un modèle local configuré et sa table de classes. Une non-détection ou l’absence d’EXIF ne prouve aucune absence de dommage ni aucune fraude.

Le corpus contractuel est borné aux pièces du dossier. Le moteur de recherche ajoute des scores BM25 et de recoupement lexical. Avec le modèle d’embeddings local, les clauses deviennent des nœuds LlamaIndex et FAISS fournit un score de similarité. Une recherche cosinus NumPy prend le relais si le module natif FAISS ne se charge pas. La recherche garde les trois premiers résultats par intention et indique les rangs et le moteur utilisé. Les extraits restent verbatim. Les passages paginés portent le numéro de page PDF. Pour les fichiers texte et Markdown le repérage utilise page logique 1 et ligne. Les clauses sans grammaire reconnue forcent une revue si elles peuvent influer sur l’arbitrage. Le prototype couvre des formulations contrôlées pour la collision, l’exclusion mécanique, la franchise, les justificatifs et la revue fraude. Les garanties additionnelles, franchises complexes, plafonds par poste, conditions particulières et avenants juridiques non structurés nécessitent une interprétation humaine. Un dépassement de délai déclenche également une revue.

Les preuves conservent une valeur JSON, leur source, leur agent, leur emplacement, leur horodatage, leur statut et une confiance. Les reçus et états d’agents deviennent des preuves pour les décisions en revue. Le modèle officiel accepte les champs supplémentaires. Les identifiants sont uniques dans le dossier et les références des règles, des décisions et des revues sont validées. L’arbitre peut rejouer une décision à partir d’un export JSON seul. Le moteur d’explication utilise un texte déterministe et éventuellement une mise en ordre par LLM. Le validateur exige le même ensemble de phrases et de références. Le LLM ne reçoit ni pièces brutes ni valeurs sources personnelles.

Les PDF scannés sont rasterisés en mémoire avant l’OCR. La preuve indique le moteur d’extraction et la confiance de la ligne lorsque celle-ci est disponible. Tesseract peut prendre le relais si le binaire de confiance a été configuré et que PaddleOCR échoue. Les octets image passent dans le flux standard local et le sous-processus est limité en durée.

Sur le poste de vérification Windows, la politique de contrôle d’application a bloqué `libpaddle` dans les versions 3.3.1 et 3.2.2. Le secours Tesseract 5.4 a extrait le montant de 1 850 EUR et la date du 18 novembre 2026 d’un PDF synthétique composé d’une image. Ce contrôle ponctuel s’ajoute au benchmark d’extraction textuelle et ne mesure pas la qualité sur une collection de scans.

## Priorité des décisions

1. Signaux élevés ou contradiction importante. Produire une revue et citer les éléments en conflit. Le routage `fraud_review` correspond au franchissement du seuil élevé.
2. Blocage de complétude, échec critique, contradiction entre conditions contractuelles ou clause ambiguë. Produire une revue générale.
3. Motif documenté de non-couverture. Appliquer l’exclusion mécanique contrôlée ou constater, pour la collision, une période de garantie non applicable ou l’absence de garantie souscrite.
4. Délai dépassé ou risque modéré. Demander un contrôle humain.
5. Couverture de la collision souscrite et preuves suffisantes. Déduire la franchise du montant du devis après application d’un plafond explicite, si présent.

L’indice de fraude additionne la pondération maximale de chaque groupe de signaux, avec un plafond de 100. Les seuils par défaut sont 30 et 60 dans `configs/rules.json`. Les groupes limitent le double comptage des mêmes écarts. Les seuils et pondérations relèvent de l’évaluation de prototype. Aucun référentiel fiable de coûts de réparation n’est fourni, donc le contrôle des montants compare uniquement les pièces disponibles. Une correspondance historique de photo est un signal d’investigation. Le rapprochement exact cherche dans la base complète et le perceptuel dans les 1 500 empreintes comparables les plus récentes.

Un dossier incomplet avec un indice faible est présenté avec un niveau de risque indéterminé. La couverture automatique repose sur des faits vérifiés. Les champs proposés par le LLM local sont comparés automatiquement à leur ligne source puis marqués pour confirmation. Ce modèle ne peut pas fournir une clause, un montant, une date de garantie ou un motif automatique à l’arbitre.

## Exploitation et confidentialité

- Un processus API orchestre au maximum deux analyses simultanées. L’API rend le statut disponible immédiatement, conserve les étapes et permet de relancer un dossier interrompu après redémarrage. Les timeouts bornent l’attente de l’étape. Un appel natif déjà engagé peut continuer jusqu’au retour de la bibliothèque. Un résultat tardif est écarté.
- Les pièces sont plafonnées à 12 Mio par défaut et à 48 Mio au total par dossier. Les octets bruts sont supprimés de la base active à la fin de l’analyse. Les métadonnées, extraits et annotations produites restent consultables. Les annotations et les dossiers disposent d’une route de suppression. SQLite n’est pas chiffré par l’application et les sauvegardes éventuelles sont à administrer selon la politique de l’environnement.
- Le déploiement de démonstration est local et accepte les données synthétiques. Un jeton partagé peut protéger l’API. L’interface de revue enregistre le nom fourni du gestionnaire et ne constitue pas un système d’identité, de rôles ou d’authentification multi-utilisateur.
- Les événements d’exécution enregistrent les identifiants techniques et durées. Les erreurs API filtrent les valeurs saisies. Le texte des pièces reste une donnée et ne peut déclencher ni action, ni changement de règle.
- Les poids exécutables et les modèles locaux doivent provenir d’une source de confiance. Les documents, caches, poids et jeux de données externes sont exclus de Git. Compose expose les ports uniquement sur la boucle locale.

## Évaluation

Le benchmark utilise les quatre cas officiels publics dans leur ordre de référence. L’historique s’enrichit pendant le passage et fait apparaître la réutilisation d’un SVG entre 001 et 003. Aucune évaluation finale indépendante de couverture ou de fraude n’a été fournie. Les perturbations utilisent des variantes distinctes des fichiers officiels. La métrique documentaire vérifie le montant et la date du devis aux occurrences étiquetées. Le rappel RAG@3 compare les clauses exigées au top 3 de chaque intention attendue. La vérification automatique contrôle les références et la présence des clauses, en complément de la lecture des exemples.

Les latences sont celles de l’orchestrateur Python hors transport et interface. Le coût estimé correspond à l’usage facturé d’API pendant ce passage, soit zéro pour le benchmark local. Les coûts matériels et d’exploitation ne sont pas estimés. Les mesures de fraude se rapportent au routage synthétique. La performance face à des fraudes confirmées reste N/A.

Les artefacts du benchmark, les cas et la matrice de confusion se trouvent dans [results](../results). L’audit de VehiDE recense les catégories réellement présentes dans les exports Kaggle. Les résultats du détecteur, lorsqu’ils existent, proviennent d’un test vision distinct des résultats du triage de sinistres.

## Démonstration de six minutes

| Durée | Parcours |
| --- | --- |
| 1 min | Présenter le problème métier et une déclaration synthétique. |
| 2 min | Analyser 001, afficher les clauses C-01 et C-05, puis ouvrir les preuves du devis et de la franchise. |
| 1 min | Analyser 003 après 001, ouvrir les signaux du devis et de l’empreinte réutilisée. |
| 1 min | Analyser 002 et montrer la revue humaine, puis le refus documenté de 004. |
| 1 min | Afficher le benchmark, les limites de l’essai YOLO et les résultats des cas perturbés. |
