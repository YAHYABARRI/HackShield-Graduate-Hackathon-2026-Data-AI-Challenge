import os
import time
from datetime import date
from html import escape
from pathlib import Path

import httpx
import streamlit as st
from dotenv import load_dotenv

HERE = Path(__file__).resolve().parent
load_dotenv(HERE.parent / ".env")
API = os.getenv("VERICLAIM_API_URL", "http://127.0.0.1:8000").rstrip("/")
TOKEN = os.getenv("VERICLAIM_API_TOKEN")
PAGES = ["Dashboard", "Nouveau sinistre", "Résultats d’analyse", "Evidence Explorer", "Human Review", "Model Evaluation"]
DECISIONS = {"covered": "Couvert", "not_covered": "Non couvert", "human_review": "Revue humaine"}
RISKS = {"low": "Faible", "moderate": "Modéré", "high": "Élevé", "unknown": "Indéterminé"}
ROLES = {
    "contract": "Contrat ou conditions particulières",
    "accident_report": "Constat amiable",
    "estimate": "Devis ou facture de réparation",
    "photo": "Photos du véhicule",
    "other": "Autre justificatif",
}
AGENTS = {
    "intake": "Validation des pièces", "document": "Extraction documentaire", "vision": "Analyse visuelle",
    "declaration": "Analyse de la déclaration", "contract": "Recherche contractuelle",
    "consistency_fraud": "Cohérence et risque", "arbiter": "Arbitrage", "explanation": "Justification",
}
ERRORS = {
    "invalid_input": "Certaines données saisies sont invalides.",
    "unsupported_format": "Ce format ne correspond pas au type de pièce choisi.",
    "corrupt_file": "Le fichier est corrompu ou son contenu est incompatible.",
    "invalid_size": "La taille du fichier dépasse la limite autorisée.",
    "invalid_filename": "Le nom du fichier contient des caractères non acceptés.",
    "document_limit": "Le nombre maximal de pièces a été atteint.",
    "claim_size_limit": "L’ensemble des pièces dépasse la limite de 48 Mio.",
    "analysis_capacity": "Deux analyses sont en cours. Réessayez dans quelques secondes.",
    "analysis_pending": "Le dossier doit d’abord être analysé.",
    "authentication_required": "Le jeton de connexion à l’API est manquant ou invalide.",
}

st.set_page_config(page_title="VeriClaim AI", page_icon="🛡️", layout="wide")
st.markdown(f"<style>{(HERE / 'style.css').read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)
defaults = {"navigation": PAGES[0], "selected_claim": None, "draft_claim": None}
for name, value in defaults.items():
    st.session_state.setdefault(name, value)
if target := st.session_state.pop("next_page", None):
    st.session_state.navigation = target


class ApiError(ValueError):
    pass


def request(method, path, *, binary=False, **kwargs):
    try:
        with httpx.Client(timeout=18, trust_env=False) as client:
            headers = {"Authorization": f"Bearer {TOKEN}"} if TOKEN else {}
            response = client.request(method, API + path, headers=headers, **kwargs)
        if response.is_error:
            try:
                detail = response.json().get("detail")
            except ValueError:
                detail = None
            raise ApiError(ERRORS.get(str(detail), f"Le serveur a renvoyé une erreur HTTP {response.status_code}."))
        return response.content if binary else response.json()
    except httpx.RequestError as exc:
        raise ApiError("Le service d’analyse est temporairement indisponible.") from exc


def jump(page, claim_id=None):
    if claim_id:
        st.session_state.selected_claim = claim_id
    st.session_state.next_page = page
    st.rerun()


def caption_claim(item):
    return item["fixture_key"] or item["id"]


def table(rows):
    if not rows:
        return
    columns = list(rows[0])
    header = "".join(f'<th scope="col">{escape(column)}</th>' for column in columns)
    body = "".join(
        "<tr>" + "".join(f"<td>{escape(str(row.get(column) if row.get(column) is not None else 'N/A'))}</td>"
                         for column in columns) + "</tr>" for row in rows
    )
    st.markdown(f'<div class="vc-table" tabindex="0" role="region" aria-label="Données"><table>'
                f'<thead><tr>{header}</tr></thead><tbody>{body}</tbody></table></div>', unsafe_allow_html=True)


def risk_chart(distribution):
    largest = max(distribution.values(), default=1)
    blocks = []
    for key, label in RISKS.items():
        count = distribution.get(key, 0)
        blocks.append(f'<div class="vc-bar {key}" aria-label="{label}, {count} dossiers"><span>{label}</span>'
                      f'<div><i style="width:{100 * count / largest:.1f}%"></i></div><b>{count}</b></div>')
    st.markdown('<div class="vc-chart" role="group" aria-label="Distribution du risque">'
                + "".join(blocks) + '</div>', unsafe_allow_html=True)


def select_claim(rows, *, key):
    if not rows:
        st.info("Aucun dossier disponible.")
        return None
    claims = {row["id"]: row for row in rows}
    ids = list(claims)
    selected = st.session_state.selected_claim
    claim = st.selectbox("Dossier", ids, index=ids.index(selected) if selected in ids else 0,
                         format_func=lambda item: caption_claim(claims[item]), key=key)
    st.session_state.selected_claim = claim
    return request("GET", f"/claims/{claim}")


def dashboard():
    st.title("Pilotage des sinistres")
    st.markdown('<div class="vc-masthead"><strong>Portefeuille automobile</strong>'
                '<p>Suivez les décisions, les dossiers à examiner et le risque observé.</p></div>',
                unsafe_allow_html=True)
    stats = request("GET", "/metrics")["operations"]
    columns = st.columns(4)
    for col, label, value in zip(columns, ("Total des dossiers", "Couverts", "Non couverts", "En revue humaine"),
                                 (stats["total"], *(stats["counts"][k] for k in DECISIONS)), strict=True):
        col.metric(label, value)
    left, right = st.columns([1.6, 1], gap="medium")
    with left:
        st.subheader("Activité récente")
        rows = request("GET", "/claims?limit=15")
        for item in rows:
            item["decision"] = DECISIONS.get(item["decision"], {"draft": "Brouillon", "failed": "Échec", "running": "En cours"}.get(item["status"], item["status"]))
        if rows:
            table([{"Dossier": caption_claim(item), "Décision": item["decision"],
                    "Risque / 100": item["score"]} for item in rows])
            if st.button("Consulter le dernier dossier"):
                jump(PAGES[2], rows[0]["id"])
        else:
            st.info("Les nouveaux dossiers apparaîtront ici.")
    with right:
        st.subheader("Distribution du risque")
        risks = stats["risk_distribution"]
        if risks:
            risk_chart(risks)
        else:
            st.caption("La distribution apparaît après la première analyse.")
        st.metric("Temps moyen de traitement", f"{stats['mean_ms']:.0f} ms" if stats["mean_ms"] is not None else "N/A")
    if st.button("Nouveau sinistre", type="primary"):
        jump(PAGES[1])


def run_analysis(claim_id):
    request("POST", f"/claims/{claim_id}/analyze")
    with st.status("Analyse du dossier", expanded=True) as status:
        bar = st.progress(0)
        log = st.empty()
        deadline = time.monotonic() + 38
        while time.monotonic() < deadline:
            snapshot = request("GET", f"/claims/{claim_id}")
            latest = {entry["agent"]: entry for entry in snapshot["progress"]}
            finished = sum(entry["state"] != "running" for entry in latest.values())
            bar.progress(min(100, round(100 * finished / (len(AGENTS) - 1))))
            if latest:
                with log.container():
                    table([{"Étape": AGENTS.get(key, key), "État": entry["state"]} for key, entry in latest.items()])
            if snapshot["status"] in {"complete", "failed"}:
                status.update(label="Analyse terminée" if snapshot["status"] == "complete" else "Analyse interrompue",
                              state="complete" if snapshot["status"] == "complete" else "error")
                break
            time.sleep(.4)
    jump(PAGES[2], claim_id)


def new_claim():
    st.title("Nouveau sinistre")
    st.caption("Renseignez la déclaration puis joignez les pièces disponibles.")
    demo = request("GET", "/demo")["cases"]
    if demo:
        with st.expander("Ouvrir un dossier synthétique"):
            fixture = st.selectbox("Cas de référence", demo)
            if st.button("Analyser le cas synthétique"):
                record = request("POST", f"/demo/{fixture}")
                run_analysis(record["id"])
    if draft := st.session_state.draft_claim:
        st.warning("Un brouillon existe. Vous pouvez le consulter ou reprendre son analyse.")
        left, right = st.columns(2)
        if left.button("Consulter le brouillon"):
            jump(PAGES[2], draft)
        if right.button("Créer un autre dossier"):
            st.session_state.draft_claim = None
            st.rerun()
    with st.form("claim_form", clear_on_submit=False):
        st.subheader("Déclaration")
        left, right = st.columns(2)
        with left:
            policy = st.text_input("Numéro de contrat", max_chars=160)
            plate = st.text_input("Immatriculation", max_chars=160)
            incident = st.date_input("Date du sinistre", value=None, min_value=date(1900, 1, 1), max_value=date(2100, 1, 1))
            type_choice = st.selectbox("Type d’événement", ["", "collision", "mechanical_failure", "theft", "glass"],
                                       format_func=lambda value: {"": "À préciser", "collision": "Collision", "mechanical_failure": "Panne mécanique", "theft": "Vol", "glass": "Bris de glace"}[value])
        with right:
            insured = st.text_input("Identité de l’assuré", max_chars=160)
            location = st.text_input("Lieu de l’accident", max_chars=160)
            reported = st.date_input("Date de déclaration", value=None, min_value=date(1900, 1, 1), max_value=date(2100, 1, 1))
            amount = st.number_input("Montant estimé en EUR", value=None, min_value=0.0, max_value=100_000_000.0)
        description = st.text_area("Circonstances", max_chars=5000)
        st.subheader("Pièces du dossier")
        uploads = {}
        left, right = st.columns(2)
        for index, (key, label) in enumerate(ROLES.items()):
            types = ["png", "jpg", "jpeg"] if key == "photo" else ["pdf", "txt", "json", "md", "png", "jpg", "jpeg"]
            uploads[key] = (left if index % 2 == 0 else right).file_uploader(label, type=types, key=key, accept_multiple_files=True)
        submitted = st.form_submit_button("Créer et analyser", type="primary")
    if submitted:
        if st.session_state.draft_claim:
            st.warning("Ouvrez le brouillon ou cliquez sur « Créer un autre dossier ».")
            return
        payload = {
            "policy_id": policy.strip() or None, "plate": plate.strip() or None,
            "incident_date": incident.isoformat() if incident else None, "incident_type": type_choice or None,
            "insured_name": insured.strip() or None, "location": location.strip() or None,
            "declaration_date": reported.isoformat() if reported else None,
            "estimated_amount_eur": amount, "description": description.strip() or None,
        }
        claim_id = request("POST", "/claims", json=payload)["id"]
        st.session_state.draft_claim = claim_id
        for role, files in uploads.items():
            for file in files:
                try:
                    request("POST", f"/claims/{claim_id}/documents", data={"role": role},
                            files={"file": (file.name, file.getvalue(), file.type)})
                except ApiError as exc:
                    st.error(f"{file.name} — {exc}")
        run_analysis(claim_id)


def evidence_table(items):
    if items:
        table([{
            "Preuve": item["evidence_id"], "Source": item["source_ref"], "Agent": item["agent"],
            "Observation": item["claim"], "Confiance": f"{item['confidence']:.0%}",
        } for item in items])


def result_view(rows):
    st.title("Résultats d’analyse")
    details = select_claim(rows, key="result")
    if not details:
        return
    claim = details["id"]
    result = details["result"]
    if not result:
        st.info({"draft": "Ce dossier est en attente d’analyse.", "failed": "L’analyse a été interrompue.", "running": "L’analyse est en cours."}[details["status"]])
        if st.button("Voir la progression" if details["status"] == "running" else "Lancer ou reprendre l’analyse", type="primary"):
            run_analysis(claim)
        return
    if st.session_state.draft_claim == claim:
        st.session_state.draft_claim = None
    decision = result["decision"]
    store = result["evidence_store"]
    kind = {"covered": "", "not_covered": "denied", "human_review": "review"}[decision["decision"]]
    label = DECISIONS[decision["decision"]]
    st.markdown(f'<div class="vc-status {kind}"><small>DÉCISION AUTOMATIQUE</small><strong>{escape(label)}</strong></div>',
                unsafe_allow_html=True)
    cols = st.columns(3)
    cols[0].metric("Risque de fraude", f"{store['fraud']['score_100']} / 100", RISKS[store["fraud"]["risk"]],
                   delta_color="off", delta_arrow="off")
    cols[1].metric("Complétude", f"{result['completeness']['percent']} %")
    amount = decision["eligible_amount_eur"]
    cols[2].metric("Montant éligible estimé", f"{amount:,.0f} €".replace(",", " ") if amount is not None else "N/A")
    st.subheader("Justification")
    st.write(decision["explanation"])
    if details["reviews"]:
        st.info(f"Dernière décision humaine · {DECISIONS[details['reviews'][-1]['decision']]}")
    if st.button("Préparer le rapport PDF"):
        data = request("GET", f"/claims/{claim}/report", binary=True)
        st.download_button("Télécharger le rapport", data, f"vericlaim-{claim}.pdf", mime="application/pdf")
    summary, clauses, risk, photos = st.tabs(["Preuves utilisées", "Clauses", "Risque et complétude", "Données et dommages"])
    items = store["evidences"]
    with summary:
        evidence_table([item for item in items if item["evidence_id"] in decision["citations"]])
        if st.button("Ouvrir Evidence Explorer"):
            jump(PAGES[3], claim)
    with clauses:
        for item in items:
            if item["kind"] == "clause":
                value = item["value"]
                with st.expander(f"{value['clause_id'] or 'Passage'} · {value['title'] or item['source_file']}"):
                    st.text(value["passage"])
                    st.caption(item["source_ref"])
    with risk:
        if store["consistency"]["findings"]:
            for indicator in store["consistency"]["findings"]:
                st.markdown(f"**{indicator['rule_id']}** · {indicator['weight']} points · {indicator['severity']}")
                st.write(indicator["justification"])
                st.text(", ".join(indicator["evidence_ids"]))
        else:
            st.caption("Aucun signal de risque relevé.")
        st.json(result["completeness"]["checks"])
    with photos:
        for document in details["documents"]:
            if document["has_annotation"]:
                encoded = request("GET", f"/claims/{claim}/documents/{document['id']}/annotation", binary=True)
                st.image(encoded, caption=document["filename"])
        evidence_table([item for item in items if item["kind"] in {"damage_detection", "fixture_legend", "agent_issue", "upload_rejected"}])
        fields = [item for item in items if item["kind"] in {"policy_id", "plate", "insured_name", "incident_date",
                  "declaration_date", "make", "model", "description", "location", "estimate_amount", "declared_damage"}]
        if fields:
            table([{"Champ": item["kind"], "Valeur": str(item["value"]), "Source": item["source_ref"]}
                   for item in fields])


def explorer(rows):
    st.title("Evidence Explorer")
    details = select_claim(rows, key="explorer")
    if not details or not details["result"]:
        if details:
            st.info("Lancez l’analyse pour explorer les preuves.")
        return
    store = details["result"]["evidence_store"]
    left, middle, right = st.columns(3)
    query = left.text_input("Identifiant de preuve").strip().lower()
    agents = middle.multiselect("Agent", sorted({item["agent"] for item in store["evidences"]}))
    documents = right.multiselect("Document", sorted({item["source_file"] for item in store["evidences"]}))
    items = [item for item in store["evidences"] if query in item["evidence_id"]
             and (not agents or item["agent"] in agents) and (not documents or item["source_file"] in documents)]
    st.caption(f"{len(items)} preuves correspondent aux filtres.")
    evidence_table(items)
    if items:
        item = st.selectbox("Inspecter une preuve", items, format_func=lambda entry: f"{entry['kind']} · {entry['source_ref']}")
        st.json(item, expanded=True)
    if store["consistency"]["findings"]:
        st.subheader("Contradictions et signaux")
        st.json(store["consistency"]["findings"])


def human_review(rows):
    st.title("Human Review")
    include_other = st.checkbox("Afficher les dossiers déjà traités ou automatiques")
    queue = [row for row in rows if row["status"] == "complete" and (
        include_other or (row["decision"] == "human_review" and row["reviewed_decision"] is None))]
    details = select_claim(queue, key="review")
    if not details:
        return
    result = details["result"]
    st.metric("Décision automatique", DECISIONS[result["decision"]["decision"]])
    st.write(result["decision"]["explanation"])
    evidence = result["evidence_store"]["evidences"]
    evidence_table([item for item in evidence if item["evidence_id"] in result["decision"]["citations"]])
    if details["reviews"]:
        st.subheader("Historique des revues")
        for review in details["reviews"]:
            st.write(f"{review['recorded_at'][:19]} UTC · {review['reviewer']} · {DECISIONS[review['decision']]}")
            st.text(review["comment"])
    with st.form("review_decision"):
        reviewer = st.text_input("Gestionnaire", max_chars=160)
        action = st.selectbox("Décision humaine", list(DECISIONS), index=2, format_func=DECISIONS.get)
        sources = st.multiselect("Preuves de la revue", [item["evidence_id"] for item in evidence],
                                 default=result["decision"]["citations"][:10])
        comment = st.text_area("Justification humaine", max_chars=5000)
        if st.form_submit_button("Enregistrer la revue", type="primary"):
            request("POST", f"/claims/{details['id']}/review",
                    json={"reviewer": reviewer, "decision": action, "comment": comment, "evidence_ids": sources})
            st.session_state.flash = "Revue enregistrée."
            st.rerun()


def format_metric(value, percentile=True):
    if value is None:
        return "N/A"
    return f"{value:.1%}" if percentile else f"{value:.2f}"


def evaluation():
    st.title("Model Evaluation")
    benchmark = request("GET", "/metrics")["benchmark"]
    if not benchmark:
        st.info("Aucune évaluation mesurée disponible.")
        return
    metrics = benchmark["metrics"]
    st.caption(f"{benchmark['n_cases']} dossiers · {benchmark['protocol']}")
    for column, title, key in zip(st.columns(4), ["Exactitude", "F1 macro", "Revue humaine", "Rappel des clauses"],
                                  ["decision_accuracy", "macro_f1", "human_review_rate", "rag_recall_at_3"], strict=True):
        column.metric(title, format_metric(metrics.get(key)))
    matrix = benchmark["confusion"]
    st.subheader("Matrice de confusion")
    table([{"Attendu / produit": DECISIONS[label], **dict(zip((DECISIONS[key] for key in matrix["labels"]), row, strict=True))}
           for label, row in zip(matrix["labels"], matrix["matrix"], strict=True)])
    st.subheader("Précision, rappel et F1 par décision")
    table([{"Décision": DECISIONS[row["decision"]], "Précision": format_metric(row["precision"]),
            "Rappel": format_metric(row["recall"]), "F1": format_metric(row["f1"]), "Dossiers": row["n"]}
           for row in benchmark["per_class"]])
    st.subheader("Revue fraude")
    st.caption("Les étiquettes officielles décrivent un routage synthétique. Aucune fraude confirmée n’est étiquetée.")
    cols = st.columns(3)
    cols[0].metric("Précision du routage", format_metric(metrics.get("fraud_route_precision")))
    cols[1].metric("Rappel du routage", format_metric(metrics.get("fraud_route_recall")))
    cols[2].metric("F1 du routage", format_metric(metrics.get("fraud_route_f1")))
    st.subheader("Temps de traitement et coût")
    cols = st.columns(4)
    for col, label, key in zip(cols, ["Moyenne (ms)", "P50 (ms)", "P95 (ms)", "API externe (USD)"],
                               ["mean_ms", "p50_ms", "p95_ms", "estimated_external_cost_usd"], strict=True):
        col.metric(label, format_metric(metrics.get(key), False))
    if vision := benchmark.get("vision"):
        st.subheader("Vision · test VehiDE")
        st.caption(f"{vision['split_images']['test']} images dans le test de faisabilité.")
        st.json(vision["metrics"], expanded=True)


with st.sidebar:
    st.markdown('<div class="vc-brand"><i></i>VeriClaim <span>AI</span></div>', unsafe_allow_html=True)
    page = st.radio("Navigation", PAGES, key="navigation", label_visibility="collapsed")
    st.divider()
    try:
        health = request("GET", "/health")
        st.caption("● Service d’analyse connecté")
        st.caption("YOLO configuré" if health["vision_weights_present"] else "Données synthétiques ou revue visuelle")
    except ApiError:
        st.caption("Service d’analyse indisponible")
    st.caption("HackShield Graduate Hackathon")

if flash := st.session_state.pop("flash", None):
    st.success(flash)
try:
    if page == PAGES[0]:
        dashboard()
    elif page == PAGES[1]:
        new_claim()
    elif page == PAGES[5]:
        evaluation()
    else:
        claims = request("GET", "/claims?limit=250")
        {PAGES[2]: result_view, PAGES[3]: explorer, PAGES[4]: human_review}[page](claims)
except ApiError as error:
    st.error(str(error))
