"""Analisi di una descrizione testuale del problema.

Due modalità:
- regole a parole chiave (recommendations.analyze_description), sempre disponibili;
- un modello linguistico (API Anthropic) se sono impostate ANTHROPIC_API_KEY e PV_LLM_MODEL.

Il modello linguistico riceve la stessa base di conoscenza usata dalle regole e deve
rispondere con un JSON a schema fisso, così la pagina mostra sempre lo stesso formato.
Se la chiamata fallisce si torna alle regole.
"""
from __future__ import annotations

import json
import logging
import os

from .recommendations import KNOWLEDGE_BASE, analyze_description, knowledge_base, safety_note

log = logging.getLogger(__name__)

CATEGORIES = [c for c in KNOWLEDGE_BASE if c != "NORMALE"]

SYSTEM_PROMPT = """Sei un tecnico esperto di manutenzione di impianti fotovoltaici.
Un operatore descrive cosa sta succedendo in un impianto. Devi indicare i guasti più
probabili, perché li ritieni probabili, i controlli da fare in campo in ordine di
priorità e cosa potrebbe succedere nelle prossime ore se non si interviene.

Usa solo queste categorie: {categories}.
Base di conoscenza (cause tipiche e azioni per categoria):
{kb}

Regole:
- rispondi in {language}, frasi brevi e concrete;
- se la descrizione è troppo vaga, dillo in "missing_info" e chiedi i dati che servono
  (es. codice di allarme, ore in cui succede, quanti inverter coinvolti);
- non inventare misure o valori che l'operatore non ha dato;
- se c'è un rischio per la sicurezza (arco elettrico, odore di bruciato, isolamento
  basso) mettilo per primo in "safety"."""

SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "hypotheses": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "category": {"type": "string", "enum": CATEGORIES},
                    "confidence": {"type": "string", "enum": ["alta", "media", "bassa"]},
                    "reasoning": {"type": "string"},
                    "checks": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["category", "confidence", "reasoning", "checks"],
                "additionalProperties": False,
            },
        },
        "next_hours": {"type": "string"},
        "safety": {"type": "string"},
        "missing_info": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["summary", "hypotheses", "next_hours", "safety", "missing_info"],
    "additionalProperties": False,
}

CONFIDENCE = {"alta": 0.8, "media": 0.5, "bassa": 0.25}


def llm_model() -> str:
    """Nome del modello da usare, letto da PV_LLM_MODEL (vedi README)."""
    return os.environ.get("PV_LLM_MODEL", "").strip()


def llm_available() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY")) and bool(llm_model())


def _kb_text(lang: str) -> str:
    lines = []
    for cat in CATEGORIES:
        kb = knowledge_base(lang)[cat]
        lines.append(f"- {cat} ({kb['title']}): cause {'; '.join(kb['causes'])}. "
                     f"Azioni: {' '.join(kb['actions'])}")
    return "\n".join(lines)


def _ask_llm(text: str, context: str | None, lang: str = "it") -> dict | None:
    import anthropic

    client = anthropic.Anthropic(timeout=90.0, max_retries=1)
    user = f"Descrizione dell'operatore:\n{text.strip()}"
    if context:
        user += f"\n\nDati di contesto dall'ultimo caricamento SCADA:\n{context}"
    try:
        response = client.beta.messages.create(
            model=llm_model(),
            max_tokens=4000,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            system=SYSTEM_PROMPT.format(categories=", ".join(CATEGORIES), kb=_kb_text(lang),
                                        language="inglese" if lang == "en" else "italiano"),
            output_config={"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}},
            messages=[{"role": "user", "content": user}],
        )
    except anthropic.APIConnectionError:
        log.warning("modello linguistico non raggiungibile, uso le regole")
        return None
    except anthropic.APIStatusError as e:
        log.warning("errore API %s, uso le regole", e.status_code)
        return None
    if response.stop_reason in ("refusal", "max_tokens"):
        log.warning("risposta non utilizzabile (%s), uso le regole", response.stop_reason)
        return None
    raw = next((b.text for b in response.content if b.type == "text"), None)
    if not raw:
        return None
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return None


def diagnose(text: str, context: str | None = None, use_llm: bool = True, lang: str = "it") -> dict:
    """Restituisce sempre lo stesso formato, qualunque sia la modalità usata.

    mode vale "rules" o "llm"; confidence_label, se presente, è alta/media/bassa.
    """
    rules = analyze_description(text, lang)
    out = {"mode": "rules", "summary": None, "next_hours": None, "safety": safety_note(text, lang),
           "missing_info": [], "hypotheses": []}
    data = _ask_llm(text, context, lang) if use_llm and llm_available() else None
    if data:
        out.update(mode="llm", summary=data["summary"], next_hours=data["next_hours"],
                   safety=data["safety"] or None, missing_info=data["missing_info"])
        for h in data["hypotheses"]:
            kb = knowledge_base(lang)[h["category"]]
            out["hypotheses"].append({
                "category": h["category"], "title": kb["title"],
                "confidence": CONFIDENCE[h["confidence"]], "confidence_label": h["confidence"],
                "reasoning": h["reasoning"], "actions": h["checks"] or kb["actions"],
                "causes": kb["causes"], "matched": []})
        return out
    for r in rules:
        out["hypotheses"].append({
            "category": r["category"], "title": r["title"], "confidence": r["confidence"],
            "confidence_label": None, "reasoning": r.get("note"), "actions": r["actions"],
            "causes": r["causes"], "matched": r["matched"]})
    if not rules:
        out["missing_info"] = [
            "No recognisable symptoms in the description. Say for example whether the inverter is off, "
            "whether it produces less than the others, whether data are missing, at what time it happens "
            "and whether an alarm code is shown." if lang == "en" else
            "Nella descrizione non ho trovato sintomi riconoscibili. Indica per esempio se l'inverter è "
            "spento, se produce meno degli altri, se mancano dati, a che ora succede e se compare un "
            "codice di allarme."]
    return out
