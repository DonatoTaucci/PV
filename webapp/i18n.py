"""Lingua del sito: italiano (predefinito) o inglese.

La lingua si sceglie con ?lang=it / ?lang=en (il link in alto a destra) e resta salvata in un
cookie. Alla prima visita si usa la lingua preferita del browser.

Nei template:
    {{ t("Panoramica", "Overview") }}      testo breve nelle due lingue
    {% if en %} ... {% else %} ... {% endif %}   paragrafi lunghi
    {{ tr(voce) }}                          voce di content.py del tipo {"it": ..., "en": ...}
"""
from __future__ import annotations

from urllib.parse import urlencode

from flask import g, request

LANGS = ("it", "en")
COOKIE = "lingua"


def detect() -> str:
    lang = request.args.get("lang")
    if lang in LANGS:
        return lang
    lang = request.cookies.get(COOKIE)
    if lang in LANGS:
        return lang
    return request.accept_languages.best_match(LANGS) or "it"


def current() -> str:
    return g.get("lang", "it")


def t(it: str, en: str) -> str:
    return en if current() == "en" else it


def tr(value):
    if isinstance(value, dict) and "it" in value:
        return value.get(current(), value["it"])
    return value


def num(value, fmt: str | None = None) -> str:
    """Numero con il separatore decimale della lingua: 0,005 in italiano, 0.005 in inglese."""
    text = fmt % value if fmt else str(value)
    return text.replace(".", ",") if current() == "it" else text


def _finalize(value):
    # Ogni float stampato in un template segue la lingua della pagina. Dove il valore finisce in CSS o
    # JavaScript (larghezze, soglie dei grafici) i template usano |tojson, che non passa di qui.
    if isinstance(value, float):
        return num(value)
    return value


def switch_url(lang: str) -> str:
    """Stessa pagina nell'altra lingua (per le richieste GET mantiene i parametri)."""
    args = {k: v for k, v in request.args.items() if k != "lang"} if request.method == "GET" else {}
    args["lang"] = lang
    return f"{request.path}?{urlencode(args)}"


def init_app(app):
    app.jinja_env.finalize = _finalize
    app.jinja_env.filters["num"] = num

    @app.before_request
    def _set_lang():
        g.lang = detect()

    @app.after_request
    def _remember(resp):
        if request.args.get("lang") in LANGS:
            resp.set_cookie(COOKIE, request.args["lang"], max_age=365 * 24 * 3600, samesite="Lax")
        resp.vary.add("Cookie")
        return resp

    @app.context_processor
    def _helpers():
        lang = current()
        return {"lang": lang, "en": lang == "en", "t": t, "tr": tr, "switch_url": switch_url}
