// Funzioni comuni del sito: tema, tooltip, grafici (Chart.js) e heatmap del rischio.

(function () {
  var btn = document.getElementById("theme");
  if (btn) btn.addEventListener("click", function () {
    var root = document.documentElement;
    var dark = root.dataset.theme ? root.dataset.theme === "dark"
      : window.matchMedia("(prefers-color-scheme: dark)").matches;
    root.dataset.theme = dark ? "light" : "dark";
    try { localStorage.setItem("tema", root.dataset.theme); } catch (e) {}
    document.dispatchEvent(new Event("themechange"));
  });

  // pulsante con rotella mentre il server elabora
  document.querySelectorAll("form[data-busy]").forEach(function (f) {
    f.addEventListener("submit", function () {
      f.querySelectorAll("button[type=submit]").forEach(function (b) { b.disabled = true; });
    });
  });
})();

function cssVar(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

var Tip = {
  el: function () { return document.getElementById("tip"); },
  show: function (ev, nodes) {
    var t = this.el();
    t.replaceChildren.apply(t, nodes);
    t.style.display = "block";
    var x = ev.clientX + 14, y = ev.clientY + 14;
    var r = t.getBoundingClientRect();
    if (x + r.width > window.innerWidth - 8) x = ev.clientX - r.width - 14;
    if (y + r.height > window.innerHeight - 8) y = ev.clientY - r.height - 14;
    t.style.left = x + "px"; t.style.top = y + "px";
  },
  hide: function () { this.el().style.display = "none"; }
};

function line(text, strong) {
  var d = document.createElement("div");
  if (strong) { var b = document.createElement("b"); b.textContent = text; d.appendChild(b); }
  else d.textContent = text;
  return d;
}

// stile di base per tutti i grafici Chart.js
/* numero con le cifre decimali richieste e il separatore della lingua della pagina */
function fmt(x, digits) {
  return x.toLocaleString(document.documentElement.lang || "it",
                          {minimumFractionDigits: digits, maximumFractionDigits: digits, useGrouping: false});
}

function chartDefaults() {
  if (!window.Chart) return;
  Chart.defaults.font.family = 'system-ui, -apple-system, "Segoe UI", Roboto, sans-serif';
  Chart.defaults.font.size = 12;
  Chart.defaults.locale = document.documentElement.lang || "it";  // virgola decimale sugli assi in italiano
  Chart.defaults.color = cssVar("--ink-2");
  Chart.defaults.borderColor = cssVar("--grid");
  Chart.defaults.plugins.legend.display = false;
  Chart.defaults.plugins.tooltip.backgroundColor = cssVar("--surface");
  Chart.defaults.plugins.tooltip.titleColor = cssVar("--ink");
  Chart.defaults.plugins.tooltip.bodyColor = cssVar("--ink");
  Chart.defaults.plugins.tooltip.borderColor = cssVar("--line");
  Chart.defaults.plugins.tooltip.borderWidth = 1;
  Chart.defaults.plugins.tooltip.padding = 9;
  Chart.defaults.plugins.tooltip.boxHeight = 3;
  Chart.defaults.plugins.tooltip.boxWidth = 12;
  Chart.defaults.elements.line.borderWidth = 2;
  Chart.defaults.elements.point.radius = 0;
  Chart.defaults.elements.point.hoverRadius = 4;
  Chart.defaults.maintainAspectRatio = false;
  Chart.defaults.animation = false;
}

// linea verticale che segue il puntatore
var crosshair = {
  id: "crosshair",
  afterDraw: function (chart) {
    var a = chart.tooltip && chart.tooltip.getActiveElements();
    if (!a || !a.length) return;
    var x = a[0].element.x, ctx = chart.ctx, area = chart.chartArea;
    ctx.save();
    ctx.strokeStyle = cssVar("--ink-2");
    ctx.globalAlpha = 0.5;
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(x, area.top); ctx.lineTo(x, area.bottom); ctx.stroke();
    ctx.restore();
  }
};

// linea orizzontale tratteggiata (soglia)
function hline(value, label) {
  return {
    id: "hline" + label,
    afterDatasetsDraw: function (chart) {
      var y = chart.scales.y.getPixelForValue(value), area = chart.chartArea, ctx = chart.ctx;
      ctx.save();
      ctx.strokeStyle = cssVar("--ink-2"); ctx.setLineDash([5, 4]); ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(area.left, y); ctx.lineTo(area.right, y); ctx.stroke();
      ctx.setLineDash([]); ctx.fillStyle = cssVar("--ink-2"); ctx.font = "11px system-ui, sans-serif";
      ctx.textAlign = "right"; ctx.fillText(label, area.right - 4, y - 5);
      ctx.restore();
    }
  };
}

// testi dei tooltip nelle due lingue del sito (la lingua è quella di <html lang>)
var TEXT = {
  it: {classes: {1: "sottoprestazione", 2: "inverter fermo", 3: "perdita comunicazione"}, ongoing: "guasto in corso",
       risk: "rischio di guasto entro 2 ore", above: "sopra la soglia d'allarme", nodata: "nessun dato"},
  en: {classes: {1: "underperformance", 2: "inverter trip", 3: "data loss"}, ongoing: "ongoing fault",
       risk: "risk of a fault within 2 hours", above: "above the alarm threshold", nodata: "no data"}
};
var T = TEXT[document.documentElement.lang] || TEXT.it;

// heatmap inverter x ora: colore = rischio previsto, celle piene = guasto in corso
function renderHeatmap(el, data) {
  var nT = data.times.length;
  el.style.gridTemplateColumns = "minmax(70px, 120px) repeat(" + nT + ", minmax(10px, 1fr))";
  el.replaceChildren();
  var blue = cssVar("--series-1");
  function riskColor(r) {
    if (r === null || r === undefined) return null;
    var a = Math.min(1, 0.08 + 0.92 * Math.sqrt(r));
    return "color-mix(in srgb, " + blue + " " + Math.round(a * 100) + "%, transparent)";
  }
  data.inverters.forEach(function (inv, i) {
    var name = document.createElement("div");
    name.className = "rowname"; name.textContent = inv; name.title = inv;
    el.appendChild(name);
    for (var j = 0; j < nT; j++) {
      var c = document.createElement("div");
      var lab = data.label[i][j], r = data.risk[i][j];
      c.className = "cell";
      if (lab > 0) c.classList.add("f" + lab);
      else if (r !== null) {
        c.style.background = riskColor(r);
        if (r >= data.threshold) c.classList.add("alarm");
      }
      (function (inv, t, lab, r) {
        c.addEventListener("pointermove", function (ev) {
          var nodes = [line(inv + " · " + t)];
          if (lab > 0) nodes.push(line(T.classes[lab], true), line(T.ongoing));
          else if (r !== null) {
            nodes.push(line(Math.round(r * 100) + " %", true), line(T.risk));
            if (r >= data.threshold) nodes.push(line(T.above));
          } else nodes.push(line(T.nodata));
          Tip.show(ev, nodes);
        });
        c.addEventListener("pointerleave", function () { Tip.hide(); });
      })(inv, data.times[j], lab, r);
      el.appendChild(c);
    }
  });
  var blank = document.createElement("div");
  el.appendChild(blank);
  var step = Math.max(1, Math.round(nT / 8));
  for (var j = 0; j < nT; j++) {
    var t = document.createElement("div");
    t.className = "tlabel";
    // niente etichetta sulle ultime colonne, altrimenti esce dal riquadro
    t.textContent = j % step === 0 && j < nT - 3 ? data.times[j] : "";
    el.appendChild(t);
  }
}

function downloadText(text, filename) {
  var blob = new Blob([text], {type: "text/csv;charset=utf-8"});
  var a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = filename;
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(function () { URL.revokeObjectURL(a.href); }, 1000);
}

/* Pagina di analisi: legge solo l'intestazione dei CSV scelti, chiede al server come
   interpretare le colonne e mostra una tabella per correggere l'assegnazione a mano. */
function setupColumnMapping(input, L) {
  if (!input) return;
  var box = document.getElementById("colmap"), body = document.getElementById("colmap-body"),
      msg = document.getElementById("colmap-msg"), hidden = document.getElementById("mappa");
  var state = null;

  function splitHeader(line) {
    var sep = (line.match(/;/g) || []).length > (line.match(/,/g) || []).length ? ";" : ",";
    return line.split(sep).map(function (c) { return c.trim().replace(/^"(.*)"$/, "$1").trim(); })
               .filter(function (c) { return c.length; });
  }

  function readHeader(file) {
    return file.slice(0, 65536).text().then(function (txt) {
      return splitHeader(txt.replace(/^﻿/, "").split(/\r?\n/)[0] || "");
    });
  }

  function check() {
    var all = [], seen = {}, dup = [];
    state.files.forEach(function (f) {
      f.columns.forEach(function (c) {
        if (!c.role) return;
        all.push(c.role);
        if (seen[c.role] && dup.indexOf(c.role) < 0) dup.push(c.role);
        seen[c.role] = true;
      });
    });
    var label = {};
    state.roles.forEach(function (r) { label[r.value] = r.label; });
    var missing = state.required.filter(function (r) { return all.indexOf(r) < 0; });
    var parts = [];
    if (dup.length) parts.push('<span class="warn">' + L.dup + " " + dup.map(function (r) { return label[r]; }).join(", ") + "</span>");
    if (missing.length) parts.push('<span class="warn">' + L.none + " " + missing.map(function (r) { return label[r]; }).join(", ") + "</span>");
    else parts.push('<span class="good">' + L.ok + "</span>");
    if (all.indexOf("IRRADIATION") < 0) parts.push('<span class="muted">' + L.irr + "</span>");
    msg.innerHTML = parts.join("<br>");
  }

  function render() {
    body.innerHTML = "";
    state.files.forEach(function (f, fi) {
      if (state.files.length > 1) {
        var h = document.createElement("p");
        h.className = "small"; h.textContent = L.file + " " + (fi + 1) + ": " + state.names[fi];
        body.appendChild(h);
      }
      var table = document.createElement("table");
      table.innerHTML = "<thead><tr><th>" + L.col + "</th><th>" + L.role + "</th></tr></thead>";
      var tb = document.createElement("tbody");
      f.columns.forEach(function (c) {
        var tr = document.createElement("tr"), td1 = document.createElement("td"), td2 = document.createElement("td");
        var code = document.createElement("code"); code.textContent = c.name; td1.appendChild(code);
        var sel = document.createElement("select");
        state.roles.forEach(function (r) {
          var o = document.createElement("option");
          o.value = r.value; o.textContent = r.label; if (r.value === c.role) o.selected = true;
          sel.appendChild(o);
        });
        sel.addEventListener("change", function () {
          c.role = sel.value;
          // da qui in poi vale la scelta manuale
          hidden.value = JSON.stringify(state.files.map(function (ff) {
            var m = {}; ff.columns.forEach(function (cc) { m[cc.name] = cc.role; }); return m;
          }));
          check();
        });
        td2.appendChild(sel); tr.appendChild(td1); tr.appendChild(td2); tb.appendChild(tr);
      });
      table.appendChild(tb); body.appendChild(table);
    });
    box.hidden = false;
    check();
  }

  input.addEventListener("change", function () {
    hidden.value = ""; box.hidden = true;
    var files = Array.prototype.slice.call(input.files, 0, 2);
    if (!files.length || !window.fetch || !Blob.prototype.text) return;
    Promise.all(files.map(readHeader)).then(function (headers) {
      return fetch("/api/colonne?lang=" + document.documentElement.lang, {
        method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({headers: headers})
      }).then(function (r) { return r.json(); }).then(function (data) {
        state = {files: data.files, roles: data.roles, required: data.required,
                 names: files.map(function (f) { return f.name; })};
        render();
      });
    }).catch(function () { box.hidden = true; });
  });
}

/* Caricamento dei CSV: i file vengono compressi con gzip nel browser prima dell'invio
   (un CSV si riduce di 5-8 volte). Serve soprattutto su Vercel, dove una richiesta non
   può superare circa 4,5 MB; il server riconosce il gzip e lo decompresse. */
function setupCompressedUpload(form, L) {
  if (!form) return;
  var input = form.querySelector("input[type=file]"), msg = document.getElementById("upload-msg"),
      max = parseInt(form.dataset.maxBytes, 10);
  var THRESHOLD = 512 * 1024;  // sotto il mezzo MB non vale la pena

  function fail(text) {
    msg.textContent = text; msg.hidden = false;
    form.querySelectorAll("button[type=submit]").forEach(function (b) { b.disabled = false; });
  }
  function isGzip(file) {
    return file.slice(0, 2).arrayBuffer().then(function (b) {
      var v = new Uint8Array(b); return v[0] === 0x1f && v[1] === 0x8b;
    });
  }
  function gzip(file) {
    return isGzip(file).then(function (already) {
      if (already) return file;
      var stream = file.stream().pipeThrough(new CompressionStream("gzip"));
      return new Response(stream).blob();
    });
  }

  form.addEventListener("submit", function (ev) {
    var files = Array.prototype.slice.call(input.files);
    var total = files.reduce(function (s, f) { return s + f.size; }, 0);
    msg.hidden = true;
    if (total <= THRESHOLD) return;  // invio normale
    var mb = Math.round(max / 1048576) + " MB.";
    if (!window.CompressionStream || !window.fetch) {
      if (total > max) { ev.preventDefault(); fail(L.nozip + " " + mb); }
      return;
    }
    ev.preventDefault();
    Promise.all(files.map(gzip)).then(function (blobs) {
      var size = blobs.reduce(function (s, b) { return s + b.size; }, 0);
      if (size > max) { fail(L.big + " " + mb); return; }
      var data = new FormData();
      blobs.forEach(function (b, i) { data.append("files", b, files[i].name); });
      form.querySelectorAll("input[type=hidden]").forEach(function (h) { data.append(h.name, h.value); });
      return fetch(form.action || window.location.href, {method: "POST", body: data})
        .then(function (r) { return r.text(); })
        .then(function (html) { document.open(); document.write(html); document.close(); });
    }).catch(function () { fail(L.fail); });
  });
}
