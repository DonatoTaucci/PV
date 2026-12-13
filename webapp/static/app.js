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
function chartDefaults() {
  if (!window.Chart) return;
  Chart.defaults.font.family = 'system-ui, -apple-system, "Segoe UI", Roboto, sans-serif';
  Chart.defaults.font.size = 12;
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
