(function () {
  'use strict';

  var THEME_KEY = 'zero-theme';
  var themeBtn = document.getElementById('themeToggle');
  var overviewData = null;

  function syncTheme() {
    var cur = document.documentElement.getAttribute('data-theme') || 'light';
    themeBtn.textContent = cur === 'dark' ? 'LIGHT' : 'DARK';
  }
  themeBtn.addEventListener('click', function () {
    var cur = document.documentElement.getAttribute('data-theme') || 'light';
    var next = cur === 'dark' ? 'light' : 'dark';
    document.documentElement.setAttribute('data-theme', next);
    try { localStorage.setItem(THEME_KEY, next); } catch (e) {}
    syncTheme();
  });
  syncTheme();

  function el(tag, cls, text) {
    var n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text !== undefined && text !== null) n.textContent = String(text);
    return n;
  }

  async function apiGet(path) {
    var r = await fetch(path, { headers: { Accept: 'application/json' } });
    var d = await r.json();
    if (!r.ok) throw new Error(d.error || ('HTTP ' + r.status));
    return d;
  }

  async function apiPost(path, payload) {
    var r = await fetch(path, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
      body: JSON.stringify(payload || {}),
    });
    var d = await r.json();
    if (!r.ok) throw new Error(d.error || ('HTTP ' + r.status));
    return d;
  }

  function renderFigures(filter) {
    if (!overviewData) return;
    var grid = document.getElementById('figGrid');
    grid.replaceChildren();
    overviewData.figures.forEach(function (fig) {
      if (filter !== 'all' && fig.group !== filter) return;
      var win = el('div', 'win');
      var bar = el('div', 'bar');
      bar.appendChild(el('i'));
      bar.appendChild(el('span', 'mono', fig.group + ' / ' + fig.name));
      win.appendChild(bar);
      var img = el('img', 'fig-img');
      img.src = fig.url;
      img.alt = fig.group + ' ' + fig.name;
      win.appendChild(img);
      grid.appendChild(win);
    });
  }

  function renderOverview(data) {
    overviewData = data;
    var cs = data.case_study;

    document.getElementById('kvModel').textContent = cs.best_model;
    document.getElementById('kvMae').textContent = cs.walk_forward.mae.toFixed(3);
    document.getElementById('kvNaive').textContent = cs.walk_forward.seasonal_naive_mae.toFixed(3);
    document.getElementById('kvFigs').textContent = String(data.figures.length);

    var mcBody = document.getElementById('modelCompBody');
    mcBody.replaceChildren();
    Object.keys(cs.model_comparison).forEach(function (name) {
      var m = cs.model_comparison[name];
      var tr = el('tr');
      tr.appendChild(el('td', 'mono-raw', name));
      tr.appendChild(el('td', 'num mono-raw', m.aic.toFixed(2)));
      tr.appendChild(el('td', 'num mono-raw', m.bic.toFixed(2)));
      var td = el('td');
      if (name === cs.best_model) td.appendChild(el('span', 'tag ok', 'BEST BIC'));
      else td.appendChild(el('span', 'mute mono-raw', '—'));
      tr.appendChild(td);
      mcBody.appendChild(tr);
    });

    var dBody = document.getElementById('diagSavedBody');
    dBody.replaceChildren();
    [
      ['ADF (raw)', cs.adf_raw.stat, cs.adf_raw.pvalue],
      ['KPSS (raw)', cs.kpss_raw.stat, cs.kpss_raw.pvalue],
      ['ADF (d=1)', cs.adf_diff1.stat, cs.adf_diff1.pvalue],
      ['KPSS (d=1)', cs.kpss_diff1.stat, cs.kpss_diff1.pvalue],
      ['Ljung-Box (lag 12)', cs.ljung_box_lag12.stat, cs.ljung_box_lag12.pvalue],
      ['Jarque-Bera', cs.jarque_bera.stat, cs.jarque_bera.pvalue],
      ['ARCH-LM (lag 6)', cs.arch_test.stat, cs.arch_test.pvalue],
    ].forEach(function (row) {
      var tr = el('tr');
      tr.appendChild(el('td', 'mono-raw', row[0]));
      tr.appendChild(el('td', 'num mono-raw', Number(row[1]).toFixed(4)));
      tr.appendChild(el('td', 'num mono-raw', Number(row[2]).toExponential(3)));
      dBody.appendChild(tr);
    });

    var fBody = document.getElementById('forecastBody');
    fBody.replaceChildren();
    cs.forecast_6month.forEach(function (pt) {
      var tr = el('tr');
      tr.appendChild(el('td', 'mono-raw', pt.month));
      tr.appendChild(el('td', 'num mono-raw acc', pt.point.toFixed(2)));
      tr.appendChild(el('td', 'num mono-raw', pt.ci_low.toFixed(2)));
      tr.appendChild(el('td', 'num mono-raw', pt.ci_high.toFixed(2)));
      fBody.appendChild(tr);
    });

    var sBody = document.getElementById('scriptsBody');
    sBody.replaceChildren();
    data.scripts.forEach(function (sc) {
      var tr = el('tr');
      tr.appendChild(el('td', 'mono-raw', sc.group));
      tr.appendChild(el('td', 'mono-raw', sc.path));
      tr.appendChild(el('td', 'mute', sc.purpose));
      sBody.appendChild(tr);
    });

    if (data.sample_presets && data.sample_presets.retail) {
      document.getElementById('seriesInput').value = data.sample_presets.retail.join(', ');
    }
    renderFigures('all');
  }

  async function runDiagnostics() {
    var status = document.getElementById('diagStatus');
    var out = document.getElementById('diagOut');
    status.textContent = 'COMPUTING...';
    try {
      var raw = document.getElementById('seriesInput').value;
      var values = raw.split(',').map(function (s) { return Number(s.trim()); }).filter(function (v) { return isFinite(v); });
      var res = await apiPost('/api/diagnostics', { values: values });
      var lines = [
        'n_observations : ' + res.n,
        'mean / std     : ' + res.mean.toFixed(3) + ' / ' + res.std.toFixed(3),
        '---------------------------------------------',
        'RAW SERIES:',
        '  ADF  stat=' + res.adf_raw.stat.toFixed(4) + '  p=' + res.adf_raw.pvalue.toExponential(3) + '  (' + res.adf_raw.verdict + ')',
        '  KPSS stat=' + res.kpss_raw.stat.toFixed(4) + '  p=' + res.kpss_raw.pvalue.toFixed(4) + '  (' + res.kpss_raw.verdict + ')',
        '---------------------------------------------',
        'FIRST-DIFFERENCED (d=1):',
        '  ADF  stat=' + res.adf_diff1.stat.toFixed(4) + '  p=' + res.adf_diff1.pvalue.toExponential(3) + '  (' + res.adf_diff1.verdict + ')',
        '  KPSS stat=' + res.kpss_diff1.stat.toFixed(4) + '  p=' + res.kpss_diff1.pvalue.toFixed(4) + '  (' + res.kpss_diff1.verdict + ')',
        '  Ljung-Box(6) stat=' + res.ljung_box_diff1.stat.toFixed(4) + '  p=' + res.ljung_box_diff1.pvalue.toFixed(4),
      ];
      out.textContent = lines.join('\n');
      status.textContent = 'OK';
    } catch (err) {
      status.textContent = 'ERROR';
      out.textContent = 'Diagnostics error: ' + err.message;
    }
  }

  document.querySelectorAll('[data-preset]').forEach(function (btn) {
    btn.addEventListener('click', function () {
      var key = btn.getAttribute('data-preset');
      if (overviewData && overviewData.sample_presets[key]) {
        document.getElementById('seriesInput').value = overviewData.sample_presets[key].join(', ');
        runDiagnostics();
      }
    });
  });

  document.querySelectorAll('[data-filter]').forEach(function (btn) {
    btn.addEventListener('click', function () {
      renderFigures(btn.getAttribute('data-filter'));
    });
  });

  document.getElementById('runDiagBtn').addEventListener('click', runDiagnostics);

  apiGet('/api/overview').then(function (data) {
    renderOverview(data);
    runDiagnostics();
  });
})();
