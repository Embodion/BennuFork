// BennuFork project page: galleries (tabs, lazy autoplay in view, click to zoom), leaderboard table, BibTeX copy.
(function () {
  'use strict';
  var G = window.BF_GALLERIES || {};
  var small = window.matchMedia('(max-width: 760px)').matches;

  // play videos only while visible; load lazily
  var io = 'IntersectionObserver' in window ? new IntersectionObserver(function (entries) {
    entries.forEach(function (e) {
      var v = e.target;
      if (e.isIntersecting) {
        if (!v.src) { v.src = v.dataset.src; }
        var p = v.play(); if (p && p.catch) { p.catch(function () {}); }
      } else if (!v.paused) { v.pause(); }
    });
  }, { rootMargin: '200px 0px', threshold: 0.15 }) : null;

  function card(v, kind) {
    var c = document.createElement('div');
    c.className = 'card ' + kind;
    var m = document.createElement('div'); m.className = 'media';
    var vid = document.createElement('video');
    vid.muted = true; vid.loop = true; vid.playsInline = true; vid.setAttribute('playsinline', '');
    vid.preload = 'none'; vid.poster = v.thumb;
    vid.dataset.src = (small && v.mobile) ? v.mobile : v.file;
    if (!io) { vid.src = vid.dataset.src; vid.autoplay = true; }
    m.appendChild(vid);
    if (v.speed && v.speed !== 1) { var b = document.createElement('span'); b.className = 'badge'; b.textContent = v.speed + '×'; m.appendChild(b); }
    if (kind === 'real') { var r = document.createElement('span'); r.className = 'badge real'; r.textContent = 'Real'; m.appendChild(r); }
    var cap = document.createElement('div'); cap.className = 'cap'; cap.textContent = v.title;
    c.appendChild(m); c.appendChild(cap);
    c.addEventListener('click', function () { zoom(v); });
    if (io) { io.observe(vid); }
    return c;
  }

  function gallery(rootId, key, kind) {
    var root = document.getElementById(rootId);
    var groups = G[key];
    if (!root || !groups) { return; }
    var tabs = document.createElement('div'); tabs.className = 'tabs';
    var grid = document.createElement('div'); grid.className = 'grid' + (kind === 'real' ? ' cols3' : '');
    root.appendChild(tabs); root.appendChild(grid);
    var cards = [];
    groups[0].videos.forEach(function (v) { var c = card(v, kind); c.dataset.file = v.file; cards.push(c); grid.appendChild(c); });
    groups.forEach(function (g, i) {
      var t = document.createElement('button'); t.className = 'tab' + (i === 0 ? ' on' : '');
      t.innerHTML = g.name + '<span class="count">' + g.videos.length + '</span>';
      t.addEventListener('click', function () {
        tabs.querySelectorAll('.tab').forEach(function (x) { x.classList.remove('on'); });
        t.classList.add('on');
        var keep = {}; g.videos.forEach(function (v) { keep[v.file] = 1; });
        cards.forEach(function (c) { c.classList.toggle('hidden', !keep[c.dataset.file]); });
      });
      tabs.appendChild(t);
    });
  }

  // zoom modal
  var modal = document.getElementById('zoom');
  var mv = modal ? modal.querySelector('video') : null;
  function zoom(v) {
    if (!modal) { return; }
    mv.src = v.file; mv.poster = v.thumb;
    modal.querySelector('.t').textContent = v.title;
    modal.querySelector('.s').textContent = v.speed === 1 ? 'real time' : 'played at ' + v.speed + '×';
    modal.classList.add('open'); var p = mv.play(); if (p && p.catch) { p.catch(function () {}); }
  }
  function unzoom() { if (modal) { modal.classList.remove('open'); mv.pause(); mv.removeAttribute('src'); mv.load(); } }
  if (modal) {
    modal.addEventListener('click', function (e) { if (e.target === modal || e.target.classList.contains('close')) { unzoom(); } });
    document.addEventListener('keydown', function (e) { if (e.key === 'Escape') { unzoom(); } });
  }

  // leaderboard
  function leaderboard() {
    var rows = window.BF_LEADERBOARD, tb = document.querySelector('#lb tbody');
    if (!rows || !tb) { return; }
    var cols = ['gen', 'prec', 'lh', 'mem', 'open', 'score', 'sr'], best = {};
    cols.forEach(function (k) { best[k] = Math.max.apply(null, rows.map(function (r) { return r[k]; })); });
    rows.forEach(function (r) {
      var tr = document.createElement('tr'); if (r.ours) { tr.className = 'ours'; }
      var td = document.createElement('td'); td.textContent = r.model + (r.ours ? '†' : ''); tr.appendChild(td);
      cols.forEach(function (k) {
        var c = document.createElement('td'); c.textContent = r[k].toFixed(1);
        if (r[k] === best[k] && !r.ours) { c.className = 'best'; }
        tr.appendChild(c);
      });
      tb.appendChild(tr);
    });
  }

  // nav highlight
  function navspy() {
    var links = Array.prototype.slice.call(document.querySelectorAll('.nav ul a'));
    var secs = links.map(function (a) { return document.querySelector(a.getAttribute('href')); });
    window.addEventListener('scroll', function () {
      var y = window.scrollY + 90, k = -1;
      secs.forEach(function (s, i) { if (s && s.offsetTop <= y) { k = i; } });
      links.forEach(function (a, i) { a.classList.toggle('active', i === k); });
    }, { passive: true });
  }

  // BibTeX copy
  var cp = document.querySelector('.copy');
  if (cp) {
    cp.addEventListener('click', function () {
      var txt = document.querySelector('pre.bib code').textContent;
      (navigator.clipboard ? navigator.clipboard.writeText(txt) : Promise.reject()).then(function () {
        cp.textContent = 'Copied'; setTimeout(function () { cp.textContent = 'Copy'; }, 1500);
      }).catch(function () {});
    });
  }

  gallery('real-gallery', 'real', 'real');
  gallery('sim-gallery', 'sim', 'sim');
  leaderboard();
  navspy();
})();
