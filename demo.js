document.getElementById('loading').hidden = false;
const printButton = document.getElementById('print');
printButton.hidden = false;
printButton.addEventListener('click', () => window.print());

const jumps = [...document.querySelectorAll('.jump a')];
const sections = jumps.map(link => document.getElementById(link.hash.slice(1)));
function markActive() {
  let current = 0;
  sections.forEach((node, i) => {
    if (node.getBoundingClientRect().top <= 130) current = i;
  });
  if (scrollY + innerHeight >= document.documentElement.scrollHeight - 4) current = jumps.length - 1;
  jumps.forEach((link, i) => {
    link.classList.toggle('active', current === i);
    if (current === i) link.setAttribute('aria-current', 'location');
    else link.removeAttribute('aria-current');
  });
}
window.addEventListener('scroll', markActive, {passive:true});
markActive();

function bindPlot(plot, pts) {
  const canvas = plot.querySelector('.canvas');
  const marker = canvas.querySelector('i');
  const readout = canvas.querySelector('output');
  const start = pts[0][0], span = pts[pts.length - 1][0] - start || 1;
  let cursor = 0;
  canvas.tabIndex = 0;
  canvas.setAttribute('aria-label', plot.querySelector('b').textContent + '，用左右方向键逐点查看');
  function draw(i) {
    cursor = Math.max(0, Math.min(i, pts.length - 1));
    const [t,y] = pts[cursor];
    const pos = ((t - start) / span) * 100;
    readout.textContent = t + ' ' + plot.dataset.unit + '  ·  ' + y;
    readout.hidden = marker.hidden = false;
    marker.style.left = pos + '%';
    const pad = readout.offsetWidth * 50 / canvas.clientWidth;
    readout.style.left = Math.max(pad,Math.min(pos,100 - pad)) + '%';
  }
  function hide() { readout.hidden = marker.hidden = true; }
  canvas.addEventListener('pointermove', e => {
    const rect = canvas.getBoundingClientRect();
    const t = start + (e.clientX - rect.left) * span / rect.width;
    let a = 0, b = pts.length - 1;
    while (b - a > 1) {
      const mid = (a + b) >> 1;
      if (pts[mid][0] < t) a = mid;
      else b = mid;
    }
    draw(t - pts[a][0] < pts[b][0] - t ? a : b);
  });
  canvas.addEventListener('focus', () => draw(cursor));
  canvas.addEventListener('keydown', e => {
    if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
      e.preventDefault();
      draw(cursor + (e.key === 'ArrowRight' ? 1 : -1));
    } else if (e.key === 'Escape') hide();
  });
  canvas.addEventListener('pointerleave', hide);
  canvas.addEventListener('blur', hide);
}

// DATA LOADER
// The existing offline report is the only copy of the media in this branch.
// Read data URIs only. Never insert markup or execute code from the downloaded file.
const runId = document.querySelector('meta[name="vprobe-run"]').content;
async function getFile(name) {
  const response = await fetch(name);
  if (!response.ok) throw new Error(name + ' ' + response.status);
  return response;
}

async function loadSamples() {
  const text = await (await getFile('report.html')).text();
  const sources = text.match(/data:(?:video\/mp4|image\/jpeg);base64,[A-Za-z0-9+/=]+/g);
  const elements = document.querySelectorAll('[data-sample]');
  if (!text.includes(runId) || !sources || elements.length !== sources.length)
    throw new Error('Media does not match this run');
  for (const el of elements) el.src = sources[Number(el.dataset.sample)];
  document.getElementById('loading').hidden = true;
}

async function loadPlots() {
  const data = await (await getFile('report.json')).json();
  if (data.id !== runId) throw new Error('Unexpected run ID');
  for (const plot of document.querySelectorAll('.plot')) {
    const model = data.models[plot.closest('.model').id];
    const field = plot.dataset.field;
    const pts = field === 'steps_ms'
      ? model.performance.steps_ms.map((y,i) => [i+1, y])
      : model.series.filter(p => p[field] != null).map(p => [p.t, p[field]]);
    const start = pts[0][0], span = pts[pts.length-1][0] - start || 1;
    const peak = Math.max(0.001,...pts.map(p=>p[1]));
    const points = pts.map(([t,y]) =>
      ((t-start)*600/span).toFixed(2) + ',' + (96-90*y/peak).toFixed(2)).join(' ');
    plot.querySelector('polyline').setAttribute('points', points);
    plot.querySelector('polygon').setAttribute('points', '0,96 '+points+' 600,96');
    bindPlot(plot, pts);
  }
}

function showError(error) {
  console.error(error);
  document.getElementById('loading').hidden = true;
  document.getElementById('load-error').hidden = false;
}
loadSamples().catch(showError);
loadPlots().catch(showError);

