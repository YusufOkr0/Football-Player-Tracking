// DOM test doubles: browser-independent timeline, filters and missing-output checks.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const html = fs.readFileSync('frontend/index.html', 'utf8');
const source = html.match(/<script>([\s\S]*?)<\/script>/)[1];
const nodes = new Map();
const arcs = [];
const paths = [];
const context = new Proxy({}, {
  get: (_, key) => key === 'arc' ? (...args) => arcs.push(args)
    : key === 'lineTo' || key === 'moveTo' ? (...args) => paths.push(args) : () => {},
  set: () => true
});
function node(id = '') {
  return {
    id, dataset: {}, style: {}, classList: {toggle() {}},
    children: [], textContent: '', hidden: false,
    setAttribute(key, value) {this[key] = value;},
    removeAttribute(key) {delete this[key];},
    replaceChildren(...children) {this.children = children;},
    append(...children) {this.children.push(...children);},
    addEventListener() {}, pause() {}, getContext: () => context,
    querySelector(selector) {return this.children.find(child => child.tag === selector) || null;},
    querySelectorAll() {return this.buttons || [];},
  };
}
const pick = id => {
  if (!nodes.has(id)) nodes.set(id, node(id));
  return nodes.get(id);
};
pick('heatTeams').buttons = ['all', '0', '1'].map(value => ({
  ...node(), dataset: {view: value}
}));
const sandbox = {
  document: {getElementById: pick, createElement: tag => ({...node(), tag})},
  Image: class {addEventListener() {}},
  Intl, URL, console
};
vm.createContext(sandbox);
vm.runInContext(source, sandbox); // Includes initial demo render.
assert.equal(pick('heatTeams').buttons[1].disabled, true);
// Ana videonun altında bu maçın dört videosu kart olarak durur; demoda saha çizgileri videosu yok.
assert.deepEqual(pick('views').children.map(card => card.dataset.view), ['original', 'detection', 'tracking', 'keypoints']);
assert.equal(pick('views').children[2].children[0].children[0].tag, 'img');
assert.match(pick('views').children[3].children[0].children[0].textContent, /Demoda yok/);
vm.runInContext(`
  demo = false;
  results = {
    stats: {teams_enabled: true, processed_frames: 2, calibrated_frames: 2, verified_frames: 1, field_model: 'pitch'},
    positions: {timeline: {fps:10, frames:[
      [[.5,.5,1,'player',0]], [[.51,.5,1,'player',0]]
    ], views:[[true, [[0,0],[1,0],[1,.5],[0,.5]]], null]}},
    heatmap: {name:'heatmap.png',url:'/all.png'},
    heatmap_team_0: {name:'heatmap_team_0.png',url:'/team.png'}
  };
  tacticalView = 'pitch';
  renderTactical();
`, sandbox);
// Created canvas is looked up by ID in a real DOM.
nodes.set('pitchCanvas', pick('tacticalMedia').children[0]);
assert.match(pick('calibrationNote').textContent, /Çizgiyle doğrulanan: %50/);
assert.match(pick('calibrationNote').textContent, /Saha modeli: pitch\.pt/);
arcs.length = 0;
vm.runInContext('drawPitchAt(.05)', sandbox);
const player = arcs.find(args => args[2] === 8);
assert.ok(player);
assert.ok(Math.abs(player[0] - (41 + 718 * .505)) < .001);
// Kameranın gördüğü alan çokgeni 2B sahaya çizilir (videodaki sarı çizgilerin karşılığı).
assert.ok(paths.some(([x, y]) => x === 41 + 718 && y === 38 + 436 * .5));
assert.match(pick('tacticalLegend').textContent, /kameranın gördüğü alan/);
vm.runInContext(`
  results.positions.timeline.frames[1] = null;
  drawPitchAt(.1);
`, sandbox);
assert.match(pick('tacticalLegend').textContent, /eşleştirilemedi/);
vm.runInContext("tacticalView = 'heatmap'; heatTeam = '0'; renderTactical();", sandbox);
assert.equal(pick('tacticalMedia').children[0].src, '/team.png');
assert.equal(pick('heatTeams').buttons[1].disabled, false);
assert.equal(pick('heatTeams').buttons[2].disabled, true);
vm.runInContext("videoView = 'keypoints'; renderVideo();", sandbox);
assert.match(pick('videoMedia').children[0].textContent, /yeni analiz/i);
// Gerçek analizde kart önizlemesi videonun kendisidir (ayrı kapak dosyası gerekmez).
vm.runInContext("results.tracking = {name:'tracked.mp4', url:'/tracked.mp4'}; renderViewCards();", sandbox);
assert.equal(pick('views').children[2].children[0].children[0].tag, 'video');
assert.equal(pick('views').children[2].children[0].children[0].src, '/tracked.mp4');
// Oyuncu görünümü: numara seçici (1 sn'den kısa izler yok), en uzun görünen seçili, hareket izi ve ısı haritası.
vm.runInContext(`
  demo = false; liveResults = true;
  results = {stats: {teams_enabled: true}, positions: {timeline: {fps: 10, frames: Array.from({length: 30}, (_, i) => [
    [.1 + i * .01, .5, 7, 'player', 0],
    ...(i < 15 ? [[.3, .2, 3, 'player', 0]] : []),
    ...(i < 5 ? [[.8, .8, 14, 'player', 1]] : []),
    [.5, .5, null, 'ball', -1]])}}};
  tacticalView = 'player'; playerMode = 'trail';
  renderTactical();
`, sandbox);
assert.equal(pick('playerFilter').hidden, false);
assert.equal(pick('heatFilter').hidden, true);
const shirts = pick('playerRoster').children.flatMap(row => row.children[1].children);
assert.deepEqual(shirts.map(button => button.textContent), ['3', '7']);
assert.equal(shirts[1]['aria-pressed'], 'true');
assert.match(pick('tacticalLegend').textContent, /7 numara · Takım 1 · görüldüğü süre 0:03 \/ 0:03 · kat ettiği yol ≈ 30 m/);
// Animasyon yoksa (test ortamı) iz hemen tamamlanır: son nokta çizilmiş, video anı halkası 0. karede.
assert.ok(paths.some(([x, y]) => Math.abs(x - (41 + 718 * .39)) < .01 && Math.abs(y - (38 + 436 * .5)) < .01));
arcs.length = 0;
vm.runInContext('drawPitchAt(1.0)', sandbox);
assert.ok(arcs.some(([x, , r]) => Math.abs(x - (41 + 718 * .2)) < .01 && r === 13));
arcs.length = 0;
vm.runInContext('drawPitchAt(2.0)', sandbox);  // 3 numara 1.5 sn'den sonra görünmüyor ama seçili 7
assert.ok(arcs.some(([x, , r]) => Math.abs(x - (41 + 718 * .3)) < .01 && r === 13));
pick('playerRoster').onclick({target: {closest: () => ({dataset: {view: '3'}})}});
assert.match(pick('tacticalLegend').textContent, /^3 numara/);
pick('playerModes').onclick({target: {closest: () => ({dataset: {view: 'heat'}})}});
assert.equal(pick('playerReplay').hidden, true);
// Isı haritası yoğunluğu oyuncunun görüldüğü süreyi korur (Gauss yayılması kütleyi değiştirmez).
const mass = vm.runInContext(`playerDensity({xs: [.5, .5, .52], ys: [.5, .5, .5]}, 10).reduce((a, b) => a + b, 0)`, sandbox);
assert.ok(Math.abs(mass - .3) < .001);
const [r, g, b] = vm.runInContext('turbo(.5)', sandbox);
assert.ok(g > r && g > b);
vm.runInContext(`results.stats.teams_enabled = false; renderTactical();`, sandbox);
assert.equal(pick('playerRoster').children[0].children[0].textContent, 'Oyuncular');
vm.runInContext(`results = {stats: {}}; renderTactical();`, sandbox);
assert.match(pick('tacticalMedia').children[0].textContent, /2B konum çıktısı yok/);
vm.runInContext(`tacticalView = 'heatmap'; renderTactical();`, sandbox);
assert.equal(pick('playerFilter').hidden, true);

// Arşiv: en yeni 4 analiz, "Tümünü göster", açık analiz işaretli.
assert.equal(pick('archiveBlock').hidden, true);
vm.runInContext(`
  archive = ['a', 'b', 'c', 'd', 'e'].map((id, i) => ({id, name:'Mac' + i + '.mp4', finished:'2026-12-0' + (8 - i) + 'T14:13:05',
    mode:'fast', duration_seconds:60, processed_frames:100, calibrated_frames:96, verified_frames:73, filled_frames:12,
    cover:'/api/analiz/' + id + '/kapak', field_model: i === 0 ? 'pitch' : 'nbjw'}));
  liveResults = true; currentJobId = 'b';
  renderArchive();
`, sandbox);
assert.equal(pick('archiveBlock').hidden, false);
assert.equal(pick('archiveList').children.length, 4);
assert.match(pick('archiveMore').textContent, /Tümünü göster \(5\)/);
assert.equal(pick('archiveList').children[1]['aria-current'], 'true');
assert.match(pick('archiveList').children[0]['aria-label'], /%73 doğrulandı/);
// Eski saha modeliyle (pitch.pt) yapılan analiz kartta işaretli, varsayılan NBJW yazılmaz.
assert.match(pick('archiveList').children[0]['aria-label'], /saha modeli pitch\.pt/);
assert.doesNotMatch(pick('archiveList').children[2]['aria-label'], /saha modeli/);
vm.runInContext('archiveOpen = true; renderArchive();', sandbox);
assert.equal(pick('archiveList').children.length, 5);
console.log('Frontend: demo, interpolation, missing calibration, team filters, keypoint fallback, player view, archive OK');
