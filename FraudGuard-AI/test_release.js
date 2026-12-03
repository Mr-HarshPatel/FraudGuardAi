// Portable checks: no competition data, fitted estimator or external JS packages.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const {execFileSync} = require('node:child_process');
const engine = require('./dist/engine.js');
const model = require('./dist/model.json');
const rows = require('./dist/examples.json');
assert.equal(model.name, 'LightGBM');
assert.equal(model.features.length, 421);
assert.equal(model.features.filter(f => !f.optional).length, 390);
const js = rows.map(r => engine.predict(r, model));
const python = process.env.PYTHON || 'python3';
const code = 'import json,sys\nfrom inference import predict\np=json.load(sys.stdin)\nprint(json.dumps([predict(r,p["model"]) for r in p["rows"]]))';
const py = JSON.parse(execFileSync(python, ['-B', '-c', code], {
  cwd: __dirname, input: JSON.stringify({model,rows}), maxBuffer: 4*1024*1024, encoding:'utf8'
}));
js.forEach((r,i) => {
  assert.ok(Number.isFinite(r.score) && r.score >= 0 && r.score <= 1);
  assert.ok(Math.abs(r.score-py[i].score) < 1e-10, `Scoring mismatch at row ${i}`);
  assert.equal(r.imputed, py[i].imputed);
  assert.equal(r.score >= model.threshold, py[i].review_suggested);
});
for (const run of require('./dist/metrics.json').comparison) {
  const recorded = JSON.parse(fs.readFileSync(`results/${run.name.replaceAll(' ','_')}.json`));
  assert.deepEqual(run.validation,recorded.validation);
  assert.deepEqual(run.test,recorded.test);
}
console.log(`${rows.length} synthetic rows: JavaScript/Python scoring agrees; aggregate results are consistent.`);
