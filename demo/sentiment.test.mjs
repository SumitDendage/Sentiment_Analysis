// node --test demo/  -- checks the browser port against the notebook's saved predictions
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { stem, createModel } = require('./sentiment.js');
const model = createModel(JSON.parse(readFileSync(new URL('./model.json', import.meta.url))));
const fresh = JSON.parse(readFileSync(new URL('./fresh.json', import.meta.url)));

test('Porter stemmer matches NLTK on common cases', () => {
  const cases = { loved: 'love', friendly: 'friendli', amazing: 'amaz', services: 'servic', disappointed: 'disappoint', relational: 'relat', happily: 'happili', generalization: 'gener' };
  for (const [word, expected] of Object.entries(cases)) assert.equal(stem(word), expected, word);
});

test('reproduces every prediction in c3_Predicted_Sentiments_Fresh_Dump.tsv', () => {
  assert.equal(fresh.length, 100);
  const wrong = fresh.filter(([text, label]) => model.analyse(text).label !== label);
  assert.deepEqual(wrong, []);
});

test('keeps "not" and ignores unknown words', () => {
  assert.ok(model.analyse('not good').known.includes('not'));
  assert.deepEqual(model.analyse('qwerty zxcv').known, []);
});
