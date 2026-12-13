// In-browser port of the trained sentiment model.
// Preprocessing matches the notebook: keep letters, lowercase, drop NLTK English
// stopwords (keeping "not"), Porter-stem (NLTK's default NLTK_EXTENSIONS mode),
// then bag-of-words counts over the saved CountVectorizer vocabulary and the
// saved GaussianNB parameters.
(function (root) {
  // ---------- NLTK PorterStemmer (NLTK_EXTENSIONS mode) ----------
  const POOL = {
    skies: 'sky', sky: 'sky', dying: 'die', lying: 'lie', tying: 'tie', news: 'news',
    innings: 'inning', inning: 'inning', outings: 'outing', outing: 'outing',
    cannings: 'canning', canning: 'canning', howe: 'howe', proceed: 'proceed', exceed: 'exceed', succeed: 'succeed',
  };
  const isCons = (w, i) => {
    const c = w[i];
    if ('aeiou'.includes(c)) return false;
    if (c === 'y') return i === 0 ? true : !isCons(w, i - 1);
    return true;
  };
  const measure = (s) => {
    let seq = '';
    for (let i = 0; i < s.length; i++) seq += isCons(s, i) ? 'c' : 'v';
    return (seq.match(/vc/g) || []).length;
  };
  const pos = (s) => measure(s) > 0;
  const hasVowel = (s) => { for (let i = 0; i < s.length; i++) if (!isCons(s, i)) return true; return false; };
  const endsDouble = (w) => w.length >= 2 && w[w.length - 1] === w[w.length - 2] && isCons(w, w.length - 1);
  const endsCVC = (w) => (w.length >= 3 && isCons(w, w.length - 3) && !isCons(w, w.length - 2) && isCons(w, w.length - 1) && !'wxy'.includes(w[w.length - 1]))
    || (w.length === 2 && !isCons(w, 0) && isCons(w, 1));
  const cut = (w, suf) => w.slice(0, w.length - suf.length);

  function applyRules(word, rules) {
    for (const [suf, rep, cond] of rules) {
      if (suf === '*d' && endsDouble(word)) {
        const stem = word.slice(0, -2);
        return !cond || cond(stem) ? stem + rep : word;
      }
      if (suf !== '*d' && word.endsWith(suf)) {
        const stem = cut(word, suf);
        return !cond || cond(stem) ? stem + rep : word;
      }
    }
    return word;
  }

  function step1a(w) {
    if (w.endsWith('ies') && w.length === 4) return cut(w, 'ies') + 'ie';
    return applyRules(w, [['sses', 'ss'], ['ies', 'i'], ['ss', 'ss'], ['s', '']]);
  }
  function step1b(w) {
    if (w.endsWith('ied')) return w.length === 4 ? cut(w, 'ied') + 'ie' : cut(w, 'ied') + 'i';
    if (w.endsWith('eed')) {
      const stem = cut(w, 'eed');
      return measure(stem) > 0 ? stem + 'ee' : w;
    }
    let inter = null;
    for (const suf of ['ed', 'ing']) {
      if (w.endsWith(suf) && hasVowel(cut(w, suf))) { inter = cut(w, suf); break; }
    }
    if (inter === null) return w;
    return applyRules(inter, [
      ['at', 'ate'], ['bl', 'ble'], ['iz', 'ize'],
      ['*d', inter[inter.length - 1], () => !'lsz'.includes(inter[inter.length - 1])],
      ['', 'e', (s) => measure(s) === 1 && endsCVC(s)],
    ]);
  }
  const step1c = (w) => applyRules(w, [['y', 'i', (s) => s.length > 1 && isCons(s, s.length - 1)]]);
  function step2(w) {
    if (w.endsWith('alli') && pos(cut(w, 'alli'))) return step2(cut(w, 'alli') + 'al');
    return applyRules(w, [
      ['ational', 'ate', pos], ['tional', 'tion', pos], ['enci', 'ence', pos], ['anci', 'ance', pos],
      ['izer', 'ize', pos], ['bli', 'ble', pos], ['alli', 'al', pos], ['entli', 'ent', pos], ['eli', 'e', pos],
      ['ousli', 'ous', pos], ['ization', 'ize', pos], ['ation', 'ate', pos], ['ator', 'ate', pos],
      ['alism', 'al', pos], ['iveness', 'ive', pos], ['fulness', 'ful', pos], ['ousness', 'ous', pos],
      ['aliti', 'al', pos], ['iviti', 'ive', pos], ['biliti', 'ble', pos], ['fulli', 'ful', pos],
      ['logi', 'log', () => pos(w.slice(0, -3))],
    ]);
  }
  const step3 = (w) => applyRules(w, [
    ['icate', 'ic', pos], ['ative', '', pos], ['alize', 'al', pos], ['iciti', 'ic', pos],
    ['ical', 'ic', pos], ['ful', '', pos], ['ness', '', pos],
  ]);
  const gt1 = (s) => measure(s) > 1;
  const step4 = (w) => applyRules(w, [
    ['al', '', gt1], ['ance', '', gt1], ['ence', '', gt1], ['er', '', gt1], ['ic', '', gt1], ['able', '', gt1],
    ['ible', '', gt1], ['ant', '', gt1], ['ement', '', gt1], ['ment', '', gt1], ['ent', '', gt1],
    ['ion', '', (s) => measure(s) > 1 && 'st'.includes(s[s.length - 1] || '#')],
    ['ou', '', gt1], ['ism', '', gt1], ['ate', '', gt1], ['iti', '', gt1], ['ous', '', gt1], ['ive', '', gt1], ['ize', '', gt1],
  ]);
  function step5a(w) {
    if (w.endsWith('e')) {
      const stem = cut(w, 'e');
      if (measure(stem) > 1) return stem;
      if (measure(stem) === 1 && !endsCVC(stem)) return stem;
    }
    return w;
  }
  const step5b = (w) => applyRules(w, [['ll', 'l', () => measure(w.slice(0, -1)) > 1]]);

  function stem(word) {
    const w = word.toLowerCase();
    if (POOL[w]) return POOL[w];
    if (w.length <= 2) return w;
    return step5b(step5a(step4(step3(step2(step1c(step1b(step1a(w))))))));
  }

  // ---------- model ----------
  function createModel(m) {
    const stop = new Set(m.stopwords);
    const n = Object.keys(m.vocabulary).length;
    // Precompute per-class constants of the Gaussian log-likelihood.
    const consts = m.classes.map((_, k) => {
      let c = m.class_log_prior[k];
      for (let j = 0; j < n; j++) c -= 0.5 * Math.log(2 * Math.PI * m.var[k][j]);
      return c;
    });
    function tokens(text) {
      return String(text).replace(/[^a-zA-Z]/g, ' ').toLowerCase().split(/\s+/).filter((w) => w && !stop.has(w));
    }
    function analyse(text) {
      const counts = new Map();
      const used = [];
      for (const t of tokens(text)) {
        const s = stem(t);
        const j = m.vocabulary[s];
        if (j !== undefined) { counts.set(j, (counts.get(j) || 0) + 1); used.push(s); }
      }
      const scores = m.classes.map((_, k) => {
        let ll = consts[k];
        const th = m.theta[k], v = m.var[k];
        for (let j = 0; j < n; j++) {
          const x = counts.get(j) || 0;
          const d = x - th[j];
          ll -= (d * d) / (2 * v[j]);
        }
        return ll;
      });
      const best = scores[1] > scores[0] ? 1 : 0;
      const mx = Math.max(...scores);
      const ex = scores.map((s) => Math.exp(s - mx));
      const sum = ex.reduce((a, b) => a + b, 0);
      return { label: m.classes[best], probPositive: ex[1] / sum, known: used };
    }
    return { analyse, stem, tokens };
  }

  const api = { stem, createModel };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.SentimentModel = api;
})(this);
