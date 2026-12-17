// Модель ИИ «АнтиФрод-ассистента» в браузере.
// Обучена в Python (scikit-learn: TF-IDF + логистическая регрессия), веса — в model.json.
function charGrams(text) {
  const out = [];
  for (const w0 of text.split(/\s+/).filter(Boolean)) {
    const w = ' ' + w0 + ' ', L = [...w].length, chars = [...w];
    for (let n = 3; n <= 5; n++) {
      let off = 0;
      out.push(chars.slice(off, off + n).join(''));
      while (off + n < L) { off++; out.push(chars.slice(off, off + n).join('')); }
      if (off === 0) break;
    }
  }
  return out;
}
function wordGrams(text) {
  const toks = (text.match(/[\p{L}\p{N}_]+/gu) || []).filter(t => t.length >= 2);
  const out = [...toks];
  for (let i = 0; i + 1 < toks.length; i++) out.push(toks[i] + ' ' + toks[i + 1]);
  return out;
}
function part(grams, table) {
  const tf = new Map();
  for (const g of grams) if (table[g]) tf.set(g, (tf.get(g) || 0) + 1);
  let norm = 0, dot = 0;
  for (const [g, c] of tf) { const v = (1 + Math.log(c)) * table[g][0]; norm += v * v; dot += v * table[g][1]; }
  return norm ? dot / Math.sqrt(norm) : 0;
}
function fraudProbability(model, text) {
  const t = text.toLowerCase();
  const z = model.intercept + part(charGrams(t), model.char_wb) + part(wordGrams(t), model.word);
  return 1 / (1 + Math.exp(-z));
}
if (typeof module !== 'undefined') module.exports = { fraudProbability };
