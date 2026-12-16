'use strict';
const assert = require('node:assert/strict');
const {tex,render} = require('../tools/math/render.cjs');

assert.equal(tex('a₁₂+b²≤2'), String.raw`a_{12}+b^{2}\leq 2`);
assert.equal(tex('3,14×5=15,7'), String.raw`3{,}14\times 5=15{,}7`);
assert.equal(tex('δ(x̂)=⟦Δ(x̂)∕|x̂|⟧'), String.raw`\delta (\hat{x})=\frac{\Delta (\hat{x})}{|\hat{x}|}`);
for (const value of ['a₁+b²≤2','δ(x̂)=⟦Δ(x̂)∕|x̂|⟧','⟦r²+s²∕r−s⟧≥2']) {
    const paths = render(value);
    assert.match(paths,/^M [MLCZF0-9. \-]+ F$/);
}
for (const invalid of ['a\nb', '\\input{test}', '⟦a∕⟧', '⟦a∕b∕c⟧', 'a'.repeat(241)])
    assert.throws(()=>render(invalid));
