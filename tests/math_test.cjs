'use strict';
const assert = require('node:assert/strict');
const {tex,render} = require('../tools/math/render.cjs');

assert.equal(tex('a₁₂+b²≤2'), String.raw`a_{12}+b^{2}\leq 2`);
assert.equal(tex('10⁻³=0,001'), '10^{-3}=0{,}001');
assert.equal(tex('10ⁱ⁻ⁿ'), '10^{i-n}');
assert.equal(tex('δₓ̂'), '\\delta _{\\hat{x}}');
assert.throws(()=>tex('10⁻'));
assert.throws(()=>tex('10⁻⁻²'));
assert.equal(tex('3,14×5=15,7'), String.raw`3{,}14\times 5=15{,}7`);
assert.equal(tex('δ(x̂)=⟦Δ(x̂)∕|x̂|⟧'), String.raw`\delta (\hat{x})=\frac{\Delta (\hat{x})}{|\hat{x}|}`);
for (const value of ['a₁+b²≤2','δ(x̂)=⟦Δ(x̂)∕|x̂|⟧','⟦r²+s²∕r−s⟧≥2']) {
    const paths = render(value);
    assert.match(paths,/^M [MLCZF0-9. \-]+ F$/);
}
for (const invalid of ['a\nb', '\\input{test}', '⟦a∕⟧', '⟦a∕b∕c⟧', 'a'.repeat(241)])
    assert.throws(()=>render(invalid));
assert.equal(tex('2⁻⁴⁺²'), '2^{-4+2}');
assert.equal(tex('3⁴⁻⁽⁻⁵⁾'), '3^{4-(-5)}');
assert.throws(()=>tex('2⁴⁻⁽⁻⁵'));
