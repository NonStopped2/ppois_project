// Only accept the worker's closed Unicode notation. Never evaluate external TeX.
'use strict';
const fs = require('node:fs');
const {mathjax} = require('mathjax-full/js/mathjax.js');
const {TeX} = require('mathjax-full/js/input/tex.js');
const {SVG} = require('mathjax-full/js/output/svg.js');
const {liteAdaptor} = require('mathjax-full/js/adaptors/liteAdaptor.js');
const {RegisterHTMLHandler} = require('mathjax-full/js/handlers/html.js');
const svgpath = require('svgpath');

function tex(input) {
    if (!input || input.length > 240)
        throw Error('unsupported formula');
    const parts = input.split(/ (или|при|и) /u);
    if (parts.length > 1)
        return parts.map((p,i)=>i%2 ? '\\quad\\text{'+p+'}\\quad ' : tex(p)).join('');
    if (/[^a-zA-Z0-9αβγδΔπθελσ∞̂₀-₉₋₊ᵢₙₘₖₓᵧ⁻⁺⁽⁾⁰¹²³⁴⁵⁶⁷⁸⁹ⁱⁿᵐᵏˣʸ%…().,;|=±×·+−≤≥<>≈≠/⟦⟧∕]/u.test(input))
        throw Error('unsupported formula');
    const commands = {α:'alpha', β:'beta', γ:'gamma', δ:'delta', Δ:'Delta', π:'pi',
        θ:'theta', ε:'epsilon', λ:'lambda', σ:'sigma', '∞':'infty', '±':'pm', '×':'times',
        '·':'cdot', '≤':'leq', '≥':'geq', '≈':'approx', '≠':'neq'};
    let value = input.replace(/([a-zA-Z])̂/gu,'\\hat{$1}').replace(/−/g,'-')
        .replace(/(\d),(?=\d)/g,'$1{,}').replace(/[αβγδΔπθελσ∞±×·≤≥≈≠]/gu, c=>'\\'+commands[c]+' ');
    const sub = '₀₁₂₃₄₅₆₇₈₉₋₊ᵢₙₘₖₓᵧ';
    const exponents = {'ⁱ':'i','ⁿ':'n','ᵐ':'m','ᵏ':'k','ˣ':'x','ʸ':'y'};
    value = value.replace(/([ₓᵧ])̂/gu, (_, x) => '_{\\hat{' + (x === 'ₓ' ? 'x' : 'y') + '}}')
        .replace(/[₀-₉₋₊ᵢₙₘₖₓᵧ]+/gu, s =>
        '_{' + Array.from(s, x => '0123456789-+inmkxy'[sub.indexOf(x)]).join('') + '}')
        .replace(/[ⁱⁿᵐᵏˣʸ⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺⁽⁾]+/gu, s => {
            if (/^⁻?[⁰¹²³⁴⁵⁶⁷⁸⁹]{1,3}[⁻⁺](?:[⁰¹²³⁴⁵⁶⁷⁸⁹]{1,3}|⁽⁻[⁰¹²³⁴⁵⁶⁷⁸⁹]{1,3}⁾)$/u.test(s))
                return '^{' + Array.from(s, c => '0123456789-+()'['⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺⁽⁾'.indexOf(c)]).join('') + '}';
            if (!/^(?:[ⁱⁿᵐᵏˣʸ]?⁻)?(?:[⁰¹²³⁴⁵⁶⁷⁸⁹]+|[ⁱⁿᵐᵏˣʸ])$/u.test(s))
                throw Error('invalid exponent');
            return '^{' + Array.from(s, x => exponents[x] ?? (x === '⁻' ? '-' : '⁰¹²³⁴⁵⁶⁷⁸⁹'.indexOf(x))).join('') + '}';
        })
        .replace(/%/gu, '\\%').replace(/…/gu, '\\ldots ');
    value = value.replace(/⟦([^⟦⟧∕]+)∕([^⟦⟧∕]+)⟧/gu,'\\frac{$1}{$2}');
    if (/[⟦⟧∕̂₋⁻]/u.test(value)) throw Error('invalid structure');
    return value;
}

function render(input) {
    const source = tex(input);
    const dom = liteAdaptor();
    RegisterHTMLHandler(dom);
    const doc = mathjax.document('', {
        InputJax:new TeX({packages:['base'], formatError:(_,err)=>{throw err;}}),
        OutputJax:new SVG({fontCache:'none'})
    });
    const svg = dom.firstChild(doc.convert(source, {display:true}));
    const output = [];
    function visit(node, parent) {
        const get = k=>dom.getAttribute(node,k);
        const kind = dom.kind(node);
        const transform = [parent,get('transform')].filter(Boolean).join(' ');
        if (kind==='g' || kind==='svg') {
            if (get('data-mml-node')==='merror') throw Error('invalid math');
            for (const child of dom.childNodes(node)) visit(child,transform);
            return;
        }
        let d;
        if (kind==='path') d=get('d');
        else if (kind==='rect') d='M'+Number(get('x')||0)+' '+Number(get('y')||0)+
            'h'+Number(get('width'))+'v'+Number(get('height'))+'h-'+Number(get('width'))+'Z';
        else throw Error('unsupported geometry: '+kind);
        const path=svgpath(d).abs().unshort().unarc().transform(transform);
        if (path.err) throw Error(path.err);
        path.iterate(([op,...coords],_,x,y)=>{
            if (op==='H') {op='L'; coords.push(y);}
            if (op==='V') {op='L'; coords.unshift(x);}
            if (op==='Q') {
                const [a,b,u,v]=coords;
                coords=[(x+2*a)/3,(y+2*b)/3,(u+2*a)/3,(v+2*b)/3,u,v];
                op='C';
            }
            if (!['M','L','C','Z'].includes(op)) throw Error(op);
            output.push(op,...coords.map(n=>Math.round(n*10)/10));
        });
        output.push('F');
    }
    visit(svg,'');
    const data=output.join(' ');
    if (data.length>524288) throw Error('too large');
    return data;
}

if (require.main===module) process.stdout.write(render(fs.readFileSync(0,'utf8')));
module.exports={tex,render};
