// Optional headless smoke test for the offline page. No browser or node packages needed.
const fs = require('node:fs');
const assert = require('node:assert/strict');
const path = require('node:path');
const root = process.argv[2];
const html = fs.readFileSync(path.join(root,'index.html'),'utf8');
for (const [,link] of html.matchAll(/href="([^"]+)"/g)) assert(fs.existsSync(path.join(root,link)),link);
const ctx = new Proxy({}, {get:()=>()=>{}});
class Element {
  constructor(){this.style={};this.children=[];this.classList={toggle(){}}}
  append(...nodes){this.children.push(...nodes)}
  replaceChildren(...nodes){this.children=nodes;this.value=nodes[0]?.value}
  setAttribute(){}
  getContext(){return ctx}
  getBoundingClientRect(){return {width:1160,height:1160,left:0,top:0}}
  get content(){return [this.textContent,...this.children.map(n=>n.content)].join(' ')}
}
class Option extends Element {
  constructor(s,v){super();this.textContent=s;this.value=String(v)}
}
const els=Object.fromEntries(Array.from(html.matchAll(/\bid="([^"]+)"/g),m=>[m[1],new Element()]));
const document={getElementById:id=>els[id],createElement:()=>new Element()};
els.dataset.textContent=html.split('id="dataset">')[1].split('</script>')[0];
for (const [,id,v] of html.matchAll(/<select id="(\w+)"><option value="(\w+)">/g)) els[id].value=v;
const script=html.split('<script>')[1].split('</script>')[0];
new Function('document','Option',script)(document,Option);
assert.equal(els.tabs.children.length,7);
assert.equal(els.tbody.children.length,5);
let n=0, clicked=0;
for(const block of Object.keys(JSON.parse(els.dataset.textContent).blocks)){
  [els.protocol.value,els.model.value,els.arm.value]=block.split('/');
  for(const a of 'ZXY'){
    els.axis.value=a;
    for(const [i,t] of els.tabs.children.entries()){
      if(i===4&&n>11) continue;
      t.onclick();
      for(const choice of [0,4,5].includes(i)?els.kind.children:[null]){
        if(choice){els.kind.value=choice.value;els.kind.onchange()}
        n++;
        if(i===4) els.matrix.onclick({clientX:223,clientY:864});
        else{
          const count=[choice?.value==='short'?5:choice?.value==='main'?20:37,66,36,65,0,5,3][i];
          assert.equal(els.tbody.children.length,count);
          els.thead.children[0].children[1].children[0].onclick();
          for(const row of els.tbody.children){
            row.onclick();clicked++;
            assert.doesNotMatch(els.detail.content,/undefined|NaN|Infinity/);
            assert.doesNotMatch(row.content,/undefined|NaN|Infinity|—/);
          }
        }
        assert(els.detail.children.length>0);
      }
    }
  }
}
assert.equal(n,732);
console.log('Verified',n,'views and',clicked,'detail rows');
