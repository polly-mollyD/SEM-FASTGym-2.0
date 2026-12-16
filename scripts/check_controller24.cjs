// Standalone functional smoke test for the dashboard. No npm dependencies.
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const root=process.argv[2]||'outputs/controller_24_20261216';
const html=fs.readFileSync(path.join(root,'index.html'),'utf8');
for(const [,link] of html.matchAll(/href="([^"]+)"/g))assert(fs.existsSync(path.join(root,link)),link);
class Element {
  value=''; options=[]; clientWidth=710;
  setAttribute(){}
  replaceChildren(...opts){this.options=opts;this.value=opts[0].value}
}
class Option {constructor(text,value){this.value=value;this.text=text}}
const dom=Object.fromEntries(Array.from(html.matchAll(/\bid="([^"]+)"/g),m=>[m[1],new Element()]));
for(const [,id,options] of html.matchAll(/<select id="(\w+)">([\s\S]*?)<\/select>/g)){
 const opts=Array.from(options.matchAll(/value="(\w+)"/g),m=>new Option(m[1],m[1]));
 if(opts.length)dom[id].replaceChildren(...opts)
}
dom.data.textContent=html.split('type="application/json">')[1].split('</script>')[0];
new Function('document','Option','window',html.split('<script>')[1].split('</script>')[0])({getElementById:id=>dom[id]},Option,{addEventListener(){}});
let count=0;
function test(ids){
 if(!ids.length){
  assert.equal(dom.results.innerHTML.match(/<tr>/g).length,5);
  assert.doesNotMatch(dom.results.innerHTML,/NaN|undefined|Infinity/);
  if(!dom.lines.hidden)assert.equal(dom.plot.innerHTML.match(/<polyline/g).length,5);
  count++;
  return
 }
 const e=dom[ids[0]];
 for(const opt of e.options){
  if(opt.disabled)continue;
  e.value=opt.value;e.onchange();test(ids.slice(1))
 }
}
test(['mode','protocol','sample','scope','measure']);
assert(count>400);
console.log(count,'views checked');
