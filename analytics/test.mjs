import fs from 'node:fs';
import vm from 'node:vm';
import assert from 'node:assert/strict';
const html = fs.readFileSync(new URL('index.html',import.meta.url),'utf8');
const js=html.split('<script>')[1].split('</script>')[0];
const fields={period:7,device:'',species:'ทุกชนิด',cut:65,users:1000,hits:100,batch:50,base:40000,limit:100000,plan:'Premium',region:'JP',net:'API ล่ม',flag:'เปิด'};
const elements=Object.fromEntries(Object.entries(fields).map(([k,value])=>[k,{value}]));
const document={getElementById:id=>elements[id]??={children:Array(10).fill({offsetTop:0})}};
vm.runInNewContext(js+`
assert.equal(names.length,11);
assert.equal(overview(data).paid,15);
for(let p of [1,7])for(let d of ['','Android','Web']){
 el('period').value=p;el('device').value=d;
 for(let j=0;j<names.length;j++){
  el('body').innerHTML='';render(j);
  assert.ok(el('body').innerHTML.length>0);
  assert.doesNotMatch(el('body').innerHTML,/NaN|undefined|Infinity/);
 }
 for(let x of group())openSession(x.id,x.n);
 if(d==='Web')assert.equal(overview(group()).gross,0)
}
quota();assert.match(el('forecast').innerHTML,/2,?000/);
simulate();assert.match(el('body').innerHTML,/ข้อมูลไม่พร้อม/);
undoLab();assert.equal(historyLab.length,1);
for(const sp of ['ปลา','หมึก','ทุกชนิด'])for(const t of [10,65,90]){
 el('species').value=sp;el('cut').value=t;evaluateCatch();
 assert.doesNotMatch(el('comparison').innerHTML,/NaN|undefined|Infinity/);
}
`,{assert,clearInterval,document});
console.log('OK: 11 views, 6 filter combinations, session endpoints, quota, scenarios and catch metrics');
