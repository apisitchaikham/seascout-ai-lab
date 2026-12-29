import fs from 'node:fs';
import vm from 'node:vm';
import assert from 'node:assert/strict';
const html = fs.readFileSync(new URL('index.html',import.meta.url),'utf8');
const js=html.split('<script>')[1].split('</script>')[0];
const fields={period:7,device:'',species:'ทุกชนิด',cut:65,users:1000,hits:100,batch:50,base:40000,limit:100000,plan:'Premium',region:'JP',net:'API ล่ม',flag:'เปิด'};
const elements=Object.fromEntries(Object.entries(fields).map(([k,value])=>[k,{value}]));
const document={getElementById:id=>elements[id]??={children:Array(10).fill({offsetTop:0})}};
vm.runInNewContext(js+`
const sandbox=rewardLab(),[first,second,third]=sandbox.people;
assert.equal(sandbox.redeem(' sea2027 ',first,0),'สำเร็จ');
assert.equal(sandbox.redeem('SEA2027',first,0),'รับแล้ว');
assert.equal(sandbox.redeem('SEA2027',second,0),'สำเร็จ');
assert.equal(sandbox.redeem('SEA2027',third,0),'สิทธิ์เต็ม');
assert.equal(sandbox.redeem('',third,0),'ไม่พบหรือไม่มีสิทธิ์');
const promo=sandbox.create({title:'Promo',body:'hello',kind:'mail',target:'Free',country:'TH',start:100,end:200,unit:'days',limit:1,amount:3});
assert.ok(!sandbox.inbox(first,99).includes(promo));
assert.ok(sandbox.inbox(first,100).includes(promo));
assert.ok(!sandbox.inbox(second,100).includes(promo));
assert.ok(!sandbox.inbox(third,100).includes(promo));
assert.equal(sandbox.claim(promo,first,200),'หมดอายุ');
promo.enabled=false;
assert.equal(sandbox.claim(promo,first,105),'ปิดแล้ว');
promo.enabled=true;
assert.equal(sandbox.claim(promo,first,105),'สำเร็จ');
assert.equal(sandbox.claim(promo,first,106),'รับแล้ว');
assert.equal(sandbox.ledger.length,3);
assert.equal(names.length,14);
prompts.forEach((q,i)=>assert.equal(classify(q),i));
assert.equal(classify('ทำไมวันนี้คนไม่เติมเงิน'),0);
assert.equal(classify('คุยอะไรดี'),-1);
assert.equal(classify('แก้โค้ดราคา'),-1);
assert.equal(classify('กดปุ่มสแกนไม่ติด'),1);
assert.equal(classify('วันนี้ขายได้กี่บาท'),2);
assert.equal(classify('สรุปวันนี้'),5);
assert.equal(aggregate(data).pending,5);
assert.ok(!JSON.stringify(aggregate(data)).includes('"id"'));
assert.ok(!card('<img onerror=alert(1)>',-1,data,'test').includes('<img'));
for(let i=0;i<6;i++)assert.doesNotMatch(analyze(i,aggregate(data)).join(' '),/NaN|undefined|Infinity/);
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
console.log('OK: 14 views, 6 filter combinations, session endpoints, quota, scenarios and catch metrics');
