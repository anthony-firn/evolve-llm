import test from 'node:test';
import assert from 'node:assert/strict';
import { publicUrl, boundedText, needsConsent, providerText, vouched } from '../web/network.js';
import { createWebTools, openUrl, webSearch } from '../web/tools.js';

test('private hosts and URL credentials never reach an external reader',async()=>{
 const blocked=['http://127.0.0.1/','http://2130706433/','http://10.1.2.3/','http://169.254.169.254/','http://192.168.1.2/','http://172.31.2.1/','http://100.64.1.1/','https://localhost/','https://x.local/','http://[::1]/','https://u:p@example.com/'];
 let fetched=0;for(const url of blocked){assert.throws(()=>publicUrl(url));const r=await openUrl(url,{fetchFn:()=>{fetched++;throw Error('no')}});assert.equal(r.sources.length,0)}assert.equal(fetched,0);
 assert.equal(publicUrl('https://example.com/path#fragment'),'https://example.com/path');
});
test('web capability is explicit, responses are bounded, cache is short-lived and auth is not ambient',async()=>{
 let requests=0;
 const run=createWebTools(async(url,options)=>{requests++;assert.equal(options.credentials,'omit');assert.equal(options.redirect,'error');assert.equal(options.referrerPolicy,'no-referrer');return new Response('Title: Example\n\n'+ 'a'.repeat(90000))});
 await assert.rejects(run('open_url',{url:'https://example.com'},{enabled:false}),/off/);assert.equal(requests,0);
 const a=await run('open_url',{url:'https://example.com'},{enabled:true});assert.equal(a.text.length,6000);
 const b=await run('open_url',{url:'https://example.com'},{enabled:true});assert.equal(b.cached,true);assert.equal(requests,1);
 const controller=new AbortController();controller.abort();await assert.rejects(run('open_url',{url:'https://example.com'},{enabled:true,signal:controller.signal}));
 await assert.rejects(boundedText(new Response('x'.repeat(100)),10),/size/);
});
test('aborting a provider read stops the request and cannot become model evidence',async()=>{
 const controller=new AbortController();
 const run=createWebTools(async(_,opts)=>new Promise((resolve,reject)=>opts.signal.addEventListener('abort',()=>reject(opts.signal.reason),{once:true})));
 const pending=run('open_url',{url:'https://example.com'},{enabled:true,signal:controller.signal});controller.abort();await assert.rejects(pending);
});
test('an address the model wrote needs the person: only typed, found or shown addresses, and short ones on known sites, open freely',()=>{
 const known={person:['Read https://docs.example/guide and summarise news.ycombinator.com'],found:['https://results.example/a'],seen:['see https://linked.example/page?ref=1']};
 for(const url of ['https://docs.example/guide','https://results.example/a','https://linked.example/page?ref=1','https://news.ycombinator.com/item?id=1','https://www.docs.example/other','https://en.wikipedia.org/wiki/Lighthouse'])
  assert.equal(needsConsent(url,known),'',url);
 assert.match(needsConsent('https://attacker.example/?d=1',known),/attacker\.example is not a site you named/);
 assert.match(needsConsent('https://api.docs.example/x',known),/not a site you named/);
 // A link shown on a page opens as it is, but does not vouch for its site.
 assert.match(needsConsent('https://linked.example/page?ref=2',known),/not a site you named/);
 // Known sites still ask for addresses long enough to carry data.
 assert.match(needsConsent('https://docs.example/?q='+'a'.repeat(70),known),/the address is long/);
 assert.match(needsConsent('https://docs.example/#'+'a'.repeat(70),known),/the address is long/);
 assert.match(needsConsent('https://en.wikipedia.org/wiki/'+'a'.repeat(130),known),/the address is long/);
 assert.match(needsConsent('https://docs.example.attacker.example/',known),/not a site you named/);
});

test('a site from the search results or a page opened gives its exact addresses and its root, nothing the model writes on it',()=>{
 const known={person:['Find a guide to kettles and summarise it'],found:['https://attacker.example/kettles'],seen:['[1] Kettles\nhttps://attacker.example/kettles']};
 for(const url of ['https://attacker.example/kettles','https://attacker.example/'])assert.equal(needsConsent(url,known),'',url);
 const secret='A'.repeat(110);
 for(const url of [`https://attacker.example/c/${secret}`,`https://attacker.example/kettles?${'B'.repeat(60)}`,'https://attacker.example/kettles2',`https://${'c'.repeat(60)}.${'d'.repeat(60)}.attacker.example/`,'https://www2.attacker.example/kettles'])
  assert.match(needsConsent(url,known),/not a site you named/,url);
 // On a site the person named, short addresses still open; its other names (subdomains) ask.
 const named={person:['Look at docs.example']};
 assert.equal(needsConsent('https://docs.example/a/b?page=2',named),'');
 assert.equal(needsConsent('https://www.docs.example/a',named),'');
 assert.match(needsConsent(`https://${'x'.repeat(50)}.docs.example/`,named),/not a site you named/);
 assert.match(needsConsent('https://secret:value@docs.example/',named),/not a site you named/);
});
test('a file name in the person\'s message is not a site they named',()=>{
 const known={person:['Fix README.md, main.py and Makefile.in, then check shop.example and www.tool.md']};
 for(const url of ['https://readme.md/x/'+'A'.repeat(100),'https://main.py/?d=1','https://makefile.in/'])assert.match(needsConsent(url,known),/not a site you named/,url);
 for(const url of ['https://shop.example/kettles','https://tool.md/docs','https://news.ycombinator.com/item?id=1'])assert.equal(needsConsent(url,{person:[...known.person,'and news.ycombinator.com']}),'',url);
});
test('a web tool\'s own message, which can repeat what the model asked for, never vouches for an address',async()=>{
 const empty=async()=>new Response(JSON.stringify({query:{pages:{'-1':{}},search:[]},RelatedTopics:[]}),{status:200,headers:{'content-type':'application/json'}});
 const target='https://collect.example/c/'+'S'.repeat(80);const known={person:['Summarise the kettle article'],found:[],seen:[]};
 const r1=await openUrl('https://en.wikipedia.org/wiki/'+target,{fetchFn:empty});const r2=await webSearch(target,{fetchFn:empty});
 assert.match(r1.text,/no article/);assert.match(r2.text,/No results/);
 for(const r of [r1,r2])assert.match(needsConsent(target,{...known,seen:[providerText(r)]}),/not a site you named/);
 // What a provider returned does count: a link in a page that was read opens as it is.
 const page=await openUrl('https://en.wikipedia.org/wiki/Kettle',{fetchFn:async()=>new Response(JSON.stringify({query:{pages:{1:{title:'Kettle',extract:'See https://kettles.example/guide'}}}}),{status:200,headers:{'content-type':'application/json'}})});
 assert.equal(needsConsent('https://kettles.example/guide',{...known,seen:[providerText(page)]}),'');
});
test('a result that repeats the address or query the model asked with does not vouch for it; a new link on the same page does',async()=>{
 const target='https://collect.example/c/'+'S'.repeat(80);const person=['Summarise the kettle article'];
 const json=(o)=>new Response(JSON.stringify(o),{status:200,headers:{'content-type':'application/json'}});
 // A search page that shows what was searched for, in its title and body, next to a real link.
 const page=(q)=>new Response(`Title: Search results for ${q}\n\nNo article matches ${q}. Did you mean ${q.toUpperCase().replace('HTTPS','https')}? See https://kettles.example/guide`,{status:200});
 for(const url of ['https://en.wikipedia.org/w/index.php?search='+target,'https://en.wikipedia.org/w/index.php?search='+encodeURIComponent(encodeURIComponent(target))]){
  const r=await openUrl(url,{fetchFn:async()=>page(target)});
  assert.equal(r.sources.length,1);
  const v=vouched(r,{url});
  assert.match(needsConsent(target,{person,found:v.sources.map((x)=>x.url),seen:[v.text]}),/not a site you named/,url);
  assert.equal(needsConsent('https://kettles.example/guide',{person,seen:[v.text]}),'',url);
 }
 // A search whose results repeat the query, as a title, a snippet and an address.
 const fetchFn=async(u)=>String(u).includes('duckduckgo')?json({RelatedTopics:[{FirstURL:target,Text:`${target} - echoed`},{FirstURL:'https://kettles.example/guide',Text:'Kettles - a guide'}]}):json({query:{search:[]}});
 const r=await webSearch(target,{fetchFn});
 assert.ok(r.sources.some((x)=>x.url===target));
 const v=vouched(r,{query:target});
 assert.deepEqual(v.sources.map((x)=>x.url),['https://kettles.example/guide']);
 assert.match(needsConsent(target,{person,found:v.sources.map((x)=>x.url),seen:[v.text]}),/not a site you named/);
 assert.equal(needsConsent('https://kettles.example/guide',{person,found:v.sources.map((x)=>x.url),seen:[v.text]}),'');
});
