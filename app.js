'use strict';
const $ = s => document.querySelector(s);
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
let videos=[], scene='all', dataset='all', limit=12, previews=!reduced, observer;
$('#authors').innerHTML=SITE.authors.map(([n,a])=>`<span>${esc(n)}<sup>${a}</sup></span>`).join('');
$('#affiliations').innerHTML=SITE.affiliations.map((a,i)=>`<span><sup>${i+1}</sup>${esc(a)}</span>`).join('');
$('#menu').onclick=()=>{const open=$('#navlinks').classList.toggle('open');$('#menu').setAttribute('aria-expanded',open);};
$('#navlinks').addEventListener('click',()=>{$('#navlinks').classList.remove('open');$('#menu').setAttribute('aria-expanded','false');});
// The narrated introduction starts only on a viewer's explicit request.
const intro = $('#intro-player');
const introButton = $('.intro-play');
introButton.onclick = () => {
  introButton.hidden = true;
  intro.controls = true;
  intro.play().catch(() => intro.focus());
};
intro.addEventListener('ended', () => {
  intro.load();
  intro.controls = false;
  introButton.hidden = false;
});
intro.controls = false;
introButton.hidden = false;
const methodSources = new Map(SITE.results.map(r => [r.name, r.source]));
function speed(hardware='5090'){
 const max=Math.max(...SITE.speed.map(r=>r[hardware]));
 $('#speed-chart').innerHTML=SITE.speed.map(r=>`<div class="speed-row ${r.ours?'ours':''}"><div class="speed-label"><div class="speed-method">${esc(r.name)}<span class="method-source">${esc(methodSources.get(r.method || r.name))}</span></div><small>${r.gpu}${hardware==='5090'?` · P99 ${r.p99.toFixed(2)} ms`:''}</small></div><div class="bar-track" role="img" aria-label="${r.name}: ${r[hardware]} frames per second"><div class="bar-fill" style="--bar:${100*r[hardware]/max}%"></div></div><div class="speed-number">${r[hardware].toFixed(2)}<small>FPS</small></div></div>`).join('');
}
function results(metric='auc'){
 const i=metric==='auc'?0:1,max=SITE.datasets.map((_,j)=>Math.max(...SITE.results.map(r=>r.values[j]?.[i]??-1)));
 $('#results-table').innerHTML=`<caption class="sr-only">Full-dataset ${metric==='auc'?'AUC':'precision'} in percent, from the supplied paper.</caption><thead><tr><th scope="col">Method</th><th class="method-source" scope="col">Source</th>${SITE.datasets.map(d=>`<th scope="col">${d}</th>`).join('')}</tr></thead><tbody>${SITE.results.map(r=>`<tr><th scope="row">${esc(r.name)}</th><td class="method-source">${esc(r.source)}</td>${r.values.map((v,j)=>`<td class="${v&&v[i]===max[j]?'best':''}">${v?v[i].toFixed(2):'—'}</td>`).join('')}</tr>`).join('')}</tbody>`;
}
function segments(attr, fn){document.querySelectorAll(`[${attr}]`).forEach(b=>b.onclick=()=>{document.querySelectorAll(`[${attr}]`).forEach(x=>{x.classList.toggle('active',x===b);x.setAttribute('aria-pressed',x===b);});fn(b.getAttribute(attr));});}
segments('data-hardware',speed);segments('data-metric',results);speed();results();
function media(v, cls=''){return `<video class="${cls}" data-src="${v.video}" poster="${v.poster}" muted loop playsinline preload="none" aria-label="Tracking prediction: ${esc(v.title)}"></video>`;}
function watchPreviews(){
 observer?.disconnect();
 observer=new IntersectionObserver(entries=>{entries.forEach(e=>{const v=e.target;if(e.isIntersecting && previews && !document.hidden && !document.querySelector('dialog[open]')){if(!v.src)v.src=v.dataset.src;v.play().catch(()=>{});}else v.pause();});},{threshold:.25,rootMargin:'20px'});
 document.querySelectorAll('video[data-src]').forEach(v=>observer.observe(v));
 $('#autoplay-toggle').textContent=previews?'Pause previews':'Play previews';$('#autoplay-toggle').setAttribute('aria-pressed',previews);
 document.dispatchEvent(new Event('previews-updated'));
}
function renderGallery(){
 const filtered=videos.filter(v=>(scene==='all'?v.scene!=='Limitations':v.scene===scene)&&(dataset==='all'||v.dataset===dataset));
 const visible=filtered.slice(0,limit);
 $('#video-count').textContent=`${filtered.length} examples${scene==='all'?' across scenes':' · '+scene}`;
 $('#video-grid').innerHTML=visible.map(v=>`<article class="video-card"><button class="video-thumb" data-open="${v.id}" aria-label="Watch ${esc(v.title)}">${media(v)}<span class="tag">${v.dataset}</span><span class="play-badge" aria-hidden="true">▶</span></button><h3>${esc(v.title)}</h3><p>“${esc(v.language)}”</p><div class="card-meta"><span>${v.scene}</span><span class="quality">${v.sequenceAUC?`Sequence AUC ${(v.sequenceAUC*100).toFixed(2)}%`:v.meanIoU?`Mean IoU ${(v.meanIoU*100).toFixed(1)}%`:v.timing?`${v.timing.stream_fps.toFixed(1)} stream FPS`:'Language-only demo'}</span></div></article>`).join('');
 $('#show-more').hidden=filtered.length<=limit;watchPreviews();
}
function openVideo(id){
 const v=videos.find(v=>v.id===id);if(!v)return;
 document.querySelectorAll('video').forEach(v=>v.pause());
 const c=v.credit;
 $('#modal-body').innerHTML=`<video class="modal-video" src="${v.video}" poster="${v.poster}" controls autoplay muted loop playsinline></video><div class="modal-heading"><h2>${esc(v.title)}</h2><span>${v.dataset} · ${v.scene}</span></div><p class="modal-prompt">“${esc(v.language)}”</p><div class="modal-detail"><div><p>${esc(v.note)}</p>${v.sequenceAUC?`<p class="modal-stat">Full-sequence AUC: ${(v.sequenceAUC*100).toFixed(2)}% · ${v.totalSequenceFrames} frames</p>`:''}${v.clipMeanIoU?`<p class="modal-stat">Clip mean IoU: ${v.clipMeanIoU.toFixed(3)}<br>Shown frames: ${v.firstFrame}–${v.lastFrame}</p>`:v.meanIoU?`<p class="modal-stat">Whole-sequence mean IoU: ${(v.meanIoU*100).toFixed(2)}%<br>Shown frames: ${v.firstFrame}–${v.lastFrame}</p>`:''}${v.recovery?`<p class="modal-stat">Handover at frame ${v.recovery.frame}: same-frame IoU ${(v.recovery.before*100).toFixed(1)}% → ${(v.recovery.after*100).toFixed(1)}%.</p>`:''}</div><div>${v.timing?`<p><strong>Recorded timing, RTX 5090</strong><br>${v.frames} frames · ${v.timing.video_duration_seconds.toFixed(2)} s of video<br>${v.timing.total_processing_seconds.toFixed(2)} s processing, including initialization and final waiting<br>${v.timing.stream_fps.toFixed(2)} stream FPS (excludes initialization and final waiting)</p>`:''}<p>${esc(c.author)} · ${esc(c.license)}${c.source?`<br><a href="${esc(c.source)}" target="_blank" rel="noopener">Original video & attribution</a>`:''}${c.license_url?` · <a href="${esc(c.license_url)}" target="_blank" rel="noopener">License</a>`:''}</p>${v.sourceSequence?`<p>Sequence: ${esc(v.sourceSequence)}</p>`:''}</div></div>`;
 $('#video-modal').showModal();
}
document.addEventListener('click',e=>{const b=e.target.closest('[data-open]');if(b)openVideo(b.dataset.open);});
document.querySelectorAll('dialog').forEach(d=>{d.querySelector('.close-modal').onclick=()=>d.close();d.addEventListener('click',e=>{if(e.target===d){const r=d.getBoundingClientRect();if(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom)d.close();}});d.addEventListener('close',()=>{d.querySelectorAll('video').forEach(v=>v.pause());watchPreviews();});});
$('#show-more').onclick=()=>{limit+=12;renderGallery();};
$('#autoplay-toggle').onclick=()=>{previews=!previews;watchPreviews();};
$('#dataset-filter').onchange=e=>{dataset=e.target.value;limit=12;renderGallery();};
document.addEventListener('visibilitychange',()=>{if(document.hidden)document.querySelectorAll('video').forEach(v=>v.pause());else watchPreviews();});
fetch('assets/data/videos.json').then(r=>{if(!r.ok)throw Error(r.status);return r.json();}).then(data=>{
 videos=data;
 const featured=videos.filter(v=>v.featuredHero);
 function showClips(group) {
   const grid=$('#featured-grid');
   if (grid.dataset.group===group) return;
   grid.querySelectorAll('video').forEach(video=>video.pause());
   grid.dataset.group=group;
   grid.innerHTML=featured.filter(v=>v.showcaseGroup===group).map(v=>`
   <article class="featured-card">
     <div class="featured-heading"><span>${esc(v.heroTag)}</span><span class="featured-dataset">${esc(v.dataset)}</span></div>
     <button class="featured-video" data-open="${v.id}" aria-label="Watch ${esc(v.title)}">
       ${media(v)}
       <span class="featured-play" aria-hidden="true">▶</span>
     </button>
     <div class="featured-text">
       <p class="featured-prompt">“${esc(v.language)}”</p>
       <div class="featured-score">
         <span>Frames <b>${v.firstFrame.toLocaleString('en-US')}–${v.lastFrame.toLocaleString('en-US')}</b></span>
         <span>Clip mean IoU <strong>${v.clipMeanIoU.toFixed(3)}</strong></span>
       </div>
     </div>
   </article>`).join('');
 }
 showClips('complex');
 segments('data-challenge',group=>{
   showClips(group);
   watchPreviews();
 });
 const order=['juggling','puppies','surfer'];
 if($('#hero-films')) $('#hero-films').innerHTML=order.map(id=>{const v=videos.find(x=>x.id===id);return `<button class="hero-film" data-open="${id}" aria-label="Watch ${esc(v.title)}">${media(v)}<small>LANGUAGE → TRACKING</small><span>${esc(v.title)}</span></button>`;}).join('');
 const scenes=['all',...new Set(videos.map(v=>v.scene))];
 $('#scene-filters').innerHTML=scenes.map(s=>`<button data-scene="${esc(s)}" class="${s==='all'?'active':''}" aria-pressed="${s==='all'}">${s==='all'?'All scenes':s}</button>`).join('');
 $('#scene-filters').onclick=e=>{const b=e.target.closest('[data-scene]');if(!b)return;scene=b.dataset.scene;limit=12;$('#scene-filters').querySelectorAll('button').forEach(x=>{x.classList.toggle('active',x===b);x.setAttribute('aria-pressed',x===b);});renderGallery();};
 $('#dataset-filter').innerHTML+=[...new Set(videos.map(v=>v.dataset))].map(s=>`<option value="${s}">${s}</option>`).join('');
 renderGallery();
}).catch(e=>{$('#video-grid').innerHTML='<p class="error">Videos could not be loaded. Serve this folder over HTTP (see README) and reload.</p>';console.error(e);});

// Section navigation and keyboard-accessible ablation tabs.
const sectionLinks=[...document.querySelectorAll('#navlinks a')];
const sectionObserver=new IntersectionObserver(entries=>{
 const visible=entries.filter(e=>e.isIntersecting).sort((a,b)=>a.boundingClientRect.top-b.boundingClientRect.top);
 if(visible.length){const id='#'+visible[0].target.id;sectionLinks.forEach(a=>{a.classList.toggle('current',a.hash===id);if(a.hash===id)a.setAttribute('aria-current','location');else a.removeAttribute('aria-current');});}
},{rootMargin:'-10% 0px -65% 0px'});
document.querySelectorAll('main section[id]').forEach(s=>sectionObserver.observe(s));
const ablationButtons=[...document.querySelectorAll('[data-ablation]')];
function activateAblation(b){ablationButtons.forEach(x=>{const active=x===b;x.setAttribute('aria-selected',active);x.tabIndex=active?0:-1;document.getElementById(x.getAttribute('aria-controls')).hidden=!active;});}
ablationButtons.forEach((b,i)=>{b.onclick=()=>activateAblation(b);b.onkeydown=e=>{if(['ArrowRight','ArrowLeft','Home','End'].includes(e.key)){e.preventDefault();const n=e.key==='Home'?0:e.key==='End'?ablationButtons.length-1:(i+(e.key==='ArrowRight'?1:-1)+ablationButtons.length)%ablationButtons.length;activateAblation(ablationButtons[n]);ablationButtons[n].focus();}};});
