const VIEWS = { overview:viewOverview, atlas:renderAtlas, attention:viewAttention, moe:viewMoE, vision:viewVision, quant:viewQuant, compare:viewCompare, deploy:viewDeploy };
function setView(name){
  state.view = name;
  [...document.querySelectorAll(".tab")].forEach(t=> t.classList.toggle("on", t.dataset.k===name));
  if(name==="atlas"){ renderAtlas(); return; }
  const v=$("#view"); v.innerHTML=""; v.appendChild(VIEWS[name]());
  window.scrollTo({top:0,behavior:"instant"});
}
function boot(){
  $("#tagline").textContent = Z.tagline;
  const b=$("#badges");
  [["601B","total"],["26.6B","active"],["1M","ctx"],["92+3","layers"],["352/8","experts"]].forEach(([v,l])=>{
    b.appendChild(el("span","badge","<b>"+v+"</b> "+l));
  });
  const tabs=$("#tabs");
  Object.keys(Z.nav).forEach(k=>{
    const t=el("div","tab",Z.nav[k]); t.dataset.k=k; t.onclick=()=>setView(k); tabs.appendChild(t);
  });
  setView("atlas");
  document.addEventListener("keydown", e=>{
    if(state.view!=="atlas") return;
    if(e.target.tagName==="INPUT") return;
    if(e.key==="ArrowDown"||e.key==="j"){ state.layer=Math.min(A.layers.length-1,state.layer+1); state.op=null; renderAtlas(); }
    if(e.key==="ArrowUp"||e.key==="k"){ state.layer=Math.max(0,state.layer-1); state.op=null; renderAtlas(); }
  });
}
window.__atlas = { state, setView, A, opsFor, tensorsFor, buildTopo, groupOf };
window.__edgePath = edgePath;
window.__nodeBox = nodeBox;
boot();
})();



