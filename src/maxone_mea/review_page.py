"""Offline waveform review interface. No external fonts, scripts or network calls."""

from __future__ import annotations

import html
import json
import re


def render_page(units, title, fingerprint, storage_key, recordings):
    def encode(value):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace(
            "<", "\\u003c"
        )

    fields = {
        "TITLE": html.escape(title),
        "UNITS": encode(units),
        "RECORDINGS": encode(recordings),
        "KEY": encode(storage_key),
        "FINGERPRINT": encode(fingerprint),
    }
    return re.sub(r"@@([A-Z]+)@@", lambda m: fields[m[1]], _PAGE + _PLOTS + _REVIEW)


_PAGE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>AxonFlow · @@TITLE@@</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f6f9;color:#162d43;font:14px/1.55 system-ui,"Noto Sans CJK SC","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1760px;margin:auto;padding:18px clamp(12px,2.3vw,42px) 70px}button,input,select{font:inherit;border:1px solid #c7d3df;border-radius:7px;background:white;color:inherit;padding:7px 10px;min-width:0}
button,summary,select{cursor:pointer}button{font-weight:600}button:hover:not(:disabled){filter:brightness(.96);border-color:#2b6381}button:disabled{opacity:.52;cursor:default}
:focus-visible{outline:3px solid #62aef5;outline-offset:2px}
.flex,.title,.toolbar,.filters,.head,.actions,.row{display:flex;align-items:center;flex-wrap:wrap;gap:9px}
.title,.row,.head{justify-content:space-between}.title{margin-bottom:13px}
.brand{display:flex;align-items:center;gap:9px;font-weight:750;color:#046f70;letter-spacing:.7px;font-size:15px}
.brand svg{width:33px;height:33px;border-radius:9px;background:#0c7174}
h1{margin:0 4px 0 6px;font-size:22px;letter-spacing:.4px;color:#142d46}small,.sub{color:#53697f;font-size:12px}
kbd,.mono,.num{font:12px ui-monospace,"DejaVu Sans Mono",monospace}kbd{color:inherit;padding:1px 5px;border-radius:4px;border:1px solid #b9ccdb}
.hints{font-size:12px;color:#415a70;line-height:2.2}.hints kbd{background:#fff}
.bar{position:sticky;top:0;z-index:5;background:#fff;border:1px solid #d7e1ea;border-radius:12px;padding:13px 16px 12px;box-shadow:0 2px 6px #192c4209}
.toolbar{gap:10px}.stats{flex:1;min-width:252px;margin-right:10px}.stats .row{gap:4px}
#track{margin-top:7px;height:6px;background:#e5ebf2;display:flex;border-radius:4px;overflow:hidden}
#pos{background:#0a806f}#neg{background:#bd534c}.ok{color:#067362}.bad{color:#b53535}
#reviewer{width:145px}.primary{color:white;background:#145bb9;border-color:#145bb9}#nextPending{background:#fff5df;color:#844508;border-color:#edce99}
#pendingStatus{color:#8e4414;font-weight:600;line-height:1.7}#pendingStatus:not(:empty){margin-top:7px}
#saveIssue{color:#ac321e;font-weight:600}
.filters{margin:15px 0 9px;gap:6px}.filters button{font-size:13px;padding:5px 13px;border-radius:20px}
.filters button.active{color:white;background:#163752;border-color:#163752}.filters .n{margin-left:6px;opacity:.8}
#searchBox{flex:1;min-width:185px;max-width:380px}.controls{font-size:13px;gap:7px}.controls select{max-width:100%}
#rec{max-width:min(100%,350px)}.push{margin-left:auto}
details summary{font-weight:600}#guide{padding:8px 0;font-size:13px;color:#48627b}#guide p{margin:6px 0}
#guide .counts{word-break:break-word}.section{margin:13px 0 11px;padding-top:10px;border-top:1px solid #d5e0e9;font-size:13px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,365px),1fr));gap:14px;align-items:start;scroll-margin-top:175px}
.grid.comparing{grid-template-columns:repeat(2,minmax(0,1fr));max-width:1300px;margin:auto}
@media(max-width:780px){.grid.comparing{grid-template-columns:1fr;scroll-margin-top:130px}}
.card{border:1.5px solid #c3d0de;border-radius:13px;background:white;padding:14px;box-shadow:0 1px 3px #173a5608;min-width:0;scroll-margin:135px;overflow-wrap:anywhere}
.card.focused{outline:3px solid #eda845;outline-offset:1px}.card.pass{border-color:#159782;background:#fcfffd}.card.delete{border-color:#c24b51;background:#fff8f7}
.head{gap:5px}.head strong{font-size:16px}.num{font-size:14px;font-weight:bold;color:#1360aa;margin-right:9px}
.state,.chip{font-size:12px;font-weight:630;padding:2px 7px;border-radius:5px;background:#eaf0f6;color:#3c546b}
.pass .state,.strict{background:#d9f4eb;color:#11634e}.delete .state{background:#fee7e4;color:#9c2d30}
.lenient{background:#e4efff;color:#25518b}.chip.alert{color:#894314;background:#fff0d8}.chip.warn{background:#ffe5df;color:#a02d20}
.chips{gap:5px;margin:7px 0}.ident{font-size:12px;color:#486278;margin-top:2px}.notice{font-size:12px;color:#944114;margin:4px 0}
.evidence{background:#f2f6fa;border-radius:6px;padding:6px 9px;font-size:12px;margin:8px 0;color:#314d67}
.qc-plot{margin:9px 0;background:white;padding:6px 7px;border:1px solid #d8e4ef;border-radius:6px}.qc-plot span{display:inline-block}.qc-plot b{display:block;color:#1f3952}
.evidence summary{color:#235586}.evidence p{margin:7px 0 4px}
.chart{display:block;width:100%;height:auto;background:white;border-radius:5px}
.chart text{font:10px system-ui,"Noto Sans CJK SC",sans-serif;fill:#51667c}.chart text.bold{fill:#14559b;font-weight:650}
.chart text.hot{fill:#a63d27}.chart text.zero{fill:#405b78}
.kpis{display:grid;grid-template-columns:repeat(4,1fr);font-size:11px;color:#50657c;border-top:1px solid #e5ebf2;padding-top:7px;margin:6px 0}
.kpis strong{display:block;font-size:14px;color:#213b54}.kpis span+span{border-left:1px solid #e4eaf1;padding-left:10px}
.note-input{font-size:13px;padding:6px 9px;width:100%;background:#fbfcff}
.actions{gap:7px;margin-top:9px}.actions button{flex:1;color:white;border:0;padding:7px 8px;font-weight:650}.actions .keep{background:#087563}.actions .drop{background:#ae393e}
.actions .reset{flex:none;color:#47617a;background:#eaf0f5}.actions kbd{margin-left:5px;font-size:11px;border-color:#ffffff77}
.actions button[aria-pressed=true]{box-shadow:inset 0 0 0 2px #142f42}.empty{text-align:center;padding:28px;grid-column:1/-1;color:#566d83}
footer{color:#617486;font-size:12px;margin-top:20px;overflow-wrap:anywhere}
@media(max-width:810px){.bar{position:static}.toolbar{gap:7px}.stats{flex-basis:100%;margin:0 0 5px}#reviewer{width:132px}.push{margin-left:0}.card{scroll-margin:12px}.filters button{padding:5px 9px}.card{padding:12px}h1{font-size:19px}main{padding-top:12px}.hints{display:none}.controls>*{flex:auto}}
@media(prefers-reduced-motion:reduce){*{scroll-behavior:auto}}
</style>
</head>
<body><main>
<div class="title">
 <div class="brand"><svg viewBox="0 0 32 32" aria-hidden="true"><path d="M3 17H9L12 7L16 26L20 11L23 17H29" fill="none" stroke="#fff" stroke-width="2" stroke-linejoin="round"/></svg>AxonFlow<h1>单元波形审核</h1></div>
 <div class="hints"><kbd>J</kbd> <kbd>K</kbd> 切换　<kbd>R</kbd> 保留　<kbd>E</kbd> 排除　<kbd>P</kbd> 下一待审　<kbd>U</kbd> 撤销</div>
</div>
<div class="bar">
 <div class="toolbar">
  <div class="stats"><div class="row"><b id="progress"></b><span>待审 <b id="pending"></b>　<span class="ok">保留 <b id="kept"></b></span>　<span class="bad">排除 <b id="nmark"></b></span></span></div>
   <div id="track"><div id="pos"></div><div id="neg"></div></div></div>
  <label>审核人 <input id="reviewer" placeholder="必填，请输入姓名" autocomplete="off"></label>
  <button id="undo" disabled>撤销</button>
  <button id="nextPending" aria-keyshortcuts="P">下一待审 · P</button>
  <button id="csv" class="primary">导出审核 CSV</button>
 </div>
 <div id="pendingStatus" role="status" aria-live="polite"></div>
 <div id="saveIssue" role="alert"></div>
</div>
<div id="context" class="notice"></div>
<div class="filters" id="filters" role="group" aria-label="筛选单元"></div>
<div class="controls flex">
 <select id="rec" aria-label="记录"></select><select id="tier" aria-label="质量分级"></select>
 <input type="search" id="searchBox" aria-label="搜索" placeholder="编号、单元、通道、电极或备注">
 <select id="sortSelect" aria-label="排序">
 <option value="default">审核编号顺序</option><option value="snr">信噪比从高到低</option>
 <option value="isi">短间隔比例从低到高</option><option value="n">脉冲数从多到少</option></select>
 <select id="view" aria-label="波形显示"><option value="full">完整波形</option><option value="base">放大基线与尾部</option></select>
 <button class="push" id="clearFilters">重置筛选</button>
</div>
<div class="section row"><b id="scope"></b><span class="sub"><span id="saveState"></span>　页面指纹 <span class="mono" id="fp"></span></span></div>
<details id="guide"><summary>审核说明与记录清单　·　点击卡片聚焦，逐个选择保留或排除，全部完成后导出</summary>
<p>R 保留，E 排除，J / K 或方向键切换，P 在全部记录中查找漏审，U 撤销上一步。筛选和排序不会改变编号或导出范围。未审核的单元保持待审。保留决定沿用自动质量分级。标为多单元或噪声的簇不会因人工保留而升级。</p>
<p>短间隔比例按有效时间段内相邻脉冲的间隔计算，小于 2 ms 的比例超过 2% 或原质量表的 ISI 违规比超过 0.5 时显示提示。两者定义不同。诊断图不跨越掩码。缺失值用 — 表示。Kilosort 标签、形态警告和重复提示仅供人工复核。</p>
<p>严格级、宽松级和增强指标均为统计筛选。主图按模板峰峰值选通道，SNR 沿用分级所用通道。片段对照只取落在共同有效时段内的完整样本，数量可少于主图。短记录的事件门槛按有效时长折算，仅作提示。</p>
<p>时间重合筛查以当前事件的最近邻为准，先在至多 4096 次事件中搜索延迟，再用全量有效事件复核所选邻簇。两方向的分母不同。平移参照采用 ±5、10、20、30、40、50 ms，不能直接判定重复或用于显著性检验。</p>
<p class="counts" id="coverage"></p>
<p>草稿按页面指纹存储在当前浏览器。请将下载的 manual_waveform_review.csv 交给分析人员，保留原文件名或浏览器自动添加的序号。</p>
<button id="clear">清除此页草稿</button>
</details>
<div id="grid" class="grid"></div>
<footer>AxonFlow · 离线审核　<span id="footer"></span></footer>
</main><script>
"use strict";
const UNITS = @@UNITS@@;
const RECORDINGS = @@RECORDINGS@@;
const FINGERPRINT = @@FINGERPRINT@@;
const STORAGE_KEY = @@KEY@@;
"""

_PLOTS = r"""
const $=id=>document.getElementById(id);
const esc=v=>String(v??"").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const fmt=(v,n=2)=>Number.isFinite(v)?v.toFixed(n):"—";
const amp=u=>u.amp==="uV"?"µV":u.amp==="adc_counts"?"ADC":"a.u.";
const frac=u=>u.ev?.intervals?u.ev.short/u.ev.intervals:null;
const pct=u=>frac(u)==null?"—":fmt(100*frac(u))+"%";
const isiAlert=u=>frac(u)>.02||u.isi_alert||u.isi>.5;
const mua=u=>String(u.ev?.ks).toLowerCase()==="mua";
const txt=(x,y,s,anchor="start",cl="")=>'<text x="'+x+'" y="'+y+'" text-anchor="'+anchor+'" class="'+cl+'">'+esc(s)+'</text>';
const svg=(h,body,label)=>'<svg role="img" aria-label="'+esc(label)+'" class="chart" viewBox="0 0 340 '+h+'">'+body+'</svg>';
const line=(x,y,X,Y,stroke="#c5d2e1",dash="")=>'<line x1="'+x+'" x2="'+X+'" y1="'+y+'" y2="'+Y+'" stroke="'+stroke+'" stroke-dasharray="'+dash+'"/>';
const rect=(x,y,w,h,color)=>'<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" fill="'+color+'"/>';
const circle=(x,y,r,c)=>'<circle cx="'+x+'" cy="'+y+'" r="'+r+'" fill="'+c+'"/>';
const curve=(v,x,y)=>v.map((a,i)=>x(i).toFixed(2)+','+y(a).toFixed(2)).join(' ');
function waveform(u){
 const zoom=$("view").value==="base", unit=amp(u), t0=u.t[0],t1=u.t.at(-1);
 const bounds=[...u.lo,...u.hi,...u.m], top=Math.max(0,...bounds), bottom=Math.min(0,...bounds);
 const span=Math.max(top-bottom,.01), cap=zoom&&u.base>0?u.base:null;
 const hi=cap??top+.07*span,lo=cap?-cap:bottom-.07*span;
 const x=i=>49+282*(u.t[i]-t0)/(t1-t0||1), y=v=>23+88*(hi-Math.min(hi,Math.max(lo,v)))/(hi-lo);
 const mid=49-282*t0/(t1-t0||1), pp=Math.max(...u.m)-Math.min(...u.m);
 let body=txt(3,12,zoom?"基线放大 · 超界截平":"平均波形 · "+(u.band||[10,90]).map(v=>+v.toFixed(1)).join("–")+"% 区间")+
   txt(336,12,"峰峰值 "+fmt(pp,1)+" "+unit,"end","bold");
 body+=rect(49,23,282,88,"#f8fbff")+line(49,23,49,111);
 if(mid>=49&&mid<=331)body+=line(mid,23,mid,111,"#b0c0d3","3 3")+txt(mid,125,"0","middle");
 const band=curve(u.hi,x,y)+" "+curve([...u.lo].reverse(),i=>x(u.lo.length-1-i),y);
 body+='<polygon points="'+band+'" fill="#c5dffc" opacity=".78"/>'+line(49,y(0),331,y(0),"#738da6","4 3")+
 '<polyline points="'+curve(u.m,x,y)+'" fill="none" stroke="#1863c3" stroke-width="1.75" stroke-linejoin="round"/>';
 if(y(0)>33&&y(0)<101)body+=txt(43,y(0)+3,"0","end","zero");
 body+=txt(43,29,fmt(hi,1),"end")+txt(43,111,fmt(lo,1),"end")+txt(3,67,unit)+
   txt(49,125,fmt(t0,2))+txt(331,125,fmt(t1,2)+" ms","end");
 return svg(130,body,"主通道平均波形与分位区间");
}
function isiChart(u){
 const ev=u.ev||{};
 if(!ev.isi||!ev.intervals)return '<p class="sub">'+(ev.mask_unavailable?'无法核对掩码，暂不显示时间统计':'有效相邻间隔不足')+'</p>';
 const peak=Math.max(...ev.isi,1),step=282/50;
 let b=txt(3,13,"ISI · 0.5 ms 分箱")+txt(336,13,"< 2 ms  "+pct(u)+"  ("+ev.short+"/"+ev.intervals+")","end",isiAlert(u)?"hot":"bold");
 b+=rect(49,20,step*4,37,"#fff0e6")+line(49,57,331,57)+line(49+4*step,20,49+4*step,57,"#d65736","3 2");
 ev.isi.forEach((n,i)=>{const h=36*n/peak;b+=rect(49+i*step,57-h,step-.8,h,i<4?"#d5583f":"#607c99")});
 b+=txt(43,28,Math.max(...ev.isi),"end")+txt(43,57,"0","end")+txt(49,70,"0")+txt(49+4*step,70,"2","middle","hot")+
   txt(49+20*step,70,"10","middle")+txt(49+40*step,70,"20","middle")+txt(331,70,"25 ms","end");
 return svg(74,b,"脉冲间隔直方图，红色为小于 2 毫秒");
}
function bars(v,label,lag=false){
 const top=Math.max(0,...v.filter(Number.isFinite));
 if(!v.some(Number.isFinite))return '<p>缺少数据</p>';
 const step=284/v.length;
 let b=txt(6,13,label)+txt(333,13,"最大 "+(Number.isInteger(top)?top:fmt(top)),"end");
 b+=line(48,65,332,65);
 v.forEach((n,i)=>{
  const x=48+i*step, h=42*n/(top||1);
  if(n==null)b+=txt(x+step/2,55,"—","middle");
  else b+=rect(x,65-h,step*(lag ? .89 : .82),h,lag&&Math.abs(i-50)<=4?"#d77a36":"#4f7d9f");
 });
 b+=txt(48,79,lag?"−25":"1")+txt(190,79,lag?"0":"时间分箱","middle")+txt(331,79,lag?"25 ms":"10","end");
 return svg(84,b,label);
}
function spatial(u){
 const v=u.ev?.spatial;
 if(!v?.length)return '<p>空间模板不可用</p>';
 const scale=Math.max(.01,...v.flatMap(r=>r[3].map(Math.abs)));
 const loc=u.fp?.length?u.fp:v.map(r=>[r[1],r[2],Math.max(...r[3].map(Math.abs))/scale]);
 const xs=loc.map(a=>a[0]),ys=loc.map(a=>a[1]),cx=(Math.min(...xs)+Math.max(...xs))/2,cy=(Math.min(...ys)+Math.max(...ys))/2;
 const z=82/Math.max(1,Math.max(...xs)-Math.min(...xs),Math.max(...ys)-Math.min(...ys));
 let b=txt(4,12,"空间分布 · µm")+txt(128,12,"通道")+txt(335,12,"共用幅度轴 ±"+fmt(scale,1)+" "+amp(u),"end");
 b+=rect(3,23,112,111,"#f3f7fb");
 loc.forEach(([x,y,r],i)=>{b+=circle(59+(x-cx)*z,78+(y-cy)*z,2+4*r,i===0?"#d85438":"#6097cd")});
 v.forEach(([id,x,y,w],i)=>{
   const center=30+i*24;
   b+=txt(129,center+4,id,"start",i?"":"hot")+line(164,center,333,center);
   b+='<polyline points="'+curve(w,j=>164+169*j/Math.max(1,w.length-1),a=>center-11*a/scale)+'" fill="none" stroke="'+(i?"#316897":"#d85438")+'" stroke-width="1.4"/>';
 });
 b+=txt(3,150,"主电极 ("+v[0][1]+", "+v[0][2]+")");
 return svg(170,b,"空间分布和主通道及相邻通道模板");
}
function pca(e){
 const pts=e.pc.flat(), limits=i=>[Math.min(...pts.map(p=>p[i])),Math.max(...pts.map(p=>p[i]))];
 const [a,b]=limits(0),[c,d]=limits(1);
 let body=txt(5,13,"PC2")+txt(335,13,"蓝 · 当前单元    橙 · 单元 "+e.peer,"end");
 body+=line(27,21,27,141)+line(27,141,330,141)+txt(332,154,"PC1","end");
 e.pc.forEach((group,k)=>group.forEach(([x,y])=>{body+=circle(33+290*(x-a)/(b-a||1),135-109*(y-c)/(d-c||1),2.4,k?"#db7629bd":"#1d68bfba")}));
 return svg(157,body,"共享通道波形的联合主成分");
}
function reasonText(reason){
 const names={
  empty_or_nonfinite_template:"模板为空或含非有限值",trough_at_template_edge:"波谷位于模板边界",
  no_post_trough_peak:"波谷后未检出峰",post_trough_peak_at_template_edge:"波谷后的峰位于模板边界",
  no_negative_trough:"未见负向波谷",no_positive_repolarization_peak:"未见正向复极峰",
  nonpositive_trough_to_peak:"谷峰间隔非正",half_width_crossing_missing:"未检出半高交点",
  nonfinite_peak_to_trough_ratio:"峰谷比无效",invalid_half_width:"半宽无效",
  invalid_normalized_repolarization_slope:"归一化复极斜率无效"
 };
 return String(reason||"").split(";").map(code=>names[code]||code).join("，");
}
function overlay(u,title,series,single=[],marks=[]){
 const shown=series.filter(([y])=>Array.isArray(y)&&y.length===u.t.length);
 if(!shown.length)return "";
 const vals=[0,...shown.flatMap(([y])=>y),...single.flat(),...marks.map(m=>m[1])], top=Math.max(...vals),bot=Math.min(...vals);
 const pad=Math.max(.01,(top-bot)*.08),t0=u.t[0],t1=u.t.at(-1);
 const x=i=>48+282*(u.t[i]-t0)/(t1-t0||1), y=v=>12+78*(top+pad-v)/(top-bot+2*pad);
 let body=line(48,y(0),330,y(0))+line(48-282*t0/(t1-t0||1),12,48-282*t0/(t1-t0||1),90,"#a8bbd0","3 3");
 const trace=(a,c,b,o)=>'<polyline fill="none" stroke="'+c+'" stroke-width="'+b+'" stroke-opacity="'+o+'" stroke-linejoin="round" points="'+curve(a,x,y)+'"/>';
 for(const a of single)body+=trace(a,"#8396ac",.85,.48);
 for(const [a,c] of shown)body+=trace(a,c,1.65,.94);
 for(const [sample,v] of marks)body+=circle(48+282*sample/(u.t.length-1),y(v),2.8,"#be4b19");
 body+=txt(44,19,fmt(top+pad,1),"end")+txt(44,91,fmt(bot-pad,1),"end")+txt(4,53,amp(u));
 body+=txt(48,105,fmt(t0,2))+txt(330,105,fmt(t1,2)+" ms","end");
 return '<div class="qc-plot"><b>'+esc(title)+'</b>'+svg(110,body,title)+shown.map(([,c,name])=>'<span style="color:'+c+'">━ '+esc(name)+'</span>').join('　')+'</div>';
}
const rpText={unavailable:"去重窗口未知",insufficient:"不应期证据不足",not_supported:"不应期未达目标",supported:"不应期达到模型目标"};
function signedEvidence(u){
 const {signed:a,halves:h,rp:r}=u.ev;
 let s="";
 if(a?.asymmetry!=null){
  const marks=a.landmarks.map((x,i)=>[x,[a.pre,-a.depth,a.post][i]]);
  s+=overlay(u,"原极性模板 · 前峰、负谷、后峰",[[a.trace,"#185fae","按开头 "+a.base_n+" 点均值校正基线"]],[],marks);
  s+='<p>前峰 '+fmt(a.pre)+'　负谷 '+fmt(-a.depth)+'　后峰 '+fmt(a.post)+' '+amp(u)+'。负峰半宽 '+fmt(a.half_width_ms,3)+' ms，负谷至后峰 '+fmt(a.recovery_ms,3)+' ms。</p>';
  s+='<p>不对称度 '+fmt(a.asymmetry,3)+'，按（后峰 − 前峰）/（后峰 + 前峰）计算。橙点为 10 倍插值估计。弱峰易受基线影响，峰序本身不能认定或排除 SUA。</p>';
 }else if(a){
  const why={edge_peak:"峰位在窗口边缘",unresolved_trough:"负谷不完整或与基线重叠",missing_positive_peak:"采样点未见两个高于基线的正峰",peak_in_baseline:"前峰位于基线估计区间",missing_crossing:"半高交点不完整",insufficient_baseline:"有效基线不足"};
  s+='<p>原极性不对称度不可用，'+esc(why[a.reason]||"形态证据不足")+'。</p>';
 }
 if(h){
  const [n,m]=h.counts;
  if(h.first){
   s+=overlay(u,"按记录时间等分 · 展示通道均值",[[h.first,"#185fae","前半程 "+n+" 条"],[h.last,"#b54220","后半程 "+m+" 条"]]);
   s+='<p>波形相关系数 '+fmt(h.correlation,3)+'。后半程 / 前半程的均值波形峰峰值比 '+fmt(h.ptp_ratio)+'。未平移或翻转波形。</p>';
  }else s+='<p>前后半程各有 '+n+'、'+m+' 条有效片段，每半程至少需 20 条才能比较。</p>';
 }
 if(r){
  s+='<p><b>'+rpText[r.status]+'</b>。';
  if(r.status==="unavailable")s+='无法从分选记录核对去重参数，未估算上界。';
  else{
   s+='去重窗口 '+fmt(r.dead_ms,3)+' ms。';
   if(r.minimum!=null)s+='有效事件 '+r.n+' 次，即使零违规也至少需要 '+r.minimum+' 次。';
   if(r.best!=null)s+='在 '+r.windows_ms.join(" / ")+' ms 内分别有 '+r.pairs.join(" / ")+' 对。最低污染上界'+(r.upper>1?'超过 100%，无有效约束':'为 '+fmt(100*r.upper,2)+'%')+'（'+r.windows_ms[r.best]+' ms）。';
   s+='泊松模型按窗口数校正，联合置信水平 90%，目标上界 10%。这是模型筛查，不能解释为单神经元概率。';
  }
  s+='</p>';
 }
 return s;
}
function qualityEvidence(u){
 const e=u.ev||{},p=e.timing, blue="#185fae",red="#b54220",green="#00746d";
 if(e.mask_unavailable)return '<p class="notice">有效时段与原质量表不一致，已停用时间重合与片段对照。</p>';
 if(e.snr_channel==null)return '<p class="notice">此记录没有附加质控证据。</p>';
 let s='<p>有效时长 '+fmt(e.valid_s,2)+' s　严格级 '+e.strict_min+' 次对应约 '+fmt(e.floor_hz,3)+' Hz。70 µm 内另有 '+e.neighbors70+' 个有效通道。</p>';
 s+='<p>模板负峰 '+fmt(e.trough_ms,3)+' ms　谷后最高电压 / 谷深（原零线） '+fmt(u.wfok?e.post_ratio:null,2)+'。'+(e.positive_dominant?'正峰占优。':'')+'</p>';
 s+=signedEvidence(u);
 if(e.channel_diff)s+=overlay(u,"展示与分级通道 · 全模板",[[e.main_wave,blue,"展示 "+u.ch+" · "+fmt(e.display_snr)],[e.snr_wave,red,"SNR "+e.snr_channel+" · "+fmt(u.snr)]]);
 if(e.examples){
  s+=overlay(u,"单次片段 · 灰线 "+e.examples.length+" 条",[[e.sample_mean,blue,"有效抽样均值"],[e.median,red,"中位数"]],e.examples);
  s+='<p>完整有效片段 '+e.sampled_n+' 条，均值谷底时刻为负的占 '+fmt(100*e.negative_fraction,1)+'%。峰峰值 P10 / P50 / P90 为 '+e.ptp_quantiles.map(v=>fmt(v,1)).join(' / ')+' '+amp(u)+'。</p>';
 }else s+='<p>没有时间可核对的完整片段。</p>';
 if(p){
  s+='<p class="'+(p.alert?'notice':'')+'"><b>邻簇时间重合 · 单元 '+esc(p.peer)+'，通道 '+esc(p.channel)+'</b><br>对方减当前 '+fmt(p.lag_ms,3)+' ± '+fmt(p.tolerance_ms,3)+' ms。当前 '+p.hits+'/'+p.n+'，反向 '+p.reverse_hits+'/'+p.reverse_n+'，平移参照中位数 '+(p.control==null?'—':fmt(100*p.control,1)+'%')+'。</p>';
  const peer=byKey.get(u.rec+'|'+p.peer);
  if(peer)s+='<button data-compare>同屏对照 #'+peer.no+'</button>';
  else s+='<p>此邻簇未列入本页。</p>';
  s+=overlay(u,"按时间重合分组 · 抽样均值",[[p.hit,red,"重合 "+p.hit_n+" 条"],[p.rest,green,"其余 "+p.rest_n+" 条"]]);
  if(p.hit&&p.rest)s+='<p>两组平均波形的最低点分别为 '+fmt(Math.min(...p.hit),2)+' 和 '+fmt(Math.min(...p.rest),2)+' '+amp(u)+'。</p>';
  if(!p.hit||!p.rest)s+='<p>至少一组缺少可用片段，无法比较两组。</p>';
  s+='<p>重合可能来自同步或信号叠加。此对照按时差选取，和下方按模板相似度选取的对照可不同。</p>';
 }
 s+='<p>筛查了 '+e.screened+' / '+e.neighbors+' 个邻簇'+(e.truncated?'，仅比较最近 32 个':'')+'。'+(!e.screened?'缺少可比邻簇，无法判断重合。':'')+'</p>';
 if(e.native)s+=overlay(u,"数字滤波前后 · 同一批 "+e.native_n+" 条",[[e.native,green,"预备信号"],[e.processed,blue,"审核信号"]])+'<p>预备信号经过采集硬件和通道居中，减去触发前半段的均值。未再次滤波或移动峰位。</p>';
 else s+='<p>缺少可核对的数字滤波前片段或该对照已关闭。</p>';
 return s;
}
function evidence(u){
 const e=u.ev||{};
 let html='<p>隔离距离 '+fmt(u.isolation)+'　L-ratio '+fmt(u.lratio,4)+'　幅度截断 '+fmt(u.cutoff,4)+'</p>';
 html+='<p>ISI 违规比 '+fmt(u.isi,4)+'　出现率 '+fmt(u.pres)+'　聚类用波谷至峰 '+fmt(u.wfok?u.ttp:null,3)+' ms，半宽 '+fmt(u.wfok?u.width:null,3)+' ms。聚类可校正极性。</p>';
 html+='<p>波形样本 '+u.nw+'　空间展宽 '+fmt(u.spread,1)+' µm　足迹通道 '+(u.fp_ch??'—')+'</p>';
 if(!u.wfok)html+='<p class="notice">形态指标不可用　'+esc(reasonText(u.reason))+'</p>';
 if(u.dup_partners)html+='<p class="notice">重复候选关联单元 '+esc(u.dup_partners)+'</p>';
 if(u.unchecked)html+='<p>重复检查中有 '+u.unchecked+' 对证据不足。</p>';
 html+=qualityEvidence(u)+spatial(u);
 if(e.hz){
  html+='<p>0 至 '+e.duration+' s，10 个等长时段。发放率按有效时长折算，振幅仅使用已提取的波形。</p>'+bars(e.hz,"有效发放率 · Hz");
  if(e.ptp)html+=bars(e.ptp,"峰峰值中位数 · "+amp(u));
 }
 if(e.acg&&e.intervals)html+='<p>相关图按 0.5 ms 分箱，橙色标示 ±2 ms。自相关已去除自身配对。</p>'+bars(e.acg,"自相关 ACG · 配对数",true);
 if(e.peer!=null){
  html+='<p>对照单元 '+esc(e.peer)+'　模板相似度 '+fmt(e.sim,3)+'　共同有效时长 '+fmt(e.overlap,2)+' s。来自重复检查中共享电极且模板最相似的邻簇，可含未入选单元。</p>';
  if(e.ccg)html+=bars(e.ccg,"互相关 CCG · 对照减当前",true);
  if(e.pc)html+='<p>联合 PCA　共享通道 '+esc(e.shared.join("、"))+'，每组 '+e.pc[0].length+' 条示例波形。</p>'+pca(e);
  else html+='<p>共同有效波形不足或存在掩码，未绘制联合 PCA。</p>';
  if(e.agreement!=null)html+='<p>5 近邻同簇率 '+fmt(100*e.agreement,1)+'%。在同一批波形的前 6 个主成分内计算，仅描述这一对簇的分离程度。图中展示前两个主成分。</p>';
  else if(e.signed)html+='<p>邻簇分离证据不足，需要共同有效的特征和每簇至少 20 条波形。</p>';
 }else html+='<p>没有可比较的局部簇，未绘制互相关和联合 PCA。</p>';
 return html;
}
"""

_REVIEW = r"""
const grid=$("grid"),byKey=new Map(UNITS.map(u=>[u.key,u])),draft=new Map(),cards=new Map(),historyStack=[];
let filter="all",focused=null,visible=[],lastOrder=null,comparison=null;
const decision=key=>draft.get(key).decision;
const message=text=>{$("pendingStatus").textContent=text};
const options=(id,values)=>values.forEach(([value,label])=>$(id).add(new Option(label,value)));
const recs=[...new Set([...Object.keys(RECORDINGS),...UNITS.map(u=>u.rec)])];
const totals=new Map(recs.map(r=>[r,UNITS.filter(u=>u.rec===r).length]));
const tierName=t=>({SUA_strict:"严格候选",SUA_lenient:"宽松候选",multi_unit_or_noise:"多单元或噪声"})[t]||t;
options("rec",[["","全部记录 · "+recs.length],...recs.map(r=>[r,r+" ("+totals.get(r)+")"])]);
options("tier",[["","全部分级"],...[...new Set(UNITS.map(u=>u.tier))].map(t=>[t,tierName(t)])]);
$("fp").textContent=FINGERPRINT;
$("coverage").textContent=recs.map(r=>r+" · "+totals.get(r)+" 个候选").join("　/　");
function save(){
 try{
  localStorage.setItem(STORAGE_KEY,JSON.stringify({fp:FINGERPRINT,reviewer:$("reviewer").value,rows:[...draft]}));
  $("saveState").textContent="草稿已保存至本机";
  $("saveIssue").textContent="";
 }catch{
  $("saveState").textContent="";
  $("saveIssue").textContent="浏览器无法保存草稿。请勿关闭此页，在本次会话内完成并导出。";
 }
}
function load(){
 for(const u of UNITS)draft.set(u.key,{decision:"pending",note:""});
 try{
  const saved=JSON.parse(localStorage.getItem(STORAGE_KEY)||"null");
  if(saved?.fp!==FINGERPRINT||!Array.isArray(saved.rows))return;
  const restored=new Map(saved.rows);
  if(restored.size!==draft.size||saved.rows.length!==draft.size||saved.rows.some(([k,v])=>
   !byKey.has(k)||!["pass","delete","pending"].includes(v?.decision)||typeof v.note!=="string"))throw Error("Invalid draft");
  for(const [key,v] of restored)draft.set(key,v);
  $("reviewer").value=typeof saved.reviewer==="string"?saved.reviewer:"";
  $("saveState").textContent="已恢复本机草稿";
 }catch{$("saveIssue").textContent="本机草稿不可用，已打开空白审核页。"}
}
const shortRecords=UNITS.filter(u=>u.ev?.short_recording);
if(shortRecords.length){
 const e=shortRecords[0].ev;
 $("context").textContent="短记录提示 · "+new Set(shortRecords.map(u=>u.rec)).size+" 份记录。以 #"+shortRecords[0].no+" 为例，"+fmt(e.valid_s,2)+" s 内达到严格级 "+e.strict_min+" 次约需 "+fmt(e.floor_hz,2)+" Hz。统计分级仍需人工复核。";
}
const categories=[
 ["all","全部",()=>true],["pending","待审",u=>decision(u.key)==="pending"],
 ["pass","已保留",u=>decision(u.key)==="pass"],["delete","已排除",u=>decision(u.key)==="delete"],
 ["mua","KS · MUA",mua],["isi","ISI 提示",isiAlert],["invalid","形态异常",u=>!u.wfok],
 ["channels","SNR 通道不同",u=>u.ev?.channel_diff],["timing","邻簇重合",u=>u.ev?.timing?.alert],
 ["leading","前峰较高",u=>u.ev?.signed?.asymmetry<0],["unresolved","前后峰未判定",u=>u.ev?.signed?.reason],
 ["rpLow","不应期证据不足",u=>u.ev?.rp?.status==="insufficient"],["rpFail","不应期未达目标",u=>u.ev?.rp?.status==="not_supported"],
 ["offset","负峰偏移",u=>u.ev?.trough_offset||u.ev?.edge],["limited","低于严格级次数",u=>u.ev?.count_limited],
 ["short","短记录",u=>u.ev?.short_recording],["missing","幅度截断缺失",u=>u.cutoff==null],
 ["duplicates","疑似重复",u=>u.dup],["unchecked","配对未判定",u=>u.unchecked>0],
 ["confidence","增强指标通过",u=>u.confidence==="SUA_high_confidence_sensitivity"]
];
function chip(text,style=""){return '<span class="chip '+style+'">'+esc(text)+'</span>'}
function card(u){
 const el=document.createElement("article");
 el.className="card";el.tabIndex=0;el.dataset.key=u.key;
 el.setAttribute("aria-label","审核编号 "+u.no+"，单元 "+u.uid);
 let tags=chip(tierName(u.tier),u.tier==="SUA_strict"?"strict":u.tier==="SUA_lenient"?"lenient":"");
 if(u.ev?.ks)tags+=chip("KS · "+u.ev.ks,mua(u)?"alert":"");
 const e=u.ev||{}, p=e.timing;
 if(e.channel_diff)tags+=chip("SNR 通道不同","alert");
 if(p?.alert)tags+=chip("重合 "+fmt(100*p.hits/p.n,1)+"% · "+(byKey.has(u.rec+'|'+p.peer)?"#"+byKey.get(u.rec+'|'+p.peer).no:"单元 "+p.peer),"warn");
 if(e.edge||e.trough_offset)tags+=chip("负峰 "+fmt(e.trough_ms,2)+" ms","alert");
 if(e.count_limited)tags+=chip("少于 "+e.strict_min+" 次","alert");
 if(e.mask_unavailable)tags+=chip("时段待核对","warn");
 if(!u.wfok)tags+=chip("形态指标无效","warn");
 if(u.dup)tags+=chip("疑似重复","warn");
 if(u.confidence==="SUA_high_confidence_sensitivity")tags+=chip("增强指标通过","strict");
 if(isiAlert(u))tags+=chip([frac(u)>.02?"短间隔 > 2%":"",u.isi_alert||u.isi>.5?"ISI 违规比 > 0.5":""].filter(Boolean).join(" · "),"alert");
 el.innerHTML='<div class="head"><strong><span class="num">#'+u.no+'</span>单元 '+esc(u.uid)+'</strong><span class="state"></span></div>'+
 '<div class="ident">'+esc(u.rec)+'　通道 '+esc(u.ch)+' · 电极 '+esc(u.electrode??"—")+'</div>'+
 '<div class="flex chips">'+tags+'</div>'+
 (e.channel_diff?'<div class="notice">展示通道 '+esc(u.ch)+' 的 SNR '+fmt(e.display_snr)+'　分级通道 '+esc(e.snr_channel)+' 的 SNR '+fmt(u.snr)+'</div>':'')+
 '<div class="wave">'+waveform(u)+'</div>'+isiChart(u)+
 (e.signed?'<div class="sub">'+(e.signed.asymmetry==null?'前后峰未判定':'原极性不对称度 '+fmt(e.signed.asymmetry,2)+' · '+(e.signed.asymmetry<0?'前峰较高':e.signed.asymmetry>0?'后峰较高':'等高'))+(e.rp?'　'+rpText[e.rp.status]:'')+'</div>':'')+
 '<div class="kpis"><span title="'+esc(u.snr_basis)+'">SNR '+(e.snr_channel!=null?'· '+esc(e.snr_channel):'')+'<strong>'+fmt(u.snr)+'</strong></span>'+
 '<span>发放率 Hz<strong>'+fmt(u.rate)+'</strong></span><span>ISI 违规比<strong>'+fmt(u.isi,3)+'</strong></span>'+
 '<span>脉冲数<strong>'+u.n.toLocaleString("en-US")+'</strong></span></div>'+
 '<details class="evidence"><summary>峰形与稳定性 · 不应期 · 单次波形 · 邻簇与滤波</summary></details>'+
 '<input class="note-input" placeholder="审核备注（可选）" aria-label="备注 #'+u.no+'">'+
 '<div class="actions"><button class="keep" data-act="pass">保留 <kbd>R</kbd></button>'+
 '<button class="drop" data-act="delete">排除 <kbd>E</kbd></button>'+
 '<button class="reset" data-act="pending" title="恢复待审">待审</button></div>';
 const details=el.querySelector("details");
 details.addEventListener("toggle",()=>{
  if(details.open&&!details.dataset.ready){details.insertAdjacentHTML("beforeend",evidence(u));details.dataset.ready="1"}
 });
 const note=el.querySelector(".note-input");
 note.value=draft.get(u.key).note;
 note.addEventListener("input",()=>{draft.get(u.key).note=note.value;save()});
 cards.set(u.key,el);paint(u.key);
 return el;
}
function paint(key){
 const el=cards.get(key),d=decision(key);
 for(const kind of ["pending","pass","delete"])el.classList.toggle(kind,d===kind);
 el.querySelector(".state").textContent=({pending:"待审核",pass:"已保留",delete:"已排除"})[d];
 el.querySelectorAll("[data-act]").forEach(b=>b.setAttribute("aria-pressed",String(b.dataset.act===d)));
}
function select(key,reveal=false){
 if(focused!==null)cards.get(focused)?.classList.remove("focused");
 focused=key??null;
 const el=cards.get(key);
 if(!el)return;
 el.classList.add("focused");
 if(reveal){
  el.focus({preventScroll:true});
  const box=el.getBoundingClientRect();
  if(box.top<115||box.bottom>innerHeight-10)el.scrollIntoView({block:"center"});
 }
}
function counts(){
 const n=UNITS.length,keep=UNITS.filter(u=>decision(u.key)==="pass").length,
  drop=UNITS.filter(u=>decision(u.key)==="delete").length,p=n-keep-drop;
 $("progress").textContent="已审 "+(n-p)+" / "+n;
 $("pending").textContent=p;$("kept").textContent=keep;$("nmark").textContent=drop;
 $("pos").style.width=100*keep/(n||1)+"%";$("neg").style.width=100*drop/(n||1)+"%";
 $("undo").disabled=!historyStack.length;$("nextPending").disabled=!p;
 $("csv").disabled=!n;
 $("nextPending").textContent=p?"下一待审 ("+p+") · P":"全部已审";
 for(const [key,label,pred] of categories){
  const b=$("filter-"+key),n=UNITS.filter(pred).length;
  b.classList.toggle("active",key===filter);b.setAttribute("aria-pressed",String(key===filter));
  b.querySelector(".n").textContent=n;
  b.hidden=!n&&!["pending","pass","delete","all"].includes(key);
 }
 const warn=UNITS.filter(u=>decision(u.key)==="pass"&&u.dup).length;
 const k=UNITS.filter(u=>decision(u.key)==="pass"&&mua(u)).length;
 $("footer").textContent="保留的 KS · MUA "+k+"　保留的疑似重复 "+warn+"　·　"+FINGERPRINT;
}
function render(){
 const q=$("searchBox").value.toLowerCase().trim(),r=$("rec").value,t=$("tier").value;
 const sort=$("sortSelect").value, test=categories.find(c=>c[0]===filter)[2];
 const rank=u=>sort==="snr"?-(u.snr??-Infinity):sort==="isi"?(frac(u)??Infinity):sort==="n"?-u.n:u.no;
 const order=UNITS.slice().sort((a,b)=>rank(a)-rank(b)||a.no-b.no);
 const reorder=lastOrder!==sort;
 lastOrder=sort;
 visible=[];
 for(const u of order){
  const el=cards.get(u.key);
  if(reorder)grid.append(el);
  const text=["#"+u.no,u.uid,u.ch,u.ev?.snr_channel,u.electrode,u.rec,draft.get(u.key).note].join(" ").toLowerCase();
  const show=comparison?comparison.has(u.key):test(u)&&(!r||u.rec===r)&&(!t||u.tier===t)&&(!q||(q.startsWith("#")?"#"+u.no===q:text.includes(q)));
  el.hidden=!show;
  if(show)visible.push(u.key);
 }
 if(!visible.includes(focused))select(null);
 $("nshow").textContent=visible.length;
 grid.classList.toggle("comparing",!!comparison);
 $("clearFilters").textContent=comparison?"退出同屏对照":"重置筛选";
 $("empty").hidden=!!visible.length;
 $("scopeLabel").textContent=(r|| (recs.length===1?recs[0]:"全部记录"))+"　·　";
 counts();
}
function reset(){
 comparison=null;
 $("rec").value="";$("tier").value="";$("searchBox").value="";filter="all";
}
function pending(blocked=false){
 const previous=focused;
 reset();filter="pending";render();
 if(!visible.length){message("全部候选已审核。填写审核人后即可导出。");return}
 const k=visible[blocked?0:(visible.indexOf(previous)+1)%visible.length];
 select(k,true);
 message((blocked?"导出暂停，仍有待审项。":"")+"已显示全部记录的待审项，当前 #"+byKey.get(k).no+"。");
}
function setDecision(key,d){
 const old=decision(key);
 if(d===old)return;
 historyStack.push([key,old]);
 const i=visible.indexOf(key);
 const next=visible.slice(i+1).concat(visible.slice(0,i)).find(k=>decision(k)==="pending");
 draft.get(key).decision=d;paint(key);save();message("");render();
 if(d!=="pending"&&next&&visible.includes(next))select(next,true);
 else if(!visible.includes(key))select(visible[Math.min(i,visible.length-1)],true);
 if(!Number($("pending").textContent)){
  message("全部候选已审核。请确认审核人并导出 CSV。");
 }else if(!visible.some(k=>decision(k)==="pending")){
  message("当前筛选中已无待审单元。按 P 查看其余待审项。");
 }
}
function undo(){
 if(!historyStack.length)return;
 const [key,prior]=historyStack.pop();
 draft.get(key).decision=prior;paint(key);save();reset();render();select(key,true);message("已撤销 #"+byKey.get(key).no+" 的上一步操作。");
}
load();
$("scope").innerHTML='<span id="scopeLabel"></span>显示 <span id="nshow"></span> 个候选';
for(const [key,label] of categories){
 const b=document.createElement("button");b.id="filter-"+key;b.innerHTML=esc(label)+'<span class="n"></span>';
 b.onclick=()=>{comparison=null;filter=key;message("");render()};
 $("filters").append(b);
}
UNITS.forEach(card);
const empty=document.createElement("div");empty.className="empty";empty.id="empty";
empty.textContent=UNITS.length?"没有符合筛选条件的单元。点重置筛选或按 P 查找待审项。":"当前记录没有可审核的候选，已在记录清单中保留。";
grid.after(empty);
grid.addEventListener("click",event=>{
 const el=event.target.closest(".card");if(!el)return;
 select(el.dataset.key);
 if(event.target.closest("[data-compare]")){
  const u=byKey.get(el.dataset.key);
  reset();comparison=new Set([u.key,u.rec+"|"+u.ev.timing.peer]);render();
  for(const key of comparison)cards.get(key).querySelector("details.evidence").open=true;
  grid.scrollIntoView({block:"start"});
  return;
 }
 const btn=event.target.closest("[data-act]");
 if(btn)setDecision(el.dataset.key,btn.dataset.act);
 else if(!event.target.closest("summary,details,input,button"))el.focus({preventScroll:true});
});
grid.addEventListener("focusin",event=>{const e=event.target.closest(".card");if(e)select(e.dataset.key)});
for(const id of ["rec","tier","sortSelect","searchBox"])$(id).addEventListener("input",()=>{comparison=null;message("");render()});
$("view").onchange=()=>{for(const u of UNITS)cards.get(u.key).querySelector(".wave").innerHTML=waveform(u)};
$("reviewer").oninput=save;
$("undo").onclick=undo;
$("clearFilters").onclick=()=>{reset();message("");render()};
$("nextPending").onclick=()=>pending();
$("clear").onclick=()=>{
 if(!confirm("清除本页所有审核决定、姓名和备注？此操作不能撤销。"))return;
 try{localStorage.removeItem(STORAGE_KEY)}catch{}
 historyStack.length=0;
 $("reviewer").value="";
 for(const [key,el] of cards){
  draft.set(key,{decision:"pending",note:""});paint(key);el.querySelector(".note-input").value="";
 }
 reset();render();select(null);save();message("已清除本页草稿。");
};
document.addEventListener("keydown",e=>{
 if(e.ctrlKey||e.metaKey||e.altKey||e.isComposing||e.target.closest("input,textarea,select,[contenteditable]"))return;
 const k=e.key.toLowerCase();
 if(!["p","u","j","k","arrowdown","arrowup","arrowleft","arrowright","r","e"].includes(k))return;
 e.preventDefault();
 if(e.repeat&&["r","e","u"].includes(k))return;
 if(k==="p"){pending();return}
 if(k==="u"){undo();return}
 if(!visible.length)return;
 if(k==="r"||k==="e"){
  if(focused===null){select(visible[0],true);message("已聚焦首项，再按 R 或 E 确认。");return}
  setDecision(focused,k==="r"?"pass":"delete");return;
 }
 const i=visible.indexOf(focused),step=["j","arrowdown","arrowright"].includes(k)?1:-1;
 select(visible[i<0?0:Math.min(visible.length-1,Math.max(0,i+step))],true);
});
const csvCell=value=>'"'+String(value??"").replaceAll('"','""')+'"';
$("csv").onclick=()=>{
 if(!UNITS.length)return;
 if(UNITS.some(u=>decision(u.key)==="pending")){pending(true);return}
 const name=$("reviewer").value.trim();
 if(!name){message("请填写审核人姓名。");$("reviewer").focus();return}
 const warn=UNITS.filter(u=>u.dup&&decision(u.key)==="pass");
 if(warn.length&&!confirm("仍保留 "+warn.length+" 个疑似重复单元。确认已检查，继续导出？"))return;
 const rows=["unit_key,no,recording_id,unit_id,manual_decision,review_fingerprint,reviewer,note,source_metrics_sha256"];
 for(const u of UNITS)rows.push([u.key,u.no,u.rec,u.uid,decision(u.key),FINGERPRINT,name,draft.get(u.key).note,u.source].map(csvCell).join(","));
 const url=URL.createObjectURL(new Blob(["\ufeff"+rows.join("\r\n")+"\r\n"],{type:"text/csv;charset=utf-8"}));
 const link=document.createElement("a");link.href=url;link.download="manual_waveform_review.csv";
 document.body.append(link);link.click();link.remove();setTimeout(()=>URL.revokeObjectURL(url),10000);
 message("已导出全部 "+UNITS.length+" 个候选的决定。请将 CSV 交回分析管线。");
};
render();
</script>
</body>
</html>
"""
