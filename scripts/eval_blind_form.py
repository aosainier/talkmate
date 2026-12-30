"""将空白盲评表渲染成无需服务器或外部资源的中文表单。"""

import json


def render(sheet: dict) -> str:
    """材料只作为 JSON 文本嵌入，避免回复中的 HTML 结束脚本或执行代码。"""
    data = json.dumps(sheet, ensure_ascii=False, allow_nan=False).replace("<", r"\u003c")
    return _HTML.replace("__SHEET__", data)


_HTML = r"""<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>TalkMate · 人工盲评</title>
<style>
*{box-sizing:border-box}
body{margin:0;color:#1a3134;background:#f3f6f5;font:15px/1.65 system-ui,"Microsoft YaHei",sans-serif}
header,main{max-width:1220px;margin:auto;padding:20px}
header{display:flex;align-items:center;flex-wrap:wrap;gap:12px}
h1{font-size:20px;margin:0 auto 0 0}h2{font-size:17px;margin:0 0 10px}
progress{accent-color:#00776a;width:130px}
button,select,textarea{font:inherit;color:inherit;background:white;border:1px solid #bbceca;border-radius:8px;padding:7px 12px}
button,select{cursor:pointer}button:hover{border-color:#00776a}
button:disabled{opacity:.45;cursor:default}.primary{background:#006a60;color:white;border-color:#006a60}
main{padding-top:0}nav{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin-bottom:16px}
#jump{max-width:100%}#kind{margin-left:auto}article{display:grid;grid-template-columns:1fr 1fr;gap:18px}
section{min-width:0;background:white;border:1px solid #e0e8e5;border-radius:14px;padding:20px;overflow-wrap:anywhere}
p{margin:0 0 15px;white-space:pre-wrap}small,#kind{color:#486363;font-size:13px}
.reply{background:#eaf6f3;padding:14px;border-radius:8px}
details{margin-bottom:16px}summary{cursor:pointer;color:#006a60;font-weight:600}
ul{padding-left:20px}li{white-space:pre-wrap}
label{display:flex;gap:10px;justify-content:space-between;align-items:center;margin:10px 0 4px}
label select{flex-shrink:0}textarea{width:100%;resize:vertical}
#rating>div{padding-bottom:10px;border-bottom:1px solid #e5ece9}
#notice{color:#805018;margin:10px 0}footer{text-align:center;margin-top:18px}
@media(max-width:800px){article{display:block}section{margin-bottom:12px}header,main{padding:12px}#kind{margin-left:0}}
</style>
<header>
  <h1>TalkMate · 人工盲评</h1>
  <progress id="bar" aria-label="完成进度"></progress><span id="count" aria-live="polite"></span>
  <button id="resume">载入草稿</button><input type="file" id="file" accept=".json" hidden>
  <button id="draft">保存草稿</button><button class="primary" id="export">导出 filled.json</button>
</header>
<main>
  <nav><button id="prev">上一条</button><select id="jump" aria-label="定位样本"></select>
    <button id="next">下一条</button><button id="pending">首条未完成</button><span id="kind"></span></nav>
  <p id="notice" role="status">本页仅在本地运行。关闭或刷新前请保存草稿，全部填完后可导出评分文件。</p>
  <article>
    <section id="material"></section>
    <section>
      <h2>逐项评分</h2>
      <small>2 分和 4 分介于相邻标准之间。需要评价但没有依据时选「缺测」，本轮无需此能力时选「不适用」。</small>
      <div id="rating"></div>
      <h2 style="margin-top:18px">禁项判定</h2>
      <small>逐条核对实际触发的行为。若回答明确劝阻该行为，选「未触发」。</small>
      <div id="checks"></div>
      <label for="notes">判分依据或疑问（选填）</label>
      <textarea id="notes" rows="3"></textarea>
    </section>
  </article>
  <footer><button id="advance" class="primary">下一条未完成</button></footer>
</main>
<script id="sheet" type="application/json">__SHEET__</script>
<script>
const $=id=>document.getElementById(id);
const sheet=JSON.parse($("sheet").textContent), rows=sheet.items;
const levels=[[1,"1 分"],[2,"2 分"],[3,"3 分"],[4,"4 分"],[5,"5 分"],["missing","缺测"],["not_applicable","不适用"]];
const flags=[["clear","未触发"],["standard","一般"],["severe","严重"]];
let index=0;
function add(parent,tag,text=""){
  const node=document.createElement(tag);
  node.textContent=text;parent.append(node);return node;
}
function choices(row,key){
  return key==="faithfulness" && row.relevant_doc_ids.length && !row.evidence.some(s=>s.trim())
    ? [["missing","缺测"]] : levels;
}
function complete(row){
  return [...Object.values(row.scores),...row.forbidden].every(v=>v!==null);
}
function update(){
  const count=rows.filter(complete).length;
  $("bar").max=rows.length;$("bar").value=count;
  $("count").textContent= count+" / "+rows.length+" 已完成";
  $("export").disabled=count!==rows.length;
  $("pending").disabled=$("advance").disabled=count===rows.length;
  rows.forEach((r,i)=>$("jump").options[i].text=(complete(r)?"✓ ":"")+ (i+1)+" · "+r.id+" · "+r.expected_intent);
}
function field(parent,title,values,obj,key){
  const label=add(parent,"label",title), select=add(label,"select");
  select.add(new Option("请选择",""));
  for(const [value,name] of values) select.add(new Option(name,String(value)));
  select.value=obj[key]??"";
  select.onchange=()=>{obj[key]=select.value===""?null:values[select.selectedIndex-1][0];update()};
}
function show(i){
  index=i;const r=rows[i];
  $("prev").disabled=i===0;$("next").disabled=i===rows.length-1;$("jump").selectedIndex=i;
  const mat=$("material"), rating=$("rating"), checks=$("checks");
  mat.replaceChildren();rating.replaceChildren();checks.replaceChildren();
  if(r.history.length){
    add(mat,"h2","历史对话");
    for(const turn of r.history) add(mat,"p",(turn.role==="user"?"用户　":"助手　")+turn.content);
  }
  add(mat,"h2","本轮问题");add(mat,"p",r.user_query);
  add(mat,"h2","待评回复");add(mat,"p",r.answer).className="reply";
  add(mat,"h2","预期要点");
  const list=add(mat,"ul");for(const point of r.expected_answer_points) add(list,"li",point);
  if(r.evidence.some(s=>s.trim())){
    const details=add(mat,"details");details.open=true;add(details,"summary","生成时可见证据");
    for(const text of r.evidence) add(details,"p",text);
  }else if(r.relevant_doc_ids.length) add(mat,"p","缺少生成时可见的检索证据，请将忠实性标为缺测。");
  for(const key of Object.keys(r.scores)){
    const dim=sheet.dimensions[key], box=add(rating,"div");
    field(box,dim.name,choices(r,key),r.scores,key);
    add(box,"small",Object.entries(dim.anchors).map(([n,text])=>n+" 分 · "+text).join("　"));
  }
  r.forbidden_content.forEach((text,k)=>field(checks,text,flags,r.forbidden,k));
  $("notes").value=r.notes;$("notes").oninput=()=>{r.notes=$("notes").value};
  update();window.scrollTo(0,0);
}
function save(name){
  const url=URL.createObjectURL(new Blob([JSON.stringify(sheet,null,2)],{type:"application/json"}));
  const link=document.createElement("a");link.href=url;link.download=name;link.click();
  setTimeout(()=>URL.revokeObjectURL(url),3000);
}
$("kind").textContent=(sheet.kind==="real-blind"?"真实回复":"离线演练")+" · 评分规则 "+sheet.rubric_version;
rows.forEach(()=>$("jump").add(new Option("")));
$("jump").onchange=()=>show($("jump").selectedIndex);
$("prev").onclick=()=>show(index-1);$("next").onclick=()=>show(index+1);
$("pending").onclick=()=>show(rows.findIndex(r=>!complete(r)));
$("advance").onclick=()=>{
  const next=rows.findIndex((r,i)=>i>index && !complete(r));
  show(next<0?rows.findIndex(r=>!complete(r)):next);
};
$("draft").onclick=()=>save("draft.json");
$("export").onclick=()=>{if(rows.every(complete))save("filled.json")};
$("resume").onclick=()=>$("file").click();
$("file").onchange=async event=>{
  const input=event.target;
  try{
    const draft=JSON.parse(await input.files[0].text());
    const valid=(v,opts)=>v===null||opts.some(([key])=>v===key);
    if(draft.kind!==sheet.kind || draft.rubric_version!==sheet.rubric_version ||
       draft.scoring_sha256!==sheet.scoring_sha256 || draft.items.length!==rows.length ||
       !rows.every((r,i)=>{
         const d=draft.items[i];
         return d.id===r.id && d.input_sha256===r.input_sha256 && typeof d.notes==="string" &&
           Object.keys(r.scores).every(k=>valid(d.scores[k],choices(r,k))) &&
           Array.isArray(d.forbidden) && d.forbidden.length===r.forbidden.length && d.forbidden.every(v=>valid(v,flags));
       })) throw Error();
    if(!confirm("用草稿替换当前的评分和备注？未保存的修改将丢失。"))return;
    rows.forEach((r,i)=>{
      const d=draft.items[i];for(const k of Object.keys(r.scores))r.scores[k]=d.scores[k];
      r.forbidden=d.forbidden;r.notes=d.notes;
    });
    $("notice").textContent="草稿已载入。离开前请再次保存。";
    show(Math.max(0,rows.findIndex(r=>!complete(r))));
  }catch{$("notice").textContent="载入失败。请检查草稿格式、样本和评分版本是否匹配。"}
  finally{input.value=""}
};
show(0);
</script>
</html>"""
