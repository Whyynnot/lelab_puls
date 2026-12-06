/* Local operator console. Only explicit button events send control commands. */
(function () {
  "use strict";
  const stages = {
    idle: ["待建批次", "配置一次策略更新", "先设定每组与每批的回合数。创建批次后，仍需手动启动每次真机动作。", 0],
    checking: ["核对中", "核对采样服务", "正在检查策略版本、RTC 参数和 AutoDL 归档能力。", 0],
    reset: ["待复位", "准备本组起始布局", "按本组布局摆放方块并准备从臂和夹爪。", 1],
    recording_pose: ["记录中", "正在读取本组起姿", "正在读取五个关节的位置和夹爪开合。", 1],
    returning_pose: ["回位中", "从臂和夹爪正在复位", "请保持工作区清空，等网页显示回位结果。需要中断时点击「停止复位」。", 1],
    checking_release: ["核对中", "正在核对从臂扭矩释放", "请保持退开。系统正在读取六个舵机的扭矩状态。", 1],
    pose_unconfirmed: ["待核对", "从臂扭矩释放尚未确认", "请保持退开。点击「重新核对扭矩释放」仅读取六个舵机的状态。等网页确认释放后再进入工作区。", 1],
    ready: ["待启动", "复位已确认", "双手退出工作区后再启动。开始真机 rollout 会使从臂上扭矩并运动。", 1],
    starting: ["启动中", "正在连接机械臂", "等待相机和机械臂就绪。请保持工作区清空。", 2],
    rolling: ["执行中", "策略正在控制从臂", "观察两路画面。出现稳定终局时结束 rollout，待从臂断开后打分。", 2],
    stopping: ["收尾中", "正在保存终局", "保存双相机终局证据并断开从臂。请等待打分阶段。", 2],
    score: ["待打分", "填写本回合奖励", "查看终局画面并输入最终奖励。需要时可按下方分档生成参考分。", 3],
    final_reset: ["待复位", "确认本组最终复位", "摆好方块并确认现场布局后，系统将归档本组。", 1],
    archiving: ["归档中", "正在归档本回合", "等待 AutoDL 确认接收数据和证据。", 3],
    updating: ["训练中", "自动执行 GRPO 更新", "已收齐本批次回合。等待 GPU 返回训练结果和策略版本。", 4],
    completed: ["已完成", "本批次更新完成", "可在训练与存储面板查看结果，或配置下一批。", 4],
    skipped: ["已跳过", "本批次奖励无差异", "已保存训练数据。各比较组内部奖励相同，本批跳过梯度更新。", 4],
    aborting: ["中止中", "正在中止采集", "请等待读取到停止状态，再进入工作区。", 2],
    aborted: ["已中止", "本批次已中止", "可核对已记录的回合，再创建新的采集批次。", null],
    error: ["需处理", "流程需要处理", "检查错误信息，恢复后可重试当前工作。", null]
  };
  const labels = {flat:"平铺或倒塔",held:"夹爪未撤离",two:"仅两层稳定",none:"两处均偏",lower:"仅下方对齐",upper:"仅上方对齐",both:"两处对齐",invalid:"不可判分"};
  const statuses = {complete:"已记录",aborted:"已中止",device_error:"设备异常",transport_error:"传输异常"};
  const references = {flat:0,held:0,two:.25,none:1,lower:2,upper:2,both:3};
  const incomplete = new Set(["idle","completed","skipped","aborted"]);
  const $ = id => document.getElementById(id);
  const show = (id, visible) => { $(id).hidden = !visible; };
  const put = (id, value) => { const node=$(id); if (node.textContent!==value) node.textContent=value; };
  const el = (tag, value) => { const node=document.createElement(tag); node.textContent=value; return node; };
  const f = $("config-form").elements;
  const batchFields = ["group_size","rollout_batch_size","train_minibatch_size","train_epochs"];
  let layoutDraft = [];
  const grade = $("score-form").elements;
  let state=null, online=false, pending=false, loading=false, formKey=null, scoreKey=null, actionsKey=null, recordsKey=null;
  let notice="", noticeRevision=null;
  const imageState = {head:{},wrist:{}};
  function allowed(action) {
    return online && !pending && state && state.actions.includes(action);
  }
  function message(text) {
    notice=text; noticeRevision=state ? state.revision : null;
    put("request-feedback",text); show("request-feedback",Boolean(text));
  }
  function shortId(id) {
    if (!id) return "等待核对";
    return id.length > 23 ? id.slice(0,17)+"…"+id.slice(-5) : id;
  }
  function cells(table, rows) {
    const fragment=document.createDocumentFragment();
    for(const row of rows) {
      const tr=document.createElement("tr");
      for(const value of row) tr.append(el("td",String(value)));
      fragment.append(tr);
    }
    table.replaceChildren(fragment);
  }
  function groupLayout(config,index) {
    return config.layout_names?.[index-1] ?? config.layout ?? "";
  }
  function populateLayoutInputs(count) {
    const inputs=$("layout-inputs");
    const labels=[];
    for (let i=0;i<count;i++) {
      const label=el("label",`第 ${i+1} 组`);
      const field=document.createElement("input");
      field.name="layout_name"; field.type="text"; field.required=true; field.maxLength=80;
      field.spellcheck=false; field.autocomplete="off"; field.value=layoutDraft[i] ?? "";
      field.addEventListener("input",()=>{layoutDraft[i]=field.value;});
      label.append(field); labels.push(label);
    }
    inputs.replaceChildren(...labels);
  }
  function previewConfig(force=false) {
    const group=f.group_size.valueAsNumber, batch=f.rollout_batch_size.valueAsNumber;
    const mini=f.train_minibatch_size.valueAsNumber, epochs=f.train_epochs.valueAsNumber;
    const validCount=f.group_size.validity.valid && f.rollout_batch_size.validity.valid && batch%group===0;
    if (!validCount) {
      put("batch-estimate","每批回合数须为每组回合数的整数倍。");
      return;
    }
    const groups=batch/group;
    if(force || $("layout-inputs").children.length!==groups) populateLayoutInputs(groups);
    if (!f.train_minibatch_size.validity.valid || mini>batch || !f.train_epochs.validity.valid) {
      put("batch-estimate","请填写训练轮次和每个梯度步的回合数，mini-batch 须在 1 至每批回合数之间。");
      return;
    }
    const steps=Math.ceil(batch/mini)*epochs;
    put("batch-estimate",`${groups} 组 × ${group} 回合，共 ${batch} 回合。若每组奖励有差异，${epochs} 轮预计 ${steps} 个梯度步。`);
  }
  function renderRecords() {
    const reports=Array.isArray(state.episodes)?state.episodes:[];
    const rows=reports.map(r=>[
      r.group_index ? `${r.group_index} · ${r.layout_id || groupLayout(state.config,r.group_index)}` : "—", r.episode_index ?? "—", labels[r.label] || "—",
      r.reward == null ? "—" : r.reward, r.label==="invalid" ? "已排除" : statuses[r.status] || r.status || "—"
    ]);
    const key=JSON.stringify(rows);
    if(key!==recordsKey){ cells($("records-body"),rows); recordsKey=key; }
    show("records-empty", reports.length===0);
    const collected=reports.filter(row=>row.status==="complete").length;
    put("batch-count",collected+" / "+(state.config.rollout_batch_size ?? "—"));
  }
  function renderLearner() {
    const update=state.update || {}, metrics=update.metrics || {};
    const hasHealth=state.health && state.health.online;
    const rows=[["采样端",hasHealth ? "在线" : state.health?.error ? "离线" : "待核对"]];
    if(hasHealth) {
      rows.push(["训练范围",state.health.training_scope==="full" ? "全量微调" : "等待全量服务"]);
      if(Number.isSafeInteger(state.health.total_parameters)){
        const fmt=new Intl.NumberFormat("zh-CN");
        rows.push(["可训练 / 全部参数",fmt.format(state.health.trainable_parameters)+" / "+fmt.format(state.health.total_parameters)]);
      }
      if(Number.isFinite(state.health.learning_rate)) rows.push(["学习率",String(state.health.learning_rate)]);
    }
    if(hasHealth && state.health.rtc_guided){
      const rtc=state.health.rtc_guided;
      rows.push(["目标控制频率", (rtc.fps ?? "—")+" Hz"]);
    }
    if(metrics.steps!=null) rows.push(["梯度步数",metrics.steps]);
    if(metrics.epochs!=null) rows.push(["实际训练轮次",metrics.epochs]);
    if(metrics.grad_norm!=null) rows.push(["梯度范数",Number(metrics.grad_norm).toPrecision(4)]);
    const change=metrics.parameter_delta_l2 ?? metrics.adapter_delta_l2;
    if(change!=null) rows.push(["参数变化 L2",Number(change).toPrecision(4)]);
    if(update.update_id) rows.push(["更新 ID",shortId(update.update_id)]);
    const data=$("learner-metrics");
    const key=JSON.stringify(rows);
    if(data.dataset.rows!==key){
      const nodes=[];
      for(const [name,value] of rows) nodes.push(el("dt",name),el("dd",String(value)));
      data.replaceChildren(...nodes); data.dataset.rows=key;
    }
    put("training-note",update.policy_version?"活动策略 "+shortId(update.policy_version):"收齐配置的有效回合并完成最终复位后，系统自动训练。");
    const path=typeof state.archive==="string" ? state.archive : state.archive?.path;
    put("archive-path",path || ""); show("archive-detail",Boolean(path));
    put("archive-caption",state.archive?.update_id ? "AutoDL 本次更新目录" : "AutoDL 最近回合归档");
    const dataset=state.archive?.dataset;
    put("dataset-path",dataset || ""); show("dataset-detail",Boolean(dataset));
    const version=update.policy_version || state.policy_version || state.health?.policy_version;
    put("policy-version",shortId(version)); $("policy-version").title=version || "";
  }
  function reference() {
    const name=grade.label.value;
    if (!(name in references)) return null;
    if(name==="held" || name==="flat") return 0;
    if(!grade.quality.validity.valid) return null;
    const quality=grade.quality.value===""?0:Number(grade.quality.value);
    const qualityWeight=name==="two" ? 0.24 : 0.49;
    return Number((references[name]+quality*qualityWeight).toFixed(5));
  }
  function gradeControls() {
    const invalid=grade.label.value==="invalid";
    show("score-values",!invalid);
    show("invalid-help",invalid);
    grade.reward.disabled=invalid;
    grade.reward.required=!invalid;
    const supportsQuality=["two","none","lower","upper","both"].includes(grade.label.value);
    grade.quality.disabled=!supportsQuality;
    const suggestion=reference();
    $("apply-reference").disabled=!allowed("score") || suggestion==null;
    $("apply-reference").textContent=suggestion==null?"使用参考分":"使用参考分 "+suggestion;
    const submit=$("score-form").querySelector("[data-command=score]");
    submit.textContent=invalid?"排除此回合并重新采集":"提交人工评分 →";
  }
  function syncForms() {
    const c=state.config, cfgPresent=state.actions.includes("configure"), scorePresent=state.actions.includes("score");
    if(cfgPresent) {
      const key=(state.run_id || "idle")+":"+state.stage;
      if(key!==formKey){
        for(const name of batchFields){
          f[name].value=c[name] ?? (name==="train_epochs" ? 2 : f[name].defaultValue);
        }
        layoutDraft=Array.isArray(c.layout_names) ? c.layout_names.slice() : Array(c.rollout_batch_size/c.group_size).fill(c.layout || "");
        previewConfig(true);
        formKey=key;
      }
    }
    if(scorePresent) {
      const key=state.episode_id || [state.run_id,state.group_index,state.episode_index].join("/");
      if(key!==scoreKey){$("score-form").reset(); scoreKey=key;}
    }
    show("config-form",cfgPresent); show("score-form",scorePresent);
    const summary=state.run_id?`${c.rollout_batch_size/c.group_size} 组 · 每组 ${c.group_size} 回合 · 每批 ${c.rollout_batch_size} 回合 · 训练 mini-batch ${c.train_minibatch_size} 回合 · ${c.train_epochs ?? 2} 轮`:"";
    put("run-settings",summary); show("run-settings",Boolean(summary) && !incomplete.has(state.stage));
    gradeControls();
  }
  function button(name,title,cl) {
    const b=el("button",title);
    b.type="button"; b.className=cl; b.dataset.command=name;
    b.addEventListener("click",()=>{
      const targetsLayout=["reset","record_pose","return_pose"].includes(name);
      const fields=targetsLayout && state.reset_target_layout_id ? {layout_id:state.reset_target_layout_id} : {};
      submitAction(name,fields);
    });
    return b;
  }
  function renderCommands() {
    const key=[state.stage,state.reset_target_layout_id,state.reset_target_group_index,state.group_index,...state.actions].join("|");
    if(key!==actionsKey){
      const names = {
        reset:[state.reset_target_layout_id ? `确认已摆好 ${state.reset_target_layout_id}` : "确认已摆好起始布局","primary"],
        record_pose:["记录本组起始姿态","primary"],
        return_pose:["从臂和夹爪复位","physical"],
        stop_return:["停止复位","end"],
        check_release:["重新核对扭矩释放","primary"],
        start:[state.source==="synthetic"?"启动模拟 rollout":"启动真机 rollout","physical"],
        finish:["结束 rollout 并采集终局","end"],
        abort:["中止本批次","danger"],retry:["重试当前步骤","primary"]
      };
      const nodes=state.actions.filter(a=>a in names).map(a=>button(a,...names[a]));
      $("commands").replaceChildren(...nodes); actionsKey=key;
    }
    document.querySelectorAll("[data-command]").forEach(b=>{b.disabled=!allowed(b.dataset.command);});
  }
  function safePath(path) {
    if (typeof path!=="string" || !path.startsWith("/api/image/")) return null;
    const url=new URL(path,location.origin);
    return url.origin===location.origin ? url.pathname+url.search : null;
  }
  function setImage(role,path,kind) {
    const pic=$(role+"-view"), entry=imageState[role], key=kind+"|"+String(path);
    if(entry.key!==key){
      entry.key=key; entry.next=null; entry.time=0; entry.good=0; entry.failed=false;
      pic.hidden=true; pic.removeAttribute("src");
    }
    if(!path || entry.next || (kind!=="live" && entry.good) || Date.now()-entry.time<800) return;
    entry.time=Date.now();
    const next=new Image(); entry.next=next;
    next.onload=()=>{
      if(entry.key!==key || entry.next!==next) return;
      pic.src=next.src; pic.hidden=false;
      entry.good=Date.now(); entry.next=null; entry.failed=false;
      updateImageStatus();
    };
    next.onerror=()=>{
      if(entry.key!==key || entry.next!==next) return;
      entry.next=null; entry.failed=true; pic.hidden=true;
      updateImageStatus();
    };
    next.src=kind==="live"?path+(path.includes("?")?"&":"?")+"t="+Date.now():path;
  }
  function imageKind(){
    if(!state) return null;
    if(state.images?.kind==="live" && !["starting","rolling","stopping"].includes(state.stage))return "retained";
    return ["live","terminal"].includes(state.images?.kind)?state.images.kind : null;
  }
  function updateImageStatus(){
    const kind=imageKind(), status=$("image-source");
    const failures=Object.values(imageState).some(v=>v.failed);
    if(failures || (!online && kind)){
      status.textContent=failures?"画面读取失败":"画面已暂停"; status.className="source stale";
    } else {
      status.textContent=({live:"实时预览",terminal:"本回合终局",retained:"最后预览"})[kind] || "等待采集";
      status.className="source"+(kind==="live"?" live":"");
    }
    const note={live:"来自当前回合的最近预览。",terminal:"从臂断开前保存的终局证据。",retained:"本回合最后一次采集的预览。"};
    put("frame-note",note[kind] || "相机画面将在采集开始后显示。");
  }
  function renderImages(){
    const kind=imageKind();
    for(const role of ["head","wrist"]){
      const url=safePath(state.images?.[role]);
      setImage(role,url,kind);
    }
    updateImageStatus();
  }
  function renderPose(layout){
    const stage=state.stage;
    const waiting=stage==="reset" || stage==="final_reset";
    const target=state.reset_target_layout_id || layout;
    const group=state.reset_target_group_index ?? state.group_index;
    if(waiting){
      if(stage==="final_reset" && group>state.group_index){
        put("stage-title",`切换至第 ${group} 组`);
      }
      if(state.actions.includes("record_pose")){
        put("stage-help",`先按第 ${group} 组「${target}」摆好方块，把从臂和夹爪放稳在起点。退开后点击「记录本组起始姿态」。`);
      }else if(state.actions.includes("return_pose")){
        put("stage-help",`回位前先移开路径上的方块和夹持物，人退开后再点「从臂和夹爪复位」。回位按关节插值运动，无自动避障。也可以手动摆回起姿。方块按「${target}」摆好后，请单独确认布局。`);
      }else{
        put("stage-help",`将方块和从臂摆好，退出工作区后确认「${target}」布局。`);
      }
    }else if(stage==="recording_pose"){
      put("stage-title",`正在记录第 ${group} 组「${target}」起姿`);
    }else if(stage==="returning_pose"){
      put("stage-title",`正在回到第 ${group} 组「${target}」起姿`);
      if(state.pose_status==="stopping")put("stage-help","已请求停止复位。请保持工作区清空，等待停止结果。");
    }else if(stage==="ready"){
      put("stage-title",`「${layout}」复位已确认`);
    }
    const showPose=waiting || stage==="ready" || stage==="returning_pose";
    const pose=state.reset_pose;
    let feedback="";
    if(showPose && pose){
      const opening=pose.position?.[5];
      feedback=`第 ${group} 组起姿已记录`+(Number.isFinite(opening)?` · 夹爪开合 ${opening.toFixed(1)}%`:"");
      if(state.pose_status==="returned")feedback="已回到记录的起姿。"+feedback;
      if(state.pose_status==="stopped")feedback="复位已停止。"+feedback;
      if(state.pose_status==="failed")feedback="复位未完成。"+feedback;
    }
    put("pose-feedback",feedback);show("pose-feedback",Boolean(feedback));
  }
  function render() {
    const badge=$("connection"), ok=online;
    const badgeLabel=ok?(state?.source==="synthetic"?"模拟控制台":"控制台在线"):"控制台离线";
    if(badge.lastChild.textContent!==badgeLabel) badge.lastChild.textContent=badgeLabel;
    badge.className="connection "+(ok?"ok":"bad");
    if(!state){put("feedback","连接控制服务失败，正在重试。");show("feedback",true);return;}
    const stage=stages[state.stage] || ["未知阶段","等待状态同步","请等待服务端返回最新状态。",null];
    put("stage-pill",stage[0]); $("stage-pill").className="stage-pill"+(["rolling","returning_pose"].includes(state.stage)?" live":["error","aborted","aborting","pose_unconfirmed"].includes(state.stage)?" warn":"");
    put("stage-title",stage[1]); put("stage-help",stage[2]);
    if(state.source==="synthetic" && state.stage==="ready")put("stage-help","此控制台使用模拟机械臂。点击后开始模拟采集。");
    if(state.source==="synthetic" && state.stage==="rolling")put("stage-help","模拟采集中。结束 rollout 后可对终局打分。");
    const layout=state.current_layout_id || groupLayout(state.config,state.group_index);
    renderPose(layout);
    const pos=state.batch_episode_index?`第 ${state.group_index} 组 · ${layout} · 组内 ${state.episode_index} / ${state.config.group_size} · 本批 ${state.batch_episode_index} / ${state.config.rollout_batch_size}`:"";
    put("episode-position",pos);show("episode-position",Boolean(pos));
    Array.from($("steps").children).forEach((li,i)=>{
      li.className=i===stage[3]?"current":stage[3]!=null && i<stage[3]?"past":"";
      if(i===stage[3])li.setAttribute("aria-current","step"); else li.removeAttribute("aria-current");
    });
    const error=!ok?"控制服务连接中断，画面已暂停。确认重新连接后再操作。":state.error;
    put("feedback",error || "");show("feedback",Boolean(error));
    if(notice && noticeRevision!==state.revision)message("");
    syncForms();renderCommands();renderLearner();renderRecords();
    if(ok)renderImages();else updateImageStatus();
  }
  function apply(view) {
    if(!view || !Array.isArray(view.actions) || !Number.isInteger(view.revision) || !view.config) throw Error("控制状态格式错误");
    state=view;online=true;render();
  }
  async function refresh(){
    if(loading || pending)return;
    loading=true;
    try {
      const resp=await fetch("/api/state",{cache:"no-store",signal:AbortSignal.timeout(5000)});
      if(!resp.ok)throw Error("读取控制台失败");
      const view=await resp.json();
      if(!pending && (!state || view.revision>=state.revision || !online))apply(view);
    } catch {
      if(!pending){online=false;render();}
    } finally { loading=false; }
  }
  async function submitAction(action,fields={}){
    if(!allowed(action))return;
    pending=true;message("");renderCommands();gradeControls();
    try{
      const resp=await fetch("/api/action",{
        method:"POST",cache:"no-store",headers:{"Content-Type":"application/json","X-Console-Token":state.token},
        body:JSON.stringify({action,revision:state.revision,...fields}),signal:AbortSignal.timeout(12000)
      });
      const data=await resp.json();
      if(!resp.ok)throw Error(data.error || "提交失败，将重新读取当前状态。");
      if(data.stage)apply(data);
    }catch(err){message(err.message || "提交未确认，正在核对状态。");}
    finally {pending=false;renderCommands();gradeControls();await refresh();}
  }
  for(const name of batchFields) f[name].addEventListener("input",()=>{
    message(""); previewConfig();
  });
  $("config-form").addEventListener("submit",event=>{
    event.preventDefault();if(!allowed("configure"))return;
    const config=Object.fromEntries(batchFields.map(name=>[name,f[name].valueAsNumber]));
    config.layout_names=Array.from($("layout-inputs").querySelectorAll("input"),input=>input.value.trim());
    if(config.rollout_batch_size%config.group_size!==0 || config.train_minibatch_size>config.rollout_batch_size){
      message("每批回合数应为组大小的整数倍，mini-batch 不能超过每批回合数。");return;
    }
    if(config.layout_names.length!==config.rollout_batch_size/config.group_size || config.layout_names.some(name=>!name)){
      message("请按组号填写每一组的起始状态。");return;
    }
    submitAction("configure",{config});
  });
  grade.label.addEventListener("change",gradeControls);
  grade.quality.addEventListener("input",gradeControls);
  $("apply-reference").addEventListener("click",()=>{const value=reference(); if(value!=null)grade.reward.value=String(value);});
  $("score-form").addEventListener("submit",event=>{
    event.preventDefault();if(!allowed("score"))return;
    const fields={note:grade.note.value.trim()};
    if(grade.label.value)fields.label=grade.label.value;
    if(fields.label!=="invalid"){
      if(grade.reward.value==="" || !Number.isFinite(grade.reward.valueAsNumber)){message("请输入有限数值作为回合奖励。");return;}
      fields.reward=grade.reward.valueAsNumber;
      if(!grade.quality.disabled && grade.quality.value!=="")fields.quality=grade.quality.valueAsNumber;
    }
    submitAction("score",fields);
  });
  refresh(); window.setInterval(refresh,1000);
})();
