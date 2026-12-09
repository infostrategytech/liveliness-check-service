const $=id=>document.getElementById(id),video=$('video'),canvas=document.createElement('canvas');
let stream=null,generation=0,activeRunning=false;
function controls(){$('startLiveness').disabled=activeRunning;$('cancelLiveness').hidden=!activeRunning;$('fileInput').disabled=activeRunning;}
async function startCamera(){try{stream=await navigator.mediaDevices.getUserMedia({video:{facingMode:'user',width:{ideal:640},height:{ideal:480}},audio:false});video.srcObject=stream;await video.play();$('photo').style.display='none';video.style.display='block';$('start').textContent='Stop camera';$('banner').textContent='Camera ready.';}catch(e){$('banner').textContent=e.message;}}
function stop(){generation++;stream?.getTracks().forEach(t=>t.stop());stream=null;video.srcObject=null;$('start').textContent='Start camera';$('banner').textContent='Camera stopped.';}
$('start').onclick=()=>stream?stop():startCamera();$('cancelLiveness').onclick=()=>{generation++;$('banner').textContent='Cancelled.';};window.addEventListener('pagehide',stop);
function render(d){const a=d.face_assessment,m=d.movement||{},p=a?.head_pose||{};$('status').textContent=d.status||'';$('mYaw').textContent=(m.yaw??p.yaw??'—')+'°';$('mPitch').textContent=(m.pitch??p.pitch??'—')+'°';$('mSmile').textContent=m.smile??'—';$('mBlink').textContent=m.blink??'—';$('mJaw').textContent=m.jaw_open??'—';const c=$('overlay');c.width=canvas.width;c.height=canvas.height;const ctx=c.getContext('2d');const b=a?.face?.box;if(b){ctx.strokeStyle='#22c55e';ctx.lineWidth=2;ctx.strokeRect(b.x,b.y,b.width,b.height);const crop=$('crop');crop.getContext('2d').drawImage(canvas,b.x,b.y,b.width,b.height,0,0,crop.width,crop.height);}for(const pt of a?.landmarks?.points||[]){ctx.fillStyle='#22c55e';ctx.fillRect(pt.x*c.width,pt.y*c.height,2,2);}const pad=d.passive_pad;if(pad){$('padFill').style.width=100*pad.live_score+'%';$('padPct').textContent=(100*pad.live_score).toFixed(1)+'%';$('padChip').textContent=pad.band||'';}if(d.occlusion?.probabilities)$('bars').textContent=Object.entries(d.occlusion.probabilities).map(([k,v])=>`${k}: ${(100*v).toFixed(1)}%`).join(' | ');}
$('fileInput').onchange=async()=>{const file=$('fileInput').files[0];if(!file)return;stop();const img=$('photo');img.src=URL.createObjectURL(file);await img.decode();img.style.display='block';video.style.display='none';canvas.width=img.naturalWidth;canvas.height=img.naturalHeight;canvas.getContext('2d').drawImage(img,0,0);const blob=await new Promise(r=>canvas.toBlob(r,'image/jpeg',.95));try{showActive(await activePost({package_id:crypto.randomUUID(),kyc_session_id:crypto.randomUUID(),captured_at:new Date().toISOString(),challenge_id:null,device:{model:'Browser',os:navigator.platform,app_version:'local-demo'},device_signals:{emulator:false,rooted:false,debugger:false,virtual_camera:false},telemetry:{source:'local_demo'}},blob,[],true));}catch(e){$('banner').textContent=e.message;}};
$('logBtn').onclick=()=>{$('log').textContent=$('verdictJson').textContent;};$('clearLogBtn').onclick=()=>{$('log').textContent='No snapshots logged yet.';};controls();
const sleep=ms=>new Promise(r=>setTimeout(r,ms));
async function activeBlob(){
 const w=video.videoWidth,h=video.videoHeight;if(!w||!h)throw Error('Camera not ready');
 const scale=Math.min(1,1920/Math.max(w,h));canvas.width=Math.round(w*scale);canvas.height=Math.round(h*scale);
 canvas.getContext('2d').drawImage(video,0,0,canvas.width,canvas.height);
 return await new Promise((r,j)=>canvas.toBlob(b=>b?r(b):j(Error('JPEG failed')),'image/jpeg',.95));
}
async function hashBlob(b){return Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',await b.arrayBuffer())),x=>x.toString(16).padStart(2,'0')).join('');}
async function activePost(meta,neutral,frames,force,guidance=false){
 const f=new FormData();meta.frame_sha256=await Promise.all([neutral,...frames].map(hashBlob));
 f.append('metadata',JSON.stringify(meta));f.append('neutral_frame',neutral,'neutral.jpg');
 frames.forEach((b,i)=>f.append('step_frames',b,`step_${i}.jpg`));
 const r=await fetch('/v1/liveness/captures?debug=1'+(force?'&force_active=1':'')+(guidance?'&guidance=1':''),{method:'POST',body:f,signal:AbortSignal.timeout(120000)});
 const d=await r.json();if(!r.ok)throw Error(typeof d.detail==='string'?d.detail:JSON.stringify(d.detail));return d;
}
function showActive(d){render(d);$('verdictJson').textContent=JSON.stringify(d,null,2);$('verdictBox').hidden=false;$('verdictTitle').textContent=d.status;$('verdictSub').textContent=d.reason_code||'';}
function progress(specs, completed, failed=false, verified=false){$('challengeSteps').replaceChildren(...specs.map((s,i)=>{const el=document.createElement('div');el.className='step-pill';el.textContent=`Step ${i+1}: ${s.code} ${i<completed?'✓':''}`;return el;}));$('challengeProgress').style.width=`${100*completed/specs.length}%`;$('challengeTimer').textContent=verified?'Verified':failed?'Retry':`${completed}/${specs.length}`;}
$('startLiveness').onclick=async()=>{
 if(activeRunning)return;if(!stream)await startCamera();if(!stream)return;activeRunning=true;controls();const g=generation;
 const check=()=>{if(g!==generation||!stream)throw Error('Camera stopped');};
 const prompt=t=>{$('banner').textContent=t;$('challengeHint').textContent=t;};
 try{
  $('verdictBox').hidden=true;$('challengeHint').textContent='';
  prompt('Look straight ahead and hold still.');let neutral,initial;
  const meta={package_id:crypto.randomUUID(),kyc_session_id:crypto.randomUUID(),captured_at:new Date().toISOString(),challenge_id:null,device:{model:'Browser camera',os:navigator.platform||'unknown',app_version:'local-demo'},device_signals:{emulator:false,rooted:false,debugger:false,virtual_camera:false},telemetry:{source:'local_active_test'}};
  const deadline=performance.now()+30000;
  while(performance.now()<deadline){
   check();neutral=await activeBlob();
   initial=await activePost({...meta,package_id:crypto.randomUUID(),captured_at:new Date().toISOString()},neutral,[],true);check();showActive(initial);
   if(initial.status==='STEP_UP_REQUIRED')break;
   if(initial.status!=='RECAPTURE'){prompt(initial.user_message);return;}
   prompt(initial.user_message);await sleep(250);
  }
  if(initial?.status!=='STEP_UP_REQUIRED'){prompt('Face preparation timed out: '+(initial?.reason_code||'NO_RESPONSE')+' — '+(initial?.user_message||'Please retry.'));return;}
  const session=initial.step_up_session;const frames=[],groups=[];const sessionDeadline=performance.now()+session.expires_in_sec*1000-5000;progress(session.challenges,0);
  for(const [i,spec] of session.challenges.entries()){
   check();progress(session.challenges,i);prompt(`Step ${i+1}/${session.challenges.length}: look straight ahead, relax your face.`);await sleep(900);check();
   const times=[],stepFrames=[],samples=[];let done=false;
   const label=`Step ${i+1}/${session.challenges.length}: `;
   for(let attempt=0;attempt<3 && !done && performance.now()<sessionDeadline;attempt++){
   times.length=0;stepFrames.length=0;samples.length=0;
   prompt(label+"Look straight ahead and relax.");await sleep(600);
   let start=performance.now();
   while(samples.length<45 && performance.now()-start<9500 && performance.now()<sessionDeadline){
    check();const stamp=Math.round(performance.now()-start),blob=await activeBlob();
    const preview=await activePost({...meta,package_id:crypto.randomUUID(),telemetry:{source:'local_active_test',code:spec.code,trace:samples,t_ms:stamp}},blob,[],false,true);check();
    const a=preview.face_assessment;render(preview);
    if(a?.status!=='OK'){times.length=0;stepFrames.length=0;samples.length=0;prompt(label+(a?.instruction||preview.user_message||'Show your face'));continue;}
    times.push(stamp);stepFrames.push(blob);samples.push({t_ms:stamp,...preview.movement});
    const d=preview.challenge_diagnostics||{};done=preview.movement_complete===true;
    const value=d.relative_value??preview.movement?.[spec.metric];$('stats').textContent=`${d.phase||'CALIBRATE_NEUTRAL'} | ${spec.metric}: ${Number.isFinite(value)?value.toFixed(3):'—'} | target ${spec.direction==='negative'?'-':''}${spec.threshold} | ${preview.reason_code||''}${spec.metric==='yaw'?` | camera yaw: ${preview.movement?.yaw_camera?.toFixed(2)??'—'} | proxy: ${preview.movement?.yaw_proxy?.toFixed(3)??'—'}`:''}`;
    if(preview.reason_code==='NEUTRAL_NOT_STABLE'||preview.reason_code==='FRAME_GAP_TOO_LARGE'){times.length=0;stepFrames.length=0;samples.length=0;}
    prompt(label+preview.user_message);
    if(done)break;
    await sleep(80);
   }
   if(!done && attempt<2 && performance.now()<sessionDeadline){prompt(label+"Let’s try this movement again. Look straight ahead.");await sleep(700);}
   }
   if(!done){progress(session.challenges,i,true);throw Error(label+'Movement not confirmed within the available time. Please start a new session.');}
   progress(session.challenges,i+1);
   frames.push(...stepFrames);
   groups.push(times);
  }
  prompt('Verifying challenge frames on the server…');const t=performance.now();
  const result=await activePost({...meta,package_id:crypto.randomUUID(),challenge_id:session.session_id,telemetry:{nonce:session.nonce,groups}},neutral,frames,false);check();
  $('stats').textContent=`Challenge verification: ${Math.round(performance.now()-t)} ms`;showActive(result);
  if(result.status==='SUCCESSFUL'){progress(session.challenges,session.challenges.length,false,true);$('challengeHint').textContent='All challenges verified by server.';}else{$('challengeTimer').textContent='Final verification failed — retry required';$('challengeHint').textContent=result.reason_code||'';}
  if(result.status==='SUCCESSFUL'){const reader=new FileReader();reader.onload=()=>{if(g===generation){$('verdictSelfie').src=reader.result;$('verdictSelfie').hidden=false;}};reader.readAsDataURL(neutral);}
  prompt(result.user_message+(result.status==='RETRY_ALLOWED'?' Start Liveness Check again to retry.':''));
 }catch(e){if(g===generation){$('status').textContent='ERROR';prompt(e.message);}}finally{activeRunning=false;controls();}
};
