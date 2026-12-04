const $ = id => document.getElementById(id);
const video = $('camera'), canvas = $('overlay'), ctx = canvas.getContext('2d');
const version = '0.10.21';
const base = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${version}`;
let detector, config, stream, raf, generation = 0, lastRun = -Infinity, lastVideo = -1, previous = 0;
let loading;
async function loadDetector() {
  if (detector) return;
  if (!loading) loading = (async () => {
    const response = await fetch('/config.json');
    if (!response.ok) throw new Error('Cannot load demo configuration');
    config = await response.json();
    const { FaceDetector, FilesetResolver } = await import(`${base}/vision_bundle.mjs`);
    const files = await FilesetResolver.forVisionTasks(`${base}/wasm`);
    detector = await FaceDetector.createFromOptions(files, {
      baseOptions: {modelAssetPath: '/model.tflite', delegate: 'CPU'},
      runningMode: 'VIDEO', minDetectionConfidence: config.confidence
    });
  })().finally(() => { loading = null; });
  await loading;
}
function stop(message = 'Camera stopped.') {
  generation++;
  cancelAnimationFrame(raf);
  stream?.getTracks().forEach(track => track.stop());
  stream = null; video.srcObject = null;
  ctx.clearRect(0,0,canvas.width,canvas.height);
  $('placeholder').hidden = false;
  $('start').disabled = false; $('stop').disabled = true;
  $('status').textContent = message;
  $('instruction').textContent = 'Start the camera to begin.';
  for (const id of ['count','confidence','latency','fps','resolution']) $(id).textContent = '—';
}
function guidance(faces, w, h) {
  if (!faces.length) return 'Position your face in the camera.';
  if (faces.length > 1) return 'Only one person should be in the frame.';
  const b = faces[0].boundingBox;
  if (!b) return 'Position your face in the camera.';
  if (b.width/w < .30) return 'Move closer to the camera.';
  if (b.width/w > .65) return 'Move farther from the camera.';
  if (Math.abs((b.originX+b.width/2)/w-.5) > .10 || Math.abs((b.originY+b.height/2)/h-.5) > .10) return 'Center your face in the frame.';
  return 'Face positioned correctly. Hold still.';
}
function loop(token) {
  if (token !== generation || !stream) return;
  try {
    const now = performance.now();
    if (video.readyState >= 2 && video.currentTime !== lastVideo && now-lastRun >= 1000/config.fps) {
      lastRun = now; lastVideo = video.currentTime;
      const w = video.videoWidth, h = video.videoHeight;
      if (canvas.width !== w || canvas.height !== h) { canvas.width=w; canvas.height=h; }
      const start = performance.now();
      const faces = detector.detectForVideo(video, now).detections;
      const elapsed = performance.now()-start;
      ctx.clearRect(0,0,w,h); ctx.lineWidth = Math.max(2,w/250);
      ctx.strokeStyle = faces.length === 1 ? '#36e39b' : '#ffbf47';
      for (const face of faces) {
        const b=face.boundingBox;
        if (b) ctx.strokeRect(b.originX,b.originY,b.width,b.height);
      }
      $('count').textContent = faces.length;
      $('confidence').textContent = faces.length ? faces.map(f=>((f.categories[0]?.score ?? 0)*100).toFixed(1)+'%').join(', ') : '—';
      $('latency').textContent = elapsed.toFixed(1)+' ms';
      $('fps').textContent = previous ? (1000/(now-previous)).toFixed(1) : '—'; previous=now;
      $('resolution').textContent = `${w} × ${h}`;
      $('instruction').textContent = guidance(faces,w,h);
    }
    raf=requestAnimationFrame(()=>loop(token));
  } catch(error) { console.error(error); stop(`Inference failed: ${error.message}`); }
}
$('start').addEventListener('click', async () => {
  const token=++generation;
  $('start').disabled=true; $('stop').disabled=false;
  $('status').textContent='Loading MediaPipe runtime and model…';
  try {
    await loadDetector();
    if (token!==generation) return;
    if (!navigator.mediaDevices?.getUserMedia) throw new Error('Camera requires localhost or HTTPS.');
    $('status').textContent='Waiting for camera permission…';
    const acquired=await navigator.mediaDevices.getUserMedia({video:{width:{ideal:640},height:{ideal:480},facingMode:'user'},audio:false});
    if (token!==generation) { acquired.getTracks().forEach(t=>t.stop()); return; }
    stream=acquired; video.srcObject=stream;
    await video.play();
    if (token!==generation) return;
    stream.getVideoTracks().forEach(t=>t.addEventListener('ended',()=>{if(token===generation)stop('Camera disconnected.');}));
    lastRun=-Infinity;lastVideo=-1;previous=0;
    $('placeholder').hidden=true; $('status').textContent='Running locally · CPU · target '+config.fps+' FPS';
    loop(token);
  } catch(error) { if(token===generation){console.error(error);stop(`Unable to start: ${error.message}`);} }
});
$('stop').addEventListener('click',()=>stop());
window.addEventListener('pagehide',()=>{stop(); detector?.close(); detector=null;});
