/* 다운로드한 HTML에서 실행한다. 영상은 브라우저의 File 객체로만 읽는다. */
const BrowserK7 = (() => {
  // p2_create_dataset.relations와 순서가 같은 12개 특징
  function features(p) {

    const dy = (a,b) => Math.abs(p[a][1] - p[b][1]);
    const distance = (a,b) => Math.hypot(...p[a].map((v,i) => v - p[b][i]));
    function cosine(a,b,c) {
      const dot = p[b].reduce((s,v,i) => s + (p[a][i]-v)*(p[c][i]-v), 0);
      return dot / Math.max(1e-6, distance(a,b)*distance(b,c));
    }
    const floor = Math.min(p[31][1],p[32][1]);
    const pelvis = (Math.max(0,p[23][1]-floor) + Math.max(0,p[24][1]-floor))/2;
    const knees = [cosine(23,25,27),cosine(24,26,28)];
    const hips = [cosine(11,23,25),cosine(12,24,26)];
    const elbows = [distance(13,25),distance(14,26)];
    return Float32Array.of(pelvis,dy(25,26),dy(27,28),distance(27,28),distance(25,26),
      Math.min(...knees),Math.max(...knees),Math.min(...hips),Math.max(...hips),
      Math.min(...elbows),Math.max(...elbows),dy(11,12));
  }

  // Conv1d 두 층. PyTorch 가중치는 출력 채널, 입력 채널, 시간 순이다.
  function conv(x, {weight,bias}) {
    const pad = (weight[0][0].length-1)/2;
    return x.map((_,t) => {
      const frame = new Float32Array(bias.length);
      for (let out=0; out<bias.length; ++out) {
        let z=bias[out];
        const w = weight[out];
        for (let c=0; c<w.length; ++c) {
          const k=w[c];
          for (let j=0; j<k.length; ++j) {
            const i=t+j-pad;
            if (i>=0 && i<x.length) z+=x[i][c]*k[j];
          }
        }
        frame[out]=Math.max(z,0);
      }
      return frame;
    });
  }
  function predict(x, model) {
    const h=conv(conv(x,model[0]),model[1]);
    const pooled=h[0].map((_,i)=>h.reduce((a,row)=>a+row[i],0)/h.length);
    const logits=model[2].weight.map((w,i)=>w.reduce((a,v,j)=>a+v*pooled[j],model[2].bias[i]));
    const exp=logits.map(z=>Math.exp(z-Math.max(...logits)));
    const sum=exp.reduce((a,b)=>a+b);
    return exp.map(v=>v/sum);
  }
  function displayPose(p) {
    const floor=Math.min(p[31][1],p[32][1]);
    const head=p[7].map((v,i)=>(v+p[8][i])/2);
    const joints=[11,12,13,14,15,16,23,24,25,26,27,28,31,32];
    return [head,...joints.map(i=>p[i])].map(([x,y,z])=>[x,y-floor,z]);
  }
  function classify(raw, model, offset=0) {
    if(raw.length<30)throw Error('전신이 1초 이상 보이는 영상을 선택하세요.');
    const n=30+15*Math.floor((raw.length-30)/15);
    const pose=[],mm=[],x=[],k=[];
    for(const frame of raw.slice(0,n)) {
      const p=frame.map(([x,y,z])=>[x,-y,z]);
      const row=features(p);
      x.push(row);
      pose.push(displayPose(p));
      mm.push([9,4,1,2].map(i=>Math.round(row[i]*1000)));
    }
    for(let i=0;i+30<=x.length;i+=15)k.push(predict(x.slice(i,i+30),model));
    const mean=k[0].map((_,c)=>k.reduce((a,row)=>a+row[c],0)/k.length);
    const top=k.reduce((a,b)=>Math.max(...b)>Math.max(...a)?b:a);
    return {group:'new',y:null,pose,mm,k,mean,top,offset};
  }

  // 매 영상마다 추적 상태를 새로 만든다. 이전 영상의 마지막 자세를 이어 쓰지 않는다.
  let resources;
  async function loadResources() {
    if (!window.DecompressionStream)throw Error('최신 Chrome 또는 Edge에서 열어 주세요.');
    const pack=JSON.parse(document.getElementById('poseAssets').textContent);
    const urls=[];
    async function bytes(name) {
      const compressed=atob(pack[name]);
      const buf=new Uint8Array(compressed.length);
      for(let i=0;i<buf.length;i++)buf[i]=compressed.charCodeAt(i);
      const source=new Blob([buf]).stream().pipeThrough(new DecompressionStream('gzip'));
      return new Uint8Array(await new Response(source).arrayBuffer());
    }
    async function url(name,type='text/javascript') {
      const value=URL.createObjectURL(new Blob([await bytes(name)],{type}));
      urls.push(value);
      return value;
    }
    try {
      const {PoseLandmarker}=await import(await url('vision_bundle.mjs'));
      const files={wasmLoaderPath:await url('vision_wasm_internal.js'),
                   wasmBinaryPath:await url('vision_wasm_internal.wasm','application/wasm')};
      const data=await bytes('pose_landmarker_full.task');
      return {PoseLandmarker,files,data};
    } catch(err) {
      urls.forEach(u=>URL.revokeObjectURL(u));
      throw err;
    }
  }
  async function newDetector() {
    if (!document.createElement('canvas').getContext('webgl2'))
      throw Error('WebGL 2를 켠 Chrome 또는 Edge에서 열어 주세요. Python 실행도 가능합니다.');
    try {
      resources ??= await loadResources();
      const {PoseLandmarker,files,data}=resources;
      return await PoseLandmarker.createFromOptions(files,{
        baseOptions:{modelAssetBuffer:data.slice(),delegate:'CPU'},
        runningMode:'VIDEO',numPoses:1,outputSegmentationMasks:false
      });
    } catch(e) {
      console.error(e);
      throw Error('관절 추출기를 불러오지 못했습니다. 최신 Chrome 또는 Edge에서 다시 열어 주세요.');
    }
  }

  function seek(video,t) {
    return new Promise((resolve,reject)=>{
      function finish(error) {
        clearTimeout(timer);
        video.removeEventListener('seeked',done);
        video.removeEventListener('error',fail);
        if(error)reject(error); else resolve();
      }
      const done=()=>finish();
      const fail=()=>finish(Error('영상 프레임을 읽을 수 없습니다. H.264 MP4로 변환해 주세요.'));
      const timer=setTimeout(fail,12000);
      video.addEventListener('seeked',done);
      video.addEventListener('error',fail);
      video.currentTime=t;
    });
  }
  function interpolate(frames,first,last) {
    let prev=first;
    for(let i=first+1;i<=last;i++) {
      if(!frames[i])continue;
      if(i-prev-1>6)throw Error('0.2초 넘게 전신이 보이지 않습니다. 몸이 가려지지 않은 부분으로 다시 시도하세요.');
      for(let j=prev+1;j<i;j++){
        const t=(j-prev)/(i-prev);
        frames[j]=frames[prev].map((p,k)=>p.map((v,c)=>v+t*(frames[i][k][c]-v)));
      }
      prev=i;
    }
    return frames.slice(first,last+1);
  }
  async function evaluate(video,model,progress,signal) {
    const detector=await newDetector();
    const canvas=document.createElement('canvas');
    const scale=Math.min(1,960/Math.max(video.videoWidth,video.videoHeight));
    canvas.width=Math.round(video.videoWidth*scale);
    canvas.height=Math.round(video.videoHeight*scale);
    const ctx=canvas.getContext('2d',{alpha:false});
    const n=Math.floor(video.duration*30+1e-6);
    let first=-1,last=-1;
    const frames=[];
    try {
      for(let i=0;i<n;i++) {
        if(signal.aborted)throw new DOMException('평가 중단','AbortError');
        await seek(video,(i+.4)/30);
        if(signal.aborted)throw new DOMException('평가 중단','AbortError');
        ctx.drawImage(video,0,0,canvas.width,canvas.height);
        const result=detector.detectForVideo(canvas,Math.round(i*1000/30));
        const p=result.worldLandmarks[0];
        if(p && p.length===33 && p.every(pt=>[pt.x,pt.y,pt.z].every(Number.isFinite))){
          if(first===-1)first=i;
          last=i;frames[i]=p.map(pt=>[pt.x,pt.y,pt.z]);
        }
        if(i%3===0 || i===n-1) progress(i+1,n);
      }
      if(first===-1 || last===first)throw Error('한 사람의 전신이 보이는 영상을 사용하세요.');
      return classify(interpolate(frames,first,last),model,first/30);
    } finally {
      detector.close();
      if(!signal.aborted)video.currentTime=0;
    }
  }
  return {evaluate,classify};
})();
