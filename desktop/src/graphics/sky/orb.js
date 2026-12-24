// Procedural voice visualizer. No network access, audio device access or app state ownership.
// Geometry and animation are independent of the demo controller.
const TAU = 2 * Math.PI
const clamp = v => Math.max(0, Math.min(1, v))
const smooth = v => (v=clamp(v), v*v*(3-2*v))
const ease = (from,to,duration,dt) => from+(to-from)*(1-Math.exp(-dt/duration))
const states = ['ready','listening','thinking','speaking','executing','complete','muted','error','offline','approval']
const vertex = `#version 300 es
precision highp float;
layout(location = 0) in vec3 dir;
uniform float time, layer, energy, band, shift, tap, reveal, persona, work, mode, scan;
uniform float lowBand, midBand, highBand, listenAmt, speakAmt, onset;
uniform float x, y;
out vec3 coord, world;
out float flow, winding;
mat2 rot(float a){ float c=cos(a), s=sin(a);return mat2(c,s,-s,c);}
void main(){
    float t = time;
    float pSmooth = smoothstep(0., 1., persona);
    vec3 p = dir;
    p.xy = rot(mix(.18, .25, pSmooth)*sin(t*mix(.36, .45, pSmooth)) + .70*layer + x*.22) * p.xy;
    p.yz = rot(mix(.34, .44, pSmooth)*cos(t*.33 + layer) + y*.37) * p.yz;
    p.xz = rot(t*mix(.20, .26, pSmooth) + layer*1.8) * p.xz;
    vec3 u = p + mix(.29, .35, pSmooth)*sin(2.5*p.zxy+vec3(.71,-.4,.5)*t + layer);
    vec3 v = sin(3.4*u.zxy + vec3(.65,.6,-.45)*t);
    float f = dot(v, vec3(.5,.38,.45));
    vec3 w = sin(4.2*u + v*1.58 - t*.61);
    float k = dot(w, vec3(.46,.38,.33));
    float rRad = length(dir.xy);
    float listenRipple = sin(mix(13.5, 10.2, pSmooth)*rRad + abs(shift)*1.08 + dir.y*2.1 + f*1.8);
    float speakWave = sin(mix(11.8, 8.8, pSmooth)*rRad - shift + dir.y*2.1 + f*1.8);
    float voiceSum = listenAmt + speakAmt;
    float dirWave = voiceSum > .001
      ? (listenAmt * listenRipple + speakAmt * speakWave) / voiceSum
      : sin(mix(11.5, 8.8, pSmooth)*dir.z - shift + dir.y*2.5 + f*2.);
    float fineRipple = sin(mix(23.5, 18.0, pSmooth)*rRad + (listenAmt - speakAmt)*shift*1.15 + k*4.2);
    float impulse = sin(15.*dir.z - 11.*tap + .5*k) * exp(-3.3*tap);
    float drift = mix(0.013, 0.019, pSmooth)*sin(mix(1.26, 1.58, pSmooth)*t) + mix(.007, .011, pSmooth)*sin(mix(.62, .78, pSmooth)*t+2.);
    float voiceExpand = lowBand * (speakAmt*mix(.046, .058, pSmooth) + listenAmt*mix(.024, .034, pSmooth));
    float coreGather = layer * (-listenAmt*(.034*midBand + .020*energy) + speakAmt*(.032*midBand + .022*onset));
    float rr= 0.92 - layer*mix(.106, .118, pSmooth) + drift - work*mix(.055, .042, pSmooth) + voiceExpand + coreGather;
    rr += (mix(.058, .072, pSmooth) + mix(.038, .048, pSmooth)*energy + .026*midBand + layer*mix(.078, .093, pSmooth))*f + (mix(.020, .036, pSmooth)+.017*layer)*k;
    rr += energy*(mix(.041, .038, pSmooth)*dirWave + mix(.034, .042, pSmooth)) + .053*impulse + .020*highBand*fineRipple + .018*band*sin(k*6.+.4*t) + speakAmt*onset*mix(.016, .022, pSmooth);
    vec3 pos = dir*rr;
    if(layer>.5) {
        float ribbonMod = 1. + .22*midBand*(listenAmt + speakAmt);
        pos.y = pos.y*mix(.44, .49, pSmooth) + ribbonMod*mix(.22, .26, pSmooth)*sin(3.8*pos.x+pos.z*1.3+t*.61+layer*2.) + ribbonMod*mix(.16, .20, pSmooth)*sin(1.6*pos.z+.67*t);
        pos.x *= 1.04 + .03*lowBand*speakAmt - .025*midBand*listenAmt;
    }
    pos.xy = rot(.18 + mix(.21, .28, pSmooth)*sin(.31*t) + -.72+.40*layer + pos.y*layer*.52 + x*.15) * pos.xy;
    pos.yz = rot(.27*layer*sin(.6*t) + y*.15) * pos.yz;
    pos.xy += vec2(.032,.019)*v.xy;
    pos.xy = rot((1.-reveal)*(1.8+pos.z*.65))*pos.xy;
    coord = p;
    flow = f;
    winding = k;
    world = pos;
    gl_Position = vec4(pos.xy * (.602 * reveal) * (1.+pos.z*.052),0.,1.);
}`
const fragment = `#version 300 es
precision highp float;
in vec3 coord, world;
in float flow, winding;
uniform float time, layer, energy, band, shift, persona, mode, scan;
uniform float lowBand, midBand, highBand, listenAmt, speakAmt, onset;
out vec4 result;
float line(float f, float width){
    float w=max(fwidth(f),.001);
    return (1.0-smoothstep(0., width+w,abs(f))) * min(1.,width/w*2.);
}
void main(){
    vec3 n = normalize(cross(dFdx(world), dFdy(world)));
    float edge = 1.-abs(n.z);
    float graz = pow(edge,3.);
    float t = time*.65;
    float l = layer;
    vec3 p = coord;
    float facing = .53+.47*smoothstep(-.8,.45,world.z);
    float lit = .5+.5*sin(4.4*p.x+2.8*p.y+time*.7+flow*1.9);
    float f = .4*flow+.13*winding+1.22*p.y-.18*p.x+.1*sin(5.*p.z+t);
    float angle = 2.5*(f+ .14*sin(2.*f+4.1*p.x -t)+.07*sin(5.*p.z+3.3*flow+t*.8));
    float field = sin(angle);
    float fine = sin(47.*angle + 1.45*sin(p.x*15.+p.z*12.+t));
    float fineFade = 1.-smoothstep(.42,2.9,fwidth(angle*47.));
    float trail = smoothstep(.08,.99,field);
    float ridge = line(field,.033);
    float glow = exp(-5.8*abs(field));
    float facingLight = .22+.78*lit;
    float fresnelAudio = 1. + speakAmt*(.22*energy + .18*onset + .10*highBand) + listenAmt*(.14*midBand + .10*highBand);
    float fill = (.018+.112*trail+.19*glow+.151*edge+.49*graz*fresnelAudio) * facingLight;
    float threads = fineFade*(.5+.5*fine)*(.02+.117*trail+.052*glow)*(1. + .35*highBand*(listenAmt+speakAmt));
    float silk = (.16*glow + .14*ridge + .016*trail + .55*graz*fresnelAudio + threads) * (.16+.84*lit);
    float sheen = .55*pow(edge,5.)*facingLight*fresnelAudio + .086*ridge*lit + .16*threads + .084*glow*lit;
    float d = length(world.xy);
    float pSmooth = smoothstep(0., 1., persona);
    float inRipple = pow(.5+.5*cos(mix(18.5, 14.0, pSmooth)*d + abs(shift)*1.08 + flow*.32), mix(8.5, 5.8, pSmooth));
    float listenSignal = listenAmt * (energy*(inRipple*.125 + .032) + (.042*energy + .075*midBand)*exp(-6.2*d*d));
    float outPulse = pow(.5+.5*cos(mix(16.0, 11.5, pSmooth)*d - shift + flow*.38), mix(10.5, 6.2, pSmooth));
    float speakSignal = speakAmt * (energy*(outPulse*.158 + .042) + (.045*energy + .11*onset)*exp(-4.2*d));
    float speak = listenSignal + speakSignal;
    float sweep = scan*exp(-36.*abs(d-mode));
    float factor = facing*(.92-.06*l);
    vec3 signal = vec3(fill + speak +.25*sweep, silk + .68*speak+.21*sweep,sheen+.12*highBand*(listenAmt+speakAmt)+.105*sweep);
    result=vec4(signal*factor,1.);
}`
const quadV=`#version 300 es
precision highp float;
out vec2 uv;
void main(){
    vec2 p=vec2(float((gl_VertexID<<1)&2),float(gl_VertexID&2));
    uv=p;
    gl_Position=vec4(p*2.-1.,0.,1.);
}`
const toneF=`#version 300 es
precision highp float;
uniform sampler2D tex;
uniform float persona, opacity, muted, error, flash, energy, lod, violet, emerge;
uniform float listenAmt, speakAmt, onset;
in vec2 uv;
out vec4 outColor;
void main(){
    vec3 m = texture(tex,uv).rgb;
    vec3 glow = .41*textureLod(tex,uv,2.+lod).rgb+.35*textureLod(tex,uv,4.+lod).rgb+.24*textureLod(tex,uv,5.+lod).rgb;
    float value=m.r+.55*glow.r;
    float light=m.g + .49*glow.g;
    float detail=m.b;
    float rad = length(uv - .5);
    float coreReveal = mix(1., 1. - smoothstep(0., .44, rad), emerge);
    float k = clamp(smoothstep(0.,1., persona) + emerge * (persona - .5) * .35 * coreReveal, 0., 1.);
    float tint=.5+.5*sin(6.*uv.x+5.*uv.y +m.g*2.);
    vec3 base=mix(vec3(.028,.122,1.0),vec3(.91,.045,.46),k);
    vec3 neon=mix(vec3(.025,.645,1.08),vec3(1.24,.31,.52),k);
    vec3 high=mix(vec3(.57,1.12,1.26),vec3(1.53,.88,1.32),k);
    base += mix(vec3(.08,.002,-.03),vec3(-.52,.035,.55),k)*tint;
    // Intermediate deep violet bridge during 300-700ms transformation phase
    float v = clamp(violet, 0., 1.);
    base = mix(base, vec3(.29, .055, .79), v * .82);
    neon = mix(neon, vec3(.52, .20, 1.06), v * .76);
    high = mix(high, vec3(.98, .66, 1.38), v * .65);
    vec3 rgb = base*value*1.45 + neon*light*.9 + high*detail*1.95;
    rgb += high*(.28*pow(light,2.)+.38*detail*light);
    float audioGlow = speakAmt*(energy*.14 + onset*.10)*exp(-4.2*rad) + listenAmt*(energy*.08)*exp(-6.2*rad);
    rgb += high*(flash * exp(-8.*rad) + audioGlow);
    rgb *= 1.+energy*.14 + speakAmt*onset*.05;
    rgb = 1.-exp(-rgb*1.27);
    rgb = mix(rgb,rgb*vec3(1.12,.58,.24)+rgb.bgr*vec3(.61,0.,0.),error);
    rgb = mix(rgb,vec3(dot(rgb,vec3(.24,.61,.15)))*.65,muted);
    float a=clamp(max(max(rgb.r,rgb.g),rgb.b)+m.r*.94,0.,1.);
    outColor=vec4(rgb,a)*opacity*(1.-smoothstep(.401,.495,max(abs(uv.x-.5),abs(uv.y-.5))));
}`
function geometry(rows=112,cols=192) {
  const points=[],indices=[]
  for(let i=0;i<=rows;i++){
    const v=i*Math.PI/rows
    for(let j=0;j<=cols;j++){
      const u=j*TAU/cols
      points.push(Math.sin(v)*Math.cos(u),Math.cos(v),Math.sin(v)*Math.sin(u))
      if(i<rows&&j<cols){
        const a=i*(cols+1)+j,b=a+cols+1
        indices.push(a,b,b+1,b+1,a+1,a)
      }
    }
  }
  return [new Float32Array(points),new Uint16Array(indices)]
}
function buildGL(el){
  const g=el.getContext('webgl2',{alpha:true,premultipliedAlpha:true,antialias:false,depth:false,stencil:false,preserveDrawingBuffer:false})
  if(!g)throw Error('WebGL 2 unavailable')
  const trash=[]
  function program(v,f){
    const pr=g.createProgram()
    for(const [s,type] of [[v,g.VERTEX_SHADER],[f,g.FRAGMENT_SHADER]]){
      const sh=g.createShader(type)
      g.shaderSource(sh,s);g.compileShader(sh)
      if(!g.getShaderParameter(sh,g.COMPILE_STATUS))throw Error(g.getShaderInfoLog(sh))
      g.attachShader(pr,sh);g.deleteShader(sh)
    }
    g.linkProgram(pr)
    if(!g.getProgramParameter(pr,g.LINK_STATUS))throw Error(g.getProgramInfoLog(pr))
    const loc={}
    for(let i=0;i<g.getProgramParameter(pr,g.ACTIVE_UNIFORMS);i++){
      const n=g.getActiveUniform(pr,i).name
      loc[n]=g.getUniformLocation(pr,n)
    }
    trash.push(()=>g.deleteProgram(pr))
    return {use(){g.useProgram(pr)}, set(key,num){g.uniform1f(loc[key],num)}}
  }
  const shell=program(vertex,fragment),tone=program(quadV,toneF)
  const vao=g.createVertexArray()
  g.bindVertexArray(vao)
  const [verts,inds]=geometry()
  function buffer(type,values){
    const b=g.createBuffer()
    g.bindBuffer(type,b);g.bufferData(type,values,g.STATIC_DRAW)
    trash.push(()=>g.deleteBuffer(b))
  }
  buffer(g.ARRAY_BUFFER,verts);buffer(g.ELEMENT_ARRAY_BUFFER,inds)
  g.vertexAttribPointer(0,3,g.FLOAT,false,0,0);g.enableVertexAttribArray(0)
  g.bindVertexArray(null)
  const texture=g.createTexture()
  g.bindTexture(g.TEXTURE_2D,texture)
  g.texParameteri(g.TEXTURE_2D,g.TEXTURE_MIN_FILTER,g.LINEAR_MIPMAP_LINEAR)
  g.texParameteri(g.TEXTURE_2D,g.TEXTURE_MAG_FILTER,g.LINEAR)
  g.texParameteri(g.TEXTURE_2D,g.TEXTURE_WRAP_S,g.CLAMP_TO_EDGE)
  g.texParameteri(g.TEXTURE_2D,g.TEXTURE_WRAP_T,g.CLAMP_TO_EDGE)
  const dest=g.createFramebuffer()
  trash.push(()=>{g.deleteVertexArray(vao);g.deleteTexture(texture);g.deleteFramebuffer(dest)})
  let size=0
  return {
    render(u){
      if(g.isContextLost())return
      g.bindTexture(g.TEXTURE_2D,texture)
      g.bindFramebuffer(g.FRAMEBUFFER,dest)
      if(size!==el.width){
        size=el.width
        g.texImage2D(g.TEXTURE_2D,0,g.RGBA8,size,size,0,g.RGBA,g.UNSIGNED_BYTE,null)
        g.framebufferTexture2D(g.FRAMEBUFFER,g.COLOR_ATTACHMENT0,g.TEXTURE_2D,texture,0)
      }
      g.viewport(0,0,size,size)
      g.clearColor(0,0,0,0);g.clear(g.COLOR_BUFFER_BIT)
      shell.use()
      g.enable(g.BLEND);g.blendFunc(g.ONE,g.ONE)
      g.bindVertexArray(vao)
      for(const n of ['time','energy','band','shift','tap','reveal','persona','work','mode','scan','lowBand','midBand','highBand','listenAmt','speakAmt','onset','x','y']) shell.set(n,u[n])
      if(u.reveal>.001) for(let i=0;i<3;i++){
        shell.set('layer',i)
        g.drawElements(g.TRIANGLES,inds.length,g.UNSIGNED_SHORT,0)
      }
      g.disable(g.BLEND);g.bindVertexArray(null)
      g.bindFramebuffer(g.FRAMEBUFFER,null)
      g.generateMipmap(g.TEXTURE_2D)
      tone.use()
      tone.set('lod',Math.log2(size/768))
      for(const n of ['persona','opacity','muted','error','flash','energy','violet','emerge','listenAmt','speakAmt','onset'])tone.set(n,u[n])
      g.drawArrays(g.TRIANGLES,0,3)
    },
    dispose(){for(const f of trash)f();g.useProgram(null)}
  }
}

// The host supplies normalized RMS, FFT bands, and speech metrics from its active audio engine.
// Spring-damped interpolation ensures sub-100ms responsiveness with smooth decay and state safety.
function dynamics(initial = {}){
  const MORPH_DURATION = 1.38
  let personality= initial.personality==='friday'?1:0, state='ready', executing=false, dockTarget=initial.docked?1:0, age=10, intro=0, clock=0
  let aimX=0,aimY=0,mic=0,tts=0,treble=0,ampAge=1, wave=0, tap=20, oldVoice=0
  let inLow=0,inMid=0,inHigh=0,inOnset=0,inSpeech=0,inSilenceMs=0,lastSeq=0
  let morphActive=false, morphTime=0, morphFrom=personality, morphTo=personality, morphRippleFired=false
  const u={time:.95,energy:0,band:0,shift:0,tap:10,reveal:1,persona:personality,
    work:0,mode:0,scan:0,x:0,y:0,opacity:1,muted:0,error:0,flash:0,think:0,listen:0,
    say:0,success:0,approval:0,progress:null,stars:true,reduced:false,clock:0,spin:0,
    violet:0,emerge:0,morph:0,dock:dockTarget,dockTarget:dockTarget,lowBand:0,midBand:0,highBand:0,listenAmt:0,speakAmt:0,onset:0}
  const vel={energy:0,lowBand:0,midBand:0,highBand:0,onset:0}
  function clearAudio(){
    mic=tts=treble=inLow=inMid=inHigh=inOnset=inSpeech=0;inSilenceMs=0;ampAge=1
  }
  function update(o){
    if(o.personality!==undefined){
      const nextP = o.personality==='friday'?1:0
      if(nextP !== personality){
        personality = nextP
        if(u.reduced){
          morphActive = false
          u.persona = nextP
          u.violet = 0; u.emerge = 0; u.morph = 0
        }else{
          // Smooth retarget without black frames or restarting from scratch on rapid switches
          morphFrom = u.persona
          morphTo = nextP
          morphTime = morphActive ? Math.min(morphTime, .25) : 0
          morphActive = true
          morphRippleFired = false
        }
      }
    }
    if(o.executing!==undefined)executing=!!o.executing
    if(o.docked!==undefined)dockTarget=o.docked?1:0
    if(o.state!==undefined&&o.state!==state&&states.includes(o.state)){
      state=o.state;age=0
      clearAudio();lastSeq=0;u.progress=null
      if(state==='muted'||state==='offline'){
        vel.energy=vel.lowBand=vel.midBand=vel.highBand=vel.onset=0
      }
      if(state==='complete')tap=0
    }
    if(o.progress!==undefined)u.progress=Number.isFinite(o.progress)?clamp(o.progress):null
    if(o.stars!==undefined)u.stars=!!o.stars
    if(o.reduced!==undefined)u.reduced=!!o.reduced
  }
  update(initial)
  const blend=(prop,value,dt,d=.22)=>{u[prop]=ease(u[prop],value,d,u.reduced?10:dt)}
  function spring(prop,target,omega,zeta,dt){
    if(u.reduced){u[prop]=0;vel[prop]=0;return}
    const maxStep=.0167
    let rem=dt, cur=u[prop], v=vel[prop]
    while(rem>0){
      const h=Math.min(maxStep,rem)
      const acc=omega*omega*(target-cur)-2*zeta*omega*v
      v+=acc*h
      cur+=v*h
      rem-=h
    }
    if(cur<0){cur=0;if(v<0)v=0}else if(cur>1){cur=1;if(v>0)v=0}
    u[prop]=cur;vel[prop]=v
  }
  function advance(delta){
    const dt=Math.min(.08,Math.max(0,delta))
    const still=u.reduced
    intro+=dt;age+=dt;tap+=dt;ampAge+=dt
    if(!still)clock+=dt
    const reduce=state==='muted'||state==='offline'

    // 4-stage 1.38s continuous personality transformation:
    // 0-300ms contract/gather -> 300-700ms violet transition & speed surge ->
    // 700-1100ms center emergence -> 1100-1500ms expand + subtle outward ripple
    let morphContract = 0, morphSpeed = 0, morphFlash = 0
    if(morphActive && !still){
      morphTime += dt
      const mt = morphTime
      if(mt >= MORPH_DURATION){
        morphActive = false
        u.persona = morphTo
        u.violet = 0
        u.emerge = 0
        u.morph = 0
      }else{
        u.morph = 1
        // Phase 1 (0..0.30s): gather & contract; releases across 0.70..1.38s
        const gatherIn = smooth(mt / .30)
        const gatherOut = 1 - smooth((mt - .68) / .64)
        morphContract = gatherIn * gatherOut
        // Phase 2 (0.30..0.70s peak ~0.50s): deep violet passage + internal energy acceleration
        const violetBell = Math.sin(clamp((mt - .22) / .64) * Math.PI)
        u.violet = violetBell * violetBell
        morphSpeed = 1.65 * Math.sin(clamp((mt - .20) / .78) * Math.PI)
        // Phase 3 (0.70..1.10s): new personality colour emerges smoothly from centre
        u.emerge = smooth((mt - .65) / .22) * (1 - smooth((mt - 1.05) / .33))
        morphFlash = .55 * Math.exp(-((mt - .82) ** 2) / .035)
        // Continuous persona interpolation weighted across 0.25..1.15s
        const pProg = smooth((mt - .12) / 1.08)
        u.persona = morphFrom + (morphTo - morphFrom) * pProg
        // Phase 4 (1.10..1.38s): release subtle outward energy ripple once
        if(mt >= 1.10 && !morphRippleFired){
          morphRippleFired = true
          tap = 0
        }
      }
    }else{
      morphActive = false
      blend('persona',personality,dt,.24)
      u.violet = 0; u.emerge = 0; u.morph = 0
    }

    const activeWork = +(state==='executing' || (executing && state!=='error' && !reduce))
    blend('dock',dockTarget,dt,.14)
    u.dockTarget = dockTarget
    blend('work',activeWork,dt)
    blend('think',+(state==='thinking'),dt)
    blend('listen',+(state==='listening'),dt,.14)
    blend('say',+(state==='speaking'),dt,.15)
    blend('approval',+(state==='approval'),dt)
    blend('muted',+reduce,dt)
    blend('error',+(state==='error'),dt)
    blend('x',still?0:aimX,dt,.26)
    blend('y',still?0:aimY,dt,.26)

    const pNorm = u.persona
    const activeVoice = state==='listening'||state==='speaking'
    const rawTarget = (ampAge>.23||still||!activeVoice) ? 0 : (state==='listening' ? mic : tts)
    const pauseAtten = (rawTarget>0 && inSilenceMs>180) ? 1 - smooth((inSilenceMs-180)/520)*.62 : 1
    const target = clamp(rawTarget * pauseAtten)
    const bScale = rawTarget > .001 ? clamp(target / rawTarget) : 0
    const lowTarget = target>0 ? clamp(inLow * bScale) : 0
    const midTarget = target>0 ? clamp(inMid * bScale) : 0
    const highTarget = target>0 ? clamp(inHigh * bScale) : 0
    const onsetTarget = target>0 ? clamp(inOnset * bScale) : 0

    // Personality-tuned spring dynamics: JARVIS precise & crisp, FRIDAY fluid & organic
    const omegaE = target>u.energy ? (25.5 - 3.0*pNorm) : (12.5 - 1.8*pNorm)
    const zetaE = target>u.energy ? (.86 - .08*pNorm) : (.96 - .05*pNorm)
    spring('energy', target, omegaE, zetaE, dt)
    spring('lowBand', lowTarget, 21.0 - 2.5*pNorm, .88 - .08*pNorm, dt)
    spring('midBand', midTarget, 23.5 - 3.0*pNorm, .85 - .08*pNorm, dt)
    spring('highBand', highTarget, 27.5 - 3.5*pNorm, .86 - .08*pNorm, dt)
    spring('onset', onsetTarget, 28.0 - 4.5*pNorm, .82 - .07*pNorm, dt)
    blend('band', still||ampAge>.23||!target ? 0 : treble, dt, .09)

    u.listenAmt = u.listen
    u.speakAmt = u.say
    oldVoice=state==='speaking'?1:state==='listening'?-1:oldVoice
    if(!still)wave+=dt*(3.8 + 7.2*u.energy + 2.2*u.midBand)*oldVoice
    u.clock=clock;u.state=state;u.shift=wave;u.tap=still?20:tap
    u.success=state==='complete'&&!still?1-smooth((age-.2)/1.0):0
    u.ring=still?1:clamp(tap/.96)
    if(!still){
      u.spin+=dt*(.6+1.55*u.work+1.7*u.think + morphSpeed*.9)
      const baseRate = .34 + .18*u.persona // JARVIS calm & deliberate (.34), FRIDAY flowing (.52)
      u.time+=dt*(baseRate + .27*u.listen + .22*u.say + .36*u.energy + .18*u.midBand +
          1.12*u.think + .75*u.work + morphSpeed)*(1-.7*u.muted)
    }
    const a=still?4:intro
    u.open=a
    u.mode=(clock*.57%1.4)-.12
    u.scan=u.work
    u.reveal=(.02+.98*smooth((a-.27)/1.09)+.042*Math.exp(-((a-1.28)**2)/.052))*
      (1 - .13*morphContract - .125*u.think - .105*u.muted)
    u.opacity=smooth((a-.1)/.65)
    u.flash=1.67*Math.exp(-((a-.96)**2)/.046) + morphFlash + u.success*.46
    u.age=age
    return u
  }
  return {advance,update,
    audio(a,b,h=0,m=null){
      if(m && typeof m.seq==='number'){
        if(m.seq>0 && m.seq<lastSeq && m.source!=='idle')return
        lastSeq = m.source==='idle' ? 0 : m.seq
      }
      if(state==='muted'||state==='offline'||state==='error'){
        clearAudio();return
      }
      mic=clamp(Number(a)||0)
      tts=clamp(Number(b)||0)
      const hasVal = (state==='listening' && mic>0) || (state==='speaking' && tts>0)
      treble=clamp(Number(h)||0)
      const base=state==='listening'?mic:state==='speaking'?tts:0
      inLow = m && typeof m.low==='number' ? clamp(m.low) : base*.75
      inMid = m && typeof m.mid==='number' ? clamp(m.mid) : base*.85
      inHigh = m && typeof m.high==='number' ? clamp(m.high) : (treble>0 ? treble : base*.40)
      inOnset = m && typeof m.delta==='number' ? clamp(m.delta) : Math.max(0, base - u.energy)
      inSpeech = m && typeof m.speech==='number' ? clamp(m.speech) : (hasVal ? 1 : 0)
      inSilenceMs = m && typeof m.silence_ms==='number' ? Math.max(0, m.silence_ms) : 0
      if(hasVal){ampAge=0}else{ampAge=1}
    },
    point(x,y){aimX=x;aimY=y},pulse(){tap=0},replay(){intro=0;tap=20}}
}

function makeField(){
  let seed=872136
  function rnd(){ seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296 }
  const stars=Array.from({length:1600},()=>[rnd(),rnd(),rnd(),rnd()*TAU,rnd()])
  const dust=Array.from({length:840},()=>[rnd()*TAU, rnd(),rnd(),rnd(),rnd()])
  const hue=(u,dim=false)=>{
    const f=u.persona, v=u.violet||0, e=Math.max(u.error,u.approval)
    if(e>.5)return '255,183,105'
    if(u.muted>.6)return '168,178,201'
    let r = dim ? 27+149*f : 111+144*f
    let g = dim ? 76-36*f : 201-46*f
    let b = dim ? 228-66*f : 255-37*f
    if(v > .01){
      const vr = dim ? 92 : 165, vg = dim ? 22 : 95, vb = dim ? 196 : 255
      r = r*(1-v) + vr*v; g = g*(1-v) + vg*v; b = b*(1-v) + vb*v
    }
    return Math.floor(r)+','+Math.floor(g)+','+Math.floor(b)
  }
  function halo(c,x,y,r,rgb,strength){
    if(strength<.002||r<.5)return
    const g=c.createRadialGradient(x,y,0,x,y,r)
    g.addColorStop(0,'rgba('+rgb+','+clamp(strength)+')')
    g.addColorStop(.42,'rgba('+rgb+','+clamp(strength*.34)+')')
    g.addColorStop(1,'rgba('+rgb+',0)')
    c.fillStyle=g;c.fillRect(x-r,y-r,r*2,r*2)
  }
  function gleam(c,x,y,r,col,strength=1){
    halo(c,x,y,r*2,col,.17*strength)
    c.save();c.translate(x,y)
    c.fillStyle='rgba('+col+','+clamp(strength)+')'
    c.beginPath()
    c.moveTo(-r,0);c.quadraticCurveTo(0,-.34,-.04,-1.3*r)
    c.quadraticCurveTo(0,-.34,r,0);c.quadraticCurveTo(0,.34,.04,1.3*r)
    c.quadraticCurveTo(0,.34,-r,0);c.fill();c.restore()
  }
  function sky(c,w,h,cx,cy,r,u){
    const col=hue(u),deep=hue(u,true),t=u.clock
    c.fillStyle='#03050a';c.fillRect(0,0,w,h)
    halo(c,cx,cy,r*3.7,deep,(.128+u.energy*.042+u.lowBand*.025)*smooth(u.open/.8))
    halo(c,cx,cy,r*(1.94+.24*u.energy+.10*u.onset),deep,(.39+u.energy*.15+u.onset*.08+u.flash*.18)*smooth(u.open/.78))
    if(!u.stars)return
    const count=Math.min(stars.length,Math.floor(w*h/1330))
    const start=.12+.88*smooth(u.open/.95)
    for(let i=0;i<count;i++){
      const [a,b,s,k,j]=stars[i]
      const x=(a*(w+28)-14+u.x*11*s+Math.sin(t*.069+k)*s*3)
      const y=(b*(h+28)-14+u.y*11*s+Math.cos(t*.09+k)*s*4)
      const bright=(.17+.58*s*s+.25*j)*(.78+.22*Math.cos(k+t*(.35+j*.53)))
      const alpha=bright*(.33+.67*smooth((h-y)/(.34*h)))*start
      const sz=.24+.76*s*s
      c.fillStyle=i%6===0?'rgba(255,242,230,'+alpha+')':'rgba(202,221,255,'+alpha+')'
      c.beginPath();c.arc(x,y,sz,0,TAU);c.fill()
      if(s>.966&&j>.55)gleam(c,x,y,1.6+2*j,'221,234,255',alpha*.93)
    }
  }
  function tail(c,theta,r,minor,tilt,len,col,intensity,thick,head=true){
    if(intensity<.005)return
    c.save();c.rotate(tilt)
    const a=c.globalAlpha,N=64
    for(let i=0;i<N;i++){
      const h=(i+1)/N
      c.globalAlpha=clamp(a*h*h*intensity)
      c.lineWidth=(.18+.96*h)*thick
      c.beginPath();c.strokeStyle='rgb('+col+')'
      c.ellipse(0,0,r,minor,0,theta-len*(1-i/N),theta-len*(1-h)+.004)
      c.stroke()
    }
    const x=r*Math.cos(theta),y=minor*Math.sin(theta)
    c.globalAlpha=clamp(a*intensity)
    if(head){
      halo(c,x,y,17*thick,col,.5)
      gleam(c,x,y,5.5*thick,col)
      c.fillStyle='#fff';c.beginPath();c.arc(x,y,1.65*thick,0,TAU);c.fill()
    }
    c.restore()
  }
  function overlay(c,r,u){
    const t=u.clock,f=u.persona,a=u.open,r0=r*u.reveal,col=hue(u)
    const init=smooth((a-.05)/1.31),forming=1-init
    const touch=1-smooth(u.ring), reveal=smooth((a-.73)/.75)
    c.save()
    c.globalCompositeOperation='lighter'
    if(forming>0){
      halo(c,0,0,r*(1.2-init*.55),col,.06+.45*init)
      gleam(c,0,0,r*.21,'219,242,255',.9*forming)
    }
    // Dust on curved trajectories. No random sampling during a frame.
    const count=forming>0?dust.length:420
    c.fillStyle='rgb('+col+')'
    for(let i=0;i<count;i++){
      const [ang,depth,s,k,phase]=dust[i]
      const open=smooth((a-.32*phase)/(1.1+.16*s))
      const inward=u.listen>0 ? (t*(.46 + .32*u.midBand)+phase)%1 : 0
      const outward=u.say>0 ? (u.energy*.14 + u.onset*.11)*(depth-.3) : 0
      const theta=ang + (.045+.025*s)*t+u.spin*.085 + (1-open)*(1.64+.6*k)+.26*Math.sin(t*.27+depth*11)
      const spread=(.78+.57*depth*depth+.08*s+.065*Math.sin(4*theta+t*.73))*r0
      const radius=spread+(1-open)*r*(.9+2.3*depth) + r*u.listen*(.45-inward*.59)*(.38+u.energy*.95+u.midBand*.3) + r*u.say*outward
      const amt=(1-open)*smooth(a/.3)*1.8 + (i<420 ? .72 : 0)*open*open
      const blink=(.69+.31*Math.sin(t*(.89 + 1.4*u.highBand)+k*TAU))
      c.globalAlpha=clamp(amt*(.14+k*.75)*blink*(.64+u.think+.36*u.work+.58*u.energy+.22*u.highBand))
      const x=Math.cos(theta)*radius,y=Math.sin(theta)*radius
      const sz=.55+1.04*s*s
      if(forming>.05&&depth>.3){
        c.save();c.translate(x,y);c.rotate(theta+.58)
        c.fillRect(0,0,sz+forming*depth*r*.10,sz*.6);c.restore()
      }else c.fillRect(x,y,sz,sz)
    }
    c.globalAlpha=reveal
    // Subtle listening/speaking wavefront ring; softens when task orbit is active to prevent clutter
    if(!u.reduced && (u.listen + u.say) > .01){
      const clutterScale = 1 - .35*u.work
      for(let j=0;j<2;j++){
        const p=(t*(.56 + .16*u.onset)+j*.5)%1
        const wave=u.listen*(1-p)+u.say*p
        const alpha=(u.listen+u.say)*clutterScale*Math.sin(p*Math.PI)*(.09+u.energy*.42+u.highBand*.14)
        c.strokeStyle='rgba('+col+','+clamp(alpha)+')';c.lineWidth=.72+u.energy*.95
        c.beginPath();c.arc(0,0,r*(.93+.38*wave),0,TAU);c.stroke()
      }
    }
    if(u.think>.007){
      for(let j=0;j<3;j++){
        const rot=.23*Math.sin(t*.71)+j*TAU/3
        tail(c,u.spin*1.29+j*2.1,r*1.19,r*.87,rot,1.62,col,.86*u.think,.85)
      }
    }
    if(u.work>.008){
      const known=u.progress!==null
      const arc=known?TAU*u.progress:1.88
      const tilt=known?0:(-.20-.24*f) + (.03+.08*f)*Math.sin(t*(.54+.28*f))
      const ry=known?1.25:(1.06-.12*f)
      c.save();c.rotate(tilt)
      c.strokeStyle='rgba('+col+','+(.23*u.work)+')';c.lineWidth=.9
      c.beginPath();c.ellipse(0,0,r*1.25,r*ry,0,0,TAU);c.stroke()
      if(known){
        c.lineWidth=1.75;c.strokeStyle='rgba('+col+','+(.9*u.work)+')'
        c.beginPath();c.arc(0,0,r*1.25,-Math.PI/2,arc-Math.PI/2);c.stroke()
      }
      c.restore()
      tail(c,known?arc-Math.PI/2:u.spin*1.21,r*1.25,r*ry,tilt,arc,col,u.work,1.55)
      if(!known)tail(c,u.spin*1.21+Math.PI,r*1.25,r*ry,tilt,1,col,.62*u.work,.85)
    }
    if(u.approval>.01){
      c.lineWidth=1.2;c.strokeStyle='rgba(255,190,111,'+u.approval*.62+')'
      c.beginPath();c.arc(0,0,r*1.18,0,TAU);c.stroke()
    }
    const ripple=(rr,alpha)=>{
      c.strokeStyle='rgba('+col+','+clamp(alpha)+')';c.lineWidth=1.15
      c.beginPath();c.arc(0,0,rr,0,TAU);c.stroke()
    }
    if(a<2.15)ripple(r*(.69+.93*smooth((a-.88)/1.21)),.59*(1-smooth((a-.94)/.94)))
    if(touch>0)ripple(r*(.69+.83*smooth(u.ring)),touch*.57)
    c.restore()
  }
  return {sky,overlay}
}

// Lightweight fallback retains the same controls and state transitions when WebGL is disabled.
function drawFallback(c,r,u){
  const f=u.persona,t=u.time
  const l=(a,b)=>Math.round(a*(1-f)+b*f)
  const col=(a,b,k)=>'rgba('+l(a[0],b[0])+','+l(a[1],b[1])+','+l(a[2],b[2])+','+k+')'
  const main=k=>col([25,101,255],[206,40,175],k)
  const edge=k=>col([103,216,255],[255,161,212],k)
  const R=r*u.reveal
  if(R<1)return
  c.save()
  c.globalAlpha=u.opacity*(1-u.muted*.63)
  c.rotate(.12*Math.cos(t)+u.x*.12)
  c.globalCompositeOperation='lighter'
  const g=c.createRadialGradient(0,0,0,0,0,R*1.13)
  g.addColorStop(0,main(.42));g.addColorStop(.68,main(.28));g.addColorStop(.9,edge(.29));g.addColorStop(1,edge(0))
  for(let j=0;j<=48;j++){
    const v=j/48
    c.beginPath()
    for(let i=0;i<=192;i++){
      const a=TAU*i/192
      const radial=R*(1+.059*Math.sin(3*a+t+v*3)+.037*Math.sin(5*a-.65*t)+u.energy*.08*Math.cos(6*a-u.shift))
      const x=radial*Math.cos(a)*(.96+.05*Math.sin(v*5))
      const y=radial*(Math.sin(a)*(1-.72*v)+v*.32*Math.sin(3*x/R+t*1.4+v*6))+.14*v*R*Math.sin(t/2)
      c.lineTo(x,y)
    }
    c.closePath()
    if(j===0){c.fillStyle=g;c.fill()}
    if(j===48){c.fillStyle=main(.26);c.fill()}
    c.lineWidth=j%24===0?1.52:.83
    c.strokeStyle=edge(j%24===0 ? .77 : .08+.11*(1+Math.cos(v*TAU*3)))
    c.stroke()
  }
  c.restore()
}

/** Mount in a dedicated, sized, positioned div, behind normal app controls.
 *  An optional anchor element defines the box within which the orb should fit. */
export function createOrb(host,options={}){
  const field=makeField(),motion=dynamics(options)
  const mq=window.matchMedia('(prefers-reduced-motion: reduce)')
  let reduced=options.reduced??mq.matches,followOS=options.reduced===undefined
  let active=options.visible!==false, stopped=false, paused=false, timer=0, last=0, skyLast=0, dirty=true
  let w=0,h=0,cx=0,cy=0,r=0,density=1,dim=0,ready=false,stage=options.anchor||host
  let scene=null,invalidated=true,frame=null
  function canvas(){
    const el=document.createElement('canvas')
    el.style.cssText='position:absolute;inset:0;pointer-events:none;display:block'
    el.setAttribute('aria-hidden','true');host.appendChild(el)
    return el
  }
  const bg=canvas(),fg=canvas(),fx=canvas()
  const c=bg.getContext('2d',{alpha:false}),a=fx.getContext('2d')
  function build(){
    try{scene=buildGL(fg)}catch(e){scene=null;console.warn('Using 2D voice visualization',e)}
    fg.style.display=scene?'block':'none'
    invalidated=true
  }
  build()
  function measure(){
    const box=host.getBoundingClientRect(),slot=stage.getBoundingClientRect()
    w=box.width;h=box.height
    cx=slot.left-box.left+slot.width/2;cy=slot.top-box.top+slot.height/2
    r=Math.max(1,Math.min(244,slot.width*.32,slot.height*.331))
    dim=r/.301
    density=Math.min(2,window.devicePixelRatio||1)
    const skyScale=Math.min(density,1.38)
    for(const [el,W,H,sc,max] of [[bg,w,h,skyScale,2400],[fx,w,h,density,2500],[fg,dim,dim,density,1056]]){
      const scale=Math.min(sc,max/Math.max(1,W,H))
      const pxW=Math.max(1,Math.round(W*scale)),pxH=Math.max(1,Math.round(H*scale))
      if(el.width!==pxW)el.width=pxW
      if(el.height!==pxH)el.height=pxH
      el.style.width=W+'px';el.style.height=H+'px'
    }
    fg.style.inset='auto';fg.style.left=(cx-dim/2)+'px';fg.style.top=(cy-dim/2)+'px'
    ready=slot.width>2&&slot.height>2&&w>2&&h>2
    dirty=false;invalidated=true
  }
  function wake(){
    if(!timer&&!stopped&&!paused&&active&&!document.hidden)timer=requestAnimationFrame(render)
  }
  function resize(){dirty=true;wake()}
  const ro=new ResizeObserver(resize);ro.observe(host);if(stage!==host)ro.observe(stage)
  function render(now){
    timer=0
    if(stopped||paused||document.hidden||!active)return
    if(dirty)measure()
    if(!ready)return
    const calm=frame&&['ready','muted','offline'].includes(frame.state)&&frame.tap>1.5&&frame.open>2.5&&frame.age>1.25&&!frame.morph&&Math.abs(frame.dock-frame.dockTarget)<.002
    const dt=last?(now-last)*.001:0
    if(!invalidated&&dt<(calm ? .032 : .015)){wake();return}
    last=now;frame=motion.advance(dt)
    const u=frame
    const dockScale=1 - u.dock*(1 - Math.min(.42, 48/Math.max(48,r)))
    const rEff=r*dockScale
    const yDock=u.dock*(Math.max(104, Math.min(126, h*.16)) - cy)
    const yOffset=reduced?0:.018*rEff*Math.sin(u.clock*1.3)
    const cyEff=cy+yDock+yOffset
    if(invalidated||now-skyLast>46||reduced||Math.abs(u.dock-u.dockTarget)>.002){
      skyLast=now
      c.setTransform(bg.width/w,0,0,bg.height/h,0,0)
      field.sky(c,w,h,cx,cyEff,rEff,u)
    }
    a.setTransform(fx.width/w,0,0,fx.height/h,0,0)
    a.clearRect(0,0,w,h);a.save();a.translate(cx,cyEff)
    if(scene){
      fg.style.transform='translate3d(0,'+(yDock+yOffset)+'px,0) scale('+dockScale+')'
      scene.render(u)
    }else drawFallback(a,rEff,u)
    field.overlay(a,rEff,u);a.restore()
    invalidated=false
    if(!reduced)wake()
  }
  function change(o){
    if(o.reduced!==undefined){reduced=!!o.reduced;followOS=false}
    if(o.visible!==undefined)active=!!o.visible
    motion.update({...o,reduced})
    invalidated=true
    if(!active||paused||document.hidden){cancelAnimationFrame(timer);timer=0;last=0}
    else wake()
  }
  function point(e){
    if(reduced||!ready||!active||paused)return
    const box=host.getBoundingClientRect()
    const x=(e.clientX-box.left-cx)/r, y=(e.clientY-box.top-cy)/r
    motion.point(Math.tanh(x*.7),Math.tanh(y*.7))
    if(e.type==='pointerdown'&&Math.hypot(x,y)<1.13)motion.pulse()
  }
  function leave(){motion.point(0,0)}
  function lost(e){e.preventDefault();scene=null;fg.style.display='none';change({})}
  function restored(){if(!stopped){build();change({})}}
  function vis(){change({})}
  function preference(){if(followOS) {reduced=mq.matches;change({})}}
  const io=typeof IntersectionObserver==='function'?new IntersectionObserver(entries=>{
    paused=!entries[0].isIntersecting;vis()
  }):null
  io?.observe(host)
  const events=[[window,'resize',resize],[document,'visibilitychange',vis],
    [fg,'webglcontextlost',lost],[fg,'webglcontextrestored',restored],
    [window,'pointermove',point],[window,'pointerdown',point],[window,'blur',leave],[mq,'change',preference]]
  for(const [obj,name,fn] of events)obj.addEventListener(name,fn)
  change({})
  return {
    update:change,
    audio:motion.audio,
    replay(){motion.replay();change({})},
    pulse(){motion.pulse();change({})},
    resize,
    get renderer(){return scene?'WebGL 2':'Canvas 2D'},
    dispose(){
      stopped=true;cancelAnimationFrame(timer);ro.disconnect();io?.disconnect()
      for(const [obj,name,fn] of events)obj.removeEventListener(name,fn)
      scene?.dispose();scene=null
      bg.remove();fg.remove();fx.remove()
    }
  }
}
