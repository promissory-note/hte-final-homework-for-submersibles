// Injected into the simulation page for the optional gate task.
// Front-view camera, deterministic gate approaches/corridor/oblique trajectories,
// exact 3D corner projection for YOLO boxes + ground-truth depth/azimuth.
window.__g = {
  gateInfo: [
    { x: -1.55, z: 2.0, a: -0.16, obj: null },
    { x: 0.09, z: 0.15, a: 0.24, obj: null },
    { x: 2.64, z: -1.65, a: -0.33, obj: null }
  ],

  setup() {
    const sc = document.getElementById('scene');
    sc.value = 'gates';
    sc.dispatchEvent(new Event('change', { bubbles: true }));
    this.gateInfo[0].obj = gate;
    this.gateInfo[1].obj = gate2;
    this.gateInfo[2].obj = gate3;
    return {
      scene: sc.value, view: view,
      gates: this.gateInfo.map(g => ({ pos: g.obj.position.toArray(), rotY: g.obj.rotation.y }))
    };
  },

  setWater(k) {
    const el = document.getElementById('water');
    el.value = k;
    updateConditions();
  },

  poseFromCfg(cfg, t) {
    const TAU = 2 * Math.PI;
    const u = Math.max(0, Math.min(1, t / cfg.duration));
    let eye, heading, pitch;
    if (cfg.style === 'A') {
      const g = this.gateInfo[cfg.gate];
      const d = cfg.d_start + (cfg.d_end - cfg.d_start) * u;
      const lat = cfg.lat_base + cfg.lat_a * Math.sin(TAU * cfg.lat_f * u + cfg.lat_p);
      const nx = Math.sin(g.a), nz = Math.cos(g.a);
      const tx = Math.cos(g.a), tz = -Math.sin(g.a);
      const ey = 1.2 + cfg.y_amp * Math.sin(TAU * cfg.y_f * u + cfg.y_p);
      heading = -g.a + cfg.h_amp * Math.sin(TAU * cfg.h_f * u + cfg.h_p);
      pitch = cfg.p_base + cfg.p_amp * Math.sin(TAU * cfg.p_f * u + cfg.p_p);
      eye = [g.x + nx * d + tx * lat, ey, g.z + nz * d + tz * lat];
    } else if (cfg.style === 'C') {
      const g = this.gateInfo[cfg.gate];
      const d = cfg.d + cfg.d_amp * Math.sin(TAU * cfg.d_f * u + cfg.d_p);
      const az = cfg.az_base + cfg.az_amp * Math.sin(TAU * cfg.az_f * u + cfg.az_p);
      const ang = g.a + az;
      eye = [
        g.x + Math.sin(ang) * d,
        1.2 + cfg.y_amp * Math.sin(TAU * cfg.y_f * u + cfg.y_p),
        g.z + Math.cos(ang) * d
      ];
      heading = -ang + cfg.h_amp * Math.sin(TAU * cfg.h_f * u + cfg.h_p);
      pitch = cfg.p_base + cfg.p_amp * Math.sin(TAU * cfg.p_f * u + cfg.p_p);
    } else if (cfg.style === 'B') {
      const x = cfg.x0 + (cfg.x1 - cfg.x0) * u + cfg.x_amp * Math.sin(TAU * cfg.x_f * u + cfg.x_p);
      const z = cfg.z0 + (cfg.z1 - cfg.z0) * u + cfg.z_amp * Math.sin(TAU * cfg.z_f * u + cfg.z_p);
      const y = cfg.y0 + cfg.y_amp * Math.sin(TAU * cfg.y_f * u + cfg.y_p);
      heading = cfg.h0 + cfg.h_amp * Math.sin(TAU * cfg.h_f * u + cfg.h_p);
      pitch = cfg.p_base + cfg.p_amp * Math.sin(TAU * cfg.p_f * u + cfg.p_p);
      eye = [x, y, z];
    } else { // D: negative look-away trajectory (no gates in view)
      const x = cfg.x0 + (cfg.x1 - cfg.x0) * u;
      const z = cfg.z0 + (cfg.z1 - cfg.z0) * u;
      const y = cfg.y0 + cfg.y_amp * Math.sin(TAU * cfg.y_f * u + cfg.y_p);
      heading = cfg.h0 + cfg.h_amp * Math.sin(TAU * cfg.h_f * u + cfg.h_p);
      pitch = cfg.p_base + cfg.p_amp * Math.sin(TAU * cfg.p_f * u + cfg.p_p);
      eye = [x, y, z];
    }
    // Front camera sits 0.32 m in front of body along its forward axis.
    let bx = eye[0] - Math.sin(heading) * 0.32;
    let bz = eye[2] + Math.cos(heading) * 0.32;
    let by = eye[1];
    by = Math.max(0.54, Math.min(2.58, by));
    bx = Math.max(-4.58, Math.min(4.58, bx));
    bz = Math.max(-9.58, Math.min(9.58, bz));
    return { x: bx, y: by, z: bz, heading, pitch, eye };
  },

  applyPose(p) {
    view = 'front';
    heading = p.heading;
    pitch = p.pitch;
    body.position.set(p.x, p.y, p.z);
  },

  drawPose(p) {
    this.applyPose(p);
    draw(performance.now());
  },

  projectAll() {
    const W = 1280, H = 720;
    const out = [];
    // corner order: top-left, top-right, bottom-right, bottom-left (gate local y up)
    const corners = [[-.75, 1.8, 0], [.75, 1.8, 0], [.75, .6, 0], [-.75, .6, 0]];
    for (let gi = 0; gi < this.gateInfo.length; gi++) {
      const info = this.gateInfo[gi];
      const g = info.obj;
      g.updateWorldMatrix(true, false);
      const xs = [], ys = [], pts = [];
      let allFront = true;
      const worldC = [];
      for (const p of corners) {
        const v = new THREE.Vector3(p[0], p[1], p[2]);
        g.localToWorld(v);
        worldC.push(v.clone());
        const cs = v.clone().applyMatrix4(eye.matrixWorldInverse);
        if (cs.z > -eye.near) allFront = false;
        const vp = v.clone().project(eye);
        xs.push((vp.x + 1) / 2 * W);
        ys.push((1 - vp.y) / 2 * H);
        pts.push([(vp.x + 1) / 2 * W, (1 - vp.y) / 2 * H]);
      }
      const center = new THREE.Vector3();
      for (const v of worldC) center.add(v);
      center.multiplyScalar(1 / 4);
      const cc = center.clone().applyMatrix4(eye.matrixWorldInverse);
      // gate normal in world (local +z rotated by gate yaw) -> camera space
      const nWorld = new THREE.Vector3(Math.sin(info.a), 0, Math.cos(info.a));
      const invQ = eye.quaternion.clone().invert();
      const nCam = nWorld.clone().applyQuaternion(invQ);
      const frontalDeg = Math.acos(Math.max(-1, Math.min(1, nCam.z))) * 180 / Math.PI;
      out.push({
        gi,
        x1: Math.min(...xs), y1: Math.min(...ys),
        x2: Math.max(...xs), y2: Math.max(...ys),
        pts,
        allFront,
        depthZ: -cc.z,
        thetaDeg: Math.atan2(cc.x, -cc.z) * 180 / Math.PI,
        frontalDeg,
        centerU: (Math.min(...xs) + Math.max(...xs)) / 2,
        centerV: (Math.min(...ys) + Math.max(...ys)) / 2
      });
    }
    return out;
  },

  blobToB64(blob) {
    return new Promise((res, rej) => {
      const fr = new FileReader();
      fr.onload = () => res(fr.result.split(',')[1]);
      fr.onerror = rej;
      fr.readAsDataURL(blob);
    });
  },

  async captureBatch(cfg, ts) {
    const canvas = document.getElementById('cam');
    const out = [];
    for (const t of ts) {
      const p = this.poseFromCfg(cfg, t);
      this.drawPose(p);
      const boxes = this.projectAll();
      const blob = await new Promise(res => canvas.toBlob(res, 'image/jpeg', 0.94));
      const b64 = await this.blobToB64(blob);
      out.push({ t, pose: p, boxes, b64 });
    }
    return out;
  },

  startAnim(cfg, speed) {
    speed = speed || 1;
    const t0 = performance.now();
    this._anim = { alive: true, cfg, speed, t0 };
    const tick = () => {
      const a = this._anim;
      if (!a || !a.alive) return;
      const vt = (performance.now() - t0) / 1000 * a.speed;
      if (vt >= a.cfg.duration) {
        this.drawPose(this.poseFromCfg(a.cfg, a.cfg.duration));
        a.alive = false;
        return;
      }
      this.drawPose(this.poseFromCfg(a.cfg, vt));
      requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  },
  animAlive() { return !!(this._anim && this._anim.alive); },
  stopAnim() { if (this._anim) this._anim.alive = false; },

  startRec() { document.getElementById('rec').click(); },
  stopRec() { document.getElementById('rec').click(); },
  clipInfo() {
    const a = document.getElementById('latest');
    return {
      hidden: a.hidden, href: a.href, download: a.download,
      tip: document.getElementById('tip').textContent
    };
  }
};
