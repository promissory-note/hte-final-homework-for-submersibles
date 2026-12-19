// Injected into the simulation page (main world) by Selenium.
// Exposes helpers to drive the ROV deterministically, project exact ground-truth
// boxes of the 3D digit cards, grab canvas frames and record site clips.
window.__h = {
  info() {
    return {
      order: order.slice(), cards: cards.length, water: document.getElementById('water').value,
      body: body.position.toArray(), eye: eye.position.toArray(), view, heading, pitch
    };
  },

  setWater(k) {
    const el = document.getElementById('water');
    el.value = k;
    updateConditions();
  },

  applyDigits(perm, seed) {
    let s = (seed >>> 0) || 1;
    const orig = Math.random;
    Math.random = () => { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296; };
    order = perm.slice();
    setDigits(order);
    Math.random = orig;
  },

  poseFromCfg(cfg, t) {
    const u = Math.max(0, Math.min(1, t / cfg.duration));
    const z = cfg.z_start + (cfg.z_end - cfg.z_start) * u;
    const TAU = 2 * Math.PI;
    let y = cfg.y_base
      + cfg.y_a1 * Math.sin(TAU * cfg.f1 * u + cfg.p1)
      + cfg.y_a2 * Math.sin(TAU * cfg.f2 * u + cfg.p2);
    y = Math.max(0.62, Math.min(2.56, y));
    const lat = cfg.lat_base
      + cfg.lat_a1 * Math.sin(TAU * cfg.lf1 * u + cfg.lp1)
      + cfg.lat_a2 * Math.sin(TAU * cfg.lf2 * u + cfg.lp2);
    const x = -3.46 + ropeX(z) + lat;
    const heading = cfg.h_base + cfg.h_amp * Math.sin(TAU * cfg.hf * u + cfg.hp);
    const pitch = cfg.p_base + cfg.p_amp * Math.sin(TAU * cfg.pf * u + cfg.pp);
    return { x, y, z, heading, pitch };
  },

  setupSource(cfg) {
    this.cfg = cfg;
    this.setWater(cfg.water);
    // cfg.order is ordered by card index along the rope (card 0 at z=4.8).
    // applyDigits maps card index i -> digit order[i].
    this.applyDigits(cfg.order, cfg.tilt_seed);
  },

  applyPose(p) {
    view = 'down';
    heading = p.heading;
    pitch = p.pitch;
    body.position.set(p.x, p.y, p.z);
  },

  drawPose(p) {
    this.applyPose(p);
    draw(performance.now());
  },

  project() {
    const W = 1280, H = 720;
    const out = [];
    const corners = [[-.056, .0021, -.0475], [.056, .0021, -.0475], [.056, .0021, .0475], [-.056, .0021, .0475]];
    for (let i = 0; i < cards.length; i++) {
      const c = cards[i];
      c.updateWorldMatrix(true, false);
      const xs = [], ys = [];
      let allFront = true;
      for (const p of corners) {
        const v = new THREE.Vector3(p[0], p[1], p[2]);
        c.localToWorld(v);
        const cs = v.clone().applyMatrix4(eye.matrixWorldInverse);
        if (cs.z > -eye.near) allFront = false;
        const vp = v.clone().project(eye);
        xs.push((vp.x + 1) / 2 * W);
        ys.push((1 - vp.y) / 2 * H);
      }
      out.push({
        i,
        digit: order[i],
        x1: Math.min(...xs), y1: Math.min(...ys),
        x2: Math.max(...xs), y2: Math.max(...ys),
        allFront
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
      const boxes = this.project();
      const blob = await new Promise(res => canvas.toBlob(res, 'image/jpeg', 0.94));
      const b64 = await this.blobToB64(blob);
      out.push({ t, pose: p, boxes, b64 });
    }
    return out;
  },

  // ---- Real-time recording helpers (used for demo / inference videos) ----
  startAnim(cfg, speed) {
    speed = speed || 1;
    const t0 = performance.now();
    this._anim = { alive: true, cfg, speed, t0 };
    const tick = () => {
      const a = this._anim;
      if (!a || !a.alive) return;
      const vt = (performance.now() - t0) / 1000 * a.speed;
      if (vt >= a.cfg.duration) {
        const p = this.poseFromCfg(a.cfg, a.cfg.duration);
        this.applyPose(p);
        draw(performance.now());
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
      tip: document.getElementById('tip').textContent,
      recText: document.getElementById('rec').textContent
    };
  },

  async getClipB64() {
    const a = document.getElementById('latest');
    const r = await fetch(a.href);
    const buf = await r.arrayBuffer();
    const bytes = new Uint8Array(buf);
    let bin = '';
    const chunk = 0x8000;
    for (let i = 0; i < bytes.length; i += chunk) {
      bin += String.fromCharCode.apply(null, bytes.subarray(i, i + chunk));
    }
    return { name: a.download, b64: btoa(bin), size: bytes.length };
  }
};
