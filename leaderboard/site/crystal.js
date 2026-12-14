// Crystal helpers for the structure viewer: element colors and radii, space-group symbols,
// CIF export and a WebGL view built on three.js.

// Jmol colors and covalent radii in Å (tables from pymatgen).
const TABLE =
  "H:ffffff:0.31 He:d9ffff:0.28 Li:cc80ff:1.28 Be:c2ff00:0.96 B:ffb5b5:0.84 C:909090:0.73 N:3050f8:0.71 O:ff0d0d:0.66 F:90e050:0.57 Ne:b3e3f5:0.58 Na:ab5cf2:1.66 Mg:8aff00:1.41 Al:bfa6a6:1.21 Si:f0c8a0:1.11 P:ff8000:1.07 S:ffff30:1.05 Cl:1ff01f:1.02 Ar:80d1e3:1.06 K:8f40d4:2.03 Ca:3dff00:1.76 Sc:e6e6e6:1.70 Ti:bfc2c7:1.60 V:a6a6ab:1.53 Cr:8a99c7:1.39 Mn:9c7ac7:1.50 Fe:e06633:1.42 Co:f090a0:1.38 Ni:50d050:1.24 Cu:c88033:1.32 Zn:7d80b0:1.22 Ga:c28f8f:1.22 Ge:668f8f:1.20 As:bd80e3:1.19 Se:ffa100:1.20 Br:a62929:1.20 Kr:5cb8d1:1.16 Rb:702eb0:2.20 Sr:00ff00:1.95 Y:94ffff:1.90 Zr:94e0e0:1.75 Nb:73c2c9:1.64 Mo:54b5b5:1.54 Tc:3b9e9e:1.47 Ru:248f8f:1.46 Rh:0a7d8c:1.42 Pd:006985:1.39 Ag:c0c0c0:1.45 Cd:ffd98f:1.44 In:a67573:1.42 Sn:668080:1.39 Sb:9e63b5:1.39 Te:d47a00:1.38 I:940094:1.39 Xe:429eb0:1.40 Cs:57178f:2.44 Ba:00c900:2.15 La:70d4ff:2.07 Ce:ffffc7:2.04 Pr:d9ffc7:2.03 Nd:c7ffc7:2.01 Pm:a3ffc7:1.99 Sm:8fffc7:1.98 Eu:61ffc7:1.98 Gd:45ffc7:1.96 Tb:30ffc7:1.94 Dy:1fffc7:1.92 Ho:00ff9c:1.92 Er:00e675:1.89 Tm:00d452:1.90 Yb:00bf38:1.87 Lu:00ab24:1.87 Hf:4dc2ff:1.75 Ta:4da6ff:1.70 W:2194d6:1.62 Re:267dab:1.51 Os:266696:1.44 Ir:175487:1.41 Pt:d0d0e0:1.36 Au:ffd123:1.36 Hg:b8b8d0:1.32 Tl:a6544d:1.45 Pb:575961:1.46 Bi:9e4fb5:1.48 Po:ab5c00:1.40 At:754f45:1.50 Rn:428296:1.50 Fr:420066:2.60 Ra:007d00:2.21 Ac:70abfa:2.15 Th:00baff:2.06 Pa:00a1ff:2.00 U:008fff:1.96 Np:0080ff:1.90 Pu:006bff:1.87 Am:545cf2:1.80 Cm:785ce3:1.69 Bk:8a4fe3:1.50 Cf:a136d4:1.50 Es:b31fd4:1.50 Fm:b31fba:1.50 Md:b30da6:1.50 No:bd0d87:1.50 Lr:c70066:1.50";
export const ELEMENT = Object.fromEntries(
  TABLE.split(" ").map((e) => {
    const [symbol, hex, r] = e.split(":");
    return [symbol, { color: `#${hex}`, radius: +r }];
  }),
);
const elementOf = (symbol) => ELEMENT[symbol] ?? { color: "#ff1493", radius: 1.5 };

// Short Hermann–Mauguin symbols, 1 to 230; "-3" is 3-bar and "2_1" a screw axis.
const SG =
  "P1 P-1 P2 P2_1 C2 Pm Pc Cm Cc P2/m P2_1/m C2/m P2/c P2_1/c C2/c P222 P222_1 P2_12_12 P2_12_12_1 C222_1 C222 F222 I222 I2_12_12_1 Pmm2 Pmc2_1 Pcc2 Pma2 Pca2_1 Pnc2 Pmn2_1 Pba2 Pna2_1 Pnn2 Cmm2 Cmc2_1 Ccc2 Amm2 Aem2 Ama2 Aea2 Fmm2 Fdd2 Imm2 Iba2 Ima2 Pmmm Pnnn Pccm Pban Pmma Pnna Pmna Pcca Pbam Pccn Pbcm Pnnm Pmmn Pbcn Pbca Pnma Cmcm Cmce Cmmm Cccm Cmme Ccce Fmmm Fddd Immm Ibam Ibca Imma P4 P4_1 P4_2 P4_3 I4 I4_1 P-4 I-4 P4/m P4_2/m P4/n P4_2/n I4/m I4_1/a P422 P42_12 P4_122 P4_12_12 P4_222 P4_22_12 P4_322 P4_32_12 I422 I4_122 P4mm P4bm P4_2cm P4_2nm P4cc P4nc P4_2mc P4_2bc I4mm I4cm I4_1md I4_1cd P-42m P-42c P-42_1m P-42_1c P-4m2 P-4c2 P-4b2 P-4n2 I-4m2 I-4c2 I-42m I-42d P4/mmm P4/mcc P4/nbm P4/nnc P4/mbm P4/mnc P4/nmm P4/ncc P4_2/mmc P4_2/mcm P4_2/nbc P4_2/nnm P4_2/mbc P4_2/mnm P4_2/nmc P4_2/ncm I4/mmm I4/mcm I4_1/amd I4_1/acd P3 P3_1 P3_2 R3 P-3 R-3 P312 P321 P3_112 P3_121 P3_212 P3_221 R32 P3m1 P31m P3c1 P31c R3m R3c P-31m P-31c P-3m1 P-3c1 R-3m R-3c P6 P6_1 P6_5 P6_2 P6_4 P6_3 P-6 P6/m P6_3/m P622 P6_122 P6_522 P6_222 P6_422 P6_322 P6mm P6cc P6_3cm P6_3mc P-6m2 P-6c2 P-62m P-62c P6/mmm P6/mcc P6_3/mcm P6_3/mmc P23 F23 I23 P2_13 I2_13 Pm-3 Pn-3 Fm-3 Fd-3 Im-3 Pa-3 Ia-3 P432 P4_232 F432 F4_132 I432 P4_332 P4_132 I4_132 P-43m F-43m I-43m P-43n F-43c I-43d Pm-3m Pn-3n Pm-3n Pn-3m Fm-3m Fm-3c Fd-3m Fd-3c Im-3m Ia-3d".split(" ");
export const sgText = (n) => SG[n - 1] ?? "";
export const sgHtml = (n) => sgText(n).replace(/-(\d)/g, '<span class="overline">$1</span>').replace(/_(\d)/g, "<sub>$1</sub>");
export const formulaHtml = (f) => String(f).replace(/(\d+(?:\.\d+)?)/g, "<sub>$1</sub>");
export const elementsOf = (formula) => (formula ? formula.match(/[A-Z][a-z]?/g) : []);

// ---------- CIF ----------

const dot = (u, v) => u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
const cross = (u, v) => [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
const rows = (lattice) => [lattice.slice(0, 3), lattice.slice(3, 6), lattice.slice(6, 9)];

// One P1 data block; lattice rows are a, b, c in Å, coordinates are fractional.
export function cifBlock(name, lattice, species, frac) {
  const [a, b, c] = rows(lattice);
  const len = (v) => Math.hypot(...v);
  const angle = (u, v) => (Math.acos(dot(u, v) / (len(u) * len(v))) * 180) / Math.PI;
  const seen = {};
  const sites = species.map((s, i) => {
    seen[s] = (seen[s] ?? -1) + 1;
    const xyz = frac.slice(3 * i, 3 * i + 3).map((x) => x.toFixed(6));
    return `  ${s}  ${s}${seen[s]}  1  ${xyz.join("  ")}  1`;
  });
  return [
    `data_${name}`,
    "_symmetry_space_group_name_H-M   'P 1'",
    "_symmetry_Int_Tables_number   1",
    `_cell_length_a   ${len(a).toFixed(6)}`,
    `_cell_length_b   ${len(b).toFixed(6)}`,
    `_cell_length_c   ${len(c).toFixed(6)}`,
    `_cell_angle_alpha   ${angle(b, c).toFixed(6)}`,
    `_cell_angle_beta   ${angle(a, c).toFixed(6)}`,
    `_cell_angle_gamma   ${angle(a, b).toFixed(6)}`,
    `_cell_volume   ${Math.abs(dot(a, cross(b, c))).toFixed(6)}`,
    "loop_",
    " _symmetry_equiv_pos_as_xyz",
    "  'x, y, z'",
    "loop_",
    " _atom_site_type_symbol",
    " _atom_site_label",
    " _atom_site_symmetry_multiplicity",
    " _atom_site_fract_x",
    " _atom_site_fract_y",
    " _atom_site_fract_z",
    " _atom_site_occupancy",
    ...sites,
    "",
  ].join("\n");
}

// ---------- 3D view ----------

// three.js comes from the CDN through the import map in index.html, the first time a structure is shown.
let three = null;
const loadThree = () =>
  (three ??= Promise.all([import("three"), import("three/addons/controls/OrbitControls.js")]).catch((e) => {
    three = null;
    throw e;
  }));

const EDGE = 0.02; // Atoms this close to a cell face, in fractional units, are repeated on the opposite face.
const atomRadius = (el) => 0.25 + 0.3 * elementOf(el).radius;

// The atoms of a block of repeat³ cells, with those on its faces repeated, and the bonds between them.
function model({ lattice, species, frac }, repeat) {
  const L = rows(lattice);
  const cart = (f) => [0, 1, 2].map((k) => f[0] * L[0][k] + f[1] * L[1][k] + f[2] * L[2][k]);
  const d2 = (p, q) => (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 + (p[2] - q[2]) ** 2;
  const fracs = species.map((_, i) => frac.slice(3 * i, 3 * i + 3).map((x) => x - Math.floor(x)));
  const shifts = (x) => [-1, ...Array.from({ length: repeat + 1 }, (_, t) => t)].filter((t) => x + t > -EDGE && x + t < repeat + EDGE);
  const atoms = [];
  fracs.forEach((f, site) => {
    const [X, Y, Z] = f.map(shifts);
    for (const a of X) for (const b of Y) for (const c of Z) atoms.push({ site, el: species[site], f, p: cart([f[0] + a, f[1] + b, f[2] + c]) });
  });
  // Bonds join first neighbours only: within the covalent radii and within 1.2 times the
  // nearest-neighbour distance of either atom, so large cations do not bond to each other.
  const P = fracs.map(cart);
  const images = [];
  for (let dx = -1; dx <= 1; dx++) for (let dy = -1; dy <= 1; dy++) for (let dz = -1; dz <= 1; dz++) images.push(cart([dx, dy, dz]));
  const nearest = P.map((p) => {
    let best = Infinity;
    for (const q of P)
      for (const t of images) {
        const d = (q[0] + t[0] - p[0]) ** 2 + (q[1] + t[1] - p[1]) ** 2 + (q[2] + t[2] - p[2]) ** 2;
        if (d > 0.01 && d < best) best = d;
      }
    return Math.sqrt(best);
  });
  const covalent = atoms.map((a) => elementOf(a.el).radius);
  const bonds = [];
  for (let i = 0; i < atoms.length; i++)
    for (let j = i + 1; j < atoms.length; j++) {
      const cut = Math.min(1.15 * (covalent[i] + covalent[j]), 1.2 * Math.max(nearest[atoms[i].site], nearest[atoms[j].site]));
      const d = d2(atoms[i].p, atoms[j].p);
      if (d > 0.25 && d < cut * cut) bonds.push([i, j]);
    }
  // Cell edges: the lines of the repeat³ grid.
  const edges = [];
  for (let k = 0; k < 3; k++)
    for (let u = 0; u <= repeat; u++)
      for (let v = 0; v <= repeat; v++) {
        const f = [0, 0, 0];
        f[(k + 1) % 3] = u;
        f[(k + 2) % 3] = v;
        const g = [...f];
        g[k] = repeat;
        edges.push(cart(f), cart(g));
      }
  return { atoms, bonds, edges, L, cart, center: cart([repeat / 2, repeat / 2, repeat / 2]) };
}

// Ball-and-stick WebGL view of a structure. Drag to rotate, right-drag to pan, wheel or pinch to
// zoom, double-click to reset; the focused canvas also accepts arrow keys to rotate, Shift+arrow
// keys to pan, +/- to zoom, and Home or R to reset. Hovering an atom shows its element and
// fractional position.
// Resolves once three.js is loaded; throws if WebGL is not available.
export async function crystalView(canvas, structure, { repeat = 1, bonds = true } = {}) {
  const [THREE, { OrbitControls }] = await loadThree();
  const host = canvas.parentElement;
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio || 1, 2));
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(26, 1, 0.1, 2000);
  camera.up.set(...structure.lattice.slice(6, 9)).normalize(); // c up; OrbitControls reads it once
  scene.add(camera, new THREE.HemisphereLight(0xffffff, 0x707888, 1.15));
  const key = new THREE.DirectionalLight(0xffffff, 2.9);
  key.position.set(-1, 1.4, 2);
  key.target.position.set(0, 0, -1);
  camera.add(key, key.target);
  const controls = new OrbitControls(camera, canvas);
  Object.assign(controls, { enableDamping: true, dampingFactor: 0.15, rotateSpeed: 0.9, zoomSpeed: 0.9 });

  const sphere = new THREE.SphereGeometry(1, 32, 20);
  const tube = new THREE.CylinderGeometry(1, 1, 1, 16, 1, true);
  const solid = new THREE.MeshPhongMaterial({ shininess: 60, specular: 0x2a2a2a });
  const lineMat = new THREE.LineBasicMaterial({ transparent: true, opacity: 0.85 });
  const halo = new THREE.Mesh(sphere, new THREE.MeshBasicMaterial({ transparent: true, opacity: 0.45, side: THREE.BackSide, depthWrite: false }));
  halo.visible = false;
  scene.add(halo);

  const tip = document.createElement("div");
  tip.className = "pointer-events-none absolute hidden whitespace-nowrap rounded-md border border-line-2 bg-raised/95 px-2 py-1 text-[12px] leading-snug text-ink shadow-sm";
  // Axis triad in the corner: the directions of a, b and c on screen.
  const triad = document.createElement("div");
  triad.className = "pointer-events-none absolute bottom-2 left-2 size-16 text-muted";
  triad.innerHTML = `<svg viewBox="-32 -32 64 64" class="size-full overflow-visible" stroke="currentColor" stroke-width="1.6" stroke-linecap="round">${["a", "b", "c"]
    .map((n) => `<line x1="0" y1="0"/><text fill="currentColor" stroke="none" font-size="12" font-style="italic" font-weight="600" text-anchor="middle" dominant-baseline="central">${n}</text>`)
    .join("")}</svg>`;
  const triadLines = triad.querySelectorAll("line");
  const triadText = triad.querySelectorAll("text");
  host.append(tip, triad);

  let m, group, atomMesh, bondMesh, fit, cells;
  let showBonds = bonds;
  let dirty = true;
  const v = (p) => new THREE.Vector3(...p);

  function build(n) {
    if (group) {
      scene.remove(group);
      for (const o of group.children) (o.isInstancedMesh ? o.dispose() : o.geometry.dispose());
    }
    m = model(structure, (cells = n));
    group = new THREE.Group();
    const mat = new THREE.Matrix4();
    const color = new THREE.Color();
    atomMesh = new THREE.InstancedMesh(sphere, solid, m.atoms.length);
    m.atoms.forEach((a, i) => {
      const r = atomRadius(a.el);
      atomMesh.setMatrixAt(i, mat.makeScale(r, r, r).setPosition(...a.p));
      atomMesh.setColorAt(i, color.set(elementOf(a.el).color));
    });
    // Each bond is two half-cylinders in the colors of its atoms.
    bondMesh = new THREE.InstancedMesh(tube, solid, Math.max(1, 2 * m.bonds.length));
    bondMesh.count = 2 * m.bonds.length;
    const up = new THREE.Vector3(0, 1, 0);
    const q = new THREE.Quaternion();
    m.bonds.forEach(([i, j], k) => {
      const [p, r] = [v(m.atoms[i].p), v(m.atoms[j].p)];
      const mid = p.clone().add(r).multiplyScalar(0.5);
      const dir = r.clone().sub(p);
      const half = dir.length() / 2;
      q.setFromUnitVectors(up, dir.normalize());
      for (const [end, a, s] of [[p, i, 0], [r, j, 1]]) {
        bondMesh.setMatrixAt(2 * k + s, mat.compose(end.clone().add(mid).multiplyScalar(0.5), q, new THREE.Vector3(0.11, half, 0.11)));
        bondMesh.setColorAt(2 * k + s, color.set(elementOf(m.atoms[a].el).color));
      }
    });
    bondMesh.visible = showBonds;
    const cell = new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(m.edges.map(v)), lineMat);
    group.add(atomMesh, bondMesh, cell);
    scene.add(group);
    fit = v(m.center);
    halo.visible = false;
    tip.classList.add("hidden");
  }

  // Start with c up, looking in between a and b from slightly above.
  function reset() {
    const c = v(m.L[2]).normalize();
    const a = v(m.L[0]);
    const x = a.sub(c.clone().multiplyScalar(a.dot(c))).normalize();
    const y = c.clone().cross(x);
    const back = x.multiplyScalar(Math.cos(1.0)).add(y.multiplyScalar(-Math.sin(1.0))).multiplyScalar(Math.cos(0.32)).add(c.clone().multiplyScalar(Math.sin(0.32)));
    // The nearest distance at which every atom and cell edge fits in 90% of the view: a point at
    // (x, y) across the view and z towards the camera needs |x| <= 0.9 (dist - z) tan(half-angle).
    const right = c.clone().cross(back).normalize();
    const up = back.clone().cross(right);
    const ty = 0.9 * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2));
    const tx = ty * camera.aspect;
    let dist = 0;
    const reach = (p, r) => {
      const d = v(p).sub(fit);
      dist = Math.max(dist, d.dot(back) + r + Math.max((Math.abs(d.dot(right)) + r) / tx, (Math.abs(d.dot(up)) + r) / ty));
    };
    for (const p of m.edges) reach(p, 0);
    for (const a of m.atoms) reach(a.p, atomRadius(a.el));
    camera.position.copy(fit).add(back.multiplyScalar(dist));
    controls.target.copy(fit);
    controls.minDistance = 0.2 * dist;
    controls.maxDistance = 4 * dist;
    controls.update();
    dirty = true;
  }

  function render() {
    const style = getComputedStyle(canvas);
    lineMat.color.set(style.getPropertyValue("--muted").trim() || "#888");
    halo.material.color.set(style.getPropertyValue("--brand").trim() || "#5e33e9");
    renderer.render(scene, camera);
    m.L.forEach((row, k) => {
      const u = v(row).transformDirection(camera.matrixWorldInverse);
      triadLines[k].setAttribute("x2", 18 * u.x);
      triadLines[k].setAttribute("y2", -18 * u.y);
      triadText[k].setAttribute("x", 26 * u.x);
      triadText[k].setAttribute("y", -26 * u.y);
    });
  }

  function resize() {
    const w = canvas.clientWidth;
    const h = canvas.clientHeight;
    if (!w || !h) return;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    dirty = true;
  }

  const ray = new THREE.Raycaster();
  function hover(e) {
    if (e.buttons) return;
    const box = canvas.getBoundingClientRect();
    ray.setFromCamera(new THREE.Vector2(((e.clientX - box.left) / box.width) * 2 - 1, 1 - ((e.clientY - box.top) / box.height) * 2), camera);
    const hit = ray.intersectObject(atomMesh)[0];
    if (!hit) {
      if (halo.visible) dirty = true;
      halo.visible = false;
      tip.classList.add("hidden");
      return;
    }
    const a = m.atoms[hit.instanceId];
    const r = 1.3 * atomRadius(a.el);
    halo.position.set(...a.p);
    halo.scale.set(r, r, r);
    halo.visible = true;
    dirty = true;
    tip.innerHTML = `<b>${a.el}</b> <span class="text-muted">site ${a.site + 1} of ${structure.species.length}</span><br><span class="num text-ink-2">${a.f.map((x) => x.toFixed(3)).join("  ")}</span>`;
    tip.classList.remove("hidden");
    tip.style.left = `${Math.min(e.clientX - box.left + 14, box.width - tip.offsetWidth - 6)}px`;
    tip.style.top = `${Math.max(6, e.clientY - box.top - tip.offsetHeight - 10)}px`;
  }
  const leave = () => {
    halo.visible = false;
    tip.classList.add("hidden");
    dirty = true;
  };

  // OrbitControls 0.170 exposes these operations as underscored methods. The import is pinned in
  // index.html, so keep the mapping here explicit instead of relying on its optional key listener.
  const control = (name, ...args) => {
    const fn = controls[`_${name}`];
    if (typeof fn !== "function") return false;
    fn.apply(controls, args);
    return true;
  };

  // Keep the 3D view usable without a pointing device. OrbitControls deliberately does not
  // listen to window key events here: the structure list has its own Arrow-key navigation, so
  // keyboard input belongs to whichever control currently has focus.
  function keyboard(e) {
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    const rotate = 0.1;
    const pan = Math.max(8, canvas.clientWidth * 0.04);
    let handled = true;
    if (e.shiftKey && e.key === "ArrowLeft") control("pan", -pan, 0);
    else if (e.shiftKey && e.key === "ArrowRight") control("pan", pan, 0);
    else if (e.shiftKey && e.key === "ArrowUp") control("pan", 0, -pan);
    else if (e.shiftKey && e.key === "ArrowDown") control("pan", 0, pan);
    else if (e.key === "ArrowLeft") control("rotateLeft", rotate);
    else if (e.key === "ArrowRight") control("rotateLeft", -rotate);
    else if (e.key === "ArrowUp") control("rotateUp", rotate);
    else if (e.key === "ArrowDown") control("rotateUp", -rotate);
    else if (e.key === "+" || e.key === "=") control("dollyIn", 1 / 1.15);
    else if (e.key === "-" || e.key === "_") control("dollyOut", 1 / 1.15);
    else if (e.key === "Home" || e.key.toLowerCase() === "r") reset();
    else handled = false;
    if (!handled) return;
    e.preventDefault();
    e.stopPropagation();
    controls.update();
    dirty = true;
  }

  canvas.addEventListener("pointermove", hover);
  canvas.addEventListener("pointerleave", leave);
  canvas.addEventListener("dblclick", reset);
  canvas.addEventListener("keydown", keyboard);
  const observer = new ResizeObserver(resize);
  observer.observe(canvas);
  build(repeat);
  resize();
  reset();
  renderer.setAnimationLoop(() => {
    if (controls.update() || dirty) {
      dirty = false;
      render();
    }
  });

  return {
    reset,
    bonds(on) {
      showBonds = on;
      bondMesh.visible = on;
      dirty = true;
    },
    repeat(n) {
      build(n);
      reset();
    },
    // Another cell of the same atoms, such as the relaxed one: the camera follows the cell centre.
    show(s) {
      const old = fit;
      structure = s;
      build(cells);
      const shift = fit.clone().sub(old);
      camera.position.add(shift);
      controls.target.add(shift);
      dirty = true;
    },
    destroy() {
      renderer.setAnimationLoop(null);
      observer.disconnect();
      controls.dispose();
      canvas.removeEventListener("pointermove", hover);
      canvas.removeEventListener("pointerleave", leave);
      canvas.removeEventListener("dblclick", reset);
      canvas.removeEventListener("keydown", keyboard);
      for (const o of group.children) (o.isInstancedMesh ? o.dispose() : o.geometry.dispose());
      for (const x of [sphere, tube, solid, lineMat, halo.material]) x.dispose();
      renderer.dispose();
      renderer.forceContextLoss();
      tip.remove();
      triad.remove();
    },
  };
}
