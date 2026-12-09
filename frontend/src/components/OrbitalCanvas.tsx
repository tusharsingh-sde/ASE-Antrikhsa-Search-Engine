import { useEffect, useMemo, useRef, useState } from "react";
import { Canvas, useFrame } from "@react-three/fiber";
import * as THREE from "three";

const EARTH_RADIUS = 5.0;
const CLOUD_RADIUS = 5.042;
const ORBIT_RADIUS = 6.18;
const SWATH_HALF_W = 0.125;
const SWATH_HALF_H = 0.088;

function createFallbackTexture(rgba: [number, number, number, number]): THREE.Texture {
  const tex = new THREE.DataTexture(new Uint8Array(rgba), 1, 1, THREE.RGBAFormat);
  tex.needsUpdate = true;
  return tex;
}

// Crisp photovoltaic solar wing texture (deep silicon blue + fine silver cell grid)
function createSolarWingTexture(): THREE.CanvasTexture {
  const canvas = document.createElement("canvas");
  canvas.width = 512;
  canvas.height = 256;
  const ctx = canvas.getContext("2d");
  if (ctx) {
    const grad = ctx.createLinearGradient(0, 0, 512, 256);
    grad.addColorStop(0, "#0b2247");
    grad.addColorStop(0.5, "#173c78");
    grad.addColorStop(1, "#0d2752");
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, 512, 256);

    ctx.strokeStyle = "rgba(191, 219, 254, 0.28)";
    ctx.lineWidth = 1.2;
    for (let x = 0; x <= 512; x += 24) {
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, 256);
      ctx.stroke();
    }
    for (let y = 0; y <= 256; y += 32) {
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(512, y);
      ctx.stroke();
    }

    // 3 folding panel seams
    ctx.strokeStyle = "rgba(226, 232, 240, 0.72)";
    ctx.lineWidth = 3;
    for (const seam of [170, 341]) {
      ctx.beginPath();
      ctx.moveTo(seam, 0);
      ctx.lineTo(seam, 256);
      ctx.stroke();
    }

    // Crisp aluminum frame border
    ctx.strokeStyle = "rgba(226, 232, 240, 0.85)";
    ctx.lineWidth = 6;
    ctx.strokeRect(3, 3, 506, 250);
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 8;
  return tex;
}

// Crinkled gold Kapton MLI thermal blanket bump texture
function createKaptonBumpTexture(): THREE.CanvasTexture {
  const canvas = document.createElement("canvas");
  canvas.width = 256;
  canvas.height = 256;
  const ctx = canvas.getContext("2d");
  if (ctx) {
    ctx.fillStyle = "#808080";
    ctx.fillRect(0, 0, 256, 256);
    for (let i = 0; i < 420; i++) {
      const x = Math.random() * 256;
      const y = Math.random() * 256;
      const len = 8 + Math.random() * 28;
      const ang = Math.random() * Math.PI * 2;
      const bright = Math.floor(85 + Math.random() * 145);
      ctx.strokeStyle = `rgb(${bright},${bright},${bright})`;
      ctx.lineWidth = 1 + Math.random() * 2.2;
      ctx.beginPath();
      ctx.moveTo(x, y);
      ctx.lineTo(x + Math.cos(ang) * len, y + Math.sin(ang) * len);
      ctx.stroke();
    }
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  return tex;
}

const EARTH_VERTEX_SHADER = /* glsl */ `
  varying vec2 vUv;
  varying vec3 vLocalPos;
  varying vec3 vWorldNormal;
  varying vec3 vWorldPos;

  void main() {
    vUv = uv;
    vLocalPos = normalize(position);
    vec4 worldPos = modelMatrix * vec4(position, 1.0);
    vWorldPos = worldPos.xyz;
    vWorldNormal = normalize(mat3(modelMatrix) * normal);
    gl_Position = projectionMatrix * viewMatrix * worldPos;
  }
`;

const EARTH_FRAGMENT_SHADER = /* glsl */ `
  uniform sampler2D uDayMap;
  uniform sampler2D uNightMap;
  uniform sampler2D uSpecMap;
  uniform sampler2D uNormalMap;
  uniform sampler2D uSwathSar;
  uniform sampler2D uSwathOpt;
  uniform float uHasNightMap;
  uniform float uHasNormalMap;
  uniform float uHasSwathTex;
  uniform float uTime;
  uniform vec3 uSunDir;
  uniform vec3 uTargetLocal;
  uniform vec3 uTangentLocal;
  uniform vec3 uBitangentLocal;
  uniform float uHalfW;
  uniform float uHalfH;

  varying vec2 vUv;
  varying vec3 vLocalPos;
  varying vec3 vWorldNormal;
  varying vec3 vWorldPos;

  float hash21(vec2 p) {
    p = fract(p * vec2(234.34, 435.345));
    p += dot(p, p + 34.23);
    return fract(p.x * p.y);
  }

  void main() {
    vec3 nBase = normalize(vWorldNormal);
    vec3 viewDir = normalize(cameraPosition - vWorldPos);
    vec3 sunDir = normalize(uSunDir);

    vec3 dayTex = texture2D(uDayMap, vUv).rgb;
    vec3 nightTex = texture2D(uNightMap, vUv).rgb;
    float oceanMask = texture2D(uSpecMap, vUv).r;

    // 1. Subtle Topographic Relief Perturbation
    vec3 nWorld = nBase;
    if (uHasNormalMap > 0.5) {
      vec3 mapN = texture2D(uNormalMap, vUv).xyz * 2.0 - 1.0;
      vec3 upRef = abs(nBase.y) < 0.99 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
      vec3 tW = normalize(cross(upRef, nBase));
      vec3 bW = cross(nBase, tW);
      float reliefStrength = mix(0.42, 0.04, oceanMask);
      nWorld = normalize(nBase + (tW * mapN.x + bW * mapN.y) * reliefStrength);
    }

    // 2. Grazing Orbital Day / Twilight / Night Terminator
    float ndl = dot(nWorld, sunDir);
    float ndlSmooth = dot(nBase, sunDir);
    float dayFactor = smoothstep(-0.15, 0.42, ndlSmooth);
    float nightFactor = 1.0 - smoothstep(-0.25, 0.28, ndlSmooth);
    float twilight = exp(-pow(ndlSmooth * 4.2, 2.0));

    vec3 deepOcean = vec3(0.008, 0.030, 0.072);
    vec3 shallowTint = dayTex * vec3(0.16, 0.34, 0.52);
    vec3 oceanAlbedo = mix(deepOcean, shallowTint, 0.22);
    vec3 landAlbedo = pow(dayTex, vec3(1.06)) * vec3(0.86, 0.92, 0.84);

    vec3 albedo = mix(landAlbedo, oceanAlbedo, smoothstep(0.25, 0.72, oceanMask));

    // Keep subtle deep-blue orbital earthshine on night side so continents remain readable
    float diffuse = max(ndl, 0.0);
    vec3 nightAmbient = mix(vec3(0.015, 0.025, 0.042), vec3(0.006, 0.016, 0.036), oceanMask);
    vec3 dayLit = nightAmbient + albedo * (0.09 + 1.15 * diffuse);

    // Subtle warm sunset scattering along terminator
    dayLit += vec3(0.45, 0.17, 0.06) * twilight * (0.35 + 0.65 * (1.0 - oceanMask)) * 0.24;

    // Realistic ocean sun-glint
    vec3 halfVec = normalize(sunDir + viewDir);
    float spec = pow(max(dot(nWorld, halfVec), 0.0), 72.0) * smoothstep(0.45, 0.85, oceanMask) * dayFactor;
    dayLit += vec3(0.65, 0.84, 1.0) * spec * 0.46;

    // Golden orbital city lights glowing across twilight & night zones
    vec3 nightGlow = vec3(0.0);
    if (uHasNightMap > 0.5) {
      float lumaN = max(nightTex.r, max(nightTex.g, nightTex.b));
      vec3 goldCities = pow(nightTex, vec3(1.12)) * vec3(1.95, 1.28, 0.58);
      nightGlow = goldCities * smoothstep(0.04, 0.48, lumaN) * (0.35 + 1.15 * nightFactor);
    }

    vec3 color = dayLit + nightGlow;

    // 3. Electric Blue Rayleigh Atmospheric Horizon Limb
    float viewDot = max(dot(nBase, viewDir), 0.0);
    float fresnel = pow(1.0 - viewDot, 3.6);
    float limbSun = smoothstep(-0.32, 0.55, ndlSmooth);
    vec3 atmoDay = vec3(0.24, 0.62, 1.0);
    vec3 atmoDusk = vec3(0.18, 0.42, 0.78);
    vec3 atmoCol = mix(atmoDusk, atmoDay, limbSun);
    color += atmoCol * fresnel * (0.42 + 1.15 * limbSun);

    // Subtle horizon atmospheric scatter
    color = mix(color, vec3(0.14, 0.38, 0.72), pow(1.0 - viewDot, 3.0) * 0.22 * (0.4 + 0.6 * limbSun));

    // 4. Crisp Gnomonic SAR | OPTICAL Swath Projection (Real SEN12MS Tiles)
    float proj = dot(vLocalPos, uTargetLocal);
    float front = step(0.15, proj);
    float safeProj = max(proj, 0.15);
    float u = dot(vLocalPos, uTangentLocal) / safeProj;
    float v = dot(vLocalPos, uBitangentLocal) / safeProj;

    float maskU = 1.0 - smoothstep(uHalfW - 0.0018, uHalfW + 0.0018, abs(u));
    float maskV = 1.0 - smoothstep(uHalfH - 0.0018, uHalfH + 0.0018, abs(v));
    float inSwath = front * maskU * maskV;

    float dBox = max(abs(u) / uHalfW, abs(v) / uHalfH);
    float outerBorder = front * smoothstep(0.976, 0.994, dBox) * (1.0 - smoothstep(1.004, 1.02, dBox));

    float gu = abs(fract((u / uHalfW) * 2.0) - 0.5);
    float gv = abs(fract((v / uHalfH) * 1.5) - 0.5);
    float innerGrid = max(
      smoothstep(0.486, 0.499, gu),
      smoothstep(0.482, 0.499, gv)
    ) * inSwath;

    vec2 swathUv = clamp(vec2((u / uHalfW) * 0.5 + 0.5, (v / uHalfH) * 0.5 + 0.5), 0.002, 0.998);

    vec3 sarCol;
    vec3 optCol;
    if (uHasSwathTex > 0.5) {
      vec3 rawSar = texture2D(uSwathSar, swathUv).rgb;
      float sarLuma = dot(rawSar, vec3(0.299, 0.587, 0.114));
      sarCol = vec3(pow(sarLuma, 0.92)) * vec3(0.94, 0.96, 1.0);

      vec3 rawOpt = texture2D(uSwathOpt, swathUv).rgb;
      optCol = pow(rawOpt, vec3(0.92)) * vec3(1.08, 1.12, 1.04);
    } else {
      float luma = dot(dayTex, vec3(0.299, 0.587, 0.114));
      float speckle = hash21(floor(swathUv * 420.0) + floor(uTime * 2.0) * 0.05);
      sarCol = vec3(clamp(luma * 1.25 + (speckle - 0.5) * 0.15, 0.06, 0.95));
      optCol = pow(dayTex, vec3(0.82)) * vec3(1.1, 1.2, 1.0);
    }

    float splitMask = smoothstep(-0.0015, 0.0015, u);
    vec3 swathFill = mix(sarCol, optCol, splitMask);

    float scanV = sin(uTime * 1.25) * uHalfH * 0.88;
    float scanBar = exp(-abs(v - scanV) * 110.0) * inSwath;
    float centerSplit = (1.0 - smoothstep(0.0, 0.0022, abs(u))) * inSwath;

    float edgeVignette = 1.0 - 0.16 * pow(dBox, 2.0);
    color = mix(color, swathFill * edgeVignette, inSwath * 0.93);
    color += vec3(1.0, 0.72, 0.35) * innerGrid * 0.25;
    color += vec3(1.0, 0.56, 0.14) * outerBorder * 1.15;
    color += vec3(1.0, 0.92, 0.75) * centerSplit * 0.78;
    color += vec3(1.0, 0.55, 0.15) * scanBar * 0.32;

    gl_FragColor = vec4(color, 1.0);
  }
`;

// Fixed Cloud Shader: uses cTex.r * cTex.a so transparent PNGs NEVER show dirty-RGB blocks!
const CLOUD_VERTEX_SHADER = /* glsl */ `
  varying vec2 vUv;
  varying vec3 vLocalPos;
  varying vec3 vWorldNormal;

  void main() {
    vUv = uv;
    vLocalPos = normalize(position);
    vWorldNormal = normalize(mat3(modelMatrix) * normal);
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`;

const CLOUD_FRAGMENT_SHADER = /* glsl */ `
  uniform sampler2D uCloudMap;
  uniform vec3 uSunDir;
  uniform vec3 uTargetLocal;
  uniform vec3 uTangentLocal;
  uniform vec3 uBitangentLocal;
  uniform float uHalfW;
  uniform float uHalfH;

  varying vec2 vUv;
  varying vec3 vLocalPos;
  varying vec3 vWorldNormal;

  void main() {
    vec4 cTex = texture2D(uCloudMap, vUv);
    // Works for BOTH transparent RGBA PNGs (alpha mask) AND grayscale JPGs (alpha=1)
    float c = cTex.r * cTex.a;

    float ndl = dot(normalize(vWorldNormal), normalize(uSunDir));
    float lit = smoothstep(-0.22, 0.48, ndl);

    // Dissolve clouds smoothly inside the radar swath ("See Through Cloud & Darkness")
    float proj = dot(vLocalPos, uTargetLocal);
    float front = step(0.15, proj);
    float safeProj = max(proj, 0.15);
    float u = dot(vLocalPos, uTangentLocal) / safeProj;
    float v = dot(vLocalPos, uBitangentLocal) / safeProj;
    float dBox = max(abs(u) / (uHalfW * 1.08), abs(v) / (uHalfH * 1.08));
    float pierceHole = front * (1.0 - smoothstep(0.86, 1.08, dBox));

    vec3 cloudCol = mix(vec3(0.06, 0.11, 0.20), vec3(0.88, 0.94, 1.0), lit);
    float alpha = smoothstep(0.08, 0.85, c) * (0.14 + 0.56 * lit) * (1.0 - pierceHole * 0.96);

    gl_FragColor = vec4(cloudCol, alpha);
  }
`;

const HALO_VERTEX_SHADER = /* glsl */ `
  varying vec3 vNormal;
  varying vec3 vViewDir;
  varying float vSunFacing;
  uniform vec3 uSunDir;

  void main() {
    vec4 worldPos = modelMatrix * vec4(position, 1.0);
    vNormal = normalize(mat3(modelMatrix) * normal);
    vViewDir = normalize(cameraPosition - worldPos.xyz);
    vSunFacing = dot(vNormal, normalize(uSunDir));
    gl_Position = projectionMatrix * viewMatrix * worldPos;
  }
`;

const HALO_FRAGMENT_SHADER = /* glsl */ `
  varying vec3 vNormal;
  varying vec3 vViewDir;
  varying float vSunFacing;

  void main() {
    float rim = pow(clamp(1.0 - abs(dot(vNormal, vViewDir)), 0.0, 1.0), 4.4);
    float sunFactor = smoothstep(-0.35, 0.55, vSunFacing);
    vec3 col = mix(vec3(0.16, 0.42, 0.82), vec3(0.35, 0.75, 1.0), sunFactor);
    gl_FragColor = vec4(col, rim * (0.28 + 0.62 * sunFactor));
  }
`;

const BEAM_VERTEX_SHADER = /* glsl */ `
  varying vec2 vUv;
  void main() {
    vUv = uv;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`;

const BEAM_FRAGMENT_SHADER = /* glsl */ `
  uniform float uTime;
  varying vec2 vUv;
  void main() {
    float edgeFeather = sin(vUv.x * 3.14159265);
    edgeFeather = pow(max(edgeFeather, 0.0), 0.75);
    float vertFade = smoothstep(0.0, 0.14, vUv.y) * (0.16 + 0.84 * pow(vUv.y, 1.45));
    float sweep = 0.86 + 0.14 * sin(vUv.y * 32.0 - uTime * 4.8);
    vec3 col = mix(vec3(0.98, 0.45, 0.08), vec3(1.0, 0.82, 0.48), pow(vUv.y, 1.5));
    float alpha = vertFade * edgeFeather * sweep * 0.26;
    gl_FragColor = vec4(col, alpha);
  }
`;

function StarField({ count }: { count: number }) {
  const { positions, colors } = useMemo(() => {
    const pos = new Float32Array(count * 3);
    const col = new Float32Array(count * 3);
    for (let i = 0; i < count; i++) {
      const r = 18 + Math.random() * 28;
      const theta = Math.random() * Math.PI * 2;
      const phi = Math.acos(2 * Math.random() - 1);
      pos[i * 3] = r * Math.sin(phi) * Math.cos(theta);
      pos[i * 3 + 1] = r * Math.sin(phi) * Math.sin(theta);
      pos[i * 3 + 2] = r * Math.cos(phi);

      const tint = Math.random();
      const bright = 0.45 + Math.random() * 0.55;
      col[i * 3] = (tint > 0.82 ? 1.0 : 0.82) * bright;
      col[i * 3 + 1] = (tint > 0.82 ? 0.88 : 0.9) * bright;
      col[i * 3 + 2] = (tint < 0.35 ? 1.0 : 0.86) * bright;
    }
    return { positions: pos, colors: col };
  }, [count]);

  return (
    <points>
      <bufferGeometry>
        <bufferAttribute attach="attributes-position" count={count} array={positions} itemSize={3} />
        <bufferAttribute attach="attributes-color" count={count} array={colors} itemSize={3} />
      </bufferGeometry>
      <pointsMaterial vertexColors size={0.045} transparent opacity={0.75} sizeAttenuation />
    </points>
  );
}

function OrbitalScene({ isMobile }: { isMobile: boolean }) {
  const systemGroup = useRef<THREE.Group>(null);
  const earthTiltGroup = useRef<THREE.Group>(null);
  const earthMesh = useRef<THREE.Mesh>(null);
  const cloudMesh = useRef<THREE.Mesh>(null);
  const satGroup = useRef<THREE.Group>(null);
  const pointer = useRef({ x: 0, y: 0 });

  const solarTex = useMemo(() => createSolarWingTexture(), []);
  const kaptonBump = useMemo(() => createKaptonBumpTexture(), []);
  useEffect(() => {
    return () => {
      solarTex.dispose();
      kaptonBump.dispose();
    };
  }, [solarTex, kaptonBump]);

  // Grazing right-horizon sun: bright electric blue limb + rich twilight city lights
  const sunDirVec = useMemo(() => new THREE.Vector3(2.8, 0.78, -0.35).normalize(), []);

  const earthUniforms = useMemo(
    () => ({
      uDayMap: { value: createFallbackTexture([22, 42, 66, 255]) },
      uNightMap: { value: createFallbackTexture([0, 0, 0, 255]) },
      uSpecMap: { value: createFallbackTexture([128, 128, 128, 255]) },
      uNormalMap: { value: createFallbackTexture([128, 128, 255, 255]) },
      uSwathSar: { value: createFallbackTexture([128, 128, 128, 255]) },
      uSwathOpt: { value: createFallbackTexture([32, 92, 54, 255]) },
      uHasNightMap: { value: 0.0 },
      uHasNormalMap: { value: 0.0 },
      uHasSwathTex: { value: 0.0 },
      uTime: { value: 0 },
      uSunDir: { value: sunDirVec.clone() },
      uTargetLocal: { value: new THREE.Vector3(0, 0.8, 0.6).normalize() },
      uTangentLocal: { value: new THREE.Vector3(1, 0, 0) },
      uBitangentLocal: { value: new THREE.Vector3(0, 0, 1) },
      uHalfW: { value: SWATH_HALF_W },
      uHalfH: { value: SWATH_HALF_H },
    }),
    [sunDirVec]
  );

  const cloudUniforms = useMemo(
    () => ({
      uCloudMap: { value: createFallbackTexture([0, 0, 0, 0]) },
      uSunDir: { value: sunDirVec.clone() },
      uTargetLocal: { value: new THREE.Vector3(0, 0.8, 0.6).normalize() },
      uTangentLocal: { value: new THREE.Vector3(1, 0, 0) },
      uBitangentLocal: { value: new THREE.Vector3(0, 0, 1) },
      uHalfW: { value: SWATH_HALF_W },
      uHalfH: { value: SWATH_HALF_H },
    }),
    [sunDirVec]
  );

  const haloUniforms = useMemo(
    () => ({
      uSunDir: { value: sunDirVec.clone() },
    }),
    [sunDirVec]
  );

  const beamUniforms = useMemo(() => ({ uTime: { value: 0 } }), []);

  useEffect(() => {
    const loader = new THREE.TextureLoader();
    const loaded: THREE.Texture[] = [];
    let sarLoaded = false;
    let optLoaded = false;

    const loadTex = (
      url: string,
      onLoad: (tex: THREE.Texture) => void,
      options: { srgb?: boolean; repeat?: boolean } = {}
    ) => {
      loader.load(
        url,
        (tex) => {
          tex.wrapS = options.repeat === false ? THREE.ClampToEdgeWrapping : THREE.RepeatWrapping;
          tex.wrapT = THREE.ClampToEdgeWrapping;
          tex.anisotropy = 16;
          if (options.srgb) tex.colorSpace = THREE.SRGBColorSpace;
          loaded.push(tex);
          onLoad(tex);
        },
        undefined,
        () => {
          // Graceful fallback if optional asset is absent
        }
      );
    };

    loadTex("/textures/earth_day.jpg", (t) => (earthUniforms.uDayMap.value = t), { srgb: true });
    loadTex(
      "/textures/earth_night.jpg",
      (t) => {
        earthUniforms.uNightMap.value = t;
        earthUniforms.uHasNightMap.value = 1.0;
      },
      { srgb: true }
    );
    loadTex("/textures/earth_specular.jpg", (t) => (earthUniforms.uSpecMap.value = t));
    loadTex("/textures/earth_normal.jpg", (t) => {
      earthUniforms.uNormalMap.value = t;
      earthUniforms.uHasNormalMap.value = 1.0;
    });
    loadTex("/textures/earth_clouds.png", (t) => (cloudUniforms.uCloudMap.value = t));

    loadTex(
      "/textures/swath_sar.png",
      (t) => {
        earthUniforms.uSwathSar.value = t;
        sarLoaded = true;
        if (sarLoaded && optLoaded) earthUniforms.uHasSwathTex.value = 1.0;
      },
      { srgb: true, repeat: false }
    );
    loadTex(
      "/textures/swath_opt.png",
      (t) => {
        earthUniforms.uSwathOpt.value = t;
        optLoaded = true;
        if (sarLoaded && optLoaded) earthUniforms.uHasSwathTex.value = 1.0;
      },
      { srgb: true, repeat: false }
    );

    return () => {
      loaded.forEach((t) => t.dispose());
    };
  }, [earthUniforms, cloudUniforms]);

  const orbitLine = useMemo(() => {
    const pts: THREE.Vector3[] = [];
    for (let i = 0; i <= 160; i++) {
      const a = -0.92 + (i / 160) * 1.84;
      const p = new THREE.Vector3(
        Math.sin(a) * 0.94 + 0.08,
        Math.cos(a) * 0.96,
        0.22 - Math.sin(a) * 0.08
      )
        .normalize()
        .multiplyScalar(ORBIT_RADIUS);
      pts.push(p);
    }
    const geo = new THREE.BufferGeometry().setFromPoints(pts);
    const mat = new THREE.LineBasicMaterial({
      color: "#F59E0B",
      transparent: true,
      opacity: 0.3,
    });
    return new THREE.Line(geo, mat);
  }, []);

  const { beamGeo, beamEdges } = useMemo(() => {
    const bGeo = new THREE.BufferGeometry();
    const positions = new Float32Array(12 * 3);
    const uvs = new Float32Array([
      0.5, 1, 0, 0, 1, 0,
      0.5, 1, 0, 0, 1, 0,
      0.5, 1, 0, 0, 1, 0,
      0.5, 1, 0, 0, 1, 0,
    ]);
    bGeo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    bGeo.setAttribute("uv", new THREE.BufferAttribute(uvs, 2));

    const edgeGeo = new THREE.BufferGeometry();
    edgeGeo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(8 * 3), 3));
    const edgeMat = new THREE.LineBasicMaterial({
      color: "#fb923c",
      transparent: true,
      opacity: 0.34,
    });
    const edges = new THREE.LineSegments(edgeGeo, edgeMat);

    return { beamGeo: bGeo, beamEdges: edges };
  }, []);

  useEffect(() => {
    return () => {
      orbitLine.geometry.dispose();
      (orbitLine.material as THREE.Material).dispose();
      beamGeo.dispose();
      beamEdges.geometry.dispose();
      (beamEdges.material as THREE.Material).dispose();
    };
  }, [orbitLine, beamGeo, beamEdges]);

  useEffect(() => {
    if (isMobile) return;
    const onMove = (e: PointerEvent) => {
      pointer.current.x = (e.clientX / window.innerWidth) * 2 - 1;
      pointer.current.y = (e.clientY / window.innerHeight) * 2 - 1;
    };
    window.addEventListener("pointermove", onMove, { passive: true });
    return () => window.removeEventListener("pointermove", onMove);
  }, [isMobile]);

  const scratch = useMemo(
    () => ({
      satDir: new THREE.Vector3(),
      satPos: new THREE.Vector3(),
      dishPos: new THREE.Vector3(),
      targetDir: new THREE.Vector3(),
      targetPos: new THREE.Vector3(),
      targetWorldPos: new THREE.Vector3(),
      east: new THREE.Vector3(),
      north: new THREE.Vector3(),
      T: new THREE.Vector3(),
      B: new THREE.Vector3(),
      up: new THREE.Vector3(0, 1, 0),
      corners: [
        new THREE.Vector3(),
        new THREE.Vector3(),
        new THREE.Vector3(),
        new THREE.Vector3(),
      ],
      localQuat: new THREE.Quaternion(),
      invQuat: new THREE.Quaternion(),
    }),
    []
  );

  useFrame((state, delta) => {
    const t = state.clock.getElapsedTime();
    earthUniforms.uTime.value = t;
    beamUniforms.uTime.value = t;

    if (earthMesh.current) {
      earthMesh.current.rotation.y += delta * 0.016;
    }
    if (cloudMesh.current) {
      cloudMesh.current.rotation.y += delta * 0.021;
    }

    const sweep = (isMobile ? 0.05 : 0.16) + Math.sin(t * 0.22) * (isMobile ? 0.07 : 0.09);
    scratch.satDir
      .set(
        Math.sin(sweep) * 0.94 + 0.08,
        Math.cos(sweep) * 0.96,
        0.22 - Math.sin(sweep) * 0.08
      )
      .normalize();
    scratch.satPos.copy(scratch.satDir).multiplyScalar(ORBIT_RADIUS);

    const targetSweep = sweep - 0.07;
    scratch.targetDir
      .set(
        Math.sin(targetSweep) * 0.64 + (isMobile ? -0.02 : 0.05),
        0.795,
        0.605 - Math.sin(targetSweep) * 0.05
      )
      .normalize();
    scratch.targetPos.copy(scratch.targetDir).multiplyScalar(EARTH_RADIUS);

    if (satGroup.current) {
      satGroup.current.position.copy(scratch.satPos);
      scratch.targetWorldPos.copy(scratch.targetPos);
      if (systemGroup.current) {
        scratch.targetWorldPos.applyMatrix4(systemGroup.current.matrixWorld);
      }
      satGroup.current.lookAt(scratch.targetWorldPos);
    }

    scratch.east.crossVectors(scratch.up, scratch.targetDir).normalize();
    scratch.north.crossVectors(scratch.targetDir, scratch.east).normalize();

    const tiltAngle = 0.26;
    const ca = Math.cos(tiltAngle);
    const sa = Math.sin(tiltAngle);
    scratch.T.copy(scratch.east).multiplyScalar(ca).addScaledVector(scratch.north, sa).normalize();
    scratch.B.copy(scratch.east).multiplyScalar(-sa).addScaledVector(scratch.north, ca).normalize();

    const cornerSigns: [number, number][] = [
      [-1, -1],
      [1, -1],
      [1, 1],
      [-1, 1],
    ];
    for (let i = 0; i < 4; i++) {
      const [su, sv] = cornerSigns[i];
      scratch.corners[i]
        .copy(scratch.targetDir)
        .addScaledVector(scratch.T, su * SWATH_HALF_W)
        .addScaledVector(scratch.B, sv * SWATH_HALF_H)
        .normalize()
        .multiplyScalar(EARTH_RADIUS + 0.015);
    }

    scratch.dishPos
      .copy(scratch.targetPos)
      .sub(scratch.satPos)
      .normalize()
      .multiplyScalar(0.24)
      .add(scratch.satPos);

    const posAttr = beamGeo.getAttribute("position") as THREE.BufferAttribute;
    const pArr = posAttr.array as Float32Array;
    const edgeAttr = beamEdges.geometry.getAttribute("position") as THREE.BufferAttribute;
    const eArr = edgeAttr.array as Float32Array;

    for (let i = 0; i < 4; i++) {
      const cA = scratch.corners[i];
      const cB = scratch.corners[(i + 1) % 4];
      const base = i * 9;

      pArr[base] = scratch.dishPos.x;
      pArr[base + 1] = scratch.dishPos.y;
      pArr[base + 2] = scratch.dishPos.z;
      pArr[base + 3] = cA.x;
      pArr[base + 4] = cA.y;
      pArr[base + 5] = cA.z;
      pArr[base + 6] = cB.x;
      pArr[base + 7] = cB.y;
      pArr[base + 8] = cB.z;

      const eb = i * 6;
      eArr[eb] = scratch.dishPos.x;
      eArr[eb + 1] = scratch.dishPos.y;
      eArr[eb + 2] = scratch.dishPos.z;
      eArr[eb + 3] = cA.x;
      eArr[eb + 4] = cA.y;
      eArr[eb + 5] = cA.z;
    }
    posAttr.needsUpdate = true;
    edgeAttr.needsUpdate = true;

    if (earthTiltGroup.current && earthMesh.current) {
      scratch.localQuat
        .copy(earthTiltGroup.current.quaternion)
        .multiply(earthMesh.current.quaternion);
      scratch.invQuat.copy(scratch.localQuat).invert();

      earthUniforms.uTargetLocal.value
        .copy(scratch.targetDir)
        .applyQuaternion(scratch.invQuat)
        .normalize();
      earthUniforms.uTangentLocal.value
        .copy(scratch.T)
        .applyQuaternion(scratch.invQuat)
        .normalize();
      earthUniforms.uBitangentLocal.value
        .copy(scratch.B)
        .applyQuaternion(scratch.invQuat)
        .normalize();
    }

    if (earthTiltGroup.current && cloudMesh.current) {
      scratch.localQuat
        .copy(earthTiltGroup.current.quaternion)
        .multiply(cloudMesh.current.quaternion);
      scratch.invQuat.copy(scratch.localQuat).invert();

      cloudUniforms.uTargetLocal.value
        .copy(scratch.targetDir)
        .applyQuaternion(scratch.invQuat)
        .normalize();
      cloudUniforms.uTangentLocal.value
        .copy(scratch.T)
        .applyQuaternion(scratch.invQuat)
        .normalize();
      cloudUniforms.uBitangentLocal.value
        .copy(scratch.B)
        .applyQuaternion(scratch.invQuat)
        .normalize();
    }

    if (systemGroup.current) {
      const targetRotY = isMobile ? Math.sin(t * 0.14) * 0.03 : pointer.current.x * 0.075;
      const targetRotX = isMobile ? 0 : pointer.current.y * 0.04;
      systemGroup.current.rotation.y = THREE.MathUtils.lerp(
        systemGroup.current.rotation.y,
        targetRotY,
        0.045
      );
      systemGroup.current.rotation.x = THREE.MathUtils.lerp(
        systemGroup.current.rotation.x,
        targetRotX,
        0.045
      );
    }
  });

  const groupPosition: [number, number, number] = isMobile
    ? [0.05, -4.35, -0.8]
    : [1.18, -4.58, -0.6];
  const segments = isMobile ? 64 : 112;

  return (
    <>
      <ambientLight intensity={0.42} />
      <directionalLight position={[6, 5, 5]} intensity={3.0} color="#fff6e5" />
      <directionalLight position={[-3, -4, 3]} intensity={1.4} color="#60a5fa" />
      <pointLight position={[2, 4, 3]} intensity={1.1} color="#fbbf24" />

      <StarField count={isMobile ? 280 : 650} />

      <group ref={systemGroup} position={groupPosition}>
        {/* India centered on upper-front horizon (rotY = 3.36 rad) */}
        <group ref={earthTiltGroup} rotation={[-0.42, 0, -0.05]}>
          <mesh ref={earthMesh} rotation={[0, 3.36, 0]}>
            <sphereGeometry args={[EARTH_RADIUS, segments, segments]} />
            <shaderMaterial
              vertexShader={EARTH_VERTEX_SHADER}
              fragmentShader={EARTH_FRAGMENT_SHADER}
              uniforms={earthUniforms}
            />
          </mesh>

          <mesh ref={cloudMesh} rotation={[0, 3.36, 0]}>
            <sphereGeometry args={[CLOUD_RADIUS, segments, segments]} />
            <shaderMaterial
              vertexShader={CLOUD_VERTEX_SHADER}
              fragmentShader={CLOUD_FRAGMENT_SHADER}
              uniforms={cloudUniforms}
              transparent
              depthWrite={false}
            />
          </mesh>
        </group>

        {/* Outer Rayleigh Atmospheric Rim */}
        <mesh>
          <sphereGeometry args={[EARTH_RADIUS * 1.038, segments, segments]} />
          <shaderMaterial
            vertexShader={HALO_VERTEX_SHADER}
            fragmentShader={HALO_FRAGMENT_SHADER}
            uniforms={haloUniforms}
            transparent
            depthWrite={false}
            side={THREE.BackSide}
            blending={THREE.AdditiveBlending}
          />
        </mesh>

        {/* Sweeping Amber Orbital Path */}
        <primitive object={orbitLine} />

        {/* Feathered Volumetric Radar Swath Pyramid */}
        <mesh geometry={beamGeo} frustumCulled={false}>
          <shaderMaterial
            vertexShader={BEAM_VERTEX_SHADER}
            fragmentShader={BEAM_FRAGMENT_SHADER}
            uniforms={beamUniforms}
            transparent
            depthWrite={false}
            blending={THREE.AdditiveBlending}
            side={THREE.DoubleSide}
          />
        </mesh>
        <primitive object={beamEdges} frustumCulled={false} />

        {/* Detailed EOS-04 / RISAT-Style Aerospace Satellite */}
        <group ref={satGroup} scale={isMobile ? 0.22 : 0.26}>
          <mesh rotation={[Math.PI / 2, Math.PI / 8, 0]}>
            <cylinderGeometry args={[0.68, 0.72, 1.35, 8]} />
            <meshStandardMaterial
              color="#eab308"
              bumpMap={kaptonBump}
              bumpScale={0.045}
              metalness={0.85}
              roughness={0.24}
            />
          </mesh>

          <mesh position={[0, 0, -0.68]} rotation={[Math.PI / 2, 0, 0]}>
            <cylinderGeometry args={[0.74, 0.74, 0.12, 16]} />
            <meshStandardMaterial color="#475569" metalness={0.85} roughness={0.28} />
          </mesh>
          <mesh position={[0, 0, 0.68]} rotation={[Math.PI / 2, 0, 0]}>
            <cylinderGeometry args={[0.72, 0.72, 0.14, 16]} />
            <meshStandardMaterial color="#64748b" metalness={0.88} roughness={0.24} />
          </mesh>

          <mesh position={[0, 0, -0.88]} rotation={[Math.PI / 2, 0, 0]}>
            <cylinderGeometry args={[0.32, 0.48, 0.34, 16]} />
            <meshStandardMaterial color="#334155" metalness={0.9} roughness={0.25} />
          </mesh>

          <mesh rotation={[0, 0, Math.PI / 2]}>
            <cylinderGeometry args={[0.055, 0.055, 2.1, 10]} />
            <meshStandardMaterial color="#cbd5e1" metalness={0.9} roughness={0.2} />
          </mesh>

          <group position={[-2.65, 0, 0]} rotation={[0.38, 0, 0]}>
            <mesh>
              <boxGeometry args={[3.5, 0.035, 1.12]} />
              <meshStandardMaterial
                map={solarTex}
                metalness={0.65}
                roughness={0.22}
                emissive="#2563eb"
                emissiveIntensity={0.35}
              />
            </mesh>
            <mesh position={[0, -0.025, 0]}>
              <boxGeometry args={[3.52, 0.02, 0.08]} />
              <meshStandardMaterial color="#94a3b8" metalness={0.85} roughness={0.28} />
            </mesh>
          </group>

          <group position={[2.65, 0, 0]} rotation={[0.38, 0, 0]}>
            <mesh>
              <boxGeometry args={[3.5, 0.035, 1.12]} />
              <meshStandardMaterial
                map={solarTex}
                metalness={0.65}
                roughness={0.22}
                emissive="#2563eb"
                emissiveIntensity={0.35}
              />
            </mesh>
            <mesh position={[0, -0.025, 0]}>
              <boxGeometry args={[3.52, 0.02, 0.08]} />
              <meshStandardMaterial color="#94a3b8" metalness={0.85} roughness={0.28} />
            </mesh>
          </group>

          <group position={[0, 0, 0.92]}>
            <mesh rotation={[Math.PI / 2, 0, 0]}>
              <cylinderGeometry args={[0.68, 0.16, 0.28, 32, 1, true]} />
              <meshStandardMaterial
                color="#f1f5f9"
                metalness={0.75}
                roughness={0.22}
                side={THREE.DoubleSide}
              />
            </mesh>
            <mesh position={[0, 0, 0.24]} rotation={[Math.PI / 2, 0, 0]}>
              <cylinderGeometry args={[0.07, 0.11, 0.36, 12]} />
              <meshStandardMaterial color="#d97706" metalness={0.85} roughness={0.25} />
            </mesh>
            <mesh position={[0, 0, 0.42]}>
              <sphereGeometry args={[0.075, 12, 12]} />
              <meshBasicMaterial color="#ff9e44" />
            </mesh>
          </group>

          <mesh position={[0.45, 0.62, -0.15]}>
            <cylinderGeometry args={[0.02, 0.02, 0.45, 8]} />
            <meshStandardMaterial color="#e2e8f0" metalness={0.9} roughness={0.2} />
          </mesh>
          <mesh position={[-0.38, 0.52, 0.25]}>
            <boxGeometry args={[0.18, 0.18, 0.24]} />
            <meshStandardMaterial color="#64748b" metalness={0.85} roughness={0.28} />
          </mesh>
        </group>
      </group>
    </>
  );
}

export function OrbitalCanvas() {
  const [isMobile, setIsMobile] = useState(
    () => typeof window !== "undefined" && window.innerWidth < 768
  );

  useEffect(() => {
    const onResize = () => setIsMobile(window.innerWidth < 768);
    window.addEventListener("resize", onResize, { passive: true });
    return () => window.removeEventListener("resize", onResize);
  }, []);

  return (
    <div
      className={`absolute inset-0 z-0 ${isMobile ? "pointer-events-none" : ""}`}
      aria-hidden="true"
    >
      <Canvas
        dpr={isMobile ? [1, 1.5] : [1, 2]}
        camera={{ position: [0, 0, isMobile ? 10.6 : 8.7], fov: isMobile ? 42 : 38 }}
        gl={{
          antialias: true,
          powerPreference: "high-performance",
          alpha: true,
          toneMapping: THREE.ACESFilmicToneMapping,
          toneMappingExposure: 1.18,
        }}
      >
        <OrbitalScene isMobile={isMobile} />
      </Canvas>
    </div>
  );
}
