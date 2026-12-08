import { useEffect, useMemo, useRef, useState } from "react";
import { Canvas, useFrame } from "@react-three/fiber";
import * as THREE from "three";

const EARTH_RADIUS = 5.2;
const ORBIT_RADIUS = 6.32;
const SWATH_HALF_W = 0.145;
const SWATH_HALF_H = 0.095;

function createFallbackTexture(rgba: [number, number, number, number]): THREE.Texture {
  const tex = new THREE.DataTexture(new Uint8Array(rgba), 1, 1, THREE.RGBAFormat);
  tex.needsUpdate = true;
  return tex;
}

function createSolarPanelTexture(): THREE.CanvasTexture {
  const canvas = document.createElement("canvas");
  canvas.width = 256;
  canvas.height = 128;
  const ctx = canvas.getContext("2d");
  if (ctx) {
    ctx.fillStyle = "#0b1f3a";
    ctx.fillRect(0, 0, 256, 128);
    ctx.strokeStyle = "#60a5fa";
    ctx.globalAlpha = 0.5;
    ctx.lineWidth = 2;
    for (let x = 0; x <= 256; x += 32) {
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, 128);
      ctx.stroke();
    }
    for (let y = 0; y <= 128; y += 32) {
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(256, y);
      ctx.stroke();
    }
    ctx.strokeStyle = "#93c5fd";
    ctx.globalAlpha = 0.85;
    ctx.lineWidth = 4;
    ctx.strokeRect(2, 2, 252, 124);
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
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
  uniform sampler2D uCloudMap;
  uniform sampler2D uSpecMap;
  uniform float uHasNightMap;
  uniform float uTime;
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
    vec3 nWorld = normalize(vWorldNormal);
    vec3 viewDir = normalize(cameraPosition - vWorldPos);
    vec3 sunDir = normalize(vec3(1.4, 2.2, 1.8));

    vec3 dayTex = texture2D(uDayMap, vUv).rgb;
    vec3 nightTex = texture2D(uNightMap, vUv).rgb;
    float specMask = texture2D(uSpecMap, vUv).r;
    vec2 cloudUv = vec2(fract(vUv.x + uTime * 0.0014), vUv.y);
    float cloud = texture2D(uCloudMap, cloudUv).r;

    // 1. Base Dark Orbital Earth with City Lights + Subtle Cloud Deck
    float diff = max(dot(nWorld, sunDir), 0.0);
    vec3 oceanCol = vec3(0.012, 0.042, 0.098);
    vec3 landCol = dayTex * vec3(0.24, 0.28, 0.32) + vec3(0.01, 0.014, 0.02);
    vec3 baseSurface = mix(landCol, oceanCol, specMask * 0.85);
    baseSurface *= (0.42 + 0.72 * diff);

    if (uHasNightMap > 0.5) {
      float cityLuma = max(nightTex.r, max(nightTex.g, nightTex.b));
      vec3 warmLights = pow(nightTex, vec3(1.1)) * vec3(1.5, 1.05, 0.55) * (1.0 - specMask * 0.65);
      baseSurface += warmLights * smoothstep(0.05, 0.5, cityLuma) * 1.25;
    }

    // Subtle ocean glint + orbital cloud cover
    vec3 halfVec = normalize(sunDir + viewDir);
    float glint = pow(max(dot(nWorld, halfVec), 0.0), 48.0) * specMask * 0.24;
    baseSurface += vec3(0.32, 0.65, 1.0) * glint;

    vec3 cloudColor = vec3(0.72, 0.84, 0.98) * (0.28 + 0.58 * diff);
    vec3 color = mix(baseSurface, cloudColor, cloud * 0.34);

    // 2. Exact Gnomonic Rectangular SAR | OPTICAL Swath Projection
    // Matches the 4 corners of the volumetric radar beam pyramid 1:1
    float proj = dot(vLocalPos, uTargetLocal);
    float front = step(0.15, proj);
    float safeProj = max(proj, 0.15);
    float u = dot(vLocalPos, uTangentLocal) / safeProj;
    float v = dot(vLocalPos, uBitangentLocal) / safeProj;

    float maskU = 1.0 - smoothstep(uHalfW - 0.0022, uHalfW + 0.0022, abs(u));
    float maskV = 1.0 - smoothstep(uHalfH - 0.0022, uHalfH + 0.0022, abs(v));
    float inSwath = front * maskU * maskV;

    // Crisp glowing amber outer perimeter
    float dBox = max(abs(u) / uHalfW, abs(v) / uHalfH);
    float outerBorder = front * smoothstep(0.968, 0.992, dBox) * (1.0 - smoothstep(1.006, 1.03, dBox));

    // Fine 4x3 satellite patch grid inside swath
    float gu = abs(fract((u / uHalfW) * 2.0) - 0.5);
    float gv = abs(fract((v / uHalfH) * 1.5) - 0.5);
    float innerGrid = max(
      smoothstep(0.478, 0.498, gu),
      smoothstep(0.472, 0.498, gv)
    ) * inSwath;

    // Left Half (u < 0): High-contrast Monochrome SAR Radar (pierces clouds)
    float luma = dot(dayTex, vec3(0.299, 0.587, 0.114));
    float speckle = hash21(floor(vec2(u, v) * 320.0) + floor(uTime * 3.0) * 0.07);
    float sarVal = clamp(pow(luma, 0.82) * 1.35 + (speckle - 0.5) * 0.18 + (1.0 - specMask) * 0.12, 0.06, 0.96);
    vec3 sarCol = vec3(sarVal) * vec3(0.95, 0.96, 1.0);

    // Right Half (u >= 0): Vivid Daylight Optical RGB (pierces clouds)
    vec3 optCol = pow(dayTex, vec3(0.76)) * vec3(1.15, 1.32, 1.02);
    optCol = mix(optCol, vec3(0.06, 0.28, 0.42), specMask * 0.4);

    float optMask = smoothstep(-0.0018, 0.0018, u);
    vec3 swathFill = mix(sarCol, optCol, optMask);

    // Active radar scanning bar gliding vertically across the tile grid
    float scanV = sin(uTime * 1.4) * uHalfH * 0.88;
    float scanBar = exp(-abs(v - scanV) * 95.0) * inSwath;
    float centerLine = (1.0 - smoothstep(0.0, 0.0028, abs(u))) * inSwath;

    // Composite swath over night/cloudy Earth
    color = mix(color, swathFill, inSwath * 0.97);
    color += vec3(1.0, 0.78, 0.42) * innerGrid * 0.42;
    color += vec3(1.0, 0.54, 0.1) * outerBorder * 1.35;
    color += vec3(1.0, 0.95, 0.82) * centerLine * 0.95;
    color += vec3(1.0, 0.58, 0.16) * scanBar * 0.42;

    // 3. Electric Orbital Horizon Atmosphere (Fresnel Limb Glow)
    float fresnel = pow(1.0 - max(dot(nWorld, viewDir), 0.0), 3.4);
    vec3 limbCol = vec3(0.28, 0.66, 1.0);
    color += limbCol * fresnel * (0.85 + 0.65 * diff);

    gl_FragColor = vec4(color, 1.0);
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
    // vUv.y: 1.0 at satellite antenna dish, 0.0 at ground swath perimeter
    float vertFade = smoothstep(0.0, 0.12, vUv.y) * (0.28 + 0.72 * pow(vUv.y, 1.3));
    float sideFade = 1.0 - 0.35 * abs(vUv.x - 0.5) * 2.0;
    float scanWave = 0.82 + 0.18 * sin(vUv.y * 28.0 - uTime * 5.2);
    vec3 warmAmber = mix(vec3(1.0, 0.46, 0.08), vec3(1.0, 0.78, 0.42), pow(vUv.y, 1.6));
    float alpha = vertFade * sideFade * scanWave * 0.28;
    gl_FragColor = vec4(warmAmber, alpha);
  }
`;

const HALO_VERTEX_SHADER = /* glsl */ `
  varying vec3 vNormal;
  varying vec3 vViewDir;
  void main() {
    vec4 worldPos = modelMatrix * vec4(position, 1.0);
    vNormal = normalize(mat3(modelMatrix) * normal);
    vViewDir = normalize(cameraPosition - worldPos.xyz);
    gl_Position = projectionMatrix * viewMatrix * worldPos;
  }
`;

const HALO_FRAGMENT_SHADER = /* glsl */ `
  varying vec3 vNormal;
  varying vec3 vViewDir;
  void main() {
    float rim = pow(clamp(1.0 - abs(dot(vNormal, vViewDir)), 0.0, 1.0), 4.2);
    gl_FragColor = vec4(0.28, 0.68, 1.0, rim * 0.55);
  }
`;

function StarField({ count }: { count: number }) {
  const positions = useMemo(() => {
    const arr = new Float32Array(count * 3);
    for (let i = 0; i < count; i++) {
      const r = 18 + Math.random() * 26;
      const theta = Math.random() * Math.PI * 2;
      const phi = Math.acos(2 * Math.random() - 1);
      arr[i * 3] = r * Math.sin(phi) * Math.cos(theta);
      arr[i * 3 + 1] = r * Math.sin(phi) * Math.sin(theta);
      arr[i * 3 + 2] = r * Math.cos(phi);
    }
    return arr;
  }, [count]);

  return (
    <points>
      <bufferGeometry>
        <bufferAttribute attach="attributes-position" count={count} array={positions} itemSize={3} />
      </bufferGeometry>
      <pointsMaterial color="#cbd5e1" size={0.045} transparent opacity={0.55} sizeAttenuation />
    </points>
  );
}

function OrbitalScene({ isMobile }: { isMobile: boolean }) {
  const systemGroup = useRef<THREE.Group>(null);
  const earthTiltGroup = useRef<THREE.Group>(null);
  const earthMesh = useRef<THREE.Mesh>(null);
  const satGroup = useRef<THREE.Group>(null);
  const pointer = useRef({ x: 0, y: 0 });

  const solarTex = useMemo(() => createSolarPanelTexture(), []);
  useEffect(() => () => solarTex.dispose(), [solarTex]);

  const earthUniforms = useMemo(
    () => ({
      uDayMap: { value: createFallbackTexture([26, 48, 72, 255]) },
      uNightMap: { value: createFallbackTexture([0, 0, 0, 255]) },
      uCloudMap: { value: createFallbackTexture([0, 0, 0, 255]) },
      uSpecMap: { value: createFallbackTexture([128, 128, 128, 255]) },
      uHasNightMap: { value: 0.0 },
      uTime: { value: 0 },
      uTargetLocal: { value: new THREE.Vector3(0, 0.8, 0.6).normalize() },
      uTangentLocal: { value: new THREE.Vector3(1, 0, 0) },
      uBitangentLocal: { value: new THREE.Vector3(0, 0, 1) },
      uHalfW: { value: SWATH_HALF_W },
      uHalfH: { value: SWATH_HALF_H },
    }),
    []
  );

  const beamUniforms = useMemo(() => ({ uTime: { value: 0 } }), []);

  // Load local NASA / Three.js Earth textures
  useEffect(() => {
    const loader = new THREE.TextureLoader();
    const loaded: THREE.Texture[] = [];

    const loadTex = (url: string, onLoad: (tex: THREE.Texture) => void, srgb = false) => {
      loader.load(
        url,
        (tex) => {
          tex.wrapS = THREE.RepeatWrapping;
          tex.wrapT = THREE.ClampToEdgeWrapping;
          tex.anisotropy = 8;
          if (srgb) tex.colorSpace = THREE.SRGBColorSpace;
          loaded.push(tex);
          onLoad(tex);
        },
        undefined,
        () => {
          // Keep fallback if texture missing
        }
      );
    };

    loadTex(
      "/textures/earth_day.jpg",
      (t) => {
        earthUniforms.uDayMap.value = t;
      },
      true
    );
    loadTex(
      "/textures/earth_night.jpg",
      (t) => {
        earthUniforms.uNightMap.value = t;
        earthUniforms.uHasNightMap.value = 1.0;
      },
      true
    );
    loadTex("/textures/earth_clouds.png", (t) => {
      earthUniforms.uCloudMap.value = t;
    });
    loadTex("/textures/earth_specular.jpg", (t) => {
      earthUniforms.uSpecMap.value = t;
    });

    return () => {
      loaded.forEach((t) => t.dispose());
    };
  }, [earthUniforms]);

  // Sweeping amber orbital track passing right through the satellite's path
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
      opacity: 0.34,
    });
    return new THREE.Line(geo, mat);
  }, []);

  // Dynamic 4-sided pyramid beam geometry (12 vertices = 4 triangles) + 4 glowing edge rays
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
      color: "#ff9b3d",
      transparent: true,
      opacity: 0.45,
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

  // Scratch vectors to avoid per-frame GC allocations
  const scratch = useMemo(
    () => ({
      satDir: new THREE.Vector3(),
      satPos: new THREE.Vector3(),
      dishPos: new THREE.Vector3(),
      targetDir: new THREE.Vector3(),
      targetPos: new THREE.Vector3(),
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
      earthLocalQuat: new THREE.Quaternion(),
      invEarthQuat: new THREE.Quaternion(),
    }),
    []
  );

  useFrame((state, delta) => {
    const t = state.clock.getElapsedTime();
    earthUniforms.uTime.value = t;
    beamUniforms.uTime.value = t;

    // 1. Slow, continuous Earth rotation under the radar swath
    if (earthMesh.current) {
      earthMesh.current.rotation.y += delta * 0.022;
    }

    // 2. Satellite gently glides along upper-right orbital arc (stays cleanly framed)
    const sweep = (isMobile ? 0.04 : 0.14) + Math.sin(t * 0.24) * (isMobile ? 0.08 : 0.1);
    scratch.satDir
      .set(
        Math.sin(sweep) * 0.94 + 0.08,
        Math.cos(sweep) * 0.96,
        0.22 - Math.sin(sweep) * 0.08
      )
      .normalize();
    scratch.satPos.copy(scratch.satDir).multiplyScalar(ORBIT_RADIUS);

    // 3. Side-looking SAR ground target on the visible front-upper Earth dome
    const targetSweep = sweep - 0.06;
    scratch.targetDir
      .set(
        Math.sin(targetSweep) * 0.65 + (isMobile ? -0.02 : 0.04),
        0.79,
        0.61 - Math.sin(targetSweep) * 0.05
      )
      .normalize();
    scratch.targetPos.copy(scratch.targetDir).multiplyScalar(EARTH_RADIUS);

    if (satGroup.current) {
      satGroup.current.position.copy(scratch.satPos);
      satGroup.current.lookAt(
        systemGroup.current
          ? scratch.targetPos.clone().applyMatrix4(systemGroup.current.matrixWorld)
          : scratch.targetPos
      );
    }

    // 4. Compute exact tangent frame (T, B) & 4 ground corners on the sphere surface
    scratch.east.crossVectors(scratch.up, scratch.targetDir).normalize();
    scratch.north.crossVectors(scratch.targetDir, scratch.east).normalize();

    const tiltAngle = 0.28; // ~16 deg sun-synchronous orbital swath tilt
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

    // Origin of beam slightly offset from satellite center toward the antenna dish
    scratch.dishPos
      .copy(scratch.targetPos)
      .sub(scratch.satPos)
      .normalize()
      .multiplyScalar(0.18)
      .add(scratch.satPos);

    // Update 4 pyramid faces so beam lands with exact precision on the shader rectangle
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

    // 5. Transform (targetDir, T, B) into rotating Earth mesh's local space
    if (earthTiltGroup.current && earthMesh.current) {
      scratch.earthLocalQuat
        .copy(earthTiltGroup.current.quaternion)
        .multiply(earthMesh.current.quaternion);
      scratch.invEarthQuat.copy(scratch.earthLocalQuat).invert();

      earthUniforms.uTargetLocal.value
        .copy(scratch.targetDir)
        .applyQuaternion(scratch.invEarthQuat)
        .normalize();
      earthUniforms.uTangentLocal.value
        .copy(scratch.T)
        .applyQuaternion(scratch.invEarthQuat)
        .normalize();
      earthUniforms.uBitangentLocal.value
        .copy(scratch.B)
        .applyQuaternion(scratch.invEarthQuat)
        .normalize();
    }

    // 6. Subtle cursor-responsive parallax on desktop
    if (systemGroup.current) {
      const targetRotY = isMobile ? Math.sin(t * 0.14) * 0.03 : pointer.current.x * 0.08;
      const targetRotX = isMobile ? 0 : pointer.current.y * 0.045;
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

  // Only the TOP dome of the Earth rises from the bottom-right horizon
  const groupPosition: [number, number, number] = isMobile
    ? [0.05, -4.45, -0.8]
    : [1.15, -4.78, -0.5];
  const segments = isMobile ? 56 : 96;

  return (
    <>
      <ambientLight intensity={0.55} />
      <directionalLight position={[4, 6, 5]} intensity={2.1} color="#fff7ed" />
      <pointLight position={[-4, 3, 4]} intensity={0.7} color="#38bdf8" />

      <StarField count={isMobile ? 260 : 600} />

      <group ref={systemGroup} position={groupPosition}>
        {/* Tilted Earth wrapper so South Asia / India curves across the upper horizon */}
        <group ref={earthTiltGroup} rotation={[-0.44, 0, -0.06]}>
          <mesh ref={earthMesh} rotation={[0, 3.28, 0]}>
            <sphereGeometry args={[EARTH_RADIUS, segments, segments]} />
            <shaderMaterial
              vertexShader={EARTH_VERTEX_SHADER}
              fragmentShader={EARTH_FRAGMENT_SHADER}
              uniforms={earthUniforms}
            />
          </mesh>
        </group>

        {/* Outer Glowing Blue Atmospheric Horizon Shell */}
        <mesh>
          <sphereGeometry args={[EARTH_RADIUS * 1.032, segments, segments]} />
          <shaderMaterial
            vertexShader={HALO_VERTEX_SHADER}
            fragmentShader={HALO_FRAGMENT_SHADER}
            transparent
            depthWrite={false}
            side={THREE.BackSide}
            blending={THREE.AdditiveBlending}
          />
        </mesh>

        {/* Sweeping Amber Orbital Track */}
        <primitive object={orbitLine} />

        {/* Pixel-Locked Volumetric Amber Radar Swath Pyramid + Edge Rays */}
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

        {/* Detailed Procedural RISAT-Style SAR Satellite */}
        <group ref={satGroup} scale={isMobile ? 0.22 : 0.26}>
          {/* Gold Multi-Layer Insulation Bus */}
          <mesh>
            <boxGeometry args={[1.05, 1.05, 1.35]} />
            <meshStandardMaterial color="#e08a1e" metalness={0.82} roughness={0.25} />
          </mesh>
          {/* Instrument Collar */}
          <mesh position={[0, 0, 0.72]}>
            <boxGeometry args={[0.84, 0.84, 0.24]} />
            <meshStandardMaterial color="#cbd5e1" metalness={0.78} roughness={0.28} />
          </mesh>
          {/* Solar Wing Struts */}
          <mesh position={[-0.78, 0, 0]} rotation={[0, 0, Math.PI / 2]}>
            <cylinderGeometry args={[0.06, 0.06, 0.65, 8]} />
            <meshStandardMaterial color="#94a3b8" metalness={0.8} roughness={0.3} />
          </mesh>
          <mesh position={[0.78, 0, 0]} rotation={[0, 0, Math.PI / 2]}>
            <cylinderGeometry args={[0.06, 0.06, 0.65, 8]} />
            <meshStandardMaterial color="#94a3b8" metalness={0.8} roughness={0.3} />
          </mesh>
          {/* Left & Right Gridded Solar Panels */}
          <mesh position={[-2.6, 0, 0]} rotation={[0.35, 0, 0]}>
            <boxGeometry args={[3.2, 0.05, 1.2]} />
            <meshStandardMaterial
              map={solarTex}
              metalness={0.5}
              roughness={0.25}
              emissive="#1d4ed8"
              emissiveIntensity={0.2}
            />
          </mesh>
          <mesh position={[2.6, 0, 0]} rotation={[0.35, 0, 0]}>
            <boxGeometry args={[3.2, 0.05, 1.2]} />
            <meshStandardMaterial
              map={solarTex}
              metalness={0.5}
              roughness={0.25}
              emissive="#1d4ed8"
              emissiveIntensity={0.2}
            />
          </mesh>
          {/* Parabolic C-Band SAR Dish Aimed at Swath */}
          <mesh position={[0, 0, 1.02]} rotation={[Math.PI / 2, 0, 0]}>
            <cylinderGeometry args={[0.64, 0.14, 0.34, 24]} />
            <meshStandardMaterial color="#f8fafc" metalness={0.65} roughness={0.28} />
          </mesh>
          {/* Telemetry Beacon */}
          <mesh position={[0, 0.68, 0]}>
            <sphereGeometry args={[0.12, 12, 12]} />
            <meshBasicMaterial color="#FF6B00" />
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
        camera={{ position: [0, 0, isMobile ? 10.6 : 8.5], fov: isMobile ? 42 : 38 }}
        gl={{ antialias: true, powerPreference: "high-performance", alpha: true }}
      >
        <OrbitalScene isMobile={isMobile} />
      </Canvas>
    </div>
  );
}
