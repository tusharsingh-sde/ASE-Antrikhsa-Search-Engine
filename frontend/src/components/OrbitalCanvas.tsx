import { useEffect, useMemo, useRef, useState } from "react";
import { Canvas, useFrame } from "@react-three/fiber";
import * as THREE from "three";

const EARTH_RADIUS = 3.25;
const ORBIT_RADIUS = 4.02;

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
    ctx.fillStyle = "#0f294a";
    ctx.fillRect(0, 0, 256, 128);
    ctx.strokeStyle = "#3b82f6";
    ctx.globalAlpha = 0.45;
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
    ctx.globalAlpha = 0.7;
    ctx.lineWidth = 3;
    ctx.strokeRect(1.5, 1.5, 253, 125);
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
  uniform vec3 uBeamLocalDir;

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
    vec3 sunDir = normalize(vec3(1.8, 1.4, 2.2));

    vec3 dayTex = texture2D(uDayMap, vUv).rgb;
    vec3 nightTex = texture2D(uNightMap, vUv).rgb;
    float specMask = texture2D(uSpecMap, vUv).r;
    vec2 cloudUv = vec2(fract(vUv.x + uTime * 0.0018), vUv.y);
    float cloud = texture2D(uCloudMap, cloudUv).r;

    // 1. Base Orbital Earth (Deep Twilight + Night City Lights + Subtle Blue Ocean Specular)
    float diff = max(dot(nWorld, sunDir), 0.0);
    vec3 darkOcean = vec3(0.015, 0.042, 0.095);
    vec3 darkLand = dayTex * vec3(0.16, 0.20, 0.24) + vec3(0.01, 0.015, 0.02);
    vec3 baseSurface = mix(darkLand, darkOcean, specMask * 0.85);
    baseSurface *= (0.45 + 0.65 * diff);

    // Golden city lights (real NASA Black Marble if loaded, otherwise subtle land highlights)
    if (uHasNightMap > 0.5) {
      float cityLuma = max(nightTex.r, max(nightTex.g, nightTex.b));
      vec3 warmCities = pow(nightTex, vec3(1.15)) * vec3(1.35, 1.02, 0.62) * (1.0 - specMask * 0.6);
      baseSurface += warmCities * smoothstep(0.06, 0.55, cityLuma) * 1.15;
    }

    // Subtle ocean sun glint
    vec3 halfVec = normalize(sunDir + viewDir);
    float glint = pow(max(dot(nWorld, halfVec), 0.0), 42.0) * specMask * 0.22;
    baseSurface += vec3(0.28, 0.58, 0.95) * glint;

    // Subtle drifting cloud deck over the base globe
    vec3 cloudColor = vec3(0.65, 0.78, 0.95) * (0.28 + 0.52 * diff);
    vec3 color = mix(baseSurface, cloudColor, cloud * 0.36);

    // 2. Crisp Rectangular SAR | OPTICAL Swath Projection
    vec3 P0 = normalize(uBeamLocalDir);
    float front = step(0.0, dot(vLocalPos, P0));

    vec3 east = normalize(cross(vec3(0.0, 1.0, 0.0), P0));
    vec3 north = normalize(cross(P0, east));

    // Inclined sun-synchronous orbital swath angle (~22 deg)
    float ca = 0.927;
    float sa = 0.375;
    vec3 T = east * ca + north * sa;
    vec3 B = -east * sa + north * ca;

    vec3 delta = vLocalPos - P0;
    float u = dot(delta, T);
    float v = dot(delta, B);

    float halfW = 0.165;
    float halfH = 0.115;

    float maskU = 1.0 - smoothstep(halfW - 0.0025, halfW + 0.0025, abs(u));
    float maskV = 1.0 - smoothstep(halfH - 0.0025, halfH + 0.0025, abs(v));
    float inSwath = front * maskU * maskV;

    // Crisp outer amber frame
    float dBox = max(abs(u) / halfW, abs(v) / halfH);
    float outerBorder = front * smoothstep(0.965, 0.99, dBox) * (1.0 - smoothstep(1.005, 1.028, dBox));

    // Fine 4x3 satellite tile grid inside the swath
    float gridU = abs(fract((u / halfW) * 2.0) - 0.5);
    float gridV = abs(fract((v / halfH) * 1.5) - 0.5);
    float internalGrid = max(
      smoothstep(0.478, 0.498, gridU),
      smoothstep(0.472, 0.498, gridV)
    ) * inSwath;

    // Left half (u < 0): Monochrome C-Band SAR Radar Backscatter (clouds pierced!)
    float luma = dot(dayTex, vec3(0.299, 0.587, 0.114));
    float speckle = hash21(floor(vec2(u, v) * 260.0) + floor(uTime * 3.0) * 0.07);
    float sarVal = clamp(pow(luma, 0.85) * 1.25 + (speckle - 0.5) * 0.18 + (1.0 - specMask) * 0.12, 0.05, 0.96);
    vec3 sarCol = vec3(sarVal) * vec3(0.96, 0.97, 1.0);

    // Right half (u >= 0): Crisp Daylight Optical RGB (clouds pierced!)
    vec3 optCol = pow(dayTex, vec3(0.82)) * vec3(1.18, 1.24, 1.08);
    optCol = mix(optCol, vec3(0.05, 0.25, 0.38), specMask * 0.45);

    float optSide = smoothstep(-0.002, 0.002, u);
    vec3 swathFill = mix(sarCol, optCol, optSide);

    // Animated radar scan bar gliding across the swath
    float scanPos = sin(uTime * 1.3) * halfH * 0.88;
    float scanBar = exp(-abs(v - scanPos) * 90.0) * inSwath;

    // Blend swath cleanly over the cloudy night Earth
    color = mix(color, swathFill, inSwath * 0.96);
    color += vec3(1.0, 0.72, 0.35) * internalGrid * 0.38;
    color += vec3(1.0, 0.55, 0.12) * outerBorder * 1.25;
    color += vec3(1.0, 0.92, 0.75) * (1.0 - smoothstep(0.0, 0.003, abs(u))) * inSwath * 0.85;
    color += vec3(1.0, 0.55, 0.15) * scanBar * 0.35;

    // 3. Atmospheric Blue Limb Glow (Fresnel)
    float fresnel = pow(1.0 - max(dot(nWorld, viewDir), 0.0), 3.6);
    vec3 atmoColor = vec3(0.22, 0.58, 1.0);
    color += atmoColor * fresnel * (0.65 + 0.55 * diff);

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
    // vUv.y: 1.0 at satellite antenna, 0.0 at Earth swath footprint
    float lengthFade = smoothstep(0.0, 0.18, vUv.y) * (1.0 - smoothstep(0.82, 1.0, vUv.y));
    float pulse = 0.78 + 0.22 * sin(vUv.y * 26.0 - uTime * 5.0);
    vec3 amber = vec3(1.0, 0.52, 0.12);
    float alpha = lengthFade * pulse * 0.22;
    gl_FragColor = vec4(amber, alpha);
  }
`;

function StarField({ count }: { count: number }) {
  const positions = useMemo(() => {
    const arr = new Float32Array(count * 3);
    for (let i = 0; i < count; i++) {
      const r = 14 + Math.random() * 22;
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
      <pointsMaterial color="#cbd5e1" size={0.04} transparent opacity={0.5} sizeAttenuation />
    </points>
  );
}

function OrbitalScene({ isMobile }: { isMobile: boolean }) {
  const systemGroup = useRef<THREE.Group>(null);
  const earthMesh = useRef<THREE.Mesh>(null);
  const satGroup = useRef<THREE.Group>(null);
  const beamMesh = useRef<THREE.Mesh>(null);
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
      uBeamLocalDir: { value: new THREE.Vector3(0.22, 0.92, 0.32).normalize() },
    }),
    []
  );

  const beamUniforms = useMemo(() => ({ uTime: { value: 0 } }), []);

  // Load local NASA/Three.js textures cleanly with zero crash if any file is absent
  useEffect(() => {
    const loader = new THREE.TextureLoader();
    const loaded: THREE.Texture[] = [];

    const loadTex = (
      url: string,
      onLoad: (tex: THREE.Texture) => void,
      srgb = false
    ) => {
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
          // Keep graceful fallback texture
        }
      );
    };

    loadTex("/textures/earth_day.jpg", (t) => {
      earthUniforms.uDayMap.value = t;
    }, true);
    loadTex("/textures/earth_night.jpg", (t) => {
      earthUniforms.uNightMap.value = t;
      earthUniforms.uHasNightMap.value = 1.0;
    }, true);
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

  const orbitArcLine = useMemo(() => {
    const pts: THREE.Vector3[] = [];
    for (let i = 0; i <= 140; i++) {
      const a = -0.95 + (i / 140) * 1.9;
      const p = new THREE.Vector3(
        Math.sin(a) * 0.92 + 0.16,
        Math.cos(a) * 0.95,
        0.26 - Math.sin(a) * 0.12
      )
        .normalize()
        .multiplyScalar(ORBIT_RADIUS);
      pts.push(p);
    }
    const geo = new THREE.BufferGeometry().setFromPoints(pts);
    const mat = new THREE.LineBasicMaterial({
      color: "#F59E0B",
      transparent: true,
      opacity: 0.35,
    });
    return new THREE.Line(geo, mat);
  }, []);

  useEffect(
    () => () => {
      orbitArcLine.geometry.dispose();
      (orbitArcLine.material as THREE.Material).dispose();
    },
    [orbitArcLine]
  );

  useEffect(() => {
    if (isMobile) return;
    const onMove = (e: PointerEvent) => {
      pointer.current.x = (e.clientX / window.innerWidth) * 2 - 1;
      pointer.current.y = (e.clientY / window.innerHeight) * 2 - 1;
    };
    window.addEventListener("pointermove", onMove, { passive: true });
    return () => window.removeEventListener("pointermove", onMove);
  }, [isMobile]);

  const satDir = useMemo(() => new THREE.Vector3(), []);
  const satPos = useMemo(() => new THREE.Vector3(), []);
  const earthCenter = useMemo(() => new THREE.Vector3(0, 0, 0), []);
  const upVec = useMemo(() => new THREE.Vector3(0, 1, 0), []);
  const yAxis = useMemo(() => new THREE.Vector3(0, 1, 0), []);
  const beamQuat = useMemo(() => new THREE.Quaternion(), []);
  const twistQuat = useMemo(() => new THREE.Quaternion(), []);
  const beamLocalDir = useMemo(() => new THREE.Vector3(), []);

  useFrame((state, delta) => {
    const t = state.clock.getElapsedTime();
    earthUniforms.uTime.value = t;
    beamUniforms.uTime.value = t;

    // Keep India centered on the horizon with a very slow, cinematic Earth drift
    if (earthMesh.current) {
      earthMesh.current.rotation.y += delta * 0.018;
    }

    // Satellite glides gently along the visible upper-right orbital arc (never leaves frame)
    const sweep = 0.12 + Math.sin(t * 0.22) * 0.14;
    satDir
      .set(
        Math.sin(sweep) * 0.92 + 0.16,
        Math.cos(sweep) * 0.95,
        0.26 - Math.sin(sweep) * 0.12
      )
      .normalize();

    satPos.copy(satDir).multiplyScalar(ORBIT_RADIUS);

    if (satGroup.current) {
      satGroup.current.position.copy(satPos);
      satGroup.current.lookAt(earthCenter);
    }

    // Align 4-sided amber volumetric radar pyramid from satellite antenna down to swath
    if (beamMesh.current) {
      const beamLen = ORBIT_RADIUS - EARTH_RADIUS;
      beamMesh.current.position.copy(satDir).multiplyScalar(EARTH_RADIUS + beamLen * 0.5);
      beamQuat.setFromUnitVectors(upVec, satDir);
      twistQuat.setFromAxisAngle(upVec, Math.PI * 0.25 + 0.35);
      beamMesh.current.quaternion.copy(beamQuat).multiply(twistQuat);
    }

    // Convert beam direction into rotating Earth mesh's local space so swath tracks 1:1
    const rotY = earthMesh.current ? earthMesh.current.rotation.y : 0;
    beamLocalDir.copy(satDir).applyAxisAngle(yAxis, -rotY);
    earthUniforms.uBeamLocalDir.value.copy(beamLocalDir);

    // Subtle cursor-responsive parallax on desktop
    if (systemGroup.current) {
      const targetRotY = isMobile ? Math.sin(t * 0.14) * 0.04 : pointer.current.x * 0.1;
      const targetRotX = isMobile ? 0.02 : pointer.current.y * 0.06;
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

  // Curved planetary horizon in lower-right (desktop) / upper-center (mobile)
  const groupPosition: [number, number, number] = isMobile
    ? [0, -2.55, -0.8]
    : [0.95, -2.85, 0];
  const segments = isMobile ? 48 : 80;

  return (
    <>
      <ambientLight intensity={0.5} />
      <directionalLight position={[5, 4, 5]} intensity={1.9} color="#fff7ed" />
      <pointLight position={[-4, 2, 3]} intensity={0.6} color="#38bdf8" />

      <StarField count={isMobile ? 240 : 520} />

      <group ref={systemGroup} position={groupPosition}>
        {/* Real-Texture Earth Sphere (initial rotation centers India on horizon) */}
        <mesh ref={earthMesh} rotation={[0.42, 3.22, 0]}>
          <sphereGeometry args={[EARTH_RADIUS, segments, segments]} />
          <shaderMaterial
            vertexShader={EARTH_VERTEX_SHADER}
            fragmentShader={EARTH_FRAGMENT_SHADER}
            uniforms={earthUniforms}
          />
        </mesh>

        {/* Crisp Blue Atmospheric Limb Halo */}
        <mesh>
          <sphereGeometry args={[EARTH_RADIUS * 1.028, segments, segments]} />
          <meshBasicMaterial
            color="#38bdf8"
            transparent
            opacity={0.11}
            side={THREE.BackSide}
            depthWrite={false}
          />
        </mesh>

        {/* Subtle Amber Orbital Path Arc */}
        <primitive object={orbitArcLine} />

        {/* 4-Sided Rectangular Volumetric Radar Swath Beam */}
        <mesh ref={beamMesh}>
          <cylinderGeometry args={[0.04, 0.72, ORBIT_RADIUS - EARTH_RADIUS, 4, 1, true]} />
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

        {/* Detailed Procedural RISAT-Style SAR Satellite */}
        <group ref={satGroup} scale={0.17}>
          {/* Gold Multi-Layer Insulation Bus */}
          <mesh>
            <boxGeometry args={[1.05, 1.05, 1.35]} />
            <meshStandardMaterial color="#d97706" metalness={0.82} roughness={0.26} />
          </mesh>
          {/* Metallic Instrument Collar */}
          <mesh position={[0, 0, 0.72]}>
            <boxGeometry args={[0.82, 0.82, 0.25]} />
            <meshStandardMaterial color="#cbd5e1" metalness={0.75} roughness={0.3} />
          </mesh>
          {/* Left & Right Struts */}
          <mesh position={[-0.78, 0, 0]} rotation={[0, 0, Math.PI / 2]}>
            <cylinderGeometry args={[0.06, 0.06, 0.65, 8]} />
            <meshStandardMaterial color="#94a3b8" metalness={0.8} roughness={0.3} />
          </mesh>
          <mesh position={[0.78, 0, 0]} rotation={[0, 0, Math.PI / 2]}>
            <cylinderGeometry args={[0.06, 0.06, 0.65, 8]} />
            <meshStandardMaterial color="#94a3b8" metalness={0.8} roughness={0.3} />
          </mesh>
          {/* Gridded Solar Wings */}
          <mesh position={[-2.55, 0, 0]}>
            <boxGeometry args={[3.1, 0.05, 1.15]} />
            <meshStandardMaterial
              map={solarTex}
              metalness={0.55}
              roughness={0.28}
              emissive="#1d4ed8"
              emissiveIntensity={0.15}
            />
          </mesh>
          <mesh position={[2.55, 0, 0]}>
            <boxGeometry args={[3.1, 0.05, 1.15]} />
            <meshStandardMaterial
              map={solarTex}
              metalness={0.55}
              roughness={0.28}
              emissive="#1d4ed8"
              emissiveIntensity={0.15}
            />
          </mesh>
          {/* Earth-Facing C-Band SAR Dish */}
          <mesh position={[0, 0, 1.02]} rotation={[Math.PI / 2, 0, 0]}>
            <cylinderGeometry args={[0.62, 0.14, 0.34, 24]} />
            <meshStandardMaterial color="#f1f5f9" metalness={0.65} roughness={0.3} />
          </mesh>
          {/* Active Beacon */}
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
        camera={{ position: [0, 0.18, isMobile ? 6.8 : 5.75], fov: 40 }}
        gl={{ antialias: true, powerPreference: "high-performance", alpha: true }}
      >
        <OrbitalScene isMobile={isMobile} />
      </Canvas>
    </div>
  );
}
