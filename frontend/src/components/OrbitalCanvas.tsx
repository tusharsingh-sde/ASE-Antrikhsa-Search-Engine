import { useEffect, useMemo, useRef, useState } from "react";
import { Canvas, useFrame } from "@react-three/fiber";
import * as THREE from "three";

const EARTH_RADIUS = 2.05;
const ORBIT_RADIUS = 2.95;

const EARTH_VERTEX_SHADER = /* glsl */ `
  varying vec3 vNormal;
  varying vec3 vWorldPos;
  varying vec3 vLocalPos;

  void main() {
    vLocalPos = normalize(position);
    vec4 worldPos = modelMatrix * vec4(position, 1.0);
    vWorldPos = worldPos.xyz;
    vNormal = normalize(mat3(modelMatrix) * normal);
    gl_Position = projectionMatrix * viewMatrix * worldPos;
  }
`;

const EARTH_FRAGMENT_SHADER = /* glsl */ `
  uniform float uTime;
  uniform vec3 uBeamDir;
  varying vec3 vNormal;
  varying vec3 vWorldPos;
  varying vec3 vLocalPos;

  // Compact 3D value noise for procedural orbital terrain
  float hash(vec3 p) {
    p = fract(p * 0.3183099 + 0.1);
    p *= 17.0;
    return fract(p.x * p.y * p.z * (p.x + p.y + p.z));
  }

  float noise(vec3 x) {
    vec3 i = floor(x);
    vec3 f = fract(x);
    f = f * f * (3.0 - 2.0 * f);
    return mix(
      mix(mix(hash(i + vec3(0,0,0)), hash(i + vec3(1,0,0)), f.x),
          mix(hash(i + vec3(0,1,0)), hash(i + vec3(1,1,0)), f.x), f.y),
      mix(mix(hash(i + vec3(0,0,1)), hash(i + vec3(1,0,1)), f.x),
          mix(hash(i + vec3(0,1,1)), hash(i + vec3(1,1,1)), f.x), f.y),
      f.z
    );
  }

  float fbm(vec3 p) {
    float v = 0.0;
    float a = 0.52;
    for (int i = 0; i < 5; i++) {
      v += a * noise(p);
      p = p * 2.04 + vec3(1.7, 9.2, 4.3);
      a *= 0.5;
    }
    return v;
  }

  void main() {
    vec3 n = normalize(vNormal);
    vec3 viewDir = normalize(cameraPosition - vWorldPos);
    vec3 sunDir = normalize(vec3(2.4, 1.5, 2.2));

    // Procedural continent + fine elevation relief
    float continent = fbm(vLocalPos * 2.55);
    float detail = fbm(vLocalPos * 10.5);
    float landMask = smoothstep(0.49, 0.54, continent);
    float coast = smoothstep(0.47, 0.505, continent) - smoothstep(0.505, 0.54, continent);

    // Subtle lat/lon orbital reticle grid
    float lat = asin(clamp(vLocalPos.y, -1.0, 1.0));
    float lon = atan(vLocalPos.z, vLocalPos.x);
    float gridLat = smoothstep(0.965, 1.0, abs(cos(lat * 18.0)));
    float gridLon = smoothstep(0.965, 1.0, abs(cos(lon * 18.0)));
    float grid = max(gridLat, gridLon) * 0.16;

    // Base dark orbital palette
    vec3 oceanCol = vec3(0.015, 0.024, 0.042);
    vec3 landDark = vec3(0.055, 0.068, 0.088) + detail * 0.04;
    vec3 baseCol = mix(oceanCol, landDark, landMask);

    // Topographic contour lines on land
    float contour = smoothstep(0.86, 0.96, abs(sin((continent + detail * 0.18) * 58.0))) * landMask;
    baseCol += vec3(0.08, 0.12, 0.16) * contour * 0.45;
    baseCol += vec3(0.18, 0.25, 0.34) * coast * 0.45;
    baseCol += vec3(0.10, 0.16, 0.24) * grid;

    // Diffuse orbital lighting
    float diff = max(dot(n, sunDir), 0.0);
    baseCol *= (0.42 + 0.85 * diff);

    // --- LIVE SAR-TO-OPTICAL RADAR SWATH FOOTPRINT ---
    // Compare surface normal in world space against satellite beam target direction
    float beamAlign = dot(normalize(vNormal), normalize(uBeamDir));
    float swathMask = smoothstep(0.925, 0.962, beamAlign);
    float swathBorder = smoothstep(0.922, 0.935, beamAlign) - smoothstep(0.935, 0.948, beamAlign);

    // Split the illuminated swath patch into SAR (radar speckle/amber) and Optical (emerald RGB)
    vec3 tangent = normalize(cross(vec3(0.0, 1.0, 0.0), normalize(uBeamDir) + vec3(0.001)));
    float splitSide = dot(normalize(vNormal) - normalize(uBeamDir), tangent);
    float optHalf = smoothstep(-0.015, 0.015, splitSide);

    // SAR radar backscatter look (high-contrast grayscale + amber wireframe ticks)
    float speckle = hash(floor(vLocalPos * 110.0) + floor(uTime * 4.0) * 0.01);
    float sarIntensity = clamp(0.18 + detail * 0.72 + speckle * 0.22, 0.0, 1.0);
    vec3 sarPatch = vec3(sarIntensity) * vec3(1.0, 0.92, 0.80);
    float sarGrid = max(
      smoothstep(0.90, 1.0, abs(sin(lat * 90.0))),
      smoothstep(0.90, 1.0, abs(sin(lon * 90.0)))
    );
    sarPatch = mix(sarPatch, vec3(0.96, 0.62, 0.05), sarGrid * 0.32);

    // Optical RGB reconstruction look (emerald vegetation / coastal teal / highland ochre)
    vec3 optWater = vec3(0.03, 0.19, 0.28);
    vec3 optForest = mix(vec3(0.06, 0.44, 0.27), vec3(0.18, 0.62, 0.35), detail);
    vec3 optHighland = vec3(0.54, 0.44, 0.26);
    vec3 optLand = mix(optForest, optHighland, smoothstep(0.62, 0.78, continent));
    vec3 optPatch = mix(optWater, optLand, landMask);

    vec3 swathColor = mix(sarPatch, optPatch, optHalf);
    baseCol = mix(baseCol, swathColor, swathMask * 0.92);

    // Crisp amber radar footprint perimeter + center split line
    float splitLine = (1.0 - smoothstep(0.0, 0.008, abs(splitSide))) * swathMask;
    baseCol += vec3(1.0, 0.46, 0.08) * swathBorder * 1.15;
    baseCol += vec3(1.0, 0.82, 0.45) * splitLine * 0.9;

    // Atmospheric Fresnel rim (subtle aerospace cyan-blue with warm horizon hint)
    float fresnel = pow(1.0 - max(dot(n, viewDir), 0.0), 3.4);
    vec3 rimCol = mix(vec3(0.16, 0.48, 0.88), vec3(0.96, 0.52, 0.14), swathMask * 0.6 + 0.15);
    baseCol += rimCol * fresnel * 0.72;

    gl_FragColor = vec4(baseCol, 1.0);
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
    // vUv.y: 1.0 at satellite apex, 0.0 at Earth swath footprint
    float verticalFade = smoothstep(0.0, 0.25, vUv.y) * (1.0 - smoothstep(0.72, 1.0, vUv.y));
    float scanPulse = 0.7 + 0.3 * sin(vUv.y * 22.0 - uTime * 4.5);
    float edgeSoft = 0.55 + 0.45 * sin(vUv.x * 3.14159 * 6.0);
    vec3 amber = vec3(1.0, 0.48, 0.06);
    float alpha = verticalFade * scanPulse * (0.18 + 0.07 * edgeSoft);
    gl_FragColor = vec4(amber, alpha);
  }
`;

function StarField({ count }: { count: number }) {
  const positions = useMemo(() => {
    const arr = new Float32Array(count * 3);
    for (let i = 0; i < count; i++) {
      const r = 12 + Math.random() * 24;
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
      <pointsMaterial color="#9CA3AF" size={0.045} transparent opacity={0.45} sizeAttenuation />
    </points>
  );
}

function OrbitalScene({ isMobile }: { isMobile: boolean }) {
  const systemGroup = useRef<THREE.Group>(null);
  const earthMesh = useRef<THREE.Mesh>(null);
  const satGroup = useRef<THREE.Group>(null);
  const beamMesh = useRef<THREE.Mesh>(null);
  const pointer = useRef({ x: 0, y: 0 });

  const earthUniforms = useMemo(
    () => ({
      uTime: { value: 0 },
      uBeamDir: { value: new THREE.Vector3(0.35, 0.45, 0.82).normalize() },
    }),
    []
  );

  const beamUniforms = useMemo(
    () => ({
      uTime: { value: 0 },
    }),
    []
  );

  const orbitCurvePoints = useMemo(() => {
    const pts: THREE.Vector3[] = [];
    const tilt = 0.42;
    for (let i = 0; i <= 128; i++) {
      const a = (i / 128) * Math.PI * 2;
      const x = Math.cos(a) * ORBIT_RADIUS;
      const y = Math.sin(a) * ORBIT_RADIUS * Math.sin(tilt);
      const z = Math.sin(a) * ORBIT_RADIUS * Math.cos(tilt);
      pts.push(new THREE.Vector3(x, y, z));
    }
    return new THREE.BufferGeometry().setFromPoints(pts);
  }, []);

  useEffect(() => {
    if (isMobile) return;
    const onMove = (e: PointerEvent) => {
      pointer.current.x = (e.clientX / window.innerWidth) * 2 - 1;
      pointer.current.y = (e.clientY / window.innerHeight) * 2 - 1;
    };
    window.addEventListener("pointermove", onMove, { passive: true });
    return () => window.removeEventListener("pointermove", onMove);
  }, [isMobile]);

  const satPos = useMemo(() => new THREE.Vector3(), []);
  const earthCenter = useMemo(() => new THREE.Vector3(0, 0, 0), []);
  const beamDirWorld = useMemo(() => new THREE.Vector3(), []);
  const upVec = useMemo(() => new THREE.Vector3(0, 1, 0), []);
  const beamQuat = useMemo(() => new THREE.Quaternion(), []);

  useFrame((state, delta) => {
    const t = state.clock.getElapsedTime();
    earthUniforms.uTime.value = t;
    beamUniforms.uTime.value = t;

    // Gentle Earth rotation
    if (earthMesh.current) {
      earthMesh.current.rotation.y += delta * 0.055;
    }

    // Orbiting RISAT satellite sweeps gracefully across the visible hemisphere
    const angle = 0.95 + Math.sin(t * 0.24) * 0.58;
    const tilt = 0.42;
    satPos.set(
      Math.cos(angle) * ORBIT_RADIUS,
      Math.sin(angle) * ORBIT_RADIUS * Math.sin(tilt) + 0.55,
      Math.sin(angle) * ORBIT_RADIUS * Math.cos(tilt)
    );
    satPos.normalize().multiplyScalar(ORBIT_RADIUS);

    if (satGroup.current) {
      satGroup.current.position.copy(satPos);
      satGroup.current.lookAt(earthCenter);
    }

    // Align radar swath cone between satellite and Earth surface
    if (beamMesh.current) {
      const beamLen = ORBIT_RADIUS - EARTH_RADIUS;
      beamDirWorld.copy(satPos).normalize();
      beamMesh.current.position.copy(beamDirWorld).multiplyScalar(EARTH_RADIUS + beamLen * 0.5);
      beamQuat.setFromUnitVectors(upVec, beamDirWorld);
      beamMesh.current.quaternion.copy(beamQuat);
    }

    // Compute beam direction in world space (accounting for systemGroup rotation)
    if (systemGroup.current) {
      const targetRotY = isMobile ? Math.sin(t * 0.15) * 0.08 : pointer.current.x * 0.22;
      const targetRotX = isMobile ? 0.06 : pointer.current.y * 0.14;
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

      beamDirWorld.copy(satPos).normalize().applyEuler(systemGroup.current.rotation);
      earthUniforms.uBeamDir.value.copy(beamDirWorld);
    }
  });

  const groupPosition: [number, number, number] = isMobile ? [0, 0.55, -0.4] : [1.35, -0.1, 0];
  const segments = isMobile ? 44 : 72;

  return (
    <>
      <ambientLight intensity={0.45} />
      <directionalLight position={[5, 3, 5]} intensity={1.6} color="#fff7ed" />
      <pointLight position={[-4, -2, -4]} intensity={0.4} color="#38bdf8" />

      <StarField count={isMobile ? 220 : 480} />

      <group ref={systemGroup} position={groupPosition}>
        {/* Procedural Earth Sphere */}
        <mesh ref={earthMesh}>
          <sphereGeometry args={[EARTH_RADIUS, segments, segments]} />
          <shaderMaterial
            vertexShader={EARTH_VERTEX_SHADER}
            fragmentShader={EARTH_FRAGMENT_SHADER}
            uniforms={earthUniforms}
          />
        </mesh>

        {/* Subtle Atmospheric Halo */}
        <mesh>
          <sphereGeometry args={[EARTH_RADIUS * 1.035, segments, segments]} />
          <meshBasicMaterial
            color="#38bdf8"
            transparent
            opacity={0.055}
            side={THREE.BackSide}
            depthWrite={false}
          />
        </mesh>

        {/* Subtle Amber Orbital Track */}
        <lineLoop geometry={orbitCurvePoints}>
          <lineBasicMaterial color="#F59E0B" transparent opacity={0.22} />
        </lineLoop>

        {/* Volumetric C-Band SAR Radar Swath Cone */}
        <mesh ref={beamMesh}>
          <cylinderGeometry args={[0.04, 0.62, ORBIT_RADIUS - EARTH_RADIUS, 32, 1, true]} />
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

        {/* Procedural RISAT-Style SAR Satellite */}
        <group ref={satGroup} scale={0.14}>
          {/* Main Gold-Foil Bus */}
          <mesh>
            <boxGeometry args={[1.1, 1.1, 1.4]} />
            <meshStandardMaterial color="#d97706" metalness={0.75} roughness={0.28} />
          </mesh>
          {/* Left Solar Wing */}
          <mesh position={[-2.4, 0, 0]}>
            <boxGeometry args={[3.1, 0.06, 1.05]} />
            <meshStandardMaterial color="#1e3a5f" metalness={0.65} roughness={0.25} />
          </mesh>
          {/* Right Solar Wing */}
          <mesh position={[2.4, 0, 0]}>
            <boxGeometry args={[3.1, 0.06, 1.05]} />
            <meshStandardMaterial color="#1e3a5f" metalness={0.65} roughness={0.25} />
          </mesh>
          {/* C-Band SAR Antenna Dish facing Earth (+Z in lookAt space) */}
          <mesh position={[0, 0, 0.95]} rotation={[Math.PI / 2, 0, 0]}>
            <cylinderGeometry args={[0.58, 0.14, 0.35, 18]} />
            <meshStandardMaterial color="#e5e7eb" metalness={0.6} roughness={0.35} />
          </mesh>
          {/* Telemetry Beacon */}
          <mesh position={[0, 0.72, 0]}>
            <sphereGeometry args={[0.14, 12, 12]} />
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
        camera={{ position: [0, 0.25, isMobile ? 6.4 : 5.4], fov: 42 }}
        gl={{ antialias: true, powerPreference: "high-performance", alpha: true }}
      >
        <OrbitalScene isMobile={isMobile} />
      </Canvas>
    </div>
  );
}
