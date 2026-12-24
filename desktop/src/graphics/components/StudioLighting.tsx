interface StudioLightingProps {
  accentHex: string;
}

export function StudioLighting({ accentHex }: StudioLightingProps) {
  return (
    <>
      <ambientLight intensity={0.08} color="#0b1020" />
      {/* Key softbox upper-left */}
      <directionalLight position={[-3.2, 3.0, 2.8]} intensity={2.1} color="#f8fafc" />
      {/* Cool subtle fill opposite */}
      <directionalLight position={[3.5, 0.8, 2.0]} intensity={0.55} color="#cbd5e1" />
      {/* Narrow rim light for silhouette edge */}
      <spotLight
        position={[1.8, 2.6, -3.4]}
        intensity={18}
        distance={10}
        angle={0.48}
        penumbra={0.85}
        color={accentHex}
      />
    </>
  );
}
