import { useFrame } from "@react-three/fiber";

interface CameraRigProps {
  animate: boolean;
}

export function CameraRig({ animate }: CameraRigProps) {
  useFrame((state) => {
    if (!animate) {
      state.camera.lookAt(0, 0, 0);
      return;
    }
    const t = state.clock.elapsedTime;
    state.camera.position.x = Math.sin(t * 0.25) * 0.08;
    state.camera.position.y = 0.08 + Math.cos(t * 0.2) * 0.04;
    state.camera.lookAt(0, 0, 0);
  });

  return null;
}
