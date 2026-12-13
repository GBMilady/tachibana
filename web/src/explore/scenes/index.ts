// The 3D Observatory Scenes built in Three.js:
//   0. Lattice   (`lattice`)    — Horizontal Holographic Sky-Blue Glass Grids + Golden Residual Trail
//   1. Cathedral (`cathedral`)  — Layer Traversal & Architecture Tower
//   2. Stream    (`stream`)     — Residual Stream 3D PCA Trajectory
//   3. Neurons   (`neurons`)    — Neuron Activity 3D Landscape & Interactive Surgery
//   4. Cascade   (`cascade`)    — Space-Time Attention Cathedral (Tokens × Layers × Query Heads)
//   5. Galaxy    (`galaxy`)     — Latent Space 3D Galaxy

import { getCustomObservatoryScene } from "../sceneRegistry";
import { buildCascade } from "./cascade";
import { buildCathedral } from "./cathedral";
import { buildGalaxy } from "./galaxy";
import { buildHoloLattice } from "./lattice";
import { buildNeurons } from "./neurons";
import { buildStandbyScene } from "./shared";
import type { BuiltScene, SceneBuildInput } from "./shared";
import { buildStream } from "./stream";

export { buildStandbyScene, cameraForPreset } from "./shared";
export type {
  BuiltScene,
  ChaseTrack,
  ChaseWaypoint,
  PickMeta,
  SceneBuildInput,
} from "./shared";

/** Main entry point: build whichever of the Observatory scenes (built-in or plugin) is active. */
export function buildObservatoryScene(input: SceneBuildInput): BuiltScene {
  const custom = getCustomObservatoryScene(input.mode);
  if (custom) return custom.build(input);
  switch (input.mode) {
    case "lattice":
      return buildHoloLattice(input);
    case "cathedral":
      return buildCathedral(input);
    case "stream":
      return buildStream(input);
    case "neurons":
      return buildNeurons(input);
    case "cascade":
      return buildCascade(input);
    case "galaxy":
      return buildGalaxy(input);
    default:
      return buildStandbyScene(input.palette);
  }
}
