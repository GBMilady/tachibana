// Tachibana Superlab Extension SDK: stable registration hooks for Views, Lab Result
// Renderers, 3D Observatory Scenes, and hardware-agnostic model target telemetry.

export {
  getWorkbenchView,
  listWebViews,
  registerWorkbenchView,
  useWorkbenchViews,
} from "../shell/viewRegistry";
export type { WorkbenchGroup, WorkbenchViewEntry } from "../shell/viewRegistry";

export {
  findResultRenderer,
  findSectionRenderer,
  listResultRenderers,
  registerResultRenderer,
  useResultRenderers,
} from "../lab/resultRegistry";
export type { ResultRendererEntry } from "../lab/resultRegistry";

export {
  getCustomObservatoryScene,
  listCustomObservatoryScenes,
  registerObservatoryScene,
  useCustomObservatoryScenes,
} from "../explore/sceneRegistry";
export type { ObservatorySceneEntry } from "../explore/sceneRegistry";

export { activeModelId, targetProfileOf } from "../store/models";
export type { ResolvedTargetProfile } from "../store/models";
