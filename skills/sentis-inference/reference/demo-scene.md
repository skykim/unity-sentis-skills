# Demo / test scene scaffolding (absorbed from the retired sentis-demo-scene skill)

The scene, runtime UI, and character/NavMesh plumbing AROUND a Sentis model. The model I/O and
Worker code stay in SKILL.md; read this before building or porting any demo/test scene.
Verified on Unity **6000.4.8f1**, com.unity.ai.inference **2.6.1**, ai.navigation **2.0.12**,
inputsystem **1.19.0**.

## Rule 0 — build the scene from code, via a `[MenuItem]`

Author the scene in an editor script (`EditorSceneManager.NewScene` → create GameObjects →
`SaveScene`), exposed as `[MenuItem("Tools/…/Build X Scene")]`. Never hand-author the `.unity`
when it can be code-built. Why:

- **Portable across projects.** A code-built scene has no serialized GUID references to
  prefabs/models, so copying the scripts to another project and re-running the menu item just
  works. A hand-authored `.unity` breaks on GUID mismatch.
- **Agent-buildable.** An agent can trigger it head-lessly (`Unity_ManageMenuItem` Execute)
  and re-run after every edit.
- Wire component fields in the builder with `SerializedObject` +
  `FindProperty(...).objectReferenceValue` + `ApplyModifiedPropertiesWithoutUndo()`.
- Wire `Button.onClick` in the builder with
  `UnityEditor.Events.UnityEventTools.AddPersistentListener(btn.onClick, comp.Method)`.

**Porting a demo between projects**: copy the module folder + the driver script + the editor
scene-builder **with their `.meta` files**; skip the raw `.onnx` (runtime needs only the
`.sentis`). Confirm the target project already has any referenced assets (characters,
controllers) and identical package versions first.

## Rule 1 — always (at least) one Camera in the scene

Even a UGUI-only ScreenSpaceOverlay scene: a camera-less scene logs "No cameras rendering" and
leaves any 3D / `RenderTexture` (e.g. a YOLO capture cam) nowhere to draw. Add a tagged
`Main Camera` (+ an `AudioListener` if the scene plays audio) in the scene builder, guarded so
you never create a second one: `if (FindObjectOfType<Camera>()==null) …`.

## Rule 2 — NavMesh: legacy edit-time bake is EMPTY on Unity 6

`UnityEditor.AI.NavMeshBuilder.BuildNavMesh()` returns `verts=0 tris=0` (agents never move).
Use `NavMeshSurface` + a **runtime** bake instead:

```csharp
// builder:
var surf = floor.AddComponent<Unity.AI.Navigation.NavMeshSurface>();
surf.collectObjects = CollectObjects.All;
floor.AddComponent<NavBaker>();

// NavBaker.cs (runtime):
[RequireComponent(typeof(NavMeshSurface))]
public sealed class NavBaker : MonoBehaviour {
    void Awake() {
        GetComponent<NavMeshSurface>().BuildNavMesh();
        foreach (var a in FindObjectsByType<NavMeshAgent>(FindObjectsSortMode.None)) {
            if (a.isOnNavMesh) continue;                        // agents that spawned first
            if (NavMesh.SamplePosition(a.transform.position, out var h, 2f, NavMesh.AllAreas))
                a.Warp(h.position);
        }
    }
}
```

`com.unity.ai.navigation` is `autoReferenced:true`, so `Assembly-CSharp` sees `NavMeshSurface`
with no asmdef. Runtime bake needs no persisted NavMesh asset.

## Rule 3 — input handling (New Input System + the legacy-InputField exception)

`activeInputHandler` values: **0 = Input Manager (old), 1 = Input System package (new), 2 = Both.**
Check the project's value first (`grep activeInputHandler ProjectSettings/ProjectSettings.asset`).

- **Write ALL input code against `UnityEngine.InputSystem`, never `UnityEngine.Input`.** When the
  value is **1 or 2**, legacy `UnityEngine.Input` / `StandaloneInputModule` throws at runtime
  (*"You are trying to read Input using the UnityEngine.Input class…"*). Gameplay/hotkey reads
  use `Keyboard.current`, `Mouse.current`, `Gamepad.current`, or an `InputAction`. The
  EventSystem MUST use **`InputSystemUIInputModule`** (`using UnityEngine.InputSystem.UI;`) —
  with `StandaloneInputModule`, clicks are dead AND EventSystem.Update throws. Only value `0`
  (old only) may use `StandaloneInputModule` + `UnityEngine.Input`.
- **EXCEPTION forcing "Both": the legacy uGUI `InputField` reads the OLD backend.** Under
  New-only (`activeInputHandler=1`) it receives **no keystrokes** — the field is silently dead.
  A scene using a legacy `InputField` needs **Active Input Handling → "Both"** (`=2`); the
  New-system code above keeps working. Set it from the builder so it's not forgotten — **needs
  one editor restart** to take effect:

```csharp
var ps = AssetDatabase.LoadAllAssetsAtPath("ProjectSettings/ProjectSettings.asset");
var so = new SerializedObject(ps[0]);
var p = so.FindProperty("activeInputHandler");      // 0=Old 1=New 2=Both
if (p.intValue != 2) { p.intValue = 2; so.ApplyModifiedProperties();
    Debug.LogWarning("Active Input Handling → Both. RESTART Unity once."); }
```

- Legacy `InputField` has **`onEndEdit`** (fires on Enter AND focus-loss) — not `onSubmit`
  (that's TMP). For Enter-only submit, guard on `Keyboard.current.enterKey.wasPressedThisFrame`.
  Wire the explicit submit Button's `onClick` in the builder.
- **Stop game input leaking into a focused text field** — WASD / camera keys read from
  `Keyboard.current` will type into and drive the scene simultaneously. Guard the movement reader:

```csharp
static bool IsTyping() {
    var sel = EventSystem.current ? EventSystem.current.currentSelectedGameObject : null;
    return sel != null && sel.TryGetComponent(out InputField f) && f.isFocused;
}
void MovePlayer() { if (Keyboard.current == null || IsTyping()) return; /* … */ }
```

## Rule 4 — Korean/non-Latin text needs a dynamic OS font, set at RUNTIME

The built-in `LegacyRuntime.ttf` (Arial) has no CJK glyphs → tofu (□). A dynamic OS font does
**not** survive scene serialization, so the builder assigns a valid builtin font (so nothing
errors), then swap to the OS font at runtime — once, in `Awake`, on the Canvas so it reaches
every child (not per-widget). Canonical stack (union of both verified stacks; resolves to
"Apple SD Gothic Neo" on macOS):

```csharp
var font = Font.CreateDynamicFontFromOSFont(
    new[]{ "Apple SD Gothic Neo", "AppleGothic", "Malgun Gothic",
           "Noto Sans CJK KR", "Arial Unicode MS" }, 22);
foreach (var t in GetComponentsInChildren<Text>(true)) t.font = font;
```

## Rule 5 — layout + status/timing readout

- Author widgets with layout groups (`VerticalLayoutGroup` + `LayoutElement`; report =
  `ScrollRect` + `ContentSizeFitter.FitMode.PreferredSize`) so the HUD scales; bars = an
  `Image` with `type=Filled, fillMethod=Horizontal` (set `fillAmount`).
- Time an async command with `Time.realtimeSinceStartup` deltas (a field set at dispatch, read
  in the completion callback) — **not** `System.Diagnostics.Stopwatch`, whose `using` collides
  with `UnityEngine.Debug`. The first inference includes model warmup, so its time is an
  outlier vs. steady-state.

## Rule 6 — avatar chat-demo layout: primitives beat a rigged FBX

For a "talking assistant" scene (reference: skykim/qwen2.5-0.5b-unity — black bg, a character,
prompt echoed at top, streaming response below), **build the avatar from
`GameObject.CreatePrimitive(Cube)`**, not an imported character. VERIFIED (Qwen3-0.6B):

- A Mixamo/FBX character with **no Animator/idle clip imports in T-pose** (arms out) — ugly,
  and adding a rig/controller is scope you don't need. A blocky robot (blue body+head, yellow
  cap, dark eye cubes) matches the stylized-avatar reference AND has zero rig/import risk.
- 🔴 **URP magenta trap**: a primitive's default material is the built-in shader → **magenta
  under URP**. Assign `Shader.Find("Universal Render Pipeline/Lit") ?? Shader.Find("Standard")`
  and set both `color` and (if present) `_BaseColor`.
- Life without an Animator: a 3-line `MonoBehaviour` doing `localPosition += up*sin(t)` + tiny
  yaw sway (idle bob) reads as "alive" — no rig, no clips.
- Layout: black camera bg, avatar centered and framed by `camera.LookAt`; UGUI overlay with the
  submitted **prompt echoed bold at the TOP** (top-anchored, full-width wrapping Text), the
  **streaming response just below**, and a compact **input field + Generate button at the
  bottom**. The driver sets prompt-display = user text while feeding the wrapped ChatML to the
  runner (SKILL.md §chat SLM prompt formatting).

## Debug overlay — the ONE permitted IMGUI

The scene's real UI is UGUI, never IMGUI. Exception: don't delete a *working* IMGUI/debug panel
when you add the real uGUI — gate it behind `[SerializeField] bool drawDebugOverlay=false` and
early-return in `OnGUI()`. Recoverable, no orphaned-field warnings, zero cost when off.

## Verify

Compile clean (`Unity_ReadConsole` Errors = 0), rebuild the scene via its menu item,
`Unity_ManageScene GetHierarchy` to confirm the objects/UI exist, then Play and drive one
command end-to-end (characters actually move + status updates). A scene that builds but whose
agents don't move (Rule 2) or whose InputField won't type (Rule 3) is NOT done.
