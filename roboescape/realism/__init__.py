"""Visual realism for procedural rooms. It changes what the cameras see, not the task: materials keep
their PhysX friction, rounded meshes are visual siblings of the exact colliders, and collision.py gives every other
visible prim (props, dressing, decoration) a collider shaped like it, mass properties unchanged. Third-party data
lives in assets/realism/ (fetched by scripts/fetch_assets.py): CC0 Poly Haven textures, CC-BY-4.0 NVIDIA SimReady
props from Hugging Face and Isaac Sim 5.1 warehouse and office props.

Mechanism templates are dressed as escape-room props (props.py, CC0 textures and procedural meshes).

Call apply() after scenes.procedural.build() and before the world is reset; sensor.apply() degrades the
robot camera frames.
"""


from . import collision, dressing, geometry, lighting, materials, props

RENDER = {
    "/rtx/rendermode": "RaytracedLighting",
    # robot cameras auto-expose: the histogram AE (lower clamp 1 EV) keeps dim rooms readable
    "/rtx/post/histogram/enabled": True,
    "/rtx/post/histogram/minEV": 1.0,
    "/rtx/post/histogram/whiteScale": 16.0,   # keeps design colors (a red part stays red)
    "/rtx/hydra/faceCulling/enabled": True,   # single-sided ceilings are culled from above
    "/rtx/indirectDiffuse/enabled": True,
    "/rtx/ambientOcclusion/enabled": False,   # SSAO halos read as CG
    "/rtx/reflections/enabled": True,
    "/rtx/shadows/enabled": True,
    "/rtx/directLighting/sampledLighting/enabled": True,
    "/rtx/raytracing/fractionalCutoutOpacity": True,
}


def apply(stage, scene, level):
    import carb   # Kit only: the scene and its dressing also build on a plain USD stage (scripts.stage_levels)
    from pxr import PhysxSchema

    settings = carb.settings.get_settings()
    for key, value in RENDER.items():
        settings.set(key, value)
    props.apply(stage, scene, level)   # first: geometry.apply skips the primitives it hides
    geometry.apply(stage)
    lighting.apply(stage, scene)
    materials.apply(stage)
    dressing.apply(stage, scene, level)
    collision.apply(stage)             # last: every visible prim it finds collides as drawn
    for name, obj in level.objects.items():
        if obj["type"] == "lamp":
            # Detect a closing fingertip early enough to resolve contact on the narrow torch grip.
            shell = stage.GetPrimAtPath(scene.parts[name].root + "/LookBody")
            PhysxSchema.PhysxCollisionAPI(shell).GetContactOffsetAttr().Set(0.006)
