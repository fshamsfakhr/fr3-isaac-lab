"""Apply each tabletop object's configured mass and contact material before physics starts."""

import math


def apply_object_physics(stage, objects):
    from pxr import Usd, UsdPhysics, UsdShade

    for name, spec in objects.items():
        root = stage.GetPrimAtPath(f"/World/{name}")
        if not root or not root.HasAPI(UsdPhysics.RigidBodyAPI):
            raise ValueError(f"Expected a rigid body at /World/{name}")
        config = spec["physics"]
        mass = float(config["mass_kg"])
        static = float(config["static_friction"])
        dynamic = float(config["dynamic_friction"])
        if not all(map(math.isfinite, (mass, static, dynamic))) or mass <= 0 or not 0 <= dynamic <= static:
            raise ValueError(f"Invalid mass or friction for {name}")
        UsdPhysics.MassAPI.Apply(root).CreateMassAttr(mass)
        material = UsdShade.Material.Define(stage, "/World/PhysicsMaterials/" + name)
        surface = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
        surface.CreateStaticFrictionAttr(static)
        surface.CreateDynamicFrictionAttr(dynamic)
        surface.CreateRestitutionAttr(0.)
        for prim in Usd.PrimRange(root):
            if prim.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(
                    material, UsdShade.Tokens.strongerThanDescendants, "physics")
