import numpy as np
import trimesh
import sys
import json
import os
from isaacsim import SimulationApp
simulation_app = None

def start_simulation_app():

    global simulation_app
    simulation_app = SimulationApp({"headless": False})
    print("Starting simulation app...")


from tex_utils_local import (
    dict_to_floor_plan, 
    export_layout_to_mesh_dict_list_v2,
    export_layout_to_mesh_dict_list_no_object_transform_v2
)

def AddTranslate(top, offset):
    top.AddTranslateOp().Set(value=offset)

def convert_mesh_to_usd(stage, usd_internal_path, verts, faces, collision_approximation, static, articulation, 
                        physics_iter=(16, 1), mass=None, apply_debug_torque=False, debug_torque_value=50.0, 
                        texture=None, usd_internal_art_reference_path="/World",
                        add_damping=False):
    from pxr import Gf, Usd, UsdGeom, Vt, UsdPhysics, PhysxSchema, UsdUtils, Sdf, UsdShade
    n_verts = verts.shape[0]
    n_faces = faces.shape[0]

    points = verts


    vertex_counts = np.ones(n_faces).astype(np.int32) * 3

    mesh = UsdGeom.Mesh.Define(stage, usd_internal_path)

    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(vertex_counts))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces))
    mesh.CreateExtentAttr([(-100, -100, -100), (100, 100, 100)])


    prim = stage.GetPrimAtPath(usd_internal_path)

    if texture is not None:
        vts = texture["vts"]
        fts = texture["fts"]
        texture_map_path = texture["texture_map_path"]
        tex_coords = vts[fts.reshape(-1)].reshape(-1, 2)

        texCoords = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", 
                                    Sdf.ValueTypeNames.TexCoord2fArray, 
                                    UsdGeom.Tokens.faceVarying)
        texCoords.Set(Vt.Vec2fArray.FromNumpy(tex_coords))
        
        usd_mat_path = usd_internal_path+"_mat"
        material = UsdShade.Material.Define(stage, usd_mat_path)
        stInput = material.CreateInput('frame:stPrimvarName', Sdf.ValueTypeNames.Token)
        stInput.Set('st')
        
        pbrShader = UsdShade.Shader.Define(stage, f"{usd_mat_path}/PBRShader")
        pbrShader.CreateIdAttr("UsdPreviewSurface")
        if "pbr_parameters" in texture:
            pbr_parameters = texture["pbr_parameters"]
            roughness = pbr_parameters.get("roughness", 1.0)
            metallic = pbr_parameters.get("metallic", 0.0)
        else:
            roughness = 1.0
            metallic = 0.0
        pbrShader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
        pbrShader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
        pbrShader.CreateInput('useSpecularWorkflow', Sdf.ValueTypeNames.Bool).Set(True)

        material.CreateSurfaceOutput().ConnectToSource(pbrShader.ConnectableAPI(), "surface")

        stReader = UsdShade.Shader.Define(stage, f"{usd_mat_path}/stReader")
        stReader.CreateIdAttr('UsdPrimvarReader_float2')
        stReader.CreateInput('varname',Sdf.ValueTypeNames.Token).ConnectToSource(stInput)

        diffuseTextureSampler = UsdShade.Shader.Define(stage, f"{usd_mat_path}/diffuseTexture")
        diffuseTextureSampler.CreateIdAttr('UsdUVTexture')
        diffuseTextureSampler.CreateInput('file', Sdf.ValueTypeNames.Asset).Set(texture_map_path)
        diffuseTextureSampler.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(stReader.ConnectableAPI(), 'result')
        diffuseTextureSampler.CreateOutput('rgb', Sdf.ValueTypeNames.Float3)
        pbrShader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(diffuseTextureSampler.ConnectableAPI(), 'rgb')

        mesh.GetPrim().ApplyAPI(UsdShade.MaterialBindingAPI)
        UsdShade.MaterialBindingAPI(mesh).Bind(material)


    physx_rigid_body = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
    if not static:
        mass_api = UsdPhysics.MassAPI.Apply(prim)
        if mass is not None:
            mass_api.CreateMassAttr(mass)
        rigid_api = UsdPhysics.RigidBodyAPI.Apply(prim)
        ps_rigid_api = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
        physx_rigid_body.CreateSolverPositionIterationCountAttr(physics_iter[0])
        physx_rigid_body.CreateSolverVelocityIterationCountAttr(physics_iter[1])

    if articulation is not None:
        articulation_api = UsdPhysics.ArticulationRootAPI.Apply(prim)
        rotate_axis_point_lower, rotate_axis_point_upper = articulation
        
        axis_vector = np.array(rotate_axis_point_upper) - np.array(rotate_axis_point_lower)
        axis_vector = axis_vector / np.linalg.norm(axis_vector)
        joint_path = usd_internal_path + "_joint"
        joint = UsdPhysics.RevoluteJoint.Define(stage, joint_path)
        joint.CreateAxisAttr("Z")
        joint.CreateBody0Rel().SetTargets([usd_internal_path])
        joint.CreateBody1Rel().SetTargets([usd_internal_art_reference_path])
        joint_pos = (np.array(rotate_axis_point_lower) + np.array(rotate_axis_point_upper)) / 2
        joint_prim = stage.GetPrimAtPath(joint_path)
        joint_xform = UsdGeom.Xformable(joint_prim)
        joint.CreateLocalPos0Attr(Gf.Vec3f(joint_pos[0], joint_pos[1], joint_pos[2]))
        joint.CreateLocalPos1Attr(Gf.Vec3f(joint_pos[0], joint_pos[1], joint_pos[2]))
        
        if not np.allclose(axis_vector, [0, 0, 1]):
            z_axis = np.array([0, 0, 1])
            rotation_axis = np.cross(z_axis, axis_vector)
            if np.linalg.norm(rotation_axis) > 1e-6:
                rotation_axis = rotation_axis / np.linalg.norm(rotation_axis)
                angle = np.arccos(np.clip(np.dot(z_axis, axis_vector), -1.0, 1.0))
                angle_degrees = np.degrees(angle)
                
                sin_half = np.sin(angle / 2)
                cos_half = np.cos(angle / 2)
                quat = Gf.Quatf(cos_half, sin_half * rotation_axis[0], 
                               sin_half * rotation_axis[1], sin_half * rotation_axis[2])
                
                joint.CreateLocalRot0Attr(quat)
                joint.CreateLocalRot1Attr(quat)
        
        if apply_debug_torque:
            print(f"Applying debug torque: {debug_torque_value}")
            drive_api = UsdPhysics.DriveAPI.Apply(joint_prim, "angular")
            drive_api.CreateTypeAttr("force")
            drive_api.CreateTargetVelocityAttr(debug_torque_value)
            drive_api.CreateStiffnessAttr(0.0)
            drive_api.CreateDampingAttr(1e4)
            drive_api.CreateMaxForceAttr(1000.0)
            print("Debug torque applied - joint should rotate")
        
        physx_joint = PhysxSchema.PhysxJointAPI.Apply(joint_prim)
    UsdPhysics.CollisionAPI.Apply(prim)
    ps_collision_api = PhysxSchema.PhysxCollisionAPI.Apply(prim)
    ps_collision_api.CreateContactOffsetAttr(0.005)
    ps_collision_api.CreateRestOffsetAttr(0.001)
    ps_collision_api.CreateTorsionalPatchRadiusAttr(0.01)

    physx_rigid_body.CreateLinearDampingAttr(10.0)
    physx_rigid_body.CreateAngularDampingAttr(10.0)

    physx_rigid_body.CreateMaxLinearVelocityAttr(0.5)
    physx_rigid_body.CreateMaxAngularVelocityAttr(0.5)
    physx_rigid_body.CreateMaxDepenetrationVelocityAttr(50.0)


    if collision_approximation == "sdf":
        physx_sdf = PhysxSchema.PhysxSDFMeshCollisionAPI.Apply(prim)
        physx_sdf.CreateSdfResolutionAttr(256)
        collider = UsdPhysics.MeshCollisionAPI.Apply(prim)
        collider.CreateApproximationAttr("sdf")
    elif collision_approximation == "convexDecomposition":
        convexdecomp = PhysxSchema.PhysxConvexDecompositionCollisionAPI.Apply(prim)
        collider = UsdPhysics.MeshCollisionAPI.Apply(prim)
        collider.CreateApproximationAttr("convexDecomposition")

    mat = UsdPhysics.MaterialAPI.Apply(prim)
    mat.CreateDynamicFrictionAttr(1e20)
    mat.CreateStaticFrictionAttr(1e20)

    return stage


def door_frame_to_usd(
    stage,
    usd_internal_path_door,
    usd_internal_path_door_frame,
    mesh_obj_door,
    mesh_obj_door_frame,
    articulation_door,
    texture_door,
    texture_door_frame,
    apply_debug_torque=False,
    debug_torque_value=50.0
):
    from pxr import Gf, Usd, UsdGeom, Vt, UsdPhysics, PhysxSchema, UsdUtils, Sdf, UsdShade
    
    door_verts = np.array(mesh_obj_door.vertices)
    door_faces = np.array(mesh_obj_door.faces)
    frame_verts = np.array(mesh_obj_door_frame.vertices)
    frame_faces = np.array(mesh_obj_door_frame.faces)
    
    n_frame_verts = frame_verts.shape[0]
    n_frame_faces = frame_faces.shape[0]
    frame_vertex_counts = np.ones(n_frame_faces).astype(np.int32) * 3
    
    frame_mesh = UsdGeom.Mesh.Define(stage, usd_internal_path_door_frame)
    frame_mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(frame_verts))
    frame_mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(frame_vertex_counts))
    frame_mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(frame_faces))
    frame_mesh.CreateExtentAttr([(-100, -100, -100), (100, 100, 100)])
    
    frame_prim = stage.GetPrimAtPath(usd_internal_path_door_frame)
    
    if texture_door_frame is not None:
        vts = texture_door_frame["vts"]
        fts = texture_door_frame["fts"]
        texture_map_path = texture_door_frame["texture_map_path"]
        tex_coords = vts[fts.reshape(-1)].reshape(-1, 2)

        texCoords = UsdGeom.PrimvarsAPI(frame_mesh).CreatePrimvar("st", 
                                    Sdf.ValueTypeNames.TexCoord2fArray, 
                                    UsdGeom.Tokens.faceVarying)
        texCoords.Set(Vt.Vec2fArray.FromNumpy(tex_coords))
        
        usd_mat_path = usd_internal_path_door_frame + "_mat"
        material = UsdShade.Material.Define(stage, usd_mat_path)
        stInput = material.CreateInput('frame:stPrimvarName', Sdf.ValueTypeNames.Token)
        stInput.Set('st')
        
        pbrShader = UsdShade.Shader.Define(stage, f"{usd_mat_path}/PBRShader")
        pbrShader.CreateIdAttr("UsdPreviewSurface")
        pbrShader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(1.0)
        pbrShader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
        pbrShader.CreateInput('useSpecularWorkflow', Sdf.ValueTypeNames.Bool).Set(True)

        material.CreateSurfaceOutput().ConnectToSource(pbrShader.ConnectableAPI(), "surface")

        stReader = UsdShade.Shader.Define(stage, f"{usd_mat_path}/stReader")
        stReader.CreateIdAttr('UsdPrimvarReader_float2')
        stReader.CreateInput('varname',Sdf.ValueTypeNames.Token).ConnectToSource(stInput)

        diffuseTextureSampler = UsdShade.Shader.Define(stage, f"{usd_mat_path}/diffuseTexture")
        diffuseTextureSampler.CreateIdAttr('UsdUVTexture')
        diffuseTextureSampler.CreateInput('file', Sdf.ValueTypeNames.Asset).Set(texture_map_path)
        diffuseTextureSampler.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(stReader.ConnectableAPI(), 'result')
        diffuseTextureSampler.CreateOutput('rgb', Sdf.ValueTypeNames.Float3)
        pbrShader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(diffuseTextureSampler.ConnectableAPI(), 'rgb')

        frame_mesh.GetPrim().ApplyAPI(UsdShade.MaterialBindingAPI)
        UsdShade.MaterialBindingAPI(frame_mesh).Bind(material)
    
    
    frame_mat = UsdPhysics.MaterialAPI.Apply(frame_prim)
    frame_mat.CreateDynamicFrictionAttr(2.0)
    frame_mat.CreateStaticFrictionAttr(2.0)
    
    n_door_verts = door_verts.shape[0]
    n_door_faces = door_faces.shape[0]
    door_vertex_counts = np.ones(n_door_faces).astype(np.int32) * 3
    
    door_mesh = UsdGeom.Mesh.Define(stage, usd_internal_path_door)
    door_mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(door_verts))
    door_mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(door_vertex_counts))
    door_mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(door_faces))
    door_mesh.CreateExtentAttr([(-100, -100, -100), (100, 100, 100)])
    
    door_prim = stage.GetPrimAtPath(usd_internal_path_door)
    
    if texture_door is not None:
        vts = texture_door["vts"]
        fts = texture_door["fts"]
        texture_map_path = texture_door["texture_map_path"]
        tex_coords = vts[fts.reshape(-1)].reshape(-1, 2)

        texCoords = UsdGeom.PrimvarsAPI(door_mesh).CreatePrimvar("st", 
                                    Sdf.ValueTypeNames.TexCoord2fArray, 
                                    UsdGeom.Tokens.faceVarying)
        texCoords.Set(Vt.Vec2fArray.FromNumpy(tex_coords))
        
        usd_mat_path = usd_internal_path_door + "_mat"
        material = UsdShade.Material.Define(stage, usd_mat_path)
        stInput = material.CreateInput('frame:stPrimvarName', Sdf.ValueTypeNames.Token)
        stInput.Set('st')
        
        pbrShader = UsdShade.Shader.Define(stage, f"{usd_mat_path}/PBRShader")
        pbrShader.CreateIdAttr("UsdPreviewSurface")
        pbrShader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(1.0)
        pbrShader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
        pbrShader.CreateInput('useSpecularWorkflow', Sdf.ValueTypeNames.Bool).Set(True)

        material.CreateSurfaceOutput().ConnectToSource(pbrShader.ConnectableAPI(), "surface")

        stReader = UsdShade.Shader.Define(stage, f"{usd_mat_path}/stReader")
        stReader.CreateIdAttr('UsdPrimvarReader_float2')
        stReader.CreateInput('varname',Sdf.ValueTypeNames.Token).ConnectToSource(stInput)

        diffuseTextureSampler = UsdShade.Shader.Define(stage, f"{usd_mat_path}/diffuseTexture")
        diffuseTextureSampler.CreateIdAttr('UsdUVTexture')
        diffuseTextureSampler.CreateInput('file', Sdf.ValueTypeNames.Asset).Set(texture_map_path)
        diffuseTextureSampler.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(stReader.ConnectableAPI(), 'result')
        diffuseTextureSampler.CreateOutput('rgb', Sdf.ValueTypeNames.Float3)
        pbrShader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(diffuseTextureSampler.ConnectableAPI(), 'rgb')

        door_mesh.GetPrim().ApplyAPI(UsdShade.MaterialBindingAPI)
        UsdShade.MaterialBindingAPI(door_mesh).Bind(material)
    
    UsdPhysics.CollisionAPI.Apply(door_prim)
    mass_api = UsdPhysics.MassAPI.Apply(door_prim)
    mass_api.CreateMassAttr(10.0)
    rigid_api = UsdPhysics.RigidBodyAPI.Apply(door_prim)
    
    physx_rigid_body = PhysxSchema.PhysxRigidBodyAPI.Apply(door_prim)
    physx_rigid_body.CreateSolverPositionIterationCountAttr(255)
    physx_rigid_body.CreateSolverVelocityIterationCountAttr(255)
    physx_rigid_body.CreateLinearDampingAttr(10.0)
    physx_rigid_body.CreateAngularDampingAttr(10.0)
    physx_rigid_body.CreateMaxLinearVelocityAttr(0.5)
    physx_rigid_body.CreateMaxAngularVelocityAttr(0.5)
    physx_rigid_body.CreateMaxDepenetrationVelocityAttr(50.0)
    

    physx_sdf = PhysxSchema.PhysxSDFMeshCollisionAPI.Apply(door_prim)
    physx_sdf.CreateSdfResolutionAttr(256)
    collider = UsdPhysics.MeshCollisionAPI.Apply(door_prim)
    collider.CreateApproximationAttr("sdf")
    
    door_mat = UsdPhysics.MaterialAPI.Apply(door_prim)
    door_mat.CreateDynamicFrictionAttr(2.0)
    door_mat.CreateStaticFrictionAttr(2.0)
    
    if articulation_door is not None:
        rotate_axis_point_lower, rotate_axis_point_upper = articulation_door
        
        axis_vector = np.array(rotate_axis_point_upper) - np.array(rotate_axis_point_lower)
        axis_vector = axis_vector / np.linalg.norm(axis_vector)
        
        joint_path = usd_internal_path_door + "_hinge_joint"
        joint = UsdPhysics.RevoluteJoint.Define(stage, joint_path)
        
        joint.CreateAxisAttr("Z")
        
        joint.CreateBody0Rel().SetTargets([usd_internal_path_door])
        joint.CreateBody1Rel().SetTargets([usd_internal_path_door_frame])
        
        joint_pos = (np.array(rotate_axis_point_lower) + np.array(rotate_axis_point_upper)) / 2
        
        joint.CreateLocalPos0Attr(Gf.Vec3f(joint_pos[0], joint_pos[1], joint_pos[2]))
        joint.CreateLocalPos1Attr(Gf.Vec3f(joint_pos[0], joint_pos[1], joint_pos[2]))
        
        if not np.allclose(axis_vector, [0, 0, 1]):
            z_axis = np.array([0, 0, 1])
            rotation_axis = np.cross(z_axis, axis_vector)
            if np.linalg.norm(rotation_axis) > 1e-6:
                rotation_axis = rotation_axis / np.linalg.norm(rotation_axis)
                angle = np.arccos(np.clip(np.dot(z_axis, axis_vector), -1.0, 1.0))
                
                sin_half = np.sin(angle / 2)
                cos_half = np.cos(angle / 2)
                quat = Gf.Quatf(cos_half, sin_half * rotation_axis[0], 
                               sin_half * rotation_axis[1], sin_half * rotation_axis[2])
                
                joint.CreateLocalRot0Attr(quat)
                joint.CreateLocalRot1Attr(quat)
        
        joint.CreateLowerLimitAttr(-120.0)
        joint.CreateUpperLimitAttr(120.0)
        
        joint_prim = stage.GetPrimAtPath(joint_path)
        physx_joint = PhysxSchema.PhysxJointAPI.Apply(joint_prim)
        
        if apply_debug_torque:
            print(f"Applying debug torque to door joint: {debug_torque_value}")
            drive_api = UsdPhysics.DriveAPI.Apply(joint_prim, "angular")
            drive_api.CreateTypeAttr("force")
            drive_api.CreateTargetVelocityAttr(debug_torque_value)
            drive_api.CreateStiffnessAttr(0.0)
            drive_api.CreateDampingAttr(100)
            drive_api.CreateMaxForceAttr(1000.0)
            print("Debug torque applied - door should rotate")
        else:
            drive_api = UsdPhysics.DriveAPI.Apply(joint_prim, "angular")
            drive_api.CreateTypeAttr("force")
            drive_api.CreateStiffnessAttr(0.0)
            drive_api.CreateDampingAttr(100.0)
            drive_api.CreateMaxForceAttr(1000.0)
    
    return stage


def save_usd_with_ids(usd_file_path, mesh_info_dict, room_base_ids):
    from pxr import Gf, Usd, UsdGeom, Vt, UsdPhysics, PhysxSchema, UsdUtils, Sdf, UsdShade


    stage = Usd.Stage.CreateNew(usd_file_path)

    collision_approximation = "sdf"
    

    world_base_prim = UsdGeom.Xform.Define(stage, "/World")

    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))

    for mesh_id in room_base_ids:
        if mesh_id.startswith("door_"):
            continue
        else:
            usd_internal_path = f"/World/{mesh_id}"
        mesh_dict = mesh_info_dict[mesh_id]
        mesh_obj_i = mesh_dict['mesh']
        static = mesh_dict['static']
        articulation = mesh_dict.get('articulation', None)
        texture = mesh_dict.get('texture', None)
        mass = mesh_dict.get('mass', 1.0)

        stage = convert_mesh_to_usd(stage, usd_internal_path,
                                    mesh_obj_i.vertices, mesh_obj_i.faces,
                                    collision_approximation, static, articulation, mass=mass, physics_iter=(16, 4),
                                    apply_debug_torque=False, debug_torque_value=30.0, texture=texture,
                                    usd_internal_art_reference_path=f"/World/{mesh_id}",
                                    add_damping=True)


    stage.Save()


    success = UsdUtils.CreateNewUsdzPackage(f"{usd_file_path}",
                                            usd_file_path.replace(".usd", ".usdz"))

    if success:
        print(f"Successfully created USDZ: {usd_file_path.replace('.usd', '.usdz')}")
    else:
        print("Failed to create USDZ.")

def save_door_frame_to_usd(
    usd_file_path,
    mesh_info_dict_door,
    mesh_info_dict_door_frame,
    door_id,
    door_frame_id
):
    from pxr import Gf, Usd, UsdGeom, Vt, UsdPhysics, PhysxSchema, UsdUtils, Sdf, UsdShade
    stage = Usd.Stage.CreateNew(usd_file_path)

    world_base_prim = UsdGeom.Xform.Define(stage, "/World")

    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))

    UsdPhysics.ArticulationRootAPI.Apply(stage.GetPrimAtPath("/World"))

    usd_internal_path_door = f"/World/{door_id}"
    usd_internal_path_door_frame = f"/World/{door_frame_id}"


    mesh_dict_door = mesh_info_dict_door
    mesh_obj_door = mesh_dict_door['mesh']
    articulation_door = mesh_dict_door.get('articulation', None)
    texture_door = mesh_dict_door.get('texture', None)

    mesh_dict_door_frame = mesh_info_dict_door_frame
    mesh_obj_door_frame = mesh_dict_door_frame['mesh']
    texture_door_frame = mesh_dict_door_frame.get('texture', None)

    stage = door_frame_to_usd(
        stage,
        usd_internal_path_door,
        usd_internal_path_door_frame,
        mesh_obj_door,
        mesh_obj_door_frame,
        articulation_door,
        texture_door,
        texture_door_frame
    )

    stage.Save()


    success = UsdUtils.CreateNewUsdzPackage(f"{usd_file_path}",
                                            usd_file_path.replace(".usd", ".usdz"))

    if success:
        print(f"Successfully created USDZ: {usd_file_path.replace('.usd', '.usdz')}")
    else:
        print("Failed to create USDZ.")
    
    
def get_room_layout_scene_usd_separate_from_layout(layout_json_path: str, usd_collection_dir: str):
    with open(layout_json_path, 'r') as f:
        layout_data = json.load(f)

    layout_dir = os.path.dirname(layout_json_path)
    
    floor_plan = dict_to_floor_plan(layout_data)
    current_layout = floor_plan
    
    mesh_info_dict = export_layout_to_mesh_dict_list_no_object_transform_v2(current_layout, layout_dir)

    rigid_object_property_dict = {}
    rigid_object_transform_dict = {}

    os.makedirs(usd_collection_dir, exist_ok=True)

    room_base_ids = [mesh_id for mesh_id in mesh_info_dict.keys() if mesh_id.startswith("door_") or mesh_id.startswith("wall_room_") or mesh_id.startswith("window_") or mesh_id.startswith("floor_")]
    rigid_object_ids = [mesh_id for mesh_id in mesh_info_dict.keys() if mesh_id not in room_base_ids]

    door_ids = []
    door_frame_ids = []

    for room_base_id in room_base_ids:
        if room_base_id.startswith("door_"):
            if room_base_id.endswith("_frame"):
                door_frame_ids.append(room_base_id)
            else:
                door_ids.append(room_base_id)
            continue
        
        usd_file_path = f"{usd_collection_dir}/{room_base_id}.usd"
        save_usd_with_ids(usd_file_path, mesh_info_dict, [room_base_id])

    for rigid_object_id in rigid_object_ids:
        usd_file_path = f"{usd_collection_dir}/{rigid_object_id}.usd"
        rigid_object_property_dict[rigid_object_id] = {
            "static": mesh_info_dict[rigid_object_id]['static'],
            "mass": mesh_info_dict[rigid_object_id]['mass'],
        }
        rigid_object_transform_dict[rigid_object_id] = mesh_info_dict[rigid_object_id]["transform"]
        mesh_info_dict[rigid_object_id]['static'] = False
        save_usd_with_ids(usd_file_path, mesh_info_dict, [rigid_object_id])

    
    for door_id, door_frame_id in zip(door_ids, door_frame_ids):

        save_door_frame_to_usd(
            usd_file_path=f"{usd_collection_dir}/{door_id}.usd",
            mesh_info_dict_door=mesh_info_dict[door_id],
            mesh_info_dict_door_frame=mesh_info_dict[door_frame_id],
            door_id=door_id,
            door_frame_id=door_frame_id
        )

    with open(os.path.join(usd_collection_dir, "rigid_object_property_dict.json"), "w") as f:
        json.dump(rigid_object_property_dict, f, indent=4)
    
    with open(os.path.join(usd_collection_dir, "rigid_object_transform_dict.json"), "w") as f:
        json.dump(rigid_object_transform_dict, f, indent=4)

    return {
        "status": "success",
        "message": f"Room layout scene created successfully",
    }


def get_layout_scene_loaded(layout_json_path: str):
    from pxr import Gf, Usd, UsdGeom, Vt, UsdPhysics, PhysxSchema, UsdUtils, Sdf, UsdShade
    import omni
    with open(layout_json_path, 'r') as f:
        layout_data = json.load(f)

    layout_dir = os.path.dirname(layout_json_path)
    
    floor_plan = dict_to_floor_plan(layout_data)
    current_layout = floor_plan
    mesh_info_dict = export_layout_to_mesh_dict_list_v2(current_layout, layout_dir)

    stage = Usd.Stage.CreateInMemory()


    world_base_prim = UsdGeom.Xform.Define(stage, "/World")

    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))

    collision_approximation = "sdf"
    
    track_ids = []
    door_ids = []
    door_frame_ids = []

    print(f"mesh_info_dict: {mesh_info_dict.keys()}")

    for mesh_id in mesh_info_dict:
        if mesh_id.startswith("wall_room_") or mesh_id.startswith("window_") or mesh_id.startswith("floor_"):
            usd_internal_path = f"/World/{mesh_id}"
        elif mesh_id.startswith("door_"):
            if mesh_id.endswith("_frame"):
                door_frame_ids.append(mesh_id)
            else:
                door_ids.append(mesh_id)
            continue
        else:
            track_ids.append(mesh_id)
            usd_internal_path = f"/World/{mesh_id}"
        mesh_dict = mesh_info_dict[mesh_id]
        mesh_obj_i = mesh_dict['mesh']
        static = mesh_dict['static']
        articulation = mesh_dict.get('articulation', None)
        texture = mesh_dict.get('texture', None)
        mass = mesh_dict.get('mass', 1.0)

        print(f"usd_internal_path: {usd_internal_path}")

        stage = convert_mesh_to_usd(stage, usd_internal_path,
                                    mesh_obj_i.vertices, mesh_obj_i.faces,
                                    collision_approximation, static, articulation, mass=mass, physics_iter=(16, 4),
                                    apply_debug_torque=False, debug_torque_value=30.0, texture=texture,
                                    usd_internal_art_reference_path=f"/World/{mesh_id}")

    door_ids = sorted(door_ids)
    door_frame_ids = sorted(door_frame_ids)

    for door_id, door_frame_id in zip(door_ids, door_frame_ids):
        usd_internal_path_door = f"/World/{door_id}"
        usd_internal_path_door_frame = f"/World/{door_frame_id}"


        mesh_dict_door = mesh_info_dict[door_id]
        mesh_obj_door = mesh_dict_door['mesh']
        articulation_door = mesh_dict_door.get('articulation', None)
        texture_door = mesh_dict_door.get('texture', None)

        mesh_dict_door_frame = mesh_info_dict[door_frame_id]
        mesh_obj_door_frame = mesh_dict_door_frame['mesh']
        texture_door_frame = mesh_dict_door_frame.get('texture', None)

        stage = door_frame_to_usd(
            stage,
            usd_internal_path_door,
            usd_internal_path_door_frame,
            mesh_obj_door,
            mesh_obj_door_frame,
            articulation_door,
            texture_door,
            texture_door_frame,
        )

    cache = UsdUtils.StageCache.Get()
    stage_id = cache.Insert(stage).ToLongInt()
    omni.usd.get_context().attach_stage_with_callback(stage_id)

    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)

    return track_ids

def get_all_prim_paths(ids):

    prim_paths = [f"/World/{id}" for id in ids]
    return prim_paths

def get_prim(prim_path):
    import omni
    stage = omni.usd.get_context().get_stage()
    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        print(f"Prim at path {prim_path} is not valid.")
        return None
    return prim


def quaternion_angle(q1, q2):
    q1 = np.array(q1)
    q2 = np.array(q2)

    q1 = q1 / np.linalg.norm(q1)
    q2 = q2 / np.linalg.norm(q2)

    q1_inv = np.array([q1[0], -q1[1], -q1[2], -q1[3]])

    q_rel = np.array([
        q2[0] * q1_inv[0] - q2[1] * q1_inv[1] - q2[2] * q1_inv[2] - q2[3] * q1_inv[3],
        q2[0] * q1_inv[1] + q2[1] * q1_inv[0] + q2[2] * q1_inv[3] - q2[3] * q1_inv[2],
        q2[0] * q1_inv[2] - q2[1] * q1_inv[3] + q2[2] * q1_inv[0] + q2[3] * q1_inv[1],
        q2[0] * q1_inv[3] + q2[1] * q1_inv[2] - q2[2] * q1_inv[1] + q2[3] * q1_inv[0]
    ])

    angle = 2 * np.arccos(min(abs(q_rel[0]), 1.0))

    return angle * 180 / np.pi


def get_all_prims_with_paths(ids):
    prim_paths = get_all_prim_paths(ids)
    prims = []
    for prim_path in prim_paths:
        prim = get_prim(prim_path)
        prims.append(prim)
    return prims, prim_paths

def extract_position_orientation(transform):
    from pxr import Gf, Usd, UsdGeom, Vt, UsdPhysics, PhysxSchema, UsdUtils
    position = Gf.Vec3d(transform.ExtractTranslation())
    rotation = transform.ExtractRotationQuat()
    orientation = Gf.Quatd(rotation.GetReal(), *rotation.GetImaginary())
    return position, orientation


def start_simulation_and_track(
        prims, prim_paths, 
        simulation_steps=2000, 
        longterm_equilibrium_steps=20,
        stable_position_limit=0.2, stable_rotation_limit=8.0,
        early_stop_unstable_exemption_prim_paths=[]
    ):

    import omni
    import omni.kit.app
    from pxr import Gf, Usd, UsdGeom, Vt, UsdPhysics, PhysxSchema, UsdUtils
    app = omni.kit.app.get_app()

    stage = omni.usd.get_context().get_stage()
    
    timeline = omni.timeline.get_timeline_interface()
    if timeline.is_playing():
        timeline.stop()
    timeline.set_current_time(0.0)
    import time
    time.sleep(0.1)
    traced_data_all = {}
    init_data = {}

    timeline.play()
    elapsed_steps = 0
    init = True

    early_stop = False
    while not early_stop and elapsed_steps < simulation_steps:
        current_time_code = Usd.TimeCode.Default()
        traced_data_frame_prims = []
        for prim in prims:
            xform = UsdGeom.Xformable(prim)
            transform = xform.ComputeLocalToWorldTransform(current_time_code)
            traced_data_frame_prim = extract_position_orientation(transform)
            traced_data_frame_prims.append(traced_data_frame_prim)
        for prim_i, (position, orientation) in enumerate(traced_data_frame_prims):

            prim_path = prim_paths[prim_i]
            
            traced_data = traced_data_all.get(prim_path, [])


            if init:
                init_data[prim_path] = {}
                init_data[prim_path]["position"] = [position[0], position[1], position[2]]
                init_data[prim_path]["orientation"] = [orientation.GetReal(),
                                                         orientation.GetImaginary()[0],
                                                         orientation.GetImaginary()[1],
                                                         orientation.GetImaginary()[2]
                                                         ]
                relative_position = 0.
                relative_orientation = 0.
                
                position_cur = np.array([init_data[prim_path]["position"][0],
                                          init_data[prim_path]["position"][1],
                                          init_data[prim_path]["position"][2]])
                
                orientation_cur = np.array([init_data[prim_path]["orientation"][0],
                                             init_data[prim_path]["orientation"][1],
                                             init_data[prim_path]["orientation"][2],
                                             init_data[prim_path]["orientation"][3]
                                             ])

            else:
                position_cur = np.array([position[0], position[1], position[2]])
                position_init = np.array([init_data[prim_path]["position"][0],
                                          init_data[prim_path]["position"][1],
                                          init_data[prim_path]["position"][2]])

                orientation_cur = np.array([orientation.GetReal(),
                                            orientation.GetImaginary()[0],
                                            orientation.GetImaginary()[1],
                                            orientation.GetImaginary()[2]
                                            ])
                orientation_init = np.array([init_data[prim_path]["orientation"][0],
                                             init_data[prim_path]["orientation"][1],
                                             init_data[prim_path]["orientation"][2],
                                             init_data[prim_path]["orientation"][3]
                                             ])
                
                position_last = traced_data[0]["position_last"]
                orientation_last = traced_data[0]["orientation_last"]
                
                relative_position_last = position_cur - position_last
                relative_orientation_last = quaternion_angle(orientation_cur, orientation_last)
                
                relative_position_last = float(np.linalg.norm(relative_position_last))
                relative_orientation_last = float(relative_orientation_last)
                
                relative_position = position_cur - position_init
                relative_orientation = quaternion_angle(orientation_cur, orientation_init)

                relative_position = float(np.linalg.norm(relative_position))
                relative_orientation = float(relative_orientation)

            
            traced_data.append({
                "position": position_cur.copy(),
                "orientation": orientation_cur.copy(),
                "d_position": relative_position,
                "d_orientation": relative_orientation,
                "position_last": position_cur.copy(),
                "orientation_last": orientation_cur.copy(),
            })

            if traced_data[-1]["d_position"] > stable_position_limit or \
               traced_data[-1]["d_orientation"] > stable_rotation_limit:
                traced_data[-1]["stable"] = False
            else:
                traced_data[-1]["stable"] = True
            
            if not init:
                traced_data[-1]["relative_position_last"] = relative_position_last
                traced_data[-1]["relative_orientation_last"] = relative_orientation_last
                if relative_position_last < 1e-3 and relative_orientation_last < 1e-3:
                    traced_data[-1]["shortterm_equilibrium"] = True
                else:
                    traced_data[-1]["shortterm_equilibrium"] = False
                    
                                  
            if len(traced_data) > longterm_equilibrium_steps:
                traced_data.pop(0)
                
                longterm_equilibrium = True
                for trace_item in traced_data:
                    longterm_equilibrium = longterm_equilibrium and trace_item["shortterm_equilibrium"]
                    
                traced_data[-1]["longterm_equilibrium"] = longterm_equilibrium
            else:
                traced_data[-1]["longterm_equilibrium"] = False
            traced_data_all[prim_path] = traced_data
        
        all_longterm_equilibrium = True
                    
        for prim_path, traced_data in traced_data_all.items():
            all_longterm_equilibrium = all_longterm_equilibrium and traced_data[-1]["longterm_equilibrium"]

        if all_longterm_equilibrium:
            print("early stop: all longterm equilibrium")
            early_stop = True
        
        
        existing_stable = True
        
        for prim_path, traced_data in traced_data_all.items():
            if prim_path not in early_stop_unstable_exemption_prim_paths and not traced_data[-1]["stable"]:
                print(f"early stop: unstable prim: {prim_path}")
                existing_stable = False
                break
        
        if not existing_stable:
            early_stop = True
        
        if init:
            init = False


        app.update()
        
        current_time = timeline.get_current_time()
        time_step = 1.0 / 60.0
        timeline.set_current_time(current_time + time_step)


        elapsed_steps += 1

        print(f"\relapsed steps: {elapsed_steps:05d}/{simulation_steps:05d}", end="")

    traced_data_all_final = {}

    for prim_path, traced_data in traced_data_all.items():

        traced_data_all_final[prim_path] = {}
        traced_data_all_final[prim_path]["final_position"] = np.array(traced_data[-1]["position"]).reshape(3)
        traced_data_all_final[prim_path]["final_orientation"] = np.array(traced_data[-1]["orientation"]).reshape(4)
        traced_data_all_final[prim_path]["stable"] = traced_data[-1]["stable"]

        traced_data_all_final[prim_path]["initial_position"] = np.array(init_data[prim_path]["position"]).reshape(3)
        traced_data_all_final[prim_path]["initial_orientation"] = np.array(init_data[prim_path]["orientation"]).reshape(4)

        position_list = [np.array(traced_data[trace_idx]["position"]).reshape(3) for trace_idx in range(len(traced_data))]
        orientation_list = [np.array(traced_data[trace_idx]["orientation"]).reshape(4) for trace_idx in range(len(traced_data))]

        traced_data_all_final[prim_path]["position_traj"] = np.array(position_list).reshape(-1, 3).astype(np.float32)
        traced_data_all_final[prim_path]["orientation_traj"] = np.array(orientation_list).reshape(-1, 4).astype(np.float32)

    timeline.stop()

    return traced_data_all_final


def generate_physics_statistics(traced_data_all, track_ids):
    statistics = {
        "objects": {},
        "total_objects": 0,
        "stable_objects": 0,
        "unstable_objects": 0,
        "stability_ratio": 0.0
    }
    
    for object_id, (prim_path, traced_data) in zip(track_ids, traced_data_all.items()):
        initial_pos = traced_data["initial_position"]
        final_pos = traced_data["final_position"]
        initial_orient = traced_data["initial_orientation"]
        final_orient = traced_data["final_orientation"]
        stable = traced_data["stable"]
        
        position_offset = (final_pos - initial_pos).tolist()
        position_offset_magnitude = float(np.linalg.norm(final_pos - initial_pos))
        
        orientation_angle_offset = float(quaternion_angle(initial_orient, final_orient))

        
        statistics["objects"][object_id] = {
            "stable": bool(stable),
            "position_offset": position_offset,
            "position_offset_magnitude": position_offset_magnitude,
            "orientation_angle_offset": orientation_angle_offset,
        }
        
        statistics["total_objects"] += 1
        if stable:
            statistics["stable_objects"] += 1
        else:
            statistics["unstable_objects"] += 1
    
    if statistics["total_objects"] > 0:
        statistics["stability_ratio"] = statistics["stable_objects"] / statistics["total_objects"]
    
    
    return statistics


def simulate_the_scene(track_ids):
    from pxr import Gf, Usd, UsdGeom, Vt, UsdPhysics, PhysxSchema, UsdUtils, Sdf, UsdShade
    import omni
    stage = omni.usd.get_context().get_stage()

    prims, prim_paths = get_all_prims_with_paths(track_ids)
    traced_data_all = start_simulation_and_track(
        prims, prim_paths, simulation_steps=120, longterm_equilibrium_steps=120,
        early_stop_unstable_exemption_prim_paths=prim_paths
    )

    unstable_prims = []
    unstable_object_ids = []
    for object_id, (prim_path, traced_data) in zip(track_ids, traced_data_all.items()):
        if not traced_data["stable"]:
            unstable_prims.append(os.path.basename(prim_path))
            unstable_object_ids.append(object_id)

    if len(unstable_prims) > 0:
        next_step_message = f"""
The scene is unstable: {unstable_prims}; 
"""
    else:
        next_step_message = "The scene is stable."

    return {
        "status": "success",
        "message": "Scene simulated successfully!",
        "unstable_objects": unstable_object_ids,
        "next_step": next_step_message,
        "traced_data_all": traced_data_all,
    }