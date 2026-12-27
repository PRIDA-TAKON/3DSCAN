import bpy
import math
import os

def render_alpha_a_mockup(output_image_path):
    os.makedirs(os.path.dirname(output_image_path), exist_ok=True)
    
    # 1. Reset Scene
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = 'METRIC'
    scene.unit_settings.scale_length = 0.001 # mm scale
    scene.unit_settings.length_unit = 'MILLIMETERS'
    
    # 2. Render Settings (1920x1080)
    scene.render.resolution_x = 1920
    scene.render.resolution_y = 1080
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = 'PNG'
    scene.render.filepath = output_image_path
    
    # Fast rendering settings
    scene.render.engine = 'CYCLES'
    scene.cycles.samples = 32
    scene.cycles.use_denoising = True
        
    def create_mat(name, color, metallic=0.0, roughness=0.4):
        mat = bpy.data.materials.new(name=name)
        mat.use_nodes = True
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        if bsdf:
            bsdf.inputs["Base Color"].default_value = color
            bsdf.inputs["Metallic"].default_value = metallic
            bsdf.inputs["Roughness"].default_value = roughness
        return mat

    mat_phone_body = create_mat("PhoneTitanium", (0.05, 0.05, 0.06, 1.0), metallic=0.85, roughness=0.25)
    mat_phone_lens = create_mat("PhoneLens", (0.01, 0.01, 0.02, 1.0), metallic=0.1, roughness=0.05)
    mat_case_body = create_mat("AlphaACase", (0.07, 0.07, 0.08, 1.0), metallic=0.05, roughness=0.45)
    mat_lidar_turret = create_mat("LiDARTurret", (0.03, 0.03, 0.04, 1.0), metallic=0.3, roughness=0.2)
    mat_laser_lens = create_mat("LaserOptic", (0.8, 0.1, 0.1, 1.0), metallic=0.2, roughness=0.05)
    mat_table = create_mat("StudioTable", (0.16, 0.16, 0.17, 1.0), metallic=0.0, roughness=0.65)

    # 3. Model Smartphone
    phone_w = 76.0
    phone_l = 160.0
    phone_h = 8.0
    
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, phone_h / 2.0))
    phone = bpy.context.active_object
    phone.name = "Smartphone"
    phone.scale = (phone_w, phone_l, phone_h)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    bev = phone.modifiers.new(name="Bevel", type='BEVEL')
    bev.width = 4.0
    bev.segments = 4
    bpy.ops.object.modifier_apply(modifier="Bevel")
    phone.data.materials.append(mat_phone_body)

    # Smartphone Camera Bump
    cam_w, cam_l, cam_h = 36.0, 38.0, 2.5
    bpy.ops.mesh.primitive_cube_add(
        size=1.0,
        location=(-(phone_w/2.0) + (cam_w/2.0) + 4.0, (phone_l/2.0) - (cam_l/2.0) - 4.0, phone_h + (cam_h/2.0))
    )
    cam_bump = bpy.context.active_object
    cam_bump.name = "CameraBump"
    cam_bump.scale = (cam_w, cam_l, cam_h)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    bev2 = cam_bump.modifiers.new(name="Bevel", type='BEVEL')
    bev2.width = 3.0
    bev2.segments = 4
    bpy.ops.object.modifier_apply(modifier="Bevel")
    cam_bump.data.materials.append(mat_phone_body)

    # Camera Lenses
    for lx, ly in [(-24.0, 62.0), (-24.0, 48.0), (-12.0, 55.0)]:
        bpy.ops.mesh.primitive_cylinder_add(
            radius=6.0, depth=1.0, vertices=24, location=(lx, ly, phone_h + cam_h + 0.5)
        )
        lens = bpy.context.active_object
        lens.data.materials.append(mat_phone_lens)

    # 4. Model Alpha-A Body Attachment
    # Lower body attached to back of phone (below camera bump)
    a_w = 72.0
    a_l = 95.0
    a_h = 18.0
    body_y = -22.0
    
    bpy.ops.mesh.primitive_cube_add(
        size=1.0,
        location=(0, body_y, phone_h + (a_h / 2.0))
    )
    case_body = bpy.context.active_object
    case_body.name = "AlphaA_Body"
    case_body.scale = (a_w, a_l, a_h)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    bev3 = case_body.modifiers.new(name="Bevel", type='BEVEL')
    bev3.width = 3.5
    bev3.segments = 4
    bpy.ops.object.modifier_apply(modifier="Bevel")
    case_body.data.materials.append(mat_case_body)

    # Turret Mast (extends up past the top of the smartphone)
    mast_w = 34.0
    mast_l = 52.0
    mast_h = 24.0
    mast_y = 52.0
    bpy.ops.mesh.primitive_cube_add(
        size=1.0,
        location=(0, mast_y, phone_h + (mast_h / 2.0))
    )
    mast_obj = bpy.context.active_object
    mast_obj.name = "AlphaA_Mast"
    mast_obj.scale = (mast_w, mast_l, mast_h)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    mast_obj.data.materials.append(mat_case_body)

    # LD19 Turret Base Platform (elevated above smartphone top edge)
    turret_y = 78.0 # Above top edge of phone (phone top = 80mm, laser clears top)
    turret_z = phone_h + mast_h + 8.0
    
    bpy.ops.mesh.primitive_cylinder_add(
        radius=21.0, depth=16.0, vertices=36, location=(0, turret_y, turret_z)
    )
    turret_base = bpy.context.active_object
    turret_base.data.materials.append(mat_lidar_turret)

    # LD19 Rotating Drum / Optic Window
    bpy.ops.mesh.primitive_cylinder_add(
        radius=18.5, depth=14.0, vertices=36, location=(0, turret_y, turret_z + 14.0)
    )
    drum = bpy.context.active_object
    drum.data.materials.append(mat_lidar_turret)

    # Laser Aperture Lens (Optic Window)
    bpy.ops.mesh.primitive_cube_add(
        size=1.0,
        location=(0, turret_y + 17.5, turret_z + 14.0)
    )
    laser_optic = bpy.context.active_object
    laser_optic.scale = (14.0, 3.0, 7.0)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    laser_optic.data.materials.append(mat_laser_lens)

    # USB-C Port Cutout on bottom
    bpy.ops.mesh.primitive_cube_add(
        size=1.0,
        location=(0, body_y - (a_l / 2.0), phone_h + 5.0)
    )
    port = bpy.context.active_object
    port.scale = (9.0, 3.0, 4.0)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    port.data.materials.append(mat_phone_lens)

    # 5. Studio Table / Floor Plane
    bpy.ops.mesh.primitive_plane_add(
        size=1500.0,
        location=(0, 0, 0)
    )
    table = bpy.context.active_object
    table.data.materials.append(mat_table)

    # 6. Camera Setup
    cam_data = bpy.data.cameras.new(name="ProductCamera")
    cam_data.lens = 75
    cam_obj = bpy.data.objects.new("ProductCamera", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    scene.camera = cam_obj
    cam_obj.location = (200.0, -220.0, 260.0)
    cam_obj.rotation_euler = (math.radians(52.0), math.radians(0.0), math.radians(40.0))

    # 7. Lighting
    # Key Light
    key_light_data = bpy.data.lights.new(name="KeyLight", type='AREA')
    key_light_data.energy = 550.0
    key_light_data.size = 200.0
    key_light_data.color = (1.0, 0.96, 0.92)
    key_light = bpy.data.objects.new("KeyLight", key_light_data)
    key_light.location = (160.0, -100.0, 320.0)
    key_light.rotation_euler = (math.radians(45.0), math.radians(10.0), math.radians(35.0))
    bpy.context.collection.objects.link(key_light)

    # Fill Light
    fill_light_data = bpy.data.lights.new(name="FillLight", type='AREA')
    fill_light_data.energy = 220.0
    fill_light_data.size = 300.0
    fill_light_data.color = (0.88, 0.92, 1.0)
    fill_light = bpy.data.objects.new("FillLight", fill_light_data)
    fill_light.location = (-220.0, -80.0, 260.0)
    fill_light.rotation_euler = (math.radians(50.0), math.radians(-15.0), math.radians(-50.0))
    bpy.context.collection.objects.link(fill_light)

    # Rim Light
    rim_light_data = bpy.data.lights.new(name="RimLight", type='SPOT')
    rim_light_data.energy = 750.0
    rim_light_data.spot_size = math.radians(60.0)
    rim_light = bpy.data.objects.new("RimLight", rim_light_data)
    rim_light.location = (-90.0, 240.0, 200.0)
    rim_light.rotation_euler = (math.radians(-55.0), math.radians(0.0), math.radians(160.0))
    bpy.context.collection.objects.link(rim_light)

    # 8. Render
    print(f"[RENDER-Alpha-A] Rendering visualization to {output_image_path}...")
    bpy.ops.render.render(write_still=True)
    print("[RENDER-Alpha-A] Render completed successfully!")

if __name__ == "__main__":
    out_file = r"C:\Users\takon\OneDrive\Desktop\da\02_3DSCAN\cad\alpha_a\render_alpha_a_smartphone.png"
    render_alpha_a_mockup(out_file)
