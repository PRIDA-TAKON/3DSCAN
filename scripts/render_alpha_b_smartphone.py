import bpy
import math
import os

def render_alpha_b_mockup(output_image_path):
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
    
    # Use EEVEE or Cycles
    try:
        scene.render.engine = 'BLENDER_EEVEE_NEXT'
    except Exception:
        scene.render.engine = 'CYCLES'
        scene.cycles.samples = 64
        
    # Helper to create material
    def create_mat(name, color, metallic=0.0, roughness=0.4):
        mat = bpy.data.materials.new(name=name)
        mat.use_nodes = True
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        if bsdf:
            bsdf.inputs["Base Color"].default_value = color
            bsdf.inputs["Metallic"].default_value = metallic
            bsdf.inputs["Roughness"].default_value = roughness
        return mat

    mat_phone_body = create_mat("PhoneTitanium", (0.04, 0.04, 0.05, 1.0), metallic=0.85, roughness=0.25)
    mat_phone_lens = create_mat("PhoneLens", (0.01, 0.01, 0.02, 1.0), metallic=0.1, roughness=0.05)
    mat_case_body = create_mat("AlphaBCase", (0.08, 0.08, 0.09, 1.0), metallic=0.05, roughness=0.45)
    mat_tof_sensor = create_mat("ToFSensor", (0.02, 0.03, 0.02, 1.0), metallic=0.5, roughness=0.1)
    mat_table = create_mat("ConcreteTable", (0.15, 0.15, 0.16, 1.0), metallic=0.0, roughness=0.7)

    # 3. Model Smartphone
    phone_w = 76.0
    phone_l = 160.0
    phone_h = 8.0
    
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, phone_h / 2.0))
    phone = bpy.context.active_object
    phone.name = "Smartphone"
    phone.scale = (phone_w, phone_l, phone_h)
    bpy.ops.object.transform_apply(scale=True)
    bev = phone.modifiers.new("Bevel", 'BEVEL')
    bev.width = 6.0
    bev.segments = 8
    bpy.ops.object.modifier_apply(modifier="Bevel")
    phone.data.materials.append(mat_phone_body)
    
    # Camera Bump on Phone (Top Left)
    bump_w = 36.0
    bump_l = 38.0
    bump_h = 2.5
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(-phone_w/2.0 + bump_w/2.0 + 4.0, phone_l/2.0 - bump_l/2.0 - 6.0, phone_h + bump_h/2.0))
    bump = bpy.context.active_object
    bump.scale = (bump_w, bump_l, bump_h)
    bpy.ops.object.transform_apply(scale=True)
    b_bev = bump.modifiers.new("Bevel", 'BEVEL')
    b_bev.width = 4.0
    b_bev.segments = 6
    bpy.ops.object.modifier_apply(modifier="Bevel")
    bump.data.materials.append(mat_phone_body)
    
    # 3 Phone Camera Lenses
    for i, (lx, ly) in enumerate([(-22.0, 62.0), (-22.0, 48.0), (-8.0, 55.0)]):
        bpy.ops.mesh.primitive_cylinder_add(radius=6.0, depth=1.5, location=(lx, ly, phone_h + bump_h + 0.75))
        lens = bpy.context.active_object
        lens.data.materials.append(mat_phone_lens)

    # 4. Model Alpha-B Module (Attached to back of phone, right below camera bump)
    mod_w = 64.0
    mod_l = 92.0
    mod_h = 11.0
    mod_y_pos = -15.0 # Centered comfortably on lower back
    mod_z_pos = phone_h + (mod_h / 2.0)
    
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, mod_y_pos, mod_z_pos))
    module = bpy.context.active_object
    module.name = "AlphaB_Module"
    module.scale = (mod_w, mod_l, mod_h)
    bpy.ops.object.transform_apply(scale=True)
    m_bev = module.modifiers.new("Bevel", 'BEVEL')
    m_bev.width = 3.5
    m_bev.segments = 6
    bpy.ops.object.modifier_apply(modifier="Bevel")
    module.data.materials.append(mat_case_body)
    
    # VL53L5CX Optical Window on Alpha-B module (Top Right area of module)
    tof_w = 14.0
    tof_l = 14.0
    tof_x = 16.0
    tof_y = mod_y_pos + 30.0
    tof_z = phone_h + mod_h - 0.5
    
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(tof_x, tof_y, tof_z))
    tof_win = bpy.context.active_object
    tof_win.scale = (tof_w, tof_l, 1.2)
    bpy.ops.object.transform_apply(scale=True)
    tof_win.data.materials.append(mat_tof_sensor)
    
    # 8x8 Grid Sub-divisions (Visual Gold/Optical Dots on Sensor)
    for r in range(8):
        for c in range(8):
            px = tof_x - 4.5 + (c * 1.3)
            py = tof_y - 4.5 + (r * 1.3)
            bpy.ops.mesh.primitive_cylinder_add(radius=0.4, depth=0.3, location=(px, py, tof_z + 0.6))
            dot = bpy.context.active_object
            dot.data.materials.append(mat_phone_body)

    # USB-C Port Cutout Visualization on bottom
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, mod_y_pos - mod_l/2.0, mod_z_pos - 1.0))
    usbc = bpy.context.active_object
    usbc.scale = (9.0, 1.5, 3.5)
    bpy.ops.object.transform_apply(scale=True)
    usbc.data.materials.append(mat_phone_lens)

    # Mini Slide Switch Visualization on side
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(-mod_w/2.0 - 0.5, mod_y_pos - 10.0, mod_z_pos))
    sw = bpy.context.active_object
    sw.scale = (1.5, 6.0, 3.0)
    bpy.ops.object.transform_apply(scale=True)
    sw.data.materials.append(mat_phone_body)

    # 5. Studio Table Plane
    bpy.ops.mesh.primitive_plane_add(size=600.0, location=(0, 0, 0))
    table = bpy.context.active_object
    table.data.materials.append(mat_table)

    # 6. Camera (3/4 Isometric Perspective)
    # Camera positioned to view phone back and module clearly
    cam_data = bpy.data.cameras.new(name="ProductCam")
    cam_data.lens = 75 # mm
    cam_obj = bpy.data.objects.new("ProductCam", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    scene.camera = cam_obj
    
    # Position camera at angle
    cam_obj.location = (170.0, -190.0, 220.0)
    cam_obj.rotation_euler = (math.radians(52.0), math.radians(0.0), math.radians(40.0))

    # 7. Studio Three-Point Lighting
    # Key Light (Soft Warm)
    key_light_data = bpy.data.lights.new(name="KeyLight", type='AREA')
    key_light_data.energy = 600.0
    key_light_data.size = 200.0
    key_light_data.color = (1.0, 0.95, 0.9)
    key_light = bpy.data.objects.new("KeyLight", key_light_data)
    key_light.location = (150.0, -100.0, 300.0)
    key_light.rotation_euler = (math.radians(45.0), math.radians(10.0), math.radians(35.0))
    bpy.context.collection.objects.link(key_light)

    # Fill Light (Cool Soft)
    fill_light_data = bpy.data.lights.new(name="FillLight", type='AREA')
    fill_light_data.energy = 250.0
    fill_light_data.size = 300.0
    fill_light_data.color = (0.85, 0.9, 1.0)
    fill_light = bpy.data.objects.new("FillLight", fill_light_data)
    fill_light.location = (-200.0, -80.0, 250.0)
    fill_light.rotation_euler = (math.radians(50.0), math.radians(-15.0), math.radians(-50.0))
    bpy.context.collection.objects.link(fill_light)

    # Rim / Edge Accent Light
    rim_light_data = bpy.data.lights.new(name="RimLight", type='SPOT')
    rim_light_data.energy = 800.0
    rim_light_data.spot_size = math.radians(60.0)
    rim_light = bpy.data.objects.new("RimLight", rim_light_data)
    rim_light.location = (-80.0, 220.0, 180.0)
    rim_light.rotation_euler = (math.radians(-55.0), math.radians(0.0), math.radians(160.0))
    bpy.context.collection.objects.link(rim_light)

    # 8. Render to File
    print(f"[RENDER] Rendering product visualization to {output_image_path}...")
    bpy.ops.render.render(write_still=True)
    print("[RENDER] Render completed successfully!")

if __name__ == "__main__":
    out_file = r"C:\Users\takon\OneDrive\Desktop\da\02_3DSCAN\cad\alpha_b\render_alpha_b_smartphone.png"
    render_alpha_b_mockup(out_file)
