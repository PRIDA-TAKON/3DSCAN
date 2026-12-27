import bpy
import math
import os

def render_stl_studio(stl_path, output_png_path, variant_type="A"):
    os.makedirs(os.path.dirname(output_png_path), exist_ok=True)
    
    # 1. Reset Scene
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    
    # Render settings
    scene.render.resolution_x = 1920
    scene.render.resolution_y = 1080
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = 'PNG'
    scene.render.filepath = output_png_path
    
    # Cycles CPU with 32 samples (fast & high quality)
    scene.render.engine = 'CYCLES'
    scene.cycles.samples = 32
    scene.cycles.use_denoising = True
    
    # 2. Setup World Environment Lighting
    world = bpy.data.worlds.new("StudioWorld")
    scene.world = world
    world.use_nodes = True
    bg_node = world.node_tree.nodes.get("Background")
    if bg_node:
        bg_node.inputs["Color"].default_value = (0.75, 0.77, 0.80, 1.0)
        bg_node.inputs["Strength"].default_value = 0.9
        
    # 3. Materials
    def make_material(name, color, metallic=0.0, roughness=0.35):
        mat = bpy.data.materials.new(name=name)
        mat.use_nodes = True
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        if bsdf:
            bsdf.inputs["Base Color"].default_value = color
            bsdf.inputs["Metallic"].default_value = metallic
            bsdf.inputs["Roughness"].default_value = roughness
        return mat

    mat_stl_case = make_material("STLCaseMat", (0.22, 0.23, 0.25, 1.0), metallic=0.05, roughness=0.38) # Slate Graphite
    mat_phone = make_material("PhoneMat", (0.55, 0.56, 0.58, 1.0), metallic=0.8, roughness=0.2)     # Titanium Grey
    mat_lens = make_material("LensMat", (0.05, 0.05, 0.08, 1.0), metallic=0.2, roughness=0.05)      # Glass
    mat_red_optic = make_material("RedOptic", (0.9, 0.15, 0.15, 1.0), metallic=0.1, roughness=0.1) # LiDAR aperture
    mat_table = make_material("TableMat", (0.90, 0.90, 0.92, 1.0), metallic=0.0, roughness=0.5)     # Clean light studio desk

    # 4. Import the exact .STL File
    print(f"[STUDIO] Importing STL: {stl_path}")
    bpy.ops.wm.stl_import(filepath=stl_path)
    stl_obj = bpy.context.selected_objects[0]
    stl_obj.name = "STL_Assembled_Case"
    stl_obj.data.materials.append(mat_stl_case)
    
    # Compute bounds and center
    # Note: STL units are in mm. If STL was exported in mm, dimensions are roughly 74x95x24 or 64x92x11.
    bbox = [stl_obj.matrix_world @ mathutils.Vector(corner) for corner in stl_obj.bound_box] if 'mathutils' in globals() else stl_obj.bound_box
    
    # 5. Add Smartphone Base (attached to the STL case)
    phone_w = 76.0
    phone_l = 160.0
    phone_h = 8.0
    
    # Position smartphone so its back surface aligns with Z = 0 of the STL case
    bpy.ops.mesh.primitive_cube_add(
        size=1.0,
        location=(0.0, -10.0 if variant_type == "A" else 0.0, -phone_h / 2.0)
    )
    phone_obj = bpy.context.active_object
    phone_obj.name = "Smartphone_Body"
    phone_obj.scale = (phone_w, phone_l, phone_h)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    bev = phone_obj.modifiers.new(name="Bevel", type='BEVEL')
    bev.width = 4.0
    bev.segments = 4
    bpy.ops.object.modifier_apply(modifier="Bevel")
    phone_obj.data.materials.append(mat_phone)

    # Smartphone camera lenses
    for lx, ly in [(-22.0, 52.0), (-22.0, 38.0), (-10.0, 45.0)]:
        bpy.ops.mesh.primitive_cylinder_add(
            radius=6.0, depth=2.0, vertices=24, location=(lx, ly, 1.0)
        )
        c_lens = bpy.context.active_object
        c_lens.data.materials.append(mat_lens)
        
    if variant_type == "A":
        # Add visual LD19 rotating drum seated in the STL turret collar
        # Turret position from CAD is at Y = +88mm, Z = +30mm
        bpy.ops.mesh.primitive_cylinder_add(
            radius=18.5, depth=14.0, vertices=36, location=(0.0, 88.0, 34.0)
        )
        drum = bpy.context.active_object
        drum.name = "LD19_Sensor_Drum"
        drum.data.materials.append(mat_lens)
        
        # Red laser diode optical window
        bpy.ops.mesh.primitive_cube_add(
            size=1.0, location=(0.0, 88.0 + 17.5, 34.0)
        )
        optic = bpy.context.active_object
        optic.scale = (12.0, 2.5, 6.0)
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        optic.data.materials.append(mat_red_optic)

    # 6. Studio Floor Table
    bpy.ops.mesh.primitive_plane_add(
        size=2000.0, location=(0.0, 0.0, -phone_h - 0.1)
    )
    table_obj = bpy.context.active_object
    table_obj.data.materials.append(mat_table)

    # 7. Camera (Framed on the Full Device Body)
    cam_data = bpy.data.cameras.new(name="MainCam")
    cam_data.lens = 58.0 # Balanced product focal length to capture full smartphone + attachment
    cam_obj = bpy.data.objects.new("MainCam", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    scene.camera = cam_obj
    
    # Camera pulled back to show full smartphone body and entire LiDAR rig
    cam_obj.location = (250.0, -320.0, 280.0)
    
    # Target center of entire phone + scanner assembly
    target_empty = bpy.data.objects.new("LookTarget", None)
    target_empty.location = (0.0, 0.0, 5.0)
    bpy.context.collection.objects.link(target_empty)
    
    track = cam_obj.constraints.new(type='TRACK_TO')
    track.target = target_empty
    track.track_axis = 'TRACK_NEGATIVE_Z'
    track.up_axis = 'UP_Y'

    # 8. Studio Three-Point Lighting (High-Intensity Key, Fill, Rim)
    # Key Light (Warm Key)
    key_data = bpy.data.lights.new(name="KeyLight", type='AREA')
    key_data.energy = 65000.0 # High energy to properly illuminate full product
    key_data.size = 450.0
    key_data.color = (1.0, 0.98, 0.95)
    key_obj = bpy.data.objects.new("KeyLight", key_data)
    key_obj.location = (260.0, -160.0, 420.0)
    bpy.context.collection.objects.link(key_obj)

    # Fill Light (Cool Fill)
    fill_data = bpy.data.lights.new(name="FillLight", type='AREA')
    fill_data.energy = 32000.0
    fill_data.size = 550.0
    fill_data.color = (0.92, 0.95, 1.0)
    fill_obj = bpy.data.objects.new("FillLight", fill_data)
    fill_obj.location = (-300.0, -140.0, 360.0)
    bpy.context.collection.objects.link(fill_obj)

    # Rim / Hair Light (Back Accent)
    rim_data = bpy.data.lights.new(name="RimLight", type='SPOT')
    rim_data.energy = 75000.0
    rim_data.spot_size = math.radians(65.0)
    rim_obj = bpy.data.objects.new("RimLight", rim_data)
    rim_obj.location = (-120.0, 340.0, 320.0)
    bpy.context.collection.objects.link(rim_obj)
    track_rim = rim_obj.constraints.new(type='TRACK_TO')
    track_rim.target = target_empty
    track_rim.track_axis = 'TRACK_NEGATIVE_Z'
    track_rim.up_axis = 'UP_Y'

    # 9. Render Image
    print(f"[STUDIO] Rendering {variant_type} to {output_png_path}...")
    bpy.ops.render.render(write_still=True)
    print(f"[STUDIO] Render completed successfully!")

if __name__ == "__main__":
    stl_a = r"C:\Users\takon\OneDrive\Desktop\da\02_3DSCAN\cad\alpha_a\alpha_a_case_assembled.stl"
    out_a = r"C:\Users\takon\OneDrive\Desktop\da\02_3DSCAN\cad\alpha_a\render_alpha_a_smartphone.png"
    render_stl_studio(stl_a, out_a, variant_type="A")
    
    stl_b = r"C:\Users\takon\OneDrive\Desktop\da\02_3DSCAN\cad\alpha_b\alpha_b_case_assembled.stl"
    out_b = r"C:\Users\takon\OneDrive\Desktop\da\02_3DSCAN\cad\alpha_b\render_alpha_b_smartphone.png"
    render_stl_studio(stl_b, out_b, variant_type="B")
