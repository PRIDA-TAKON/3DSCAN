import bpy
import os
import math

def setup_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    # Set scene units to Millimeters
    scene = bpy.context.scene
    scene.unit_settings.system = 'METRIC'
    scene.unit_settings.scale_length = 0.001 # 1 Blender unit = 1 meter, scale 0.001 -> 1 mm
    scene.unit_settings.length_unit = 'MILLIMETERS'

def create_rounded_box(name, width, length, height, bevel_r=3.0):
    # width = X, length = Y, height = Z (all in mm)
    bpy.ops.mesh.primitive_cube_add(
        size=1.0,
        location=(0, 0, height / 2.0)
    )
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = (width, length, height)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    
    # Add bevel modifier for rounded corners
    bev = obj.modifiers.new(name="Bevel", type='BEVEL')
    bev.width = bevel_r
    bev.segments = 6
    bev.limit_method = 'NONE'
    bpy.ops.object.modifier_apply(modifier="Bevel")
    return obj

def apply_boolean_difference(target, cutter):
    mod = target.modifiers.new(name="BoolCut", type='BOOLEAN')
    mod.operation = 'DIFFERENCE'
    mod.solver = 'EXACT'
    mod.object = cutter
    bpy.context.view_layer.objects.active = target
    bpy.ops.object.modifier_apply(modifier="BoolCut")
    bpy.data.objects.remove(cutter, do_unlink=True)

def generate_alpha_b_cad(output_dir):
    os.makedirs(output_dir, exist_ok=True)
    setup_scene()
    
    # Case Dimensions (MagSafe / Card Wallet Slim Form Factor)
    W = 64.0       # Width (mm)
    L = 92.0       # Length (mm)
    H_base = 9.0   # Base depth (mm)
    H_lid = 2.0    # Lid thickness (mm)
    wall = 1.6     # Wall thickness (mm)
    floor = 1.6    # Base bottom thickness (mm)
    fillet = 3.5   # Outer corner radius (mm)
    
    print(f"[CAD] Generating Alpha-B Case Base ({W}x{L}x{H_base} mm)...")
    
    # 1. Base Outer Shell
    base = create_rounded_box("AlphaB_Base", W, L, H_base, bevel_r=fillet)
    
    # 2. Base Inner Cavity (Hollow inside)
    cavity_w = W - (2 * wall)
    cavity_l = L - (2 * wall)
    cavity_h = H_base - floor + 1.0 # extend slightly out of top
    
    bpy.ops.mesh.primitive_cube_add(
        size=1.0,
        location=(0, 0, floor + (cavity_h / 2.0))
    )
    cavity = bpy.context.active_object
    cavity.name = "Cavity_Cutter"
    cavity.scale = (cavity_w, cavity_l, cavity_h)
    bpy.ops.object.transform_apply(scale=True)
    apply_boolean_difference(base, cavity)
    
    # 3. Cutout for VL53L5CX ToF Sensor Window (Top Corner: X=+16, Y=+30)
    # 14x14mm aperture with 45-degree chamfer
    bpy.ops.mesh.primitive_cube_add(
        size=1.0,
        location=(16.0, 30.0, floor / 2.0)
    )
    tof_cut = bpy.context.active_object
    tof_cut.name = "ToF_Window_Cutter"
    tof_cut.scale = (14.0, 14.0, floor + 2.0)
    bpy.ops.object.transform_apply(scale=True)
    apply_boolean_difference(base, tof_cut)
    
    # 4. Cutout for TP4056 USB-C Charging Port (Bottom Edge: Y=-46)
    bpy.ops.mesh.primitive_cube_add(
        size=1.0,
        location=(0.0, -L / 2.0, floor + 2.2)
    )
    usbc_cut = bpy.context.active_object
    usbc_cut.name = "USBC_Cutter"
    usbc_cut.scale = (10.0, wall * 3.0, 4.5)
    bpy.ops.object.transform_apply(scale=True)
    apply_boolean_difference(base, usbc_cut)
    
    # 5. Cutout for Mini Slide Switch (Side Edge: X=-32, Y=-10)
    bpy.ops.mesh.primitive_cube_add(
        size=1.0,
        location=(-W / 2.0, -10.0, floor + 2.0)
    )
    switch_cut = bpy.context.active_object
    switch_cut.name = "Switch_Cutter"
    switch_cut.scale = (wall * 3.0, 9.0, 4.0)
    bpy.ops.object.transform_apply(scale=True)
    apply_boolean_difference(base, switch_cut)
    
    # Export Base STL
    base_stl_path = os.path.join(output_dir, "alpha_b_case_base.stl")
    bpy.ops.object.select_all(action='DESELECT')
    base.select_set(True)
    bpy.context.view_layer.objects.active = base
    bpy.ops.wm.stl_export(filepath=base_stl_path)
    print(f"[CAD] Exported Base STL: {base_stl_path}")
    
    # 6. Generate Lid
    print(f"[CAD] Generating Alpha-B Case Lid ({W}x{L}x{H_lid} mm)...")
    bpy.ops.object.select_all(action='DESELECT')
    base.select_set(False)
    
    lid = create_rounded_box("AlphaB_Lid", W, L, H_lid, bevel_r=fillet)
    lid.location.z = H_base + 5.0 # offset in Z for clean separation
    
    # Add snap-in inner lip to lid
    lip_w = cavity_w - 0.4 # 0.2mm tolerance on each side
    lip_l = cavity_l - 0.4
    lip_h = 1.2
    
    bpy.ops.mesh.primitive_cube_add(
        size=1.0,
        location=(0, 0, lid.location.z - (lip_h / 2.0))
    )
    lip = bpy.context.active_object
    lip.name = "Lid_Lip"
    lip.scale = (lip_w, lip_l, lip_h)
    bpy.ops.object.transform_apply(scale=True)
    
    # Join lip to lid
    bpy.ops.object.select_all(action='DESELECT')
    lip.select_set(True)
    lid.select_set(True)
    bpy.context.view_layer.objects.active = lid
    bpy.ops.object.join()
    
    # Export Lid STL
    lid_stl_path = os.path.join(output_dir, "alpha_b_case_lid.stl")
    bpy.ops.object.select_all(action='DESELECT')
    lid.select_set(True)
    bpy.context.view_layer.objects.active = lid
    bpy.ops.wm.stl_export(filepath=lid_stl_path)
    print(f"[CAD] Exported Lid STL: {lid_stl_path}")
    
    # 7. Export Assembled Model (Both parts in place)
    lid.location.z = H_base
    bpy.ops.object.select_all(action='SELECT')
    assembled_stl_path = os.path.join(output_dir, "alpha_b_case_assembled.stl")
    bpy.ops.wm.stl_export(filepath=assembled_stl_path)
    print(f"[CAD] Exported Assembled STL: {assembled_stl_path}")

if __name__ == "__main__":
    out_dir = r"C:\Users\takon\OneDrive\Desktop\da\02_3DSCAN\cad\alpha_b"
    generate_alpha_b_cad(out_dir)
