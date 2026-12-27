import bpy
import os
import math

def setup_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = 'METRIC'
    scene.unit_settings.scale_length = 0.001 # 1 Blender unit = 1m, scale 0.001 -> 1 mm
    scene.unit_settings.length_unit = 'MILLIMETERS'

def create_rounded_box(name, width, length, height, bevel_r=3.0, center_z=False):
    z_loc = 0.0 if center_z else (height / 2.0)
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, z_loc))
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = (width, length, height)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    
    if bevel_r > 0:
        bev = obj.modifiers.new(name="Bevel", type='BEVEL')
        bev.width = bevel_r
        bev.segments = 6
        bev.limit_method = 'NONE'
        bpy.ops.object.modifier_apply(modifier="Bevel")
    return obj

def apply_boolean(target, tool_obj, operation='DIFFERENCE'):
    mod = target.modifiers.new(name="BoolOp", type='BOOLEAN')
    mod.operation = operation
    mod.solver = 'EXACT'
    mod.object = tool_obj
    bpy.context.view_layer.objects.active = target
    bpy.ops.object.modifier_apply(modifier="BoolOp")
    bpy.data.objects.remove(tool_obj, do_unlink=True)

def generate_alpha_a_cad(output_dir):
    os.makedirs(output_dir, exist_ok=True)
    setup_scene()
    
    # -------------------------------------------------------------
    # ALPHA-A MAIN DIMENSIONS
    # -------------------------------------------------------------
    # Lower Body Enclosure (mounts on phone back):
    W_body = 74.0      # mm (Width)
    L_body = 95.0      # mm (Length)
    H_body = 18.0      # mm (Body thickness)
    wall = 2.0         # mm (Wall thickness)
    floor = 2.0        # mm (Base floor thickness)
    H_lid = 2.5        # mm (Rear lid thickness)
    
    # Elevated Turret Mast & Platform for LDROBOT LD19 2D LiDAR:
    # LD19 requires 360-degree clear horizontal sightline above phone top.
    # Mast extends from body top (+Y = 47.5 mm) upwards to Y = +90 mm.
    mast_w = 34.0      # mm
    mast_l = 48.0      # mm
    mast_h = 24.0      # mm
    turret_r = 22.0    # mm (Outer radius = 44 mm diameter)
    turret_h = 16.0    # mm
    
    print("[CAD-Alpha-A] Building Base Enclosure and Turret Mast...")
    
    # 1. Main Lower Body Shell
    base_shell = create_rounded_box("AlphaA_BaseShell", W_body, L_body, H_body, bevel_r=4.0)
    
    # 2. Elevated Turret Mast (extends towards +Y)
    bpy.ops.mesh.primitive_cube_add(
        size=1.0,
        location=(0.0, (L_body / 2.0) + (mast_l / 2.0) - 5.0, mast_h / 2.0)
    )
    mast = bpy.context.active_object
    mast.name = "TurretMast"
    mast.scale = (mast_w, mast_l, mast_h)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    
    # 3. Turret Collar Platform (Cylinder at Y = +88.0 mm)
    turret_y = (L_body / 2.0) + mast_l - 10.0
    turret_z = mast_h - 2.0
    bpy.ops.mesh.primitive_cylinder_add(
        radius=turret_r,
        depth=turret_h,
        vertices=48,
        location=(0.0, turret_y, turret_z + (turret_h / 2.0))
    )
    turret_collar = bpy.context.active_object
    turret_collar.name = "TurretCollar"
    
    # Union lower shell + mast + turret collar
    apply_boolean(base_shell, mast, operation='UNION')
    apply_boolean(base_shell, turret_collar, operation='UNION')
    
    # 4. Cut Inner Cavity for Lower Body (Electronics & Battery)
    cavity_w = W_body - (2 * wall)
    cavity_l = L_body - (2 * wall)
    cavity_h = H_body - floor + 2.0
    bpy.ops.mesh.primitive_cube_add(
        size=1.0,
        location=(0.0, 0.0, floor + (cavity_h / 2.0))
    )
    cavity = bpy.context.active_object
    cavity.scale = (cavity_w, cavity_l, cavity_h)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    apply_boolean(base_shell, cavity, operation='DIFFERENCE')
    
    # 5. Cut LiDAR Turret Mounting Recess & Cable Pass-through
    # LD19 circular body diameter = 38.8 mm (radius = 19.4 mm), depth = 11.0 mm
    bpy.ops.mesh.primitive_cylinder_add(
        radius=19.5,
        depth=12.0,
        vertices=48,
        location=(0.0, turret_y, turret_z + turret_h - 5.0)
    )
    lidar_pocket = bpy.context.active_object
    apply_boolean(base_shell, lidar_pocket, operation='DIFFERENCE')
    
    # Central cable conduit (Dia 12mm) from LiDAR into neck
    bpy.ops.mesh.primitive_cylinder_add(
        radius=6.0,
        depth=28.0,
        vertices=32,
        location=(0.0, turret_y, turret_z - 2.0)
    )
    cable_hole = bpy.context.active_object
    apply_boolean(base_shell, cable_hole, operation='DIFFERENCE')
    
    # Conduit canal along mast connecting to body cavity
    bpy.ops.mesh.primitive_cube_add(
        size=1.0,
        location=(0.0, (L_body / 2.0) + 12.0, floor + 6.0)
    )
    neck_canal = bpy.context.active_object
    neck_canal.scale = (12.0, mast_l, 10.0)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    apply_boolean(base_shell, neck_canal, operation='DIFFERENCE')
    
    # 6. MPU6050 IMU Pocket (directly under LiDAR mount for rigid co-axial alignment)
    bpy.ops.mesh.primitive_cube_add(
        size=1.0,
        location=(0.0, turret_y, turret_z - 8.0)
    )
    imu_pocket = bpy.context.active_object
    imu_pocket.scale = (22.0, 17.0, 6.0)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    apply_boolean(base_shell, imu_pocket, operation='DIFFERENCE')
    
    # 7. Cutouts: USB-C Charging Port (bottom edge) and Power Switch (side)
    # USB-C at Y = -L_body/2
    bpy.ops.mesh.primitive_cube_add(
        size=1.0,
        location=(0.0, -L_body / 2.0, floor + 4.5)
    )
    usbc_cut = bpy.context.active_object
    usbc_cut.scale = (11.0, wall * 4.0, 6.5)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    apply_boolean(base_shell, usbc_cut, operation='DIFFERENCE')
    
    # Slide Switch on side at X = +W_body/2, Y = -15mm
    bpy.ops.mesh.primitive_cube_add(
        size=1.0,
        location=(W_body / 2.0, -15.0, floor + 6.0)
    )
    switch_cut = bpy.context.active_object
    switch_cut.scale = (wall * 4.0, 10.0, 6.0)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    apply_boolean(base_shell, switch_cut, operation='DIFFERENCE')
    
    # 8. M2.5 Screw Standoffs in Corners of Base
    screw_offset_x = (W_body / 2.0) - wall - 3.5
    screw_offset_y = (L_body / 2.0) - wall - 3.5
    for sx in (-screw_offset_x, screw_offset_x):
        for sy in (-screw_offset_y, screw_offset_y):
            bpy.ops.mesh.primitive_cylinder_add(
                radius=3.0,
                depth=H_body - floor,
                vertices=24,
                location=(sx, sy, floor + ((H_body - floor) / 2.0))
            )
            standoff = bpy.context.active_object
            apply_boolean(base_shell, standoff, operation='UNION')
            
            # Pilot hole for M2.5 screw (Dia 2.2 mm)
            bpy.ops.mesh.primitive_cylinder_add(
                radius=1.1,
                depth=H_body + 2.0,
                vertices=16,
                location=(sx, sy, floor + (H_body / 2.0))
            )
            pilot = bpy.context.active_object
            apply_boolean(base_shell, pilot, operation='DIFFERENCE')
            
    # Also 4x M2.5 screws on LiDAR mounting collar (32mm x 32mm pitch)
    pcd = 16.0 # 32mm / 2
    for px in (-pcd, pcd):
        for py in (-pcd, pcd):
            bpy.ops.mesh.primitive_cylinder_add(
                radius=1.2,
                depth=14.0,
                vertices=16,
                location=(px, turret_y + py, turret_z + turret_h - 5.0)
            )
            lidar_screw = bpy.context.active_object
            apply_boolean(base_shell, lidar_screw, operation='DIFFERENCE')
            
    base_shell.name = "AlphaA_Case_Base"
    
    # -------------------------------------------------------------
    # 9. ALPHA-A REAR COVER / LID (with ventilation grilles)
    # -------------------------------------------------------------
    print("[CAD-Alpha-A] Building Rear Lid with Cooling Grilles...")
    lid = create_rounded_box("AlphaA_Case_Lid", W_body, L_body, H_lid, bevel_r=4.0)
    lid.location = (0.0, 0.0, H_body + (H_lid / 2.0))
    bpy.ops.object.transform_apply(location=True, rotation=False, scale=False)
    
    # Cut screw clearance holes in Lid (Dia 2.8 mm with 5mm head recess)
    for sx in (-screw_offset_x, screw_offset_x):
        for sy in (-screw_offset_y, screw_offset_y):
            bpy.ops.mesh.primitive_cylinder_add(
                radius=1.4,
                depth=H_lid + 2.0,
                vertices=24,
                location=(sx, sy, H_body + (H_lid / 2.0))
            )
            hole = bpy.context.active_object
            apply_boolean(lid, hole, operation='DIFFERENCE')
            
    # Ventilation Grill Slots for MT3608 converters and ESP32 heat dissipation
    for slot_y in range(-25, 26, 7):
        bpy.ops.mesh.primitive_cube_add(
            size=1.0,
            location=(0.0, slot_y, H_body + (H_lid / 2.0))
        )
        slot = bpy.context.active_object
        slot.scale = (40.0, 2.5, H_lid + 2.0)
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        apply_boolean(lid, slot, operation='DIFFERENCE')
        
    # -------------------------------------------------------------
    # 10. EXPORT STL FILES
    # -------------------------------------------------------------
    base_stl_path = os.path.join(output_dir, "alpha_a_case_base.stl")
    lid_stl_path = os.path.join(output_dir, "alpha_a_case_lid.stl")
    assembled_stl_path = os.path.join(output_dir, "alpha_a_case_assembled.stl")
    
    # Export Base
    bpy.ops.object.select_all(action='DESELECT')
    base_shell.select_set(True)
    bpy.context.view_layer.objects.active = base_shell
    bpy.ops.wm.stl_export(filepath=base_stl_path, export_selected_objects=True)
    print(f"[CAD-Alpha-A] Exported Base -> {base_stl_path}")
    
    # Export Lid
    bpy.ops.object.select_all(action='DESELECT')
    lid.select_set(True)
    bpy.context.view_layer.objects.active = lid
    bpy.ops.wm.stl_export(filepath=lid_stl_path, export_selected_objects=True)
    print(f"[CAD-Alpha-A] Exported Lid -> {lid_stl_path}")
    
    # Export Assembled
    bpy.ops.object.select_all(action='DESELECT')
    base_shell.select_set(True)
    lid.select_set(True)
    bpy.ops.wm.stl_export(filepath=assembled_stl_path, export_selected_objects=True)
    print(f"[CAD-Alpha-A] Exported Assembled -> {assembled_stl_path}")

if __name__ == "__main__":
    out_dir = r"C:\Users\takon\OneDrive\Desktop\da\02_3DSCAN\cad\alpha_a"
    generate_alpha_a_cad(out_dir)
