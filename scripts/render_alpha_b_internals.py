import bpy
import math
import os

def render_alpha_b_internals(output_png_path, explode_lid=True):
    os.makedirs(os.path.dirname(output_png_path), exist_ok=True)
    
    # 1. Reset Scene
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    
    # Render settings: 1920x1080 Cycles 32 samples with denoising
    scene.render.resolution_x = 1920
    scene.render.resolution_y = 1080
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = 'PNG'
    scene.render.filepath = output_png_path
    
    scene.render.engine = 'CYCLES'
    scene.cycles.samples = 32
    scene.cycles.use_denoising = True
    
    # 2. Studio World Ambient Lighting
    world = bpy.data.worlds.new("StudioWorld")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.76, 0.78, 0.81, 1.0)
        bg.inputs["Strength"].default_value = 0.95
        
    # 3. PBR Materials
    def make_mat(name, color, metallic=0.0, roughness=0.35):
        mat = bpy.data.materials.new(name=name)
        mat.use_nodes = True
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        if bsdf:
            bsdf.inputs["Base Color"].default_value = color
            bsdf.inputs["Metallic"].default_value = metallic
            bsdf.inputs["Roughness"].default_value = roughness
        return mat

    mat_case_base = make_mat("CaseBaseMat", (0.20, 0.21, 0.23, 1.0), metallic=0.05, roughness=0.45) # Dark matte nylon
    mat_case_lid = make_mat("CaseLidMat", (0.24, 0.25, 0.27, 0.9), metallic=0.05, roughness=0.40)
    mat_phone = make_mat("PhoneTitanium", (0.55, 0.56, 0.58, 1.0), metallic=0.85, roughness=0.22)
    mat_table = make_mat("StudioTable", (0.88, 0.88, 0.90, 1.0), metallic=0.0, roughness=0.55)
    
    # Electronics Materials
    mat_pcb_purple = make_mat("VL53L5_PCB", (0.25, 0.08, 0.38, 1.0), metallic=0.1, roughness=0.3) # Purple ToF breakout
    mat_pcb_black = make_mat("ESP32_PCB", (0.05, 0.05, 0.05, 1.0), metallic=0.1, roughness=0.3)   # Black Matte SuperMini
    mat_metal_shield = make_mat("ESP_Shield", (0.75, 0.76, 0.78, 1.0), metallic=0.92, roughness=0.15) # Silver RF Shield
    mat_gold_pads = make_mat("GoldPads", (0.85, 0.70, 0.22, 1.0), metallic=0.88, roughness=0.2)
    mat_lipo_silver = make_mat("LiPoPouch", (0.82, 0.83, 0.85, 1.0), metallic=0.85, roughness=0.3) # Aluminium LiPo wrapper
    mat_kapton = make_mat("KaptonTape", (0.80, 0.45, 0.05, 1.0), metallic=0.1, roughness=0.2)     # Amber Kapton
    mat_usbc = make_mat("USBPort", (0.65, 0.65, 0.68, 1.0), metallic=0.95, roughness=0.18)
    mat_sensor_ic = make_mat("ToFSensorIC", (0.12, 0.12, 0.13, 1.0), metallic=0.5, roughness=0.1)
    mat_optic_hole = make_mat("ToFOpticHole", (0.01, 0.01, 0.02, 1.0), metallic=0.1, roughness=0.05)
    
    # Wire Materials
    mat_wire_red = make_mat("WireRed", (0.85, 0.10, 0.10, 1.0), metallic=0.05, roughness=0.4)
    mat_wire_black = make_mat("WireBlack", (0.05, 0.05, 0.05, 1.0), metallic=0.05, roughness=0.4)
    mat_wire_blue = make_mat("WireBlue", (0.10, 0.35, 0.85, 1.0), metallic=0.05, roughness=0.4)
    mat_wire_yellow = make_mat("WireYellow", (0.88, 0.80, 0.12, 1.0), metallic=0.05, roughness=0.4)

    # 4. Import Alpha-B Case Base STL
    base_stl_path = r"C:\Users\takon\OneDrive\Desktop\da\02_3DSCAN\cad\alpha_b\alpha_b_case_base.stl"
    print(f"[CAD] Importing Base STL: {base_stl_path}")
    bpy.ops.wm.stl_import(filepath=base_stl_path)
    base_obj = bpy.context.selected_objects[0]
    base_obj.name = "AlphaB_Case_Base"
    base_obj.data.materials.append(mat_case_base)
    
    # 5. Smartphone Body on Table
    phone_w, phone_l, phone_h = 76.0, 160.0, 8.0
    bpy.ops.mesh.primitive_cube_add(
        size=1.0,
        location=(0.0, 0.0, -phone_h / 2.0)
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

    # Camera Bump on Phone
    bpy.ops.mesh.primitive_cube_add(
        size=1.0, location=(-20.0, 52.0, 1.5)
    )
    bump = bpy.context.active_object
    bump.scale = (34.0, 36.0, 3.0)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    bump.data.materials.append(mat_phone)
    
    for lx, ly in [(-26.0, 60.0), (-26.0, 46.0), (-14.0, 53.0)]:
        bpy.ops.mesh.primitive_cylinder_add(
            radius=6.0, depth=1.5, vertices=24, location=(lx, ly, 3.2)
        )
        lens = bpy.context.active_object
        lens.data.materials.append(mat_pcb_black)

    # -------------------------------------------------------------
    # 6. ACCURATE REAL-SCALE INTERNAL HARDWARE COMPONENTS
    # Inside base cavity: Z = 1.6mm (floor) to Z = 9.0mm (rim)
    # Cavity space: X: -30 to +30 mm, Y: -44 to +44 mm
    # -------------------------------------------------------------
    
    # [Component 1]: VL53L5CX 8x8 Multi-Zone ToF Breakout Module
    # Real dimensions: 25.0 mm (W) x 15.0 mm (L) x 1.6 mm PCB thickness
    tof_pcb_w, tof_pcb_l, tof_pcb_h = 25.0, 15.0, 1.4
    tof_x, tof_y, tof_z = 0.0, 26.0, 1.6 + (tof_pcb_h / 2.0)
    
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(tof_x, tof_y, tof_z))
    tof_pcb = bpy.context.active_object
    tof_pcb.name = "VL53L5CX_Breakout_PCB"
    tof_pcb.scale = (tof_pcb_w, tof_pcb_l, tof_pcb_h)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    tof_pcb.data.materials.append(mat_pcb_purple)
    
    # Gold header pin pads on top edge of VL53L5CX PCB
    for px in range(-10, 11, 3):
        bpy.ops.mesh.primitive_cylinder_add(
            radius=0.7, depth=0.1, vertices=12,
            location=(tof_x + px, tof_y + 6.0, tof_z + (tof_pcb_h / 2.0) + 0.05)
        )
        pad = bpy.context.active_object
        pad.data.materials.append(mat_gold_pads)
        
    # VL53L5CX Sensor Metal Lid / Optical Package (6.4 x 3.0 x 1.5 mm)
    bpy.ops.mesh.primitive_cube_add(
        size=1.0,
        location=(tof_x, tof_y - 1.0, tof_z + (tof_pcb_h / 2.0) + 0.75)
    )
    sensor_can = bpy.context.active_object
    sensor_can.name = "VL53L5CX_Optic_Package"
    sensor_can.scale = (6.4, 3.0, 1.5)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    sensor_can.data.materials.append(mat_sensor_ic)
    
    # Two optical apertures on the sensor can (Emitter 940nm VCSEL & SPAD Receiver)
    for ox in (-1.6, 1.6):
        bpy.ops.mesh.primitive_cube_add(
            size=1.0,
            location=(tof_x + ox, tof_y - 1.0, tof_z + (tof_pcb_h / 2.0) + 1.52)
        )
        hole = bpy.context.active_object
        hole.scale = (1.4, 1.4, 0.1)
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        hole.data.materials.append(mat_optic_hole)

    # [Component 2]: LiPo Pouch Battery (3.7V 500mAh Slim 602040)
    # Real dimensions: 28.0 mm (W) x 40.0 mm (L) x 4.8 mm (H)
    lipo_w, lipo_l, lipo_h = 28.0, 40.0, 4.8
    lipo_x, lipo_y, lipo_z = -12.0, -2.0, 1.6 + (lipo_h / 2.0)
    
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(lipo_x, lipo_y, lipo_z))
    lipo_body = bpy.context.active_object
    lipo_body.name = "LiPo_Battery_500mAh"
    lipo_body.scale = (lipo_w, lipo_l, lipo_h)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    bev_lipo = lipo_body.modifiers.new(name="Bevel", type='BEVEL')
    bev_lipo.width = 1.2
    bev_lipo.segments = 3
    bpy.ops.object.modifier_apply(modifier="Bevel")
    lipo_body.data.materials.append(mat_lipo_silver)
    
    # Kapton tape band around battery
    bpy.ops.mesh.primitive_cube_add(
        size=1.0, location=(lipo_x, lipo_y + 12.0, lipo_z)
    )
    tape = bpy.context.active_object
    tape.scale = (lipo_w + 0.1, 10.0, lipo_h + 0.1)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    tape.data.materials.append(mat_kapton)

    # [Component 3]: ESP32-C3 SuperMini Microcontroller Board
    # Real dimensions: 18.0 mm (W) x 22.5 mm (L) x 4.5 mm (H, with USB-C)
    esp_w, esp_l, esp_h = 18.0, 22.5, 1.4
    esp_x, esp_y, esp_z = 16.0, -18.0, 1.6 + (esp_h / 2.0)
    
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(esp_x, esp_y, esp_z))
    esp_pcb = bpy.context.active_object
    esp_pcb.name = "ESP32_C3_SuperMini_PCB"
    esp_pcb.scale = (esp_w, esp_l, esp_h)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    esp_pcb.data.materials.append(mat_pcb_black)
    
    # Silver RF Metal Shield on ESP32-C3
    bpy.ops.mesh.primitive_cube_add(
        size=1.0,
        location=(esp_x, esp_y + 2.0, esp_z + (esp_h / 2.0) + 0.9)
    )
    shield = bpy.context.active_object
    shield.scale = (12.0, 12.0, 1.8)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    shield.data.materials.append(mat_metal_shield)
    
    # Ceramic Antenna (small orange/white block at top of SuperMini)
    bpy.ops.mesh.primitive_cube_add(
        size=1.0,
        location=(esp_x, esp_y + 9.5, esp_z + (esp_h / 2.0) + 0.6)
    )
    ant = bpy.context.active_object
    ant.scale = (7.0, 2.5, 1.2)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    ant.data.materials.append(mat_metal_shield)
    
    # USB-C Connector Receptacle at the bottom edge (aligned with case cutout)
    bpy.ops.mesh.primitive_cube_add(
        size=1.0,
        location=(0.0, -44.0, 1.6 + 1.8)
    )
    usbc_port = bpy.context.active_object
    usbc_port.name = "TypeC_Port"
    usbc_port.scale = (9.0, 6.5, 3.2)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    usbc_port.data.materials.append(mat_usbc)
    
    # [Component 4]: Mini Slide Switch on Right Wall
    bpy.ops.mesh.primitive_cube_add(
        size=1.0,
        location=(30.5, 8.0, 1.6 + 2.0)
    )
    switch_body = bpy.context.active_object
    switch_body.scale = (3.5, 8.5, 3.5)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    switch_body.data.materials.append(mat_metal_shield)
    
    # Switch black knob protruding out
    bpy.ops.mesh.primitive_cube_add(
        size=1.0,
        location=(32.5, 8.0, 1.6 + 2.0)
    )
    knob = bpy.context.active_object
    knob.scale = (2.0, 2.0, 2.0)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    knob.data.materials.append(mat_pcb_black)

    # [Component 5]: Neatly Routed Connecting Silicone Wires
    def add_wire(p1, p2, mat, radius=0.45):
        # Create a small curved cylinder segment representing flexible silicone wiring
        mid = ((p1[0] + p2[0])/2.0, (p1[1] + p2[1])/2.0, max(p1[2], p2[2]) + 1.5)
        # Use curve
        curve_data = bpy.data.curves.new(name="WireCurve", type='CURVE')
        curve_data.dimensions = '3D'
        curve_data.bevel_depth = radius
        curve_data.bevel_resolution = 4
        
        spline = curve_data.splines.new('BEZIER')
        spline.bezier_points.add(2)
        spline.bezier_points[0].co = p1
        spline.bezier_points[1].co = mid
        spline.bezier_points[2].co = p2
        for bp in spline.bezier_points:
            bp.handle_left_type = 'AUTO'
            bp.handle_right_type = 'AUTO'
            
        curve_obj = bpy.data.objects.new("Wire", curve_data)
        bpy.context.collection.objects.link(curve_obj)
        curve_obj.data.materials.append(mat)
        return curve_obj

    # I2C Bus Wires (from ESP32 to VL53L5CX)
    add_wire((esp_x - 4.0, esp_y + 8.0, esp_z + 1.0), (tof_x - 3.0, tof_y + 4.0, tof_z + 1.0), mat_wire_blue)
    add_wire((esp_x - 2.0, esp_y + 8.0, esp_z + 1.0), (tof_x - 1.0, tof_y + 4.0, tof_z + 1.0), mat_wire_yellow)
    add_wire((esp_x + 0.0, esp_y + 8.0, esp_z + 1.0), (tof_x + 1.0, tof_y + 4.0, tof_z + 1.0), mat_wire_red)
    add_wire((esp_x + 2.0, esp_y + 8.0, esp_z + 1.0), (tof_x + 3.0, tof_y + 4.0, tof_z + 1.0), mat_wire_black)
    
    # Power leads from Battery to Switch & ESP32
    add_wire((lipo_x + 8.0, lipo_y + 18.0, lipo_z + 2.0), (28.0, 7.0, 3.5), mat_wire_red)
    add_wire((lipo_x + 5.0, lipo_y + 18.0, lipo_z + 2.0), (esp_x - 6.0, esp_y - 8.0, 3.5), mat_wire_black)

    # -------------------------------------------------------------
    # 7. OPEN / EXPLODED LID (Propped open / Floating above)
    # -------------------------------------------------------------
    lid_stl_path = r"C:\Users\takon\OneDrive\Desktop\da\02_3DSCAN\cad\alpha_b\alpha_b_case_lid.stl"
    if os.path.exists(lid_stl_path):
        print(f"[CAD] Importing Lid STL: {lid_stl_path}")
        bpy.ops.wm.stl_import(filepath=lid_stl_path)
        lid_obj = bpy.context.selected_objects[0]
        lid_obj.name = "AlphaB_Case_Lid"
        lid_obj.data.materials.append(mat_case_lid)
        
        # Position lid floating above and tilted slightly back (Exploded view)
        # to show both the inside and the outer lid design
        lid_obj.location = (-35.0, 15.0, 32.0)
        lid_obj.rotation_euler = (math.radians(-15.0), math.radians(20.0), math.radians(10.0))

    # 8. Studio Floor Table
    bpy.ops.mesh.primitive_plane_add(
        size=2000.0, location=(0.0, 0.0, -phone_h - 0.1)
    )
    table_obj = bpy.context.active_object
    table_obj.data.materials.append(mat_table)

    # 9. Camera Setup (Same clean product framing)
    cam_data = bpy.data.cameras.new(name="MainCam")
    cam_data.lens = 58.0
    cam_obj = bpy.data.objects.new("MainCam", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    scene.camera = cam_obj
    cam_obj.location = (250.0, -320.0, 280.0)
    
    target_empty = bpy.data.objects.new("LookTarget", None)
    target_empty.location = (0.0, 0.0, 5.0)
    bpy.context.collection.objects.link(target_empty)
    
    track = cam_obj.constraints.new(type='TRACK_TO')
    track.target = target_empty
    track.track_axis = 'TRACK_NEGATIVE_Z'
    track.up_axis = 'UP_Y'

    # 10. Lighting (Crisp studio lighting illuminating internal electronics)
    # Key Light
    key_data = bpy.data.lights.new(name="KeyLight", type='AREA')
    key_data.energy = 65000.0
    key_data.size = 450.0
    key_data.color = (1.0, 0.98, 0.95)
    key_obj = bpy.data.objects.new("KeyLight", key_data)
    key_obj.location = (260.0, -160.0, 420.0)
    bpy.context.collection.objects.link(key_obj)

    # Fill Light
    fill_data = bpy.data.lights.new(name="FillLight", type='AREA')
    fill_data.energy = 32000.0
    fill_data.size = 550.0
    fill_data.color = (0.92, 0.95, 1.0)
    fill_obj = bpy.data.objects.new("FillLight", fill_data)
    fill_obj.location = (-300.0, -140.0, 360.0)
    bpy.context.collection.objects.link(fill_obj)

    # Top Accent / Down Light into Cavity
    accent_data = bpy.data.lights.new(name="CavityLight", type='SPOT')
    accent_data.energy = 45000.0
    accent_data.spot_size = math.radians(50.0)
    accent_obj = bpy.data.objects.new("CavityLight", accent_data)
    accent_obj.location = (20.0, -10.0, 250.0)
    bpy.context.collection.objects.link(accent_obj)
    track_acc = accent_obj.constraints.new(type='TRACK_TO')
    track_acc.target = target_empty
    track_acc.track_axis = 'TRACK_NEGATIVE_Z'
    track_acc.up_axis = 'UP_Y'

    # 11. Render
    print(f"[STUDIO] Rendering Alpha-B open-lid internals to {output_png_path}...")
    bpy.ops.render.render(write_still=True)
    print(f"[STUDIO] Open-lid render completed successfully!")

if __name__ == "__main__":
    out_file = r"C:\Users\takon\OneDrive\Desktop\da\02_3DSCAN\cad\alpha_b\render_alpha_b_open_lid_internals.png"
    render_alpha_b_internals(out_file)
