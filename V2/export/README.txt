MFD V2 for the Original Prusa SL1 - CAD export for Fusion 360, Inventor, CFD and PrusaSlicer
Source: V2/cad/MFD_V2.FCStd (bodies Device, Lid, FluidDomain) and V2/cad/Mask_V2.FCStd (body Mask), FreeCAD 1.1,
built by V2/cad/build_v2.py and exported by V2/cad/export_v2.py. Units: millimetres in every file.
The patch, lid and mask include the SL1 over-cure compensation (every cavity 1 pixel = 0.047 mm wider per side, every
peg 1 pixel narrower); the fluid domain has the printed sizes.

FILES
MFD_V2_device.step / .igs        patch, 1 solid, assembly frame: skin face z = 0, top face z = 1
MFD_V2_lid.step / .igs           lid, 1 solid, assembly frame: underside z = 1, top z = 1.8, pegs down to z = 0.7
MFD_V2_mask.step / .igs          electrode mask, 1 solid, in its working position (plug in the lid chamber)
MFD_V2_fluid_domain.step / .igs  sweat path, 1 closed solid, printed sizes, assembly frame (for CFD)
MFD_V2_device_print.stl / .3mf   patch turned for printing: top face on the build plate (z = 0), skin side up
MFD_V2_lid_print.stl / .3mf      lid turned for printing: top face on the build plate, chamber and pegs up
MFD_V2_mask_print.stl / .3mf     mask, flap on the build plate
MFD_V2_fluid_domain.stl / .3mf   fluid domain as a mesh, assembly frame
parameters.csv                   both Params sheets: Name, Unit, Expression, Comment, Document
VALIDATION.txt                   re-import, mesh, volume, junction and fit checks
STEP files are AP214, IGES files hold one type-186 solid, STL is binary, 3MF unit millimeter, mesh chord 0.002 mm.

IMPORT
Fusion 360    File > Open > Open from my computer, pick the .step; it opens as a new design in mm. To add it to an
              open design: upload it, then right-click it in the Data Panel > Insert into Current Design.
Inventor      File > Open, Files of type STEP, pick the .step; choose Convert Model for an editable solid.
Autodesk CFD  start a design study from MFD_V2_fluid_domain.step.
PrusaSlicer   load one *_print file per part (.3mf or .stl, not both) with the Original Prusa SL1 printer profile.
              Do not rotate, scale or hollow; supports and pad off (V2/PRINT_GUIDE.txt).
The files hold geometry only. To change a size, edit the Params sheet of the FCStd file (or PARAMS in build_v2.py and
rebuild) and run export_v2.py again.

FLUID DOMAIN (45.415 mm3)
16 groove trees + 16 vias with their mouths + chamber + 2 electrode pockets + vent, as one solid. The openings are
planar faces, every other face is a wall:
  skin, z = 0       16 faces, 320.98 mm2 (one per tree)
  lid top, z = 1.8  vent mouth 0.70 mm2 (dia 0.945), into the absorbent pad
The wire holes are not part of it: the wires and their epoxy seal fill them.

KEY PARAMETERS (printed sizes; every value with its expression in parameters.csv)
Printer grid                 pixel 0.04725, layer 0.025, over-cure allowance 1 px  Pixel, Layer, XYComp
Patch                        dia 30 x 1, skin-side edge rounded R 0.5               DevRadius, DevThick, DevFillet
Groove trees                 16; every groove 0.567 wide (12 px) x 0.10 deep        Units, GrooveWidth, TrunkWidth,
                             (4 layers), open to the skin                           GrooveDepth
  trunk                      r 2.0 to 3.95                                          TrunkStart, Split1Radius
  2 branches                 +-5.625 deg, r 3.95 to 7.85                            Branch1Angle, Split2Radius
  4 branches                 +-2.8125 deg about each, r 7.85 to 14                  Branch2Angle, GrooveEnd
Vias                         16 x dia 0.4725 (10 px) at r 3.1, from the trunk floor  ViaDiameter, ViaRadialPos
                             to the top face; mouth dia 0.85 x 0.15 at the top      PlateGrow, PlateDepth
Peg holes (patch top face)   2 x dia 0.803 x 0.6 deep at r 4.6, 11.25 / 191.25 deg  PegHole, PegHoleDepth, PegAngle
Lid                          dia 12 x 0.8                                           LidRadius, LidThick
Chamber (lid underside)      dia 7.5 x 0.20                                         ChamberRadius, ChamberDepth
Electrode pockets            2 half-discs R 2.25 x 0.05 in the chamber ceiling,     RecessRadius, RecessDepth,
                             0.945 rib between them, facing 90 / 270 deg            RecessRib, RecessRotation
Vent                         dia 0.567 (12 px) through the rib at the centre        VentDiameter
Wire holes                   2 x dia 0.425 (9 px) at r 1.4 on the pocket axes       WireDiameter, WireRadialPos
Glue groove (lid underside)  r 5.0 to 5.5 x 0.15                                    GlueInnerR, GlueOuterR, GlueDepth
Lid pegs                     2 x dia 0.614 (13 px) x 0.3; 2 px clearance per side   PegDiameter, PegLength, FitClearance
Hole mouths                  every hole that reaches a build-plate face is 4 px      PlateGrow, PlateDepth
                             wider per side over the first 6 layers (0.15)
Mask                         plug in the chamber (2 px clearance per side) with two pocket-shaped windows, 0.5 flap
                             with clearance holes for the pegs                      MaskClear, FlapThick
