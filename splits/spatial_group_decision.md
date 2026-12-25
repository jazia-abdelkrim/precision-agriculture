# Spatial group decision
## Evidence
- Each sensor appears in 5-5 zones; sensor x zone independence p = 0.0607.
- Within-sensor coordinate spread / global spread = 1.00 (1 = no location identity).
- Mean zone bounding-box overlap (IoU) = 1.00.
- Coordinates predict: sensor 0.032 (chance 0.033), zone 0.200 (chance 0.200), target 0.197 (chance 0.200).
- Target vs sensor Cramer's V = 0.043; vs zone = 0.016.
## Decision
- sensor_node_id as a physical site: NOT VALID
- field_zone as a spatial area: NOT VALID
## Consequence
GroupKFold by sensor/zone then measures hold-out of an *identifier*, not a new place. It is run only because
Step 11 requires it; it is reported as "held-out ID/label" and is expected to match random CV.
